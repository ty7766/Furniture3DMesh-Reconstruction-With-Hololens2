"""
weight_estimation.py
--------------------
가구 무게·물리 파라미터 추정 파이프라인.

═══════════════════════════════════════════════════════════════════
데이터 출처 (모두 실측/공식 기관)
═══════════════════════════════════════════════════════════════════
① MRWA — Merseyside Recycling and Waste Authority (영국 지방정부)
   + Furniture Re-use Network 공동 실측 조사
   출처: https://www.merseysidewda.gov.uk/average-weights/
   데이터: 가구별 평균 질량 (armchair 27kg, 2-seater 37kg, 3-seater 42kg,
          recliner 51kg, office chair 12kg, office desk 26kg,
          large dining table 29kg, kitchen table 23kg,
          single wardrobe 37kg, double wardrobe 55kg,
          single bed 53kg, double bed 78kg, king bed 91kg)

② Isobe et al. (2018) — NIED E-Defense 진동대 실험
   (일본 방재과학기술연구소, 세계 최대 진동대)
   "Motion analysis of furniture under seismic excitation
    using the finite element method"
   Japan Architectural Review, DOI: 10.1002/2475-8876.1015
   데이터: 강철 캐비닛 치수/질량/무게중심 높이/정적 마찰계수 (Table 2)
          무게중심 비율: 실험 결과 h_CoM/H ≈ 0.50–0.55 (강철 캐비닛)

③ Yeow et al. (2018) — NZSEE Bulletin
   "Validating the sliding mechanics of office-type furniture
    using shake-table experiments"
   Bulletin of the New Zealand Society for Earthquake Engineering
   https://bulletin.nzsee.org.nz/article/view/41
   데이터: 카펫/비닐 × 바퀴유무별 정적·동적 마찰계수
          μs(carpet, no-wheels) = 0.36–0.45, median ≈ 0.40
          μs(vinyl,  no-wheels) = 0.39–0.45
          μk(vinyl) = μs × (1 – 0.38) ≈ 62% of μs
          μs(vinyl,  wheels)   = 0.07–0.13

추정 방법 (다중 소스 결합, 신뢰도 자동 산출)
══════════════════════════════════════════════
1. 공식 추정  : mass₁ = bbox_vol × EFFECTIVE_DENSITY[class]
2. MRWA 스케일: mass₂ = ref_mass × (bbox_vol / ref_vol)^0.80
   (지수 0.80: 가구는 pure volume scaling보다 약하게 스케일)
3. 결합       : mass = 0.55 × mass₁ + 0.45 × mass₂
4. 클램핑     : MRWA 현실 범위 내로 제한
5. 신뢰도     : 치수 일치도 + 두 추정치 일치도로 산출 (0.45 ~ 0.90)

무게중심 (CoM)
══════════════
bbox 하단 기준, Y축 높이로 정의.
클래스별 비율: Isobe et al. (캐비닛 0.50–0.55) 기준,
  기타 가구는 구조적 특성으로 추론
  - 테이블: 무거운 상판이 최상단 → 비율 높음 (0.68)
  - 소파/의자: 무거운 스프링/프레임이 하단 → 낮음 (0.40–0.44)
  - 책장/옷장: 균일 분포 → 0.50–0.52

안정각(tipping angle)
═════════════════════
θ_critical = arctan(base_half_width / CoM_height_from_floor)
- 가장 불안정한 방향(단축)으로 계산
- θ 작을수록 쉽게 쓰러짐
- Unity EarthquakeSimulator에서 쓰러짐 판정 기준으로 사용
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 참조 데이터 테이블
# ══════════════════════════════════════════════════════════════════

# ① MRWA 실측 참조 데이터
# ref_dims: [W, H, D] (m) — 전형적 한국/일본 가정용 기준
#                           (UK 원본 대비 소폭 소형화 보정)
MRWA_REFERENCE: dict[int, dict] = {
    8: {   # chair
        'mass_kg': 10.0,
        'ref_dims': [0.55, 0.90, 0.55],
        'mass_range': (3.0, 28.0),
        'source': 'MRWA: office chair 12 kg, armchair 27 kg',
    },
    9: {   # sofa
        'mass_kg': 40.0,
        'ref_dims': [1.90, 0.88, 0.92],
        'mass_range': (28.0, 60.0),
        'source': 'MRWA: 2-seater 37 kg, 3-seater 42 kg',
    },
    7: {   # table
        'mass_kg': 26.0,
        'ref_dims': [1.10, 0.75, 0.65],
        'mass_range': (8.0, 60.0),
        'source': 'MRWA: dining table 29 kg, kitchen table 23 kg',
    },
    10: {  # bookcase
        # MRWA 직접 데이터 없음: wardrobe 37–55 kg + 깊이 보정 (0.35/0.55)
        'mass_kg': 24.0,
        'ref_dims': [0.80, 1.80, 0.35],
        'mass_range': (12.0, 70.0),
        'source': 'MRWA wardrobe 37–55 kg 기반 깊이 보정 추정',
    },
    20: {  # bed (확장 클래스)
        'mass_kg': 60.0,
        'ref_dims': [1.20, 0.50, 2.00],
        'mass_range': (45.0, 100.0),
        'source': 'MRWA: single 53 kg, double 78 kg, king 91 kg',
    },
    22: {  # wardrobe (확장 클래스)
        'mass_kg': 46.0,
        'ref_dims': [1.00, 1.80, 0.55],
        'mass_range': (30.0, 80.0),
        'source': 'MRWA: single wardrobe 37 kg, double wardrobe 55 kg',
    },
    23: {  # desk (확장 클래스)
        'mass_kg': 26.0,
        'ref_dims': [1.20, 0.75, 0.62],
        'mass_range': (12.0, 65.0),
        'source': 'MRWA: office desk 26 kg',
    },
    21: {  # tv (확장 클래스)
        # MRWA 없음. 현대 평판 TV 실측: 55"≈11 kg, 65"≈15 kg, 75"≈22 kg
        'mass_kg': 14.0,
        'ref_dims': [1.25, 0.73, 0.07],
        'mass_range': (5.0, 35.0),
        'source': '현대 평판 TV 실측 통계 (55"~75" 범위)',
    },
    11: {  # board
        'mass_kg': 10.0,
        'ref_dims': [1.20, 0.90, 0.05],
        'mass_range': (3.0, 25.0),
        'source': '일반 화이트보드/칠판 실측',
    },
    12: {  # clutter
        'mass_kg': 12.0,
        'ref_dims': [0.50, 0.60, 0.40],
        'mass_range': (2.0, 50.0),
        'source': '범용 추정',
    },
    3: {   # beam
        'mass_kg': 50.0,
        'ref_dims': [0.20, 0.20, 2.00],
        'mass_range': (10.0, 500.0),
        'source': '구조물 추정',
    },
    4: {   # column
        'mass_kg': 80.0,
        'ref_dims': [0.30, 2.50, 0.30],
        'mass_range': (20.0, 1000.0),
        'source': '구조물 추정',
    },
}

# ① 공식 추정용 유효 밀도 (kg/m³)
# = 재질 밀도 × 충전율(fill factor)
# MRWA 역산값 기준:
#   sofa:  40 / (1.9×0.88×0.92) ≈ 26 kg/m³
#   table: 26 / (1.1×0.75×0.65) ≈ 46 kg/m³
#   wardrobe: 46 / (1.0×1.8×0.55) ≈ 46 kg/m³
EFFECTIVE_DENSITY: dict[int, float] = {
    8:  45.0,   # chair  : 목재/금속 프레임 + 쿠션
    9:  26.0,   # sofa   : 폼 + 패브릭 + 스프링 프레임
    7:  48.0,   # table  : 목재 상판 + 다리 (상판이 대부분의 무게)
    10: 50.0,   # bookcase: MDF/목재 쉘
    20: 30.0,   # bed    : 매트리스(폼+스프링) + 프레임
    22: 46.0,   # wardrobe: MDF/목재 패널
    23: 48.0,   # desk   : table과 유사
    21: 220.0,  # tv     : LCD 패널 + 전자부품 (역산: 14kg/0.059m³ ≈ 237 kg/m³)
    11: 55.0,   # board  : 알루미늄 프레임 + 패널
    12: 80.0,   # clutter: 범용 고체 물체
    3:  200.0,  # beam   : 콘크리트/강철
    4:  250.0,  # column : 콘크리트/강철
}

# ② 무게중심 높이 비율 h_CoM / H (bbox 하단 기준)
# 근거:
#   - Isobe et al. (2018): 강철 캐비닛 h_CoM/H = 0.50–0.55
#   - 테이블: 상판 무게 ≈ 전체의 85% → CoM ≈ 0.65–0.70H (역학적 계산)
#   - 소파/의자: 스프링·프레임이 하단 → 0.40–0.44H
COM_HEIGHT_RATIO: dict[int, float] = {
    8:  0.44,   # chair   : 좌석부(좌석 높이 ≈ 42cm) 가중
    9:  0.40,   # sofa    : 무거운 스프링·프레임이 하단
    7:  0.68,   # table   : 무거운 상판이 거의 최상단
    10: 0.52,   # bookcase: 균일 분포 (Isobe et al. 캐비닛 ≈ 0.52)
    20: 0.38,   # bed     : 매트리스 + 얇은 상단, 프레임 하단
    22: 0.50,   # wardrobe: 균일 분포 (Isobe et al. 기준)
    23: 0.65,   # desk    : 무거운 상판 상단 (table과 유사)
    21: 0.40,   # tv      : 무거운 받침대 하단
    11: 0.50,   # board   : 균일
    12: 0.50,   # clutter : 기본값
    3:  0.50,
    4:  0.50,
}

# ③ 마찰계수 (Yeow et al. 2018 + Isobe et al. 2018)
# key: (floor_type, has_wheels) → (μ_static, μ_kinetic)
FRICTION_COEFFICIENTS: dict[tuple, tuple[float, float]] = {
    ('carpet', False): (0.40, 0.38),   # Yeow: μs 0.36–0.45, μk ≈ μs
    ('vinyl',  False): (0.42, 0.26),   # Yeow: μs 0.39–0.45, μk 최대 38% 감소
    ('carpet', True):  (0.22, 0.18),   # Yeow: 바퀴 있으면 마찰 대폭 감소
    ('vinyl',  True):  (0.10, 0.07),   # Yeow: μs 0.07–0.13 (바퀴+비닐)
    ('tile',   False): (0.35, 0.24),   # 타일(비닐 유사, 약간 낮음 — 추정)
    ('tile',   True):  (0.09, 0.06),
    ('wood',   False): (0.38, 0.29),   # 원목 마루 (카펫~비닐 사이)
    ('wood',   True):  (0.13, 0.09),
}

# 바퀴 있는 클래스 기본값 — 빈 set (일반 가정용 가구는 대부분 바퀴 없음)
# 사무용 의자(class 8)는 바퀴가 있을 수 있으나 식탁 의자가 더 많아 기본 제외
# estimate_weight(has_wheels=True) 로 개별 오버라이드 가능
WHEELED_CLASS_IDS: frozenset[int] = frozenset()  # 기본: 모두 바퀴 없음으로 가정


# ══════════════════════════════════════════════════════════════════
# 출력 데이터클래스
# ══════════════════════════════════════════════════════════════════

@dataclass
class WeightEstimate:
    """
    가구 한 인스턴스의 물리 파라미터 추정값.

    모든 값은 Unity Y-up, left-hand 좌표계 기준.
    길이 단위: 미터(m), 무게: kg, 각도: 도(°).
    """

    # ── 질량 ──
    mass_kg: float
    """추정 총 질량 (kg)."""

    # ── 무게중심 (로컬 좌표, bbox 하단 기준) ──
    com_local: np.ndarray   # shape (3,), [x, y, z]
    """bbox 피벗(바닥 중심)으로부터의 CoM 오프셋 (m).
    대부분 [0, h_CoM, 0]; 비대칭 가구는 x/z 비영값 가능."""

    # ── 관성 텐서 (주축, 직육면체 근사) ──
    inertia_principal: np.ndarray   # shape (3,), [Ixx, Iyy, Izz] (kg·m²)
    """균질 직육면체 근사 주축 관성 모멘트.
    I_x = m/12*(h²+d²), I_y = m/12*(w²+d²), I_z = m/12*(w²+h²)
    Unity Rigidbody.inertiaTensor에 직접 사용 가능."""

    # ── 안정성 ──
    stability_angle_deg: float
    """전도 임계각 (°). 이 각도 이상의 수평 가속이 지속되면 쓰러짐.
    계산: arctan(base_half / CoM_height)
    값이 작을수록(좁고 높음) 불안정."""

    # ── 마찰 ──
    friction_static: float
    """정적 마찰계수 μ_s (Yeow et al. 2018 기준)."""
    friction_dynamic: float
    """동적 마찰계수 μ_k (Yeow et al. 2018 기준)."""

    # ── 메타데이터 ──
    material: str = "wood"
    """추정 주재질 (wood / foam_fabric / electronics / concrete)."""
    confidence: float = 0.65
    """추정 신뢰도 (0–1). 치수 일치도 + 공식/MRWA 일치도 기반."""
    mass_formula: float = 0.0
    """공식(volume × density) 추정 질량 — 검증용."""
    mass_mrwa: float = 0.0
    """MRWA 스케일 추정 질량 — 검증용."""
    source_note: str = ""
    """사용된 참조 데이터 출처."""

    def to_dict(self) -> dict:
        """JSON 직렬화용 딕셔너리."""
        return {
            "mass_kg":             round(float(self.mass_kg), 3),
            "com_local":           [round(float(v), 4) for v in self.com_local],
            "inertia_principal":   [round(float(v), 4) for v in self.inertia_principal],
            "stability_angle_deg": round(float(self.stability_angle_deg), 2),
            "friction_static":     round(float(self.friction_static), 3),
            "friction_dynamic":    round(float(self.friction_dynamic), 3),
            "material":            self.material,
            "confidence":          round(float(self.confidence), 3),
            "_debug": {
                "mass_formula": round(float(self.mass_formula), 3),
                "mass_mrwa":    round(float(self.mass_mrwa), 3),
                "source":       self.source_note,
            },
        }


# ══════════════════════════════════════════════════════════════════
# 공개 API
# ══════════════════════════════════════════════════════════════════

def estimate_weight(
    class_id: int,
    bbox_size: np.ndarray,
    floor_type: str = 'carpet',
    has_wheels: Optional[bool] = None,
) -> WeightEstimate:
    """
    가구 클래스 + bbox 크기로 물리 파라미터 추정.

    Parameters
    ----------
    class_id  : S3DIS 또는 확장 클래스 ID
    bbox_size : [W, H, D] (m) — Open3D 좌표계 (Y-up)
    floor_type: 'carpet' | 'vinyl' | 'tile' | 'wood'
    has_wheels: True/False/None (None → 클래스 기반 자동 판단)

    Returns
    -------
    WeightEstimate
    """
    W, H, D = float(bbox_size[0]), float(bbox_size[1]), float(bbox_size[2])
    bbox_vol = max(W * H * D, 1e-6)

    ref     = MRWA_REFERENCE.get(class_id, MRWA_REFERENCE[12])
    eff_den = EFFECTIVE_DENSITY.get(class_id, EFFECTIVE_DENSITY[12])
    com_rat = COM_HEIGHT_RATIO.get(class_id, 0.50)

    # ── 1. 공식 기반 추정 ──
    mass_formula = bbox_vol * eff_den

    # ── 2. MRWA 스케일 추정 ──
    rW, rH, rD = ref['ref_dims']
    ref_vol     = rW * rH * rD
    scale_exp   = 0.80   # pure volume보다 약한 스케일 (가구 구조적 특성)
    vol_ratio   = bbox_vol / ref_vol
    mass_mrwa   = ref['mass_kg'] * (vol_ratio ** scale_exp)

    # ── 3. 가중 결합 ──
    mass_combined = 0.55 * mass_formula + 0.45 * mass_mrwa

    # ── 4. 현실 범위 클램핑 (MRWA 범위) ──
    lo, hi   = ref['mass_range']
    mass_clamped = float(np.clip(mass_combined, lo, hi))

    # ── 5. 무게중심 ──
    h_CoM    = H * com_rat          # bbox 하단에서 CoM까지 높이
    com_local = np.array([0.0, h_CoM, 0.0])

    # ── 6. 관성 텐서 (균질 직육면체 근사) ──
    m = mass_clamped
    I_x = m / 12.0 * (H**2 + D**2)
    I_y = m / 12.0 * (W**2 + D**2)
    I_z = m / 12.0 * (W**2 + H**2)
    # 수치 안정성: 0 방지
    eps = 1e-6
    inertia = np.array([max(I_x, eps), max(I_y, eps), max(I_z, eps)])

    # ── 7. 안정각 ──
    # 다리가 있는 가구(chair, table, desk)는 다리 내측 폭 사용
    if class_id in (7, 8, 23):   # table, chair, desk
        leg_inset   = 0.06        # 다리 인세트 ≈ 6cm
        base_half   = max((min(W, D) - 2 * leg_inset) / 2.0, 0.05)
    else:
        base_half   = min(W, D) / 2.0

    com_height  = max(h_CoM, 0.01)
    stability_angle = float(math.degrees(math.atan2(base_half, com_height)))

    # ── 8. 마찰계수 ──
    if has_wheels is None:
        has_wheels = class_id in WHEELED_CLASS_IDS
    friction_key = (floor_type, has_wheels)
    mu_s, mu_k   = FRICTION_COEFFICIENTS.get(
        friction_key,
        FRICTION_COEFFICIENTS[('carpet', False)]
    )

    # ── 9. 재질 ──
    material = _material_for_class(class_id)

    # ── 10. 신뢰도 ──
    confidence = _calc_confidence(
        bbox_size, ref['ref_dims'], mass_formula, mass_mrwa
    )

    result = WeightEstimate(
        mass_kg            = mass_clamped,
        com_local          = com_local,
        inertia_principal  = inertia,
        stability_angle_deg= stability_angle,
        friction_static    = mu_s,
        friction_dynamic   = mu_k,
        material           = material,
        confidence         = confidence,
        mass_formula       = mass_formula,
        mass_mrwa          = mass_mrwa,
        source_note        = ref['source'],
    )

    logger.debug(
        f"[Weight] class={class_id} bbox=[{W:.2f},{H:.2f},{D:.2f}]m "
        f"→ mass={mass_clamped:.1f}kg "
        f"(formula={mass_formula:.1f}, mrwa={mass_mrwa:.1f}) "
        f"CoM_y={h_CoM:.2f}m stability={stability_angle:.1f}° "
        f"confidence={confidence:.2f}"
    )
    return result


def estimate_weight_for_segment(
    segment,
    floor_type: str = 'carpet',
) -> WeightEstimate:
    """
    FurnitureSegment 또는 FurnitureMesh 객체에서 직접 추정.
    (duck typing: class_id, bbox_size 속성만 있으면 됨)
    """
    return estimate_weight(
        class_id=segment.class_id,
        bbox_size=np.asarray(segment.bbox_size),
        floor_type=floor_type,
    )


# ══════════════════════════════════════════════════════════════════
# 내부 헬퍼
# ══════════════════════════════════════════════════════════════════

def _material_for_class(class_id: int) -> str:
    _MAP = {
        8:  'wood_metal',    # chair
        9:  'foam_fabric',   # sofa
        7:  'wood',          # table
        10: 'wood_mdf',      # bookcase
        20: 'foam_fabric',   # bed
        22: 'wood_mdf',      # wardrobe
        23: 'wood',          # desk
        21: 'electronics',   # tv
        11: 'aluminum',      # board
        12: 'generic',       # clutter
        3:  'concrete_steel',
        4:  'concrete_steel',
    }
    return _MAP.get(class_id, 'generic')


def _calc_confidence(
    bbox_size: np.ndarray,
    ref_dims: list,
    mass_formula: float,
    mass_mrwa: float,
) -> float:
    """
    신뢰도 산출 (0.45 ~ 0.90).

    기준:
    ① 치수 일치도: bbox 부피가 참조 부피의 0.3–3배 이내 → 높음
    ② 두 추정치 일치도: formula / mrwa 가 0.65–1.55 이내 → +0.08
    """
    W, H, D = float(bbox_size[0]), float(bbox_size[1]), float(bbox_size[2])
    rW, rH, rD = ref_dims
    bbox_vol = W * H * D
    ref_vol  = rW * rH * rD

    vol_ratio = bbox_vol / max(ref_vol, 1e-9)

    # 치수 일치도 점수
    if 0.40 <= vol_ratio <= 2.50:
        dim_score = 0.80
    elif 0.20 <= vol_ratio <= 5.00:
        dim_score = 0.65
    else:
        dim_score = 0.45

    # 두 추정치 일치도 보너스
    if mass_mrwa > 0:
        agree_ratio = mass_formula / max(mass_mrwa, 1e-9)
        agreement_bonus = 0.08 if 0.65 <= agree_ratio <= 1.55 else 0.0
    else:
        agreement_bonus = 0.0

    return min(0.90, dim_score + agreement_bonus)


# ══════════════════════════════════════════════════════════════════
# 배치 추정 + 검증 리포트
# ══════════════════════════════════════════════════════════════════

def estimate_all(
    furniture_list: list,
    floor_type: str = 'carpet',
) -> list[WeightEstimate]:
    """
    FurnitureSegment / FurnitureMesh 리스트 전체 추정.

    Returns
    -------
    List[WeightEstimate] — furniture_list와 같은 순서
    """
    results = []
    for item in furniture_list:
        est = estimate_weight_for_segment(item, floor_type=floor_type)
        results.append(est)
        logger.info(
            f"[Weight] {getattr(item, 'label', '?')}_{getattr(item, 'instance_id', 0)}: "
            f"{est.mass_kg:.1f} kg  "
            f"CoM_y={est.com_local[1]:.2f} m  "
            f"θ_tip={est.stability_angle_deg:.1f}°  "
            f"μ_s={est.friction_static:.2f}  "
            f"conf={est.confidence:.2f}"
        )
    return results


def validation_report(
    estimates: list[WeightEstimate],
    furniture_list: list,
) -> str:
    """
    추정값 검증 요약 리포트 (텍스트).

    각 항목:
      - label, mass(kg), formula vs MRWA 오차, stability, confidence
    마지막:
      - 평균 confidence, 불안정 가구 수, 총 질량
    """
    lines = [
        "════════════════════════════════════════════════════════",
        "무게 추정 검증 리포트 (Weight Estimation Validation)",
        "  데이터 출처: MRWA (UK gov) + Yeow 2018 + Isobe 2018",
        "════════════════════════════════════════════════════════",
        f"{'가구':14s} {'질량(kg)':>9s}  {'공식':>7s}  {'MRWA':>7s}  "
        f"{'오차':>7s}  {'안정각':>7s}  {'신뢰도':>7s}",
        "──────────────────────────────────────────────────────",
    ]

    total_mass   = 0.0
    low_conf_n   = 0
    unstable_n   = 0   # stability < 20°

    for item, est in zip(furniture_list, estimates):
        label = f"{getattr(item,'label','?')}_{getattr(item,'instance_id',0)}"
        diff  = est.mass_formula - est.mass_mrwa
        pct   = diff / max(est.mass_mrwa, 1e-9) * 100.0
        flag  = "⚠" if abs(pct) > 50 else " "
        stab  = f"{est.stability_angle_deg:6.1f}°"
        if est.stability_angle_deg < 20.0:
            stab += "!"
            unstable_n += 1

        lines.append(
            f"{label:14s} {est.mass_kg:>9.1f}  "
            f"{est.mass_formula:>7.1f}  {est.mass_mrwa:>7.1f}  "
            f"{pct:>+6.0f}% {flag}  {stab}  {est.confidence:>7.2f}"
        )
        total_mass += est.mass_kg
        if est.confidence < 0.60:
            low_conf_n += 1

    avg_conf = (
        sum(e.confidence for e in estimates) / len(estimates)
        if estimates else 0.0
    )

    lines += [
        "──────────────────────────────────────────────────────",
        f"총 질량: {total_mass:.1f} kg  |  "
        f"평균 신뢰도: {avg_conf:.2f}  |  "
        f"불안정(θ<20°): {unstable_n}개  |  "
        f"저신뢰도(conf<0.60): {low_conf_n}개",
        "오차: (공식 - MRWA스케일) / MRWA스케일 × 100%",
        "⚠ = 오차 > 50%  |  ! = 안정각 < 20° (지진에 취약)",
        "════════════════════════════════════════════════════════",
    ]

    return "\n".join(lines)
