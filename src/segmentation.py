"""
segmentation.py
---------------
PointNet++를 사용해 포인트클라우드를 의미론적으로 분할(Semantic Segmentation).

지원 모드:
  1. ScanNet pretrained weight 사용 (권장)
  2. 커스텀 weight 사용
  3. 폴백: DBSCAN 기반 클러스터링 (weight 없을 때 대체)

클래스 레이블 (ScanNet 20클래스 기준):
  0: wall, 1: floor, 2: cabinet, 3: bed, 4: chair,
  5: sofa, 6: table, 7: door, 8: window, 9: bookshelf,
  10: picture, 11: counter, 12: desk, 13: curtain,
  14: refrigerator, 15: shower curtain, 16: toilet,
  17: sink, 18: bathtub, 19: otherfurniture

가구 관련 클래스 (지진 시뮬레이션 대상):
  cabinet(2), bed(3), chair(4), sofa(5), table(6),
  bookshelf(9), desk(12), otherfurniture(19)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# S3DIS 13클래스 정의 (pretrained weight 기준)
# ──────────────────────────────────────────────
# yanx27/Pointnet_Pointnet2_pytorch의 기본 제공 weight는
# Stanford Large-Scale 3D Indoor Spaces (S3DIS) 데이터셋으로 학습됨
# → 13클래스

SCANNET_CLASSES: Dict[int, str] = {
    0: "ceiling",
    1: "floor",
    2: "wall",
    3: "beam",
    4: "column",
    5: "window",
    6: "door",
    7: "table",
    8: "chair",
    9: "sofa",
    10: "bookcase",
    11: "board",
    12: "clutter",
    # 신규 확장 클래스 (기하학 기반 재분류 전용)
    20: "bed",
    21: "tv",
    22: "wardrobe",
    23: "desk",
}

# 신규 확장 클래스 ID
CLASS_BED      = 20
CLASS_TV       = 21
CLASS_WARDROBE = 22
CLASS_DESK     = 23

# 지진 시뮬레이션 대상 클래스 ID (S3DIS 기준, 최대한 확장)
FURNITURE_CLASS_IDS: List[int] = [3, 4, 7, 8, 9, 10, 11, 12]
# beam(3)    : 보/빔 형태 구조물 → 쓰러질 수 있음
# column(4)  : 기둥 형태 오브젝트
# table(7)   : 책상/테이블
# chair(8)   : 의자
# sofa(9)    : 소파
# bookcase(10): 책장/서랍장/캐비닛
# board(11)  : 칠판/보드/선반
# clutter(12): 기타 가구 (cabinet, drawer, lamp 등 포함)

# 구조물 클래스 (바닥/벽/천장/창문/문)
STRUCTURE_CLASS_IDS: List[int] = [0, 1, 2, 5, 6]


@dataclass
class SegmentationConfig:
    """세그멘테이션 파라미터"""

    # 모델 파라미터
    num_classes: int = 13  # S3DIS 기준
    num_point: int = 4096          # PointNet++ 입력 포인트 수 (고정)

    # 추론 파라미터
    batch_size: int = 16           # 8GB VRAM 기준 안전한 배치 크기
    use_gpu: bool = True

    # 가구 필터링
    target_class_ids: List[int] = field(
        default_factory=lambda: list(FURNITURE_CLASS_IDS)
    )

    # 인스턴스 분리 (같은 클래스 내 개별 오브젝트 분리)
    instance_cluster_eps: float = 0.20   # DBSCAN epsilon (20cm) — 소파 등 큰 가구 분리 방지
    instance_cluster_min_pts: int = 30   # 최소 포인트 수

    # 클래스별 eps 오버라이드 (큰 가구는 더 크게)
    # sofa(9), bookcase(10) 처럼 부품이 떨어질 수 있는 가구
    large_furniture_eps: float = 0.35    # 큰 가구 eps (35cm)
    large_furniture_ids: tuple = (9, 10) # sofa, bookcase

    # 폴백 DBSCAN 파라미터
    fallback_eps: float = 0.20
    fallback_min_samples: int = 100

    # ── 품질 필터 (1-1, 1-2, 1-4 대응) ──

    # 최소 물체 크기 (미터) — 이 미만이면 노이즈/자잘한 물체로 판단
    # 실내 가구 기준: 최소 30cm × 30cm × 10cm
    min_bbox_volume: float = 0.005      # 최소 부피 (0.3×0.3×0.1 ≈ 0.009 → 여유있게 0.005)
    min_bbox_max_dim: float = 0.25      # 가장 긴 축이 25cm 이상이어야 함

    # 최대 인스턴스 수 제한 (처리 시간 제어)
    # 포인트 수 기준 상위 N개만 처리 → 큰 가구 우선
    max_instances: int = 30             # 최대 30개 인스턴스

    # 창문 반사 / 벽 포인트 필터
    # 세로(Y축) 범위가 너무 크면 벽으로 판단
    max_height_ratio: float = 0.85      # 방 높이 대비 85% 이상이면 벽으로 간주

    # ── 클래스별 현실적 크기 제약 ──
    # 각 클래스의 현실적인 최대 크기를 벗어나면 잘못 분류된 것으로 판단하여 제거
    # {class_id: (max_width, max_height, max_depth)} 단위: 미터
    class_size_limits: dict = None   # None이면 적용 안 함, 기본값은 _get_default_size_limits()

    # ── 가구 위 작은 물체 감지 ──
    # 가구 bbox 상단에 올려진 작은 물체를 별도 인스턴스로 추출
    detect_on_furniture: bool = True
    on_furniture_min_height: float = 0.60   # 이 높이 이상에 있는 clutter = 가구 위 물체 가능성
    on_furniture_max_dim: float = 0.50      # 가구 위 물체 최대 크기 (50cm 초과 = 독립 가구)


@dataclass
class FurnitureSegment:
    """분리된 가구 단위 데이터"""
    label: str                        # 클래스 이름 (e.g. "chair")
    class_id: int                     # 클래스 ID
    instance_id: int                  # 같은 클래스 내 인스턴스 번호
    pcd: o3d.geometry.PointCloud      # 해당 가구의 포인트클라우드
    center: np.ndarray                # 중심좌표 (3,)
    bbox_size: np.ndarray             # 바운딩박스 크기 [W, H, D] (3,)
    n_points: int                     # 포인트 수
    rotation_y: float = 0.0          # Y축 회전 추정값 (도, Unity 기준)

    def __repr__(self) -> str:
        return (
            f"FurnitureSegment("
            f"label={self.label}, "
            f"instance={self.instance_id}, "
            f"points={self.n_points:,}, "
            f"size={self.bbox_size.round(2).tolist()})"
        )


# ──────────────────────────────────────────────
# 공개 API
# ──────────────────────────────────────────────

def segment_furniture(
    pcd: o3d.geometry.PointCloud,
    weight_path: Optional[str | Path] = None,
    cfg: Optional[SegmentationConfig] = None,
) -> List[FurnitureSegment]:
    """
    포인트클라우드에서 가구 오브젝트를 분리해 반환.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        전처리된 포인트클라우드 (normal 포함)
    weight_path : str | Path, optional
        PointNet++ pretrained weight 경로 (.pth)
        None이면 DBSCAN 폴백 모드 사용
    cfg : SegmentationConfig, optional

    Returns
    -------
    List[FurnitureSegment]
        발견된 가구 목록. 비어있으면 빈 리스트 반환.
    """
    if cfg is None:
        cfg = SegmentationConfig()

    n_pts = len(pcd.points)
    logger.info(f"[Segmentation] 시작 — 포인트: {n_pts:,}개")

    # 빈 포인트클라우드 조기 반환
    if n_pts == 0:
        logger.warning("[Segmentation] 포인트클라우드가 비어있습니다. 빈 리스트 반환.")
        return []

    # 포인트 배열 준비
    pts = np.asarray(pcd.points, dtype=np.float32)

    # 색상 정보 추출 (있으면 PointNet++에 전달)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    # 세그멘테이션 실행
    if weight_path is not None:
        weight_path = Path(weight_path)
        if not weight_path.exists():
            logger.warning(
                f"[Segmentation] weight 파일 없음: {weight_path} — DBSCAN 폴백"
            )
            labels_per_point = _fallback_dbscan(pts, cfg)
        else:
            try:
                labels_per_point = _run_pointnet2(pts, weight_path, cfg, colors=colors)
            except Exception as e:
                logger.error(
                    f"[Segmentation] PointNet++ 추론 실패: {type(e).__name__}: {e} "
                    f"— DBSCAN 폴백"
                )
                labels_per_point = _fallback_dbscan(pts, cfg)
    else:
        logger.info("[Segmentation] weight_path 없음 — DBSCAN 폴백 모드")
        labels_per_point = _fallback_dbscan(pts, cfg)

    # 가구 클래스만 필터링 후 인스턴스 분리
    segments = _extract_furniture_instances(pcd, pts, labels_per_point, cfg)

    # 클래스별 현실적 크기 필터 적용
    segments = _filter_by_class_size(segments, cfg)

    # 클래스별 최소 크기 필터 (너무 작은 조각 제거)
    segments = _filter_min_size(segments)

    # 같은 클래스의 가까운 인스턴스 병합 (쪼개진 가구 복원)
    # 수렴할 때까지 반복 (체인 연결: A-B, B-C → A-B-C)
    prev_count = len(segments) + 1
    for _ in range(5):
        if len(segments) >= prev_count:
            break
        prev_count = len(segments)
        segments = _merge_nearby_instances(segments, cfg)

    # 가구 위 작은 물체 감지 (clutter 중 높이 있는 것)
    if cfg.detect_on_furniture:
        on_furniture, replaced_clutter = _detect_on_furniture_objects(segments, cfg)
        if on_furniture:
            logger.info(f"[Segmentation] 가구 위 물체 {len(on_furniture)}개 추가 감지")
            replaced_ids = {id(s) for s in replaced_clutter}
            segments = [s for s in segments if id(s) not in replaced_ids]
            segments.extend(on_furniture)

    logger.info(f"[Segmentation] 완료 — 가구 인스턴스: {len(segments)}개")
    for seg in segments:
        logger.info(f"  {seg}")

    return segments


# ──────────────────────────────────────────────
# PointNet++ 추론
# ──────────────────────────────────────────────

def _run_pointnet2(
    pts: np.ndarray,
    weight_path: Path,
    cfg: SegmentationConfig,
    colors: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    PointNet++ 세그멘테이션 실행.

    S3DIS 학습 모델 입력 포맷:
      [x, y, z, r, g, b, norm_x, norm_y, norm_z] = 9채널
      RGB 없을 경우 [x, y, z, 0, 0, 0, norm_x, norm_y, norm_z]

    입력 포인트클라우드를 num_point(4096) 크기 블록으로 나눠
    슬라이딩 윈도우 방식으로 추론 후 전체 레이블 합산.

    Returns
    -------
    np.ndarray, shape (N,), dtype int64
        각 포인트의 클래스 레이블
    """
    import torch

    # ── 모델 로드 ──
    model = _load_pointnet2_model(weight_path, cfg)
    device = torch.device("cuda" if cfg.use_gpu and torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    logger.info(f"[Segmentation] PointNet++ 추론 디바이스: {device}")

    n_pts = len(pts)
    all_votes = np.zeros((n_pts, cfg.num_classes), dtype=np.float32)

    # ── 씬 전체 좌표 정규화 (normalized XYZ용) ──
    pts_min = pts.min(axis=0)
    pts_max = pts.max(axis=0)
    pts_range = np.where(pts_max - pts_min > 0, pts_max - pts_min, 1.0)
    pts_normalized = (pts - pts_min) / pts_range  # (N, 3), 0~1 범위

    # RGB 준비 (없으면 zeros)
    if colors is not None and len(colors) == n_pts:
        rgb = np.array(colors, dtype=np.float32)  # (N, 3), 0~1 범위
    else:
        rgb = np.zeros((n_pts, 3), dtype=np.float32)

    # 9채널 피처 벡터: [x, y, z, r, g, b, norm_x, norm_y, norm_z]
    features_9 = np.concatenate([pts, rgb, pts_normalized], axis=1).astype(np.float32)

    block_indices_list = _split_into_blocks(pts, block_size=1.0, stride=0.5)
    logger.info(f"[Segmentation] 블록 수: {len(block_indices_list)}")

    with torch.no_grad():
        for batch_start in range(0, len(block_indices_list), cfg.batch_size):
            batch_blocks = block_indices_list[batch_start: batch_start + cfg.batch_size]

            batch_data, batch_indices = _prepare_batch(
                features_9, batch_blocks, cfg.num_point
            )
            # batch_data: (B, num_point, 9)

            tensor = torch.from_numpy(batch_data).to(device)
            tensor = tensor.permute(0, 2, 1)   # (B, 9, N)

            output = model(tensor)
            # forward() 반환: (log_softmax_result, l4_points) tuple
            # log_softmax_result shape: (B, N, num_classes) — 이미 permute됨
            log_probs = output[0] if isinstance(output, tuple) else output
            # exp()로 확률 복원, shape: (B, N, num_classes)
            probs = torch.exp(log_probs).cpu().numpy()

            for b_idx, orig_indices in enumerate(batch_indices):
                # probs[b_idx]: (num_point, num_classes)
                all_votes[orig_indices] += probs[b_idx]

            processed = min(batch_start + cfg.batch_size, len(block_indices_list))
            logger.info(
                f"[Segmentation] 블록 {processed}/{len(block_indices_list)} 처리 완료"
            )

    all_labels = np.argmax(all_votes, axis=1).astype(np.int64)
    return all_labels


def _load_pointnet2_model(weight_path: Path, cfg: SegmentationConfig):
    """
    PointNet++ 모델 로드.
    yanx27/Pointnet_Pointnet2_pytorch 구조에 맞춤.
    """
    import torch
    import sys

    # models/Pointnet2 경로를 sys.path에 추가
    # run.py가 프로젝트 루트에서 실행된다 가정
    models_dir = Path(__file__).parent.parent / "models" / "Pointnet2"
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))

    try:
        from models.pointnet2_sem_seg import get_model  # type: ignore
    except ImportError as e:
        raise ImportError(
            f"PointNet++ 모델 로드 실패: {e}\n"
            "models/Pointnet2/ 폴더에 클론되어 있는지 확인하세요:\n"
            "  git clone https://github.com/yanx27/Pointnet_Pointnet2_pytorch.git models/Pointnet2"
        ) from e

    model = get_model(cfg.num_classes)

    checkpoint = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    # checkpoint 포맷 대응 (state_dict 키 이름이 다를 수 있음)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # 키에 "module." prefix 있으면 제거 (DataParallel 저장 포맷)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict, strict=False)
    logger.info(f"[Segmentation] PointNet++ weight 로드: {weight_path}")
    return model


def _split_into_blocks(
    pts: np.ndarray,
    block_size: float = 1.0,
    stride: float = 0.5,
    min_pts_in_block: int = 100,
) -> List[np.ndarray]:
    """
    XZ 평면 기준으로 포인트클라우드를 겹치는 블록으로 분할.
    (Y-up 좌표계 기준 — HoloLens / ARKit)

    Returns
    -------
    List[np.ndarray]
        각 원소는 해당 블록에 속하는 원본 포인트 인덱스 배열
    """
    x_coords = pts[:, 0]
    z_coords = pts[:, 2]

    x_min, x_max = x_coords.min(), x_coords.max()
    z_min, z_max = z_coords.min(), z_coords.max()

    blocks: List[np.ndarray] = []

    x_start = x_min
    while x_start < x_max:
        x_end = x_start + block_size
        z_start = z_min
        while z_start < z_max:
            z_end = z_start + block_size
            mask = (
                (x_coords >= x_start) & (x_coords < x_end) &
                (z_coords >= z_start) & (z_coords < z_end)
            )
            indices = np.where(mask)[0]
            if len(indices) >= min_pts_in_block:
                blocks.append(indices)
            z_start += stride
        x_start += stride

    if not blocks:
        # 블록이 하나도 없으면 전체를 하나의 블록으로
        logger.warning("[Segmentation] 블록 분할 결과 없음 — 전체를 단일 블록으로 처리")
        blocks = [np.arange(len(pts))]

    return blocks


def _prepare_batch(
    features: np.ndarray,
    block_indices_list: List[np.ndarray],
    num_point: int,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    블록 인덱스 리스트로부터 모델 입력 배치 준비.

    각 블록을 num_point 크기로 맞춤 (샘플링 또는 반복 패딩).
    XYZ 좌표는 블록 내 로컬 좌표로 정규화 (첫 3채널).

    Parameters
    ----------
    features : np.ndarray, shape (N, C)
        포인트별 피처 배열.
        C=3이면 XYZ만, C=9이면 XYZ+RGB+normXYZ

    Returns
    -------
    batch_data : np.ndarray, shape (B, num_point, C)
    batch_orig_indices : List[np.ndarray]
        각 배치 아이템의 원본 포인트 인덱스 (num_point,)
    """
    B = len(block_indices_list)
    C = features.shape[1]
    batch_data = np.zeros((B, num_point, C), dtype=np.float32)
    batch_orig_indices: List[np.ndarray] = []

    for i, orig_idx in enumerate(block_indices_list):
        block_feat = features[orig_idx]  # (M, C)
        M = len(block_feat)

        # 블록 내 로컬 XYZ 정규화 (첫 3채널 = XYZ)
        centroid_xyz = block_feat[:, :3].mean(axis=0)
        local_feat = block_feat.copy()
        local_feat[:, :3] = block_feat[:, :3] - centroid_xyz

        if M >= num_point:
            chosen = np.random.choice(M, num_point, replace=False)
        else:
            repeat = num_point // M + 1
            pool = np.tile(np.arange(M), repeat)[:num_point]
            chosen = pool

        batch_data[i] = local_feat[chosen]
        batch_orig_indices.append(orig_idx[chosen])

    return batch_data, batch_orig_indices


# ──────────────────────────────────────────────
# 회전 추정
# ──────────────────────────────────────────────

def _estimate_rotation_y(pts: np.ndarray) -> float:
    """
    XZ 평면 PCA로 가구의 주 방향 추정.

    Returns
    -------
    float
        Unity Y축 기준 회전각 (도). [-90, 90) 범위.
        가구는 180도 대칭이므로 [-90, 90)으로 정규화.
    """
    if len(pts) < 20:
        return 0.0
    try:
        from sklearn.decomposition import PCA
        xz = pts[:, [0, 2]]
        # XZ 스프레드가 균등하면(정사각형 단면) 방향 추정 의미 없음
        xz_std = xz.std(axis=0)
        if min(xz_std) < 1e-4 or max(xz_std) < 0.05:
            return 0.0
        # 두 축 비율이 1에 가까우면 방향 불확실 → 0 반환
        ratio = float(max(xz_std) / (min(xz_std) + 1e-8))
        if ratio < 1.3:
            return 0.0
        pca = PCA(n_components=1).fit(xz)
        dx, dz = pca.components_[0]
        # Unity 좌표계: Open3D X → Unity -X 이므로 dx 부호 반전
        angle_deg = float(np.degrees(np.arctan2(-dx, dz)))
        # [-90, 90) 범위로 정규화 (앞뒤 대칭)
        while angle_deg >= 90.0:
            angle_deg -= 180.0
        while angle_deg < -90.0:
            angle_deg += 180.0
        return round(angle_deg, 2)
    except Exception:
        return 0.0


# ──────────────────────────────────────────────
# 폴백: DBSCAN 기반 클러스터링
# ──────────────────────────────────────────────


# ──────────────────────────────────────────────
# 기하학 기반 재분류 (DBSCAN 폴백 모드용)
# ──────────────────────────────────────────────

def _classify_from_geometry(extent: np.ndarray) -> int:
    """
    바운딩박스 크기로 가구 종류 추정 (DBSCAN 폴백 모드용).

    PointNet++ 없이 DBSCAN만 쓸 때 모든 클러스터가 clutter(12)로 분류됨.
    bbox 비율로 chair/table/sofa/bookcase를 구분해 파라메트릭 재구성에 활용.

    Parameters
    ----------
    extent : np.ndarray  [W, H, D] — Y축이 높이

    Returns
    -------
    int : S3DIS 클래스 ID (7=table, 8=chair, 9=sofa, 10=bookcase, 12=clutter)
    """
    h         = float(extent[1])           # 높이 (Y)
    dims      = sorted([float(extent[0]), float(extent[2])])
    horiz_min = dims[0]                    # 수평 단축
    horiz_max = dims[1]                    # 수평 장축
    thin_dim  = min(float(extent[0]), float(extent[2]))  # 가장 얇은 수평 치수

    # TV: 극단적으로 얇음 (depth < 0.15m) + 화면 폭 ≥ 0.4m
    if thin_dim < 0.15 and horiz_max >= 0.40:
        return CLASS_TV

    # 침대: 낮고(≤0.65m) 넓음 (긴 폭 ≥1.4m, 단축 ≥0.85m)
    # h≤0.65로 소파와 구분 (소파 등받이 포함 총 높이는 0.80m+)
    if h <= 0.65 and horiz_max >= 1.4 and horiz_min >= 0.85:
        return CLASS_BED

    # 옷장: 매우 높음(≥1.6m) + 충분한 깊이(≥0.40m)
    # wardrobe는 bookcase보다 깊음 (horiz_min ≥ 0.40)
    if h >= 1.6 and horiz_min >= 0.40 and horiz_max <= 2.5:
        return CLASS_WARDROBE

    # 소파: 등받이 포함 중간 높이(0.80~1.05m), 넓고(≥1.5m) 깊음(≥0.80m)
    # horiz_min≥0.80으로 책상 깊이(0.6~0.75m)와 구분
    if 0.80 <= h <= 1.05 and horiz_max >= 1.5 and horiz_min >= 0.80:
        return 9   # sofa

    # 책상: 테이블 높이(0.65~0.95m), 넓은 폭(1.3~2.5m)
    # 1.3m 하한으로 소형 식탁(1.0~1.2m)과 구분, sofa 이후 체크
    if 0.65 <= h <= 0.95 and 1.3 <= horiz_max <= 2.5:
        return CLASS_DESK

    # 테이블: 테이블 높이(0.60~0.85m), 중간 폭(≥0.60m)
    # h≤0.85로 의자 등받이 포함 높이(0.85~1.3m)와 구분
    if 0.60 <= h <= 0.85 and horiz_max >= 0.60:
        return 7   # table

    # 의자: 적당한 높이, 작은 수평 크기
    if (0.55 <= h <= 1.3 and
            0.30 <= horiz_max <= 0.90 and
            0.25 <= horiz_min <= 0.75):
        return 8   # chair

    # 책장/캐비닛: 높고(≥1.0m) 얕은 깊이(≤0.60m)
    if h >= 1.0 and horiz_min <= 0.60:
        return 10  # bookcase

    return 12  # clutter


# ──────────────────────────────────────────────
# 클래스별 현실적 크기 제약 필터
# ──────────────────────────────────────────────

def _get_default_size_limits() -> dict:
    """
    클래스별 현실적인 최대 크기 (미터).
    이 범위를 벗어나면 잘못 분류된 것으로 판단.
    {class_id: (max_w, max_h, max_d)}
    """
    return {
        7:  (3.0, 1.2, 2.5),   # table  — 폭3m, 높1.2m, 깊2.5m
        8:  (1.0, 1.5, 1.0),   # chair  — 1m×1.5m×1m
        9:  (3.0, 1.2, 1.5),   # sofa   — 폭3m, 높1.2m, 깊1.5m
        10: (2.5, 2.5, 0.8),   # bookcase — 폭2.5m, 높2.5m, 깊0.8m
        11: (4.0, 2.5, 0.5),   # board  — 칠판/화이트보드
        12: (2.5, 1.8, 2.5),   # clutter — 높이 1.8m 초과면 벽으로 판단
        3:  (3.0, 3.0, 3.0),   # beam
        4:  (1.0, 3.0, 1.0),   # column
        # 신규 확장 클래스
        20: (2.5, 0.9, 2.5),   # bed    — 싱글~킹사이즈
        21: (3.0, 2.5, 0.15),  # tv     — depth < 15cm
        22: (2.5, 2.5, 0.9),   # wardrobe — 깊이 45~90cm
        23: (2.5, 1.2, 1.5),   # desk   — 폭2.5m, 높1.2m
    }


def _filter_by_class_size(
    segments: List[FurnitureSegment],
    cfg: SegmentationConfig,
) -> List[FurnitureSegment]:
    """
    클래스별 현실적 크기 범위를 벗어난 인스턴스 제거.

    예: chair인데 폭이 2m → 벽이 잘못 chair로 분류된 것
    """
    limits = cfg.class_size_limits or _get_default_size_limits()
    filtered = []
    for seg in segments:
        limit = limits.get(seg.class_id)
        if limit is None:
            filtered.append(seg)
            continue

        max_w, max_h, max_d = limit
        w, h, d = seg.bbox_size[0], seg.bbox_size[1], seg.bbox_size[2]

        # Y축(높이)은 반드시 max_h와 직접 비교
        # 수평 두 축(X,Z)은 정렬해서 max_w, max_d와 비교
        height_ok = h <= max_h * 1.2
        horiz_dims = sorted([w, d], reverse=True)
        horiz_limits = sorted([max_w, max_d], reverse=True)
        horiz_ok = all(dim <= lim * 1.2 for dim, lim in zip(horiz_dims, horiz_limits))
        ok = height_ok and horiz_ok
        if ok:
            filtered.append(seg)
        else:
            reason = "높이 초과" if not height_ok else "수평 크기 초과"
            logger.info(
                f"[Segmentation] {reason}으로 제거 ({seg.label}_{seg.instance_id}: "
                f"{w:.2f}×{h:.2f}×{d:.2f}m, 한계={max_w}×{max_h}×{max_d}m)"
            )

    n_removed = len(segments) - len(filtered)
    if n_removed > 0:
        logger.info(f"[Segmentation] 클래스 크기 필터: {n_removed}개 제거")
    return filtered


# ──────────────────────────────────────────────
# 가구 위 작은 물체 감지
# ──────────────────────────────────────────────

def _detect_on_furniture_objects(
    segments: List[FurnitureSegment],
    cfg: SegmentationConfig,
) -> Tuple[List[FurnitureSegment], List[FurnitureSegment]]:
    """
    clutter 인스턴스 중 다른 가구의 상단에 올려진 작은 물체를 감지.

    전략:
    - clutter 인스턴스의 Y 중심이 on_furniture_min_height 이상이고
      다른 가구의 bbox 상단 근처에 있으면 가구 위 물체로 판단
    - 라벨을 'on_{furniture}' 로 변경하여 Unity에서 별도 처리 가능하게 함

    Returns
    -------
    (on_furniture, replaced_clutter)
        on_furniture     : 새 라벨이 붙은 세그먼트 목록
        replaced_clutter : 대체된 원본 clutter 세그먼트 목록 (제거 대상)
    """
    # clutter가 아닌 가구들 (책상, 소파 등 — 다른 물건이 올려질 수 있는 것)
    furniture_segs = [s for s in segments if s.class_id in (7, 9, 10, 11)]  # table, sofa, bookcase, board
    clutter_segs   = [s for s in segments if s.class_id == 12]  # clutter

    if not furniture_segs or not clutter_segs:
        return [], []

    on_furniture: List[FurnitureSegment] = []
    replaced_clutter: List[FurnitureSegment] = []

    for clutter in clutter_segs:
        c_center  = clutter.center          # [x, y, z]
        c_size    = clutter.bbox_size       # [w, h, d]
        c_bottom  = c_center[1] - c_size[1] / 2  # 물체 하단 Y
        c_max_dim = float(c_size.max())

        # 높이 기준 이하 물체는 가구 위로 보지 않음
        if c_center[1] < cfg.on_furniture_min_height:
            continue

        # 너무 크면 독립 가구 → 스킵
        if c_max_dim > cfg.on_furniture_max_dim:
            continue

        for furn in furniture_segs:
            f_top   = furn.center[1] + furn.bbox_size[1] / 2  # 가구 상단 Y
            f_left  = furn.center[0] - furn.bbox_size[0] / 2
            f_right = furn.center[0] + furn.bbox_size[0] / 2
            f_front = furn.center[2] - furn.bbox_size[2] / 2
            f_back  = furn.center[2] + furn.bbox_size[2] / 2

            # 가구 상단과 clutter 하단의 Y 거리
            y_gap = abs(c_bottom - f_top)

            # XZ 평면에서 가구 bbox 안에 있는지
            cx, cz = c_center[0], c_center[2]
            in_xz = (f_left - 0.1 <= cx <= f_right + 0.1 and
                     f_front - 0.1 <= cz <= f_back + 0.1)

            # Y 거리 10cm 이내 + XZ 평면 안에 있으면 가구 위 물체
            if y_gap < 0.10 and in_xz:
                new_seg = FurnitureSegment(
                    label=f"on_{furn.label}",   # 예: on_table, on_bookcase
                    class_id=12,
                    instance_id=clutter.instance_id,
                    pcd=clutter.pcd,
                    center=clutter.center.copy(),
                    bbox_size=clutter.bbox_size.copy(),
                    n_points=clutter.n_points,
                )
                on_furniture.append(new_seg)
                replaced_clutter.append(clutter)  # 원본 clutter는 제거 대상으로 추적
                logger.info(
                    f"[Segmentation] 가구 위 물체 감지: {new_seg.label} "
                    f"(크기={c_max_dim:.2f}m, {furn.label} 위)"
                )
                break  # 하나의 가구에만 매칭

    return on_furniture, replaced_clutter



# ──────────────────────────────────────────────
# 가까운 인스턴스 병합
# ──────────────────────────────────────────────



def _bbox_gap_dist(
    a_center: np.ndarray, a_size: np.ndarray,
    b_center: np.ndarray, b_size: np.ndarray,
) -> float:
    """
    두 AABB(axis-aligned bounding box) 사이의 최소 간격(gap) 거리.
    겹치거나 맞닿아 있으면 0.0, 떨어져 있으면 양수.
    center 거리와 달리 큰 물체의 부품 간 거리를 정확히 측정.
    """
    a_min = a_center - a_size / 2.0
    a_max = a_center + a_size / 2.0
    b_min = b_center - b_size / 2.0
    b_max = b_center + b_size / 2.0
    dx = max(0.0, float(a_min[0] - b_max[0]), float(b_min[0] - a_max[0]))
    dy = max(0.0, float(a_min[1] - b_max[1]), float(b_min[1] - a_max[1]))
    dz = max(0.0, float(a_min[2] - b_max[2]), float(b_min[2] - a_max[2]))
    return float(np.sqrt(dx**2 + dy**2 + dz**2))


def _filter_min_size(segments: List[FurnitureSegment]) -> List[FurnitureSegment]:
    """
    클래스별 최소 크기 미만 인스턴스 제거.
    쪼개진 조각(다리 하나, 등받이 일부 등)을 걸러냄.
    """
    # {class_id: (min_w, min_h, min_d)} — 세 축 중 최대가 이 값 이상이어야 함
    MIN_SIZES = {
        8:  0.18,   # chair: 최소 18cm (다리 클러스터도 통과)
        7:  0.25,   # table: 최소 25cm
        9:  0.30,   # sofa: 최소 30cm
        10: 0.20,   # bookcase: 최소 20cm
        12: 0.15,   # clutter: 최소 15cm
        20: 0.80,   # bed: 최소 80cm
        21: 0.30,   # tv: 최소 30cm
        22: 0.40,   # wardrobe: 최소 40cm
        23: 0.50,   # desk: 최소 50cm
    }
    filtered = []
    for seg in segments:
        min_dim = MIN_SIZES.get(seg.class_id, 0.10)
        # 수평(X,Z) 최대 크기 기준
        horiz_max = max(float(seg.bbox_size[0]), float(seg.bbox_size[2]))
        if horiz_max >= min_dim:
            filtered.append(seg)
        else:
            logger.info(
                f"[Segmentation] 최소 크기 미만 제거: {seg.label}_{seg.instance_id} "
                f"(수평최대={horiz_max:.2f}m < {min_dim}m)"
            )
    n_removed = len(segments) - len(filtered)
    if n_removed > 0:
        logger.info(f"[Segmentation] 최소 크기 필터: {n_removed}개 제거")
    return filtered

def _merge_nearby_instances(
    segments: List[FurnitureSegment],
    cfg: SegmentationConfig,
    merge_dist: float = 0.60,
) -> List[FurnitureSegment]:
    """
    같은 클래스의 인스턴스 중 bbox 중심 거리가 merge_dist 이내인 것을 병합.

    PointNet++가 의자를 좌석/다리/등받이로 쪼개는 문제 해결.
    병합 후 포인트를 합치고 bbox를 재계산.
    반복 수행으로 체인 연결(A-B, B-C → A-B-C) 처리.
    대형 가구(sofa, bookcase)는 merge_dist를 크게 적용.
    """
    # 대형 가구는 부품 간 거리가 멀어도 같은 물체일 수 있음
    # sofa: 등받이/쿠션/팔걸이, bookcase: 선반 사이 공간
    LARGE_FURNITURE_MERGE_DIST = 1.20

    if not segments:
        return segments

    merged = []
    used = set()

    for i, seg_a in enumerate(segments):
        if i in used:
            continue
        # 같은 클래스에서 가까운 것들 찾기
        group = [seg_a]
        used.add(i)

        for j, seg_b in enumerate(segments):
            if j in used or j <= i:
                continue
            if seg_b.class_id != seg_a.class_id:
                continue

            # bbox 간 최소 거리 계산 (center 거리가 아닌 면 간 거리)
            # 두 bbox가 겹치거나 붙어있으면 0, 떨어져있으면 양수
            gap = _bbox_gap_dist(seg_a.center, seg_a.bbox_size,
                                 seg_b.center, seg_b.bbox_size)

            # 대형 가구: bbox gap 기준 (최대 0.5m 떨어져도 병합)
            # 일반 가구: center 거리 기준 (기존 merge_dist)
            if seg_a.class_id in cfg.large_furniture_ids:
                should_merge = gap <= 0.50
                logger.debug(
                    f"[Segmentation] merge check: {seg_a.label}_{seg_a.instance_id} "
                    f"vs {seg_b.label}_{seg_b.instance_id}: bbox_gap={gap:.3f}m, "
                    f"merge={should_merge}"
                )
            else:
                dist = float(np.linalg.norm(seg_a.center - seg_b.center))
                should_merge = dist <= merge_dist

            if should_merge:
                group.append(seg_b)
                used.add(j)

        if len(group) == 1:
            merged.append(seg_a)
            continue

        # 병합: 포인트클라우드 합치기
        combined_pcd = o3d.geometry.PointCloud()
        all_pts = []
        all_cols = []
        all_norms = []
        for s in group:
            all_pts.append(np.asarray(s.pcd.points))
            if s.pcd.has_colors():
                all_cols.append(np.asarray(s.pcd.colors))
            if s.pcd.has_normals():
                all_norms.append(np.asarray(s.pcd.normals))

        combined_pts = np.vstack(all_pts)
        combined_pcd.points = o3d.utility.Vector3dVector(combined_pts)
        if all_cols and len(all_cols) == len(group):
            combined_pcd.colors = o3d.utility.Vector3dVector(np.vstack(all_cols))
        if all_norms and len(all_norms) == len(group):
            combined_pcd.normals = o3d.utility.Vector3dVector(np.vstack(all_norms))

        bbox = combined_pcd.get_axis_aligned_bounding_box()
        # 병합 후 합쳐진 포인트로 회전 재추정
        rotation_y = _estimate_rotation_y(combined_pts)
        new_seg = FurnitureSegment(
            label=seg_a.label,
            class_id=seg_a.class_id,
            instance_id=seg_a.instance_id,
            pcd=combined_pcd,
            center=np.asarray(bbox.get_center()),
            bbox_size=np.asarray(bbox.get_extent()),
            n_points=len(combined_pts),
            rotation_y=rotation_y,
        )
        merged.append(new_seg)
        logger.info(
            f"[Segmentation] 인스턴스 병합: {seg_a.label} "
            f"{len(group)}개 → 1개 ({len(combined_pts)}포인트)"
        )

    return merged

def _fallback_dbscan(
    pts: np.ndarray,
    cfg: SegmentationConfig,
) -> np.ndarray:
    """
    PointNet++ weight 없을 때의 폴백 방법.
    DBSCAN으로 기하학적 클러스터를 나누고
    클러스터를 'otherfurniture'(19)로 임시 레이블링.

    주의: 이 모드에서는 클래스 구분이 되지 않음.
    정확한 세그멘테이션을 위해 pretrained weight 사용을 권장.
    """
    from sklearn.cluster import DBSCAN

    logger.warning(
        "[Segmentation] DBSCAN 폴백 모드 — 클래스 구분 없이 클러스터만 분리됩니다. "
        "정확한 결과를 위해 PointNet++ pretrained weight를 사용하세요."
    )

    # DBSCAN은 포인트 수가 많으면 느리므로 다운샘플
    max_pts_for_dbscan = 50_000
    if len(pts) > max_pts_for_dbscan:
        sample_idx = np.random.choice(len(pts), max_pts_for_dbscan, replace=False)
        pts_sample = pts[sample_idx]
    else:
        sample_idx = np.arange(len(pts))
        pts_sample = pts

    # min_samples를 포인트 수에 비례해 동적 조정
    # 포인트가 적으면 기준을 낮춰서 클러스터를 놓치지 않도록
    dynamic_min_samples = max(
        10,
        min(cfg.fallback_min_samples, len(pts_sample) // 50),
    )
    logger.info(
        f"[Segmentation] DBSCAN 파라미터: "
        f"eps={cfg.fallback_eps}, min_samples={dynamic_min_samples} "
        f"(포인트 수: {len(pts_sample):,})"
    )

    clustering = DBSCAN(
        eps=cfg.fallback_eps,
        min_samples=dynamic_min_samples,
        n_jobs=-1,
    ).fit(pts_sample)

    sample_labels = clustering.labels_  # -1 = noise

    # 전체 포인트에 레이블 할당 (nearest neighbor 방식)
    labels = np.full(len(pts), -1, dtype=np.int64)
    labels[sample_idx] = sample_labels

    # 샘플에 없는 포인트는 가장 가까운 샘플 레이블 복사
    unsampled_mask = (labels == -1) & ~np.isin(np.arange(len(pts)), sample_idx)
    if unsampled_mask.sum() > 0:
        from scipy.spatial import KDTree
        tree = KDTree(pts_sample)
        _, nn_idx = tree.query(pts[unsampled_mask])
        labels[unsampled_mask] = sample_labels[nn_idx]

    # DBSCAN 클러스터 ID를 S3DIS 'clutter'(12)로 매핑
    # (클러스터 분리는 되지만 클래스 이름은 unknown → clutter로 처리)
    # noise(-1)는 wall(2)으로 처리 (구조물 취급)
    semantic_labels = np.where(labels >= 0, 12, 2).astype(np.int64)

    n_clusters = len(set(labels[labels >= 0]))
    logger.info(f"[Segmentation] DBSCAN 클러스터: {n_clusters}개")

    return semantic_labels


# ──────────────────────────────────────────────
# 인스턴스 추출
# ──────────────────────────────────────────────

def _extract_furniture_instances(
    pcd: o3d.geometry.PointCloud,
    pts: np.ndarray,
    labels: np.ndarray,
    cfg: SegmentationConfig,
) -> List[FurnitureSegment]:
    """
    세그멘테이션 레이블에서 가구 클래스만 추출 후
    DBSCAN으로 같은 클래스 내 개별 오브젝트 분리.

    필터링:
    - 최소 포인트 수 (instance_cluster_min_pts)
    - 최소 물체 크기 (min_bbox_volume, min_bbox_max_dim)
    - 최대 높이 비율 (max_height_ratio) — 벽/창문 반사 제거
    - 최대 인스턴스 수 (max_instances) — 처리 시간 제어
    """
    from sklearn.cluster import DBSCAN  # 루프 밖에서 한 번만 임포트

    segments: List[FurnitureSegment] = []
    pcd_colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    # 방 높이 추정 (전체 포인트의 Y 범위)
    # 벽이 없거나 포인트가 적어도 최소 2.0m 보장 (실내 공간 기준)
    raw_height  = float(pts[:, 1].max() - pts[:, 1].min()) if len(pts) > 0 else 3.0
    room_height = max(raw_height, 2.0)

    for class_id in cfg.target_class_ids:
        class_mask = labels == class_id
        if class_mask.sum() < cfg.instance_cluster_min_pts:
            continue

        class_pts = pts[class_mask]
        class_pcd_indices = np.where(class_mask)[0]
        class_name = SCANNET_CLASSES.get(class_id, f"class_{class_id}")

        # 같은 클래스 내 인스턴스 분리 (DBSCAN)
        # 큰 가구(sofa, bookcase)는 eps를 크게 → 조각 분리 방지
        eps = (cfg.large_furniture_eps
               if class_id in cfg.large_furniture_ids
               else cfg.instance_cluster_eps)
        clustering = DBSCAN(
            eps=eps,
            min_samples=cfg.instance_cluster_min_pts,
        ).fit(class_pts)

        instance_labels = clustering.labels_
        unique_instances = set(instance_labels[instance_labels >= 0])

        for inst_id, inst_label in enumerate(sorted(unique_instances)):
            inst_mask = instance_labels == inst_label
            if inst_mask.sum() < cfg.instance_cluster_min_pts:
                continue

            inst_pts = class_pts[inst_mask]
            inst_orig_indices = class_pcd_indices[inst_mask]

            # 인스턴스 PointCloud 생성
            inst_pcd = o3d.geometry.PointCloud()
            inst_pcd.points = o3d.utility.Vector3dVector(inst_pts.astype(np.float64))
            if pcd_colors is not None:
                inst_pcd.colors = o3d.utility.Vector3dVector(
                    pcd_colors[inst_orig_indices]
                )

            if pcd.has_normals():
                pcd_normals = np.asarray(pcd.normals)
                inst_pcd.normals = o3d.utility.Vector3dVector(
                    pcd_normals[inst_orig_indices]
                )

            # 바운딩박스
            bbox = inst_pcd.get_axis_aligned_bounding_box()
            extent = np.asarray(bbox.get_extent())   # [W, H, D]
            center = np.asarray(bbox.get_center())

            # ── 품질 필터 ──

            # 1. 최소 크기 필터 (1-2: 자잘한 물체 제거)
            max_dim = float(extent.max())
            volume = float(extent[0] * extent[1] * extent[2])
            if max_dim < cfg.min_bbox_max_dim:
                logger.debug(
                    f"[Segmentation] 크기 필터 제거 (max_dim={max_dim:.2f}m < "
                    f"{cfg.min_bbox_max_dim}m): {class_name}_{inst_id}"
                )
                continue
            if volume < cfg.min_bbox_volume:
                logger.debug(
                    f"[Segmentation] 부피 필터 제거 (volume={volume:.4f}m³ < "
                    f"{cfg.min_bbox_volume}m³): {class_name}_{inst_id}"
                )
                continue

            # 2. 벽/창문 반사 필터 (1-4: 높이가 방 전체에 걸치는 오브젝트 제거)
            obj_height = float(extent[1])  # Y축 = 높이
            if room_height > 0 and (obj_height / room_height) > cfg.max_height_ratio:
                logger.debug(
                    f"[Segmentation] 벽 필터 제거 "
                    f"(height_ratio={obj_height/room_height:.2f} > "
                    f"{cfg.max_height_ratio}): {class_name}_{inst_id}"
                )
                continue

            # 3. 비정상 크기 필터 — 실내 가구 최대 크기 초과 시 제거
            # 소파 최대 2.5m, 책장 최대 2.5m 가정
            max_reasonable_dim = 2.5
            if float(extent.max()) > max_reasonable_dim:
                logger.debug(
                    f"[Segmentation] 크기 초과 제거 "
                    f"(max_dim={extent.max():.2f}m > {max_reasonable_dim}m): {class_name}_{inst_id}"
                )
                continue

            # ── 기하학 기반 재분류 (DBSCAN 폴백 모드: clutter→chair/table/sofa) ──
            # PointNet++ 없이 DBSCAN만 쓸 때 모든 클러스터가 clutter(12).
            # bbox 비율로 더 구체적인 클래스로 재분류해 파라메트릭 메시를 사용.
            actual_class_id = class_id
            actual_label    = class_name
            if class_id == 12:
                reclassified = _classify_from_geometry(extent)
                if reclassified != 12:
                    actual_class_id = reclassified
                    actual_label    = SCANNET_CLASSES.get(reclassified, class_name)
                    logger.info(
                        f"[Segmentation] 기하학 재분류: {class_name}_{inst_id} "
                        f"→ {actual_label} (크기={extent.round(2).tolist()})"
                    )

            rotation_y = _estimate_rotation_y(inst_pts)
            segment = FurnitureSegment(
                label=actual_label,
                class_id=actual_class_id,
                instance_id=inst_id,
                pcd=inst_pcd,
                center=center,
                bbox_size=extent,
                n_points=len(inst_pts),
                rotation_y=rotation_y,
            )
            segments.append(segment)

    # 3. 최대 인스턴스 수 제한 (1-1: 처리 시간 제어)
    # 포인트 수 내림차순 정렬 후 상위 N개만 유지 → 큰 가구 우선
    if len(segments) > cfg.max_instances:
        segments.sort(key=lambda s: s.n_points, reverse=True)
        removed = len(segments) - cfg.max_instances
        segments = segments[:cfg.max_instances]
        logger.info(
            f"[Segmentation] 최대 인스턴스 제한 ({cfg.max_instances}개): "
            f"{removed}개 제거 (포인트 적은 것부터)"
        )

    return segments
