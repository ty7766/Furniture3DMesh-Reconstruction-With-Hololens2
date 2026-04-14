"""
preprocess.py
-------------
Open3D PointCloud 전처리 파이프라인.

논문 파이프라인 대응:
  1. NaN / Inf 제거
  2. 업샘플링 (포인트 밀도 보강) ← 논문 대응
  3. Voxel downsampling (해상도 정규화) ← 논문 Voxel 필터링
  4. Statistical outlier removal (노이즈/아웃라이어 제거) ← 논문 Voxel 필터링
  5. 바닥 / 천장 / 벽 제거
  6. Normal 추정 ← 논문 특징점 추출 대응 (PointNet++가 feature 학습)

정합(Registration)은 registration.py 참조:
  - 여러 스캔 파일 → ICP로 정합 → 단일 포인트클라우드
  - run.py --inputs scan1.ply scan2.ply scan3.ply 로 사용
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import open3d as o3d

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 설정 데이터클래스
# ──────────────────────────────────────────────

@dataclass
class PreprocessConfig:
    """
    전처리 파라미터.
    실내 공간(방 크기 ~5–10m) 기준 기본값으로 설정됨.
    """

    # 업샘플링 (논문: 해상도를 높여 점 밀도 보강)
    upsample: bool = True
    upsample_method: str = "random"   # "random": 랜덤 노이즈로 보간 / "poisson": Poisson disk
    upsample_factor: int = 2           # 포인트 수를 N배로 증가 (2 = 2배)
    upsample_noise_std: float = 0.003  # 업샘플링 노이즈 크기 (3mm)

    # Voxel downsampling
    voxel_size: float = 0.02          # 2cm: 가구 디테일 유지하면서 과도한 포인트 제거

    # Statistical outlier removal
    sor_nb_neighbors: int = 20        # 이웃 포인트 수
    sor_std_ratio: float = 2.0        # 표준편차 배율 (낮을수록 엄격)

    # Normal 추정
    normal_radius: float = 0.1        # 법선 계산 탐색 반경 (10cm)
    normal_max_nn: int = 30           # 법선 계산 최대 이웃 수

    # 바닥 제거 (선택)
    remove_floor: bool = True
    floor_distance_threshold: float = 0.02   # RANSAC 인라이어 임계값 (2cm)
    floor_height_margin: float = 0.05        # 바닥 위 5cm까지 제거

    # 천장 제거 (선택)
    remove_ceiling: bool = True
    ceiling_height_margin: float = 0.05      # 천장 아래 5cm까지 제거

    # 벽 제거 (선택) — RANSAC으로 수직 평면 감지 후 제거
    remove_walls: bool = False   # 기본 비활성화 — 실제 방 스캔 시 True로 설정
    wall_distance_threshold: float = 0.05   # 벽 인라이어 임계값 (5cm)
    wall_height_margin: float = 0.06        # 벽에서 6cm까지 제거 (margin 줄여서 가구 포인트 보호)
    wall_removal_iterations: int = 4        # 최대 4개 벽 감지 시도

    # 포인트 수 경고 임계값
    warn_if_below: int = 10_000


# ──────────────────────────────────────────────
# 공개 API
# ──────────────────────────────────────────────

def preprocess(
    pcd: o3d.geometry.PointCloud,
    cfg: Optional[PreprocessConfig] = None,
) -> o3d.geometry.PointCloud:
    """
    포인트클라우드 전처리 메인 함수.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        device_input.py에서 로드한 원본 포인트클라우드
    cfg : PreprocessConfig, optional
        전처리 파라미터 (None이면 기본값 사용)

    Returns
    -------
    o3d.geometry.PointCloud
        전처리 완료된 포인트클라우드 (normal 포함)

    Raises
    ------
    ValueError
        전처리 후 포인트가 너무 적을 때 (< 500)
    """
    if cfg is None:
        cfg = PreprocessConfig()

    n_original = len(pcd.points)
    logger.info(f"[Preprocess] 시작 — 원본 포인트: {n_original:,}개")

    # 1. NaN / Inf 제거
    pcd = _remove_invalid_points(pcd)

    # 2. 업샘플링 (논문: 해상도를 높여 점 밀도 보강)
    # Voxel 필터링 전에 적용해야 효과적
    if cfg.upsample:
        pcd = _upsample(pcd, cfg)

    # 3. Voxel downsampling (노이즈 제거 + 균일 밀도)
    pcd = _voxel_downsample(pcd, cfg.voxel_size)

    # 4. Statistical outlier removal
    pcd = _statistical_outlier_removal(pcd, cfg.sor_nb_neighbors, cfg.sor_std_ratio)

    # 4. 바닥 / 천장 제거
    if cfg.remove_floor or cfg.remove_ceiling:
        pcd = _remove_floor_ceiling(pcd, cfg)

    # 5. Normal 추정 (벽 제거 전에 필요)
    pcd = _estimate_normals(pcd, cfg.normal_radius, cfg.normal_max_nn)

    # 5-1. 벽 제거 (Normal 추정 후 RANSAC 수직 평면 감지)
    if cfg.remove_walls:
        pcd = _remove_walls(pcd, cfg)

    n_final = len(pcd.points)
    logger.info(f"[Preprocess] 완료 — 최종 포인트: {n_final:,}개 (원본 대비 {n_final/n_original*100:.1f}%)")

    if n_final < 500:
        raise ValueError(
            f"전처리 후 포인트가 너무 적습니다: {n_final}개. "
            f"voxel_size({cfg.voxel_size})를 줄이거나 스캔 범위를 확인하세요."
        )
    if n_final < cfg.warn_if_below:
        logger.warning(
            f"[Preprocess] 포인트 수 경고: {n_final}개 — "
            f"세그멘테이션 정확도가 낮을 수 있습니다."
        )

    return pcd


def mesh_to_pointcloud(
    mesh: o3d.geometry.TriangleMesh,
    cfg: Optional[PreprocessConfig] = None,
) -> o3d.geometry.PointCloud:
    """
    HoloLens Triangle Mesh → 전처리된 PointCloud 변환.

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
        device_input.load_hololens_mesh()로 로드한 메시
    cfg : PreprocessConfig, optional

    Returns
    -------
    o3d.geometry.PointCloud
        전처리 완료된 포인트클라우드
    """
    if cfg is None:
        cfg = PreprocessConfig()

    n_triangles = len(mesh.triangles)
    if n_triangles == 0:
        raise ValueError("Triangle mesh에 face가 없습니다.")

    # 면 수에 비례해 샘플링 포인트 수 결정 (최소 100K, 최대 1M)
    n_sample = int(min(max(n_triangles * 5, 100_000), 1_000_000))
    logger.info(
        f"[Preprocess] HoloLens mesh → PointCloud 샘플링: "
        f"{n_triangles:,} faces → {n_sample:,} points"
    )

    pcd = mesh.sample_points_uniformly(number_of_points=n_sample)
    return preprocess(pcd, cfg)


# ──────────────────────────────────────────────
# 내부 구현
# ──────────────────────────────────────────────



def _upsample(
    pcd: o3d.geometry.PointCloud,
    cfg: PreprocessConfig,
) -> o3d.geometry.PointCloud:
    """
    업샘플링 — 포인트 밀도 보강.

    논문 대응: 해상도를 높여 점 밀도를 보강 (Bilateral upsampling)

    전략:
    - 기존 포인트 주변에 작은 노이즈를 추가해 새 포인트 생성
    - Voxel 필터링 전에 적용 → 빈 영역을 채우고 Voxel로 균일화
    - upsample_factor=2 이면 포인트 수를 2배로 증가
    """
    import copy
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors) if pcd.has_colors() else None
    norms = np.asarray(pcd.normals) if pcd.has_normals() else None

    n_original = len(pts)
    n_add = n_original * (cfg.upsample_factor - 1)

    if n_add <= 0:
        return pcd

    # 랜덤으로 기존 포인트 선택 후 노이즈 추가
    idx = np.random.choice(n_original, n_add, replace=True)
    noise = np.random.normal(0, cfg.upsample_noise_std, (n_add, 3))
    new_pts = pts[idx] + noise

    all_pts = np.vstack([pts, new_pts])

    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(all_pts)

    if cols is not None:
        # 색상도 같이 복사 (노이즈 약간 추가)
        new_cols = cols[idx] + np.random.normal(0, 0.005, (n_add, 3))
        new_cols = np.clip(new_cols, 0, 1)
        all_cols = np.vstack([cols, new_cols])
        new_pcd.colors = o3d.utility.Vector3dVector(all_cols)

    if norms is not None:
        new_norms = norms[idx]
        all_norms = np.vstack([norms, new_norms])
        new_pcd.normals = o3d.utility.Vector3dVector(all_norms)

    logger.info(
        f"[Preprocess] 업샘플링 (x{cfg.upsample_factor}): "
        f"{n_original:,} → {len(all_pts):,}포인트"
    )
    return new_pcd

def _remove_invalid_points(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """NaN / Inf 포인트 제거"""
    pts = np.asarray(pcd.points)
    valid_mask = np.isfinite(pts).all(axis=1)
    n_removed = (~valid_mask).sum()

    if n_removed == 0:
        return pcd

    logger.info(f"[Preprocess] NaN/Inf 제거: {n_removed}개")
    pcd_clean = pcd.select_by_index(np.where(valid_mask)[0])
    return pcd_clean


def _voxel_downsample(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.geometry.PointCloud:
    """Voxel grid downsampling"""
    before = len(pcd.points)
    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
    after = len(pcd_down.points)
    logger.info(
        f"[Preprocess] Voxel downsample (size={voxel_size}m): "
        f"{before:,} → {after:,}"
    )
    return pcd_down


def _statistical_outlier_removal(
    pcd: o3d.geometry.PointCloud,
    nb_neighbors: int,
    std_ratio: float,
) -> o3d.geometry.PointCloud:
    """Statistical outlier removal"""
    before = len(pcd.points)
    pcd_clean, inlier_idx = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    after = len(pcd_clean.points)
    logger.info(
        f"[Preprocess] Statistical outlier removal: "
        f"{before:,} → {after:,} (제거: {before - after}개)"
    )
    return pcd_clean


def _remove_floor_ceiling(
    pcd: o3d.geometry.PointCloud,
    cfg: PreprocessConfig,
) -> o3d.geometry.PointCloud:
    """
    Y 좌표 임계값으로 바닥/천장 포인트를 제거.

    전략:
    - y축이 수직(up)이라 가정 (HoloLens / ARKit 모두 Y-up)
    - y_min + floor_height_margin 미만 → 바닥
    - y_max - ceiling_height_margin 초과 → 천장
    """
    pts = np.asarray(pcd.points)
    y_coords = pts[:, 1]  # Y-up 기준
    y_min, y_max = y_coords.min(), y_coords.max()
    room_height = y_max - y_min

    masks_to_remove: list[np.ndarray] = []

    if cfg.remove_floor:
        floor_threshold = y_min + cfg.floor_height_margin
        floor_mask = y_coords < floor_threshold
        n_floor = floor_mask.sum()
        if n_floor > 0:
            logger.info(f"[Preprocess] 바닥 제거: {n_floor}개 (y < {floor_threshold:.3f}m)")
            masks_to_remove.append(floor_mask)

    if cfg.remove_ceiling:
        ceiling_threshold = y_max - cfg.ceiling_height_margin
        ceiling_mask = y_coords > ceiling_threshold
        n_ceiling = ceiling_mask.sum()
        if n_ceiling > 0:
            logger.info(f"[Preprocess] 천장 제거: {n_ceiling}개 (y > {ceiling_threshold:.3f}m)")
            masks_to_remove.append(ceiling_mask)

    if not masks_to_remove:
        return pcd

    # 제거할 포인트 인덱스 합집합
    remove_mask = np.zeros(len(pts), dtype=bool)
    for m in masks_to_remove:
        remove_mask |= m

    keep_idx = np.where(~remove_mask)[0]
    pcd_filtered = pcd.select_by_index(keep_idx)

    logger.info(
        f"[Preprocess] 바닥/천장 제거 후: "
        f"{len(pts):,} → {len(pcd_filtered.points):,}"
    )
    return pcd_filtered




def _remove_walls(
    pcd: o3d.geometry.PointCloud,
    cfg: PreprocessConfig,
) -> o3d.geometry.PointCloud:
    """
    RANSAC으로 수직 벽 평면을 감지해 제거.

    전략:
    - 수직 평면(법선이 Y축과 거의 수직) = 벽
    - 반복 RANSAC으로 최대 wall_removal_iterations개 벽 제거
    - 벽에서 wall_height_margin 이내 포인트 제거
    """
    pts = np.asarray(pcd.points)
    n_before = len(pts)
    remove_mask = np.zeros(n_before, dtype=bool)
    remaining_pcd = pcd

    # 방 크기 판별 — 너무 작은 공간(방이 아님)이면 벽 제거 스킵
    pts_check = np.asarray(pcd.points)
    bbox_extent = pts_check.max(axis=0) - pts_check.min(axis=0)
    min_room_size = 2.0  # 최소 방 크기 2m — 이보다 작으면 벽 제거 안 함
    if bbox_extent.max() < min_room_size:
        logger.debug(f"[Preprocess] 벽 제거 스킵 — 공간이 너무 작음 (max_dim={bbox_extent.max():.2f}m)")
        return pcd

    for i in range(cfg.wall_removal_iterations):
        if len(remaining_pcd.points) < 100:
            break

        # RANSAC 평면 감지
        try:
            plane_model, inliers = remaining_pcd.segment_plane(
                distance_threshold=cfg.wall_distance_threshold,
                ransac_n=3,
                num_iterations=500,
            )
        except Exception:
            break

        a, b, c, d = plane_model
        normal = np.array([a, b, c])
        normal = normal / (np.linalg.norm(normal) + 1e-8)

        # 수직 평면 판별: 법선의 Y성분이 작으면 벽 (|ny| < 0.3)
        is_vertical = abs(normal[1]) < 0.3

        if not is_vertical:
            # 수평면 (바닥/천장) → 이미 제거됐거나 건너뜀
            remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)
            continue

        # 벽 포인트 + margin 내 포인트 제거
        all_pts = np.asarray(pcd.points)
        # 평면까지의 거리
        dist = np.abs(all_pts @ normal + d)
        wall_mask = dist < cfg.wall_height_margin
        n_wall = wall_mask.sum()

        # 안전 조건:
        # 1. 최소 200포인트 이상이어야 벽으로 판단
        # 2. 전체 포인트의 5% 이상이어야 벽으로 판단 (작은 테스트 박스 보호)
        # 3. 제거 후 포인트가 200개 이상 남아야 함
        n_total = n_before
        if n_wall < 200 or (n_wall / n_total) < 0.05:
            remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)
            continue
        if (n_total - remove_mask.sum() - n_wall) < 200:
            logger.debug(f"[Preprocess] 벽 제거 중단 — 남은 포인트 부족")
            break

        remove_mask |= wall_mask
        remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)
        logger.info(f"[Preprocess] 벽 제거 ({i+1}): {n_wall}개 (법선={normal.round(2)})")

    keep_idx = np.where(~remove_mask)[0]
    pcd_filtered = pcd.select_by_index(keep_idx)
    n_removed = n_before - len(pcd_filtered.points)
    if n_removed > 0:
        logger.info(f"[Preprocess] 벽 제거 완료: {n_before:,} → {len(pcd_filtered.points):,} ({n_removed}개 제거)")
    return pcd_filtered

def _estimate_normals(
    pcd: o3d.geometry.PointCloud,
    radius: float,
    max_nn: int,
) -> o3d.geometry.PointCloud:
    """
    Normal 추정.
    Poisson Surface Reconstruction에 필수이며
    방향 일관성 정렬(orient_normals_consistent_tangent_plane)까지 수행.
    """
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius,
            max_nn=max_nn,
        )
    )
    # 법선 방향 일관성 정렬 (Poisson 품질에 큰 영향)
    pcd.orient_normals_consistent_tangent_plane(k=30)
    logger.info("[Preprocess] Normal 추정 및 방향 정렬 완료")
    return pcd
