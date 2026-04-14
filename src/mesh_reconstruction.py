"""
mesh_reconstruction.py
-----------------------
각 FurnitureSegment의 포인트클라우드로부터 3D 메시 생성.

재구성 전략 (3단계 폴백):
  1. Poisson Surface Reconstruction  — 포인트 충분 + 3D 형태
  2. Alpha Shape                     — Poisson 실패 또는 포인트 부족
  3. ConvexHull                      — Alpha Shape 실패
  (4. BoundingBox                    — 모든 방법 실패 시 최후 수단)

Alpha Shape 채택 이유:
  - ConvexHull/Poisson 모두 평면형(한 축=0) 입력에서 qhull 에러 발생
  - Alpha Shape + jitter 조합은 어떤 포인트클라우드에서도 안정적
  - 실제 가구 외곽 형태(볼록+오목)를 ConvexHull보다 정확히 표현

VRAM: 모든 방법 CPU 전용 → VRAM 0 사용
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import open3d as o3d

from .segmentation import FurnitureSegment

logger = logging.getLogger(__name__)


@dataclass
class MeshConfig:
    # Poisson depth: 9 = HoloLens 노이즈 데이터에서 최적 (11은 과도한 extrapolation)
    poisson_depth: int = 9

    # CAD 라이브러리 매칭 — 위치 오류 문제로 비활성화
    use_cad_matching: bool = False
    cad_library_path: str = "cad_library"

    # 기하학적 프리미티브 피팅 (포인트 좌표 기반 — 위치 정확)
    # chair/table: 원통 다리 + 박스 상판
    # sofa: 박스 조합
    # bookcase: 박스 본체 + 선반
    use_primitive_fitting: bool = True
    primitive_classes: tuple = (7, 8, 9, 10, 12, 20, 21, 22, 23)
    # table, chair, sofa, bookcase, clutter, bed, tv, wardrobe, desk

    # density_quantile: Poisson 가짜 면 제거
    # 0.20 → 하위 20% 제거 (저밀도 extrapolation 아티팩트 제거)
    density_quantile: float = 0.20

    # 가구당 최대 삼각형 수 — Unity 성능 고려
    # 8K × 20개 = 16만 트라이앵글 (게임 씬 기준 허용 범위)
    simplify_target_triangles: Optional[int] = 8_000

    min_points_for_poisson: int = 300
    min_points_for_reconstruction: int = 4
    re_estimate_normals: bool = True
    normal_radius: float = 0.1
    normal_max_nn: int = 30
    planar_std_threshold: float = 0.02
    planar_jitter_scale: float = 0.015

    # BPA (Ball Pivoting Algorithm) 설정
    use_bpa: bool = True
    bpa_radii_factors: tuple = (1.0, 2.0, 4.0)
    min_points_for_bpa: int = 50


@dataclass
class FurnitureMesh:
    label: str
    class_id: int
    instance_id: int
    mesh: o3d.geometry.TriangleMesh
    center: np.ndarray
    bbox_size: np.ndarray
    rotation_y: float
    n_triangles: int
    reconstruction_method: str

    @property
    def unity_name(self) -> str:
        return f"{self.label}_{self.instance_id:02d}"

    def __repr__(self) -> str:
        return (
            f"FurnitureMesh("
            f"name={self.unity_name}, "
            f"method={self.reconstruction_method}, "
            f"triangles={self.n_triangles:,}, "
            f"size={self.bbox_size.round(3).tolist()})"
        )


def reconstruct_all(
    segments: List[FurnitureSegment],
    cfg: Optional[MeshConfig] = None,
) -> List[FurnitureMesh]:
    if cfg is None:
        cfg = MeshConfig()
    if not segments:
        logger.warning("[MeshReconstruction] 입력 세그먼트가 없습니다.")
        return []
    results = []
    for i, seg in enumerate(segments):
        logger.info(
            f"[MeshReconstruction] [{i+1}/{len(segments)}] "
            f"{seg.label}_{seg.instance_id:02d} 재구성 중..."
        )
        fm = _reconstruct_single(seg, cfg)
        results.append(fm)
        logger.info(f"  → {fm}")
    logger.info(f"[MeshReconstruction] 완료: {len(results)}개 메시 생성")
    return results


def reconstruct_single(
    seg: FurnitureSegment,
    cfg: Optional[MeshConfig] = None,
) -> FurnitureMesh:
    if cfg is None:
        cfg = MeshConfig()
    return _reconstruct_single(seg, cfg)


def _reconstruct_single(seg: FurnitureSegment, cfg: MeshConfig) -> FurnitureMesh:
    """Parametric → CAD → Poisson → BPA → Alpha Shape → ConvexHull → Primitive → BBox"""
    n_pts = seg.n_points

    # STEP 0a: 파라메트릭 피팅 — chair(8) / table(7) 우선 적용
    # HoloLens로 다리가 스캔되지 않아도 항상 다리를 가진 구조체 생성.
    # Poisson보다 먼저 시도해서 'thin structure 뭉개짐' 문제를 원천 차단.
    _PARAMETRIC_FIRST = (7, 8, 20, 21, 22, 23)   # table, chair, bed, tv, wardrobe, desk
    if cfg.use_primitive_fitting and seg.class_id in _PARAMETRIC_FIRST:
        fm = _try_parametric(seg, cfg)
        if fm is not None:
            return fm

    # STEP 0b: CAD 라이브러리 매칭 (use_cad_matching=True 일 때만 실행)
    if cfg.use_cad_matching:
        fm = _try_cad(seg, cfg)
        if fm is not None:
            return fm

    # STEP 1: Poisson Surface Reconstruction — 실제 표면 형태 복원
    if n_pts >= cfg.min_points_for_poisson:
        fm = _try_poisson(seg, cfg)
        if fm is not None:
            return fm
        logger.warning(
            f"[MeshReconstruction] Poisson 실패 → BPA 시도: "
            f"{seg.label}_{seg.instance_id}"
        )

    # STEP 2: BPA (Ball Pivoting — 포인트 직접 연결, 얇은 구조 형태 보존)
    if cfg.use_bpa and n_pts >= cfg.min_points_for_bpa:
        fm = _try_bpa(seg, cfg)
        if fm is not None:
            return fm
        logger.warning(
            f"[MeshReconstruction] BPA 실패 → Alpha Shape: "
            f"{seg.label}_{seg.instance_id}"
        )

    # STEP 3: Alpha Shape
    if n_pts >= cfg.min_points_for_reconstruction:
        fm = _try_alpha_shape(seg, cfg)
        if fm is not None:
            return fm
        logger.warning(
            f"[MeshReconstruction] Alpha Shape 실패 → ConvexHull: "
            f"{seg.label}_{seg.instance_id}"
        )

        # STEP 4: ConvexHull
        fm = _try_convexhull(seg, cfg)
        if fm is not None:
            return fm
        logger.warning(
            f"[MeshReconstruction] ConvexHull 실패 → Primitive 폴백: "
            f"{seg.label}_{seg.instance_id}"
        )

    # STEP 5: 기하학적 프리미티브 피팅 — 포인트 부족 시 폴백
    # chair/table: 원통 다리 + 박스 상판
    # sofa: 박스 조합, bookcase: 박스 본체 + 선반
    if cfg.use_primitive_fitting and seg.class_id in cfg.primitive_classes:
        fm = _try_primitive(seg, cfg)
        if fm is not None:
            return fm
        logger.warning(
            f"[MeshReconstruction] Primitive 실패 → bbox 최후 폴백: "
            f"{seg.label}_{seg.instance_id}"
        )

    # STEP 6: BoundingBox — 최후 수단
    return _bbox_fallback(seg)






def _try_cad(seg: FurnitureSegment, cfg: MeshConfig) -> Optional[FurnitureMesh]:
    """
    CAD 라이브러리 매칭.
    클래스에 맞는 템플릿을 bbox 크기에 맞게 스케일/배치.
    """
    try:
        from .cad_matching import fit_cad_to_segment
        from pathlib import Path
        cad_dir = Path(cfg.cad_library_path)
        if not cad_dir.exists():
            # run.py 기준 상대경로 시도
            import os
            cad_dir = Path(os.getcwd()) / cfg.cad_library_path
        if not cad_dir.exists():
            logger.debug(f"[CAD] cad_library 폴더 없음: {cad_dir}")
            return None
        return fit_cad_to_segment(seg, cad_dir)
    except Exception as e:
        logger.debug(f"[CAD] 예외: {type(e).__name__}: {e}")
        return None

def _try_parametric(seg: FurnitureSegment, cfg: MeshConfig) -> Optional[FurnitureMesh]:
    """
    파라메트릭 메시 생성 (chair/table 전용).

    포인트 데이터에 다리가 없어도 bbox 기반으로 항상 다리를 생성.
    HoloLens 스캔에서 얇은 구조(다리 직경 ~3cm)가 누락되는 문제를 해결.
    """
    try:
        from .primitive_fitting import fit_chair_parametric, fit_table_parametric
        pts = np.asarray(seg.pcd.points, dtype=np.float64)
        if len(pts) < 10:
            return None
        if seg.class_id == 8:   # chair
            mesh = fit_chair_parametric(pts, seg.bbox_size, seg.center)
        elif seg.class_id == 7:  # table
            mesh = fit_table_parametric(pts, seg.bbox_size, seg.center)
        else:
            return None
        if mesh is None or len(mesh.triangles) == 0:
            return None
        logger.info(
            f"[MeshReconstruction] Parametric: {seg.label}_{seg.instance_id:02d} "
            f"→ {len(mesh.triangles)} triangles"
        )
        return _make_result(seg, mesh, "parametric")
    except Exception as e:
        logger.debug(f"[MeshReconstruction] parametric 예외: {type(e).__name__}: {e}")
        return None


def _try_primitive(seg: FurnitureSegment, cfg: MeshConfig) -> Optional[FurnitureMesh]:
    """
    기하학적 프리미티브 피팅.
    chair/table: 원통(다리) + 박스(상판/등받이) 조합
    sofa/bookcase: 박스 조합
    실패 시 None 반환 → Poisson 폴백
    """
    try:
        from .primitive_fitting import fit_primitive
        pts = np.asarray(seg.pcd.points, dtype=np.float64)
        mesh = fit_primitive(pts, seg.class_id, label=f"{seg.label}_{seg.instance_id}")
        if mesh is None or len(mesh.triangles) == 0:
            return None

        # Unity 좌표계 변환 (X축 반전)은 export 단계에서 처리하므로 여기선 패스
        return _make_result(seg, mesh, "primitive")
    except Exception as e:
        logger.debug(f"[MeshReconstruction] primitive 예외: {type(e).__name__}: {e}")
        return None

def _try_poisson(seg: FurnitureSegment, cfg: MeshConfig) -> Optional[FurnitureMesh]:
    try:
        pcd = _fix_planar(seg.pcd, cfg)

        # ── Normal 추정: 가구 중심을 향해 방향 통일 ──
        # orient_normals_consistent_tangent_plane 대신
        # 가구 centroid 방향으로 정렬 → Poisson 품질 대폭 향상
        if cfg.re_estimate_normals or not pcd.has_normals():
            pcd = _ensure_normals_outward(pcd, cfg)
        elif not pcd.has_normals():
            pcd = _ensure_normals(pcd, cfg)

        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=cfg.poisson_depth, linear_fit=True
        )
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            return None

        # ── 저밀도 아티팩트 제거 ──
        density_arr = np.asarray(densities)
        threshold = np.quantile(density_arr, cfg.density_quantile)
        keep = np.where(density_arr >= threshold)[0]
        mesh = mesh.select_by_index(keep)
        if len(mesh.triangles) == 0:
            return None

        # ── 핵심: 원본 포인트클라우드 bbox로 잘라내기 ──
        # Poisson은 항상 bbox 밖으로 extrapolate함 (바닥 아래, 벽 쪽으로)
        # 원본 PCD bbox + 여유(5cm)로 잘라내어 불필요한 면 제거
        pcd_bbox = seg.pcd.get_axis_aligned_bounding_box()
        pcd_bbox_min = np.asarray(pcd_bbox.get_min_bound())
        pcd_bbox_max = np.asarray(pcd_bbox.get_max_bound())
        margin = 0.05  # 5cm 여유
        crop_bbox = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=pcd_bbox_min - margin,
            max_bound=pcd_bbox_max + margin,
        )
        mesh = mesh.crop(crop_bbox)
        if len(mesh.triangles) == 0:
            return None

        mesh = _clean_mesh(mesh)

        if (
            cfg.simplify_target_triangles is not None
            and len(mesh.triangles) > cfg.simplify_target_triangles
        ):
            mesh = mesh.simplify_quadric_decimation(
                target_number_of_triangles=cfg.simplify_target_triangles
            )
            logger.info(f"[MeshReconstruction] 단순화 → {len(mesh.triangles):,} triangles")

        return _make_result(seg, mesh, "poisson")

    except Exception as e:
        logger.debug(f"[MeshReconstruction] Poisson 예외: {type(e).__name__}")
        return None




def _try_bpa(seg: FurnitureSegment, cfg: MeshConfig) -> Optional[FurnitureMesh]:
    """
    Ball Pivoting Algorithm (BPA) 메시 재구성.

    Poisson과의 차이:
    - Poisson: 포인트 없는 영역도 smooth하게 보간 → 가짜 면 생성
    - BPA: 포인트가 있는 곳만 삼각형 생성 → 형태 충실, 포인트 없으면 구멍

    의자 다리, 책상 다리 등 얇은 구조에서 Poisson보다 형태 보존이 우수.
    포인트 밀도가 불균일해도 multi-scale radius로 어느 정도 대응.
    """
    try:
        pcd = seg.pcd
        if cfg.re_estimate_normals or not pcd.has_normals():
            pcd = _ensure_normals(pcd, cfg)

        pts = np.asarray(pcd.points)
        if len(pts) < cfg.min_points_for_bpa:
            return None

        # 평균 포인트 간격 계산 → BPA 반경 결정
        distances = pcd.compute_nearest_neighbor_distance()
        avg_dist = float(np.mean(distances))
        if avg_dist <= 0 or not np.isfinite(avg_dist):
            avg_dist = 0.02  # 기본값 2cm

        # Multi-scale radius: 평균 간격의 N배로 설정
        # 작은 반경 → 얇은 구조 (다리) 포착
        # 큰 반경 → 넓은 표면 (상판, 등받이) 포착
        radii = [avg_dist * f for f in cfg.bpa_radii_factors]
        radii = sorted(set(max(r, 0.005) for r in radii))  # 최소 5mm

        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd, o3d.utility.DoubleVector(radii)
        )

        if len(mesh.triangles) < 10:
            return None

        mesh = _clean_mesh(mesh)
        if len(mesh.triangles) == 0:
            return None

        # BPA는 단순화 신중하게 — 이미 포인트 수 기반이라 과단순화 방지
        if (
            cfg.simplify_target_triangles is not None
            and len(mesh.triangles) > cfg.simplify_target_triangles
        ):
            mesh = mesh.simplify_quadric_decimation(
                target_number_of_triangles=cfg.simplify_target_triangles
            )

        logger.info(
            f"[MeshReconstruction] BPA: radii={[round(r,3) for r in radii]}, "
            f"triangles={len(mesh.triangles)}"
        )
        return _make_result(seg, mesh, "bpa")

    except Exception as e:
        logger.debug(f"[MeshReconstruction] BPA 예외: {type(e).__name__}: {e}")
        return None

def _try_alpha_shape(seg: FurnitureSegment, cfg: MeshConfig) -> Optional[FurnitureMesh]:
    """
    Alpha Shape 재구성.
    jitter로 평면형 보정 후 alpha를 bbox 대각선 비율로 자동 탐색.
    """
    try:
        pts = _jitter_planar(np.asarray(seg.pcd.points).copy(), cfg)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=cfg.normal_radius, max_nn=cfg.normal_max_nn
            )
        )

        bbox = pcd.get_axis_aligned_bounding_box()
        diag = float(np.linalg.norm(np.asarray(bbox.get_extent())))
        if diag < 1e-6:
            return None

        for ratio in [0.25, 0.15, 0.10, 0.05, 0.03]:
            alpha = max(diag * ratio, 0.01)
            try:
                mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
                    pcd, alpha=alpha
                )
                if len(mesh.triangles) > 10:
                    mesh.compute_vertex_normals()
                    logger.info(
                        f"[MeshReconstruction] Alpha Shape: "
                        f"alpha={alpha:.3f}, triangles={len(mesh.triangles)}"
                    )
                    return _make_result(seg, mesh, "alpha_shape")
            except Exception:
                continue

        return None

    except Exception as e:
        logger.debug(f"[MeshReconstruction] Alpha Shape 예외: {type(e).__name__}")
        return None


def _try_convexhull(seg: FurnitureSegment, cfg: MeshConfig) -> Optional[FurnitureMesh]:
    try:
        pts = _jitter_planar(np.asarray(seg.pcd.points).copy(), cfg)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        hull, _ = pcd.compute_convex_hull()
        if len(hull.triangles) == 0:
            return None
        hull.compute_vertex_normals()
        logger.info(f"[MeshReconstruction] ConvexHull: triangles={len(hull.triangles)}")
        return _make_result(seg, hull, "convexhull")
    except Exception as e:
        logger.debug(f"[MeshReconstruction] ConvexHull 예외: {type(e).__name__}")
        return None


def _bbox_fallback(seg: FurnitureSegment) -> FurnitureMesh:
    """
    최후 수단: OBB(Oriented Bounding Box) 박스.
    AABB보다 가구 방향을 정확히 반영해 더 현실적으로 보임.
    """
    try:
        from .primitive_fitting import fit_obb_box
        pts = np.asarray(seg.pcd.points, dtype=np.float64)
        mesh = fit_obb_box(pts, padding=0.005)
        if len(mesh.triangles) > 0:
            logger.info(
                f"[MeshReconstruction] OBB 폴백: "
                f"{seg.label}_{seg.instance_id:02d}"
            )
            return _make_result(seg, mesh, "obb_fallback")
    except Exception:
        pass

    # OBB도 실패하면 축정렬 AABB
    MIN_DIM = 0.01
    w = max(float(seg.bbox_size[0]), MIN_DIM)
    h = max(float(seg.bbox_size[1]), MIN_DIM)
    d = max(float(seg.bbox_size[2]), MIN_DIM)
    mesh = o3d.geometry.TriangleMesh.create_box(width=w, height=h, depth=d)
    offset = seg.center - np.array([w, h, d]) / 2.0
    mesh.translate(offset.astype(np.float64))
    mesh.compute_vertex_normals()
    logger.info(
        f"[MeshReconstruction] AABB 최후 폴백: "
        f"{seg.label}_{seg.instance_id:02d} size={np.array([w,h,d]).round(3).tolist()}"
    )
    return _make_result(seg, mesh, "bbox_fallback")


# ── 유틸 ──

def _fix_planar(pcd: o3d.geometry.PointCloud, cfg: MeshConfig) -> o3d.geometry.PointCloud:
    import copy
    pts = np.asarray(pcd.points).copy()
    std = pts.std(axis=0)
    fixed = False
    for axis in range(3):
        if std[axis] < cfg.planar_std_threshold:
            pts[:, axis] += np.random.normal(0, cfg.planar_jitter_scale, len(pts))
            fixed = True
    if not fixed:
        return pcd
    pcd_fixed = copy.deepcopy(pcd)
    pcd_fixed.points = o3d.utility.Vector3dVector(pts)
    pcd_fixed.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=cfg.normal_radius, max_nn=cfg.normal_max_nn
        )
    )
    pcd_fixed.orient_normals_consistent_tangent_plane(k=30)
    return pcd_fixed


def _jitter_planar(pts: np.ndarray, cfg: MeshConfig) -> np.ndarray:
    pts = pts.copy()
    std = pts.std(axis=0)
    for axis in range(3):
        if std[axis] < cfg.planar_std_threshold:
            pts[:, axis] += np.random.normal(0, cfg.planar_jitter_scale, len(pts))
    std2 = pts.std(axis=0)
    for axis in range(3):
        if std2[axis] < 0.01:
            pts[:, axis] += np.random.normal(0, cfg.planar_jitter_scale * 2, len(pts))
    return pts


def _ensure_normals(pcd: o3d.geometry.PointCloud, cfg: MeshConfig) -> o3d.geometry.PointCloud:
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=cfg.normal_radius, max_nn=cfg.normal_max_nn
        )
    )
    pcd.orient_normals_consistent_tangent_plane(k=30)
    return pcd


def _ensure_normals_outward(
    pcd: o3d.geometry.PointCloud,
    cfg: MeshConfig,
) -> o3d.geometry.PointCloud:
    """
    Normal을 가구 표면 바깥 방향으로 정렬.

    Poisson 품질 개선 핵심:
    - 가구 중심(centroid)에서 가장 먼 방향으로 normal을 향하게 함
    - orient_normals_consistent_tangent_plane 보다 가구 단일 물체에 더 적합
    - HoloLens 데이터처럼 한쪽 면만 스캔된 경우에도 방향 일관성 보장

    Poisson은 normal이 바깥을 향할 때 closed surface를 정확히 재구성함.
    """
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=max(cfg.normal_radius, 0.12),  # 희박한 포인트에 더 넓은 탐색 반경
            max_nn=cfg.normal_max_nn,
        )
    )

    pts = np.asarray(pcd.points)
    norms = np.asarray(pcd.normals)
    centroid = pts.mean(axis=0)

    # 각 포인트에서 centroid를 향하는 벡터
    outward = pts - centroid  # (N, 3)

    # normal과 outward의 내적이 음수이면 normal을 뒤집음
    dots = (norms * outward).sum(axis=1)  # (N,)
    flip_mask = dots < 0
    norms[flip_mask] *= -1

    pcd.normals = o3d.utility.Vector3dVector(norms)
    return pcd


def _clean_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    return mesh


def _make_result(
    seg: FurnitureSegment,
    mesh: o3d.geometry.TriangleMesh,
    method: str,
) -> FurnitureMesh:
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    bbox = mesh.get_axis_aligned_bounding_box()
    return FurnitureMesh(
        label=seg.label, class_id=seg.class_id, instance_id=seg.instance_id,
        mesh=mesh,
        center=np.asarray(bbox.get_center()),
        bbox_size=np.asarray(bbox.get_extent()),
        rotation_y=seg.rotation_y,
        n_triangles=len(mesh.triangles),
        reconstruction_method=method,
    )
