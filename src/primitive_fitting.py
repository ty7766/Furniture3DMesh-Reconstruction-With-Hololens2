"""
primitive_fitting.py
--------------------
포인트클라우드에서 기하학적 프리미티브를 피팅하여
직각/직선이 보장된 깔끔한 메시를 생성.

Poisson 방식의 한계 (곡선화, 다리 잘림)를 해결하기 위해
클래스별로 다른 전략 적용:

- chair, table : 다리(원통) + 상판/등받이(박스) 조합
- sofa         : 몸통(박스) + 등받이(박스) + 팔걸이(박스)
- bookcase     : hollow 외곽(측판+상판+하판+후면판) + 선반 + 수직칸막이
- bed          : 매트리스(박스) + 헤드보드(박스) — ㄴ자 구조
- tv           : 모니터 패널(얇은 박스) + 받침대(좁은 기둥)
- wardrobe     : bookcase_hollow 유사, 더 깊음, 선반 없이 내부 빔
- desk         : 상판(넓은 박스) + 다리 4개
- clutter      : 박스 분해 또는 단일 박스
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 원통 피팅
# ──────────────────────────────────────────────

def fit_cylinder(pts: np.ndarray) -> Optional[dict]:
    """
    포인트클라우드에서 원통 파라미터 추정.
    PCA로 주축 방향 찾고 수직 평면에서 원 피팅.
    """
    if len(pts) < 8:
        return None
    try:
        pca = PCA(n_components=3).fit(pts)
        axis = pca.components_[0]

        center_3d = pts.mean(axis=0)
        u = pca.components_[1]
        v = pca.components_[2]

        # 축 방향으로 투영 제거 후 수직 평면 좌표
        proj_axis = np.dot(pts - center_3d, axis)
        perp = pts - center_3d - np.outer(proj_axis, axis)
        xy = np.stack([np.dot(perp, u), np.dot(perp, v)], axis=1)

        # 반경: 80퍼센타일 (이상치 제거)
        radii = np.linalg.norm(xy, axis=1)
        radius = float(np.percentile(radii, 80))

        # 너무 크거나 작으면 원통이 아님
        if radius < 0.005 or radius > 0.15:
            return None

        h_min = float(proj_axis.min())
        h_max = float(proj_axis.max())
        height = h_max - h_min
        if height < 0.01:
            return None

        return {
            'center': center_3d + axis * (h_min + h_max) / 2,
            'axis': axis,
            'radius': radius,
            'height': height,
            'h_min': h_min,
            'h_max': h_max,
        }
    except Exception:
        return None


def make_cylinder_mesh(cyl: dict, resolution: int = 20) -> o3d.geometry.TriangleMesh:
    """원통 파라미터로 깔끔한 원통 메시 생성.
    
    open3d create_cylinder 기본 축은 Z축이므로
    목표 축으로 회전 후 위치 이동.
    """
    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius=cyl['radius'],
        height=cyl['height'],
        resolution=resolution,
        split=4,
    )
    # create_cylinder 기본 축: Z축 (0,0,1)
    # 목표 축으로 회전
    target_axis = np.array(cyl['axis'], dtype=float)
    target_axis = target_axis / (np.linalg.norm(target_axis) + 1e-8)
    z = np.array([0.0, 0.0, 1.0])  # open3d 원통의 기본 축
    dot = np.clip(np.dot(z, target_axis), -1.0, 1.0)
    if abs(dot) < 0.999:
        rot_axis = np.cross(z, target_axis)
        rot_axis = rot_axis / (np.linalg.norm(rot_axis) + 1e-8)
        angle = np.arccos(dot)
        R = o3d.geometry.get_rotation_matrix_from_axis_angle(rot_axis * angle)
        mesh.rotate(R, center=np.zeros(3))
    mesh.translate(np.array(cyl['center']))
    return mesh


# ──────────────────────────────────────────────
# 박스 피팅
# ──────────────────────────────────────────────

def make_box_from_pts(
    pts: np.ndarray,
    padding: float = 0.005,
) -> o3d.geometry.TriangleMesh:
    """포인트 bbox로 정확한 직육면체 메시 생성"""
    mn = pts.min(axis=0) - padding
    mx = pts.max(axis=0) + padding
    size = mx - mn
    size = np.maximum(size, 0.01)  # 최소 1cm
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=float(size[0]),
        height=float(size[1]),
        depth=float(size[2]),
    )
    mesh.translate(mn)
    return mesh


def make_box_explicit(
    center: np.ndarray,
    size: np.ndarray,
    padding: float = 0.0,
) -> o3d.geometry.TriangleMesh:
    """중심과 크기로 직육면체 메시 생성"""
    s = np.maximum(size + 2 * padding, 0.01)
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=float(s[0]),
        height=float(s[1]),
        depth=float(s[2]),
    )
    mesh.translate(np.array(center) - s / 2)
    return mesh


# ──────────────────────────────────────────────
# 클래스별 피팅 전략
# ──────────────────────────────────────────────

def fit_chair(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    의자: 좌석(박스) + 등받이(박스) + 다리 4개(원통)
    전략: Y축 높이로 영역 분리 → 다리는 DBSCAN + 원통 피팅
    """
    if len(pts) < 50:
        return None

    y = pts[:, 1]
    y_min, y_max = y.min(), y.max()
    total_h = y_max - y_min
    if total_h < 0.2:
        return None

    # 좌석 높이 추정: y축 밀도에서 가장 촘촘한 수평면
    hist, edges = np.histogram(y, bins=40)
    seat_y_idx = np.argmax(hist)
    seat_y = (edges[seat_y_idx] + edges[seat_y_idx + 1]) / 2

    # 영역 분리
    leg_mask = y < (seat_y - 0.02)
    seat_mask = (y >= seat_y - 0.05) & (y <= seat_y + 0.08)
    back_mask = y > (seat_y + 0.08)

    meshes = []

    # 좌석
    if seat_mask.sum() > 20:
        meshes.append(make_box_from_pts(pts[seat_mask], padding=0.005))

    # 등받이
    if back_mask.sum() > 20:
        meshes.append(make_box_from_pts(pts[back_mask], padding=0.005))

    # 다리: DBSCAN으로 클러스터 분리 후 원통 피팅
    if leg_mask.sum() > 20:
        leg_pts = pts[leg_mask]
        db = DBSCAN(eps=0.08, min_samples=5).fit(leg_pts[:, [0, 2]])  # XZ 평면
        n_legs = 0
        for lbl in set(db.labels_[db.labels_ >= 0]):
            cluster = leg_pts[db.labels_ == lbl]
            if len(cluster) < 5:
                continue
            cyl = fit_cylinder(cluster)
            if cyl is not None:
                meshes.append(make_cylinder_mesh(cyl))
                n_legs += 1
            else:
                # 원통 피팅 실패 → 박스로 대체
                meshes.append(make_box_from_pts(cluster, padding=0.01))
                n_legs += 1

        if n_legs == 0:
            # 다리 클러스터 분리 실패 → 전체 다리 영역을 박스로
            meshes.append(make_box_from_pts(leg_pts, padding=0.005))

    if not meshes:
        return None

    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    return combined


def fit_table(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    책상: 상판(박스) + 다리 4개(원통 또는 박스)
    """
    if len(pts) < 50:
        return None

    y = pts[:, 1]
    y_max = y.max()

    # 상판: 상위 10% 높이
    top_mask = y > (y_max - 0.12)
    leg_mask = y <= (y_max - 0.12)

    meshes = []

    # 상판
    if top_mask.sum() > 20:
        meshes.append(make_box_from_pts(pts[top_mask], padding=0.005))

    # 다리
    if leg_mask.sum() > 20:
        leg_pts = pts[leg_mask]
        db = DBSCAN(eps=0.10, min_samples=5).fit(leg_pts[:, [0, 2]])
        n_legs = 0
        for lbl in set(db.labels_[db.labels_ >= 0]):
            cluster = leg_pts[db.labels_ == lbl]
            if len(cluster) < 5:
                continue
            cyl = fit_cylinder(cluster)
            if cyl is not None:
                meshes.append(make_cylinder_mesh(cyl))
            else:
                meshes.append(make_box_from_pts(cluster, padding=0.01))
            n_legs += 1

        if n_legs == 0:
            meshes.append(make_box_from_pts(leg_pts, padding=0.005))

    if not meshes:
        return None

    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    return combined


def fit_sofa(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    소파: 몸통(박스) + 등받이(박스) + 팔걸이 좌우(박스)
    Y/Z 분포 분석으로 각 부위 자동 감지.
    """
    if len(pts) < 30:
        return None

    y = pts[:, 1]
    z = pts[:, 2]
    x = pts[:, 0]
    y_max = float(y.max())
    y_min = float(y.min())
    z_min, z_max = float(z.min()), float(z.max())
    x_min, x_max = float(x.min()), float(x.max())
    total_h = y_max - y_min

    meshes = []

    if total_h < 0.3:
        # 낮은 소파 조각 → 단순 박스
        return fit_generic_box(pts)

    # 좌석면 높이: Y 히스토그램 피크
    hist, edges = np.histogram(y, bins=20)
    seat_idx = int(np.argmax(hist))
    seat_y = float((edges[seat_idx] + edges[seat_idx+1]) / 2)

    # 1. 좌석 + 몸통 (좌석 아래 포함)
    body_mask = y <= seat_y + 0.15
    if body_mask.sum() > 20:
        meshes.append(make_box_from_pts(pts[body_mask], padding=0.005))

    # 2. 등받이 (뒤쪽 + 위쪽)
    z_back_thresh = z_max - (z_max - z_min) * 0.25
    back_mask = (y > seat_y + 0.10) & (z > z_back_thresh)
    if back_mask.sum() > 15:
        meshes.append(make_box_from_pts(pts[back_mask], padding=0.005))

    # 3. 팔걸이 좌우 (X축 양 끝)
    x_width = x_max - x_min
    if x_width > 0.8:
        arm_l = x <= x_min + x_width * 0.12
        arm_r = x >= x_max - x_width * 0.12
        for arm_mask in [arm_l, arm_r]:
            arm_pts_above = (y > seat_y - 0.05) & arm_mask
            if arm_pts_above.sum() > 10:
                meshes.append(make_box_from_pts(pts[arm_pts_above], padding=0.005))

    if not meshes:
        return fit_generic_box(pts)

    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    return combined


def fit_bookcase(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    책장: 본체 외곽(박스) + 선반들(납작한 박스)
    Y축 히스토그램 로컬 피크로 선반 위치 자동 감지.
    scipy 없이 직접 피크 탐지.
    """
    if len(pts) < 20:
        return None

    y = pts[:, 1]
    y_min, y_max = y.min(), y.max()
    total_h = y_max - y_min

    # 본체 외곽
    body = make_box_from_pts(pts, padding=0.005)
    meshes = [body]

    # 높이가 너무 낮으면 선반 감지 생략
    if total_h < 0.3:
        body.compute_vertex_normals()
        return body

    # Y 히스토그램으로 선반 감지
    n_bins = max(15, int(total_h / 0.06))
    hist, edges = np.histogram(y, bins=n_bins)

    # 로컬 최대값 직접 탐지 (scipy 불필요)
    threshold = hist.max() * 0.25
    shelf_count = 0
    prev_was_peak = False
    for i in range(1, len(hist) - 1):
        is_local_max = (hist[i] >= hist[i-1] and
                        hist[i] >= hist[i+1] and
                        hist[i] >= threshold)
        if is_local_max and not prev_was_peak:
            shelf_y = (edges[i] + edges[i+1]) / 2
            shelf_mask = (y >= shelf_y - 0.05) & (y <= shelf_y + 0.05)
            if shelf_mask.sum() < 15:
                continue
            shelf_pts = pts[shelf_mask]
            shelf_w = float(shelf_pts[:,0].max() - shelf_pts[:,0].min())
            shelf_d = float(shelf_pts[:,2].max() - shelf_pts[:,2].min())
            if shelf_w < 0.08 or shelf_d < 0.04:
                continue
            meshes.append(make_box_from_pts(shelf_pts, padding=0.002))
            shelf_count += 1
            prev_was_peak = True
            if shelf_count >= 8:
                break
        else:
            prev_was_peak = False

    logger.debug(f"[Primitive] bookcase: 선반 {shelf_count}개 감지")
    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    return combined


def fit_generic_box(pts: np.ndarray) -> o3d.geometry.TriangleMesh:
    """범용: 단순 bbox 박스"""
    mesh = make_box_from_pts(pts, padding=0.005)
    mesh.compute_vertex_normals()
    return mesh


def fit_obb_box(pts: np.ndarray, padding: float = 0.005) -> o3d.geometry.TriangleMesh:
    """
    OBB(Oriented Bounding Box) 기반 방향성 박스 메시.

    AABB(축정렬 박스)와 달리 가구의 실제 방향에 맞게 회전된 박스 생성.
    XZ 평면 PCA로 수평 방향 결정, Y축은 수직 유지.

    실제 가구보다 훨씬 현실적으로 보이는 직육면체를 생성함.
    """
    if len(pts) < 10:
        return fit_generic_box(pts)

    try:
        # XZ 평면 PCA로 수평 주방향 결정
        xz = pts[:, [0, 2]]
        xz_centered = xz - xz.mean(axis=0)
        cov = np.cov(xz_centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # 주방향 (가장 큰 고유값)
        primary = eigvecs[:, np.argmax(eigvals)]  # (2,) in XZ

        # 3D 주방향 (Y=0 유지)
        primary_3d = np.array([primary[0], 0.0, primary[1]])
        primary_3d /= (np.linalg.norm(primary_3d) + 1e-8)
        secondary_3d = np.array([-primary_3d[2], 0.0, primary_3d[0]])
        up_3d = np.array([0.0, 1.0, 0.0])

        # 회전 행렬 (열: primary, up, secondary)
        R = np.column_stack([primary_3d, up_3d, secondary_3d])

        # 로컬 좌표계로 변환
        pts_local = pts @ R

        mn = pts_local.min(axis=0) - padding
        mx = pts_local.max(axis=0) + padding
        size = np.maximum(mx - mn, 0.01)

        # 박스 메시 생성 (로컬 공간)
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=float(size[0]),
            height=float(size[1]),
            depth=float(size[2]),
        )
        # 원점 이동 (로컬 공간 내 중심)
        mesh.translate(mn.astype(np.float64))

        # 로컬 → 월드 좌표 회전
        verts = np.asarray(mesh.vertices) @ R.T
        mesh.vertices = o3d.utility.Vector3dVector(verts)

        mesh.compute_vertex_normals()
        return mesh

    except Exception as e:
        logger.debug(f"[Primitive] OBB 피팅 실패, AABB 폴백: {e}")
        return fit_generic_box(pts)


# ──────────────────────────────────────────────
# 파라메트릭 메시 (포인트 없어도 항상 다리 생성)
# ──────────────────────────────────────────────

def _make_leg_cylinder(
    cx: float, cz: float,
    floor_y: float, leg_top_y: float,
    radius: float,
    resolution: int = 10,
) -> Optional[o3d.geometry.TriangleMesh]:
    """Y축 방향 원통 다리 메시 생성."""
    leg_h = leg_top_y - floor_y
    if leg_h < 0.005:
        return None
    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius=radius, height=leg_h, resolution=resolution, split=4
    )
    # create_cylinder 기본 축: Z축 → Y축으로 90도 회전
    R = o3d.geometry.get_rotation_matrix_from_xyz([-np.pi / 2, 0.0, 0.0])
    mesh.rotate(R, center=np.zeros(3))
    # 다리 중심으로 이동 (Y 중심 = floor_y + leg_h/2)
    mesh.translate(np.array([cx, floor_y + leg_h / 2.0, cz]))
    return mesh


def fit_chair_parametric(
    pts: np.ndarray,
    bbox_size: np.ndarray,
    center: np.ndarray,
) -> Optional[o3d.geometry.TriangleMesh]:
    """
    의자 파라메트릭 메시: 좌석(박스) + 등받이(박스) + 다리 4개(원통).

    HoloLens로 얇은 다리가 스캔되지 않아도 항상 다리를 생성.
    pts는 위치 정보만 사용 (좌표 범위 추출).

    좌표계 가정: Y-up, 바닥 y≈0.
    """
    if len(pts) < 10:
        return None

    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())

    W = x_max - x_min          # 폭 (X)
    D = z_max - z_min          # 깊이 (Z)
    total_h = y_max - y_min    # 가시 영역 높이

    if total_h < 0.05 or W < 0.05 or D < 0.05:
        return fit_generic_box(pts)

    # ── 바닥 추정 ──
    # 전처리 후 바닥 y≈0. 표준 의자 좌석 높이 ~0.42m.
    floor_y = max(0.0, y_min - 0.42)

    # ── 좌석 ──
    seat_h = min(0.06, total_h * 0.12)      # 6cm 고정 또는 전체 높이의 12%
    seat_bottom_y = y_min
    seat_top_y    = y_min + seat_h
    seat_mesh = make_box_explicit(
        center=np.array([(x_min + x_max) / 2,
                         seat_bottom_y + seat_h / 2,
                         (z_min + z_max) / 2]),
        size=np.array([W + 0.01, seat_h, D + 0.01]),
    )

    # ── 등받이 ──
    back_pts = pts[pts[:, 1] > seat_top_y + 0.02]
    if len(back_pts) >= 15:
        back_mesh = make_box_from_pts(back_pts, padding=0.005)
    elif y_max - seat_top_y > 0.08:
        # 포인트 없어도 표준 등받이 생성
        back_h     = y_max - seat_top_y
        back_thick = max(0.05, D * 0.18)
        back_mesh  = make_box_explicit(
            center=np.array([(x_min + x_max) / 2,
                             seat_top_y + back_h / 2,
                             z_max - back_thick / 2]),
            size=np.array([W, back_h, back_thick]),
        )
    else:
        back_mesh = None

    # ── 다리 4개 ──
    leg_r   = max(0.018, min(W, D) * 0.08)
    leg_r   = min(leg_r, 0.030)
    inset   = leg_r * 1.5      # 모서리에서 안쪽으로
    corners = [
        (x_min + inset, z_min + inset),
        (x_max - inset, z_min + inset),
        (x_min + inset, z_max - inset),
        (x_max - inset, z_max - inset),
    ]
    leg_meshes = []
    for cx, cz in corners:
        leg = _make_leg_cylinder(cx, cz, floor_y, seat_bottom_y, leg_r)
        if leg is not None:
            leg_meshes.append(leg)

    meshes = [seat_mesh]
    if back_mesh is not None:
        meshes.append(back_mesh)
    meshes.extend(leg_meshes)

    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    logger.debug(
        f"[Primitive] chair_parametric: legs={len(leg_meshes)}, "
        f"tri={len(combined.triangles)}"
    )
    return combined


def fit_table_parametric(
    pts: np.ndarray,
    bbox_size: np.ndarray,
    center: np.ndarray,
) -> Optional[o3d.geometry.TriangleMesh]:
    """
    테이블 파라메트릭 메시: 상판(박스) + 다리 4개(원통).

    HoloLens로 얇은 다리가 스캔되지 않아도 항상 다리를 생성.
    """
    if len(pts) < 10:
        return None

    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())

    W = x_max - x_min
    D = z_max - z_min

    if W < 0.05 or D < 0.05:
        return fit_generic_box(pts)

    # ── 바닥 추정 ──
    # 전처리 후 바닥 y≈0. 표준 테이블 높이 ~0.72m.
    floor_y = max(0.0, y_min - 0.72)

    # ── 상판 ──
    top_thick    = 0.05                     # 5cm 고정 상판 두께
    top_top_y    = y_max
    top_bottom_y = y_max - top_thick
    top_mesh = make_box_explicit(
        center=np.array([(x_min + x_max) / 2,
                         top_top_y - top_thick / 2,
                         (z_min + z_max) / 2]),
        size=np.array([W + 0.01, top_thick, D + 0.01]),
    )

    # ── 다리 4개 ──
    leg_r   = max(0.020, min(W, D) * 0.05)
    leg_r   = min(leg_r, 0.040)
    inset   = leg_r * 1.5
    corners = [
        (x_min + inset, z_min + inset),
        (x_max - inset, z_min + inset),
        (x_min + inset, z_max - inset),
        (x_max - inset, z_max - inset),
    ]
    leg_meshes = []
    for cx, cz in corners:
        leg = _make_leg_cylinder(cx, cz, floor_y, top_bottom_y, leg_r)
        if leg is not None:
            leg_meshes.append(leg)

    meshes = [top_mesh] + leg_meshes
    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    logger.debug(
        f"[Primitive] table_parametric: legs={len(leg_meshes)}, "
        f"tri={len(combined.triangles)}"
    )
    return combined


def fit_bookcase_hollow(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    책장 hollow shell: 측판×2 + 상판 + 하판 + 후면판 + Y 히스토그램 수평선반 + X 히스토그램 수직칸막이.
    기존 solid box 대신 thin panels 조합으로 현실적 표현.
    """
    if len(pts) < 20:
        return None

    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())

    W = x_max - x_min
    H = y_max - y_min
    D = z_max - z_min

    t = 0.02  # 판 두께 2cm
    meshes: list[o3d.geometry.TriangleMesh] = []

    # 외곽 5면 (앞면은 개방)
    # 측판 2개
    for x_pos in [x_min, x_max - t]:
        meshes.append(make_box_explicit(
            center=np.array([x_pos + t / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]),
            size=np.array([t, H, D]),
        ))
    # 상판
    meshes.append(make_box_explicit(
        center=np.array([(x_min + x_max) / 2, y_max - t / 2, (z_min + z_max) / 2]),
        size=np.array([W, t, D]),
    ))
    # 하판
    meshes.append(make_box_explicit(
        center=np.array([(x_min + x_max) / 2, y_min + t / 2, (z_min + z_max) / 2]),
        size=np.array([W, t, D]),
    ))
    # 후면판
    meshes.append(make_box_explicit(
        center=np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, z_max - t / 2]),
        size=np.array([W, H, t]),
    ))

    # 수평선반: Y 히스토그램 로컬 피크
    if H >= 0.30:
        n_bins = max(12, int(H / 0.06))
        hist, edges = np.histogram(pts[:, 1], bins=n_bins)
        threshold = hist.max() * 0.25
        prev_peak = False
        shelf_count = 0
        for i in range(1, len(hist) - 1):
            is_peak = (hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1]
                       and hist[i] >= threshold)
            if is_peak and not prev_peak:
                shelf_y = (edges[i] + edges[i + 1]) / 2
                # 상판/하판과 너무 가까우면 스킵
                if (shelf_y - y_min) < 0.05 or (y_max - shelf_y) < 0.05:
                    continue
                meshes.append(make_box_explicit(
                    center=np.array([(x_min + x_max) / 2, shelf_y, (z_min + z_max) / 2]),
                    size=np.array([W - 2 * t, t, D - t]),
                ))
                shelf_count += 1
                prev_peak = True
                if shelf_count >= 8:
                    break
            else:
                prev_peak = False
        logger.debug(f"[Primitive] bookcase_hollow: 선반 {shelf_count}개")

    # 수직칸막이: X 히스토그램 로컬 피크
    if W >= 0.40:
        n_bins_x = max(8, int(W / 0.10))
        hist_x, edges_x = np.histogram(pts[:, 0], bins=n_bins_x)
        threshold_x = hist_x.max() * 0.30
        div_count = 0
        prev_peak = False
        for i in range(1, len(hist_x) - 1):
            is_peak = (hist_x[i] >= hist_x[i - 1] and hist_x[i] >= hist_x[i + 1]
                       and hist_x[i] >= threshold_x)
            if is_peak and not prev_peak:
                div_x = (edges_x[i] + edges_x[i + 1]) / 2
                if (div_x - x_min) < 0.05 or (x_max - div_x) < 0.05:
                    continue
                meshes.append(make_box_explicit(
                    center=np.array([div_x, (y_min + y_max) / 2, (z_min + z_max) / 2]),
                    size=np.array([t, H - 2 * t, D - t]),
                ))
                div_count += 1
                prev_peak = True
                if div_count >= 4:
                    break
            else:
                prev_peak = False
        logger.debug(f"[Primitive] bookcase_hollow: 수직칸막이 {div_count}개")

    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    return combined


def fit_bed(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    침대: 매트리스(박스) + 헤드보드(tall 박스) — ㄴ자 구조.
    헤드보드 방향: 포인트 밀도가 높은 Z 끝 쪽.
    """
    if len(pts) < 20:
        return None

    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())

    W = x_max - x_min
    D = z_max - z_min

    # 매트리스: 전체 footprint, 높이 40cm
    mattress_h = min(0.40, y_max - y_min + 0.10)
    mattress = make_box_explicit(
        center=np.array([(x_min + x_max) / 2, y_min + mattress_h / 2, (z_min + z_max) / 2]),
        size=np.array([W, mattress_h, D]),
    )

    # 헤드보드 방향: Z_min vs Z_max 포인트 밀도 비교
    z_mid = (z_min + z_max) / 2
    pts_zmin_side = (pts[:, 2] < z_mid).sum()
    pts_zmax_side = (pts[:, 2] >= z_mid).sum()
    # 밀도가 높은 쪽 = 헤드보드가 있는 쪽
    if pts_zmax_side >= pts_zmin_side:
        head_z_center = z_max - 0.05
    else:
        head_z_center = z_min + 0.05

    headboard_h = max(0.60, (y_max - y_min) * 1.5)
    headboard_thick = 0.10
    headboard = make_box_explicit(
        center=np.array([(x_min + x_max) / 2,
                         y_min + headboard_h / 2,
                         head_z_center]),
        size=np.array([W, headboard_h, headboard_thick]),
    )

    combined = mattress + headboard
    combined.compute_vertex_normals()
    logger.debug(f"[Primitive] bed: tri={len(combined.triangles)}")
    return combined


def fit_tv(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    TV: 모니터 패널(얇은 박스) + 받침대(아래 중앙 좁은 기둥).
    depth < 0.15m 조건으로 분류됨.
    """
    if len(pts) < 10:
        return None

    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())

    W = x_max - x_min
    H = y_max - y_min
    D = max(z_max - z_min, 0.04)  # depth 최소 4cm

    # 패널: 상부 75%
    panel_h = H * 0.75
    panel = make_box_explicit(
        center=np.array([(x_min + x_max) / 2,
                         y_max - panel_h / 2,
                         (z_min + z_max) / 2]),
        size=np.array([W, panel_h, D]),
    )

    # 받침대: 하부 중앙, 폭 25%, 높이 = 나머지
    base_h = H * 0.25
    base_w = max(W * 0.25, 0.08)
    base = make_box_explicit(
        center=np.array([(x_min + x_max) / 2,
                         y_min + base_h / 2,
                         (z_min + z_max) / 2]),
        size=np.array([base_w, base_h, D * 1.2]),
    )

    combined = panel + base
    combined.compute_vertex_normals()
    logger.debug(f"[Primitive] tv: tri={len(combined.triangles)}")
    return combined


def fit_wardrobe(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    옷장: bookcase_hollow 유사하나 depth > 0.45m, 선반 없이 내부 빔만.
    """
    if len(pts) < 20:
        return None

    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())

    W = x_max - x_min
    H = y_max - y_min
    D = z_max - z_min

    t = 0.02  # 판 두께 2cm
    meshes: list[o3d.geometry.TriangleMesh] = []

    # 외곽 5면
    for x_pos in [x_min, x_max - t]:
        meshes.append(make_box_explicit(
            center=np.array([x_pos + t / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]),
            size=np.array([t, H, D]),
        ))
    # 상판
    meshes.append(make_box_explicit(
        center=np.array([(x_min + x_max) / 2, y_max - t / 2, (z_min + z_max) / 2]),
        size=np.array([W, t, D]),
    ))
    # 하판
    meshes.append(make_box_explicit(
        center=np.array([(x_min + x_max) / 2, y_min + t / 2, (z_min + z_max) / 2]),
        size=np.array([W, t, D]),
    ))
    # 후면판
    meshes.append(make_box_explicit(
        center=np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, z_max - t / 2]),
        size=np.array([W, H, t]),
    ))

    # 내부 수평 빔 하나 (중간 높이, 옷걸이 봉 지지용)
    beam_y = y_min + H * 0.70
    meshes.append(make_box_explicit(
        center=np.array([(x_min + x_max) / 2, beam_y, (z_min + z_max) / 2]),
        size=np.array([W - 2 * t, t, D - t]),
    ))

    # 수직 분리판 (W > 0.8m이면 중앙에 하나)
    if W > 0.80:
        meshes.append(make_box_explicit(
            center=np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]),
            size=np.array([t, H - 2 * t, D - t]),
        ))

    combined = meshes[0]
    for m in meshes[1:]:
        combined = combined + m
    combined.compute_vertex_normals()
    logger.debug(f"[Primitive] wardrobe: tri={len(combined.triangles)}")
    return combined


def fit_desk(pts: np.ndarray) -> Optional[o3d.geometry.TriangleMesh]:
    """
    책상(데스크): 상판(넓은 박스) + 다리 4개(원통).
    fit_table과 동일한 구조, 분류 조건만 다름.
    """
    return fit_table_parametric(pts, np.zeros(3), np.zeros(3))


# ──────────────────────────────────────────────
# 메인 진입점
# ──────────────────────────────────────────────

# S3DIS 클래스 ID
CLASS_CHAIR    = 8
CLASS_TABLE    = 7
CLASS_SOFA     = 9
CLASS_BOOKCASE = 10
CLASS_BOARD    = 11
CLASS_CLUTTER  = 12

# 신규 확장 클래스 ID
CLASS_BED      = 20
CLASS_TV       = 21
CLASS_WARDROBE = 22
CLASS_DESK     = 23


def fit_primitive(
    pts: np.ndarray,
    class_id: int,
    label: str = "",
) -> Optional[o3d.geometry.TriangleMesh]:
    """
    클래스에 맞는 기하학적 프리미티브 피팅.

    Parameters
    ----------
    pts : np.ndarray  (N, 3)
    class_id : int    S3DIS 클래스 ID
    label : str       로그용 레이블

    Returns
    -------
    TriangleMesh 또는 None (실패 시)
    """
    if len(pts) < 10:
        return None

    try:
        if class_id == CLASS_CHAIR:
            mesh = fit_chair(pts)
        elif class_id == CLASS_TABLE:
            mesh = fit_table(pts)
        elif class_id == CLASS_SOFA:
            mesh = fit_sofa(pts)
        elif class_id == CLASS_BOOKCASE:
            mesh = fit_bookcase_hollow(pts)
        elif class_id == CLASS_BED:
            mesh = fit_bed(pts)
        elif class_id == CLASS_TV:
            mesh = fit_tv(pts)
        elif class_id == CLASS_WARDROBE:
            mesh = fit_wardrobe(pts)
        elif class_id == CLASS_DESK:
            mesh = fit_desk(pts)
        elif class_id == CLASS_CLUTTER:
            # clutter는 단순 박스로 처리 (책상/서랍장 등 미분류 가구)
            mesh = fit_generic_box(pts)
        else:
            mesh = fit_generic_box(pts)

        if mesh is None or len(mesh.triangles) == 0:
            logger.debug(f"[Primitive] {label} 피팅 실패 → None 반환")
            return None

        logger.info(
            f"[Primitive] {label} 피팅 완료: "
            f"{len(mesh.triangles):,} triangles"
        )
        return mesh

    except Exception as e:
        logger.debug(f"[Primitive] {label} 예외: {e}")
        return None
