"""
room_export.py
--------------
HoloLens SpatialMapping 원본 메시를 Unity용으로 변환.

"현실 공간을 Unity에 그대로" 목적:
  - HoloLens가 촬영한 방 전체 메시(벽/바닥/천장/가구 포함)를
    클린업 + 최적화 후 Unity에서 바로 쓸 수 있는 room.obj로 저장.
  - furniture_layout.json에 room_mesh_file 필드로 경로 기록.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d

logger = logging.getLogger(__name__)


def export_room_mesh(
    mesh: o3d.geometry.TriangleMesh,
    output_dir: str | Path,
    max_triangles: int = 300_000,
    with_color: bool = True,
) -> Optional[Path]:
    """
    HoloLens SpatialMapping 메시 → 클린업 → Unity 좌표계 → room.obj 저장.

    Parameters
    ----------
    mesh : TriangleMesh
        pipeline.py의 _step_load 에서 읽어온 원본 HoloLens 메시
    output_dir : str | Path
        출력 디렉터리 (output/meshes/room.obj 로 저장)
    max_triangles : int
        최대 삼각형 수 (Unity 성능). 기본 30만 트라이앵글.
    with_color : bool
        HoloLens 메시에 vertex color 있을 때 보존 여부.

    Returns
    -------
    Path or None
        저장된 room.obj 경로 / 실패 시 None
    """
    output_dir = Path(output_dir)
    mesh_dir   = output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    n_tri_orig  = len(mesh.triangles)
    n_vert_orig = len(mesh.vertices)
    has_color   = mesh.has_vertex_colors()
    logger.info(
        f"[RoomExport] 원본: {n_vert_orig:,}v / {n_tri_orig:,}t"
        + (" / 컬러 있음" if has_color else " / 컬러 없음")
    )

    if n_tri_orig == 0:
        logger.warning("[RoomExport] 빈 메시 — room.obj 저장 건너뜀")
        return None

    try:
        import copy
        mesh = copy.deepcopy(mesh)

        # ── 1. 기본 클린업 ──
        mesh = _clean_mesh(mesh)

        # ── 2. 작은 분리된 조각 제거 (HoloLens 노이즈) ──
        mesh = _remove_small_components(mesh, min_fraction=0.002)

        # ── 3. 단순화 (Unity 성능) ──
        if len(mesh.triangles) > max_triangles:
            before = len(mesh.triangles)
            mesh = mesh.simplify_quadric_decimation(
                target_number_of_triangles=max_triangles
            )
            mesh = _clean_mesh(mesh)
            logger.info(
                f"[RoomExport] 단순화: {before:,} → {len(mesh.triangles):,}t"
            )

        # ── 4. Normal 재계산 ──
        mesh.compute_vertex_normals()

        # ── 5. Unity 좌표계 변환 (X 반전 + winding order 반전) ──
        mesh = _to_unity_coords(mesh)

        # ── 6. 저장 ──
        out_path    = mesh_dir / "room.obj"
        write_color = with_color and has_color
        ok = o3d.io.write_triangle_mesh(
            str(out_path),
            mesh,
            write_ascii=True,
            compressed=False,
            write_vertex_normals=True,
            write_vertex_colors=write_color,
            write_triangle_uvs=False,
            print_progress=False,
        )

        if ok:
            kb = out_path.stat().st_size / 1024
            logger.info(
                f"[RoomExport] room.obj 저장 완료: "
                f"{len(mesh.vertices):,}v / {len(mesh.triangles):,}t "
                f"/ {kb:.0f} KB"
                + (" (컬러 포함)" if write_color else "")
            )
            return out_path
        else:
            logger.error("[RoomExport] room.obj 저장 실패 (write_triangle_mesh 반환 False)")
            return None

    except Exception as exc:
        logger.error(f"[RoomExport] 예외: {type(exc).__name__}: {exc}")
        return None


# ──────────────────────────────────────────────
# 내부 유틸
# ──────────────────────────────────────────────

def _clean_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    return mesh


def _remove_small_components(
    mesh: o3d.geometry.TriangleMesh,
    min_fraction: float = 0.002,
) -> o3d.geometry.TriangleMesh:
    """
    전체 삼각형 수의 min_fraction 미만인 소형 컴포넌트를 제거.
    HoloLens 스캔에서 공중에 떠 있는 노이즈 조각을 제거하는 데 효과적.
    """
    try:
        tri_clusters, cluster_n_tri, _ = mesh.cluster_connected_triangles()
        tri_clusters   = np.asarray(tri_clusters)
        cluster_n_tri  = np.asarray(cluster_n_tri)

        total_tri = len(mesh.triangles)
        min_tri   = max(20, int(total_tri * min_fraction))

        keep_mask = cluster_n_tri[tri_clusters] >= min_tri
        n_removed = int((~keep_mask).sum())

        if n_removed > 0:
            indices = np.where(keep_mask)[0].tolist()
            mesh = mesh.select_by_index(indices)
            logger.info(
                f"[RoomExport] 소형 컴포넌트 제거: "
                f"{n_removed:,}개 삼각형 (< {min_tri}t 컴포넌트)"
            )
    except Exception as exc:
        logger.debug(f"[RoomExport] 컴포넌트 분석 스킵: {exc}")
    return mesh


def _to_unity_coords(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Open3D right-hand → Unity left-hand 변환 (X 반전 + 와인딩 반전)."""
    verts = np.asarray(mesh.vertices).copy()
    verts[:, 0] *= -1
    mesh.vertices = o3d.utility.Vector3dVector(verts)

    tris = np.asarray(mesh.triangles).copy()
    tris[:, [1, 2]] = tris[:, [2, 1]]
    mesh.triangles = o3d.utility.Vector3iVector(tris)

    if mesh.has_vertex_normals():
        norms = np.asarray(mesh.vertex_normals).copy()
        norms[:, 0] *= -1
        mesh.vertex_normals = o3d.utility.Vector3dVector(norms)
    else:
        mesh.compute_vertex_normals()

    return mesh
