"""
unity_export.py  (v4 - HoloLens 2)
------------------------------------
FurnitureMesh 목록을 Unity 디지털 트윈용으로 export.

출력:
  output/meshes/room.obj               — 방 전체 메시 (room_export.py에서 생성)
  output/meshes/{label}_{id:02d}.obj   — 가구별 메시 (원점 기준 로컬좌표)
  output/json/furniture_layout.json    — Unity 배치 + BoxCollider 데이터

furniture_layout.json 구조:
{
  "scan_info": {
    "source": "HoloLens2",
    "total_furniture": 5,
    "room_mesh_file": "room.obj",        // 방 전체 메시 (없으면 null)
    "coordinate_system": "Y-up, left-hand (Unity)",
    "unit": "meters",
    "floor_y": -0.012,
    "with_color": true
  },
  "furniture": [
    {
      "name": "chair_00",
      "label": "chair",
      "class_id": 8,
      "instance_id": 0,
      "mesh_file": "chair_00.obj",
      "center": [x, y, z],
      "position_bottom": [x, y, z],
      "bbox_size": [w, h, d],
      "collider": { "type": "box", "center": [0, h/2, 0], "size": [w, h, d] },
      "rotation_y": 0.0,
      "n_triangles": 8000,
      "reconstruction_method": "poisson"
    }
  ]
}
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np
import open3d as o3d

from .mesh_reconstruction import FurnitureMesh
from .weight_estimation import estimate_weight

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 공개 API
# ──────────────────────────────────────────────

def export_all(
    meshes: List[FurnitureMesh],
    output_dir: str | Path = "output",
    overwrite: bool = True,
    with_color: bool = True,
    room_mesh_path: Optional[Path] = None,
) -> Path:
    """
    모든 가구 메시 + furniture_layout.json export.

    Parameters
    ----------
    with_color : bool
        vertex color가 있는 경우 OBJ에 포함 여부
    room_mesh_path : Path, optional
        room_export.py에서 생성된 room.obj 경로 (JSON에 기록용)

    Returns
    -------
    Path
        생성된 furniture_layout.json 경로
    """
    output_dir = Path(output_dir)
    mesh_dir   = output_dir / "meshes"
    json_dir   = output_dir / "json"

    _prepare_dirs(output_dir, mesh_dir, json_dir, overwrite)

    # room.obj는 room_export.py에서 이미 mesh_dir에 저장됨
    # overwrite=True 시 _prepare_dirs가 mesh_dir를 삭제하므로 재저장 불필요
    # → room_mesh_path는 JSON 기록용으로만 사용

    if not meshes:
        logger.warning("[Export] export할 가구 메시가 없습니다.")
        json_path = json_dir / "furniture_layout.json"
        _write_json(
            _build_layout_json([], room_mesh_path=room_mesh_path, with_color=with_color),
            json_path,
        )
        return json_path

    entries = []
    for mesh_obj in meshes:
        obj_path = mesh_dir / f"{mesh_obj.unity_name}.obj"
        if _export_mesh(mesh_obj, obj_path, with_color=with_color):
            entries.append(_build_entry(mesh_obj, obj_path.name))
        else:
            logger.error(f"[Export] 메시 저장 실패: {mesh_obj.unity_name}")

    floor_y = min((e["position_bottom"][1] for e in entries), default=0.0)
    layout  = _build_layout_json(
        entries,
        floor_y=floor_y,
        room_mesh_path=room_mesh_path,
        with_color=with_color,
    )
    json_path = json_dir / "furniture_layout.json"
    _write_json(layout, json_path)

    logger.info(
        f"[Export] 완료: {len(entries)}개 가구 메시 → {mesh_dir}\n"
        f"         JSON → {json_path}\n"
        f"         바닥 y: {floor_y:.4f}m"
    )
    return json_path


# ──────────────────────────────────────────────
# 내부 구현
# ──────────────────────────────────────────────

def _prepare_dirs(output_dir, mesh_dir, json_dir, overwrite):
    if overwrite:
        if mesh_dir.exists():
            shutil.rmtree(mesh_dir)
        if json_dir.exists():
            shutil.rmtree(json_dir)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)


def _export_mesh(
    mesh_obj: FurnitureMesh,
    obj_path: Path,
    with_color: bool = True,
) -> bool:
    """
    메시를 Unity 좌표계로 변환 후 바닥 중심 기준 로컬좌표 OBJ 저장.

    좌표계 변환: Open3D (Y-up, right-hand) → Unity (Y-up, left-hand)
      - vertex X *= -1
      - triangle winding order 반전
      - normal X *= -1

    피벗 = 바닥 중심 (bottom-center):
      - XZ: bbox 중심, Y: bbox 최하단
    """
    try:
        mesh = _to_unity_coords(mesh_obj.mesh)

        # 피벗을 바닥 중심으로 설정
        bbox     = mesh.get_axis_aligned_bounding_box()
        center   = np.asarray(bbox.get_center())
        bbox_min = np.asarray(bbox.get_min_bound())
        offset   = np.array([center[0], float(bbox_min[1]), center[2]])
        mesh.translate(-offset)

        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        has_colors = mesh.has_vertex_colors()
        write_colors = with_color and has_colors

        ok = o3d.io.write_triangle_mesh(
            str(obj_path), mesh,
            write_ascii=True,
            compressed=False,
            write_vertex_normals=True,
            write_vertex_colors=write_colors,
            write_triangle_uvs=False,
            print_progress=False,
        )
        if ok:
            n_tri  = len(mesh.triangles)
            n_vert = len(mesh.vertices)
            kb     = obj_path.stat().st_size / 1024
            logger.info(
                f"[Export] {obj_path.name}: {n_vert}v/{n_tri}t/{kb:.1f}KB"
                + (" (컬러)" if write_colors else "")
            )
        return bool(ok)

    except Exception as e:
        logger.error(f"[Export] {mesh_obj.unity_name} 오류: {e}")
        return False


def _to_unity_coords(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Open3D right-hand → Unity left-hand 좌표계 변환 (X축 반전)"""
    import copy
    m = copy.deepcopy(mesh)

    verts = np.asarray(m.vertices).copy()
    verts[:, 0] *= -1
    m.vertices = o3d.utility.Vector3dVector(verts)

    tris = np.asarray(m.triangles).copy()
    tris[:, [1, 2]] = tris[:, [2, 1]]
    m.triangles = o3d.utility.Vector3iVector(tris)

    if m.has_vertex_normals():
        norms = np.asarray(m.vertex_normals).copy()
        norms[:, 0] *= -1
        m.vertex_normals = o3d.utility.Vector3dVector(norms)
    else:
        m.compute_vertex_normals()

    return m


def _build_entry(mesh_obj: FurnitureMesh, obj_filename: str) -> dict:
    """JSON 항목 딕셔너리 생성"""
    center_u = mesh_obj.center.copy()
    center_u[0] *= -1  # Unity X 반전

    bbox    = mesh_obj.bbox_size
    floor_y = float(center_u[1] - bbox[1] / 2.0)

    # 무게 추정 (MRWA + Isobe + Yeow 데이터 기반)
    try:
        weight = estimate_weight(
            class_id=mesh_obj.class_id,
            bbox_size=bbox,
        )
        weight_dict = weight.to_dict()
    except Exception as e:
        logger.warning(f"[Export] 무게 추정 실패 ({mesh_obj.unity_name}): {e}")
        weight_dict = None

    entry = {
        "name":        mesh_obj.unity_name,
        "label":       mesh_obj.label,
        "class_id":    int(mesh_obj.class_id),
        "instance_id": int(mesh_obj.instance_id),
        "mesh_file":   obj_filename,
        "center":      _v3(center_u),
        "position_bottom": [
            round(float(center_u[0]), 6),
            round(floor_y, 6),
            round(float(center_u[2]), 6),
        ],
        "bbox_size": _v3(bbox),
        "collider": {
            "type":   "box",
            "center": [0.0, round(float(bbox[1]) / 2.0, 6), 0.0],
            "size":   _v3(bbox),
        },
        "rotation_y":            float(mesh_obj.rotation_y),
        "n_triangles":           int(mesh_obj.n_triangles),
        "reconstruction_method": mesh_obj.reconstruction_method,
    }
    if weight_dict is not None:
        entry["physics"] = weight_dict
    return entry


def _build_layout_json(
    entries: list,
    floor_y: float = 0.0,
    room_mesh_path: Optional[Path] = None,
    with_color: bool = True,
) -> dict:
    room_file = room_mesh_path.name if room_mesh_path else None
    return {
        "scan_info": {
            "source":            "HoloLens2",
            "total_furniture":   len(entries),
            "room_mesh_file":    room_file,
            "coordinate_system": "Y-up, left-hand (Unity)",
            "unit":              "meters",
            "floor_y":           round(floor_y, 6),
            "with_color":        with_color,
            "note": (
                "position_bottom을 Unity transform.position으로 사용하세요. "
                "room_mesh_file을 SimpleObjLoader로 로드하면 방 전체 렌더링됩니다."
            ),
        },
        "furniture": entries,
    }


def _write_json(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"[Export] JSON 저장: {path}")


def _v3(v: np.ndarray) -> list:
    return [round(float(v[0]), 6), round(float(v[1]), 6), round(float(v[2]), 6)]
