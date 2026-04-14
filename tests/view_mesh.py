"""
view_mesh.py
------------
파이프라인 출력 메시를 Open3D 뷰어로 시각 확인.

사용법:
    python tests/view_mesh.py                     # 합성 테스트 데이터로 실행 후 시각화
    python tests/view_mesh.py --input output/     # 기존 output/ 디렉터리 결과 시각화
    python tests/view_mesh.py --room-only         # room.obj만 시각화
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import open3d as o3d


def load_and_view(output_dir: Path, room_only: bool = False):
    mesh_dir  = output_dir / "meshes"
    json_path = output_dir / "json" / "furniture_layout.json"

    geometries = []

    # ── 방 전체 메시 ──
    room_obj = mesh_dir / "room.obj"
    if room_obj.exists():
        room_mesh = o3d.io.read_triangle_mesh(str(room_obj))
        if not room_mesh.has_vertex_normals():
            room_mesh.compute_vertex_normals()
        # 방 메시: 반투명 회색
        room_mesh.paint_uniform_color([0.8, 0.8, 0.8])
        geometries.append(room_mesh)
        n_vert = len(room_mesh.vertices)
        n_tri  = len(room_mesh.triangles)
        print(f"room.obj: {n_vert:,}v / {n_tri:,}t")

    if room_only:
        if not geometries:
            print("[오류] room.obj 없음")
            return
        o3d.visualization.draw_geometries(
            geometries,
            window_name="Room Mesh",
            width=1280, height=720,
        )
        return

    # ── 가구 메시 ──
    if not json_path.exists():
        print(f"[오류] JSON 없음: {json_path}")
        print("먼저 파이프라인을 실행하세요: python run.py input/SpatialMapping.obj")
        return

    with open(json_path, encoding="utf-8") as f:
        layout = json.load(f)

    furniture = layout.get("furniture", [])
    if not furniture:
        print("[경고] 가구 없음. room.obj만 시각화합니다.")
    else:
        # 가구별 색상 (클래스별로 구분)
        COLORS = [
            [0.9, 0.3, 0.3],  # red
            [0.3, 0.7, 0.3],  # green
            [0.3, 0.4, 0.9],  # blue
            [0.9, 0.7, 0.2],  # yellow
            [0.7, 0.3, 0.8],  # purple
            [0.2, 0.8, 0.8],  # cyan
        ]

        print(f"\n가구 {len(furniture)}개:")
        for i, item in enumerate(furniture):
            obj_path = mesh_dir / item["mesh_file"]
            if not obj_path.exists():
                print(f"  [{i}] {item['name']}: OBJ 없음")
                continue

            mesh = o3d.io.read_triangle_mesh(str(obj_path))
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()

            # 가구 위치 적용 (position_bottom → Unity 좌표)
            pos = item["position_bottom"]
            mesh.translate(np.array(pos, dtype=np.float64))

            color = COLORS[i % len(COLORS)]
            if not mesh.has_vertex_colors():
                mesh.paint_uniform_color(color)

            n_tri = len(mesh.triangles)
            method = item.get("reconstruction_method", "?")
            size = np.round(item.get("bbox_size", [0, 0, 0]), 2).tolist()
            print(
                f"  [{i}] {item['name']:20s} | {method:12s} | "
                f"{n_tri:5d}t | {size}"
            )

            geometries.append(mesh)

            # BoxCollider 와이어프레임 표시
            bbox_size = np.array(item["bbox_size"])
            obb_center = np.array(pos) + np.array([0, bbox_size[1] / 2, 0])
            obb = o3d.geometry.OrientedBoundingBox(
                center=obb_center,
                R=np.eye(3),
                extent=bbox_size,
            )
            obb.color = color
            geometries.append(obb)

    if not geometries:
        print("[오류] 표시할 메시 없음")
        return

    print("\n[뷰어] 조작법: 마우스 드래그=회전, 휠=줌, Ctrl+드래그=이동, Q=종료")
    o3d.visualization.draw_geometries(
        geometries,
        window_name="HoloLens → Unity 메시 미리보기",
        width=1280, height=720,
        mesh_show_back_face=True,
    )


def run_test_and_view():
    """합성 테스트 방을 생성하고 파이프라인 실행 후 시각화."""
    import shutil
    from tests.generate_test_room import generate
    from src.pipeline import Pipeline, PipelineConfig

    tmp_dir   = ROOT / "tests" / "tmp"
    ply_path  = tmp_dir / "test_room_view.ply"
    out_dir   = tmp_dir / "output_view"

    tmp_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    print("합성 테스트 방 생성 중...")
    generate(output_path=ply_path, seed=42)

    print("파이프라인 실행 중...")
    cfg = PipelineConfig(
        input_file=str(ply_path),
        output_dir=str(out_dir),
        overwrite_output=True,
        export_room=False,   # PLY 입력이라 room.obj 없음
    )
    cfg.preprocess_cfg.upsample     = False
    cfg.preprocess_cfg.remove_walls = False

    result = Pipeline(cfg).run()
    print(result.summary())

    load_and_view(out_dir)


def main():
    parser = argparse.ArgumentParser(description="메시 시각화 뷰어")
    parser.add_argument("--input", "-i", default=None,
                        help="output 디렉터리 (없으면 합성 데이터로 실행)")
    parser.add_argument("--room-only", action="store_true",
                        help="room.obj만 시각화")
    args = parser.parse_args()

    if args.input:
        load_and_view(Path(args.input), room_only=args.room_only)
    else:
        if args.room_only:
            print("[오류] --room-only는 --input과 함께 사용하세요")
            sys.exit(1)
        run_test_and_view()


if __name__ == "__main__":
    main()
