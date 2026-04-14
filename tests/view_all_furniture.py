"""
view_all_furniture.py
---------------------
HoloLens 없이 모든 가구 타입의 파라메트릭 메시를 생성 후 Open3D로 시각화.

사용법:
    python tests/view_all_furniture.py           # 모든 타입 그리드 배치
    python tests/view_all_furniture.py --type chair  # 단일 타입만
    python tests/view_all_furniture.py --no-bbox     # 바운딩박스 없이
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import open3d as o3d

from src.primitive_fitting import (
    fit_chair_parametric, fit_table_parametric,
    fit_sofa, fit_bookcase_hollow,
    fit_bed, fit_tv, fit_wardrobe, fit_desk,
)

# ──────────────────────────────────────────────
# 가구 타입 정의
# (이름, 합성 포인트 크기[W,H,D], fit 함수, 색상)
# ──────────────────────────────────────────────

FURNITURE_TYPES = [
    {
        "name":  "chair",
        "size":  np.array([0.50, 0.90, 0.50]),
        "color": [0.55, 0.35, 0.15],   # 갈색
        "fit":   lambda pts, sz: fit_chair_parametric(pts, sz, pts.mean(0)),
    },
    {
        "name":  "table",
        "size":  np.array([1.20, 0.75, 0.70]),
        "color": [0.60, 0.60, 0.60],   # 회색
        "fit":   lambda pts, sz: fit_table_parametric(pts, sz, pts.mean(0)),
    },
    {
        "name":  "sofa",
        "size":  np.array([2.00, 0.90, 0.90]),
        "color": [0.20, 0.30, 0.55],   # 남색
        "fit":   lambda pts, sz: fit_sofa(pts),
    },
    {
        "name":  "bookcase",
        "size":  np.array([0.90, 1.80, 0.35]),
        "color": [0.85, 0.78, 0.60],   # 베이지
        "fit":   lambda pts, sz: fit_bookcase_hollow(pts),
    },
    {
        "name":  "bed",
        "size":  np.array([1.60, 0.55, 2.00]),
        "color": [0.92, 0.92, 0.95],   # 흰색
        "fit":   lambda pts, sz: fit_bed(pts),
    },
    {
        "name":  "tv",
        "size":  np.array([1.20, 0.70, 0.08]),
        "color": [0.10, 0.10, 0.10],   # 검정
        "fit":   lambda pts, sz: fit_tv(pts),
    },
    {
        "name":  "wardrobe",
        "size":  np.array([1.20, 2.00, 0.60]),
        "color": [0.75, 0.60, 0.40],   # 밝은 갈색
        "fit":   lambda pts, sz: fit_wardrobe(pts),
    },
    {
        "name":  "desk",
        "size":  np.array([1.50, 0.75, 0.80]),
        "color": [0.50, 0.50, 0.55],   # 은회색
        "fit":   lambda pts, sz: fit_desk(pts),
    },
]


def _make_pts(size: np.ndarray, n: int = 300, seed: int = 0) -> np.ndarray:
    """크기 기반 합성 포인트클라우드 생성 (바닥 y=0 기준)."""
    rng = np.random.default_rng(seed)
    W, H, D = float(size[0]), float(size[1]), float(size[2])
    # 6면 표면 샘플링
    faces = []
    # XZ 상하면
    for y in [0.0, H]:
        n_face = max(10, n // 4)
        x = rng.uniform(0, W, n_face)
        z = rng.uniform(0, D, n_face)
        faces.append(np.column_stack([x, np.full(n_face, y), z]))
    # XY 전후면
    for z in [0.0, D]:
        n_face = max(10, n // 6)
        x = rng.uniform(0, W, n_face)
        y = rng.uniform(0, H, n_face)
        faces.append(np.column_stack([x, y, np.full(n_face, z)]))
    # YZ 좌우면
    for x in [0.0, W]:
        n_face = max(10, n // 6)
        y = rng.uniform(0, H, n_face)
        z = rng.uniform(0, D, n_face)
        faces.append(np.column_stack([np.full(n_face, x), y, z]))

    pts = np.vstack(faces)
    pts += rng.normal(0, 0.003, pts.shape)   # 미세 노이즈
    return pts.astype(np.float64)


def build_geometries(
    filter_name: str | None = None,
    show_bbox: bool = True,
    show_wireframe: bool = False,
):
    """모든 가구 파라메트릭 메시 생성 후 그리드 배치."""
    geometries = []
    stats = []

    types = FURNITURE_TYPES
    if filter_name:
        types = [t for t in types if t["name"] == filter_name]
        if not types:
            print(f"[오류] '{filter_name}' 타입 없음. 가능한 타입: "
                  + ", ".join(t["name"] for t in FURNITURE_TYPES))
            return [], []

    # 그리드 배치: 4열
    cols   = 4
    gap_x  = 3.0   # 열 간격 (m)
    gap_z  = 3.0   # 행 간격 (m)

    for i, ftype in enumerate(types):
        name  = ftype["name"]
        size  = ftype["size"]
        color = ftype["color"]
        fit   = ftype["fit"]

        col = i % cols
        row = i // cols
        offset = np.array([col * gap_x, 0.0, row * gap_z])

        pts = _make_pts(size, n=400, seed=i)
        mesh = fit(pts, size)

        if mesh is None or len(mesh.triangles) == 0:
            print(f"  [{name}] 메시 생성 실패")
            stats.append((name, 0, 0, "FAIL"))
            continue

        n_v = len(mesh.vertices)
        n_t = len(mesh.triangles)
        print(f"  [{name:10s}] {n_v:4d}v {n_t:4d}t  offset={offset.tolist()}")
        stats.append((name, n_v, n_t, "OK"))

        # 색상 적용 후 위치 이동
        mesh.paint_uniform_color(color)
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        mesh.translate(offset)
        geometries.append(mesh)

        # 라벨 대신 축 표시 (원점)
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        frame.translate(offset)
        geometries.append(frame)

        # 바운딩박스 와이어프레임
        if show_bbox:
            mn = offset
            mx = offset + size
            aabb = o3d.geometry.AxisAlignedBoundingBox(min_bound=mn, max_bound=mx)
            aabb.color = color
            geometries.append(aabb)

    return geometries, stats


def main():
    parser = argparse.ArgumentParser(description="가구 파라메트릭 메시 시각화")
    parser.add_argument("--type", default=None,
                        help="특정 타입만 표시 (chair/table/sofa/bookcase/bed/tv/wardrobe/desk)")
    parser.add_argument("--no-bbox", action="store_true", help="바운딩박스 숨기기")
    args = parser.parse_args()

    print("=" * 60)
    print("가구 파라메트릭 메시 미리보기 (HoloLens 없이)")
    print("=" * 60)
    print()
    print("메시 생성 중...")

    geometries, stats = build_geometries(
        filter_name=args.type,
        show_bbox=not args.no_bbox,
    )

    if not geometries:
        sys.exit(1)

    print()
    print("─" * 50)
    ok_count = sum(1 for _, _, _, s in stats if s == "OK")
    print(f"생성 완료: {ok_count}/{len(stats)}개")
    print()

    # 그리드 배치 설명 출력
    if not args.type:
        cols = 4
        for i, ftype in enumerate(FURNITURE_TYPES):
            col = i % cols
            row = i // cols
            x = col * 3.0
            z = row * 3.0
            print(f"  ({x:.0f}, 0, {z:.0f}) → {ftype['name']}")
        print()

    print("조작법:")
    print("  마우스 드래그  = 회전")
    print("  Ctrl + 드래그  = 이동")
    print("  마우스 휠      = 줌")
    print("  Q              = 종료")
    print()

    o3d.visualization.draw_geometries(
        geometries,
        window_name="가구 파라메트릭 메시 미리보기",
        width=1400,
        height=800,
        mesh_show_back_face=True,
        mesh_show_wireframe=False,
    )


if __name__ == "__main__":
    main()
