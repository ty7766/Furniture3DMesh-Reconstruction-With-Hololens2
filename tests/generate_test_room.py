"""
generate_test_room.py
---------------------
파이프라인 E2E 테스트용 합성 방 PLY 생성.

방 구성:
  - 바닥 (y=0, 5m×5m)
  - 천장 (y=3.0)
  - 가구 3개 (위치/크기 반환 → 테스트 검증용)

가구 목록 (ground-truth):
  chair : center=(1.0, 0.45, 1.0),  size=(0.50, 0.90, 0.50)
  table : center=(3.2, 0.375, 1.0), size=(1.20, 0.75, 0.60)
  sofa  : center=(1.0, 0.45, 3.2),  size=(1.80, 0.90, 0.80)

position_bottom (ground-truth):
  chair : (1.0,  0.0, 1.0)
  table : (3.2,  0.0, 1.0)
  sofa  : (1.0,  0.0, 3.2)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

# ── Ground-truth 가구 정보 ──────────────────────────────────
FURNITURE_GT: List[dict] = [
    {
        "name":   "chair",
        "center": np.array([1.0,  0.45,  1.0]),
        "size":   np.array([0.50, 0.90, 0.50]),
    },
    {
        "name":   "table",
        "center": np.array([3.2,  0.375, 1.0]),
        "size":   np.array([1.20, 0.75, 0.60]),
    },
    {
        "name":   "sofa",
        "center": np.array([1.0,  0.45,  3.2]),
        "size":   np.array([1.80, 0.90, 0.80]),
    },
]

ROOM_W, ROOM_D, ROOM_H = 5.0, 5.0, 3.0


def _sample_box_surface(center: np.ndarray, size: np.ndarray,
                         n_points: int, noise_std: float = 0.003) -> np.ndarray:
    """박스 6면에서 균일 샘플링 후 작은 가우시안 노이즈 추가."""
    cx, cy, cz = center
    w, h, d = size
    hw, hh, hd = w / 2, h / 2, d / 2

    # 면별 넓이 비례로 포인트 분배
    areas = [w * h, w * h, h * d, h * d, w * d, w * d]  # ±Z, ±X, ±Y
    total = sum(areas)
    pts_list = []

    for face_i, (area, (ax, bx, ay, by, az, bz)) in enumerate(zip(areas, [
        (-hw, hw, -hh, hh, -hd, -hd),   # -Z face
        (-hw, hw, -hh, hh,  hd,  hd),   # +Z face
        (-hw, -hw, -hh, hh, -hd, hd),   # -X face
        ( hw,  hw, -hh, hh, -hd, hd),   # +X face
        (-hw, hw, -hh, -hh, -hd, hd),   # -Y face
        (-hw, hw,  hh,  hh, -hd, hd),   # +Y face
    ])):
        n = max(5, int(n_points * area / total))
        if ax == bx:
            xs = np.full(n, ax)
            ys = np.random.uniform(ay, by, n)
            zs = np.random.uniform(az, bz, n)
        elif ay == by:
            xs = np.random.uniform(ax, bx, n)
            ys = np.full(n, ay)
            zs = np.random.uniform(az, bz, n)
        else:
            xs = np.random.uniform(ax, bx, n)
            ys = np.random.uniform(ay, by, n)
            zs = np.full(n, az)
        pts_list.append(np.column_stack([xs, ys, zs]))

    pts = np.vstack(pts_list)
    pts += np.array([cx, cy, cz])
    if noise_std > 0:
        pts += np.random.normal(0, noise_std, pts.shape)
    return pts.astype(np.float32)


def _sample_floor(n: int = 800) -> np.ndarray:
    """바닥 포인트 (y=0)"""
    x = np.random.uniform(0, ROOM_W, n)
    z = np.random.uniform(0, ROOM_D, n)
    y = np.zeros(n)
    return np.column_stack([x, y, z]).astype(np.float32)


def _sample_ceiling(n: int = 400) -> np.ndarray:
    """천장 포인트 (y=ROOM_H)"""
    x = np.random.uniform(0, ROOM_W, n)
    z = np.random.uniform(0, ROOM_D, n)
    y = np.full(n, ROOM_H)
    return np.column_stack([x, y, z]).astype(np.float32)


def write_ply(path: Path, points: np.ndarray) -> None:
    """포인트 배열을 ASCII PLY로 저장."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for p in points:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def generate(
    output_path: str | Path = "tests/tmp/test_room.ply",
    n_per_furniture: int = 15000,
    seed: int = 42,
) -> Tuple[Path, List[dict]]:
    """
    합성 방 PLY 생성.

    Returns
    -------
    (ply_path, FURNITURE_GT)
        ply_path    : 생성된 PLY 파일 경로
        FURNITURE_GT: 가구 ground-truth 목록
    """
    np.random.seed(seed)

    all_pts = [_sample_floor(), _sample_ceiling()]
    for item in FURNITURE_GT:
        all_pts.append(
            _sample_box_surface(item["center"], item["size"], n_per_furniture)
        )

    pts = np.vstack(all_pts)
    np.random.shuffle(pts)

    path = Path(output_path)
    write_ply(path, pts)

    total = sum(len(p) for p in all_pts)
    print(f"[TestRoom] 생성 완료: {path}")
    print(f"  총 포인트: {total:,}")
    for item in FURNITURE_GT:
        bot = item["center"] - item["size"] / 2
        print(f"  {item['name']:8s}: center={item['center'].round(3).tolist()}  "
              f"bottom={bot.round(3).tolist()}")

    return path, FURNITURE_GT


if __name__ == "__main__":
    generate()
