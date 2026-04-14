# -*- coding: utf-8 -*-
"""
test_pipeline.py
----------------
파이프라인 E2E 검증 테스트.

실행:
    python tests/test_pipeline.py          # 직접 실행
    python -m pytest tests/test_pipeline.py -v  # pytest

검증 항목:
  1. 파이프라인이 예외 없이 완료
  2. output/meshes/*.obj 파일 생성
  3. output/json/furniture_layout.json 생성 및 구조 유효성
  4. 가구 최소 2개 이상 감지
  5. 각 감지된 가구의 position_bottom이 ground-truth와 0.30m 이내
  6. OBJ 파일이 실제 삼각형을 포함 (비어있지 않음)
  7. collider.center.y == bbox_size.y / 2  (피벗 보정 확인)
  8. Unity 좌표계 기준 X축 반전 일관성
"""

from __future__ import annotations

import io
import json
import sys
import shutil
from pathlib import Path

import numpy as np

# Windows CP949 환경에서 유니코드 출력 안전하게 처리
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── 프로젝트 루트를 path에 추가 ──────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from tests.generate_test_room import generate, FURNITURE_GT
from src.pipeline import Pipeline, PipelineConfig

# ── 설정 ────────────────────────────────────────────────────
TMP_DIR    = ROOT / "tests" / "tmp"
INPUT_PLY  = TMP_DIR / "test_room.ply"
OUTPUT_DIR = TMP_DIR / "output"

POS_TOLERANCE = 0.30   # m — position_bottom 허용 오차
MIN_FURNITURE = 2      # 최소 감지 가구 수


# ── 헬퍼 ────────────────────────────────────────────────────

def _nearest_gt_dist(detected_bottom: np.ndarray) -> float:
    """
    감지된 position_bottom과 가장 가까운 GT 바닥-중심 좌표 간 거리.

    position_bottom = 가구 바닥면의 중심 (XZ: bbox center, Y: bbox min).
    Unity 좌표계: X 반전됨.
    """
    min_d = float("inf")
    for item in FURNITURE_GT:
        c = item["center"]
        h = item["size"][1]
        # GT bottom-center in Unity space (X 반전)
        gt_bottom_unity = np.array([-c[0], c[1] - h / 2.0, c[2]])
        d = float(np.linalg.norm(detected_bottom - gt_bottom_unity))
        min_d = min(min_d, d)
    return min_d


def _count_obj_triangles(obj_path: Path) -> int:
    with open(obj_path, encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.startswith("f "))


def _pass(msg: str = ""):
    print(f"  [PASS] {msg}")


def _fail(msg: str):
    print(f"  [FAIL] {msg}")
    raise AssertionError(msg)


# ── 테스트 함수 ─────────────────────────────────────────────

def setup():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    generate(output_path=INPUT_PLY, seed=42)
    print(f"\n[Setup] 입력 PLY: {INPUT_PLY}")
    print(f"[Setup] 출력 디렉터리: {OUTPUT_DIR}\n")


def run_pipeline() -> dict:
    cfg = PipelineConfig(
        input_file=str(INPUT_PLY),
        weight_path=None,          # DBSCAN 폴백 강제
        output_dir=str(OUTPUT_DIR),
        overwrite_output=True,
        save_preprocessed_pcd=False,
        save_segmented_pcds=False,
    )
    cfg.preprocess_cfg.remove_walls = False   # 합성 데이터엔 벽 없음
    cfg.preprocess_cfg.upsample     = False   # 이미 고밀도 — 업샘플 불필요

    result = Pipeline(cfg).run()
    print(result.summary())

    json_path = OUTPUT_DIR / "json" / "furniture_layout.json"
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def test_pipeline_completes():
    """Test 1: 파이프라인이 예외 없이 완료되는지."""
    print("\n[Test 1] 파이프라인 완료 여부")
    layout = run_pipeline()
    assert "furniture" in layout, "JSON에 furniture 키 없음"
    assert "scan_info" in layout,  "JSON에 scan_info 키 없음"
    _pass("JSON 구조 정상")
    return layout


def test_furniture_detected(layout: dict):
    """Test 2: 최소 MIN_FURNITURE 개 이상 가구 감지."""
    print(f"\n[Test 2] 가구 {MIN_FURNITURE}개 이상 감지")
    n = len(layout["furniture"])
    print(f"  감지된 가구: {n}개")
    if n < MIN_FURNITURE:
        _fail(f"가구 감지 부족: {n} < {MIN_FURNITURE}")
    _pass(f"{n}개 감지")


def test_position_accuracy(layout: dict):
    """Test 3: position_bottom이 GT 바닥 좌표와 POS_TOLERANCE 이내."""
    print(f"\n[Test 3] 위치 정확도 (허용 오차: {POS_TOLERANCE}m)")
    errors = []
    for item in layout["furniture"]:
        pb   = np.array(item["position_bottom"], dtype=float)
        dist = _nearest_gt_dist(pb)
        ok   = dist <= POS_TOLERANCE
        tag  = "[OK]" if ok else "[NG]"
        print(f"  {tag} {item['name']:22s}: bottom={np.round(pb,3).tolist()}  "
              f"GT_dist={dist:.3f}m")
        if not ok:
            errors.append(item["name"])
    if errors:
        _fail(f"위치 오차 초과: {errors}")
    _pass("모든 가구 위치 허용 범위 이내")


def test_obj_files_valid(layout: dict):
    """Test 4: 각 OBJ 파일이 존재하고 삼각형을 포함."""
    print("\n[Test 4] OBJ 파일 유효성")
    mesh_dir = OUTPUT_DIR / "meshes"
    for item in layout["furniture"]:
        obj = mesh_dir / item["mesh_file"]
        if not obj.exists():
            _fail(f"OBJ 없음: {obj}")
        n_tri = _count_obj_triangles(obj)
        print(f"  {item['mesh_file']:30s}: {n_tri:6d} tri  "
              f"method={item.get('reconstruction_method','?')}")
        if n_tri == 0:
            _fail(f"OBJ에 삼각형 없음: {obj}")
    _pass("모든 OBJ 유효")


def test_collider_center(layout: dict):
    """Test 5: collider.center.y == bbox_size.y / 2 (피벗 보정)."""
    print("\n[Test 5] BoxCollider center 보정 (y = height/2)")
    for item in layout["furniture"]:
        h          = item["bbox_size"][1]
        col_y      = item["collider"]["center"][1]
        expected_y = round(h / 2.0, 4)
        actual_y   = round(col_y, 4)
        ok = abs(actual_y - expected_y) < 0.002
        tag = "[OK]" if ok else "[NG]"
        print(f"  {tag} {item['name']:22s}: col_center.y={actual_y:.4f}  "
              f"expected={expected_y:.4f}")
        if not ok:
            _fail(f"collider center Y 오류: {item['name']}")
    _pass("모든 BoxCollider center 정상")


def test_unity_x_flip(layout: dict):
    """Test 6: position_bottom.x == center.x (피벗 일관성)."""
    print("\n[Test 6] Unity X축 반전 일관성")
    for item in layout["furniture"]:
        cx = round(item["center"][0], 4)
        px = round(item["position_bottom"][0], 4)
        ok = abs(cx - px) < 0.002
        tag = "[OK]" if ok else "[NG]"
        print(f"  {tag} {item['name']:22s}: center.x={cx:.4f}  position_bottom.x={px:.4f}")
        if not ok:
            _fail(f"center.x != position_bottom.x: {item['name']}")
    _pass("X축 일관성 정상")


# ── 메인 ────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("earthquake_scan_v4  파이프라인 E2E 테스트")
    print("=" * 62)

    setup()

    passed, failed = 0, 0
    layout = None

    def run(name, fn):
        nonlocal passed, failed, layout
        try:
            result = fn()
            if name == "파이프라인 완료":
                layout = result
            passed += 1
        except AssertionError as e:
            print(f"  [FAIL] {e}")
            failed += 1
        except Exception as e:
            import traceback
            print(f"  [ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1

    run("파이프라인 완료",       lambda: test_pipeline_completes())
    run("가구 감지 수",          lambda: test_furniture_detected(layout))
    run("위치 정확도",           lambda: test_position_accuracy(layout))
    run("OBJ 유효성",            lambda: test_obj_files_valid(layout))
    run("BoxCollider center",    lambda: test_collider_center(layout))
    run("Unity X축 반전 일관성", lambda: test_unity_x_flip(layout))

    print("\n" + "=" * 62)
    print(f"결과: {passed}통과 / {failed}실패 (총 {passed+failed}개)")
    print("=" * 62)

    if failed > 0:
        sys.exit(1)


# pytest 진입점
def test_all():
    setup()
    layout = test_pipeline_completes()
    test_furniture_detected(layout)
    test_position_accuracy(layout)
    test_obj_files_valid(layout)
    test_collider_center(layout)
    test_unity_x_flip(layout)


if __name__ == "__main__":
    main()
