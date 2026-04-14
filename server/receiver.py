"""
receiver.py  (v4 - HoloLens 2)
--------------------------------
PC HTTP 서버 — HoloLens 2 연동 허브.

실행:
    python -m server.receiver
    python -m server.receiver --port 8080
    python -m server.receiver --weights models/Pointnet2/log/.../best_model.pth

══════════════════════════════════════════════
HoloLens → PC 연결 방법 (3가지)
══════════════════════════════════════════════

[방법 1] USB 직접 연결 (권장, 가장 빠름)
  1. USB-C 케이블로 HoloLens 2 ↔ PC 연결
  2. PC 브라우저에서: http://127.0.0.1:10080 접속
  3. Mixed Reality → Spatial Mapping → Export
  4. 다운로드한 .obj 파일을 input/ 폴더에 복사
  5. python run.py input/SpatialMapping.obj

[방법 2] WiFi 연결 (HoloLens 앱에서 자동 전송)
  1. HoloLens와 PC를 같은 WiFi에 연결
  2. python -m server.receiver 실행 (PC IP 표시됨)
  3. HoloLens Unity 앱에서 POST http://<PC_IP>:5000/scan 로 전송

     형식 A: 단일 OBJ (기존 ARMeshManager)
       Body: multipart/form-data { "mesh": <OBJ파일> }

     형식 B: Scene Understanding (신규, 권장)
       Body: multipart/form-data {
         "scene_json": <JSON문자열>,   # {furniture_count, items:[{obb_center, obb_size}]}
         "furniture_00.obj": <바이너리>,
         "furniture_01.obj": <바이너리>,
         ...
       }

[방법 3] Device Portal 자동 다운로드
  1. HoloLens를 USB 또는 WiFi로 연결
  2. 브라우저에서 Device Portal 로그인해 계정 생성
  3. GET http://localhost:5000/fetch-from-portal?ip=<HOLOLENS_IP>&user=<USER>&pwd=<PWD>

══════════════════════════════════════════════
엔드포인트
══════════════════════════════════════════════
  GET  /health                         — 헬스 체크
  POST /scan                           — OBJ/Scene 수신 + 파이프라인 실행
  GET  /status                         — 출력 상태 확인
  GET  /fetch-from-portal              — Device Portal에서 자동 다운로드
  GET  /meshes/<filename>              — 처리된 OBJ 파일 다운로드
"""

from __future__ import annotations

import argparse
import json as _json
import logging
import os
import socket
import sys
import tempfile
import zipfile
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from src.pipeline import Pipeline, PipelineConfig
from src.weight_estimation import estimate_weight

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# 설정 (main()에서 덮어씀)
INPUT_DIR    = _ROOT / "input"
OUTPUT_DIR   = _ROOT / "output"
WEIGHT_PATH  = None
REMOVE_WALLS = True
WITH_COLOR   = True


# ──────────────────────────────────────────────
# 엔드포인트
# ──────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """헬스 체크"""
    return jsonify({
        "status":  "ok",
        "version": "v4",
        "pc_ip":   _get_local_ip(),
    })


@app.route("/scan", methods=["POST"])
def receive_scan():
    """
    HoloLens 2 Unity 앱에서 스캔 데이터를 수신해 파이프라인 실행.

    형식 A — 단일 OBJ (기존 ARMeshManager):
        multipart/form-data
          mesh     : OBJ 파일 (필수)
          filename : 저장 파일명 (선택)
          room_only: "true" 이면 방 전체 메시만 (빠름)

    형식 B — Scene Understanding (신규, 권장):
        multipart/form-data
          scene_json    : JSON 문자열 {furniture_count, items:[{obb_center, obb_size, obb_rotation}]}
          furniture_00  : OBJ 바이너리 (개별 가구)
          furniture_01  : OBJ 바이너리
          ...
        응답: {status, furniture_results:[{name, label, mesh_url, bbox_center, bbox_size}]}
    """
    room_only = request.form.get("room_only", "false").lower() == "true"

    # ── 형식 B: Scene Understanding ──
    if "scene_json" in request.form:
        return _handle_scene_understanding()

    # ── 형식 A: 단일 OBJ ──
    if "mesh" not in request.files:
        return jsonify({"error": "'mesh' 또는 'scene_json' 필드가 없습니다."}), 400

    mesh_file = request.files["mesh"]
    filename  = request.form.get("filename", "spatial_mapping.obj")
    room_only = request.form.get("room_only", "false").lower() == "true"

    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_path = INPUT_DIR / filename
    mesh_file.save(str(save_path))

    size_mb = save_path.stat().st_size / 1024 / 1024
    logger.info(f"OBJ 수신: {save_path} ({size_mb:.1f} MB)")

    return _run_pipeline(str(save_path), room_only=room_only)


@app.route("/meshes/<path:filename>", methods=["GET"])
def serve_mesh(filename: str):
    """처리된 OBJ 메시 파일 다운로드 (HoloLens → GET /meshes/chair_0.obj)"""
    mesh_dir = OUTPUT_DIR / "meshes"
    if not (mesh_dir / filename).exists():
        return jsonify({"error": f"{filename} 파일이 없습니다."}), 404
    return send_from_directory(str(mesh_dir), filename, mimetype="application/octet-stream")


@app.route("/fetch-from-portal", methods=["GET"])
def fetch_from_portal():
    """
    HoloLens Device Portal에서 SpatialMapping 메시를 자동 다운로드 후
    파이프라인 실행.

    Query Parameters:
        ip   : HoloLens IP 주소 (예: 192.168.0.100 또는 127.0.0.1 for USB)
        user : Device Portal 사용자명
        pwd  : Device Portal 비밀번호
        port : Device Portal 포트 (기본값: USB=10080, WiFi=80)
        room_only : "true" 이면 방 전체 메시만

    예시:
        USB 연결: GET /fetch-from-portal?ip=127.0.0.1&user=admin&pwd=password&port=10080
        WiFi 연결: GET /fetch-from-portal?ip=192.168.0.100&user=admin&pwd=password
    """
    ip        = request.args.get("ip", "127.0.0.1")
    user      = request.args.get("user", "")
    pwd       = request.args.get("pwd", "")
    port      = request.args.get("port", None)
    room_only = request.args.get("room_only", "false").lower() == "true"

    # 포트 자동 설정 (USB=10080, WiFi=80)
    if port is None:
        port = "10080" if ip in ("127.0.0.1", "localhost") else "80"

    save_path = _download_from_device_portal(ip, port, user, pwd)
    if save_path is None:
        return jsonify({
            "error": (
                "HoloLens Device Portal 연결 실패. "
                f"브라우저에서 http://{ip}:{port} 접속 확인 후 재시도하세요."
            )
        }), 503

    return _run_pipeline(str(save_path), room_only=room_only)


@app.route("/status", methods=["GET"])
def status():
    """현재 output 상태 확인"""
    json_path   = OUTPUT_DIR / "json" / "furniture_layout.json"
    room_path   = OUTPUT_DIR / "meshes" / "room.obj"
    has_room    = room_path.exists()

    if json_path.exists():
        import json as _json
        with open(json_path) as f:
            layout = _json.load(f)
        scan_info        = layout.get("scan_info", {})
        furniture_count  = scan_info.get("total_furniture", 0)
        room_mesh_file   = scan_info.get("room_mesh_file")
        return jsonify({
            "has_result":      True,
            "furniture_count": furniture_count,
            "room_mesh_file":  room_mesh_file,
            "has_room_mesh":   has_room,
            "json_path":       str(json_path),
        })
    return jsonify({
        "has_result":    False,
        "has_room_mesh": has_room,
    })


# ──────────────────────────────────────────────
# 내부 헬퍼
# ──────────────────────────────────────────────

def _handle_scene_understanding():
    """
    Scene Understanding 형식 처리.

    각 가구 OBJ를 개별적으로 받아서:
    1. input/su/ 폴더에 저장
    2. OBB 정보 + OBJ로 각 가구 타입 분류 (치수 기반)
    3. 타입별 파라메트릭 메시 생성
    4. output/meshes/ 에 저장
    5. furniture_results 응답 반환
    """
    import time, traceback
    import numpy as np
    import open3d as o3d
    from src.segmentation import _classify_from_geometry, SCANNET_CLASSES
    from src.primitive_fitting import fit_primitive, CLASS_BED, CLASS_TV, CLASS_WARDROBE, CLASS_DESK

    t0 = time.time()

    try:
        scene_json_str = request.form.get("scene_json", "{}")
        scene_meta = _json.loads(scene_json_str)
        furniture_count = scene_meta.get("furniture_count", 0)
        items_meta = scene_meta.get("items", [])

        logger.info(f"[SceneUnderstanding] 수신: {furniture_count}개 가구 OBJ")

        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        su_dir = INPUT_DIR / "su"
        su_dir.mkdir(exist_ok=True)

        mesh_out_dir = OUTPUT_DIR / "meshes"
        mesh_out_dir.mkdir(parents=True, exist_ok=True)

        furniture_results = []

        # 업로드된 OBJ 파일 키: "furniture_00", "furniture_01", ...
        fu_keys = sorted([k for k in request.files.keys() if k.startswith("furniture_")])

        for idx, fu_key in enumerate(fu_keys):
            fu_file = request.files[fu_key]
            in_path = su_dir / f"fu_{idx:02d}.obj"
            fu_file.save(str(in_path))

            # OBB 메타 (있으면 사용)
            meta = items_meta[idx] if idx < len(items_meta) else {}
            obb_size = np.array(meta.get("obb_size", [1.0, 1.0, 1.0]), dtype=float)
            obb_center = np.array(meta.get("obb_center", [0.0, 0.0, 0.0]), dtype=float)

            # OBJ 로드 (포인트클라우드로 변환)
            mesh_in = o3d.io.read_triangle_mesh(str(in_path))
            if len(mesh_in.vertices) == 0:
                logger.warning(f"[SceneUnderstanding] {fu_key}: 빈 메시, 스킵")
                continue

            pts = np.asarray(mesh_in.vertices)

            # 치수 기반 분류 (OBB 크기 사용, HoloLens는 right-hand Y-up)
            # obb_size: [W, H, D] 순
            extent = obb_size if obb_size.max() > 0.01 else (pts.max(0) - pts.min(0))
            class_id = _classify_from_geometry(extent)
            label = SCANNET_CLASSES.get(class_id, "clutter")

            logger.info(
                f"[SceneUnderstanding] {fu_key}: {label}(id={class_id}), "
                f"size={extent.round(2).tolist()}"
            )

            # 파라메트릭 메시 생성
            param_mesh = fit_primitive(pts, class_id, label=f"{label}_{idx}")

            out_name = f"{label}_{idx:02d}.obj"
            out_path = mesh_out_dir / out_name

            if param_mesh is not None and len(param_mesh.triangles) > 0:
                # Unity 좌표계 변환 (X 반전)
                verts = np.asarray(param_mesh.vertices).copy()
                verts[:, 0] *= -1.0
                param_mesh.vertices = o3d.utility.Vector3dVector(verts)
                tris = np.asarray(param_mesh.triangles).copy()
                tris[:, [1, 2]] = tris[:, [2, 1]]  # winding 반전
                param_mesh.triangles = o3d.utility.Vector3iVector(tris)
                o3d.io.write_triangle_mesh(str(out_path), param_mesh, write_ascii=True)
            else:
                # 폴백: Scene Understanding 원본 메시 사용
                logger.info(f"[SceneUnderstanding] {label}_{idx}: 파라메트릭 실패 → 원본 메시 사용")
                verts = np.asarray(mesh_in.vertices).copy()
                verts[:, 0] *= -1.0
                mesh_in.vertices = o3d.utility.Vector3dVector(verts)
                tris = np.asarray(mesh_in.triangles).copy()
                tris[:, [1, 2]] = tris[:, [2, 1]]
                mesh_in.triangles = o3d.utility.Vector3iVector(tris)
                o3d.io.write_triangle_mesh(str(out_path), mesh_in, write_ascii=True)

            # bbox (Unity 좌표계: X 반전)
            bbox_center = [float(-obb_center[0]), float(obb_center[1]), float(obb_center[2])]
            bbox_size   = [float(obb_size[0]), float(obb_size[1]), float(obb_size[2])]

            # 무게 추정 (weight_estimation.py)
            try:
                import numpy as _np
                w_est = estimate_weight(
                    class_id=class_id,
                    bbox_size=_np.array(bbox_size),
                )
                physics_dict = w_est.to_dict()
                # _debug 필드는 서버 응답에서 제외 (용량 절약)
                physics_dict.pop("_debug", None)
            except Exception as _e:
                logger.warning(f"[SceneUnderstanding] 무게 추정 실패 ({label}): {_e}")
                physics_dict = None

            entry = {
                "name":        f"{label}_{idx:02d}",
                "label":       label,
                "class_id":    class_id,
                "mesh_url":    f"/meshes/{out_name}",
                "bbox_center": bbox_center,
                "bbox_size":   bbox_size,
            }
            if physics_dict is not None:
                entry["physics"] = physics_dict
            furniture_results.append(entry)

        elapsed = round(time.time() - t0, 1)
        logger.info(f"[SceneUnderstanding] 완료: {len(furniture_results)}개, {elapsed}초")

        return jsonify({
            "status":           "ok",
            "mode":             "scene_understanding",
            "furniture_count":  len(furniture_results),
            "furniture_results": furniture_results,
            "elapsed_seconds":  elapsed,
        })

    except Exception as e:
        logger.error(f"[SceneUnderstanding] 오류: {traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500


def _run_pipeline(input_file: str, room_only: bool = False):
    """파이프라인 실행 후 결과 JSON 반환."""
    import open3d as o3d
    import time

    t0 = time.time()

    if room_only:
        # 빠른 모드: 방 전체 메시만
        try:
            from src.room_export import export_room_mesh
            mesh = o3d.io.read_triangle_mesh(input_file)
            if len(mesh.vertices) == 0:
                return jsonify({"error": "OBJ 로드 실패"}), 500

            cfg_tmp = PipelineConfig(output_dir=str(OUTPUT_DIR), with_color=WITH_COLOR)
            room_path = export_room_mesh(
                mesh, OUTPUT_DIR,
                max_triangles=cfg_tmp.room_max_triangles,
                with_color=WITH_COLOR,
            )
            elapsed = time.time() - t0
            return jsonify({
                "status":          "ok",
                "mode":            "room_only",
                "room_mesh_file":  room_path.name if room_path else None,
                "elapsed_seconds": round(elapsed, 1),
            })
        except Exception as e:
            logger.exception(f"room_only 파이프라인 오류: {e}")
            return jsonify({"error": str(e)}), 500

    # 풀 파이프라인
    try:
        cfg = PipelineConfig(
            input_file=input_file,
            weight_path=WEIGHT_PATH,
            output_dir=str(OUTPUT_DIR),
            overwrite_output=True,
            export_room=True,
            with_color=WITH_COLOR,
        )
        cfg.preprocess_cfg.remove_walls = REMOVE_WALLS

        result = Pipeline(cfg).run()

        return jsonify({
            "status":          "ok",
            "furniture_count": len(result.meshes),
            "room_mesh_file":  result.room_mesh_path.name if result.room_mesh_path else None,
            "json_path":       str(result.layout_json_path),
            "elapsed_seconds": round(result.elapsed_seconds, 1),
        })

    except Exception as e:
        logger.exception(f"파이프라인 오류: {e}")
        return jsonify({"error": str(e)}), 500


def _download_from_device_portal(
    ip: str,
    port: str,
    user: str,
    pwd: str,
) -> Path | None:
    """
    HoloLens 2 Device Portal REST API로 SpatialMapping 메시 다운로드.

    Device Portal API:
      - USB: http://127.0.0.1:10080/api/holographic/export
      - WiFi: http://<hololens-ip>/api/holographic/export
    다운로드 결과는 ZIP 파일이며, 그 안에 OBJ/PLY 파일이 포함됨.
    """
    try:
        import requests
        from requests.auth import HTTPBasicAuth

        base_url = f"http://{ip}:{port}"
        auth     = HTTPBasicAuth(user, pwd) if user else None

        # ── 방법 1: /api/holographic/export ──
        export_url = f"{base_url}/api/holographic/export"
        logger.info(f"[Portal] 메시 다운로드 시도: {export_url}")

        resp = requests.get(export_url, auth=auth, timeout=60, stream=True)

        if resp.status_code == 200:
            INPUT_DIR.mkdir(parents=True, exist_ok=True)
            content_type = resp.headers.get("Content-Type", "")

            # ZIP 파일인지 확인
            if "zip" in content_type or resp.content[:4] == b"PK\x03\x04":
                zip_path = INPUT_DIR / "portal_export.zip"
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                return _extract_mesh_from_zip(zip_path)
            else:
                # 직접 OBJ/PLY
                obj_path = INPUT_DIR / "portal_spatial_mapping.obj"
                with open(obj_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                size_mb = obj_path.stat().st_size / 1024 / 1024
                logger.info(f"[Portal] 다운로드 완료: {obj_path} ({size_mb:.1f} MB)")
                return obj_path

        # ── 방법 2: 3D Models 섹션 ──
        elif resp.status_code in (401, 403):
            logger.error(f"[Portal] 인증 실패 (HTTP {resp.status_code}). user/pwd 확인 필요")
            return None
        else:
            logger.warning(f"[Portal] /api/holographic/export 실패 (HTTP {resp.status_code})")

            # 대안: /api/holographic/3d/models 시도
            models_url = f"{base_url}/api/holographic/3d/models"
            resp2 = requests.get(models_url, auth=auth, timeout=30)
            if resp2.status_code == 200:
                logger.info(f"[Portal] 3D models API 응답: {resp2.text[:200]}")
            logger.error(
                f"[Portal] Device Portal 메시 다운로드 실패. "
                f"브라우저에서 {base_url} 접속 후 수동으로 파일을 input/ 폴더에 복사하세요."
            )
            return None

    except requests.exceptions.ConnectionError:
        logger.error(
            f"[Portal] {ip}:{port} 연결 실패. "
            f"HoloLens가 연결되어 있고 Device Portal이 활성화됐는지 확인하세요."
        )
        return None
    except Exception as exc:
        logger.error(f"[Portal] 예외: {type(exc).__name__}: {exc}")
        return None


def _extract_mesh_from_zip(zip_path: Path) -> Path | None:
    """
    Device Portal 다운로드 ZIP에서 OBJ/PLY 파일 추출.
    """
    try:
        extract_dir = zip_path.parent / "portal_extract"
        extract_dir.mkdir(exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        # OBJ 우선, 없으면 PLY
        for ext in ("*.obj", "*.ply"):
            files = list(extract_dir.rglob(ext))
            if files:
                # 가장 큰 파일 선택 (메인 메시)
                largest = max(files, key=lambda p: p.stat().st_size)
                dest = INPUT_DIR / largest.name
                import shutil
                shutil.copy2(largest, dest)
                size_mb = dest.stat().st_size / 1024 / 1024
                logger.info(f"[Portal] ZIP 추출 완료: {dest} ({size_mb:.1f} MB)")
                return dest

        logger.error("[Portal] ZIP에서 OBJ/PLY 파일을 찾을 수 없습니다.")
        return None

    except Exception as exc:
        logger.error(f"[Portal] ZIP 추출 오류: {exc}")
        return None


def _get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# ──────────────────────────────────────────────
# 진입점
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="HoloLens 2 스캔 수신 서버",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host",    default="0.0.0.0")
    parser.add_argument("--port",    type=int, default=5000)
    parser.add_argument("--weights", default=None,
                        help="PointNet++ weight 경로 (.pth)")
    parser.add_argument("--no-walls", action="store_true",
                        help="벽 제거 비활성화")
    parser.add_argument("--no-color", action="store_true",
                        help="vertex color 비활성화")
    args = parser.parse_args()

    global WEIGHT_PATH, REMOVE_WALLS, WITH_COLOR
    WEIGHT_PATH  = args.weights
    REMOVE_WALLS = not args.no_walls
    WITH_COLOR   = not args.no_color

    local_ip = _get_local_ip()

    logger.info("=" * 60)
    logger.info("[v4] HoloLens 2 스캔 수신 서버 시작")
    logger.info(f"  PC IP:      {local_ip}")
    logger.info(f"  서버 주소:  http://{local_ip}:{args.port}")
    logger.info(f"  weights:    {WEIGHT_PATH or '없음 (DBSCAN 폴백)'}")
    logger.info(f"  벽 제거:    {REMOVE_WALLS}")
    logger.info(f"  컬러 지원:  {WITH_COLOR}")
    logger.info("")
    logger.info("── HoloLens 연결 방법 ──────────────────────────────")
    logger.info("")
    logger.info("[방법 1] USB 연결 (권장)")
    logger.info("  1. USB-C로 HoloLens ↔ PC 연결")
    logger.info("  2. 브라우저: http://127.0.0.1:10080 (Device Portal)")
    logger.info("  3. Mixed Reality → Spatial Mapping → Export")
    logger.info("  4. 다운로드 파일 → input/ 폴더에 복사")
    logger.info(f"  5. python run.py input/SpatialMapping.obj")
    logger.info("")
    logger.info("[방법 2] WiFi + Unity 앱 자동 전송")
    logger.info(f"  HoloLens 앱에서 POST http://{local_ip}:{args.port}/scan")
    logger.info("  Body: multipart/form-data { mesh: <OBJ파일> }")
    logger.info("")
    logger.info("[방법 3] Device Portal 자동 다운로드")
    logger.info(f"  GET http://localhost:{args.port}/fetch-from-portal")
    logger.info("       ?ip=<HOLOLENS_IP>&user=<USER>&pwd=<PWD>")
    logger.info("  USB: ?ip=127.0.0.1&port=10080&user=<USER>&pwd=<PWD>")
    logger.info("=" * 60)

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
