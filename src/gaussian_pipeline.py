"""
gaussian_pipeline.py
--------------------
3D Gaussian Splatting 기반 포토리얼리스틱 실내 씬 재구성.

기존 Poisson/BPA 대비 장점:
  - 클래스별 파라메트릭 코드 불필요
  - 텍스처 포함 포토리얼리스틱 메시
  - 클래스에 무관한 통합 알고리즘

의존성:
    pip install nerfstudio          # 3DGS 학습 엔진
    (GPU CUDA 필수, RTX 3080+ 권장)

HoloLens 데이터 캡처 방법:
    방법 A (권장): hl2ss 스트리밍
        pip install hl2ss
        → HoloLens USB/WiFi 연결 후 RGB + Depth 실시간 캡처

    방법 B: Polycam 앱 (iOS/Android LiDAR)
        → "Raw Data" 내보내기 → transforms.json + images/

    방법 C: HoloLens Research Mode + HoloLens2ForCV 앱
        → images/ + camera_poses.json 출력

입력 디렉터리 구조:
    captures/
    ├── images/          # RGB 프레임 (PNG/JPEG, 순서대로)
    │   ├── 000001.png
    │   └── ...
    ├── transforms.json  # nerfstudio/NeRF 형식 카메라 포즈 (선택)
    ├── camera_poses.json  # 대안 포즈 형식 (선택)
    └── depth/           # 깊이 프레임 (있으면 초기화 품질 향상)

사용법:
    python run.py --mode gaussian --data-dir captures/
    python run.py --mode gaussian --data-dir captures/ --gaussian-iters 30000
    python run.py --mode gaussian --data-dir captures/ --no-sugar  # 빠른 Poisson 메시
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────

@dataclass
class GaussianPipelineConfig:
    """3DGS 파이프라인 설정"""

    # 입력: RGB 프레임 + 카메라 포즈 디렉터리
    data_dir: str = "captures"

    # 출력 디렉터리 (기존 파이프라인과 동일한 구조)
    output_dir: str = "output"

    # 3DGS 학습 반복 수
    # 7000  : 빠름 (~5분), 품질 중간
    # 30000 : 표준 (~15분), 품질 좋음
    # 100000: 최고 품질 (~45분)
    n_iterations: int = 30_000

    # 메시 추출 방법
    # "poisson"   : nerfstudio 내장 Poisson (빠름, 텍스처 없음)
    # "sugar"     : SuGaR 메시 정렬 (느리지만 더 정확한 텍스처 메시)
    # "marching"  : Marching Cubes (중간)
    mesh_method: str = "poisson"

    # 최종 메시 타겟 면 수 (Unity 성능 고려)
    target_faces: int = 500_000

    # nerfstudio 출력 폴더 (자동 감지)
    _ns_output_dir: Optional[Path] = field(default=None, repr=False)


# ──────────────────────────────────────────────
# 데이터 준비
# ──────────────────────────────────────────────

def prepare_nerfstudio_data(data_dir: Path) -> Path:
    """
    HoloLens/Polycam 데이터를 nerfstudio 형식으로 변환.

    지원 형식:
      a) 이미 transforms.json 있으면 → 그대로 사용
      b) camera_poses.json (HoloLens2ForCV 형식) → 변환
      c) images/ 만 있으면 → ns-process-data 실행 (COLMAP 자동)

    Returns
    -------
    Path : nerfstudio가 읽을 수 있는 데이터 디렉터리 (transforms.json 포함)
    """
    data_dir = Path(data_dir)

    # ── a) transforms.json 이미 존재 ──
    transforms_json = data_dir / "transforms.json"
    if transforms_json.exists():
        logger.info(f"[GaussianPipeline] transforms.json 발견: {transforms_json}")
        _validate_transforms_json(transforms_json, data_dir)
        return data_dir

    # ── b) camera_poses.json (HoloLens2ForCV / hl2ss 출력) ──
    camera_poses_json = data_dir / "camera_poses.json"
    if camera_poses_json.exists():
        logger.info("[GaussianPipeline] camera_poses.json → transforms.json 변환 중...")
        _convert_hololens_poses(camera_poses_json, data_dir)
        return data_dir

    # ── c) images/ 만 있으면 COLMAP 자동 실행 ──
    images_dir = data_dir / "images"
    if images_dir.exists() and any(images_dir.glob("*.png")) or any(images_dir.glob("*.jpg") if images_dir.exists() else []):
        logger.info("[GaussianPipeline] COLMAP 자동 처리 시작...")
        _run_ns_process_data(data_dir)
        return data_dir

    raise FileNotFoundError(
        f"[GaussianPipeline] 지원되는 데이터 형식을 찾을 수 없음: {data_dir}\n"
        "필요한 파일:\n"
        "  - transforms.json (nerfstudio 형식), 또는\n"
        "  - camera_poses.json (HoloLens2ForCV 형식), 또는\n"
        "  - images/ 디렉터리 (COLMAP 자동 처리)"
    )


def _validate_transforms_json(path: Path, data_dir: Path) -> None:
    """transforms.json 유효성 확인 + 이미지 경로 보정."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("frames", [])
    if not frames:
        raise ValueError(f"transforms.json에 frames 없음: {path}")

    # 이미지 파일 존재 확인
    missing = 0
    for frame in frames[:5]:  # 처음 5개만 확인
        img_path = data_dir / frame.get("file_path", "")
        if not img_path.exists():
            missing += 1

    if missing > 0:
        logger.warning(
            f"[GaussianPipeline] transforms.json의 이미지 경로 {missing}개 없음. "
            "file_path 기준 경로를 확인하세요."
        )

    logger.info(f"[GaussianPipeline] {len(frames)}개 프레임 확인")


def _convert_hololens_poses(camera_poses_json: Path, data_dir: Path) -> None:
    """
    HoloLens2ForCV / hl2ss 형식의 카메라 포즈를 nerfstudio transforms.json으로 변환.

    HoloLens camera_poses.json 형식 (예시):
    {
      "width": 1920, "height": 1080,
      "fx": 923.0, "fy": 923.0, "cx": 960.0, "cy": 540.0,
      "frames": [
        {
          "file_path": "images/000001.png",
          "timestamp": 12345678,
          "world_to_camera": [[...4x4...]]   # 또는 camera_to_world
        }
      ]
    }
    """
    with open(camera_poses_json, encoding="utf-8") as f:
        raw = json.load(f)

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": float(raw.get("fx", raw.get("fl_x", 923.0))),
        "fl_y": float(raw.get("fy", raw.get("fl_y", 923.0))),
        "cx":   float(raw.get("cx", raw.get("cx", 960.0))),
        "cy":   float(raw.get("cy", raw.get("cy", 540.0))),
        "w":    int(raw.get("width", raw.get("w", 1920))),
        "h":    int(raw.get("height", raw.get("h", 1080))),
        "frames": [],
    }

    for frame in raw.get("frames", []):
        mat = np.array(frame.get("world_to_camera",
                                  frame.get("camera_to_world",
                                            np.eye(4).tolist())))
        # world_to_camera → camera_to_world (nerfstudio는 c2w 사용)
        if "world_to_camera" in frame:
            mat = np.linalg.inv(mat)

        # OpenCV → OpenGL 좌표계 변환 (Y, Z 축 반전)
        # nerfstudio는 OpenGL(Y-up, -Z forward) 기준
        mat[:, 1] *= -1
        mat[:, 2] *= -1

        transforms["frames"].append({
            "file_path": frame.get("file_path", ""),
            "transform_matrix": mat.tolist(),
        })

    out_path = data_dir / "transforms.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(transforms, f, indent=2)

    logger.info(f"[GaussianPipeline] transforms.json 저장: {out_path} ({len(transforms['frames'])}프레임)")


def _run_ns_process_data(data_dir: Path) -> None:
    """
    images/ 디렉터리에서 COLMAP으로 카메라 포즈 자동 추정.
    nerfstudio 설치 필요: pip install nerfstudio
    """
    _check_nerfstudio()
    cmd = [
        sys.executable, "-m", "nerfstudio.scripts.process_data",
        "images",
        "--data", str(data_dir / "images"),
        "--output-dir", str(data_dir),
    ]
    logger.info(f"[GaussianPipeline] COLMAP 실행: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


# ──────────────────────────────────────────────
# 3DGS 학습
# ──────────────────────────────────────────────

def train_gaussian_splatting(
    data_dir: Path,
    output_dir: Path,
    n_iterations: int = 30_000,
) -> Path:
    """
    nerfstudio splatfacto (3D Gaussian Splatting) 학습.

    Parameters
    ----------
    data_dir   : transforms.json + images/ 가 있는 디렉터리
    output_dir : 학습 결과 저장 디렉터리
    n_iterations : 학습 반복 수 (7000=빠름/30000=표준/100000=고품질)

    Returns
    -------
    Path : nerfstudio config.yml 경로 (mesh 추출에 필요)
    """
    _check_nerfstudio()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    ns_out = output_dir / "gaussian_training"
    ns_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ns-train", "splatfacto",
        "--data", str(data_dir),
        "--output-dir", str(ns_out),
        "--experiment-name", f"scene_{timestamp}",
        "--max-num-iterations", str(n_iterations),
        # 깊이 정보 있으면 활용 (HoloLens depth)
        "--pipeline.model.use-scale-regularization", "True",
        "--vis", "tensorboard",   # GUI 없이 실행
    ]

    logger.info(f"[GaussianPipeline] 3DGS 학습 시작 ({n_iterations}회 반복)...")
    logger.info(f"  명령: {' '.join(cmd)}")
    logger.info("  예상 시간: 7K≈5분, 30K≈15분, 100K≈45분 (RTX 3080 기준)")

    subprocess.run(cmd, check=True)

    # nerfstudio가 생성한 config.yml 찾기
    config_path = _find_ns_config(ns_out)
    logger.info(f"[GaussianPipeline] 학습 완료. Config: {config_path}")
    return config_path


def _find_ns_config(ns_output_dir: Path) -> Path:
    """nerfstudio 학습 후 생성된 config.yml 찾기."""
    configs = sorted(ns_output_dir.rglob("config.yml"))
    if not configs:
        raise FileNotFoundError(f"nerfstudio config.yml 없음: {ns_output_dir}")
    # 가장 최근 config 반환
    return configs[-1]


# ──────────────────────────────────────────────
# 메시 추출
# ──────────────────────────────────────────────

def extract_mesh(
    config_path: Path,
    output_dir: Path,
    method: str = "poisson",
    target_faces: int = 500_000,
) -> Path:
    """
    학습된 3DGS에서 폴리곤 메시 추출.

    method:
      "poisson"   : Gaussian 포인트클라우드 → Poisson 재구성 (빠름)
      "marching"  : Marching Cubes (중간 품질)
      "sugar"     : SuGaR 메시 정렬 (최고 품질, 별도 설치 필요)

    Returns
    -------
    Path : 추출된 메시 .ply 경로
    """
    _check_nerfstudio()

    mesh_dir = output_dir / "gaussian_mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    if method == "sugar":
        return _extract_sugar_mesh(config_path, mesh_dir)
    elif method == "marching":
        return _extract_marching_cubes(config_path, mesh_dir)
    else:  # poisson (기본)
        return _extract_poisson_mesh(config_path, mesh_dir, target_faces)


def _extract_poisson_mesh(
    config_path: Path,
    mesh_dir: Path,
    target_faces: int,
) -> Path:
    """nerfstudio 내장 Poisson 메시 추출 (가장 빠름)."""
    cmd = [
        "ns-export", "poisson",
        "--load-config", str(config_path),
        "--output-dir", str(mesh_dir),
        "--num-points", "3000000",
        "--remove-outliers", "True",
        "--estimate-normals", "True",
        "--target-num-faces", str(target_faces),
        "--use-bounding-box", "True",
    ]
    logger.info("[GaussianPipeline] Poisson 메시 추출 중...")
    subprocess.run(cmd, check=True)

    ply_files = list(mesh_dir.glob("*.ply"))
    if not ply_files:
        raise FileNotFoundError(f"추출된 .ply 없음: {mesh_dir}")
    return ply_files[0]


def _extract_marching_cubes(config_path: Path, mesh_dir: Path) -> Path:
    """Marching Cubes 메시 추출."""
    cmd = [
        "ns-export", "marching-cubes",
        "--load-config", str(config_path),
        "--output-dir", str(mesh_dir),
        "--resolution", "512",
    ]
    logger.info("[GaussianPipeline] Marching Cubes 메시 추출 중...")
    subprocess.run(cmd, check=True)

    ply_files = list(mesh_dir.glob("*.ply"))
    if not ply_files:
        raise FileNotFoundError(f"추출된 .ply 없음: {mesh_dir}")
    return ply_files[0]


def _extract_sugar_mesh(config_path: Path, mesh_dir: Path) -> Path:
    """
    SuGaR 메시 추출: Gaussian을 표면에 정렬 후 고품질 폴리곤 메시 생성.
    텍스처 품질이 가장 뛰어남.

    SuGaR 설치:
        git clone https://github.com/Anttwo/SuGaR.git models/SuGaR
        pip install -r models/SuGaR/requirements.txt

    참고: SuGaR은 3DGS 학습 결과(.ply)를 입력으로 받음.
    """
    ROOT = Path(__file__).parent.parent
    sugar_dir = ROOT / "models" / "SuGaR"

    if not sugar_dir.exists():
        raise FileNotFoundError(
            f"SuGaR 없음: {sugar_dir}\n"
            "설치: git clone https://github.com/Anttwo/SuGaR.git models/SuGaR\n"
            "     pip install -r models/SuGaR/requirements.txt"
        )

    # nerfstudio 학습 결과에서 .ply 찾기 (Gaussian splat 파일)
    ns_dir = config_path.parent
    splat_files = list(ns_dir.rglob("splat.ply")) + list(ns_dir.rglob("point_cloud.ply"))
    if not splat_files:
        raise FileNotFoundError(f"Gaussian splat .ply 없음: {ns_dir}")
    splat_ply = splat_files[-1]

    cmd = [
        sys.executable,
        str(sugar_dir / "train_coarse_density.py"),
        "-s", str(config_path.parent.parent.parent / "data"),
        "-c", str(splat_ply),
        "-o", str(mesh_dir),
        "--n_iterations_density", "7000",
        "--n_vertices_in_mesh", "200000",
    ]
    logger.info("[GaussianPipeline] SuGaR 메시 추출 중 (최고 품질, 시간 소요)...")
    subprocess.run(cmd, check=True)

    ply_files = list(mesh_dir.rglob("*.ply"))
    obj_files = list(mesh_dir.rglob("*.obj"))
    candidates = obj_files or ply_files
    if not candidates:
        raise FileNotFoundError(f"SuGaR 출력 메시 없음: {mesh_dir}")
    return candidates[-1]


# ──────────────────────────────────────────────
# Unity 좌표계 변환 + 내보내기
# ──────────────────────────────────────────────

def export_to_unity(
    mesh_path: Path,
    output_dir: Path,
    existing_layout_json: Optional[Path] = None,
) -> dict:
    """
    3DGS 추출 메시를 Unity 좌표계(Y-up, left-hand)로 변환 후 저장.

    기존 파이프라인의 room.obj 위치에 저장 → FurnitureImporter.cs와 호환.

    Parameters
    ----------
    mesh_path    : 추출된 .ply 또는 .obj 경로
    output_dir   : Unity output 디렉터리
    existing_layout_json : 기존 DBSCAN 파이프라인의 furniture_layout.json (가구 물리용)

    Returns
    -------
    dict : {'room_mesh': Path, 'layout_json': Path}
    """
    import open3d as o3d

    output_dir = Path(output_dir)
    meshes_dir = output_dir / "meshes"
    json_dir   = output_dir / "json"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    # ── 메시 로드 ──
    mesh_path = Path(mesh_path)
    logger.info(f"[GaussianPipeline] 메시 로드: {mesh_path}")

    if mesh_path.suffix.lower() == ".ply":
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    else:
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))

    if len(mesh.vertices) == 0:
        raise ValueError(f"메시 로드 실패 또는 비어있음: {mesh_path}")

    n_orig = len(mesh.triangles)
    logger.info(f"[GaussianPipeline] 원본 메시: {n_orig:,} 삼각형")

    # ── Unity 좌표계 변환: X축 반전 (right-hand → left-hand) ──
    verts = np.asarray(mesh.vertices)
    verts[:, 0] *= -1  # X 반전
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(
        np.asarray(mesh.triangles)[:, ::-1]  # 와인딩 순서 반전
    )
    mesh.compute_vertex_normals()

    # ── 노이즈 제거 + 단순화 ──
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()

    # ── OBJ 저장 (room.obj 위치) ──
    room_obj_path = meshes_dir / "room_3dgs.obj"
    o3d.io.write_triangle_mesh(str(room_obj_path), mesh, write_vertex_normals=True)
    logger.info(f"[GaussianPipeline] room_3dgs.obj 저장: {room_obj_path} ({len(mesh.triangles):,} tri)")

    # ── furniture_layout.json 업데이트 ──
    # 기존 DBSCAN 파이프라인의 JSON이 있으면 room_mesh_file 필드를 3DGS 메시로 업데이트
    layout_json_path = json_dir / "furniture_layout.json"
    if existing_layout_json and Path(existing_layout_json).exists():
        shutil.copy(existing_layout_json, layout_json_path)
        with open(layout_json_path, encoding="utf-8") as f:
            layout = json.load(f)
        layout.setdefault("scan_info", {})["room_mesh_file"] = "room_3dgs.obj"
        layout["scan_info"]["reconstruction_method"] = "gaussian_splatting"
        with open(layout_json_path, "w", encoding="utf-8") as f:
            json.dump(layout, f, ensure_ascii=False, indent=2)
        logger.info("[GaussianPipeline] furniture_layout.json room_mesh_file → room_3dgs.obj 업데이트")
    else:
        # JSON이 없으면 최소 구조 생성
        layout = {
            "scan_info": {
                "source": "gaussian_splatting",
                "room_mesh_file": "room_3dgs.obj",
                "reconstruction_method": "gaussian_splatting",
                "coordinate_system": "Unity(Y-up, left-hand)",
                "unit": "meters",
                "floor_y": 0.0,
            },
            "furniture": [],
        }
        with open(layout_json_path, "w", encoding="utf-8") as f:
            json.dump(layout, f, ensure_ascii=False, indent=2)

    return {"room_mesh": room_obj_path, "layout_json": layout_json_path}


# ──────────────────────────────────────────────
# 공개 API: 전체 파이프라인 실행
# ──────────────────────────────────────────────

def run_gaussian_pipeline(cfg: GaussianPipelineConfig) -> dict:
    """
    HoloLens 캡처 데이터 → 3DGS 학습 → 메시 추출 → Unity 출력.

    Returns
    -------
    dict : {'room_mesh': Path, 'layout_json': Path, 'config': Path}
    """
    data_dir   = Path(cfg.data_dir)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("[GaussianPipeline] 3DGS 파이프라인 시작")
    logger.info(f"  데이터: {data_dir}")
    logger.info(f"  출력:   {output_dir}")
    logger.info(f"  학습:   {cfg.n_iterations}회 반복")
    logger.info(f"  메시:   {cfg.mesh_method}")
    logger.info("=" * 60)

    t0 = time.time()

    # STEP 1: 데이터 준비
    logger.info("\n[STEP 1/3] 데이터 준비...")
    prepared_dir = prepare_nerfstudio_data(data_dir)

    # STEP 2: 3DGS 학습
    logger.info("\n[STEP 2/3] 3DGS 학습...")
    config_path = train_gaussian_splatting(
        data_dir=prepared_dir,
        output_dir=output_dir,
        n_iterations=cfg.n_iterations,
    )

    # STEP 3: 메시 추출
    logger.info(f"\n[STEP 3/3] 메시 추출 ({cfg.mesh_method})...")
    mesh_path = extract_mesh(
        config_path=config_path,
        output_dir=output_dir,
        method=cfg.mesh_method,
        target_faces=cfg.target_faces,
    )

    # STEP 4: Unity 내보내기
    logger.info("\n[STEP 4/4] Unity 내보내기...")
    # 기존 DBSCAN 파이프라인의 JSON이 있으면 재활용 (가구 물리용)
    existing_json = output_dir / "json" / "furniture_layout.json"
    result = export_to_unity(
        mesh_path=mesh_path,
        output_dir=output_dir,
        existing_layout_json=existing_json if existing_json.exists() else None,
    )

    elapsed = time.time() - t0
    logger.info(f"\n[GaussianPipeline] 완료! ({elapsed/60:.1f}분 소요)")
    logger.info(f"  room_3dgs.obj : {result['room_mesh']}")
    logger.info(f"  layout.json   : {result['layout_json']}")

    result["config"] = config_path
    return result


# ──────────────────────────────────────────────
# hl2ss 캡처 헬퍼 (HoloLens USB/WiFi 직접 캡처)
# ──────────────────────────────────────────────

def capture_from_hololens(
    host: str,
    output_dir: Path,
    n_frames: int = 200,
    fps: float = 5.0,
) -> Path:
    """
    hl2ss 라이브러리를 사용해 HoloLens에서 RGB + 포즈를 실시간 캡처.

    요구사항:
        pip install hl2ss
        HoloLens에서 Research Mode 활성화 (설정 → 개발자 → Research Mode)
        hl2ss_viewer 앱 설치 (HoloLens 앱 스토어 또는 사이드로딩)

    Parameters
    ----------
    host       : HoloLens IP 주소 (USB: 127.0.0.1, WiFi: 실제 IP)
    output_dir : 캡처 저장 디렉터리
    n_frames   : 캡처할 총 프레임 수 (200프레임 ≈ 40초 @ 5fps)
    fps        : 캡처 프레임 레이트

    Returns
    -------
    Path : 캡처 데이터 디렉터리 (images/ + transforms.json)
    """
    try:
        import hl2ss
        import hl2ss_3dcv
    except ImportError:
        raise ImportError(
            "hl2ss 미설치:\n"
            "  pip install hl2ss\n"
            "  HoloLens Research Mode 활성화 필요"
        )

    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[hl2ss] HoloLens 연결: {host}")
    logger.info(f"[hl2ss] {n_frames}프레임 캡처 ({n_frames/fps:.0f}초)")

    frames_data = []
    interval = 1.0 / fps

    # ── PV 카메라 스트림 ──
    pv_port = hl2ss.StreamPort.PERSONAL_VIDEO

    client = hl2ss_3dcv.rx_decoded_pv(
        host, pv_port,
        width=1920, height=1080, framerate=30,
        profile=hl2ss.VideoProfile.H265_MAIN,
    )
    client.open()

    intrinsics = None
    last_capture = 0.0

    try:
        for i in range(n_frames):
            now = time.time()
            wait = max(0.0, interval - (now - last_capture))
            if wait > 0:
                time.sleep(wait)
            last_capture = time.time()

            data = client.get_next_packet()
            if data is None:
                continue

            img = data.payload.image        # RGB uint8 (H, W, 3)
            pose = data.pose                 # 4×4 camera-to-world

            if intrinsics is None:
                intrinsics = data.payload.intrinsics   # (fx, fy, cx, cy, ...)

            # 이미지 저장
            import cv2
            img_path = images_dir / f"{i:06d}.png"
            cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

            frames_data.append({
                "file_path": f"images/{i:06d}.png",
                "transform_matrix": pose.tolist(),
            })

            if (i + 1) % 20 == 0:
                logger.info(f"[hl2ss] {i+1}/{n_frames} 프레임 캡처")

    finally:
        client.close()

    # ── transforms.json 저장 ──
    if intrinsics is not None:
        fx, fy = float(intrinsics[0]), float(intrinsics[1])
        cx, cy = float(intrinsics[2]), float(intrinsics[3])
    else:
        fx = fy = 923.0
        cx, cy = 960.0, 540.0

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": fx, "fl_y": fy,
        "cx": cx, "cy": cy,
        "w": 1920, "h": 1080,
        "frames": frames_data,
    }
    transforms_path = output_dir / "transforms.json"
    with open(transforms_path, "w", encoding="utf-8") as f:
        json.dump(transforms, f, indent=2)

    logger.info(f"[hl2ss] 캡처 완료: {len(frames_data)}프레임 → {transforms_path}")
    return output_dir


# ──────────────────────────────────────────────
# 유틸
# ──────────────────────────────────────────────

def _check_nerfstudio() -> None:
    """nerfstudio 설치 확인."""
    if shutil.which("ns-train") is None:
        raise EnvironmentError(
            "nerfstudio 미설치 또는 PATH에 없음.\n"
            "설치: pip install nerfstudio\n"
            "확인: ns-train --help"
        )


def check_dependencies() -> dict:
    """
    3DGS 파이프라인 의존성 확인.

    Returns
    -------
    dict : {'nerfstudio': bool, 'cuda': bool, 'hl2ss': bool, 'sugar': bool}
    """
    ROOT = Path(__file__).parent.parent
    status = {}

    status["nerfstudio"] = shutil.which("ns-train") is not None

    try:
        import torch
        status["cuda"] = torch.cuda.is_available()
        if status["cuda"]:
            status["cuda_device"] = torch.cuda.get_device_name(0)
    except ImportError:
        status["cuda"] = False

    try:
        import hl2ss  # noqa: F401
        status["hl2ss"] = True
    except ImportError:
        status["hl2ss"] = False

    status["sugar"] = (ROOT / "models" / "SuGaR").exists()

    return status
