#!/usr/bin/env python3
"""
run.py  (v4 - HoloLens 2)
--------------------------
HoloLens 2 SpatialMapping.obj → Unity 디지털 트윈 파이프라인 CLI.

사용법:
    # [기본 모드] OBJ → 가구 파라메트릭 메시 + room.obj
    python run.py input/SpatialMapping.obj

    # [3DGS 모드] RGB 캡처 → 포토리얼리스틱 씬 메시 (시각 품질 최고)
    python run.py --mode gaussian --data-dir captures/
    python run.py --mode gaussian --data-dir captures/ --gaussian-iters 30000
    python run.py --mode gaussian --data-dir captures/ --gaussian-mesh sugar

    # [하이브리드 모드] OBJ 가구 물리 + 3DGS 시각 메시 (권장)
    python run.py input/SpatialMapping.obj --mode hybrid --data-dir captures/

    # [HoloLens 직접 캡처] Research Mode → 3DGS (hl2ss 필요)
    python run.py --mode capture --hololens-ip 127.0.0.1 --data-dir captures/

    # 의존성 확인
    python run.py --check-deps

    # 방 전체 메시만 (가구 추출 생략)
    python run.py input/SpatialMapping.obj --room-only

    # PC 서버 실행 (HoloLens에서 WiFi로 자동 수신)
    python -m server.receiver

HoloLens → PC 연결 방법:
    1. USB 연결 후: python -m server.receiver --host 127.0.0.1
       → http://127.0.0.1:10080 Device Portal 접속
    2. WiFi 연결:   python -m server.receiver
       → PC IP 주소를 HoloLens 앱에 입력
    3. [3DGS] HoloLens Research Mode 활성화 → pip install hl2ss
       → python run.py --mode capture --hololens-ip 127.0.0.1
"""

import argparse
import logging
import sys
from pathlib import Path

from src.pipeline import Pipeline, PipelineConfig


def main():
    parser = argparse.ArgumentParser(
        description="HoloLens 2 SpatialMapping → Unity 디지털 트윈",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input",
        nargs="?",                    # --mode gaussian 시 생략 가능
        help="HoloLens 2 SpatialMapping.obj (또는 .ply) 파일 경로",
    )
    parser.add_argument(
        "--mode",
        choices=["default", "gaussian", "hybrid", "capture"],
        default="default",
        help=(
            "파이프라인 모드: "
            "default=기존 파라메트릭, "
            "gaussian=3DGS 포토리얼리스틱, "
            "hybrid=3DGS 시각+파라메트릭 물리, "
            "capture=HoloLens Research Mode 캡처"
        ),
    )
    parser.add_argument(
        "--data-dir", "-d",
        default="captures",
        help="[gaussian/hybrid/capture] RGB 캡처 디렉터리 (기본값: captures/)",
    )
    parser.add_argument(
        "--gaussian-iters",
        type=int, default=30_000,
        help="[gaussian] 3DGS 학습 반복 수 (기본값: 30000, 고품질: 100000)",
    )
    parser.add_argument(
        "--gaussian-mesh",
        choices=["poisson", "marching", "sugar"],
        default="poisson",
        help="[gaussian] 메시 추출 방법 (기본값: poisson, 최고품질: sugar)",
    )
    parser.add_argument(
        "--hololens-ip",
        default="127.0.0.1",
        help="[capture] HoloLens IP (USB: 127.0.0.1, WiFi: 실제 IP)",
    )
    parser.add_argument(
        "--capture-frames",
        type=int, default=200,
        help="[capture] 캡처할 프레임 수 (기본값: 200, ~40초)",
    )
    parser.add_argument(
        "--check-deps",
        action="store_true",
        help="3DGS 의존성 확인 (nerfstudio, CUDA, hl2ss, SuGaR)",
    )
    parser.add_argument(
        "--weights", "-w",
        default=None,
        help="PointNet++ pretrained weight 경로 (.pth). 없으면 DBSCAN 폴백.",
    )
    parser.add_argument(
        "--output", "-o",
        default="output",
        help="출력 디렉터리 (기본값: output/)",
    )
    parser.add_argument(
        "--walls",
        action="store_true",
        help="벽 제거 활성화 (HoloLens 메시에 벽 포함된 경우)",
    )
    parser.add_argument(
        "--color",
        action="store_true",
        default=True,
        help="vertex color 보존 (기본값: True). HoloLens 메시에 컬러 없으면 무시.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="vertex color 비활성화 (컬러 없는 순수 메시 저장)",
    )
    parser.add_argument(
        "--no-room-mesh",
        action="store_true",
        help="방 전체 메시(room.obj) export 건너뜀",
    )
    parser.add_argument(
        "--room-only",
        action="store_true",
        help="방 전체 메시만 export (가구 세그멘테이션 생략, 빠름)",
    )
    parser.add_argument(
        "--room-triangles",
        type=int, default=300_000,
        help="room.obj 최대 삼각형 수 (기본값: 300000)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="전처리 PCD 및 세그먼트 PCD를 output/debug/ 에 저장",
    )
    parser.add_argument(
        "--voxel", type=float, default=0.02,
        help="Voxel downsampling 크기 m (기본값: 0.02)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # ── 의존성 확인 모드 ──
    if args.check_deps:
        _check_dependencies()
        return

    # ── 캡처 모드 ──
    if args.mode == "capture":
        _run_capture(args)
        return

    # ── 3DGS 모드 ──
    if args.mode == "gaussian":
        _run_gaussian(args)
        return

    # ── 하이브리드 모드 ──
    if args.mode == "hybrid":
        if not args.input:
            print("[오류] --mode hybrid는 OBJ 파일 경로도 필요합니다.", file=sys.stderr)
            sys.exit(1)
        _run_hybrid(args)
        return

    # ── 기본 모드 ──
    if not args.input:
        parser.print_help()
        sys.exit(1)

    with_color  = not args.no_color
    export_room = not args.no_room_mesh

    cfg = PipelineConfig(
        input_file=args.input,
        weight_path=args.weights,
        output_dir=args.output,
        overwrite_output=True,
        export_room=export_room,
        room_max_triangles=args.room_triangles,
        with_color=with_color,
        save_preprocessed_pcd=args.debug,
        save_segmented_pcds=args.debug,
    )
    cfg.preprocess_cfg.remove_walls = args.walls
    cfg.preprocess_cfg.voxel_size   = args.voxel

    # --room-only 모드: 가구 세그멘테이션 생략
    if args.room_only:
        _run_room_only(cfg)
        return

    try:
        result = Pipeline(cfg).run()
        print(result.summary())
        print(f"\n완료! Unity Editor에서 '{result.layout_json_path}' 임포트하세요.")
        if result.room_mesh_path:
            print(f"방 전체 메시: '{result.room_mesh_path}' → Unity에서 SimpleObjLoader로 로드")
        sys.exit(0)
    except FileNotFoundError as e:
        print(f"[오류] {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[오류] {e}", file=sys.stderr)
        raise


def _check_dependencies():
    """3DGS 파이프라인 의존성 확인."""
    from src.gaussian_pipeline import check_dependencies
    status = check_dependencies()
    ok  = "[OK]"
    ng  = "[NG]"
    print("\n[의존성 확인]")
    print(f"  nerfstudio : {ok + ' 설치됨' if status.get('nerfstudio') else ng + ' 미설치 -> pip install nerfstudio'}")
    cuda = status.get("cuda", False)
    print(f"  CUDA GPU   : {ok + ' ' + status.get('cuda_device','') if cuda else ng + ' GPU 없음 (3DGS 학습 불가)'}")
    print(f"  hl2ss      : {ok + ' 설치됨' if status.get('hl2ss') else ng + ' 미설치 -> pip install hl2ss'}")
    print(f"  SuGaR      : {ok + ' 설치됨' if status.get('sugar') else ng + ' 미설치 -> git clone .../SuGaR models/SuGaR'}")

    ready = status.get("nerfstudio") and status.get("cuda")
    print(f"\n3DGS 파이프라인: {'실행 가능' if ready else '실행 불가 (nerfstudio + CUDA 필요)'}")


def _run_capture(args):
    """HoloLens Research Mode에서 RGB 프레임 직접 캡처."""
    from src.gaussian_pipeline import capture_from_hololens
    data_dir = Path(args.data_dir)
    print(f"\n[캡처 모드] HoloLens {args.hololens_ip} → {data_dir}")
    print(f"  프레임: {args.capture_frames}개")
    print("  HoloLens에서 Research Mode가 활성화되어 있어야 합니다.")
    print("  설정 → 업데이트 및 보안 → 개발자 → Research Mode\n")
    result = capture_from_hololens(
        host=args.hololens_ip,
        output_dir=data_dir,
        n_frames=args.capture_frames,
    )
    print(f"\n캡처 완료: {result}")
    print(f"다음 단계: python run.py --mode gaussian --data-dir {data_dir}")


def _run_gaussian(args):
    """3DGS 전용 모드: RGB 캡처 → 포토리얼리스틱 씬 메시."""
    from src.gaussian_pipeline import GaussianPipelineConfig, run_gaussian_pipeline
    cfg = GaussianPipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output,
        n_iterations=args.gaussian_iters,
        mesh_method=args.gaussian_mesh,
    )
    print(f"\n[3DGS 모드]")
    print(f"  데이터: {args.data_dir}")
    print(f"  학습:   {args.gaussian_iters}회 반복")
    print(f"  메시:   {args.gaussian_mesh}")
    print(f"  출력:   {args.output}\n")
    result = run_gaussian_pipeline(cfg)
    print(f"\n[완료] 포토리얼리스틱 씬 메시 생성!")
    print(f"  room_3dgs.obj  : {result['room_mesh']}")
    print(f"  layout.json    : {result['layout_json']}")
    print("\nUnity 사용법:")
    print("  FurnitureImporter → 'Import Room Mesh Only' 클릭")
    print("  → room_mesh_file: room_3dgs.obj 자동 로드")


def _run_hybrid(args):
    """
    하이브리드 모드: 기존 파이프라인(물리) + 3DGS(시각).

    1. OBJ → 기존 DBSCAN + 파라메트릭 파이프라인 실행 (가구 BoxCollider 생성)
    2. RGB 캡처 → 3DGS 학습 → room_3dgs.obj 생성 (포토리얼리스틱)
    3. JSON에서 room_mesh_file → room_3dgs.obj 로 교체

    Unity에서:
    - 시각: room_3dgs.obj (포토리얼리스틱 렌더링)
    - 물리: BoxCollider per furniture (지진 시뮬레이션)
    """
    from src.gaussian_pipeline import GaussianPipelineConfig, run_gaussian_pipeline

    print("\n[하이브리드 모드] 기존 파이프라인 + 3DGS")
    print("  Step 1: OBJ → 가구 물리 데이터 생성")

    with_color  = not args.no_color
    export_room = not args.no_room_mesh
    cfg = PipelineConfig(
        input_file=args.input,
        weight_path=args.weights,
        output_dir=args.output,
        overwrite_output=True,
        export_room=export_room,
        room_max_triangles=args.room_triangles,
        with_color=with_color,
        save_preprocessed_pcd=args.debug,
        save_segmented_pcds=args.debug,
    )
    cfg.preprocess_cfg.remove_walls = args.walls

    try:
        result = Pipeline(cfg).run()
        print(result.summary())
    except Exception as e:
        print(f"[경고] 기존 파이프라인 실패: {e} → 물리 데이터 없이 3DGS 계속")

    print("\n  Step 2: RGB 캡처 → 3DGS 학습 → 포토리얼리스틱 씬")
    gs_cfg = GaussianPipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output,
        n_iterations=args.gaussian_iters,
        mesh_method=args.gaussian_mesh,
    )
    gs_result = run_gaussian_pipeline(gs_cfg)

    print(f"\n[하이브리드 완료]")
    print(f"  시각 메시 (3DGS) : {gs_result['room_mesh']}")
    print(f"  물리 레이아웃    : {gs_result['layout_json']}")
    print("\nUnity에서 FurnitureImporter.cs 사용:")
    print("  - room_3dgs.obj : 포토리얼리스틱 씬 렌더링")
    print("  - BoxCollider   : 가구 지진 물리 시뮬레이션")


def _run_room_only(cfg: PipelineConfig):
    """
    가구 추출 없이 방 전체 메시만 export하는 빠른 모드.
    HoloLens에서 받자마자 빠르게 Unity에 올려볼 때 사용.
    """
    import open3d as o3d
    from src.room_export import export_room_mesh
    from pathlib import Path

    path = Path(cfg.input_file)
    if path.suffix.lower() != ".obj":
        print("[오류] --room-only 는 OBJ 파일만 지원합니다.", file=sys.stderr)
        sys.exit(1)

    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) == 0:
        print(f"[오류] OBJ 로드 실패: {path}", file=sys.stderr)
        sys.exit(1)

    print(f"방 전체 메시 export 중... ({len(mesh.triangles):,} 트라이앵글)")
    out = export_room_mesh(
        mesh=mesh,
        output_dir=cfg.output_dir,
        max_triangles=cfg.room_max_triangles,
        with_color=cfg.with_color,
    )
    if out:
        print(f"완료! room.obj 저장: {out}")
    else:
        print("[오류] room.obj 저장 실패", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
