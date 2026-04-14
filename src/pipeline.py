"""
pipeline.py  (v4 - HoloLens 2)
--------------------------------
HoloLens 2 Spatial Mapping OBJ → Unity 디지털 트윈 파이프라인.

사용법:
    from src.pipeline import Pipeline, PipelineConfig
    cfg = PipelineConfig(input_file="input/SpatialMapping.obj")
    result = Pipeline(cfg).run()
    print(result.summary())
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import open3d as o3d

from .preprocess import preprocess, mesh_to_pointcloud, PreprocessConfig
from .segmentation import segment_furniture, SegmentationConfig, FurnitureSegment
from .mesh_reconstruction import reconstruct_all, MeshConfig, FurnitureMesh
from .unity_export import export_all
from .room_export import export_room_mesh

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """파이프라인 설정"""

    # 입력: HoloLens 2 SpatialMapping.obj 또는 .ply
    input_file: str = ""

    # PointNet++ pretrained weight (.pth)
    # None이면 DBSCAN 폴백 (클래스 구분 없이 클러스터 분리)
    weight_path: Optional[str] = None

    # 출력
    output_dir: str = "output"
    overwrite_output: bool = True

    # ── 방 전체 메시 export ──
    # HoloLens OBJ를 클린업 후 room.obj로 Unity에 그대로 올림
    export_room: bool = True
    room_max_triangles: int = 300_000   # room.obj 최대 삼각형 수

    # ── 컬러 옵션 ──
    # HoloLens 메시에 vertex color가 있으면 보존 (OBJ + JSON 모두)
    with_color: bool = True

    # 각 단계 설정
    preprocess_cfg: PreprocessConfig = field(default_factory=PreprocessConfig)
    segmentation_cfg: SegmentationConfig = field(default_factory=SegmentationConfig)
    mesh_cfg: MeshConfig = field(default_factory=MeshConfig)

    # 디버깅: 중간 결과 저장
    save_preprocessed_pcd: bool = False
    save_segmented_pcds: bool = False


@dataclass
class PipelineResult:
    """파이프라인 실행 결과"""
    segments: List[FurnitureSegment]
    meshes: List[FurnitureMesh]
    layout_json_path: Path
    room_mesh_path: Optional[Path]
    elapsed_seconds: float

    def summary(self) -> str:
        lines = [
            "=" * 55,
            "[v4] HoloLens 디지털 트윈 파이프라인 완료",
            f"  가구 인스턴스: {len(self.segments)}개",
            f"  생성된 메시:   {len(self.meshes)}개",
            f"  레이아웃 JSON: {self.layout_json_path}",
        ]
        if self.room_mesh_path:
            lines.append(f"  방 전체 메시:  {self.room_mesh_path}")
        lines += [
            f"  소요 시간:     {self.elapsed_seconds:.1f}초",
            "=" * 55,
        ]
        for m in self.meshes:
            lines.append(f"  {m}")
        return "\n".join(lines)


class Pipeline:
    """
    HoloLens 2 스캔 데이터 → Unity 디지털 트윈 파이프라인.

    Steps:
        1. OBJ/PLY 로드 → PointCloud 변환
        1b. (옵션) room.obj export — HoloLens 메시 전체를 Unity에 그대로
        2. 전처리 (노이즈 제거, 바닥/천장/벽 제거)
        3. 가구 세그멘테이션 (PointNet++ 또는 DBSCAN)
        4. 메시 재구성 (Poisson → BPA → Alpha → BBox)
        5. Unity export (OBJ 메시 + furniture_layout.json)
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        if not self.cfg.input_file:
            raise ValueError("PipelineConfig.input_file을 설정하세요.")
        if not Path(self.cfg.input_file).exists():
            raise FileNotFoundError(f"입력 파일이 없습니다: {self.cfg.input_file}")

    def run(self) -> PipelineResult:
        t0 = time.time()
        logger.info("=" * 55)
        logger.info("[v4] HoloLens 디지털 트윈 파이프라인 시작")
        logger.info(f"  입력: {self.cfg.input_file}")
        logger.info(f"  출력: {self.cfg.output_dir}")
        logger.info(f"  방 전체 메시: {self.cfg.export_room}")
        logger.info(f"  컬러 지원:   {self.cfg.with_color}")
        logger.info("=" * 55)

        raw_mesh, pcd = self._step_load()
        room_path     = self._step_export_room(raw_mesh)
        pcd           = self._step_preprocess(pcd)
        segments      = self._step_segment(pcd)
        meshes        = self._step_reconstruct(segments)
        json_path     = self._step_export(meshes, room_path)

        elapsed = time.time() - t0
        result = PipelineResult(
            segments=segments,
            meshes=meshes,
            layout_json_path=json_path,
            room_mesh_path=room_path,
            elapsed_seconds=elapsed,
        )
        logger.info(result.summary())
        return result

    # ──────────────────────────────────────────────
    # Steps
    # ──────────────────────────────────────────────

    def _step_load(self):
        """Step 1: HoloLens OBJ(TriangleMesh) 또는 PLY(PointCloud) 로드.

        Returns
        -------
        (raw_mesh, pcd)
            raw_mesh : TriangleMesh or None  — OBJ 원본 (room export용)
            pcd      : PointCloud            — 전처리 입력
        """
        path = Path(self.cfg.input_file)
        ext  = path.suffix.lower()
        logger.info(f"[Step 1/5] 입력 로드: {path.name}")

        if ext == ".obj":
            mesh = o3d.io.read_triangle_mesh(str(path))
            if len(mesh.vertices) == 0:
                raise ValueError(f"OBJ 로드 실패 또는 빈 메시: {path}")
            logger.info(
                f"  메시 로드: {len(mesh.vertices):,}v / "
                f"{len(mesh.triangles):,}t"
                + (" / 컬러 있음" if mesh.has_vertex_colors() else "")
            )
            pcd = mesh_to_pointcloud(mesh, self.cfg.preprocess_cfg)
            return mesh, pcd

        elif ext in (".ply", ".pcd"):
            pcd = o3d.io.read_point_cloud(str(path))
            if len(pcd.points) == 0:
                raise ValueError(f"포인트클라우드가 비어있습니다: {path}")
            logger.info(f"  포인트클라우드 로드: {len(pcd.points):,}개")
            return None, pcd

        else:
            raise ValueError(f"지원하지 않는 파일 형식: {ext} (OBJ 또는 PLY 사용)")

    def _step_export_room(self, raw_mesh) -> Optional[Path]:
        """Step 1b: 방 전체 메시 → room.obj export (OBJ 입력일 때만)."""
        if not self.cfg.export_room or raw_mesh is None:
            return None
        logger.info("[Step 1b] 방 전체 메시 export")
        return export_room_mesh(
            mesh=raw_mesh,
            output_dir=self.cfg.output_dir,
            max_triangles=self.cfg.room_max_triangles,
            with_color=self.cfg.with_color,
        )

    def _step_preprocess(self, pcd):
        """Step 2: 전처리"""
        logger.info("[Step 2/5] 전처리")
        pcd = preprocess(pcd, self.cfg.preprocess_cfg)

        if self.cfg.save_preprocessed_pcd:
            out = Path(self.cfg.output_dir) / "debug" / "preprocessed.ply"
            out.parent.mkdir(parents=True, exist_ok=True)
            o3d.io.write_point_cloud(str(out), pcd)
            logger.info(f"  전처리 결과 저장: {out}")

        return pcd

    def _step_segment(self, pcd) -> List[FurnitureSegment]:
        """Step 3: 가구 세그멘테이션"""
        logger.info("[Step 3/5] 가구 세그멘테이션")
        segments = segment_furniture(
            pcd,
            weight_path=self.cfg.weight_path,
            cfg=self.cfg.segmentation_cfg,
        )

        if self.cfg.save_segmented_pcds and segments:
            debug_dir = Path(self.cfg.output_dir) / "debug" / "segments"
            debug_dir.mkdir(parents=True, exist_ok=True)
            for seg in segments:
                seg_path = debug_dir / f"{seg.label}_{seg.instance_id:02d}.ply"
                o3d.io.write_point_cloud(str(seg_path), seg.pcd)
            logger.info(f"  세그먼트 PCD 저장: {debug_dir}")

        return segments

    def _step_reconstruct(self, segments: List[FurnitureSegment]) -> List[FurnitureMesh]:
        """Step 4: 가구별 메시 재구성"""
        logger.info("[Step 4/5] 메시 재구성")
        return reconstruct_all(segments, self.cfg.mesh_cfg)

    def _step_export(self, meshes: List[FurnitureMesh], room_path: Optional[Path]) -> Path:
        """Step 5: Unity용 OBJ + JSON export"""
        logger.info("[Step 5/5] Unity export")
        return export_all(
            meshes,
            output_dir=self.cfg.output_dir,
            overwrite=self.cfg.overwrite_output,
            with_color=self.cfg.with_color,
            room_mesh_path=room_path,
        )
