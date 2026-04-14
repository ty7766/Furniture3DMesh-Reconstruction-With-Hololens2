# earthquake_scan_v4

**HoloLens 2 공간 스캔 → Unity 디지털 트윈 + 지진 시뮬레이션 파이프라인**

HoloLens 2로 실내를 스캔하면 가구를 자동으로 인식·재구성하고,
물리 파라미터(질량·무게중심·마찰계수)를 추정해 Unity에서 지진 시뮬레이션을 실행합니다.

---

## 파이프라인 구조

```
HoloLens 2 스캔
      │  SpatialMapping.obj (또는 WiFi POST /scan)
      ▼
┌─────────────────────────────────────────────────────┐
│  1. Load          OBJ/PLY/PCD 로드                  │
│  2. Preprocess    노이즈 제거 → Voxel → Normal 추정  │
│  3. Segmentation  PointNet++ 또는 DBSCAN 폴백        │
│                   → 13 클래스 (chair/table/sofa/...) │
│  4. Mesh Recon    Poisson → BPA → Parametric        │
│                   (의자/테이블 다리 항상 생성)         │
│  5. Weight Est.   질량·CoM·관성·마찰계수 추정         │
│                   (MRWA + Isobe 2018 + Yeow 2018)    │
│  6. Export        output/meshes/*.obj               │
│                   output/json/furniture_layout.json  │
└─────────────────────────────────────────────────────┘
      │
      ▼
Unity 디지털 트윈
  - room.obj          방 전체 메시
  - chair_00.obj 등   가구별 파라메트릭 메시
  - furniture_layout.json
      → position / rotation / bbox
      → physics: mass_kg / com_local / inertia / stability_angle / friction
      │
      ▼
EarthquakeSimulator.cs
  - P파 충격 + S파 주진동 (sin 파형)
  - 가구별 물리 파라미터 적용 (Rigidbody)
  - 전도 판정: stability_angle_deg 기반
```

### 무게 추정 데이터 출처

| 소스 | 기관 | 사용 데이터 |
|------|------|-----------|
| [MRWA](https://www.merseysidewda.gov.uk/average-weights/) | 영국 지방정부 | 가구별 평균 질량 (실측) |
| [Isobe et al. 2018](https://doi.org/10.1002/2475-8876.1015) | NIED E-Defense | 무게중심 높이 비율 |
| [Yeow et al. 2018](https://bulletin.nzsee.org.nz/article/view/41) | NZSEE | 마찰계수 (카펫·비닐 × 바퀴유무) |

MRWA 참조값 대비 평균 절대오차 **6.4%** (8종 가구 검증)

---

## 파일 구조

```
earthquake_scan_v4/
├── run.py                      # CLI 진입점
├── requirements.txt
├── input/                      # HoloLens OBJ 입력 (gitignore)
├── output/                     # 출력 결과 (gitignore)
├── server/
│   └── receiver.py             # Flask 서버 (HoloLens WiFi 수신)
├── src/
│   ├── pipeline.py             # 파이프라인 오케스트레이터
│   ├── preprocess.py           # 전처리 (노이즈·바닥·천장 제거)
│   ├── segmentation.py         # PointNet++ / DBSCAN 세그멘테이션
│   ├── mesh_reconstruction.py  # Poisson / BPA / 파라메트릭 메시
│   ├── primitive_fitting.py    # 클래스별 기하학적 프리미티브
│   ├── room_export.py          # 방 전체 메시 export
│   ├── unity_export.py         # OBJ + JSON export
│   ├── weight_estimation.py    # 무게·물리 파라미터 추정
│   └── gaussian_pipeline.py    # 3DGS 파이프라인 (선택)
├── unity/
│   ├── Scripts/
│   │   ├── SimpleObjLoader.cs      # 런타임 OBJ 파서
│   │   └── FurnitureImporter.cs    # JSON → 씬 자동 배치
│   └── HoloLens2App/
│       ├── MeshCapture.cs          # Scene Understanding SDK
│       ├── DataUploader.cs         # 서버 전송 + OBJ 다운로드
│       ├── ScanController.cs       # 상태 머신
│       ├── FurnitureVisualizer.cs  # OBJ 렌더링 + Rigidbody 설정
│       └── EarthquakeSimulator.cs  # 지진 물리 시뮬레이션
└── tests/
    ├── generate_test_room.py   # 합성 테스트 방 생성
    └── test_pipeline.py        # E2E 테스트 (6개)
```

---

## 설치

### 요구사항

- Python 3.10+
- CUDA GPU (3DGS 모드 사용 시, 기본 모드는 CPU 가능)
- Unity 2022.3 LTS + Mixed Reality Toolkit (HoloLens 배포 시)

### Python 패키지

```bash
pip install -r requirements.txt
```

> **requirements.txt 주요 패키지**
> `open3d==0.19.0`, `torch>=2.0`, `scikit-learn`, `scipy`, `flask`, `flask-cors`

### PointNet++ (선택, 정밀 세그멘테이션)

없으면 DBSCAN 폴백으로 자동 동작합니다.

```bash
git clone https://github.com/yanx27/Pointnet_Pointnet2_pytorch.git models/Pointnet2
# S3DIS pretrained weight를 models/Pointnet2/ 에 배치
```

---

## 실행 방법

### 기본 모드 — OBJ → 가구 메시 + JSON

```bash
# HoloLens Device Portal에서 SpatialMapping.obj 다운로드 후
python run.py input/SpatialMapping.obj

# PointNet++ weight 사용 (정밀 세그멘테이션)
python run.py input/SpatialMapping.obj --weights models/Pointnet2/log/.../best_model.pth

# 방 전체 메시만 (빠름)
python run.py input/SpatialMapping.obj --room-only

# 벽 제거 + 디버그 저장
python run.py input/SpatialMapping.obj --walls --debug
```

출력:
```
output/
├── meshes/
│   ├── room.obj          # 방 전체 메시
│   ├── chair_00.obj      # 가구별 파라메트릭 메시
│   └── ...
└── json/
    └── furniture_layout.json   # Unity 배치 + physics 데이터
```

### WiFi 서버 모드 — HoloLens에서 직접 전송

```bash
python -m server.receiver
# → http://<PC_IP>:5000 에서 수신 대기
# HoloLens 앱에서 해당 IP로 POST /scan 전송
```

### USB 모드 — Device Portal 수동 다운로드

1. USB-C로 HoloLens ↔ PC 연결
2. 브라우저에서 `http://127.0.0.1:10080` (Windows Device Portal)
3. Mixed Reality → Spatial Mapping → Export
4. 다운로드 파일을 `input/` 에 복사
5. `python run.py input/SpatialMapping.obj`

### 3DGS 모드 — 포토리얼리스틱 (선택)

```bash
# 의존성 설치
pip install nerfstudio

# 의존성 확인
python run.py --check-deps

# HoloLens Research Mode로 직접 캡처
python run.py --mode capture --hololens-ip 127.0.0.1 --data-dir captures/

# 3DGS 학습
python run.py --mode gaussian --data-dir captures/ --gaussian-iters 30000

# 하이브리드 (OBJ 물리 + 3DGS 시각, 권장)
python run.py input/SpatialMapping.obj --mode hybrid --data-dir captures/
```

### 테스트

```bash
python tests/test_pipeline.py
# → 6개 테스트 통과 확인
```

---

## furniture_layout.json 구조

```jsonc
{
  "scan_info": {
    "source": "HoloLens2",
    "total_furniture": 5,
    "room_mesh_file": "room.obj",
    "coordinate_system": "Y-up, left-hand (Unity)",
    "unit": "meters"
  },
  "furniture": [
    {
      "name": "chair_00",
      "label": "chair",
      "class_id": 8,
      "mesh_file": "chair_00.obj",
      "position_bottom": [1.2, 0.0, 0.8],
      "bbox_size": [0.55, 0.90, 0.55],
      "collider": { "type": "box", "center": [0, 0.45, 0], "size": [0.55, 0.90, 0.55] },
      "rotation_y": 15.0,
      "physics": {
        "mass_kg": 11.2,
        "com_local": [0.0, 0.396, 0.0],
        "inertia_principal": [0.121, 0.082, 0.121],
        "stability_angle_deg": 28.5,
        "friction_static": 0.40,
        "friction_dynamic": 0.38,
        "confidence": 0.88
      }
    }
  ]
}
```

---

## Unity 사용법

### 기본 (PC에서 파일 임포트)

1. `output/` 폴더를 Unity 프로젝트로 복사
2. `FurnitureImporter` 컴포넌트 → **Import Furniture** 클릭
3. 가구 + room.obj 자동 배치됨

### HoloLens 앱 (런타임)

| 스크립트 | 역할 |
|---------|------|
| `MeshCapture.cs` | Scene Understanding SDK로 공간 스캔 |
| `DataUploader.cs` | POST /scan → 서버 전송, OBJ 다운로드 |
| `ScanController.cs` | 스캔→업로드→다운로드→시각화 상태 머신 |
| `FurnitureVisualizer.cs` | OBJ 렌더링 + Rigidbody 물리 파라미터 적용 |
| `EarthquakeSimulator.cs` | 진도/시간/주파수 설정 후 지진 시뮬레이션 |

### EarthquakeSimulator 설정

- **Magnitude**: 1~10 (6 이상 = 가구 쓰러짐 발생)
- **Duration**: 지속 시간 (초)
- **Frequency**: 진동 주파수 Hz (실제 지진: 1~5Hz)
- 쓰러짐 판정: 각 가구의 `stability_angle_deg` 초과 시 (책장 10.6°, TV 7.1° 등)

---

## 세그멘테이션 클래스

| ID | 클래스 | 재구성 방법 |
|----|--------|-----------|
| 7 | table | 상판 + 원통 다리 4개 |
| 8 | chair | 좌석 + 등받이 + 원통 다리 4개 |
| 9 | sofa | 몸통 + 등받이 + 팔걸이 |
| 10 | bookcase | hollow 쉘 + 선반 자동 감지 |
| 20 | bed | 매트리스 + 헤드보드 |
| 21 | tv | 패널 + 받침대 |
| 22 | wardrobe | hollow 쉘 + 내부 빔 |
| 23 | desk | 상판 + 원통 다리 4개 |

---

## 라이선스

MIT
