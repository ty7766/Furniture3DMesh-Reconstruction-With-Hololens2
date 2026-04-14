// FurnitureImporter.cs
// earthquake_scan_v4 파이프라인 출력(furniture_layout.json + OBJ)을
// Unity 씬에 자동 배치하는 임포터.
//
// 사용법:
//   1. 빈 GameObject에 FurnitureImporter 컴포넌트 추가
//   2. Inspector에서 JsonPath / MeshDir 설정
//   3. Inspector 우클릭 → "Import Furniture" 클릭
//   4. (옵션) "Import Room Mesh" 클릭 → 방 전체 메시도 로드
//
// 파이프라인 출력 기준:
//   - 방 전체 메시:   output/meshes/room.obj → RoomMesh GameObject
//   - 메시 피벗:      바닥 중심 (bottom-center)
//   - position_bottom → transform.position (직접 사용 가능)
//   - rotation_y      → transform.eulerAngles.y
//   - collider.center → BoxCollider.center  (Y = height/2)
//   - collider.size   → BoxCollider.size

using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

#if UNITY_EDITOR
using UnityEditor;
#endif

public class FurnitureImporter : MonoBehaviour
{
    [Header("경로 설정 (프로젝트 루트 기준 상대경로 또는 절대경로)")]
    public string jsonPath = "output/json/furniture_layout.json";
    public string meshDir  = "output/meshes";

    [Header("재질 (null이면 기본 Standard 재질)")]
    public Material defaultMaterial;
    public Material roomMeshMaterial;   // 방 전체 메시용 재질 (반투명 추천)

    [Header("옵션")]
    public bool loadRoomMeshOnImport = true;   // 가구 임포트 시 room.obj도 함께 로드
    public bool showColliderGizmo    = false;

    // 씬에서 이미 생성한 가구 루트
    private GameObject _furnitureRoot;
    private GameObject _roomMeshGo;

    // ── 에디터에서 호출 ──────────────────────────────────────

    [ContextMenu("Import Furniture")]
    public void ImportFurniture()
    {
        ClearPrevious();

        string absJson = AbsPath(jsonPath);
        if (!File.Exists(absJson))
        {
            Debug.LogError($"[FurnitureImporter] JSON 파일 없음: {absJson}");
            return;
        }

        string json = File.ReadAllText(absJson);
        var layout  = JsonUtility.FromJson<FurnitureLayout>(json);

        if (layout == null || layout.furniture == null || layout.furniture.Count == 0)
        {
            Debug.LogWarning("[FurnitureImporter] JSON에 가구 없음.");
            return;
        }

        _furnitureRoot = new GameObject("FurnitureLayout");
        _furnitureRoot.transform.SetParent(transform, false);

        // ── 방 전체 메시 로드 ──────────────────────────────────
        if (loadRoomMeshOnImport && layout.scan_info != null &&
            !string.IsNullOrEmpty(layout.scan_info.room_mesh_file))
        {
            ImportRoomMeshInternal(
                Path.Combine(AbsPath(meshDir), layout.scan_info.room_mesh_file)
            );
        }

        string absMeshDir = AbsPath(meshDir);
        int imported = 0, skipped = 0;

        foreach (var item in layout.furniture)
        {
            string objPath = Path.Combine(absMeshDir, item.mesh_file);
            if (!File.Exists(objPath))
            {
                Debug.LogWarning($"[FurnitureImporter] OBJ 없음: {objPath}  → 스킵");
                skipped++;
                continue;
            }

            Mesh mesh = SimpleObjLoader.LoadFromFile(objPath);
            if (mesh == null)
            {
                skipped++;
                continue;
            }

            GameObject go = new GameObject(item.name);
            go.transform.SetParent(_furnitureRoot.transform, false);

            // ── 위치 / 회전 ──────────────────────────────────
            // 피벗이 바닥 중심이므로 position_bottom을 transform.position 으로 직접 사용
            go.transform.position = ToVec3(item.position_bottom);
            go.transform.rotation = Quaternion.Euler(0f, item.rotation_y, 0f);

            // ── 메시 렌더러 ──────────────────────────────────
            var mf = go.AddComponent<MeshFilter>();
            mf.sharedMesh = mesh;

            var mr = go.AddComponent<MeshRenderer>();
            mr.sharedMaterial = defaultMaterial != null
                ? defaultMaterial
                : GetOrCreateDefaultMat();

            // ── BoxCollider ──────────────────────────────────
            // collider.center: 로컬 Y = height/2 (피벗이 바닥이기 때문)
            // collider.size  : [width, height, depth]
            var bc = go.AddComponent<BoxCollider>();
            if (item.collider != null)
            {
                bc.center = ToVec3(item.collider.center);
                bc.size   = ToVec3(item.collider.size);
            }
            else
            {
                // 폴백: bbox_size 직접 사용
                var s = ToVec3(item.bbox_size);
                bc.center = new Vector3(0f, s.y / 2f, 0f);
                bc.size   = s;
            }

            // ── 태그 & 레이어 (선택) ─────────────────────────
            go.tag = "Furniture";   // Furniture 태그가 없으면 에러 → 주석 처리

            imported++;
        }

        Debug.Log($"[FurnitureImporter] 완료: {imported}개 배치, {skipped}개 스킵");
        Debug.Log($"  JSON floor_y = {layout.scan_info?.floor_y:F4}m");

#if UNITY_EDITOR
        EditorUtility.SetDirty(gameObject);
#endif
    }

    [ContextMenu("Import Room Mesh Only")]
    public void ImportRoomMesh()
    {
        string absJson = AbsPath(jsonPath);
        if (!File.Exists(absJson)) { Debug.LogError("[FurnitureImporter] JSON 없음"); return; }
        var layout = JsonUtility.FromJson<FurnitureLayout>(File.ReadAllText(absJson));
        if (layout?.scan_info?.room_mesh_file == null)
        {
            // JSON에 room_mesh_file 없으면 room.obj 직접 시도
            ImportRoomMeshInternal(Path.Combine(AbsPath(meshDir), "room.obj"));
            return;
        }
        ImportRoomMeshInternal(Path.Combine(AbsPath(meshDir), layout.scan_info.room_mesh_file));
    }

    private void ImportRoomMeshInternal(string objPath)
    {
        if (!File.Exists(objPath))
        {
            Debug.LogWarning($"[FurnitureImporter] room.obj 없음: {objPath}");
            return;
        }

        // 기존 방 메시 제거
        if (_roomMeshGo != null)
        {
#if UNITY_EDITOR
            DestroyImmediate(_roomMeshGo);
#else
            Destroy(_roomMeshGo);
#endif
        }

        Mesh roomMesh = SimpleObjLoader.LoadFromFile(objPath);
        if (roomMesh == null) return;

        _roomMeshGo = new GameObject("RoomMesh");
        _roomMeshGo.transform.SetParent(transform, false);

        var mf = _roomMeshGo.AddComponent<MeshFilter>();
        mf.sharedMesh = roomMesh;

        var mr = _roomMeshGo.AddComponent<MeshRenderer>();
        mr.sharedMaterial = roomMeshMaterial != null
            ? roomMeshMaterial
            : GetOrCreateRoomMat();

        // 방 메시에 MeshCollider 추가 (물리 충돌용)
        var mc = _roomMeshGo.AddComponent<MeshCollider>();
        mc.sharedMesh = roomMesh;

        Debug.Log($"[FurnitureImporter] room.obj 로드 완료: {roomMesh.vertexCount}v / {roomMesh.triangles.Length / 3}t");
    }

    [ContextMenu("Clear Furniture")]
    public void ClearPrevious()
    {
        if (_furnitureRoot != null)
        {
#if UNITY_EDITOR
            DestroyImmediate(_furnitureRoot);
#else
            Destroy(_furnitureRoot);
#endif
            _furnitureRoot = null;
        }

        // 혹시 씬에 남아있는 이전 루트도 제거
        var old = transform.Find("FurnitureLayout");
        if (old != null)
        {
#if UNITY_EDITOR
            DestroyImmediate(old.gameObject);
#else
            Destroy(old.gameObject);
#endif
        }
    }

    // Play 모드 시작 시 자동 임포트 (원하면 활성화)
    // void Start() => ImportFurniture();

    // ── 유틸 ────────────────────────────────────────────────

    private string AbsPath(string path)
    {
        if (Path.IsPathRooted(path)) return path;
#if UNITY_EDITOR
        // 에디터: 프로젝트 Assets 폴더 상위(프로젝트 루트) 기준
        return Path.GetFullPath(Path.Combine(Application.dataPath, "..", path));
#else
        // 빌드: StreamingAssets 기준
        return Path.Combine(Application.streamingAssetsPath, path);
#endif
    }

    private static Vector3 ToVec3(float[] arr)
    {
        if (arr == null || arr.Length < 3) return Vector3.zero;
        return new Vector3(arr[0], arr[1], arr[2]);
    }

    private static Material _defaultMat;
    private static Material GetOrCreateDefaultMat()
    {
        if (_defaultMat == null)
        {
            _defaultMat = new Material(Shader.Find("Standard"))
            {
                name = "FurnitureDefault"
            };
            _defaultMat.color = new Color(0.8f, 0.75f, 0.65f);
        }
        return _defaultMat;
    }

    private static Material _roomMat;
    private static Material GetOrCreateRoomMat()
    {
        if (_roomMat == null)
        {
            _roomMat = new Material(Shader.Find("Standard"))
            {
                name = "RoomMeshDefault"
            };
            // 방 메시: 밝은 회색, 약간 투명 (가구가 보이도록)
            _roomMat.color = new Color(0.85f, 0.85f, 0.85f, 0.6f);
            // 투명 렌더링 활성화
            _roomMat.SetFloat("_Mode", 2);
            _roomMat.SetInt("_SrcBlend", (int)UnityEngine.Rendering.BlendMode.SrcAlpha);
            _roomMat.SetInt("_DstBlend", (int)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
            _roomMat.SetInt("_ZWrite", 0);
            _roomMat.DisableKeyword("_ALPHATEST_ON");
            _roomMat.EnableKeyword("_ALPHABLEND_ON");
            _roomMat.DisableKeyword("_ALPHAPREMULTIPLY_ON");
            _roomMat.renderQueue = 3000;
        }
        return _roomMat;
    }

    // ── JSON 데이터 구조 ─────────────────────────────────────

    [Serializable]
    public class FurnitureLayout
    {
        public ScanInfo scan_info;
        public List<FurnitureItem> furniture;
    }

    [Serializable]
    public class ScanInfo
    {
        public string source;
        public int    total_furniture;
        public string room_mesh_file;      // 방 전체 메시 파일명 (없으면 null)
        public string coordinate_system;
        public string unit;
        public float  floor_y;
        public bool   with_color;          // vertex color 포함 여부
    }

    [Serializable]
    public class FurnitureItem
    {
        public string  name;
        public string  label;
        public int     class_id;
        public int     instance_id;
        public string  mesh_file;
        public float[] center;
        public float[] position_bottom;
        public float[] bbox_size;
        public ColliderData collider;
        public float   rotation_y;
        public int     n_triangles;
        public string  reconstruction_method;
    }

    [Serializable]
    public class ColliderData
    {
        public string  type;
        public float[] center;
        public float[] size;
    }
}
