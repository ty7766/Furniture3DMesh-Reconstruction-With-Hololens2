// DigitalTwinImporter.cs  (v4 - HoloLens 2)
// ------------------------------------------
// Unity Editor 도구.
// furniture_layout.json + OBJ 파일을 읽어 디지털 트윈 씬을 자동 구성.
//
// 메뉴: Tools > Digital Twin > Import HoloLens Scan
//
// 동작:
//   1. furniture_layout.json 선택
//   2. JSON 파싱 → 가구 목록 읽기
//   3. 각 가구마다:
//      - OBJ 메시 임포트 (Assets/DigitalTwin/Meshes/)
//      - GameObject 생성
//      - MeshFilter + MeshRenderer 할당
//      - BoxCollider 추가 (collider.size 적용)
//      - 이름/태그/레이어 설정
//   4. 부모 GameObject "DigitalTwin_Room" 아래 정리
//
// 주의: Edit 모드에서만 동작 (Play 모드 아님)

#if UNITY_EDITOR
using System;
using System.IO;
using System.Collections.Generic;
using UnityEngine;
using UnityEditor;

namespace EarthquakeScan.Editor
{
    public static class DigitalTwinImporter
    {
        private const string MENU_PATH    = "Tools/Digital Twin/Import HoloLens Scan";
        private const string ASSETS_ROOT  = "Assets/DigitalTwin";
        private const string MESHES_ROOT  = "Assets/DigitalTwin/Meshes";
        private const string ROOT_NAME    = "DigitalTwin_Room";

        // ─────────────────────────────────────────
        // 메뉴 진입점
        // ─────────────────────────────────────────

        [MenuItem(MENU_PATH)]
        public static void ImportScan()
        {
            // JSON 파일 선택
            string jsonPath = EditorUtility.OpenFilePanel(
                "furniture_layout.json 선택",
                Application.dataPath,
                "json"
            );
            if (string.IsNullOrEmpty(jsonPath)) return;

            // JSON 파싱
            FurnitureLayout layout = ParseLayout(jsonPath);
            if (layout == null || layout.furniture == null || layout.furniture.Count == 0)
            {
                EditorUtility.DisplayDialog("오류",
                    "furniture_layout.json을 파싱할 수 없거나 가구가 없습니다.", "확인");
                return;
            }

            string meshDir = Path.GetDirectoryName(jsonPath);
            int total      = layout.furniture.Count;

            // 진행 대화상자
            EditorUtility.DisplayProgressBar("디지털 트윈 임포트", "초기화 중...", 0f);

            try
            {
                // Assets/DigitalTwin/ 폴더 준비
                EnsureFolder(ASSETS_ROOT);
                EnsureFolder(MESHES_ROOT);

                // 기존 DigitalTwin_Room 제거
                GameObject existing = GameObject.Find(ROOT_NAME);
                if (existing != null)
                {
                    bool overwrite = EditorUtility.DisplayDialog(
                        "기존 씬 덮어쓰기",
                        $"'{ROOT_NAME}' GameObject가 이미 존재합니다. 삭제하고 새로 생성할까요?",
                        "덮어쓰기", "취소"
                    );
                    if (!overwrite)
                    {
                        EditorUtility.ClearProgressBar();
                        return;
                    }
                    UnityEngine.Object.DestroyImmediate(existing);
                }

                // 루트 GameObject
                GameObject roomRoot = new GameObject(ROOT_NAME);
                Undo.RegisterCreatedObjectUndo(roomRoot, "Create Digital Twin");

                int success = 0;
                for (int i = 0; i < total; i++)
                {
                    FurnitureEntry entry = layout.furniture[i];
                    float progress = (float)i / total;
                    EditorUtility.DisplayProgressBar(
                        "디지털 트윈 임포트",
                        $"[{i+1}/{total}] {entry.name}",
                        progress
                    );

                    if (CreateFurnitureObject(entry, meshDir, roomRoot))
                        success++;
                }

                // 바닥면 기준 씬 정렬 (선택적)
                if (layout.scan_info != null)
                {
                    float floorY = layout.scan_info.floor_y;
                    Debug.Log($"[DigitalTwin] 바닥 y: {floorY:F4}m");
                }

                EditorUtility.ClearProgressBar();
                EditorUtility.DisplayDialog("임포트 완료",
                    $"{success}/{total}개 가구 임포트 완료!\n\n" +
                    $"씬에서 '{ROOT_NAME}'을 확인하세요.", "확인");

                // 씬 저장 플래그
                UnityEditor.SceneManagement.EditorSceneManager.MarkSceneDirty(
                    UnityEngine.SceneManagement.SceneManager.GetActiveScene()
                );
            }
            catch (Exception e)
            {
                EditorUtility.ClearProgressBar();
                Debug.LogError($"[DigitalTwin] 임포트 오류: {e}");
                EditorUtility.DisplayDialog("오류", $"임포트 중 오류 발생:\n{e.Message}", "확인");
            }
        }

        [MenuItem(MENU_PATH, true)]
        public static bool ImportScanValidate()
        {
            return !Application.isPlaying;
        }

        // ─────────────────────────────────────────
        // 가구 GameObject 생성
        // ─────────────────────────────────────────

        private static bool CreateFurnitureObject(
            FurnitureEntry entry,
            string meshSourceDir,
            GameObject parent)
        {
            // OBJ 메시 임포트
            Mesh mesh = ImportObjMesh(entry.mesh_file, meshSourceDir);

            // GameObject 생성
            GameObject go = new GameObject(entry.name);
            go.transform.SetParent(parent.transform);

            // 위치: position_bottom (바닥 기준 중심)
            Vector3 pos = new Vector3(
                entry.position_bottom[0],
                entry.position_bottom[1],
                entry.position_bottom[2]
            );
            Vector3 bboxSize = new Vector3(
                entry.bbox_size[0],
                entry.bbox_size[1],
                entry.bbox_size[2]
            );
            // position_bottom은 바닥면 기준이므로 중심으로 올림
            pos.y += bboxSize.y * 0.5f;
            go.transform.position = pos;

            // MeshFilter + MeshRenderer
            if (mesh != null)
            {
                MeshFilter mf = go.AddComponent<MeshFilter>();
                mf.sharedMesh = mesh;

                MeshRenderer mr = go.AddComponent<MeshRenderer>();
                mr.sharedMaterial = GetDefaultMaterial(entry.label);
            }

            // BoxCollider (콜라이더)
            BoxCollider bc = go.AddComponent<BoxCollider>();
            bc.center = Vector3.zero;
            bc.size   = bboxSize;

            // 태그 설정 (Furniture 태그 없으면 Untagged)
            if (IsTagDefined("Furniture"))
                go.tag = "Furniture";

            // 메타데이터 컴포넌트
            FurnitureInfo info = go.AddComponent<FurnitureInfo>();
            info.label                = entry.label;
            info.classId              = entry.class_id;
            info.instanceId           = entry.instance_id;
            info.reconstructionMethod = entry.reconstruction_method;

            Undo.RegisterCreatedObjectUndo(go, $"Create {entry.name}");

            Debug.Log($"[DigitalTwin] 생성: {entry.name} @ {pos} (bbox={bboxSize})");
            return true;
        }

        // ─────────────────────────────────────────
        // OBJ 임포트
        // ─────────────────────────────────────────

        private static Mesh ImportObjMesh(string meshFileName, string sourceDir)
        {
            string sourcePath = Path.Combine(sourceDir, meshFileName);
            if (!File.Exists(sourcePath))
            {
                // output/meshes/ 폴더에서 찾기
                string altPath = Path.Combine(sourceDir, "..", "meshes", meshFileName);
                if (File.Exists(altPath))
                    sourcePath = altPath;
                else
                {
                    Debug.LogWarning($"[DigitalTwin] OBJ 파일 없음: {meshFileName}");
                    return null;
                }
            }

            // Assets/DigitalTwin/Meshes/ 로 복사
            string destPath = Path.Combine(Application.dataPath,
                "DigitalTwin", "Meshes", meshFileName);
            File.Copy(sourcePath, destPath, overwrite: true);

            string assetPath = $"{MESHES_ROOT}/{meshFileName}";
            AssetDatabase.ImportAsset(assetPath, ImportAssetOptions.ForceUpdate);

            // 메시 에셋 로드
            Mesh mesh = AssetDatabase.LoadAssetAtPath<Mesh>(assetPath);
            if (mesh == null)
            {
                // GameObject 내 Mesh 검색 (OBJ 임포터는 GameObject로 감쌈)
                GameObject go = AssetDatabase.LoadAssetAtPath<GameObject>(assetPath);
                if (go != null)
                {
                    MeshFilter mf = go.GetComponentInChildren<MeshFilter>();
                    if (mf != null) mesh = mf.sharedMesh;
                }
            }
            return mesh;
        }

        // ─────────────────────────────────────────
        // 유틸
        // ─────────────────────────────────────────

        private static void EnsureFolder(string path)
        {
            if (!AssetDatabase.IsValidFolder(path))
            {
                string parent = Path.GetDirectoryName(path).Replace('\\', '/');
                string folder = Path.GetFileName(path);
                AssetDatabase.CreateFolder(parent, folder);
            }
        }

        private static Material GetDefaultMaterial(string label)
        {
            // 라벨별 색상 (선택적)
            Color color = label switch
            {
                "chair"    => new Color(0.8f, 0.6f, 0.4f),
                "table"    => new Color(0.7f, 0.5f, 0.3f),
                "sofa"     => new Color(0.5f, 0.6f, 0.8f),
                "bookcase" => new Color(0.6f, 0.8f, 0.5f),
                _          => new Color(0.8f, 0.8f, 0.8f),
            };

            Material mat = new Material(Shader.Find("Standard"));
            mat.color = color;
            return mat;
        }

        private static bool IsTagDefined(string tag)
        {
            try { _ = GameObject.FindGameObjectsWithTag(tag); return true; }
            catch { return false; }
        }

        // ─────────────────────────────────────────
        // JSON 파싱 (JsonUtility용 데이터 클래스)
        // ─────────────────────────────────────────

        private static FurnitureLayout ParseLayout(string jsonPath)
        {
            try
            {
                string json = File.ReadAllText(jsonPath);
                return JsonUtility.FromJson<FurnitureLayout>(json);
            }
            catch (Exception e)
            {
                Debug.LogError($"[DigitalTwin] JSON 파싱 오류: {e.Message}");
                return null;
            }
        }

        // ─────────────────────────────────────────
        // 직렬화 데이터 클래스
        // ─────────────────────────────────────────

        [Serializable]
        private class FurnitureLayout
        {
            public ScanInfo           scan_info;
            public List<FurnitureEntry> furniture;
        }

        [Serializable]
        private class ScanInfo
        {
            public string source;
            public int    total_furniture;
            public float  floor_y;
        }

        [Serializable]
        private class FurnitureEntry
        {
            public string name;
            public string label;
            public int    class_id;
            public int    instance_id;
            public string mesh_file;
            public float[] center;
            public float[] position_bottom;
            public float[] bbox_size;
            public string reconstruction_method;
            public int    n_triangles;
        }
    }

    // ─────────────────────────────────────────
    // 런타임 메타데이터 컴포넌트
    // ─────────────────────────────────────────

    /// <summary>가구 GameObject에 붙는 메타데이터 컴포넌트</summary>
    public class FurnitureInfo : MonoBehaviour
    {
        public string label;
        public int    classId;
        public int    instanceId;
        public string reconstructionMethod;
    }
}
#endif
