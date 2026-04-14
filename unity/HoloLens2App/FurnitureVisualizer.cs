// FurnitureVisualizer.cs  (v4 - HoloLens 2)
// -------------------------------------------
// 서버 응답(FurnitureResult 목록)으로부터 OBJ를 다운로드하고
// HoloLens 씬에 가구 GameObject를 배치.
//
// 각 가구 GameObject 구성:
//   - MeshFilter + MeshRenderer (타입별 단색 Material)
//   - BoxCollider (bbox 기반, 물리 충돌)
//   - Rigidbody (isKinematic=true, 지진 시뮬레이터가 켬)
//   - FurnitureInfo 컴포넌트 (label, classId, 원위치 저장)

using System;
using System.Collections.Generic;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;

namespace EarthquakeScan.HoloLens2
{
    /// <summary>가구 오브젝트에 붙는 메타데이터 컴포넌트</summary>
    public class FurnitureInfo : MonoBehaviour
    {
        public string label;
        public int    classId;

        // 물리 파라미터 (weight_estimation.py 계산값)
        [HideInInspector] public float massKg;
        [HideInInspector] public float stabilityAngleDeg = 45f;  // 전도 임계각 (기본값 45°)
        [HideInInspector] public float frictionStatic    = 0.40f;
        [HideInInspector] public float frictionDynamic   = 0.38f;
        [HideInInspector] public float physicsConfidence = 0.65f;

        // 원위치 (ResetSimulation에서 복원)
        [HideInInspector] public Vector3    originalPosition;
        [HideInInspector] public Quaternion originalRotation;
    }

    public class FurnitureVisualizer : MonoBehaviour
    {
        [Header("Visual Settings")]
        [Tooltip("배치된 가구의 기본 불투명도 (0~1)")]
        [Range(0f, 1f)]
        public float alpha = 0.85f;

        [Tooltip("가구 스케일 (1.0 = 실제 크기)")]
        public float scale = 1.0f;

        // 배치 완료된 가구 수 (ScanController에서 진행률 표시용)
        public int VisualizedCount { get; private set; }

        private readonly List<GameObject> _furnitureObjects = new();

        // ─────────────────────────────────────────
        // 공개 API
        // ─────────────────────────────────────────

        /// <summary>
        /// 서버 응답 목록으로부터 OBJ 다운로드 후 가구 배치.
        /// dataUploader로 /meshes/*.obj 를 순차 다운로드.
        /// </summary>
        public async Task VisualizeAsync(List<FurnitureResult> results, DataUploader dataUploader)
        {
            VisualizedCount = 0;
            Clear();

            foreach (var r in results)
            {
                try
                {
                    byte[] objBytes = await DownloadMeshAsync(r.mesh_url, dataUploader);
                    if (objBytes == null || objBytes.Length == 0)
                    {
                        Debug.LogWarning($"[FurnitureVisualizer] {r.name}: OBJ 다운로드 실패");
                        continue;
                    }

                    Mesh mesh = ObjParser.ParseBytes(objBytes);
                    if (mesh == null)
                    {
                        Debug.LogWarning($"[FurnitureVisualizer] {r.name}: OBJ 파싱 실패");
                        continue;
                    }

                    PlaceFurniture(r, mesh);
                    VisualizedCount++;
                    Debug.Log($"[FurnitureVisualizer] 배치: {r.name} ({r.label})");
                }
                catch (Exception ex)
                {
                    Debug.LogError($"[FurnitureVisualizer] {r.name} 오류: {ex.Message}");
                }
            }

            Debug.Log($"[FurnitureVisualizer] 완료: {VisualizedCount}/{results.Count}개 배치");
        }

        /// <summary>배치된 모든 가구 오브젝트 삭제</summary>
        public void Clear()
        {
            foreach (var go in _furnitureObjects)
                if (go != null) Destroy(go);
            _furnitureObjects.Clear();
            VisualizedCount = 0;
        }

        // ─────────────────────────────────────────
        // 내부 구현
        // ─────────────────────────────────────────

        private void PlaceFurniture(FurnitureResult r, Mesh mesh)
        {
            var go = new GameObject(r.name);

            // MeshFilter + MeshRenderer
            var mf = go.AddComponent<MeshFilter>();
            mf.mesh = mesh;

            var mr = go.AddComponent<MeshRenderer>();
            mr.material = CreateMaterial(r.label);

            // BoxCollider (bbox 기반)
            var col = go.AddComponent<BoxCollider>();
            if (r.bbox_size != null && r.bbox_size.Length == 3)
                col.size = new Vector3(r.bbox_size[0], r.bbox_size[1], r.bbox_size[2]) * scale;

            // Rigidbody — 서버의 physics 데이터 우선, 없으면 클래스 기반 폴백
            var rb = go.AddComponent<Rigidbody>();
            rb.isKinematic = true;
            rb.useGravity  = true;

            if (r.physics != null && r.physics.mass_kg > 0f)
            {
                rb.mass = r.physics.mass_kg;

                // 무게중심 (bbox 바닥 기준 로컬 오프셋)
                if (r.physics.com_local != null && r.physics.com_local.Length == 3)
                    rb.centerOfMass = new Vector3(
                        r.physics.com_local[0],
                        r.physics.com_local[1],
                        r.physics.com_local[2]) * scale;

                // 관성 텐서 (주축)
                if (r.physics.inertia_principal != null && r.physics.inertia_principal.Length == 3)
                {
                    rb.inertiaTensor         = new Vector3(
                        r.physics.inertia_principal[0],
                        r.physics.inertia_principal[1],
                        r.physics.inertia_principal[2]);
                    rb.inertiaTensorRotation = Quaternion.identity;
                }
            }
            else
            {
                rb.mass = FallbackMass(r.label);
            }

            // FurnitureInfo
            var info = go.AddComponent<FurnitureInfo>();
            info.label   = r.label;
            info.classId = r.class_id;
            if (r.physics != null)
            {
                info.massKg             = r.physics.mass_kg;
                info.stabilityAngleDeg  = r.physics.stability_angle_deg > 0f
                                          ? r.physics.stability_angle_deg : 45f;
                info.frictionStatic     = r.physics.friction_static;
                info.frictionDynamic    = r.physics.friction_dynamic;
                info.physicsConfidence  = r.physics.confidence;
            }
            else
            {
                info.massKg = FallbackMass(r.label);
            }

            // 위치 설정 (서버 응답 bbox_center — Unity 좌표계)
            Vector3 pos = Vector3.zero;
            if (r.bbox_center != null && r.bbox_center.Length == 3)
                pos = new Vector3(r.bbox_center[0], r.bbox_center[1], r.bbox_center[2]);
            go.transform.position = pos * scale;
            go.transform.localScale = Vector3.one * scale;

            info.originalPosition = go.transform.position;
            info.originalRotation = go.transform.rotation;

            _furnitureObjects.Add(go);
        }

        /// <summary>타입별 단색 Material 생성 (URP Standard Lit)</summary>
        private Material CreateMaterial(string label)
        {
            // URP Lit 셰이더 시도, 없으면 Standard 폴백
            var shader = Shader.Find("Universal Render Pipeline/Lit")
                      ?? Shader.Find("Standard");
            var mat = new Material(shader);
            Color c = GetColorForLabel(label);
            mat.color = c;

            // URP 투명도
            if (alpha < 1f)
            {
                mat.SetFloat("_Surface", 1);   // Transparent
                mat.SetFloat("_Blend",   0);   // Alpha
                mat.renderQueue = 3000;
                c.a = alpha;
                mat.color = c;
            }
            return mat;
        }

        /// <summary>타입별 단색 (텍스처 없음)</summary>
        private static Color GetColorForLabel(string label)
        {
            return label?.ToLower() switch
            {
                "chair"    => new Color(0.55f, 0.35f, 0.15f),  // 갈색
                "table"    => new Color(0.60f, 0.60f, 0.60f),  // 회색
                "sofa"     => new Color(0.20f, 0.30f, 0.55f),  // 남색
                "bookcase" => new Color(0.85f, 0.78f, 0.60f),  // 베이지
                "board"    => new Color(0.90f, 0.90f, 0.90f),  // 흰색계열
                "bed"      => new Color(0.95f, 0.95f, 0.95f),  // 흰색
                "tv"       => new Color(0.10f, 0.10f, 0.10f),  // 검정
                "wardrobe" => new Color(0.75f, 0.60f, 0.40f),  // 밝은 갈색
                "desk"     => new Color(0.50f, 0.50f, 0.55f),  // 은회색
                _          => new Color(0.75f, 0.75f, 0.75f),  // 옅은 회색 (unknown)
            };
        }

        /// <summary>
        /// physics 데이터가 없을 때 사용하는 폴백 질량 (kg).
        /// MRWA 참조값 기반 (서버 weight_estimation.py 미사용 환경 대비).
        /// </summary>
        private static float FallbackMass(string label)
        {
            return label?.ToLower() switch
            {
                "chair"    => 10f,   // MRWA: office chair 12kg
                "table"    => 26f,   // MRWA: kitchen table 23-29kg
                "sofa"     => 40f,   // MRWA: 3-seater 42kg
                "bookcase" => 24f,   // MRWA wardrobe 기반 보정
                "bed"      => 60f,   // MRWA: single 53 ~ double 78kg
                "tv"       => 14f,   // 현대 평판 TV 실측
                "wardrobe" => 46f,   // MRWA: single 37 ~ double 55kg
                "desk"     => 26f,   // MRWA: office desk 26kg
                _          => 15f,
            };
        }

        // ─────────────────────────────────────────
        // OBJ 다운로드 (Task 기반)
        // ─────────────────────────────────────────

        private Task<byte[]> DownloadMeshAsync(string meshUrl, DataUploader uploader)
        {
            var tcs = new TaskCompletionSource<byte[]>();
            uploader.DownloadMesh(
                meshUrl,
                bytes => tcs.TrySetResult(bytes),
                err   => { Debug.LogWarning($"[FurnitureVisualizer] 다운로드 실패: {err}"); tcs.TrySetResult(null); }
            );
            return tcs.Task;
        }
    }

    // ─────────────────────────────────────────
    // 경량 OBJ 파서 (정점 + 삼각형만)
    // ─────────────────────────────────────────

    internal static class ObjParser
    {
        public static Mesh ParseBytes(byte[] bytes)
        {
            if (bytes == null || bytes.Length == 0) return null;
            try
            {
                string text = Encoding.UTF8.GetString(bytes);
                return ParseText(text);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[ObjParser] 파싱 오류: {ex.Message}");
                return null;
            }
        }

        private static Mesh ParseText(string text)
        {
            var verts   = new List<Vector3>();
            var tris    = new List<int>();

            foreach (var rawLine in text.Split('\n'))
            {
                var line = rawLine.Trim();
                if (line.Length == 0 || line[0] == '#') continue;

                if (line.StartsWith("v "))
                {
                    var parts = line.Substring(2).Split(' ',
                        StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length >= 3 &&
                        float.TryParse(parts[0], System.Globalization.NumberStyles.Float,
                            System.Globalization.CultureInfo.InvariantCulture, out float x) &&
                        float.TryParse(parts[1], System.Globalization.NumberStyles.Float,
                            System.Globalization.CultureInfo.InvariantCulture, out float y) &&
                        float.TryParse(parts[2], System.Globalization.NumberStyles.Float,
                            System.Globalization.CultureInfo.InvariantCulture, out float z))
                    {
                        verts.Add(new Vector3(x, y, z));
                    }
                }
                else if (line.StartsWith("f "))
                {
                    var parts = line.Substring(2).Split(' ',
                        StringSplitOptions.RemoveEmptyEntries);
                    // f a b c 또는 f a/t/n b/t/n c/t/n
                    if (parts.Length >= 3)
                    {
                        int a = ParseFaceIndex(parts[0]) - 1;
                        int b = ParseFaceIndex(parts[1]) - 1;
                        int c = ParseFaceIndex(parts[2]) - 1;
                        if (a >= 0 && b >= 0 && c >= 0 && a < verts.Count && b < verts.Count && c < verts.Count)
                        {
                            tris.Add(a); tris.Add(b); tris.Add(c);
                            // 쿼드 (4 정점) 처리
                            if (parts.Length == 4)
                            {
                                int d = ParseFaceIndex(parts[3]) - 1;
                                if (d >= 0 && d < verts.Count)
                                {
                                    tris.Add(a); tris.Add(c); tris.Add(d);
                                }
                            }
                        }
                    }
                }
            }

            if (verts.Count == 0 || tris.Count == 0) return null;

            var mesh = new Mesh();
            mesh.indexFormat = verts.Count > 65535
                ? UnityEngine.Rendering.IndexFormat.UInt32
                : UnityEngine.Rendering.IndexFormat.UInt16;
            mesh.SetVertices(verts);
            mesh.SetTriangles(tris, 0);
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            return mesh;
        }

        private static int ParseFaceIndex(string token)
        {
            // "1", "1/2", "1/2/3" → 첫 번째 숫자
            int slash = token.IndexOf('/');
            string numStr = slash >= 0 ? token.Substring(0, slash) : token;
            return int.TryParse(numStr, out int v) ? v : -1;
        }
    }
}
