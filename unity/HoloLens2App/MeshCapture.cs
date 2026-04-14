// MeshCapture.cs  (v4 - HoloLens 2)
// ------------------------------------
// Scene Understanding SDK로 개별 가구 오브젝트를 캡처.
//
// 동작:
//   1. ARMeshManager → 실시간 방 메시 미리보기 (사용자 스캔 피드백)
//   2. CaptureSceneAsync() → Scene Understanding SDK로 ComputeAsync 실행
//      → Platform 오브젝트별로 OBJ 직렬화 + OBB 정보 반환
//
// 필요 패키지:
//   com.microsoft.mixedreality.openxr   (Scene Understanding 포함)
//   com.unity.xr.arfoundation           (ARMeshManager 미리보기용)
//
// 좌표계 변환:
//   Unity (Y-up, left-hand) → right-hand Y-up (Python/Open3D)
//   = vertex X *= -1, triangle winding order 반전

using System;
using System.Collections.Generic;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.XR.ARFoundation;

#if WINDOWS_UWP
using Microsoft.MixedReality.SceneUnderstanding;
#endif

namespace EarthquakeScan.HoloLens2
{
    /// <summary>Scene Understanding으로 캡처된 개별 가구 데이터</summary>
    [Serializable]
    public class FurnitureCapture
    {
        /// <summary>OBJ 텍스트 바이트 (right-hand Y-up, Python용)</summary>
        public byte[] objBytes;

        /// <summary>HoloLens 월드공간 OBB 중심 (right-hand Y-up)</summary>
        public Vector3 obbCenter;

        /// <summary>OBB 크기 [W, H, D]</summary>
        public Vector3 obbSize;

        /// <summary>OBB 회전</summary>
        public Quaternion obbRotation;

        /// <summary>Scene Understanding Kind 이름 (Object, World, ...)</summary>
        public string kindName;
    }

    [RequireComponent(typeof(ARMeshManager))]
    public class MeshCapture : MonoBehaviour
    {
        [Header("Capture Settings")]
        [Tooltip("수집할 최소 메시 조각 수 (이 이상이어야 '분석' 버튼 활성화)")]
        public int minMeshCount = 5;

        [Tooltip("Scene Understanding 탐색 반경 (미터)")]
        public float sceneRadius = 10f;

        private ARMeshManager _meshManager;

        // ─────────────────────────────────────────
        // Unity 생명주기
        // ─────────────────────────────────────────

        private void Awake()
        {
            _meshManager = GetComponent<ARMeshManager>();
        }

        // ─────────────────────────────────────────
        // 공개 API (ARMeshManager 미리보기)
        // ─────────────────────────────────────────

        /// <summary>현재 수집된 ARMeshManager 메시 조각 수</summary>
        public int MeshCount => _meshManager != null ? _meshManager.meshes.Count : 0;

        /// <summary>Scene Understanding 분석 가능한 상태인지</summary>
        public bool IsReadyToCapture => MeshCount >= minMeshCount;

        // ─────────────────────────────────────────
        // Scene Understanding 캡처
        // ─────────────────────────────────────────

        /// <summary>
        /// Scene Understanding SDK로 씬을 분석하여 Platform 오브젝트를 개별 캡처.
        /// Editor / 비-UWP에서는 더미 데이터를 반환해 테스트 가능.
        /// </summary>
        public async Task<List<FurnitureCapture>> CaptureSceneAsync()
        {
#if WINDOWS_UWP
            return await _CaptureSceneUWP();
#else
            Debug.LogWarning("[MeshCapture] Scene Understanding은 UWP 빌드에서만 동작합니다. 더미 데이터 반환.");
            await Task.Delay(500);
            return _MakeDummyCaptures();
#endif
        }

        // ─────────────────────────────────────────
        // UWP 전용 구현
        // ─────────────────────────────────────────

#if WINDOWS_UWP
        private async Task<List<FurnitureCapture>> _CaptureSceneUWP()
        {
            var results = new List<FurnitureCapture>();

            if (!SceneObserver.IsSupported())
            {
                Debug.LogError("[MeshCapture] Scene Understanding이 이 기기에서 지원되지 않습니다.");
                return results;
            }

            // 권한 요청
            var access = await SceneObserver.RequestAccessAsync();
            if (access != SceneObserverAccessStatus.Allowed)
            {
                Debug.LogError($"[MeshCapture] Scene Understanding 접근 거부됨: {access}");
                return results;
            }

            // 씬 계산 설정
            var settings = new SceneQuerySettings
            {
                EnableSceneObjectMeshes     = true,   // 메시 데이터 포함
                EnableSceneObjectQuads      = false,
                EnableWorldMesh             = false,
                EnableOnlyObservedSceneObjects = false,
            };

            Debug.Log($"[MeshCapture] SceneObserver.ComputeAsync 시작 (반경 {sceneRadius}m)...");
            Scene scene = await SceneObserver.ComputeAsync(settings, sceneRadius);
            Debug.Log($"[MeshCapture] 씬 계산 완료: {scene.SceneObjects.Count}개 오브젝트");

            int objIndex = 0;
            foreach (var sceneObj in scene.SceneObjects)
            {
                // Platform(가구/바닥 위 물체)만 추출
                if (sceneObj.Kind != SceneObjectKind.Object &&
                    sceneObj.Kind != SceneObjectKind.Unknown)
                    continue;

                if (sceneObj.Meshes == null || sceneObj.Meshes.Count == 0)
                    continue;

                var fu = new FurnitureCapture();
                fu.kindName = sceneObj.Kind.ToString();

                // OBB (월드 공간)
                var loc = sceneObj.GetLocationAsMatrix();
                // Unity 행렬에서 위치, 회전, 크기 추출
                fu.obbCenter   = _ExtractPosition(loc);
                fu.obbRotation = _ExtractRotation(loc);
                // 바운딩박스 크기: 첫 메시 사용
                fu.obbSize = _GetMeshExtent(sceneObj.Meshes[0]);

                // OBJ 직렬화 (모든 메시 합침)
                fu.objBytes = _SerializeMeshesToObj(sceneObj.Meshes, $"fu_{objIndex:00}");

                if (fu.objBytes != null && fu.objBytes.Length > 0)
                {
                    results.Add(fu);
                    Debug.Log($"[MeshCapture] 가구 {objIndex:00}: {sceneObj.Kind}, " +
                              $"OBB={fu.obbSize}, {fu.objBytes.Length / 1024f:F0}KB");
                    objIndex++;
                }
            }

            Debug.Log($"[MeshCapture] 캡처 완료: {results.Count}개 가구");
            return results;
        }

        private Vector3 _ExtractPosition(System.Numerics.Matrix4x4 m)
        {
            // right-hand Y-up → Unity left-hand: X 반전 없이 그대로 (PC에서 변환)
            return new Vector3(m.M41, m.M42, m.M43);
        }

        private Quaternion _ExtractRotation(System.Numerics.Matrix4x4 m)
        {
            // 회전 행렬 → 쿼터니언
            float trace = m.M11 + m.M22 + m.M33;
            float w, x, y, z;
            if (trace > 0f)
            {
                float s = 0.5f / Mathf.Sqrt(trace + 1f);
                w = 0.25f / s;
                x = (m.M32 - m.M23) * s;
                y = (m.M13 - m.M31) * s;
                z = (m.M21 - m.M12) * s;
            }
            else if (m.M11 > m.M22 && m.M11 > m.M33)
            {
                float s = 2f * Mathf.Sqrt(1f + m.M11 - m.M22 - m.M33);
                w = (m.M32 - m.M23) / s;
                x = 0.25f * s;
                y = (m.M12 + m.M21) / s;
                z = (m.M13 + m.M31) / s;
            }
            else if (m.M22 > m.M33)
            {
                float s = 2f * Mathf.Sqrt(1f + m.M22 - m.M11 - m.M33);
                w = (m.M13 - m.M31) / s;
                x = (m.M12 + m.M21) / s;
                y = 0.25f * s;
                z = (m.M23 + m.M32) / s;
            }
            else
            {
                float s = 2f * Mathf.Sqrt(1f + m.M33 - m.M11 - m.M22);
                w = (m.M21 - m.M12) / s;
                x = (m.M13 + m.M31) / s;
                y = (m.M23 + m.M32) / s;
                z = 0.25f * s;
            }
            return new Quaternion(x, y, z, w);
        }

        private Vector3 _GetMeshExtent(SceneMesh sceneMesh)
        {
            var verts = new System.Numerics.Vector3[sceneMesh.VertexCount];
            sceneMesh.GetVertexPositions(verts);
            if (verts.Length == 0) return Vector3.one;

            float xMin = float.MaxValue, xMax = float.MinValue;
            float yMin = float.MaxValue, yMax = float.MinValue;
            float zMin = float.MaxValue, zMax = float.MinValue;
            foreach (var v in verts)
            {
                if (v.X < xMin) xMin = v.X; if (v.X > xMax) xMax = v.X;
                if (v.Y < yMin) yMin = v.Y; if (v.Y > yMax) yMax = v.Y;
                if (v.Z < zMin) zMin = v.Z; if (v.Z > zMax) zMax = v.Z;
            }
            return new Vector3(xMax - xMin, yMax - yMin, zMax - zMin);
        }

        private byte[] _SerializeMeshesToObj(
            IReadOnlyList<SceneMesh> meshes,
            string objectName)
        {
            var sb = new StringBuilder();
            sb.AppendLine($"# earthquake_scan_v4 - {objectName}");
            sb.AppendLine("# Coordinate: right-hand Y-up (for Python/Open3D)");
            sb.AppendLine($"o {objectName}");

            int vertOffset = 1;
            foreach (var sceneMesh in meshes)
            {
                var verts   = new System.Numerics.Vector3[sceneMesh.VertexCount];
                var indices = new uint[sceneMesh.TriangleIndexCount];
                sceneMesh.GetVertexPositions(verts);
                sceneMesh.GetTriangleIndices(indices);

                // Unity left-hand → Python right-hand: X 반전
                foreach (var v in verts)
                    sb.AppendLine($"v {-v.X:F6} {v.Y:F6} {v.Z:F6}");

                // winding 반전
                for (int i = 0; i < indices.Length; i += 3)
                {
                    int a = (int)indices[i]     + vertOffset;
                    int b = (int)indices[i + 1] + vertOffset;
                    int c = (int)indices[i + 2] + vertOffset;
                    sb.AppendLine($"f {a} {c} {b}");
                }

                vertOffset += verts.Length;
            }

            return Encoding.UTF8.GetBytes(sb.ToString());
        }
#endif

        // ─────────────────────────────────────────
        // Editor/테스트용 더미 데이터
        // ─────────────────────────────────────────

        private List<FurnitureCapture> _MakeDummyCaptures()
        {
            // 의자 하나 + 테이블 하나 더미
            var list = new List<FurnitureCapture>();

            var chair = new FurnitureCapture
            {
                objBytes   = Encoding.UTF8.GetBytes(_MakeBoxObj(0.5f, 0.9f, 0.5f, "chair_dummy")),
                obbCenter  = new Vector3(1f, 0.45f, 1f),
                obbSize    = new Vector3(0.5f, 0.9f, 0.5f),
                obbRotation = Quaternion.identity,
                kindName   = "Object",
            };
            list.Add(chair);

            var table = new FurnitureCapture
            {
                objBytes   = Encoding.UTF8.GetBytes(_MakeBoxObj(1.2f, 0.75f, 0.8f, "table_dummy")),
                obbCenter  = new Vector3(-1f, 0.375f, -1f),
                obbSize    = new Vector3(1.2f, 0.75f, 0.8f),
                obbRotation = Quaternion.identity,
                kindName   = "Object",
            };
            list.Add(table);

            return list;
        }

        private static string _MakeBoxObj(float w, float h, float d, string name)
        {
            float hw = w / 2f, hh = h / 2f, hd = d / 2f;
            var sb = new StringBuilder();
            sb.AppendLine($"o {name}");
            sb.AppendLine($"v {-hw:F4} {-hh:F4} {-hd:F4}");
            sb.AppendLine($"v { hw:F4} {-hh:F4} {-hd:F4}");
            sb.AppendLine($"v { hw:F4} { hh:F4} {-hd:F4}");
            sb.AppendLine($"v {-hw:F4} { hh:F4} {-hd:F4}");
            sb.AppendLine($"v {-hw:F4} {-hh:F4} { hd:F4}");
            sb.AppendLine($"v { hw:F4} {-hh:F4} { hd:F4}");
            sb.AppendLine($"v { hw:F4} { hh:F4} { hd:F4}");
            sb.AppendLine($"v {-hw:F4} { hh:F4} { hd:F4}");
            sb.AppendLine("f 1 3 2"); sb.AppendLine("f 1 4 3");
            sb.AppendLine("f 5 6 7"); sb.AppendLine("f 5 7 8");
            sb.AppendLine("f 1 2 6"); sb.AppendLine("f 1 6 5");
            sb.AppendLine("f 2 3 7"); sb.AppendLine("f 2 7 6");
            sb.AppendLine("f 3 4 8"); sb.AppendLine("f 3 8 7");
            sb.AppendLine("f 4 1 5"); sb.AppendLine("f 4 5 8");
            return sb.ToString();
        }
    }
}
