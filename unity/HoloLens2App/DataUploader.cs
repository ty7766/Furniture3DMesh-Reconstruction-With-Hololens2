// DataUploader.cs  (v4 - HoloLens 2)
// ------------------------------------
// Scene Understanding으로 캡처한 가구 OBJ 목록을 PC 서버로 전송.
//
// 형식 A (기존): 단일 OBJ multipart/form-data  → ARMeshManager 모드용
// 형식 B (신규): scene_json + 다중 OBJ          → Scene Understanding 모드 (권장)
//
// 서버 응답(형식 B):
//   { furniture_results: [{name, label, mesh_url, bbox_center, bbox_size}] }
//
// 사용법:
//   ScanController → DataUploader.UploadScene(captures) 또는 Upload(objBytes)

using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace EarthquakeScan.HoloLens2
{
    // ─────────────────────────────────────────
    // 서버 응답 구조체
    // ─────────────────────────────────────────

    /// <summary>
    /// 서버에서 계산된 가구 물리 파라미터.
    /// 출처: MRWA(UK gov) + Isobe et al. 2018 + Yeow et al. 2018
    /// </summary>
    [Serializable]
    public class FurniturePhysics
    {
        public float   mass_kg;              // 추정 질량 (kg)
        public float[] com_local;            // 무게중심 로컬 오프셋 [x, y, z] (m, bbox 바닥 기준)
        public float[] inertia_principal;    // 주축 관성 모멘트 [Ixx, Iyy, Izz] (kg·m²)
        public float   stability_angle_deg;  // 전도 임계각 (°) — 작을수록 지진에 취약
        public float   friction_static;      // 정적 마찰계수 μ_s (Yeow 2018)
        public float   friction_dynamic;     // 동적 마찰계수 μ_k (Yeow 2018)
        public float   confidence;           // 추정 신뢰도 (0~1)
    }

    [Serializable]
    public class FurnitureResult
    {
        public string name;
        public string label;
        public int    class_id;
        public string mesh_url;
        public float[] bbox_center;  // [x, y, z]
        public float[] bbox_size;    // [w, h, d]
        public FurniturePhysics physics;  // 무게·물리 파라미터 (null이면 폴백값 사용)
    }

    [Serializable]
    public class ScanResponse
    {
        public string status;
        public string mode;
        public int    furniture_count;
        public float  elapsed_seconds;
        public List<FurnitureResult> furniture_results;
    }

    [Serializable]
    internal class SceneJsonItem
    {
        public float[] obb_center;
        public float[] obb_size;
        public float[] obb_rotation;  // [x, y, z, w]
    }

    [Serializable]
    internal class SceneJsonPayload
    {
        public int furniture_count;
        public List<SceneJsonItem> items;
    }

    public class DataUploader : MonoBehaviour
    {
        [Header("Server Settings")]
        [Tooltip("PC 서버 IP (python -m server.receiver 실행 후 콘솔에 출력됨)\nUSB: 127.0.0.1  WiFi: PC의 실제 IP")]
        public string serverIP = "127.0.0.1";

        [Tooltip("PC 서버 포트 (기본값: 5000)")]
        public int serverPort = 5000;

        [Tooltip("업로드 타임아웃 (초)")]
        public int timeoutSeconds = 180;

        // 이벤트
        public Action<float>         OnUploadProgress;   // 진행률 0~1
        public Action<ScanResponse>  OnSceneUploadSuccess;   // 씬 업로드 성공 (Scene Understanding)
        public Action<string>        OnUploadSuccess;    // 단일 OBJ 업로드 성공 (응답 JSON)
        public Action<string>        OnUploadFailed;     // 오류 메시지

        // ─────────────────────────────────────────
        // 상태
        // ─────────────────────────────────────────

        public bool IsUploading { get; private set; }

        private string ScanUrl    => $"http://{serverIP}:{serverPort}/scan";
        private string MeshBaseUrl => $"http://{serverIP}:{serverPort}";

        // ─────────────────────────────────────────
        // 공개 API
        // ─────────────────────────────────────────

        /// <summary>
        /// Scene Understanding 캡처 목록을 PC 서버로 전송 (형식 B).
        /// scene_json + furniture_00.obj + furniture_01.obj + ...
        /// </summary>
        public void UploadScene(List<FurnitureCapture> captures)
        {
            if (IsUploading)
            {
                Debug.LogWarning("[DataUploader] 이미 업로드 중입니다.");
                return;
            }
            if (captures == null || captures.Count == 0)
            {
                OnUploadFailed?.Invoke("캡처 데이터가 없습니다.");
                return;
            }
            StartCoroutine(UploadSceneCoroutine(captures));
        }

        /// <summary>단일 OBJ 바이트를 PC 서버로 전송 (형식 A, 기존 호환)</summary>
        public void Upload(byte[] objBytes, string filename = "spatial_mapping.obj")
        {
            if (IsUploading)
            {
                Debug.LogWarning("[DataUploader] 이미 업로드 중입니다.");
                return;
            }
            if (objBytes == null || objBytes.Length == 0)
            {
                OnUploadFailed?.Invoke("OBJ 데이터가 비어있습니다.");
                return;
            }
            StartCoroutine(UploadCoroutine(objBytes, filename));
        }

        /// <summary>서버 헬스 체크</summary>
        public void CheckHealth(Action<bool> callback)
        {
            StartCoroutine(HealthCheckCoroutine(callback));
        }

        /// <summary>
        /// OBJ 파일 다운로드 (/meshes/chair_00.obj).
        /// 콜백으로 byte[] 반환.
        /// </summary>
        public void DownloadMesh(string meshUrl, Action<byte[]> onSuccess, Action<string> onFail)
        {
            string url = meshUrl.StartsWith("http") ? meshUrl : MeshBaseUrl + meshUrl;
            StartCoroutine(DownloadMeshCoroutine(url, onSuccess, onFail));
        }

        // ─────────────────────────────────────────
        // Coroutine 구현 (Scene Understanding 형식)
        // ─────────────────────────────────────────

        private IEnumerator UploadSceneCoroutine(List<FurnitureCapture> captures)
        {
            IsUploading = true;

            // scene_json 빌드
            var payload = new SceneJsonPayload
            {
                furniture_count = captures.Count,
                items = new List<SceneJsonItem>(),
            };
            foreach (var cap in captures)
            {
                payload.items.Add(new SceneJsonItem
                {
                    obb_center   = new[] { cap.obbCenter.x,    cap.obbCenter.y,    cap.obbCenter.z },
                    obb_size     = new[] { cap.obbSize.x,      cap.obbSize.y,      cap.obbSize.z },
                    obb_rotation = new[] { cap.obbRotation.x,  cap.obbRotation.y,
                                          cap.obbRotation.z,  cap.obbRotation.w },
                });
            }
            string sceneJsonStr = JsonUtility.ToJson(payload);

            // multipart form 구성
            var form = new WWWForm();
            form.AddField("scene_json", sceneJsonStr);
            for (int i = 0; i < captures.Count; i++)
            {
                string fieldName = $"furniture_{i:00}";
                string fileName  = $"furniture_{i:00}.obj";
                form.AddBinaryData(fieldName, captures[i].objBytes, fileName, "application/octet-stream");
            }

            float totalSizeMb = 0f;
            foreach (var cap in captures)
                totalSizeMb += cap.objBytes != null ? cap.objBytes.Length / 1024f / 1024f : 0f;
            Debug.Log($"[DataUploader] Scene 업로드 시작: {captures.Count}개 가구, {totalSizeMb:F1}MB → {ScanUrl}");

            using var req = UnityWebRequest.Post(ScanUrl, form);
            req.timeout = timeoutSeconds;
            var op = req.SendWebRequest();

            while (!op.isDone)
            {
                OnUploadProgress?.Invoke(req.uploadProgress * 0.9f);  // 업로드는 0~90%
                yield return null;
            }

            IsUploading = false;

            if (req.result == UnityWebRequest.Result.Success)
            {
                string json = req.downloadHandler.text;
                Debug.Log($"[DataUploader] Scene 업로드 성공: {json.Substring(0, Mathf.Min(200, json.Length))}");
                OnUploadProgress?.Invoke(1f);

                ScanResponse resp = null;
                try { resp = JsonUtility.FromJson<ScanResponse>(json); }
                catch (Exception ex) { Debug.LogWarning($"[DataUploader] 응답 파싱 실패: {ex.Message}"); }

                OnSceneUploadSuccess?.Invoke(resp);
            }
            else
            {
                string error = $"HTTP {req.responseCode}: {req.error}";
                Debug.LogError($"[DataUploader] Scene 업로드 실패: {error}");
                OnUploadFailed?.Invoke(error);
            }
        }

        // ─────────────────────────────────────────
        // Coroutine 구현 (단일 OBJ 형식 A)
        // ─────────────────────────────────────────

        private IEnumerator UploadCoroutine(byte[] objBytes, string filename)
        {
            IsUploading = true;
            float sizeMb = objBytes.Length / 1024f / 1024f;
            Debug.Log($"[DataUploader] OBJ 업로드 시작: {ScanUrl} ({sizeMb:F1}MB)");

            var form = new WWWForm();
            form.AddBinaryData("mesh", objBytes, filename, "application/octet-stream");
            form.AddField("filename", filename);

            using var req = UnityWebRequest.Post(ScanUrl, form);
            req.timeout = timeoutSeconds;
            var op = req.SendWebRequest();

            while (!op.isDone)
            {
                OnUploadProgress?.Invoke(req.uploadProgress);
                yield return null;
            }

            IsUploading = false;

            if (req.result == UnityWebRequest.Result.Success)
            {
                string responseJson = req.downloadHandler.text;
                Debug.Log($"[DataUploader] OBJ 업로드 성공: {responseJson}");
                OnUploadProgress?.Invoke(1f);
                OnUploadSuccess?.Invoke(responseJson);
            }
            else
            {
                string error = $"HTTP {req.responseCode}: {req.error}";
                Debug.LogError($"[DataUploader] OBJ 업로드 실패: {error}");
                OnUploadFailed?.Invoke(error);
            }
        }

        // ─────────────────────────────────────────
        // Coroutine: OBJ 다운로드
        // ─────────────────────────────────────────

        private IEnumerator DownloadMeshCoroutine(
            string url,
            Action<byte[]> onSuccess,
            Action<string> onFail)
        {
            using var req = UnityWebRequest.Get(url);
            req.timeout = 30;
            yield return req.SendWebRequest();

            if (req.result == UnityWebRequest.Result.Success)
                onSuccess?.Invoke(req.downloadHandler.data);
            else
                onFail?.Invoke($"{req.responseCode}: {req.error}");
        }

        // ─────────────────────────────────────────
        // Coroutine: 헬스 체크
        // ─────────────────────────────────────────

        private IEnumerator HealthCheckCoroutine(Action<bool> callback)
        {
            string url = $"http://{serverIP}:{serverPort}/health";
            using var req = UnityWebRequest.Get(url);
            req.timeout = 5;
            yield return req.SendWebRequest();

            bool ok = req.result == UnityWebRequest.Result.Success;
            Debug.Log($"[DataUploader] 헬스 체크: {(ok ? "OK" : "FAIL")} ({url})");
            callback?.Invoke(ok);
        }
    }
}
