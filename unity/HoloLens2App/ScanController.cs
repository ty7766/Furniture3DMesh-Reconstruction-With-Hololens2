// ScanController.cs  (v4 - HoloLens 2)
// ----------------------------------------
// HoloLens 2 스캔 앱 메인 컨트롤러.
//
// 상태 머신:
//   Ready
//     └─ [자동/버튼] → MeshPreview (ARMeshManager 실시간 스캔)
//   MeshPreview
//     └─ [버튼: "분석"] → ComputingScene (Scene Understanding ComputeAsync)
//   ComputingScene
//     └─ [완료] → ReadyToSend
//   ReadyToSend
//     └─ [버튼: "전송"] → Uploading
//   Uploading
//     └─ [완료] → Downloading (서버에서 OBJ 다운로드)
//   Downloading
//     └─ [완료] → Visualizing (가구 배치)
//   Visualizing
//     └─ [완료] → Done
//   Done / Error
//     └─ [버튼: "재시작"] → MeshPreview
//
// Inspector 연결 필요:
//   - MeshCapture 컴포넌트
//   - DataUploader 컴포넌트
//   - FurnitureVisualizer 컴포넌트
//   - UI 텍스트: statusText, meshCountText, progressText
//   - UI 버튼: analyzButton, uploadButton, resetButton

using System;
using System.Collections;
using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace EarthquakeScan.HoloLens2
{
    public class ScanController : MonoBehaviour
    {
        // ─────────────────────────────────────────
        // Inspector 설정
        // ─────────────────────────────────────────

        [Header("Components")]
        public MeshCapture         meshCapture;
        public DataUploader        dataUploader;
        public FurnitureVisualizer furnitureVisualizer;

        [Header("UI - Text")]
        public TextMeshProUGUI statusText;
        public TextMeshProUGUI meshCountText;
        public TextMeshProUGUI progressText;

        [Header("UI - Buttons")]
        public Button startScanButton;    // Ready 상태에서 스캔 시작
        public Button analyzeButton;      // MeshPreview → Scene Understanding 분석
        public Button uploadButton;       // ReadyToSend → 서버 전송
        public Button resetButton;        // Done/Error → 재시작

        [Header("Settings")]
        [Tooltip("앱 시작 시 자동으로 스캔(MeshPreview)을 시작")]
        public bool autoStartScan = true;

        // ─────────────────────────────────────────
        // 상태
        // ─────────────────────────────────────────

        private enum State
        {
            Ready,
            MeshPreview,     // ARMeshManager 실시간 스캔
            ComputingScene,  // Scene Understanding ComputeAsync
            ReadyToSend,     // 분석 완료, 전송 대기
            Uploading,       // PC 서버로 전송 중
            Downloading,     // 파라메트릭 OBJ 다운로드 중
            Visualizing,     // 가구 GameObject 배치 중
            Done,
            Error,
        }

        private State _state = State.Ready;
        private List<FurnitureCapture> _captures;   // Scene Understanding 결과
        private ScanResponse           _scanResp;    // 서버 응답

        // ─────────────────────────────────────────
        // Unity 생명주기
        // ─────────────────────────────────────────

        private void Start()
        {
            startScanButton?.onClick.AddListener(OnStartScanClicked);
            analyzeButton?.onClick.AddListener(OnAnalyzeClicked);
            uploadButton?.onClick.AddListener(OnUploadClicked);
            resetButton?.onClick.AddListener(OnResetClicked);

            if (dataUploader != null)
            {
                dataUploader.OnUploadProgress      = OnUploadProgress;
                dataUploader.OnSceneUploadSuccess  = OnSceneUploadSuccess;
                dataUploader.OnUploadFailed        = OnUploadFailed;
            }

            TransitionTo(autoStartScan ? State.MeshPreview : State.Ready);
        }

        private void Update()
        {
            if (_state == State.MeshPreview || _state == State.ReadyToSend)
            {
                int count = meshCapture != null ? meshCapture.MeshCount : 0;
                if (meshCountText != null)
                    meshCountText.text = $"메시 조각: {count}개";
            }
        }

        // ─────────────────────────────────────────
        // 버튼 핸들러
        // ─────────────────────────────────────────

        private void OnStartScanClicked()
        {
            if (_state == State.Ready)
                TransitionTo(State.MeshPreview);
        }

        private void OnAnalyzeClicked()
        {
            if (_state != State.MeshPreview || meshCapture == null) return;
            if (!meshCapture.IsReadyToCapture)
            {
                SetStatus($"아직 스캔이 충분하지 않습니다. ({meshCapture.MeshCount}개 / 최소 {meshCapture.minMeshCount}개)");
                return;
            }
            TransitionTo(State.ComputingScene);
            StartCoroutine(RunSceneCompute());
        }

        private void OnUploadClicked()
        {
            if (_state != State.ReadyToSend || dataUploader == null) return;

            SetStatus("서버 연결 확인 중...");
            dataUploader.CheckHealth(isHealthy =>
            {
                if (isHealthy)
                {
                    TransitionTo(State.Uploading);
                    dataUploader.UploadScene(_captures);
                }
                else
                {
                    TransitionTo(State.Error);
                    SetStatus(
                        $"서버에 연결할 수 없습니다.\n" +
                        $"PC에서 'python -m server.receiver' 실행 확인.\n" +
                        $"(IP: {dataUploader.serverIP}:{dataUploader.serverPort})"
                    );
                }
            });
        }

        private void OnResetClicked()
        {
            _captures  = null;
            _scanResp  = null;
            if (furnitureVisualizer != null)
                furnitureVisualizer.Clear();
            TransitionTo(State.MeshPreview);
        }

        // ─────────────────────────────────────────
        // Scene Understanding 코루틴
        // ─────────────────────────────────────────

        private IEnumerator RunSceneCompute()
        {
            SetStatus("씬 분석 중... (2~5초 소요)");
            if (progressText != null) progressText.text = "분석 중...";

            var task = meshCapture.CaptureSceneAsync();

            // Task 완료 대기 (코루틴 내 async/await 브리지)
            while (!task.IsCompleted)
                yield return null;

            if (task.IsFaulted)
            {
                TransitionTo(State.Error);
                SetStatus($"씬 분석 실패:\n{task.Exception?.GetBaseException()?.Message}");
                yield break;
            }

            _captures = task.Result;

            if (_captures == null || _captures.Count == 0)
            {
                TransitionTo(State.Error);
                SetStatus("가구를 찾지 못했습니다.\n방을 더 많이 스캔한 후 다시 시도하세요.");
                yield break;
            }

            TransitionTo(State.ReadyToSend);
            SetStatus($"분석 완료: 가구 {_captures.Count}개 감지\n'전송' 버튼을 눌러 PC로 전송하세요.");
            if (progressText != null) progressText.text = "";
        }

        // ─────────────────────────────────────────
        // DataUploader 이벤트 핸들러
        // ─────────────────────────────────────────

        private void OnUploadProgress(float progress)
        {
            if (progressText != null)
                progressText.text = $"전송 중... {progress * 100f:F0}%";
        }

        private void OnSceneUploadSuccess(ScanResponse resp)
        {
            _scanResp = resp;
            TransitionTo(State.Downloading);
            SetStatus($"전송 완료! 메시 다운로드 중... ({resp?.furniture_count ?? 0}개)");
            if (progressText != null) progressText.text = "다운로드 중...";

            if (furnitureVisualizer != null && resp != null &&
                resp.furniture_results != null && resp.furniture_results.Count > 0)
            {
                StartCoroutine(DownloadAndVisualize(resp.furniture_results));
            }
            else
            {
                TransitionTo(State.Done);
                string reason = furnitureVisualizer == null ? "FurnitureVisualizer 없음"
                              : resp?.furniture_results == null || resp.furniture_results.Count == 0
                                    ? "가구 결과 없음" : "";
                SetStatus($"완료! ({reason})");
            }
        }

        private void OnUploadFailed(string error)
        {
            TransitionTo(State.Error);
            SetStatus($"전송 실패:\n{error}");
            if (progressText != null) progressText.text = "";
        }

        // ─────────────────────────────────────────
        // 다운로드 & 시각화 코루틴
        // ─────────────────────────────────────────

        private IEnumerator DownloadAndVisualize(List<FurnitureResult> results)
        {
            if (results == null || results.Count == 0)
            {
                TransitionTo(State.Error);
                SetStatus("서버 응답에 가구 목록이 없습니다.");
                yield break;
            }

            TransitionTo(State.Visualizing);
            SetStatus("가구 배치 중...");

            // FurnitureVisualizer에서 비동기 시각화 실행
            var task = furnitureVisualizer.VisualizeAsync(results, dataUploader);

            while (!task.IsCompleted)
            {
                if (progressText != null)
                    progressText.text = $"배치 중... {furnitureVisualizer.VisualizedCount}/{results.Count}";
                yield return null;
            }

            TransitionTo(State.Done);
            int succeeded = furnitureVisualizer.VisualizedCount;
            float elapsed = _scanResp?.elapsed_seconds ?? 0f;
            SetStatus(
                $"완료!\n" +
                $"가구 {succeeded}/{results.Count}개 배치\n" +
                $"처리 시간: {elapsed:F1}초\n\n" +
                $"'지진 시뮬레이션' 버튼을 눌러 시뮬레이션을 시작하세요."
            );
            if (progressText != null) progressText.text = "완료!";
        }

        // ─────────────────────────────────────────
        // 상태 전환
        // ─────────────────────────────────────────

        private void TransitionTo(State newState)
        {
            _state = newState;
            UpdateUI();
        }

        private void UpdateUI()
        {
            if (startScanButton != null)
                startScanButton.gameObject.SetActive(_state == State.Ready);
            if (analyzeButton != null)
                analyzeButton.gameObject.SetActive(_state == State.MeshPreview);
            if (uploadButton != null)
                uploadButton.gameObject.SetActive(_state == State.ReadyToSend);
            if (resetButton != null)
                resetButton.gameObject.SetActive(_state == State.Done || _state == State.Error);
            if (progressText != null)
                progressText.gameObject.SetActive(
                    _state == State.Uploading ||
                    _state == State.Downloading ||
                    _state == State.Visualizing ||
                    _state == State.ComputingScene
                );

            switch (_state)
            {
                case State.Ready:
                    SetStatus("스캔 시작 버튼을 누르세요.");
                    break;
                case State.MeshPreview:
                    SetStatus("방을 천천히 둘러보며 스캔하세요. (60~90초)\n충분히 스캔되면 '분석' 버튼을 누르세요.");
                    break;
                case State.ComputingScene:
                    // RunSceneCompute에서 SetStatus 호출
                    break;
                case State.ReadyToSend:
                    // OnAnalyzeClicked 완료 시 메시지 설정됨
                    break;
                case State.Uploading:
                    SetStatus("PC로 전송 중...");
                    break;
                case State.Downloading:
                case State.Visualizing:
                case State.Done:
                case State.Error:
                    break;
            }
        }

        private void SetStatus(string msg)
        {
            Debug.Log($"[ScanController] {msg.Replace("\n", " | ")}");
            if (statusText != null)
                statusText.text = msg;
        }
    }
}
