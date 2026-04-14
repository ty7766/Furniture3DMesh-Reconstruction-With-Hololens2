// EarthquakeSimulator.cs  (v4 - HoloLens 2)
// -------------------------------------------
// 배치된 가구(FurnitureInfo)에 지진 힘을 적용하는 시뮬레이터.
//
// 동작:
//   1. StartSimulation() — 씬의 모든 FurnitureInfo 오브젝트 수집
//   2. Rigidbody.isKinematic = false (물리 활성화)
//   3. sin 파형 기반 주기적 힘 + 랜덤 토크 적용
//   4. duration 후 자동 종료
//   5. ResetSimulation() — isKinematic=true + 원위치 복원
//
// magnitude 스케일 (1~10):
//   1~3: 미진 (작은 흔들림)
//   4~6: 보통 지진 (가구 흔들림, 일부 쓰러짐)
//   7~9: 강진 (대부분 쓰러짐)
//   10:  극강진 (모두 날아감)

using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using TMPro;

namespace EarthquakeScan.HoloLens2
{
    public class EarthquakeSimulator : MonoBehaviour
    {
        [Header("Simulation Parameters")]
        [Tooltip("진도 (1~10)")]
        [Range(1f, 10f)]
        public float magnitude = 5.0f;

        [Tooltip("지속 시간 (초)")]
        [Range(1f, 60f)]
        public float duration = 10.0f;

        [Tooltip("힘의 주파수 (Hz, 실제 지진 주파수: 1~10Hz)")]
        [Range(0.5f, 15f)]
        public float frequency = 2.0f;

        [Tooltip("수직 힘 비율 (0=수평만, 1=수직도 동등)")]
        [Range(0f, 1f)]
        public float verticalRatio = 0.3f;

        [Header("UI")]
        public Button startButton;
        public Button stopButton;
        public Button resetButton;
        public TextMeshProUGUI statusText;
        public Slider magnitudeSlider;
        public Slider durationSlider;

        // ─────────────────────────────────────────
        // 상태
        // ─────────────────────────────────────────

        public bool IsRunning { get; private set; }

        private List<(FurnitureInfo info, Rigidbody rb)> _furniture = new();
        private Coroutine _simCoroutine;

        // ─────────────────────────────────────────
        // Unity 생명주기
        // ─────────────────────────────────────────

        private void Start()
        {
            startButton?.onClick.AddListener(StartSimulation);
            stopButton?.onClick.AddListener(StopSimulation);
            resetButton?.onClick.AddListener(ResetSimulation);

            if (magnitudeSlider != null)
            {
                magnitudeSlider.minValue = 1f;
                magnitudeSlider.maxValue = 10f;
                magnitudeSlider.value    = magnitude;
                magnitudeSlider.onValueChanged.AddListener(v => magnitude = v);
            }
            if (durationSlider != null)
            {
                durationSlider.minValue = 1f;
                durationSlider.maxValue = 60f;
                durationSlider.value    = duration;
                durationSlider.onValueChanged.AddListener(v => duration = v);
            }

            UpdateUI();
        }

        // ─────────────────────────────────────────
        // 공개 API
        // ─────────────────────────────────────────

        /// <summary>씬의 모든 가구를 수집하고 지진 시뮬레이션 시작</summary>
        public void StartSimulation()
        {
            if (IsRunning) return;

            CollectFurniture();
            if (_furniture.Count == 0)
            {
                SetStatus("가구가 없습니다. 먼저 방을 스캔하고 전송하세요.");
                return;
            }

            // 물리 활성화
            foreach (var (info, rb) in _furniture)
            {
                rb.isKinematic = false;
                rb.WakeUp();
            }

            IsRunning = true;
            UpdateUI();
            _simCoroutine = StartCoroutine(SimulationCoroutine());
            SetStatus($"지진 시뮬레이션 시작! (진도 {magnitude:F1}, {duration:F0}초)");
        }

        /// <summary>시뮬레이션 즉시 중지 (가구는 현재 위치 유지)</summary>
        public void StopSimulation()
        {
            if (_simCoroutine != null)
            {
                StopCoroutine(_simCoroutine);
                _simCoroutine = null;
            }
            IsRunning = false;
            // 가구 물리 비활성화 (현재 위치에서 정지)
            foreach (var (info, rb) in _furniture)
            {
                rb.velocity        = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
                rb.isKinematic     = true;
            }
            UpdateUI();
            SetStatus("시뮬레이션 중지됨. '초기화' 버튼으로 원위치 복원 가능.");
        }

        /// <summary>모든 가구를 원위치로 복원</summary>
        public void ResetSimulation()
        {
            if (IsRunning) StopSimulation();

            foreach (var (info, rb) in _furniture)
            {
                rb.isKinematic     = true;
                rb.velocity        = Vector3.zero;
                rb.angularVelocity = Vector3.zero;
                info.transform.position = info.originalPosition;
                info.transform.rotation = info.originalRotation;
            }
            UpdateUI();
            SetStatus("초기화 완료. 가구가 원위치로 복원되었습니다.");
        }

        // ─────────────────────────────────────────
        // 시뮬레이션 코루틴
        // ─────────────────────────────────────────

        private IEnumerator SimulationCoroutine()
        {
            float elapsed    = 0f;
            float baseForce  = magnitude * magnitude * 15f;   // magnitude² 스케일

            // 수평 방향: 랜덤 초기 방향, 점진적으로 변함
            float dirAngle   = Random.Range(0f, 360f);
            float dirDrift   = Random.Range(-30f, 30f);        // 도/초 회전 속도

            // 시작 충격 (P파 모방: 수직 충격)
            float pWaveForce = baseForce * 0.4f;
            foreach (var (_, rb) in _furniture)
                rb.AddForce(Vector3.up * pWaveForce, ForceMode.Impulse);

            yield return new WaitForSeconds(0.3f);

            // 주 진동 (S파)
            while (elapsed < duration)
            {
                elapsed += Time.deltaTime;
                float t  = elapsed / duration;

                // 엔벨로프: 시작/끝 부드럽게 (sin² 모양)
                float envelope = Mathf.Sin(t * Mathf.PI);

                // 수평 방향 회전
                dirAngle += dirDrift * Time.deltaTime;
                Vector3 horizDir = new Vector3(
                    Mathf.Cos(dirAngle * Mathf.Deg2Rad),
                    0f,
                    Mathf.Sin(dirAngle * Mathf.Deg2Rad)
                );

                // 진동 힘: sin 파형
                float sinWave  = Mathf.Sin(elapsed * frequency * 2f * Mathf.PI);
                float forceMag = baseForce * sinWave * envelope;

                // 수직 성분 (수직 진동, 주파수 2배)
                float vertWave  = Mathf.Sin(elapsed * frequency * 4f * Mathf.PI);
                float vertForce = baseForce * vertWave * envelope * verticalRatio;

                foreach (var (info, rb) in _furniture)
                {
                    // 각 가구마다 약간의 위상 차이로 자연스럽게
                    float phaseOffset = info.classId * 0.15f;
                    float localSin    = Mathf.Sin((elapsed + phaseOffset) * frequency * 2f * Mathf.PI);
                    float localForce  = baseForce * localSin * envelope;

                    Vector3 force = horizDir * localForce + Vector3.up * vertForce;
                    rb.AddForce(force, ForceMode.Force);

                    // 랜덤 토크 (가구 흔들림)
                    if (magnitude > 4f)
                    {
                        Vector3 torque = new Vector3(
                            Random.Range(-1f, 1f),
                            Random.Range(-0.3f, 0.3f),
                            Random.Range(-1f, 1f)
                        ) * localForce * 0.2f;
                        rb.AddTorque(torque, ForceMode.Force);
                    }
                }

                // HUD 업데이트 (1초에 한번)
                if (Mathf.FloorToInt(elapsed) != Mathf.FloorToInt(elapsed - Time.deltaTime))
                {
                    float remaining = duration - elapsed;
                    SetStatus($"지진 진행 중... 남은 시간: {remaining:F0}초\n진도: {magnitude:F1}");
                }

                yield return null;
            }

            // 종료 후 속도 감쇠
            for (float fadeTime = 0f; fadeTime < 2f; fadeTime += Time.deltaTime)
            {
                float damping = 1f - fadeTime / 2f;
                foreach (var (_, rb) in _furniture)
                {
                    rb.velocity        *= damping * 0.95f;
                    rb.angularVelocity *= damping * 0.95f;
                }
                yield return null;
            }

            IsRunning = false;
            UpdateUI();
            SetStatus($"지진 시뮬레이션 종료. ({_CountFallen()}개 가구 쓰러짐)\n'초기화' 버튼으로 원위치 복원 가능.");
        }

        // ─────────────────────────────────────────
        // 헬퍼
        // ─────────────────────────────────────────

        private void CollectFurniture()
        {
            _furniture.Clear();
            var infos = FindObjectsOfType<FurnitureInfo>();
            foreach (var info in infos)
            {
                var rb = info.GetComponent<Rigidbody>();
                if (rb == null) rb = info.gameObject.AddComponent<Rigidbody>();
                _furniture.Add((info, rb));
            }
            Debug.Log($"[EarthquakeSimulator] 가구 {_furniture.Count}개 수집");
        }

        private int _CountFallen()
        {
            int count = 0;
            foreach (var (info, _) in _furniture)
            {
                if (info == null) continue;
                // 전도 판정: Y축 기울기 > stabilityAngleDeg
                // stabilityAngleDeg은 weight_estimation.py가 계산한 물리적 임계각
                // (arctan(base_half / CoM_height) — 높고 좁을수록 작음)
                // 데이터 없으면 기본값 45° 적용
                float threshold = info.stabilityAngleDeg > 0f ? info.stabilityAngleDeg : 45f;
                float tiltY     = Vector3.Angle(info.transform.up, Vector3.up);
                if (tiltY > threshold) count++;
            }
            return count;
        }

        private void UpdateUI()
        {
            if (startButton != null) startButton.gameObject.SetActive(!IsRunning);
            if (stopButton  != null) stopButton.gameObject.SetActive(IsRunning);
            if (resetButton != null) resetButton.gameObject.SetActive(!IsRunning);
        }

        private void SetStatus(string msg)
        {
            Debug.Log($"[EarthquakeSimulator] {msg.Replace("\n", " | ")}");
            if (statusText != null)
                statusText.text = msg;
        }
    }
}
