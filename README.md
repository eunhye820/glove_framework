# ZED Glove π0.5 Framework

ZED 2i 카메라 + 아두이노 글러브 기반 π0.5류 로봇 학습 프레임워크.

## 아키텍처

```
[ZED RGB 640×360] → VisionEncoder (ResNet18) → vision_token (256d)
                                                                    ↘
[IMU 각도/속도   ] → StateEncoder  (MLP)      → state_token  (64d) → ActionExpert → target_qpos chunk → 아두이노 PID
```

## 하드웨어

| 장치 | 모델 | 연결 |
|------|------|------|
| 카메라 | ZED 2i (S/N 32273264) | USB |
| 제어기 | Arduino (IMU: MPU6050) | `/dev/ttyACM0` 115200 baud |
| GPU | NVIDIA RTX 3090 | CUDA 13.0 |

## 시리얼 프로토콜 (아두이노 ↔ Python)

```
Arduino → PC : "time(s):X | Setpoint:X | AngleX:X | Error:X | PID:X | PWM:X\n"
PC → Arduino : "<target_angle_deg>\n"
```

## 단계별 실행

### 3단계 — 데이터 수집
```bash
python scripts/collect_demos.py --port /dev/ttyACM0 --task grasp_cup
# 's' → 녹화 시작 | 'e' → 에피소드 저장 | 'q' → 종료
# 저장 위치: data/raw/grasp_cup.hdf5
```

### 아두이노 단위 테스트 (PD 추종 확인)
```bash
python scripts/test_imu_pid.py --port /dev/ttyACM0 --sweep
python scripts/test_imu_pid.py --port /dev/ttyACM0 --interactive
```

### 4단계 — Action Expert 학습
```bash
python policy/train.py \
    --data  data/raw/grasp_cup.hdf5 \
    --ckpt  policy/checkpoint.pt \
    --epochs 100 --batch_size 32 --lr 1e-4
```

### 5단계 — 실시간 추론 (학습 완료 후)
```bash
python control/inference_loop.py \
    --port /dev/ttyACM0 \
    --ckpt policy/checkpoint.pt \
    --ctrl_hz 10
```

## 프로젝트 구조

```
test-project/
├── arduino/
│   ├── imu_pid_sma/            # 현재 사용 중 펌웨어 (IMU+PID)
│   └── sma_glove_4channel/     # 4채널 확장용 펌웨어
├── perception/
│   ├── zed_stream.py           # ZED 2i RGB 스트림
│   ├── vision_encoder.py       # ResNet18 → 256d token
│   └── state_encoder.py        # qpos+qvel MLP → 64d token
├── policy/
│   ├── dataset.py              # HDF5 → DemoDataset
│   ├── action_expert.py        # Transformer 정책 모델
│   └── train.py                # 오프라인 학습 스크립트
├── control/
│   ├── serial_comm.py          # 아두이노 시리얼 통신
│   └── inference_loop.py       # 실시간 추론 루프
├── scripts/
│   ├── collect_demos.py        # ZED+아두이노 데이터 수집
│   └── test_imu_pid.py         # 아두이노 단위 테스트
└── data/
    └── raw/grasp_cup.hdf5      # 수집된 시연 데이터
```

## HDF5 데이터 구조

```
/episode_N/
  rgb         : (T, 360, 640, 3)  uint8   — ZED 좌측 RGB
  qpos        : (T, 1)            float32 — IMU 칼만 각도 (deg)
  qvel        : (T, 1)            float32 — 각속도 추정 (deg/s)
  target_qpos : (T, 1)            float32 — 텔레오퍼레이션 setpoint
  timestamps  : (T,)              float64 — Unix 타임스탬프
  attrs: task (string)
```

## 의존성

```bash
pip install torch torchvision pyserial opencv-python h5py pybullet
pip install -e /home/icrs/hand_ws/sma_glove_pkg   # 선택 (4채널 확장 시)
# ZED SDK 4.x + pyzed 별도 설치 필요
```
