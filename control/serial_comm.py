"""
아두이노 IMU+PID 펌웨어와 시리얼 통신하는 모듈.

Arduino 프로토콜:
  Arduino → PC : "time(s):X | Setpoint:X | AngleX:X | Error:X | PID:X | PWM:X\n"
  PC → Arduino : "<target_angle_deg>\n"   (예: "30.0\n")
"""
import re
import threading
import time
import numpy as np
import serial

LINE_RE = re.compile(
    r"time\(s\):(?P<time>[\d.]+)"
    r".*?Setpoint:(?P<setpoint>[-\d.]+)"
    r".*?AngleX:(?P<angle>[-\d.]+)"
    r".*?Error:(?P<error>[-\d.]+)"
    r".*?PID:(?P<pid>[-\d.]+)"
    r".*?PWM:(?P<pwm>[-\d]+)"
)

NUM_JOINTS = 1  # 현재 단일 IMU 채널


class SerialComm:
    """
    아두이노 IMU+PID 펌웨어와 통신하는 클래스.
    π0.5 파이프라인 인터페이스:
      - send_target(qpos): target 각도 전송
      - get_state():       현재 qpos 반환 (numpy array)
    """

    def __init__(self, port: str, baudrate: int = 115200):
        self.ser = serial.Serial(port, baudrate, timeout=1.0)
        self._state = {
            "time": 0.0, "setpoint": 0.0, "angle": 0.0,
            "error": 0.0, "pid": 0.0, "pwm": 0,
        }
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        time.sleep(2.0)  # 아두이노 리셋 대기

    def _read_loop(self):
        while self._running:
            try:
                raw = self.ser.readline().decode(errors="ignore").strip()
                m = LINE_RE.search(raw)
                if m:
                    with self._lock:
                        self._state = {
                            "time":     float(m.group("time")),
                            "setpoint": float(m.group("setpoint")),
                            "angle":    float(m.group("angle")),
                            "error":    float(m.group("error")),
                            "pid":      float(m.group("pid")),
                            "pwm":      int(m.group("pwm")),
                        }
            except Exception:
                pass

    def send_target(self, qpos: np.ndarray) -> None:
        """target qpos 전송. qpos[0]을 각도(deg)로 사용."""
        angle = float(np.clip(qpos[0], -180, 180))
        self.ser.write(f"{angle}\n".encode())

    def get_state(self) -> np.ndarray:
        """현재 IMU 각도를 (1,) numpy array로 반환."""
        with self._lock:
            return np.array([self._state["angle"]], dtype=np.float32)

    def get_full_state(self) -> dict:
        """time, setpoint, angle, error, pid, pwm 전체 반환."""
        with self._lock:
            return self._state.copy()

    def close(self):
        self._running = False
        self.ser.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
