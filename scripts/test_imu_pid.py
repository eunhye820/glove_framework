"""
IMU + PID 아두이노 펌웨어를 Python에서 제어하는 테스트 스크립트.

사용법:
  python scripts/test_imu_pid.py --port /dev/ttyACM0
  python scripts/test_imu_pid.py --port /dev/ttyACM0 --setpoint 30
  python scripts/test_imu_pid.py --port /dev/ttyACM0 --interactive
"""

import argparse
import re
import threading
import time
import serial

# 아두이노 출력 파싱용 정규식
# 예: "time(s):1.234 | Setpoint:25.0 | AngleX:23.5 | Error:1.5 | PID:12.3 | PWM:48"
LINE_RE = re.compile(
    r"time\(s\):(?P<time>[\d.]+)"
    r".*?Setpoint:(?P<setpoint>[-\d.]+)"
    r".*?AngleX:(?P<angle>[-\d.]+)"
    r".*?Error:(?P<error>[-\d.]+)"
    r".*?PID:(?P<pid>[-\d.]+)"
    r".*?PWM:(?P<pwm>[-\d]+)"
)


class IMUController:
    """아두이노 IMU+PID 펌웨어와 시리얼 통신하는 클래스."""

    def __init__(self, port: str, baudrate: int = 115200):
        self.ser = serial.Serial(port, baudrate, timeout=1.0)
        self._latest = {}
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        time.sleep(2.0)  # 아두이노 리셋 대기

    def _read_loop(self):
        while self._running:
            try:
                raw = self.ser.readline().decode(errors="ignore").strip()
                if not raw:
                    continue
                m = LINE_RE.search(raw)
                if m:
                    with self._lock:
                        self._latest = {
                            "time":     float(m.group("time")),
                            "setpoint": float(m.group("setpoint")),
                            "angle":    float(m.group("angle")),
                            "error":    float(m.group("error")),
                            "pid":      float(m.group("pid")),
                            "pwm":      int(m.group("pwm")),
                        }
                else:
                    # 아두이노 디버그 메시지 그대로 출력
                    print(f"  [arduino] {raw}")
            except Exception:
                pass

    def set_setpoint(self, angle: float):
        """목표 각도 전송 (-180 ~ 180 deg)."""
        if not (-180 <= angle <= 180):
            raise ValueError(f"setpoint는 -180~180 사이여야 합니다: {angle}")
        self.ser.write(f"{angle}\n".encode())

    def get_state(self) -> dict:
        """최신 상태 반환."""
        with self._lock:
            return self._latest.copy()

    def close(self):
        self._running = False
        self.ser.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def monitor_mode(ctrl: IMUController, duration: float = 10.0):
    """실시간 상태를 출력한다."""
    print(f"\n{'시간(s)':>8} {'목표':>8} {'현재각':>8} {'오차':>8} {'PID':>8} {'PWM':>5}")
    print("-" * 55)
    end = time.time() + duration
    while time.time() < end:
        s = ctrl.get_state()
        if s:
            print(
                f"{s['time']:>8.3f} "
                f"{s['setpoint']:>8.1f} "
                f"{s['angle']:>8.2f} "
                f"{s['error']:>8.2f} "
                f"{s['pid']:>8.2f} "
                f"{s['pwm']:>5d}",
                end="\r",
            )
        time.sleep(0.05)
    print()


def interactive_mode(ctrl: IMUController):
    """대화형으로 setpoint를 입력받아 전송한다."""
    print("\n대화형 모드 — 각도(-180~180)를 입력하고 Enter. 'q'로 종료.")
    while True:
        try:
            user = input("setpoint > ").strip()
            if user.lower() in ("q", "quit", "exit"):
                break
            val = float(user)
            ctrl.set_setpoint(val)
            print(f"  → 전송: {val}°")
            time.sleep(0.5)
            s = ctrl.get_state()
            if s:
                print(f"  현재 각도: {s['angle']:.2f}°  오차: {s['error']:.2f}°  PWM: {s['pwm']}")
        except ValueError:
            print("  숫자를 입력해주세요.")
        except KeyboardInterrupt:
            break


def sweep_mode(ctrl: IMUController, targets: list[float], hold: float = 3.0):
    """지정한 각도들을 순서대로 전송하고 추종 여부를 출력한다."""
    for tgt in targets:
        print(f"\n▶ setpoint → {tgt}°")
        ctrl.set_setpoint(tgt)
        end = time.time() + hold
        while time.time() < end:
            s = ctrl.get_state()
            if s:
                print(
                    f"  각도={s['angle']:6.2f}°  오차={s['error']:6.2f}°  "
                    f"PWM={s['pwm']:3d}",
                    end="\r",
                )
            time.sleep(0.1)
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",      default="/dev/ttyACM0")
    parser.add_argument("--baud",      type=int,   default=115200)
    parser.add_argument("--setpoint",  type=float, default=None,
                        help="단일 setpoint 전송 후 10초 모니터링")
    parser.add_argument("--sweep",     action="store_true",
                        help="0→25→50→25→0 스윕 테스트")
    parser.add_argument("--interactive", action="store_true",
                        help="대화형 setpoint 입력 모드")
    parser.add_argument("--monitor",   type=float, default=None,
                        help="지정 초 동안 상태만 모니터링 (예: --monitor 10)")
    args = parser.parse_args()

    print(f"포트 {args.port} 연결 중...")
    with IMUController(args.port, args.baud) as ctrl:
        print("연결됨.\n")

        if args.interactive:
            interactive_mode(ctrl)

        elif args.sweep:
            sweep_mode(ctrl, targets=[0, 25, 50, 25, 0], hold=3.0)

        elif args.setpoint is not None:
            ctrl.set_setpoint(args.setpoint)
            print(f"setpoint {args.setpoint}° 전송 → 10초 모니터링")
            monitor_mode(ctrl, duration=10.0)

        elif args.monitor is not None:
            monitor_mode(ctrl, duration=args.monitor)

        else:
            # 기본: 현재 setpoint(25°)로 5초 모니터링
            monitor_mode(ctrl, duration=5.0)
