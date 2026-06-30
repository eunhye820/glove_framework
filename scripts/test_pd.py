"""
SMA 글러브 단위 테스트 — 정책 없이 임의 target angle을 전송해 추종 여부 확인.
사용법: python scripts/test_pd.py --port /dev/ttyACM0
"""
import argparse
import time
import numpy as np
from control.serial_comm import SerialComm

# 4채널 테스트 시퀀스 (각도 deg)
TARGETS = [
    np.array([30.0, 30.0, 30.0, 30.0]),
    np.array([0.0,  0.0,  0.0,  0.0]),
    np.array([60.0, 60.0, 60.0, 60.0]),
    np.array([30.0, 30.0, 30.0, 30.0]),
]
CHANNEL_LABELS = ["Finger1", "Finger2", "Finger3", "Finger4&5"]


def test(args):
    with SerialComm(args.port, use_gui=False) as comm:
        for tgt in TARGETS:
            label = "  ".join(f"{CHANNEL_LABELS[i]}→{tgt[i]:.0f}°" for i in range(4))
            print(f"\ntarget: {label}")
            for _ in range(int(args.hold * 10)):
                comm.send_target(tgt)
                cur = comm.get_state()
                err = np.abs(tgt - cur)
                status = "  ".join(f"{cur[i]:.1f}(±{err[i]:.1f})" for i in range(4))
                print(f"  현재: {status}")
                time.sleep(0.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--hold", type=float, default=2.0, help="각 자세 유지 시간(초)")
    test(parser.parse_args())
