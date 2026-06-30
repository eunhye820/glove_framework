"""
ZED 카메라 + 아두이노 IMU를 동기화해 시연 데이터를 수집한다.

저장 형식 (HDF5):
  /episode_N/
    rgb         : (T, H, W, 3)  uint8   — ZED 좌측 RGB
    qpos        : (T, 1)        float32 — IMU kalman 각도 (deg)
    qvel        : (T, 1)        float32 — 각속도 추정 (deg/s)
    target_qpos : (T, 1)        float32 — 텔레오퍼레이션 중 전송한 setpoint
    task        : string
    timestamps  : (T,)          float64 — Unix 타임스탬프 (s)

사용법:
  python scripts/collect_demos.py --port /dev/ttyACM0 --task grasp_cup
  's' 키 → 에피소드 시작
  'e' 키 → 에피소드 저장 & 종료
  'q' 키 → 전체 종료
"""

import argparse
import os
import sys
import time

import cv2
import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception.zed_stream import ZEDStream
from control.serial_comm import SerialComm


def collect(args):
    os.makedirs("data/raw", exist_ok=True)
    out_path = f"data/raw/{args.task}.hdf5"
    ep_count = 0

    print(f"포트 {args.port} + ZED 카메라 초기화 중...")
    with ZEDStream(fps=30, use_depth=False) as zed, \
         SerialComm(args.port) as comm:

        print("준비 완료.")
        print("  's' → 에피소드 시작 | 'e' → 저장+종료 | 'q' → 전체 종료\n")

        with h5py.File(out_path, "a") as f:
            while True:
                rgb, _ = zed.get_frame()
                if rgb is None:
                    continue

                disp = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                disp = cv2.resize(disp, (960, 540))
                s = comm.get_full_state()
                cv2.putText(
                    disp,
                    f"Ang:{s['angle']:.1f}  Tgt:{s['setpoint']:.1f}  PWM:{s['pwm']}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )
                cv2.putText(
                    disp, "'s'=녹화시작  'q'=종료",
                    (10, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2,
                )
                cv2.namedWindow("ZED Viewer", cv2.WINDOW_NORMAL)
                cv2.imshow("ZED Viewer", disp)
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    break

                if key == ord('s'):
                    print(f"에피소드 {ep_count} 수집 시작 — 글러브를 움직이세요.")
                    rgbs, qposs, qvels, tgt_qposs, timestamps = [], [], [], [], []
                    prev_qpos = comm.get_state()
                    prev_t = time.time()

                    while True:
                        rgb, _ = zed.get_frame()
                        if rgb is None:
                            continue

                        now = time.time()
                        qpos = comm.get_state()          # (1,) array
                        dt = now - prev_t
                        qvel = (qpos - prev_qpos) / max(dt, 1e-3)
                        prev_qpos, prev_t = qpos.copy(), now

                        s = comm.get_full_state()
                        tgt = np.array([s["setpoint"]], dtype=np.float32)

                        rgbs.append(rgb)
                        qposs.append(qpos)
                        qvels.append(qvel)
                        tgt_qposs.append(tgt)
                        timestamps.append(now)

                        disp = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        disp = cv2.resize(disp, (960, 540))
                        cv2.putText(
                            disp,
                            f"[REC] Ang:{qpos[0]:.1f}  Tgt:{tgt[0]:.1f}  "
                            f"Err:{s['error']:.1f}  PWM:{s['pwm']}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                        )
                        cv2.putText(
                            disp, f"frames: {len(rgbs)}  'e'=저장",
                            (10, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                        )
                        cv2.imshow("ZED Viewer", disp)
                        key2 = cv2.waitKey(1) & 0xFF
                        if key2 == ord('e'):
                            break

                        time.sleep(max(0, 1.0 / 30 - (time.time() - now)))

                    # HDF5 저장
                    T = len(rgbs)
                    if T > 0:
                        ep_key = f"episode_{ep_count}"
                        grp = f.require_group(ep_key)
                        grp.create_dataset("rgb",         data=np.array(rgbs,      dtype=np.uint8))
                        grp.create_dataset("qpos",        data=np.array(qposs,     dtype=np.float32))
                        grp.create_dataset("qvel",        data=np.array(qvels,     dtype=np.float32))
                        grp.create_dataset("target_qpos", data=np.array(tgt_qposs, dtype=np.float32))
                        grp.create_dataset("timestamps",  data=np.array(timestamps, dtype=np.float64))
                        grp.attrs["task"] = args.task
                        print(f"에피소드 {ep_count} 저장 완료 ({T} 프레임) → {out_path}")
                        ep_count += 1
                    else:
                        print("프레임 없음 — 저장 취소")

    cv2.destroyAllWindows()
    print(f"\n총 {ep_count}개 에피소드 수집 완료 → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--task", default="grasp_cup")
    collect(parser.parse_args())
