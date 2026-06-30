"""
5단계: 실시간 추론 루프.

흐름:
  ZED RGB → VisionEncoder → vision_token
  아두이노 IMU 각도 → StateEncoder → state_token
  [vision_token, state_token] → ActionExpert → target_qpos chunk
  → 아두이노 시리얼로 전송 → PID 추종 → 실제 qpos 피드백

사용법:
  python control/inference_loop.py --port /dev/ttyACM0 --ckpt policy/checkpoint.pt
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception.vision_encoder import VisionEncoder
from perception.state_encoder import StateEncoder
from perception.zed_stream import ZEDStream
from policy.action_expert import ActionExpert
from control.serial_comm import SerialComm


def load_models(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt.get("args", {})

    num_joints = cfg.get("num_joints", 1)
    chunk_len  = cfg.get("chunk_len",  10)

    vision_enc = VisionEncoder(out_dim=256, backbone=cfg.get("backbone", "resnet18"), freeze=True).to(device)
    state_enc  = StateEncoder(num_joints=num_joints, out_dim=64).to(device)
    action_exp = ActionExpert(
        vision_dim=256, state_dim=64,
        chunk_len=chunk_len, num_joints=num_joints,
    ).to(device)

    vision_enc.load_state_dict(ckpt["vision_enc"])
    state_enc.load_state_dict(ckpt["state_enc"])
    action_exp.load_state_dict(ckpt["action_exp"])

    for m in [vision_enc, state_enc, action_exp]:
        m.eval()

    return vision_enc, state_enc, action_exp, num_joints, chunk_len


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"디바이스: {device}")

    vision_enc, state_enc, action_exp, num_joints, chunk_len = load_models(args.ckpt, device)
    print(f"모델 로드 완료 — chunk_len={chunk_len}, num_joints={num_joints}")

    dt = 1.0 / args.ctrl_hz

    with ZEDStream(fps=30) as zed, SerialComm(args.port) as comm:
        print(f"실행 시작 | 제어주기 {args.ctrl_hz}Hz | Ctrl+C로 종료\n")

        chunk_idx = chunk_len   # 소진 즉시 재추론 트리거
        chunk     = None
        prev_qpos = comm.get_state()

        try:
            while True:
                t0 = time.time()

                qpos_np = comm.get_state()                          # (1,)
                qvel_np = (qpos_np - prev_qpos) * args.ctrl_hz     # 속도 추정
                prev_qpos = qpos_np.copy()

                # 청크 소진 → 새 추론
                if chunk_idx >= chunk_len:
                    rgb, _ = zed.get_frame()
                    if rgb is None:
                        continue

                    rgb_t  = vision_enc.preprocess(rgb).to(device)
                    qpos_t = torch.tensor(qpos_np, dtype=torch.float32).unsqueeze(0).to(device)
                    qvel_t = torch.tensor(qvel_np, dtype=torch.float32).unsqueeze(0).to(device)

                    with torch.no_grad():
                        v_tok = vision_enc(rgb_t)
                        s_tok = state_enc(qpos_t, qvel_t)
                        chunk = action_exp(v_tok, s_tok)            # (1, chunk_len, 1)

                    chunk     = chunk.squeeze(0).cpu().numpy()       # (chunk_len, 1)
                    chunk_idx = 0

                # 현재 청크 스텝 전송
                comm.send_target(chunk[chunk_idx])
                s = comm.get_full_state()
                print(
                    f"step={chunk_idx:2d}  target={chunk[chunk_idx][0]:6.1f}°  "
                    f"actual={s['angle']:6.1f}°  err={s['error']:5.1f}°  PWM={s['pwm']:3d}",
                    end="\r",
                )
                chunk_idx += 1

                elapsed = time.time() - t0
                time.sleep(max(0, dt - elapsed))

        except KeyboardInterrupt:
            print("\n\n종료합니다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",     default="/dev/ttyACM0")
    parser.add_argument("--ckpt",     default="policy/checkpoint.pt")
    parser.add_argument("--ctrl_hz",  type=int, default=10)
    run(parser.parse_args())
