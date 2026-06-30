"""
4단계: Action Expert 오프라인 학습.

흐름:
  HDF5 데이터 → DemoDataset
  → RGB  → VisionEncoder  → vision_token (256d)
  → qpos+qvel → StateEncoder → state_token  (64d)
  → [vision_token, state_token] → ActionExpert → predicted target_qpos chunk
  → MSE Loss vs 실제 target_qpos chunk → Adam 역전파

사용법:
  python policy/train.py --data data/raw/grasp_cup.hdf5
  python policy/train.py --data data/raw/grasp_cup.hdf5 --epochs 200 --wandb
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception.vision_encoder import VisionEncoder
from perception.state_encoder import StateEncoder
from policy.dataset import DemoDataset
from policy.action_expert import ActionExpert


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"디바이스: {device}")

    # ── 모델 초기화 ─────────────────────────────────────
    vision_enc = VisionEncoder(out_dim=256, backbone=args.backbone, freeze=True).to(device)
    state_enc  = StateEncoder(num_joints=args.num_joints, out_dim=64).to(device)
    action_exp = ActionExpert(
        vision_dim=256, state_dim=64,
        chunk_len=args.chunk_len, num_joints=args.num_joints,
    ).to(device)

    # backbone은 freeze, 나머지만 학습
    params = (
        list(vision_enc.proj.parameters()) +
        list(vision_enc.norm.parameters()) +
        list(state_enc.parameters()) +
        list(action_exp.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    # ── 데이터셋 ─────────────────────────────────────────
    dataset = DemoDataset(args.data, chunk_len=args.chunk_len)
    if len(dataset) == 0:
        print("샘플 없음 — 데이터를 먼저 수집하세요.")
        return

    val_size   = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    print(f"학습 샘플: {train_size}  검증 샘플: {val_size}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    # ── wandb 옵션 ───────────────────────────────────────
    if args.wandb:
        import wandb
        wandb.init(project="zed-glove-pi05", config=vars(args))

    best_val = float("inf")

    # ── 학습 루프 ────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        # train
        vision_enc.train(); state_enc.train(); action_exp.train()
        train_loss = 0.0
        for batch in train_loader:
            rgb  = batch["rgb"].to(device)             # (B, 3, 224, 224)
            qpos = batch["qpos"].to(device)            # (B, 1)
            qvel = batch["qvel"].to(device)            # (B, 1)
            tgt  = batch["target_qpos"].to(device)     # (B, chunk_len, 1)

            v_tok = vision_enc(rgb)
            s_tok = state_enc(qpos, qvel)
            pred  = action_exp(v_tok, s_tok)           # (B, chunk_len, 1)

            loss = criterion(pred, tgt)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            train_loss += loss.item()

        # val
        vision_enc.eval(); state_enc.eval(); action_exp.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                rgb  = batch["rgb"].to(device)
                qpos = batch["qpos"].to(device)
                qvel = batch["qvel"].to(device)
                tgt  = batch["target_qpos"].to(device)
                pred = action_exp(vision_enc(rgb), state_enc(qpos, qvel))
                val_loss += criterion(pred, tgt).item()

        scheduler.step()
        t_avg = train_loss / len(train_loader)
        v_avg = val_loss   / len(val_loader)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{args.epochs}  "
                  f"train={t_avg:.4f}  val={v_avg:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

        if args.wandb:
            import wandb
            wandb.log({"train_loss": t_avg, "val_loss": v_avg, "epoch": epoch})

        # 베스트 체크포인트 저장
        if v_avg < best_val:
            best_val = v_avg
            os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
            torch.save({
                "epoch":      epoch,
                "vision_enc": vision_enc.state_dict(),
                "state_enc":  state_enc.state_dict(),
                "action_exp": action_exp.state_dict(),
                "val_loss":   best_val,
                "args":       vars(args),
            }, args.ckpt)

    print(f"\n학습 완료. 베스트 val_loss={best_val:.4f} → {args.ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="data/raw/grasp_cup.hdf5")
    parser.add_argument("--ckpt",       default="policy/checkpoint.pt")
    parser.add_argument("--backbone",   default="resnet18")
    parser.add_argument("--num_joints", type=int,   default=1)
    parser.add_argument("--chunk_len",  type=int,   default=10)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--wandb",      action="store_true")
    train(parser.parse_args())
