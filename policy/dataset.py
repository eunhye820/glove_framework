import h5py
import torch
from torch.utils.data import Dataset
import numpy as np
import torchvision.transforms as T


class DemoDataset(Dataset):
    """
    collect_demos.py로 수집한 HDF5 데이터를 로드한다.

    파일 구조:
      /episode_N/
        rgb         : (T, H, W, 3) uint8
        qpos        : (T, 1)       float32  — IMU 각도 (deg)
        qvel        : (T, 1)       float32  — 각속도 (deg/s)
        target_qpos : (T, 1)       float32  — setpoint (deg)
        timestamps  : (T,)         float64
        attrs: task (string)
    """

    def __init__(self, hdf5_path: str, chunk_len: int = 10, image_size=(224, 224)):
        self.chunk_len = chunk_len
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        self.samples = []
        with h5py.File(hdf5_path, "r") as f:
            for ep_key in sorted(f.keys()):
                ep   = f[ep_key]
                T_ep = ep["qpos"].shape[0]
                task = ep.attrs.get("task", "unknown")

                rgb         = ep["rgb"][:]         # (T, H, W, 3)
                qpos        = ep["qpos"][:]         # (T, 1)
                qvel        = ep["qvel"][:]         # (T, 1)
                target_qpos = ep["target_qpos"][:]  # (T, 1)

                for t in range(T_ep - chunk_len):
                    self.samples.append({
                        "rgb":         rgb[t],
                        "qpos":        qpos[t],
                        "qvel":        qvel[t],
                        "target_qpos": target_qpos[t : t + chunk_len],
                        "task":        task,
                    })

        print(f"데이터셋 로드 완료: {len(self.samples)}개 샘플")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        rgb = self.transform(s["rgb"])  # (3, 224, 224)
        return {
            "rgb":         rgb,
            "qpos":        torch.tensor(s["qpos"],        dtype=torch.float32),
            "qvel":        torch.tensor(s["qvel"],        dtype=torch.float32),
            "target_qpos": torch.tensor(s["target_qpos"], dtype=torch.float32),
            "task":        s["task"],
        }
