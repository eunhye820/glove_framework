import torch
import torch.nn as nn
import torchvision.transforms as T


class VisionEncoder(nn.Module):
    """RGB 프레임 → image token (B, D)."""

    def __init__(self, out_dim: int = 256, backbone: str = "resnet18", freeze: bool = True):
        super().__init__()
        import torchvision.models as models

        if backbone == "resnet18":
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            feat_dim = 512
        elif backbone == "resnet50":
            base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            feat_dim = 2048
        else:
            raise ValueError(f"지원하지 않는 backbone: {backbone}")

        self.backbone = nn.Sequential(*list(base.children())[:-1])  # avgpool 출력
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.proj = nn.Linear(feat_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def preprocess(self, rgb_np):
        """numpy HWC uint8 → (1, 3, 224, 224) tensor."""
        return self.transform(rgb_np).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x).flatten(1)
        return self.norm(self.proj(feat))
