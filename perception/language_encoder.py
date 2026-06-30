import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


class LanguageEncoder(nn.Module):
    """텍스트 지시 → language token (B, D)."""

    def __init__(self, model_name: str = "bert-base-multilingual-cased", out_dim: int = 128):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        for p in self.encoder.parameters():
            p.requires_grad = False

        hidden = self.encoder.config.hidden_size
        self.proj = nn.Sequential(
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
        )

    def encode(self, text: str, device="cpu") -> torch.Tensor:
        tokens = self.tokenizer(text, return_tensors="pt",
                                truncation=True, max_length=64).to(device)
        with torch.no_grad():
            out = self.encoder(**tokens)
        cls = out.last_hidden_state[:, 0]  # [CLS] 토큰
        return self.proj(cls)

    def forward(self, text: str, device="cpu") -> torch.Tensor:
        return self.encode(text, device)
