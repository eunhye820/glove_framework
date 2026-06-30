import torch
import torch.nn as nn


class ActionExpert(nn.Module):
    """
    Vision + State 토큰을 받아 action chunk를 예측한다.
    출력: target qpos 시퀀스 (B, chunk_len, num_joints)

    현재 설정: num_joints=1 (IMU 단일 채널)
    """

    def __init__(
        self,
        vision_dim: int = 256,
        state_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        chunk_len: int = 10,
        num_joints: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.chunk_len  = chunk_len
        self.num_joints = num_joints

        self.input_proj = nn.Linear(vision_dim + state_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.action_queries = nn.Parameter(torch.randn(chunk_len, hidden_dim))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.action_head = nn.Linear(hidden_dim, num_joints)

        # 출력 범위: IMU 각도 -180 ~ 180 deg
        self.out_scale = 180.0

    def forward(
        self,
        vision_token: torch.Tensor,  # (B, vision_dim)
        state_token:  torch.Tensor,  # (B, state_dim)
    ) -> torch.Tensor:               # (B, chunk_len, num_joints)
        B = vision_token.size(0)
        fused  = torch.cat([vision_token, state_token], dim=-1)   # (B, V+S)
        memory = self.transformer(self.input_proj(fused).unsqueeze(1))  # (B, 1, H)

        queries = self.action_queries.unsqueeze(0).expand(B, -1, -1)  # (B, chunk_len, H)
        decoded = self.decoder(queries, memory)                         # (B, chunk_len, H)

        return torch.tanh(self.action_head(decoded)) * self.out_scale  # (B, chunk_len, 1)
