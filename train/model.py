"""Encoder architecture: small pre-norm transformer over PD-code tokens.

~5M parameters at the default size. CLS-token pooling. The projection head
is only used for contrastive pretraining and discarded afterwards.
"""

from __future__ import annotations

import torch
from torch import nn

from knotclr.tokenize import PAD, SEQ_LEN, VOCAB_SIZE


class KnotEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.tok = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(SEQ_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B, L] int64 -> CLS embedding [B, d_model]."""
        pad_mask = tokens == PAD
        x = self.tok(tokens) + self.pos.weight[None, : tokens.shape[1]]
        x = self.blocks(x, src_key_padding_mask=pad_mask)
        return self.norm(x[:, 0])


class ProjectionHead(nn.Module):
    def __init__(self, d_model: int = 256, d_out: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
