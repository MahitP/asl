"""
`SignGCNTransformer` (CTR-GCN + Conv1d Temporal Stem + Pre-Norm Transformer).

Ported from `kokoc30/Sign2Text-ASL-English` (`backend/new_Inference.py`, lines 1041-1365
& 1521-1563) and adapted to the 67-node MediaPipe Holistic skeleton graph.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_backend.features.holistic_features import (
    FEAT_DIM,
    FLAT_DIM,
    NUM_KPTS,
    build_adjacency_67,
    build_adjacency_subsets_67,
    preprocess_holistic_segment,
)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        if T > self.pe.size(1):
            x = x[:, : self.pe.size(1)]
            T = self.pe.size(1)
        return x + self.pe[:, :T]


class CTRGC(nn.Module):
    """Channel-wise Topology Refinement Graph Convolution (ICCV 2021)."""

    def __init__(self, in_channels: int, out_channels: int, rel_reduction: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.rel_channels = max(1, in_channels // rel_reduction)

        self.fc_q = nn.Linear(in_channels, self.rel_channels, bias=False)
        self.fc_k = nn.Linear(in_channels, self.rel_channels, bias=False)
        self.fc_v = nn.Linear(in_channels, out_channels, bias=True)
        self.fc_rel = nn.Linear(self.rel_channels, out_channels, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))

        nn.init.normal_(self.fc_q.weight, std=0.01)
        nn.init.normal_(self.fc_k.weight, std=0.01)
        nn.init.normal_(self.fc_rel.weight, std=0.01)

    def forward(
        self,
        x: torch.Tensor,
        A: torch.Tensor,
        B: Optional[int] = None,
        T: Optional[int] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N, K, C = x.shape
        if B is not None and T is not None and T > 1:
            x_bt = x.view(B, T, K, C)
            if mask is not None:
                m = mask.unsqueeze(-1).unsqueeze(-1).float()
                x_avg = (x_bt * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            else:
                x_avg = x_bt.mean(dim=1)
        else:
            x_avg = x
            B = N
            T = 1

        q = torch.tanh(self.fc_q(x_avg))
        k = torch.tanh(self.fc_k(x_avg))
        corr = torch.tanh(q.unsqueeze(2) - k.unsqueeze(1))
        Q = self.fc_rel(corr)
        A_refined = A.unsqueeze(0).unsqueeze(-1) + self.alpha * Q
        v = self.fc_v(x)

        if T > 1:
            v_bt = v.view(B, T, K, self.out_channels)
            out = torch.einsum("bijc,btjc->btic", A_refined, v_bt)
            return out.reshape(N, K, self.out_channels)
        return torch.einsum("bijc,bjc->bic", A_refined, v)


class CTRSpatialGCN(nn.Module):
    """Multi-layer CTR-GCN with 3-subset skeletal adjacency decomposition."""

    def __init__(
        self,
        in_channels: int = FEAT_DIM,
        channels: Optional[List[int]] = None,
        rel_reduction: int = 8,
        num_subsets: int = 3,
        num_joints: int = NUM_KPTS,
        dropout: float = 0.1,
    ):
        super().__init__()
        if channels is None:
            channels = [in_channels, 64, 64, in_channels]

        self.num_joints = num_joints
        self.num_layers = len(channels) - 1
        self.channels = channels

        A_subsets = build_adjacency_subsets_67(num_subsets)
        self.register_buffer("A", torch.from_numpy(A_subsets))
        self.num_subsets = A_subsets.shape[0]

        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.residuals = nn.ModuleList()

        for i in range(self.num_layers):
            c_in, c_out = channels[i], channels[i + 1]
            self.layers.append(
                nn.ModuleList(
                    [CTRGC(c_in, c_out, rel_reduction) for _ in range(self.num_subsets)]
                )
            )
            self.bns.append(nn.BatchNorm1d(num_joints))
            if c_in != c_out:
                self.residuals.append(
                    nn.Sequential(
                        nn.Linear(c_in, c_out, bias=False),
                        nn.BatchNorm1d(num_joints),
                    )
                )
            else:
                self.residuals.append(nn.Identity())

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        B: Optional[int] = None,
        T: Optional[int] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for i, (ctrgc_list, bn, res) in enumerate(
            zip(self.layers, self.bns, self.residuals)
        ):
            residual = res(x)
            y = None
            for s, ctrgc in enumerate(ctrgc_list):
                ys = ctrgc(x, self.A[s], B=B, T=T, mask=mask)
                y = ys if y is None else y + ys
            y = bn(y)
            y = F.relu(y + residual)
            if i < self.num_layers - 1:
                y = self.dropout(y)
            x = y
        return x


class SignGCNTransformer(nn.Module):
    """
    CTR-GCN + Conv1d Stem + Pre-Norm Transformer Encoder with CLS Pooling.
    Adapted from Sign2Text to 67-node MediaPipe Holistic (`FLAT_DIM = 469`).
    """

    def __init__(
        self,
        input_dim: int = FLAT_DIM,
        num_classes: int = 100,
        d_model: int = 256,
        n_heads: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 768,
        dropout: float = 0.30,
        input_dropout: float = 0.20,
        max_len: int = 96,
        pooling: str = "cls",
        use_gcn: bool = True,
        gcn_hidden: int = 64,
        gcn_dropout: float = 0.1,
        use_ctr_gcn: bool = True,
        ctr_gcn_channels: Optional[List[int]] = None,
        ctr_rel_reduction: int = 8,
        ctr_num_subsets: int = 3,
        num_kpts: int = NUM_KPTS,
        feat_dim: int = FEAT_DIM,
    ):
        super().__init__()
        self.pooling = pooling
        self.use_gcn = use_gcn
        self.use_ctr_gcn = use_ctr_gcn and use_gcn
        self.num_kpts = num_kpts
        self.feat_dim = feat_dim

        if self.use_ctr_gcn:
            if ctr_gcn_channels is None:
                ctr_gcn_channels = [feat_dim, gcn_hidden, gcn_hidden, feat_dim]
            self.gcn = CTRSpatialGCN(
                in_channels=feat_dim,
                channels=ctr_gcn_channels,
                rel_reduction=ctr_rel_reduction,
                num_subsets=ctr_num_subsets,
                num_joints=num_kpts,
                dropout=gcn_dropout,
            )
        else:
            self.register_buffer("A_fallback", torch.from_numpy(build_adjacency_67()))
            self.gcn = None

        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(input_dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(input_dropout),
        )
        self.pos = PositionalEncoding(d_model, max_len + 16)
        self.cls = (
            nn.Parameter(torch.zeros(1, 1, d_model)) if pooling == "cls" else None
        )
        if self.cls is not None:
            nn.init.trunc_normal_(self.cls, std=0.02)

        enc = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        if self.use_ctr_gcn and D == self.num_kpts * self.feat_dim:
            x_flat = x.view(B * T, self.num_kpts, self.feat_dim)
            x_gcn = self.gcn(x_flat, B=B, T=T, mask=mask)
            x = x_gcn.reshape(B, T, D)

        x = self.stem(x.permute(0, 2, 1)).permute(0, 2, 1)

        if self.pooling == "cls" and self.cls is not None:
            x = torch.cat([self.cls.expand(B, 1, -1), x], dim=1)
            mask = torch.cat(
                [torch.ones(B, 1, device=mask.device, dtype=torch.bool), mask],
                dim=1,
            )

        x = self.pos(x)
        h = self.encoder(x, src_key_padding_mask=~mask)

        if self.pooling == "cls":
            pooled = h[:, 0]
        else:
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)

        return self.head(self.drop(pooled))


@torch.no_grad()
def classify_holistic_segment(
    model: SignGCNTransformer,
    seg_tx67x7: np.ndarray,
    max_frames: int,
    device: torch.device,
    cap: int = 192,
    clips: int = 3,
) -> torch.Tensor:
    """Multi-clip test-time averaging ported from Sign2Text `classify_segment`."""
    x2 = preprocess_holistic_segment(seg_tx67x7, max_frames=max_frames, cap=cap)
    T, D = x2.shape

    if T <= max_frames:
        xt = torch.from_numpy(x2).unsqueeze(0).to(device)
        mt = torch.ones(1, T, dtype=torch.bool, device=device)
        return torch.softmax(model(xt, mt), dim=-1)[0].cpu()

    ms = T - max_frames
    starts = (
        np.linspace(0, ms, clips).astype(int).tolist()
        if clips > 2
        else ([ms // 2] if clips == 1 else [0, ms])
    )
    cx, cm = [], []
    for s in starts:
        c = x2[s : s + max_frames]
        cl = c.shape[0]
        if cl < max_frames:
            c = np.concatenate([c, np.zeros((max_frames - cl, D), np.float32)])
            m = np.zeros(max_frames, dtype=bool)
            m[:cl] = True
        else:
            m = np.ones(max_frames, dtype=bool)
        cx.append(c)
        cm.append(m)

    xb = torch.from_numpy(np.stack(cx)).to(device)
    mb = torch.from_numpy(np.stack(cm)).to(device)
    return torch.softmax(model(xb, mb), dim=-1).mean(0).cpu()


def load_word_checkpoint(
    ckpt_path: Path, device: Optional[torch.device] = None
) -> Tuple[SignGCNTransformer, Dict[str, int], Dict[int, str], Dict[str, Any]]:
    if device is None:
        device = torch.device("cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    l2i: Dict[str, int] = ck["label2idx"]
    i2l: Dict[int, str] = {int(v): k for k, v in l2i.items()}

    model = SignGCNTransformer(
        input_dim=int(cfg.get("input_dim", FLAT_DIM)),
        num_classes=len(l2i),
        d_model=int(cfg.get("d_model", 256)),
        n_heads=int(cfg.get("n_heads", 8)),
        num_layers=int(cfg.get("num_layers", 4)),
        dim_feedforward=int(cfg.get("dim_feedforward", 768)),
        dropout=0.0,
        input_dropout=0.0,
        max_len=int(cfg.get("max_frames", 64)),
        pooling=cfg.get("pooling", "cls"),
        use_gcn=bool(cfg.get("use_gcn", True)),
        gcn_hidden=int(cfg.get("gcn_hidden", 64)),
        gcn_dropout=0.0,
        use_ctr_gcn=bool(cfg.get("use_ctr_gcn", True)),
        ctr_gcn_channels=cfg.get("ctr_gcn_channels", [FEAT_DIM, 64, 64, FEAT_DIM]),
        ctr_rel_reduction=int(cfg.get("ctr_rel_reduction", 8)),
        ctr_num_subsets=int(cfg.get("ctr_num_subsets", 3)),
    ).to(device)

    state = ck.get("ema_state") or ck["model_state"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, l2i, i2l, cfg
