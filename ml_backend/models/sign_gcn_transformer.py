"""
Word-level sign classifier: graph convolution over the 67-node Holistic skeleton
for each frame, then a transformer over time.

Written for SignASL from the papers (not from another codebase):
  - CTR-GCN: Chen et al., "Channel-wise Topology Refinement Graph Convolution for
    Skeleton-Based Action Recognition", ICCV 2021 (arXiv:2107.12213), eqs. 2-5.
  - Graph partitions: Yan et al., ST-GCN, AAAI 2018 (arXiv:1801.07455).
  - Depthwise temporal conv before attention follows the public write-ups of the
    2023 Kaggle "Isolated Sign Language Recognition" winners.

Input to `SignGCNTransformer.forward`: x (B, T, 67*7) from `preprocess_holistic_segment`
and a bool mask (B, T) that is True for real frames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ml_backend.features.holistic_features import (
    FEAT_DIM,
    FLAT_DIM,
    NUM_KPTS,
    graph_partitions_67,
    preprocess_holistic_segment,
)


def _masked_time_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x (B, C, T, V), w (B, 1, T, 1) -> (B, C, V)."""
    return (x * w).sum(2) / w.sum(2).clamp(min=1.0)


class TopologyRefinedConv(nn.Module):
    """One channel-wise topology-refined graph conv for one adjacency partition.

    Shared topology A (V, V) plus a per-sample, per-channel correction built from
    pairwise differences of two cheap joint embeddings (paper eq. 3-4).
    """

    def __init__(self, c_in: int, c_out: int, reduction: int = 8):
        super().__init__()
        mid = max(4, c_in // reduction)
        self.embed_a = nn.Conv2d(c_in, mid, 1)
        self.embed_b = nn.Conv2d(c_in, mid, 1)
        self.to_channels = nn.Conv2d(mid, c_out, 1)
        self.value = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: torch.Tensor, A: torch.Tensor, alpha: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        a = _masked_time_mean(self.embed_a(x), w)  # (B, mid, V)
        b = _masked_time_mean(self.embed_b(x), w)
        pair = torch.tanh(a.unsqueeze(-1) - b.unsqueeze(-2))  # (B, mid, V, V)
        topology = A + alpha * self.to_channels(pair)  # (B, c_out, V, V)
        return self.value(x) @ topology.transpose(-1, -2)  # (B,C,T,V) x (B,C,V,V) -> (B,C,T,V)


class GraphBlock(nn.Module):
    """Sum of refined graph convs over all partitions + BN + residual + ReLU."""

    def __init__(self, c_in: int, c_out: int, partitions: torch.Tensor, reduction: int, dropout: float):
        super().__init__()
        self.register_buffer("partitions", partitions)
        self.convs = nn.ModuleList(TopologyRefinedConv(c_in, c_out, reduction) for _ in range(partitions.shape[0]))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.norm = nn.BatchNorm2d(c_out)
        self.skip = nn.Identity() if c_in == c_out else nn.Sequential(nn.Conv2d(c_in, c_out, 1), nn.BatchNorm2d(c_out))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = sum(conv(x, self.partitions[k], self.alpha, w) for k, conv in enumerate(self.convs))
        return self.drop(torch.relu(self.norm(y) + self.skip(x)))


class TemporalConv(nn.Module):
    """Depthwise conv over time + pointwise mix, with a residual connection."""

    def __init__(self, dim: int, kernel: int = 5, dropout: float = 0.1):
        super().__init__()
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.pointwise = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.depthwise((x * mask.unsqueeze(-1)).transpose(1, 2)).transpose(1, 2)
        return x + self.drop(self.pointwise(torch.nn.functional.gelu(self.norm(h))))


class SignGCNTransformer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        graph_channels: Tuple[int, ...] = (FEAT_DIM, 48, 48, 8),
        graph_reduction: int = 8,
        d_model: int = 192,
        n_heads: int = 6,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.3,
        max_frames: int = 64,
    ):
        super().__init__()
        parts = torch.from_numpy(graph_partitions_67())
        self.graph = nn.ModuleList(
            GraphBlock(c_in, c_out, parts, graph_reduction, dropout * 0.33)
            for c_in, c_out in zip(graph_channels[:-1], graph_channels[1:])
        )
        self.project = nn.Sequential(nn.Linear(NUM_KPTS * graph_channels[-1], d_model), nn.LayerNorm(d_model))
        self.temporal = nn.ModuleList([TemporalConv(d_model, 5, dropout * 0.33), TemporalConv(d_model, 5, dropout * 0.33)])
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.positions = nn.Parameter(torch.randn(1, max_frames + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        g = x.view(B, T, NUM_KPTS, FEAT_DIM).permute(0, 3, 1, 2)  # (B, C, T, V)
        w = mask[:, None, :, None].float()
        for block in self.graph:
            g = block(g, w)
        h = self.project(g.permute(0, 2, 3, 1).reshape(B, T, -1))
        for conv in self.temporal:
            h = conv(h, mask.float())
        h = torch.cat([self.cls_token.expand(B, -1, -1), h], dim=1) + self.positions[:, : T + 1]
        keep = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        h = self.encoder(h, src_key_padding_mask=~keep)
        return self.head(self.out_norm(h[:, 0]))


@torch.no_grad()
def classify_holistic_segment(
    model: SignGCNTransformer,
    seg_tx67x7: np.ndarray,
    max_frames: int,
    device: torch.device,
    cap: int = 192,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Class probabilities for one segment; long segments are averaged over half-overlapping windows.
    `temperature` comes from the checkpoint config (fitted on validation data, Guo et al. 2017)."""
    logits = segment_window_logits(model, seg_tx67x7, max_frames, device, cap)
    return torch.softmax(logits / temperature, dim=-1).mean(0)


@torch.no_grad()
def segment_window_logits(
    model: SignGCNTransformer, seg_tx67x7: np.ndarray, max_frames: int, device: torch.device, cap: int = 192
) -> torch.Tensor:
    """(windows, classes) logits for one segment, one row per half-overlapping window."""
    x = preprocess_holistic_segment(seg_tx67x7, max_frames=max_frames, cap=cap)
    T = x.shape[0]
    stride = max(1, max_frames // 2)
    starts = list(range(0, max(1, T - max_frames + 1), stride))
    if T > max_frames and starts[-1] != T - max_frames:
        starts.append(T - max_frames)
    windows = np.zeros((len(starts), max_frames, x.shape[1]), dtype=np.float32)
    masks = np.zeros((len(starts), max_frames), dtype=bool)
    for i, s in enumerate(starts):
        chunk = x[s : s + max_frames]
        windows[i, : len(chunk)] = chunk
        masks[i, : len(chunk)] = True
    xb = torch.from_numpy(windows).to(device)
    mb = torch.from_numpy(masks).to(device)
    return model(xb, mb).float().cpu()


MODEL_KEYS = ("graph_channels", "graph_reduction", "d_model", "n_heads", "num_layers", "dim_feedforward", "max_frames")


def load_word_checkpoint(
    ckpt_path: Path, device: Optional[torch.device] = None
) -> Tuple[SignGCNTransformer, Dict[str, int], Dict[int, str], Dict[str, Any]]:
    device = device or torch.device("cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg: Dict[str, Any] = ck["config"]
    if "graph_channels" not in cfg:
        raise ValueError(f"{ckpt_path} was saved by the old (pre-rewrite) word model; retrain it with train_phase2_wlasl.py")
    l2i: Dict[str, int] = ck["label2idx"]
    model = SignGCNTransformer(num_classes=len(l2i), dropout=0.0, **{k: cfg[k] for k in MODEL_KEYS})
    model.load_state_dict(ck.get("ema_state") or ck["model_state"])
    model.to(device).eval()
    return model, l2i, {int(v): k for k, v in l2i.items()}, cfg


if __name__ == "__main__":
    # Self-check: shapes, masking, and that padded frames don't change the prediction.
    torch.manual_seed(0)
    m = SignGCNTransformer(num_classes=5, dropout=0.0).eval()
    x = torch.randn(2, 64, FLAT_DIM)
    mask = torch.ones(2, 64, dtype=torch.bool)
    mask[1, 40:] = False
    out = m(x, mask)
    assert out.shape == (2, 5)
    x2 = x.clone()
    x2[1, 40:] = 99.0  # garbage in padded frames must not matter
    assert torch.allclose(m(x2, mask)[1], out[1], atol=1e-4), "padding leaks into prediction"
    p = classify_holistic_segment(m, np.random.rand(150, NUM_KPTS, FEAT_DIM).astype(np.float32), 64, torch.device("cpu"))
    assert p.shape == (5,) and abs(float(p.sum()) - 1) < 1e-4
    print("ok", sum(t.numel() for t in m.parameters()), "params")
