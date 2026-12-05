"""
Dual-Branch Static + Temporal ASL Letter & Command Classifier (`TemporalLetterNet`).

Extends Sign2Text's `MLP_256x3_centered` (which achieved 99.68% on 24 static letters
but could not recognize motion letters J & Z) with a gated Temporal Trajectory Branch
over rolling 16-frame hand windows (`84` features/frame = 78 geometric + 6 velocity).

Supports:
  - All 26 ASL letters `A–Z` (including dynamic `J` pinky-hook & `Z` index-zigzag)
  - `NOTHING` (a hand that is not showing a letter), 27 classes total
  - Single-frame inference `(B, 1, 84)` or a rolling sequence `(B, T, 84)`
  - A softmax temperature fitted on a held-out participant, so probabilities are calibrated
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_backend.features.hand_features import STATIC_HAND_DIM, TOTAL_HAND_DIM


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)


class TemporalLetterNet(nn.Module):
    """
    Hybrid Static-MLP + Temporal Conv1D-BiGRU classifier.
    - Static branch inspects the current/latest frame's 78 geometric features
      (3 x 256 hidden, matching Sign2Text's MLP_256x3 capacity).
    - Temporal branch inspects the full (B, T, 84) trajectory (velocities + shape change)
      to detect dynamic letters J & Z cleanly without degrading static letters.
    """

    def __init__(
        self,
        num_classes: int = 27,
        input_dim: int = TOTAL_HAND_DIM,
        static_dim: int = STATIC_HAND_DIM,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.hidden_dim = hidden_dim

        # Branch 1: Static Hand Geometry (Sign2Text MLP_256x3_centered lineage)
        self.static_in = nn.Sequential(
            nn.Linear(static_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.static_blocks = nn.Sequential(
            ResidualMLPBlock(hidden_dim, dropout=dropout),
            ResidualMLPBlock(hidden_dim, dropout=dropout),
        )

        # Branch 2: Temporal Trajectory (for J, Z, and motion transitions)
        self.temp_conv = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.temp_gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0.0,
        )
        self.temp_attn = nn.Linear(hidden_dim, 1)

        # Learned motion-aware fusion gate
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 84) or (B, 84) float tensor.
        Returns:
            logits: (B, num_classes)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, 84)

        # Static branch uses the mean of the last 3 frames (or single frame) for stability
        tail_len = min(3, x.size(1))
        x_static = x[:, -tail_len:, : self.static_dim].mean(dim=1)
        h_static = self.static_blocks(self.static_in(x_static))  # (B, H)

        # Temporal branch over full window (B, T, 84)
        c = self.temp_conv(x.transpose(1, 2)).transpose(1, 2)  # (B, T, 128)
        g, _ = self.temp_gru(c)  # (B, T, H)
        attn_w = torch.softmax(self.temp_attn(g), dim=1)  # (B, T, 1)
        h_temp = (g * attn_w).sum(dim=1)  # (B, H)

        alpha = self.gate(torch.cat([h_static, h_temp], dim=-1))
        fused = (1.0 - alpha) * h_static + alpha * h_temp
        return self.head(fused)


@dataclass
class LoadedLetterModel:
    model: TemporalLetterNet
    labels: List[str]
    device: torch.device
    window_size: int = 16
    feature_version: int = 1
    feat_mean: Optional[np.ndarray] = None
    feat_std: Optional[np.ndarray] = None
    temperature: float = 1.0

    def normalize(self, arr: np.ndarray) -> np.ndarray:
        if self.feat_mean is not None and self.feat_std is not None:
            return (arr - self.feat_mean) / self.feat_std
        return arr

    @torch.no_grad()
    def predict_sequence(self, seq_tx84: np.ndarray) -> Tuple[str, float, List[Tuple[str, float]]]:
        normed = self.normalize(np.asarray(seq_tx84, dtype=np.float32))
        if normed.ndim == 2:
            normed = normed[None, :, :]  # (1, T, 84)
        xt = torch.from_numpy(normed).to(self.device)
        logits = self.model(xt)[0] / self.temperature
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        top_idx = np.argsort(-probs)[:5]
        top5 = [(self.labels[int(i)], float(probs[int(i)])) for i in top_idx]
        best_label, best_prob = top5[0]
        return best_label, best_prob, top5


def load_letter_checkpoint(ckpt_path: Path, device: Optional[torch.device] = None) -> LoadedLetterModel:
    if device is None:
        device = torch.device("cpu")
    payload: Dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    labels: List[str] = list(payload["labels"])
    cfg = payload.get("config", {})
    model = TemporalLetterNet(
        num_classes=len(labels),
        input_dim=int(cfg.get("input_dim", TOTAL_HAND_DIM)),
        static_dim=int(cfg.get("static_dim", STATIC_HAND_DIM)),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        dropout=0.0,
    ).to(device)
    state = payload.get("ema_state") or payload["model_state"]
    model.load_state_dict(state, strict=True)
    model.eval()

    feat_mean = payload.get("feat_mean")
    feat_std = payload.get("feat_std")
    return LoadedLetterModel(
        model=model,
        labels=labels,
        device=device,
        window_size=int(cfg.get("window_size", 16)),
        feature_version=int(cfg.get("feature_version", 1)),
        feat_mean=np.asarray(feat_mean, dtype=np.float32) if feat_mean is not None else None,
        feat_std=np.asarray(feat_std, dtype=np.float32) if feat_std is not None else None,
        temperature=float(cfg.get("temperature", 1.0)),
    )
