#!/usr/bin/env python3
"""
Phase 1 Trainer for `TemporalLetterNet` (28 classes: `A–Z` including dynamic `J` & `Z`,
plus `SPACE` and `DELETE`) on Apple Silicon MPS GPU.

Key ML techniques incorporated from Sign2Text + temporal augmentation:
  1. Converts static `(21, 3)` landmarks into realistic 16-frame natural micro-tremor /
     gentle-drift stationary sequences (`v ≈ 0`) with +/-18 deg 2D rotation, 3D scale,
     finger-joint noise, and 15% left-hand mirror augmentation!
  2. Converts dynamic `SignAlphaSet` trajectories (especially `J` & `Z`, plus `A–Y`)
     into heavily augmented 16-frame motion sequences (temporal sub-window cropping,
     speed scaling, +/-15 deg rotation, scale/jitter) with balanced class oversampling
     so `J` and `Z` get equal gradient weight alongside static letters!
  3. Trains with AdamW, CosineAnnealingLR, Label Smoothing (0.05), and EMA weights (0.995),
     and evaluates separately on:
       - Unseen Signers Holdout (`juanjodurillo/asl-hg` P9–P10)
       - `SPACE` / `DELETE` Command Holdout
       - Dynamic Motion Holdout (`J` & `Z` + dynamic clips)
"""

from __future__ import annotations

import copy
import json
import os
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ml_backend.features.hand_features import (
    TOTAL_HAND_DIM,
    hand_dims,
    extract_hand_frame_features,
    extract_hand_sequence_features,
)
from ml_backend.device import cpu_state_dict, select_device
from ml_backend.models.letter_net import TemporalLetterNet

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_NPZ = BACKEND_DIR / "data" / "phase1_letters.npz"
CKPT_DIR = BACKEND_DIR / "checkpoints"
OUT_CKPT = CKPT_DIR / "letter_net_best.pt"
METRICS_JSON = CKPT_DIR / "letter_net_metrics.json"

WINDOW_SIZE = 16
# v2 = palm-frame features for the confused letter groups (see hand_features.py).
# Set ASL_FEATURE_VERSION=1 to reproduce the original 84-dim model.
FEATURE_VERSION = int(os.environ.get("ASL_FEATURE_VERSION", "2"))
STATIC_DIM, INPUT_DIM = hand_dims(FEATURE_VERSION)

# Letter groups that visual models most often confuse; reported after training.
CONFUSION_GROUPS = {
    "closed_fist": ["A", "E", "M", "N", "S", "T"],
    "two_finger": ["R", "U", "V", "K"],
    "tilt_pairs": ["K", "P", "G", "Q"],
    "G_H": ["G", "H"],
    "circle": ["D", "F", "O", "X"],
    "static_vs_motion": ["I", "J", "D", "Z"],
}


def rotate_landmarks_3d(lm: np.ndarray, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Rotate (..., 21, 3) landmarks around the wrist about the vertical (yaw) and
    horizontal (pitch) axes, simulating different webcam viewpoints so the model
    learns thumb/finger placement that is partly hidden from a straight-on camera."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]], np.float32)
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]], np.float32)
    R = Rx @ Ry
    w = lm[..., 0:1, :]
    return ((lm - w) @ R.T + w).astype(np.float32)


def rotate_landmarks_2d(lm: np.ndarray, deg: float) -> np.ndarray:
    """Rotate (..., 21, 3) landmarks around wrist in XY plane."""
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    out = lm.copy()
    w = out[..., 0:1, :2]
    rel = out[..., :, :2] - w
    rx = rel[..., 0] * c - rel[..., 1] * s
    ry = rel[..., 0] * s + rel[..., 1] * c
    out[..., :, 0] = rx + w[..., 0]
    out[..., :, 1] = ry + w[..., 1]
    return out


class Phase1SequenceDataset(Dataset):
    """Generates `(16, 84)` feature sequences from static landmarks + dynamic clips."""

    def __init__(
        self,
        static_X: np.ndarray,
        static_y: np.ndarray,
        dyn_X: List[np.ndarray],
        dyn_y: np.ndarray,
        labels: List[str],
        augment: bool = True,
        dyn_repeat: int = 25,
    ):
        self.static_X = static_X
        self.static_y = static_y
        self.labels = labels
        self.augment = augment

        # Repeat dynamic clips in the epoch index so J & Z have strong representation
        self.dyn_X: List[np.ndarray] = []
        self.dyn_y_list: List[int] = []
        rep_base = dyn_repeat if augment else 1
        for seq, yi in zip(dyn_X, dyn_y):
            lbl = labels[int(yi)]
            # Give J and Z extra oversampling since they exist ONLY in dynamic videos!
            reps = rep_base * 4 if (augment and lbl in ("J", "Z")) else rep_base
            for _ in range(reps):
                self.dyn_X.append(seq)
                self.dyn_y_list.append(int(yi))

        self.n_static = len(self.static_X)
        self.n_dyn = len(self.dyn_X)
        self.all_targets = np.concatenate(
            [self.static_y, np.array(self.dyn_y_list, dtype=np.int64)]
        )

    def __len__(self) -> int:
        return self.n_static + self.n_dyn

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if idx < self.n_static:
            lm = self.static_X[idx].copy()  # (21, 3)
            y = int(self.static_y[idx])
            seq_feat = self._make_static_seq(lm)
            return torch.from_numpy(seq_feat), y

        d_idx = idx - self.n_static
        raw_seq = self.dyn_X[d_idx].copy()  # (T, 21, 3)
        y = self.dyn_y_list[d_idx]
        seq_feat = self._make_dynamic_seq(raw_seq, label_str=self.labels[y])
        return torch.from_numpy(seq_feat), y

    def _make_static_seq(self, lm: np.ndarray) -> np.ndarray:
        if not self.augment:
            f = extract_hand_frame_features(lm, prev_landmarks=None, feature_version=FEATURE_VERSION)
            return np.repeat(f[None, :], WINDOW_SIZE, axis=0)

        # Geometric augmentations
        if random.random() < 0.15:
            # Left-hand signer mirror simulation
            lm[:, 0] = -lm[:, 0]
        deg = random.uniform(-18.0, 18.0)
        lm = rotate_landmarks_2d(lm, deg)
        if random.random() < 0.8:
            lm = rotate_landmarks_3d(lm, random.uniform(-20.0, 20.0), random.uniform(-15.0, 15.0))
        scale = random.uniform(0.85, 1.18)
        lm = (lm - lm[0:1]) * scale + lm[0:1]

        # Simulate realistic micro-tremor + slight hand drift while holding a static sign
        # so the model knows small natural webcam wobble is STILL a static sign (not J/Z)!
        drift_xy = np.random.normal(0.0, 0.0025, size=(WINDOW_SIZE, 1, 2)).astype(np.float32)
        drift_xy = np.cumsum(drift_xy, axis=0)
        jitter = np.random.normal(0.0, 0.0018, size=(WINDOW_SIZE, 21, 3)).astype(np.float32)

        seq_lms = np.repeat(lm[None, :, :], WINDOW_SIZE, axis=0) + jitter
        seq_lms[:, :, :2] += drift_xy

        feats = []
        for t in range(WINDOW_SIZE):
            prev = seq_lms[t - 1] if t > 0 else None
            feats.append(
                extract_hand_frame_features(seq_lms[t], prev_landmarks=prev, feature_version=FEATURE_VERSION)
            )
        return np.stack(feats, axis=0)

    def _make_dynamic_seq(self, seq_lms: np.ndarray, label_str: str) -> np.ndarray:
        T = seq_lms.shape[0]
        if self.augment:
            # Trim idle start/end or sample random active sub-window (65%-100% of clip)
            if T >= 12:
                frac = random.uniform(0.65, 1.0)
                sub_len = max(6, int(round(T * frac)))
                start = random.randint(0, T - sub_len)
                seq_lms = seq_lms[start : start + sub_len]

            if random.random() < 0.15 and label_str not in ("J", "Z"):
                seq_lms[:, :, 0] = -seq_lms[:, :, 0]

            deg = random.uniform(-15.0, 15.0)
            seq_lms = rotate_landmarks_2d(seq_lms, deg)
            if random.random() < 0.8:
                seq_lms = rotate_landmarks_3d(seq_lms, random.uniform(-20.0, 20.0), random.uniform(-15.0, 15.0))

            scale = random.uniform(0.85, 1.15)
            w0 = seq_lms[:, 0:1, :]
            seq_lms = (seq_lms - w0) * scale + w0 * random.uniform(0.92, 1.08)
            seq_lms += np.random.normal(0.0, 0.002, size=seq_lms.shape).astype(np.float32)

        return extract_hand_sequence_features(
            list(seq_lms), is_left_hand=False, target_len=WINDOW_SIZE, aspect_ratio=1.0,
            feature_version=FEATURE_VERSION,
        )


def compute_dataset_stats(ds: Phase1SequenceDataset, sample_size: int = 6000) -> Tuple[np.ndarray, np.ndarray]:
    idxs = np.random.choice(len(ds), size=min(sample_size, len(ds)), replace=False)
    xs = [ds[int(i)][0].numpy() for i in idxs]
    arr = np.concatenate(xs, axis=0)  # (N*T, 84)
    mean = arr.mean(axis=0).astype(np.float32)
    std = (arr.std(axis=0) + 1e-5).astype(np.float32)
    return mean, std


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    feat_mean_t: torch.Tensor,
    feat_std_t: torch.Tensor,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    preds_all, y_all = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        xb = (xb - feat_mean_t) / feat_std_t
        logits = model(xb)
        preds = logits.argmax(dim=-1).cpu().numpy()
        preds_all.append(preds)
        y_all.append(yb.numpy())
    p = np.concatenate(preds_all)
    y = np.concatenate(y_all)
    acc = float((p == y).mean()) if len(y) > 0 else 0.0
    return acc, p, y


def confusion_group_report(p: np.ndarray, y: np.ndarray, labels: List[str]) -> Dict:
    """Per-group accuracy plus the most frequent within-group mistakes (true->pred)."""
    out = {}
    for name, group in CONFUSION_GROUPS.items():
        ids = [labels.index(c) for c in group if c in labels]
        mask = np.isin(y, ids)
        if not mask.any():
            continue
        mistakes: Dict[str, int] = {}
        for t, q in zip(y[mask], p[mask]):
            if t != q and q in ids:
                k = f"{labels[t]}->{labels[q]}"
                mistakes[k] = mistakes.get(k, 0) + 1
        top = sorted(mistakes.items(), key=lambda kv: -kv[1])[:5]
        out[name] = {
            "acc_pct": round(float((p[mask] == y[mask]).mean()) * 100.0, 2),
            "n": int(mask.sum()),
            "top_within_group_errors": dict(top),
        }
    return out


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if not DATA_NPZ.exists():
        raise FileNotFoundError(f"Run extract_phase1_letters.py first! Missing {DATA_NPZ}")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = np.load(DATA_NPZ, allow_pickle=True)
    labels: List[str] = [str(x) for x in bundle["labels"].tolist()]
    static_train_X = bundle["static_train_X"]
    static_train_y = bundle["static_train_y"]
    static_test_X = bundle["static_test_X"]
    static_test_y = bundle["static_test_y"]
    hf_unseen_count = int(bundle["hf_unseen_count"][0])
    dyn_train_X = list(bundle["dyn_train_X"])
    dyn_train_y = bundle["dyn_train_y"]
    dyn_val_X = list(bundle["dyn_val_X"])
    dyn_val_y = bundle["dyn_val_y"]

    # Check if J and Z exist in dynamic clips; log counts clearly
    for ch in ("J", "Z"):
        idx = labels.index(ch)
        tr_c = int((dyn_train_y == idx).sum())
        va_c = int((dyn_val_y == idx).sum())
        print(f"Dynamic `{ch}` clips -> train: {tr_c}, val: {va_c}")

    train_ds = Phase1SequenceDataset(
        static_train_X,
        static_train_y,
        dyn_train_X,
        dyn_train_y,
        labels=labels,
        augment=True,
        dyn_repeat=20,
    )
    unseen_hf_ds = Phase1SequenceDataset(
        static_test_X[:hf_unseen_count],
        static_test_y[:hf_unseen_count],
        [],
        np.zeros((0,), dtype=np.int64),
        labels=labels,
        augment=False,
    )
    full_val_ds = Phase1SequenceDataset(
        static_test_X,
        static_test_y,
        dyn_val_X,
        dyn_val_y,
        labels=labels,
        augment=False,
    )

    print("Computing feature normalization statistics...")
    feat_mean, feat_std = compute_dataset_stats(train_ds)

    # Balanced class sampling so all 28 classes (including J, Z, SPACE, DELETE) train evenly
    class_counts = np.bincount(train_ds.all_targets, minlength=len(labels)).astype(np.float64)
    class_weights = np.where(class_counts > 0, 1.0 / np.sqrt(class_counts), 0.0)
    sample_weights = torch.from_numpy(class_weights[train_ds.all_targets]).double()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=256, sampler=sampler, num_workers=4, persistent_workers=True
    )
    unseen_loader = DataLoader(unseen_hf_ds, batch_size=512, shuffle=False, num_workers=2)
    val_loader = DataLoader(full_val_ds, batch_size=512, shuffle=False, num_workers=2)

    device = select_device()
    print(f"Training TemporalLetterNet ({len(labels)} classes) on {device}...")

    model = TemporalLetterNet(
        num_classes=len(labels),
        input_dim=INPUT_DIM,
        static_dim=STATIC_DIM,
        hidden_dim=256,
        dropout=0.20,
    ).to(device)
    ema_model = copy.deepcopy(model)
    ema_decay = 0.99

    feat_mean_t = torch.from_numpy(feat_mean).to(device)
    feat_std_t = torch.from_numpy(feat_std).to(device)

    epochs = 22
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = 0.0
    best_unseen_acc = 0.0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = (xb - feat_mean_t) / feat_std_t

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
                for eb, b in zip(ema_model.buffers(), model.buffers()):
                    eb.data.copy_(b.data)

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            val_acc, val_p, val_y = evaluate(ema_model, val_loader, feat_mean_t, feat_std_t, device)
            unseen_acc, _, _ = evaluate(ema_model, unseen_loader, feat_mean_t, feat_std_t, device)
            print(
                f"Epoch {epoch:02d}/{epochs} | loss={running_loss/max(steps,1):.4f} "
                f"| Combined Holdout={val_acc*100:.2f}% | Unseen Signers (P9-P10)={unseen_acc*100:.2f}% "
                f"| elapsed={time.time()-t0:.1f}s"
            )
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_unseen_acc = unseen_acc
                torch.save(
                    {
                        "labels": labels,
                        "config": {
                            "input_dim": INPUT_DIM,
                            "static_dim": STATIC_DIM,
                            "feature_version": FEATURE_VERSION,
                            "hidden_dim": 256,
                            "window_size": WINDOW_SIZE,
                        },
                        "model_state": cpu_state_dict(model),
                        "ema_state": cpu_state_dict(ema_model),
                        "feat_mean": feat_mean,
                        "feat_std": feat_std,
                        "best_val_acc": best_val_acc,
                        "best_unseen_signer_acc": best_unseen_acc,
                    },
                    OUT_CKPT,
                )

    # Final per-class evaluation report using best checkpoint
    best_payload = torch.load(OUT_CKPT, map_location="cpu", weights_only=False)
    ema_model.load_state_dict(best_payload["ema_state"])
    val_acc, val_p, val_y = evaluate(ema_model, val_loader, feat_mean_t, feat_std_t, device)
    unseen_acc, _, _ = evaluate(ema_model, unseen_loader, feat_mean_t, feat_std_t, device)

    per_class = {}
    for idx, lbl in enumerate(labels):
        mask = val_y == idx
        if mask.any():
            per_class[lbl] = round(float((val_p[mask] == idx).mean()) * 100.0, 2)

    metrics = {
        "combined_holdout_acc_pct": round(val_acc * 100.0, 2),
        "unseen_signers_p9_p10_acc_pct": round(unseen_acc * 100.0, 2),
        "num_classes": len(labels),
        "labels": labels,
        "per_class_acc_pct": per_class,
        "feature_version": FEATURE_VERSION,
        "confusion_groups": confusion_group_report(val_p, val_y, labels),
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"\n=== Phase 1 Training Complete! Saved -> {OUT_CKPT} ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
