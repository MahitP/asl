#!/usr/bin/env python3
"""
Trains `TemporalLetterNet` (A–Z including motion letters J and Z, plus NOTHING) on MPS.

  1. Static `(21, 3)` hands become 16-frame "held still" sequences with small tremor and drift.
     Motion clips (J, Z and other SignAlphaSet clips) are cropped in time and oversampled.
  2. Every training hand gets a random camera view: 3D rotation around the wrist, size,
     aspect and shear changes, noise on one finger, and sometimes a mirror (never for J/Z,
     whose mirrored path is a different movement).
  3. ASL-HG participants are split three ways: test (default P9, P10), one calibration
     participant, and the rest for training. The calibration participant only fits the
     softmax temperature, so the engine's thresholds read as real probabilities.
  4. AdamW, cosine LR, label smoothing 0.05, EMA weights; the final-epoch EMA is kept,
     so test data never picks the epoch.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ml_backend.features.hand_features import (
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


def _rotation(roll: float, yaw: float, pitch: float) -> np.ndarray:
    """3x3 rotation from degrees: roll in the image plane, yaw about y, pitch about x."""
    r, y, p = (math.radians(a) for a in (roll, yaw, pitch))
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return (rz @ ry @ rx).astype(np.float32)


def random_view(lm: np.ndarray, allow_mirror: bool = True, mild: bool = False) -> np.ndarray:
    """Re-film a (21, 3) hand or a (T, 21, 3) clip from a random nearby camera, pivoting on the
    first frame's wrist so a clip's motion path turns with the hand. `mild` is the v1 recipe:
    in-plane rotation, size and mirror only."""
    wrist = lm.reshape(-1, 21, 3)[0, 0].copy()
    rel = lm - wrist
    if mild:
        if allow_mirror and random.random() < 0.15:
            rel[..., 0] = -rel[..., 0]
        rel = rel @ _rotation(random.uniform(-18, 18), 0, 0).T * random.uniform(0.85, 1.18)
        return (rel + wrist).astype(np.float32)
    if allow_mirror and random.random() < 0.2:
        rel[..., 0] = -rel[..., 0]
    rel = rel @ _rotation(random.uniform(-18, 18), random.uniform(-25, 25), random.uniform(-20, 20)).T
    rel[..., 0] += random.uniform(-0.1, 0.1) * rel[..., 1]  # shear
    rel[..., 0] *= random.uniform(0.9, 1.1)  # aspect
    rel *= random.uniform(0.85, 1.18)
    if random.random() < 0.2:  # a tracking error on one finger
        f = random.randrange(5)
        palm = float(np.linalg.norm(rel.reshape(-1, 21, 3)[0, 9]))
        rel[..., 1 + 4 * f : 5 + 4 * f, :] += np.random.normal(0.0, 0.04 * palm, size=(4, 3)).astype(np.float32)
    return (rel + wrist).astype(np.float32)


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
        view: str = "full",
        feature_version: int = 1,  # 2 adds the palm-frame dims from hand_features.py
    ):
        self.static_X = static_X
        self.static_y = static_y
        self.labels = labels
        self.augment = augment
        self.mild = view == "mild"
        self.feature_version = feature_version  # an attribute, so DataLoader worker processes see it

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
            f = extract_hand_frame_features(lm, prev_landmarks=None, feature_version=self.feature_version)
            return np.repeat(f[None, :], WINDOW_SIZE, axis=0)

        lm = random_view(lm, mild=self.mild)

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
            feats.append(extract_hand_frame_features(seq_lms[t], prev_landmarks=prev, feature_version=self.feature_version))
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

            seq_lms = random_view(seq_lms, allow_mirror=label_str not in ("J", "Z"), mild=self.mild)
            seq_lms += np.random.normal(0.0, 0.002, size=seq_lms.shape).astype(np.float32)

        return extract_hand_sequence_features(
            list(seq_lms), is_left_hand=False, target_len=WINDOW_SIZE, aspect_ratio=1.0,
            feature_version=self.feature_version,
        )


def compute_dataset_stats(ds: Phase1SequenceDataset, sample_size: int = 6000) -> Tuple[np.ndarray, np.ndarray]:
    idxs = np.random.choice(len(ds), size=min(sample_size, len(ds)), replace=False)
    xs = [ds[int(i)][0].numpy() for i in idxs]
    arr = np.concatenate(xs, axis=0)  # (N*T, 84)
    mean = arr.mean(axis=0).astype(np.float32)
    std = (arr.std(axis=0) + 1e-5).astype(np.float32)
    return mean, std


@torch.no_grad()
def predict_logits(
    model: nn.Module, loader: DataLoader, feat_mean_t: torch.Tensor, feat_std_t: torch.Tensor, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    for xb, yb in loader:
        logits.append(model((xb.to(device) - feat_mean_t) / feat_std_t).float().cpu().numpy())
        ys.append(yb.numpy())
    if not logits:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.concatenate(logits), np.concatenate(ys)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Softmax temperature with the lowest negative log-likelihood on held-out data (Guo et al., 2017)."""
    lt, yt = torch.from_numpy(logits).double(), torch.from_numpy(y)
    grid = np.exp(np.linspace(np.log(0.25), np.log(6.0), 160))
    nll = [nn.functional.cross_entropy(lt / t, yt).item() for t in grid]
    return round(float(grid[int(np.argmin(nll))]), 4)


def calibration_error(logits: np.ndarray, y: np.ndarray, temperature: float, bins: int = 15) -> float:
    """Expected calibration error in %: |accuracy - confidence| per confidence bin, weighted by bin size."""
    p = torch.softmax(torch.from_numpy(logits) / temperature, dim=-1).numpy()
    conf, pred = p.max(1), p.argmax(1)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return round(100.0 * float(ece), 2)


def pct(mask: np.ndarray) -> float:
    return round(100.0 * float(mask.mean()), 2) if mask.size else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-participants", default="P9,P10",
                        help="asl-hg participants held out for testing (they never appear in training)")
    parser.add_argument("--calib-participant", default="",
                        help="asl-hg participant used only to fit the softmax temperature (default: highest-numbered "
                             "non-test one; 'none' trains on every non-test participant and keeps temperature 1)")
    parser.add_argument("--aug", choices=["full", "mild"], default="full",
                        help="full: 3D camera angles, shear, finger noise; mild: the v1 recipe (in-plane rotation, size, mirror)")
    parser.add_argument("--tag", default="",
                        help="if set, write metrics to checkpoints/folds/letters_<tag>.json and leave the live checkpoint alone")
    parser.add_argument("--features", type=int, choices=[1, 2], default=1,
                        help="1: 84-dim features; 2: adds 11 palm-frame dims for M/N/S/T, R/U/V, K/P, G/Q")
    parser.add_argument("--data", default=str(DATA_NPZ), help="phase1 npz bundle (from extract_phase1_letters.py)")
    args = parser.parse_args()
    static_dim, input_dim = hand_dims(args.features)
    test_pids = set(args.test_participants.split(","))

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    data_npz = Path(args.data)
    if not data_npz.exists():
        raise FileNotFoundError(f"Run extract_phase1_letters.py first! Missing {data_npz}")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = np.load(data_npz, allow_pickle=True)
    labels: List[str] = [str(x) for x in bundle["labels"].tolist()]
    if "NOTHING" not in labels or "static_train_pid" not in bundle:
        raise SystemExit("phase1_letters.npz is from an older extractor; re-run extract_phase1_letters.py")
    nothing = labels.index("NOTHING")

    # Split ASL-HG by participant: test participants, one calibration participant, the rest train.
    pid = np.concatenate([bundle["static_train_pid"], bundle["static_test_pid"]])
    all_X = np.concatenate([bundle["static_train_X"], bundle["static_test_X"]])
    all_y = np.concatenate([bundle["static_train_y"], bundle["static_test_y"]])
    others = sorted(set(pid) - {""} - test_pids, key=lambda p: int(p[1:]))
    calib_pid = args.calib_participant or others[-1]
    is_test = np.isin(pid, list(test_pids))
    is_calib = pid == calib_pid
    is_train = ~(is_test | is_calib)
    assert is_test.any() and (is_calib.any() or calib_pid == "none"), "test or calibration participant not in the data"
    print(f"Test participants {sorted(test_pids)}: {int(is_test.sum())} images | calibration {calib_pid}: "
          f"{int(is_calib.sum())} | training participants {sorted(set(pid[is_train]) - {''}, key=lambda p: int(p[1:]))}")

    dyn_train_X = list(bundle["dyn_train_X"])
    dyn_train_y = bundle["dyn_train_y"]
    dyn_val_X = list(bundle["dyn_val_X"])
    dyn_val_y = bundle["dyn_val_y"]
    for ch in ("J", "Z"):
        idx = labels.index(ch)
        print(f"Motion `{ch}` clips -> train: {int((dyn_train_y == idx).sum())}, held out: {int((dyn_val_y == idx).sum())}")

    no_static = (np.zeros((0, 21, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64))
    no_dyn = ([], np.zeros((0,), dtype=np.int64))
    train_ds = Phase1SequenceDataset(all_X[is_train], all_y[is_train], dyn_train_X, dyn_train_y,
                                     labels=labels, augment=True, dyn_repeat=20, view=args.aug,
                                     feature_version=args.features)
    test_ds = Phase1SequenceDataset(all_X[is_test], all_y[is_test], *no_dyn, labels=labels, augment=False, feature_version=args.features)
    calib_ds = Phase1SequenceDataset(all_X[is_calib], all_y[is_calib], dyn_val_X, dyn_val_y, labels=labels, augment=False, feature_version=args.features)
    motion_ds = Phase1SequenceDataset(*no_static, dyn_val_X, dyn_val_y, labels=labels, augment=False, feature_version=args.features)

    print("Computing feature normalization statistics...")
    feat_mean, feat_std = compute_dataset_stats(train_ds)

    # Balanced class sampling so rare classes (J, Z) still train
    class_counts = np.bincount(train_ds.all_targets, minlength=len(labels)).astype(np.float64)
    class_weights = np.where(class_counts > 0, 1.0 / np.sqrt(class_counts), 0.0)
    sample_weights = torch.from_numpy(class_weights[train_ds.all_targets]).double()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=256, sampler=sampler, num_workers=4, persistent_workers=True)
    eval_loader = lambda ds: DataLoader(ds, batch_size=512, shuffle=False, num_workers=2)  # noqa: E731
    test_loader, calib_loader, motion_loader = eval_loader(test_ds), eval_loader(calib_ds), eval_loader(motion_ds)

    device = select_device()
    print(f"Training TemporalLetterNet ({len(labels)} classes) on {device}...")
    model = TemporalLetterNet(num_classes=len(labels), input_dim=input_dim, static_dim=static_dim, hidden_dim=256, dropout=0.20).to(device)
    ema_model = copy.deepcopy(model)
    ema_decay = 0.99
    feat_mean_t = torch.from_numpy(feat_mean).to(device)
    feat_std_t = torch.from_numpy(feat_std).to(device)

    epochs = 22
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, steps = 0.0, 0
        for xb, yb in train_loader:
            xb = (xb.to(device) - feat_mean_t) / feat_std_t
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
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

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:  # progress only; never used to pick the epoch
            lg, yy = predict_logits(ema_model, test_loader, feat_mean_t, feat_std_t, device)
            print(f"Epoch {epoch:02d}/{epochs} | loss={running_loss/max(steps,1):.4f} "
                  f"| Unseen Signers={pct(lg.argmax(1) == yy)}% | elapsed={time.time()-t0:.1f}s", flush=True)

    # Final-epoch EMA: fit the temperature on the calibration participant, then score once on test.
    cal_lg, cal_y = predict_logits(ema_model, calib_loader, feat_mean_t, feat_std_t, device)
    temperature = fit_temperature(cal_lg, cal_y) if is_calib.any() else 1.0
    te_lg, te_y = predict_logits(ema_model, test_loader, feat_mean_t, feat_std_t, device)
    mo_lg, mo_y = predict_logits(ema_model, motion_loader, feat_mean_t, feat_std_t, device)
    te_p, mo_p = te_lg.argmax(1), mo_lg.argmax(1)
    is_letter = te_y != nothing
    wrong = Counter((labels[a], labels[b]) for a, b in zip(te_y, te_p) if a != b)

    metrics = {
        "unseen_signers_acc_pct": pct(te_p[is_letter] == te_y[is_letter]),
        "unseen_signers": sorted(test_pids),
        "calibration_participant": calib_pid,
        "augmentation": args.aug,
        "unseen_signer_images": int(is_test.sum()),
        "unseen_letters_called_nothing_pct": pct(te_p[is_letter] == nothing),
        "unseen_nothing_recall_pct": pct(te_p[~is_letter] == nothing),
        "unseen_signers_per_letter_pct": {
            labels[i]: pct(te_p[te_y == i] == i) for i in np.unique(te_y) if i != nothing
        },
        "unseen_top_confusions": [f"{a} -> {b} x{n}" for (a, b), n in wrong.most_common(12)],
        "motion_holdout_acc_pct": pct(mo_p == mo_y),
        "motion_holdout_per_letter_pct": {ch: pct(mo_p[mo_y == labels.index(ch)] == labels.index(ch)) for ch in ("J", "Z")},
        "temperature": temperature,
        "unseen_calibration_error_pct": {"before": calibration_error(te_lg, te_y, 1.0),
                                         "after": calibration_error(te_lg, te_y, temperature)},
        "note": "unseen-signer accuracy covers the 24 static letters (a letter read as NOTHING counts as wrong). "
                "NOTHING here is ASL-HG digits 3/4/5/7/8. Motion holdout clips (J/Z and others) come from "
                "SignAlphaSet signers who also appear in training (no signer labels).",
        "num_classes": len(labels),
        "labels": labels,
    }
    ckpt_path, metrics_path = OUT_CKPT, METRICS_JSON
    if args.tag:
        (CKPT_DIR / "folds").mkdir(exist_ok=True)
        ckpt_path, metrics_path = CKPT_DIR / "folds" / f"letters_{args.tag}.pt", CKPT_DIR / "folds" / f"letters_{args.tag}.json"
    torch.save({
        "labels": labels,
        "config": {"input_dim": input_dim, "static_dim": static_dim, "feature_version": args.features, "hidden_dim": 256,
                   "window_size": WINDOW_SIZE, "temperature": temperature},
        "model_state": cpu_state_dict(model),
        "ema_state": cpu_state_dict(ema_model),
        "feat_mean": feat_mean,
        "feat_std": feat_std,
    }, ckpt_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved -> {ckpt_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
