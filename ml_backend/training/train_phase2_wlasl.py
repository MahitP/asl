#!/usr/bin/env python3
"""
Phase 2 Trainer for `SignGCNTransformer` (CTR-GCN + Conv1d + 4-Layer Transformer)
on `WLASL-100` using Apple Silicon MPS GPU.

Implements Sign2Text's full webcam domain-gap recipe (`config.json`):
  - Temporal speed scaling (`0.7x - 1.3x`), random temporal sub-cropping, idle padding
  - Shoulder-centered +/-15 deg rotation, spatial scaling, spatial jitter, frame drop
  - Temporal chunk masking, Mixup (`alpha=0.15`), Label Smoothing (`0.1`), EMA (`0.995`)
  - Multi-clip test-time averaging (`classify_holistic_segment`) for Val & Test Top-1 / Top-5!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml_backend.features.holistic_features import (
    CONF_THRESH,
    FEAT_DIM,
    FLAT_DIM,
    SHOULDER_L,
    SHOULDER_R,
    preprocess_holistic_segment,
)
from ml_backend.device import cpu_state_dict, select_device
from ml_backend.models.sign_gcn_transformer import (
    SignGCNTransformer,
    classify_holistic_segment,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_NPZ = BACKEND_DIR / "data" / "phase2_wlasl100.npz"
CKPT_DIR = BACKEND_DIR / "checkpoints"
OUT_CKPT = CKPT_DIR / "word_gcn_best.pt"
METRICS_JSON = CKPT_DIR / "word_gcn_metrics.json"

MAX_FRAMES = 64


def augment_holistic_clip(seg: np.ndarray) -> np.ndarray:
    """Apply Sign2Text domain-gap augmentations to raw `(T, 67, 7)` clip."""
    arr = seg.copy()
    T = arr.shape[0]

    # 1. Partial temporal sub-crop (p=0.4)
    if T >= 14 and random.random() < 0.40:
        frac = random.uniform(0.70, 0.95)
        sub = max(8, int(round(T * frac)))
        st = random.randint(0, T - sub)
        arr = arr[st : st + sub]
        T = arr.shape[0]

    # 2. Speed jitter 0.7x - 1.3x via temporal resampling (p=0.5)
    if T >= 6 and random.random() < 0.50:
        speed = random.uniform(0.72, 1.28)
        new_T = max(6, min(160, int(round(T / speed))))
        idx = np.linspace(0, T - 1, new_T).astype(np.int64)
        arr = arr[idx]
        T = arr.shape[0]

    # 3. Random frame drop (p=0.15)
    if T > 10 and random.random() < 0.15:
        keep = np.array([random.random() > 0.08 for _ in range(T)])
        if keep.sum() >= 6:
            arr = arr[keep]
            T = arr.shape[0]

    # 4. Idle start/end padding (simulates SignSpotter pre/post rest frames, p=0.25)
    if random.random() < 0.25:
        pad_pre = random.randint(0, 4)
        pad_post = random.randint(0, 4)
        parts = []
        if pad_pre > 0:
            p0 = np.repeat(arr[0:1], pad_pre, axis=0)
            p0[:, :, 3:7] = 0.0
            parts.append(p0)
        parts.append(arr)
        if pad_post > 0:
            p1 = np.repeat(arr[-1:], pad_post, axis=0)
            p1[:, :, 3:7] = 0.0
            parts.append(p1)
        arr = np.concatenate(parts, axis=0)

    # 5. 2D Rotation around shoulder midpoint (+/- 15 deg, p=0.5) & scale
    vis = arr[:, :, 2] >= CONF_THRESH
    if random.random() < 0.50:
        rad = math.radians(random.uniform(-15.0, 15.0))
        c, s = math.cos(rad), math.sin(rad)
        sh_mid = (arr[:, SHOULDER_L : SHOULDER_L + 1, :2] + arr[:, SHOULDER_R : SHOULDER_R + 1, :2]) / 2.0
        rel = arr[:, :, :2] - sh_mid
        rx = rel[:, :, 0] * c - rel[:, :, 1] * s
        ry = rel[:, :, 0] * s + rel[:, :, 1] * c
        arr[:, :, 0] = np.where(vis, rx + sh_mid[:, :, 0], 0.0)
        arr[:, :, 1] = np.where(vis, ry + sh_mid[:, :, 1], 0.0)
        # Rotate velocity & acceleration vectors identically
        for ch_x, ch_y in ((3, 4), (5, 6)):
            vx, vy = arr[:, :, ch_x].copy(), arr[:, :, ch_y].copy()
            arr[:, :, ch_x] = vx * c - vy * s
            arr[:, :, ch_y] = vx * s + vy * c

    if random.random() < 0.40:
        sc = random.uniform(0.90, 1.10)
        arr[:, :, 0:2] = np.where(vis[..., None], arr[:, :, 0:2] * sc, 0.0)
        arr[:, :, 3:7] *= sc

    if random.random() < 0.35:
        noise = np.random.normal(0.0, 0.004, size=arr[:, :, 0:2].shape).astype(np.float32)
        arr[:, :, 0:2] = np.where(vis[..., None], arr[:, :, 0:2] + noise, 0.0)

    return arr


class WLASLDataset(Dataset):
    def __init__(self, seqs: List[np.ndarray], labels: np.ndarray, max_frames: int = MAX_FRAMES, augment: bool = True):
        self.seqs = seqs
        self.labels = labels
        self.max_frames = max_frames
        self.augment = augment

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        raw = self.seqs[idx]
        y = int(self.labels[idx])
        seg = augment_holistic_clip(raw) if self.augment else raw
        x2 = preprocess_holistic_segment(seg, max_frames=self.max_frames, cap=self.max_frames)

        # Temporal chunk masking on normalized features (Sign2Text time_mask_p=0.3)
        T, D = x2.shape
        if self.augment and T >= 10 and random.random() < 0.30:
            m_len = random.randint(1, max(1, int(T * 0.15)))
            st = random.randint(0, T - m_len)
            x2[st : st + m_len] = 0.0

        mask = np.ones(self.max_frames, dtype=bool)
        if T < self.max_frames:
            pad = np.zeros((self.max_frames - T, D), dtype=np.float32)
            x2 = np.concatenate([x2, pad], axis=0)
            mask[T:] = False
        elif T > self.max_frames:
            x2 = x2[: self.max_frames]

        return torch.from_numpy(x2), torch.from_numpy(mask), y


@torch.no_grad()
def evaluate_multiclip(
    model: SignGCNTransformer,
    seqs: List[np.ndarray],
    labels: np.ndarray,
    max_frames: int,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    if len(seqs) == 0:
        return 0.0, 0.0
    top1_ok = 0
    top5_ok = 0
    for seg, y in zip(seqs, labels):
        probs = classify_holistic_segment(model, seg, max_frames=max_frames, device=device)
        k = min(5, probs.numel())
        _, topk_i = probs.topk(k)
        top_list = topk_i.tolist()
        if top_list[0] == int(y):
            top1_ok += 1
        if int(y) in top_list:
            top5_ok += 1
    n = len(seqs)
    return top1_ok / n, top5_ok / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        default=str(DATA_NPZ),
        help="Path to phase2_wlasl{K}.npz dataset bundle.",
    )
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument(
        "--out-ckpt",
        type=str,
        default="",
        help="Save to this checkpoint instead of word_gcn_best.pt (keeps the app's model untouched).",
    )
    parser.add_argument("--no-reload", action="store_true", help="Don't hot-reload the running app.")
    args = parser.parse_args()
    global OUT_CKPT, METRICS_JSON
    if args.out_ckpt:
        OUT_CKPT = Path(args.out_ckpt)
        METRICS_JSON = OUT_CKPT.with_name(OUT_CKPT.stem + "_metrics.json")
        args.no_reload = True  # a side checkpoint is not what the app loads

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Run extract_phase2_wlasl.py first! Missing {data_path}")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    # Preserve existing WLASL-100 checkpoint before training a larger vocabulary
    if not args.out_ckpt and OUT_CKPT.exists() and "300" in data_path.name:
        backup_100 = CKPT_DIR / "word_gcn_wlasl100.pt"
        if not backup_100.exists():
            shutil.copy2(OUT_CKPT, backup_100)

    bundle = np.load(data_path, allow_pickle=True)
    label2idx: Dict[str, int] = json.loads(str(bundle["label2idx_json"][0]))
    train_X = list(bundle["train_X"])
    train_y = bundle["train_y"]
    val_X = list(bundle["val_X"])
    val_y = bundle["val_y"]
    test_X = list(bundle["test_X"])
    test_y = bundle["test_y"]

    num_classes = len(label2idx)
    print(
        f"Training SignGCNTransformer on WLASL-{num_classes}: "
        f"train={len(train_X)}, val={len(val_X)}, test={len(test_X)}"
    )

    train_ds = WLASLDataset(train_X, train_y, max_frames=MAX_FRAMES, augment=True)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True, num_workers=0)

    device = select_device()
    # Scale transformer capacity cleanly for WLASL-300 (matching Sign2Text's 347-class config.json)
    is_large = num_classes >= 200
    cfg = {
        "input_dim": FLAT_DIM,
        "max_frames": MAX_FRAMES,
        "d_model": 256 if is_large else 192,
        "n_heads": 8 if is_large else 6,
        "num_layers": 4 if is_large else 3,
        "dim_feedforward": 768 if is_large else 512,
        "dropout": 0.30,
        "input_dropout": 0.20,
        "pooling": "cls",
        "use_gcn": True,
        "gcn_hidden": 64,
        "gcn_dropout": 0.10,
        "use_ctr_gcn": True,
        "ctr_gcn_channels": [FEAT_DIM, 64, 64, FEAT_DIM],
        "ctr_rel_reduction": 8,
        "ctr_num_subsets": 3,
    }

    model = SignGCNTransformer(
        input_dim=cfg["input_dim"],
        num_classes=num_classes,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
        input_dropout=cfg["input_dropout"],
        max_len=cfg["max_frames"],
        pooling=cfg["pooling"],
        use_gcn=cfg["use_gcn"],
        gcn_hidden=cfg["gcn_hidden"],
        gcn_dropout=cfg["gcn_dropout"],
        use_ctr_gcn=cfg["use_ctr_gcn"],
        ctr_gcn_channels=cfg["ctr_gcn_channels"],
        ctr_rel_reduction=cfg["ctr_rel_reduction"],
        ctr_num_subsets=cfg["ctr_num_subsets"],
    ).to(device)
    ema_model = copy.deepcopy(model)
    ema_decay = 0.992

    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    cls_w = np.where(counts > 0, np.mean(counts[counts > 0]) / np.sqrt(counts * np.mean(counts[counts > 0])), 1.0)
    cls_w_t = torch.from_numpy(cls_w).to(device)

    epochs = int(args.epochs)
    warmup_epochs = 8
    base_lr = 8e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.06)
    criterion = nn.CrossEntropyLoss(weight=cls_w_t, label_smoothing=0.10)

    best_score = -1.0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # Linear warmup + cosine decay
        if epoch <= warmup_epochs:
            lr = base_lr * (epoch / warmup_epochs)
        else:
            prog = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            lr = 1e-5 + 0.5 * (base_lr - 1e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        loss_sum = 0.0
        steps = 0
        for xb, mb, yb in train_loader:
            xb = xb.to(device)
            mb = mb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)

            # Mixup (p=0.25, alpha=0.15)
            if random.random() < 0.25:
                lam = float(np.random.beta(0.15, 0.15))
                perm = torch.randperm(xb.size(0), device=device)
                xb_mix = lam * xb + (1.0 - lam) * xb[perm]
                mb_mix = mb | mb[perm]
                logits = model(xb_mix, mb_mix)
                loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb[perm])
            else:
                logits = model(xb, mb)
                loss = criterion(logits, yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()

            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
                for eb, b in zip(ema_model.buffers(), model.buffers()):
                    eb.data.copy_(b.data)

            loss_sum += float(loss.item())
            steps += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            # Evaluate both raw model (early epochs before EMA warms up) & EMA model
            eval_net = ema_model if epoch >= 25 else model
            val_t1, val_t5 = evaluate_multiclip(eval_net, val_X, val_y, MAX_FRAMES, device)
            score = val_t1 + 0.15 * val_t5
            print(
                f"Epoch {epoch:03d}/{epochs} | lr={lr:.5f} | loss={loss_sum/max(steps,1):.4f} "
                f"| Val Top-1={val_t1*100:.2f}% Top-5={val_t5*100:.2f}% | elapsed={time.time()-t0:.1f}s"
            )
            if score >= best_score:
                best_score = score
                torch.save(
                    {
                        "config": cfg,
                        "label2idx": label2idx,
                        "model_state": cpu_state_dict(model),
                        "ema_state": cpu_state_dict(eval_net),
                        "best_val_acc": val_t1,
                        "best_val_top5": val_t5,
                    },
                    OUT_CKPT,
                )

    best_ck = torch.load(OUT_CKPT, map_location="cpu", weights_only=False)
    ema_model.load_state_dict(best_ck["ema_state"])
    val_t1, val_t5 = evaluate_multiclip(ema_model, val_X, val_y, MAX_FRAMES, device)
    test_t1, test_t5 = evaluate_multiclip(ema_model, test_X, test_y, MAX_FRAMES, device)

    metrics = {
        "num_classes": num_classes,
        "val_top1_pct": round(val_t1 * 100.0, 2),
        "val_top5_pct": round(val_t5 * 100.0, 2),
        "test_top1_pct": round(test_t1 * 100.0, 2),
        "test_top5_pct": round(test_t5 * 100.0, 2),
        "train_clips": len(train_X),
        "val_clips": len(val_X),
        "test_clips": len(test_X),
    }
    if not args.out_ckpt:
        metrics_file = CKPT_DIR / f"word_gcn_wlasl{num_classes}_metrics.json"
        metrics_file.write_text(json.dumps(metrics, indent=2))
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    print(f"\n=== Phase 2 WLASL-{num_classes} Training Complete! Saved -> {OUT_CKPT} ===")
    print(json.dumps(metrics, indent=2))

    # Automatically hot-reload live ML server on :8910 if running
    if args.no_reload:
        return
    try:
        r = requests.post("http://127.0.0.1:8910/reload", timeout=5)
        if r.ok:
            print("Live ML backend (:8910) hot-reloaded:", r.json().get("word_model", {}).get("num_classes"), "words!")
    except Exception:
        pass


if __name__ == "__main__":
    main()
