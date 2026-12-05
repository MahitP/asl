#!/usr/bin/env python3
"""
Phase 2 trainer for `SignGCNTransformer` on WLASL (Apple Silicon MPS).

  --fold -1 (default): WLASL's official split (comparable to papers, but the same
                       signers appear in train and test).
  --fold i --folds 5:  signer-grouped cross-validation: test signers never appear in
                       training. This is the honest "works on new people" number.

Augmentation recipe (ideas from Sign2Text's published `config.json`):
  - Temporal speed scaling (`0.7x - 1.3x`), random temporal sub-cropping, idle padding
  - Shoulder-centered +/-15 deg rotation, spatial scaling, spatial jitter, frame drop
  - Temporal chunk masking, Mixup (`alpha=0.15`), Label Smoothing (`0.1`), EMA (`0.995`)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

from ml_backend.device import cpu_state_dict, select_device
from ml_backend.features.holistic_features import (
    CONF_THRESH,
    FEAT_DIM,
    SHOULDER_L,
    SHOULDER_R,
    preprocess_holistic_segment,
)
from ml_backend.models.sign_gcn_transformer import (
    SignGCNTransformer,
    classify_holistic_segment,
    load_word_checkpoint,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_NPZ = BACKEND_DIR / "data" / "phase2_wlasl300_signers.npz"
CKPT_DIR = BACKEND_DIR / "checkpoints"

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
def predict_top5(model: SignGCNTransformer, seqs: List[np.ndarray], device: torch.device) -> np.ndarray:
    """(N, 5) class indices, best first."""
    model.eval()
    out = []
    for seg in seqs:
        probs = classify_holistic_segment(model, seg, max_frames=MAX_FRAMES, device=device)
        out.append(probs.topk(min(5, probs.numel())).indices.numpy())
    return np.stack(out) if out else np.zeros((0, 5), dtype=np.int64)


def score(top5: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(y) == 0:
        return 0.0, 0.0
    return float((top5[:, 0] == y).mean()), float((top5 == y[:, None]).any(1).mean())


def model_config(num_classes: int) -> Dict:
    large = num_classes >= 200
    return {
        "graph_channels": [FEAT_DIM, 48, 48, 8],  # 64 tried on WLASL-100: no gain (val 71.5% vs 72.7%)
        "graph_reduction": 8,
        "d_model": 256 if large else 192,
        "n_heads": 8 if large else 6,
        "num_layers": 4 if large else 3,
        "dim_feedforward": 768 if large else 512,
        "max_frames": MAX_FRAMES,
    }


def train_model(train_X, train_y, num_classes, epochs, device, val=None, on_eval=None) -> SignGCNTransformer:
    """Trains and returns the EMA model. If `val=(X, y)` is given, `on_eval(epoch, model, top1, top5)`
    is called every 10 epochs so the caller can keep the best checkpoint; otherwise the final EMA is used."""
    cfg = model_config(num_classes)
    model = SignGCNTransformer(num_classes=num_classes, dropout=0.30, **cfg).to(device)
    ema_model = copy.deepcopy(model)
    ema_decay = 0.992
    loader = DataLoader(WLASLDataset(train_X, train_y, augment=True), batch_size=32, shuffle=True, drop_last=True)

    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    mean_c = np.mean(counts[counts > 0])
    cls_w = torch.from_numpy(np.where(counts > 0, mean_c / np.sqrt(np.maximum(counts, 1) * mean_c), 1.0).astype(np.float32))
    criterion = nn.CrossEntropyLoss(weight=cls_w.to(device), label_smoothing=0.10)
    base_lr, warmup = 8e-4, 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.06)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        if epoch <= warmup:
            lr = base_lr * epoch / warmup
        else:
            lr = 1e-5 + 0.5 * (base_lr - 1e-5) * (1.0 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        loss_sum, steps = 0.0, 0
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            if random.random() < 0.25:  # mixup
                lam = float(np.random.beta(0.15, 0.15))
                perm = torch.randperm(xb.size(0), device=device)
                logits = model(lam * xb + (1.0 - lam) * xb[perm], mb | mb[perm])
                loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb[perm])
            else:
                loss = criterion(model(xb, mb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for eb, b in zip(ema_model.buffers(), model.buffers()):
                    eb.copy_(b)
            loss_sum += float(loss.item())
            steps += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            msg = f"Epoch {epoch:03d}/{epochs} | lr={lr:.5f} | loss={loss_sum / max(steps, 1):.4f}"
            if val is not None:
                net = ema_model if epoch >= 25 else model
                t1, t5 = score(predict_top5(net, val[0], device), val[1])
                msg += f" | val top1={t1 * 100:.2f}% top5={t5 * 100:.2f}%"
                if on_eval:
                    on_eval(epoch, net, t1, t5)
            print(msg + f" | {time.time() - t0:.0f}s", flush=True)
    return ema_model


def report(top5: np.ndarray, y: np.ndarray, signers: np.ndarray, i2l: Dict[int, str]) -> Dict:
    t1, t5 = score(top5, y)
    per_signer = {
        int(s): round(float((top5[signers == s, 0] == y[signers == s]).mean()) * 100, 1)
        for s in np.unique(signers)
    }
    wrong = Counter((i2l[int(a)], i2l[int(b)]) for a, b in zip(y, top5[:, 0]) if a != b)
    return {
        "top1_pct": round(t1 * 100, 2),
        "top5_pct": round(t5 * 100, 2),
        "clips": int(len(y)),
        "signers": int(len(per_signer)),
        "per_signer_top1_pct": per_signer,
        "top_confusions": [f"{a} -> {b} x{n}" for (a, b), n in wrong.most_common(15)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_NPZ), help="phase2 npz bundle (from extract_phase2_wlasl.py)")
    parser.add_argument("--classes", type=int, default=0, help="keep only the first K glosses (WLASL-K); 0 = all")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--fold", type=int, default=-1,
                        help="-1 = WLASL's official split (comparable to papers). 0..folds-1 = hold out that "
                             "group of SIGNERS for testing (true unseen-signer accuracy)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--install", action="store_true", help="also copy the model to word_gcn_best.pt for the live server")
    parser.add_argument("--name", default="",
                        help="output name for other data, e.g. aslcitizen -> word_gcn_aslcitizen.pt (default: wlasl<K>)")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = select_device()

    bundle = np.load(args.data, allow_pickle=True)
    label2idx: Dict[str, int] = json.loads(str(bundle["label2idx_json"][0]))
    K = args.classes or len(label2idx)
    label2idx = {g: i for g, i in label2idx.items() if i < K}
    i2l = {i: g for g, i in label2idx.items()}

    def split(name):
        y = bundle[f"{name}_y"]
        keep = y < K
        X = [x for x, k in zip(bundle[f"{name}_X"], keep) if k]
        sig = bundle[f"{name}_signer"][keep] if f"{name}_signer" in bundle else np.full(keep.sum(), -1)
        return X, y[keep], sig

    (trX, trY, trS), (vaX, vaY, vaS), (teX, teY, teS) = split("train"), split("val"), split("test")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    name = args.name or f"wlasl{K}"

    if args.fold >= 0:
        X, Y, S = trX + vaX + teX, np.concatenate([trY, vaY, teY]), np.concatenate([trS, vaS, teS])
        if (S < 0).any():
            raise SystemExit("This bundle has no signer ids; re-run extract_phase2_wlasl.py")
        test_idx = list(GroupKFold(n_splits=args.folds).split(Y, Y, groups=S))[args.fold][1]
        is_test = np.zeros(len(Y), dtype=bool)
        is_test[test_idx] = True
        tr = np.where(~is_test)[0]
        print(f"WLASL-{K} signer fold {args.fold}/{args.folds}: train={len(tr)} clips / {len(np.unique(S[tr]))} signers, "
              f"test={len(test_idx)} clips / {len(np.unique(S[test_idx]))} unseen signers", flush=True)
        model = train_model([X[i] for i in tr], Y[tr], K, args.epochs, device)
        result = report(predict_top5(model, [X[i] for i in test_idx], device), Y[test_idx], S[test_idx], i2l)
        result.update({"num_classes": K, "fold": args.fold, "folds": args.folds, "epochs": args.epochs,
                       "classes_seen_in_train": int(len(np.unique(Y[tr]))),
                       "test_clips_of_unseen_class": int((~np.isin(Y[test_idx], Y[tr])).sum())})
        out = CKPT_DIR / "folds" / f"word_{name}_fold{args.fold}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(json.dumps({k: v for k, v in result.items() if k != "per_signer_top1_pct"}, indent=2))
        return

    print(f"WLASL-{K} official split: train={len(trX)}, val={len(vaX)}, test={len(teX)}", flush=True)
    out_ckpt = CKPT_DIR / f"word_gcn_{name}.pt"
    best = {"score": -1.0}

    def keep_best(epoch, net, t1, t5):  # checkpoint chosen on val only; test is touched once at the end
        if t1 + 0.15 * t5 >= best["score"]:
            best["score"] = t1 + 0.15 * t5
            torch.save({"config": model_config(K), "label2idx": label2idx, "ema_state": cpu_state_dict(net),
                        "best_val_top1": t1, "best_val_top5": t5}, out_ckpt)

    train_model(trX, trY, K, args.epochs, device, val=(vaX, vaY), on_eval=keep_best)
    model, _, _, _ = load_word_checkpoint(out_ckpt, device)
    va1, va5 = score(predict_top5(model, vaX, device), vaY)
    test = report(predict_top5(model, teX, device), teY, teS, i2l)
    metrics = {"num_classes": K, "split": "the data file's own train/val/test split" if args.name else "official WLASL (signers overlap between train and test)",
               "val_top1_pct": round(va1 * 100, 2), "val_top5_pct": round(va5 * 100, 2),
               "test_top1_pct": test["top1_pct"], "test_top5_pct": test["top5_pct"],
               "train_clips": len(trX), "val_clips": len(vaX), "test_clips": len(teX),
               "test_top_confusions": test["top_confusions"]}
    (CKPT_DIR / f"word_gcn_{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    if args.install:
        shutil.copy2(out_ckpt, CKPT_DIR / "word_gcn_best.pt")
        (CKPT_DIR / "word_gcn_metrics.json").write_text(json.dumps(metrics, indent=2))
        try:
            requests.post("http://127.0.0.1:8910/reload", timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    main()
