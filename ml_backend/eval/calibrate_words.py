#!/usr/bin/env python3
"""
Fit a softmax temperature for a word checkpoint on its validation split, so the live
thresholds (the server's accept/"I don't know this sign" rule) read as real probabilities.

  python -m ml_backend.eval.calibrate_words --ckpt ml_backend/checkpoints/word_gcn_best.pt --write

Fits on `val` only; reports calibration error and the unknown-sign rule on `test`.
The data file must be the one the checkpoint was trained on (same label order).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from ml_backend.device import select_device
from ml_backend.models.sign_gcn_transformer import load_word_checkpoint, segment_window_logits

BACKEND = Path(__file__).resolve().parents[1]


def window_logits(model, seqs, max_frames: int, device) -> List[np.ndarray]:
    return [segment_window_logits(model, s, max_frames, device).numpy() for s in seqs]


def probs_at(logits: List[np.ndarray], t: float) -> np.ndarray:
    """(N, C) clip probabilities: softmax per window at temperature t, averaged over windows."""
    out = []
    for lg in logits:
        z = lg / t
        z = np.exp(z - z.max(1, keepdims=True))
        out.append((z / z.sum(1, keepdims=True)).mean(0))
    return np.stack(out)


def fit_temperature(logits: List[np.ndarray], y: np.ndarray) -> float:
    """Temperature with the lowest negative log-likelihood (Guo et al., 2017)."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(6.0), 160))
    nll = [-np.log(probs_at(logits, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return round(float(grid[int(np.argmin(nll))]), 4)


def ece_pct(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return round(float(e) * 100, 2)


def unknown_rule(p: np.ndarray, y: np.ndarray, threshold: float, max_conf: float, min_margin: float) -> Dict:
    """The server's rule: accept when top >= threshold and not (top < max_conf and top - second < min_margin)."""
    s = np.sort(p, 1)
    top, second = s[:, -1], s[:, -2]
    accept = (top >= threshold) & ~((top < max_conf) & (top - second < min_margin))
    right = p.argmax(1) == y
    return {
        "accepted_pct": round(float(accept.mean()) * 100, 1),
        "accepted_correct_pct": round(float(right[accept].mean()) * 100, 1) if accept.any() else None,
        "rejected_correct_pct": round(float(right[~accept].mean()) * 100, 1) if (~accept).any() else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(BACKEND / "checkpoints" / "word_gcn_best.pt"))
    ap.add_argument("--data", default=str(BACKEND / "data" / "phase2_wlasl300_signers.npz"))
    ap.add_argument("--write", action="store_true", help="store the fitted temperature in the checkpoint config")
    args = ap.parse_args()

    device = select_device()
    model, l2i, _, cfg = load_word_checkpoint(Path(args.ckpt), device)
    K, mf = len(l2i), int(cfg.get("max_frames", 64))
    d = np.load(args.data, allow_pickle=True)
    data_l2i = json.loads(str(d["label2idx_json"][0]))
    if any(data_l2i.get(k) != v for k, v in l2i.items()):
        raise SystemExit("data file labels do not match the checkpoint")

    def split(name):
        y = d[f"{name}_y"]
        keep = y < K
        return [x for x, k in zip(d[f"{name}_X"], keep) if k], y[keep]

    (vaX, vaY), (teX, teY) = split("val"), split("test")
    va_lg, te_lg = window_logits(model, vaX, mf, device), window_logits(model, teX, mf, device)
    t = fit_temperature(va_lg, vaY)
    p1, pt = probs_at(te_lg, 1.0), probs_at(te_lg, t)
    report = {
        "checkpoint": args.ckpt, "classes": K, "temperature": t, "val_clips": len(vaY), "test_clips": len(teY),
        "test_top1_pct": round(float((pt.argmax(1) == teY).mean()) * 100, 2),
        "test_calibration_error_pct": {"before": ece_pct(p1, teY), "after": ece_pct(pt, teY)},
        "unknown_rule_on_test": {},
    }
    for label, p in (("uncalibrated", p1), ("calibrated", pt)):
        report["unknown_rule_on_test"][label] = {
            f"threshold_{th}": unknown_rule(p, teY, th, 0.45, 0.10) for th in (0.10, 0.15, 0.20, 0.25, 0.35, 0.50)
        }
    print(json.dumps(report, indent=2))

    if args.write:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ck["config"]["temperature"] = t
        torch.save(ck, args.ckpt)
        print(f"temperature {t} written to {args.ckpt}")


if __name__ == "__main__":
    main()
