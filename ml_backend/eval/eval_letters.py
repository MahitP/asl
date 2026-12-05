"""
Score a letter checkpoint on every test set we have, and draw its confusion matrices.

  1. ASL-HG held-out participants (default P9, P10) from data/phase1_letters.npz
  2. "ASL Alphabet Test" (Kaggle danrasband/asl-alphabet-test, CC0): 30 photos per letter by
     people outside the training data, in data/raw/asl_alphabet_test/<LETTER>/
  3. Webcam recordings made with record_letters.py, in data/webcam_letters/*.npz (one per person)

Usage (from translate/):  PYTHONPATH=. ml_backend/.venv/bin/python -m ml_backend.eval.eval_letters [--ckpt PATH]
Writes ml_backend/eval/letters_eval[_TAG].json and ml_backend/eval/letters_confusion[_TAG].png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ml_backend.features.hand_features import extract_hand_frame_features, extract_hand_sequence_features
from ml_backend.models.letter_net import LoadedLetterModel, load_letter_checkpoint

BACKEND = Path(__file__).resolve().parents[1]
CC0_DIR = BACKEND / "data" / "raw" / "asl_alphabet_test"
CC0_CACHE = BACKEND / "data" / "cc0_letters_test.npz"
WEBCAM_DIR = BACKEND / "data" / "webcam_letters"
STATIC = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]


def predict_static(model: LoadedLetterModel, hands: np.ndarray) -> List[str]:
    """A still hand: one frame repeated across the window, as in training."""
    out = []
    for lm in hands:
        f = extract_hand_frame_features(lm, feature_version=model.feature_version)
        out.append(model.predict_sequence(np.repeat(f[None], model.window_size, axis=0))[0])
    return out


def cc0_landmarks() -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, int]]]:
    """Hand landmarks for the CC0 photos (A–Y static letters), cached after the first run."""
    if CC0_CACHE.exists():
        d = np.load(CC0_CACHE)
        return d["X"], d["y"], json.loads(str(d["found"]))
    if not CC0_DIR.exists():
        return None
    from ml_backend.training import extract_phase1_letters as ex  # same padding + canonicalization as training

    ex._init_worker()
    X, y, found = [], [], {}
    for letter in STATIC:
        files = sorted((CC0_DIR / letter).glob("*.jpg"))
        hits = [r for r in (ex._worker_extract_path((str(f), 0)) for f in files) if r is not None]
        found[letter] = f"{len(hits)}/{len(files)}"
        X += [h[0] for h in hits]
        y += [letter] * len(hits)
    np.savez_compressed(CC0_CACHE, X=np.stack(X), y=np.array(y), found=json.dumps(found))
    return np.stack(X), np.array(y), found


def score(true: List[str], pred: List[str]) -> Dict:
    t, p = np.array(true), np.array(pred)
    letters = t != "NOTHING"
    per = {l: round(100 * float((p[t == l] == l).mean()), 1) for l in sorted(set(true))}
    return {
        "n": int(len(t)),
        "letter_acc_pct": round(100 * float((p[letters] == t[letters]).mean()), 2) if letters.any() else None,
        "letters_called_nothing_pct": round(100 * float((p[letters] == "NOTHING").mean()), 2) if letters.any() else None,
        "per_label_pct": per,
    }


def confusion(true: List[str], pred: List[str], labels: List[str]) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for a, b in zip(true, pred):
        m[idx[a], idx[b]] += 1
    return m / np.maximum(m.sum(1, keepdims=True), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(BACKEND / "checkpoints" / "letter_net_best.pt"))
    ap.add_argument("--test-participants", default="P9,P10")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. v1")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    out_json, out_png = BACKEND / "eval" / f"letters_eval{sfx}.json", BACKEND / "eval" / f"letters_confusion{sfx}.png"
    model = load_letter_checkpoint(Path(args.ckpt))
    results, panels = {"checkpoint": args.ckpt, "temperature": model.temperature}, []

    d = np.load(BACKEND / "data" / "phase1_letters.npz", allow_pickle=True)
    labels = [str(x) for x in d["labels"]]
    pid = np.concatenate([d["static_train_pid"], d["static_test_pid"]])
    X = np.concatenate([d["static_train_X"], d["static_test_X"]])
    y = np.concatenate([d["static_train_y"], d["static_test_y"]])
    test = np.isin(pid, args.test_participants.split(","))
    true = [labels[i] for i in y[test]]
    pred = predict_static(model, X[test])
    results["asl_hg_" + args.test_participants.replace(",", "_")] = score(true, pred)
    panels.append((f"ASL-HG {args.test_participants} (unseen)", true, pred))

    cc0 = cc0_landmarks()
    if cc0 is not None:
        cX, cy, found = cc0
        pred = predict_static(model, cX)
        results["cc0_asl_alphabet_test"] = {**score(list(cy), pred), "hands_found_per_letter": found}
        panels.append(("CC0 ASL Alphabet Test", list(cy), pred))

    for f in sorted(WEBCAM_DIR.glob("*.npz")) if WEBCAM_DIR.exists() else []:
        r = np.load(f, allow_pickle=True)
        true, pred = [], []
        for clip, label, left, aspect in zip(r["clips"], r["labels"], r["left_hand"], r["aspect"]):
            if len(clip) == 0:
                continue
            seq = extract_hand_sequence_features(list(clip[-model.window_size:] if label not in ("J", "Z") else clip),
                                                 is_left_hand=bool(left), target_len=model.window_size,
                                                 aspect_ratio=float(aspect), feature_version=model.feature_version)
            true.append(str(label))
            pred.append(model.predict_sequence(seq)[0])
        results[f"webcam_{f.stem}"] = {**score(true, pred), "signer": str(r["signer_level"])}
        panels.append((f"Webcam {f.stem}", true, pred))

    out_json.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "per_label_pct"})
                      for k, v in results.items()}, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 7.2), squeeze=False)
    for ax, (title, t, p) in zip(axes[0], panels):
        shown = [l for l in dict.fromkeys(model.labels + sorted(set(t))) if l in set(t) | set(p)]  # v1 has no NOTHING
        im = ax.imshow(confusion(t, p, shown), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(shown)), shown, fontsize=7, rotation=90)
        ax.set_yticks(range(len(shown)), shown, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        acc = score(t, p)["letter_acc_pct"]
        ax.set_title(f"{title}\nletter accuracy {acc}%", fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, label="share of true label")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"wrote {out_json} and {out_png}")


if __name__ == "__main__":
    main()
