#!/usr/bin/env python3
"""Collect every metrics JSON into ml_backend/RESULTS.md (mean ± std across signer folds).

Run after training:  PYTHONPATH=. ml_backend/.venv/bin/python -m ml_backend.eval.summarize
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CKPT = Path(__file__).resolve().parents[1] / "checkpoints"
OUT = Path(__file__).resolve().parents[1] / "RESULTS.md"
EVAL = Path(__file__).resolve().parent
NOTES = EVAL / "results_notes.md"  # hand-written sections appended to RESULTS.md as is


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def mean_std(xs) -> str:
    return f"{np.mean(xs):.1f} ± {np.std(xs):.1f}" if xs else "not run"


def main() -> None:
    rows = ["| Model | Test set | Who is in the test set | Top-1 % | Top-5 % |", "|---|---|---|---|---|"]

    def letter_runs(folder: Path) -> list:
        # standard participant folds only (letters_P1_P2.json ...); experiments use other tags
        runs = [load(p) for p in sorted(folder.glob("letters_P*.json"))]
        live = folder / "letter_net_metrics.json" if folder.name != "folds" else CKPT / "letter_net_metrics.json"
        if live.exists() and "unseen_signers_acc_pct" in load(live):
            runs.append(load(live))
        return runs

    lf = letter_runs(CKPT / "folds")  # the current (live) letter model's folds
    versions = [("Letters v1 (Phase 0)", letter_runs(CKPT / "folds" / "v1"), "_v1")]
    if (CKPT / "folds" / "v2").exists():  # v3 trained: v2 was archived by run_letters_v3.sh
        versions += [("Letters v2 (Phase 1)", letter_runs(CKPT / "folds" / "v2"), "_v2"), ("Letters v3", lf, "")]
    else:
        versions += [("Letters v2", lf, "")]
    current = versions[-1][0]
    evals = {tag: EVAL / f"letters_eval{tag}.json" for _, _, tag in versions}
    for name, runs, tag in versions:
        if not runs:
            continue
        rows.append(
            f"| {name} | ASL-HG, {len(runs)} participant folds | 2 participants never seen in training, per fold "
            f"| {mean_std([m['unseen_signers_acc_pct'] for m in runs])} | — |"
        )
        if evals[tag].exists():
            for key, r in load(evals[tag]).items():
                if key.startswith(("cc0", "webcam")) and r.get("letter_acc_pct") is not None:
                    where = "CC0 ASL Alphabet Test (Kaggle), 24 static letters" if key.startswith("cc0") else f"webcam recording {key[7:]} ({r.get('signer')})"
                    rows.append(f"| {name} | {where} | people never seen in training | {r['letter_acc_pct']:.1f} | — |")

    for k in (100, 300):
        off = CKPT / f"word_gcn_wlasl{k}_metrics.json"
        if off.exists():
            m = load(off)
            if "split" in m:  # written by the rewritten trainer
                rows.append(
                    f"| Words WLASL-{k} | official WLASL test split | signers overlap with training (comparable to papers) "
                    f"| {m['test_top1_pct']:.1f} | {m['test_top5_pct']:.1f} |"
                )
        folds = [load(p) for p in sorted((CKPT / "folds").glob(f"word_wlasl{k}_fold*.json"))]
        if folds:
            rows.append(
                f"| Words WLASL-{k} | {len(folds)} signer folds | signers never seen in training "
                f"| {mean_std([f['top1_pct'] for f in folds])} | {mean_std([f['top5_pct'] for f in folds])} |"
            )

    # Letter experiments on the two ablation folds (test P3,P4 and P7,P8; calibration P10)
    exp_rows = []
    for tag, what, folder in (
        ("abl_full_P10", "Letters v2 recipe (baseline)", CKPT / "folds" / "ablation"),
        ("f2", "+ palm-frame features (PR #2)", CKPT / "folds"),
        ("saa", "+ all 1,000 SignAlphaSet images per letter", CKPT / "folds"),
        ("saa_f2", "+ both", CKPT / "folds"),
    ):
        pairs = ("P3_P4", "P7_P8")
        hg = [load(p)["unseen_signers_acc_pct"] for pr in pairs if (p := folder / f"letters_{tag}_{pr}.json").exists()]
        cc0 = [load(p)["cc0_asl_alphabet_test"]["letter_acc_pct"] for pr in pairs
               if (p := EVAL / f"letters_eval_{tag}_{pr}.json").exists()]
        if hg:
            exp_rows.append(f"| {what} | {mean_std(hg)} ({len(hg)} folds) | {mean_std(cc0)} |")

    notes = []
    for k in (100, 300):
        folds = [load(p) for p in sorted((CKPT / "folds").glob(f"word_wlasl{k}_fold*.json"))]
        if folds:
            per_signer = [v for f in folds for v in f["per_signer_top1_pct"].values()]
            unseen_cls = sum(f["test_clips_of_unseen_class"] for f in folds)
            notes.append(
                f"- WLASL-{k} folds: per-signer top-1 ranges {min(per_signer):.0f}–{max(per_signer):.0f}% "
                f"across {len(per_signer)} signers; {unseen_cls} test clips were of a word with no training clip in that fold."
            )
            notes.append(f"- WLASL-{k} most common confusions (fold 0): " + "; ".join(folds[0]["top_confusions"][:8]))
    if lf:
        worst = sorted(
            ((l, v) for m in lf for l, v in m["unseen_signers_per_letter_pct"].items()), key=lambda t: t[1]
        )[:6]
        notes.append(f"- {current}, weakest letter/fold results: " + ", ".join(f"{l} {v:.0f}%" for l, v in worst))
    v2 = [m for m in lf if "temperature" in m]
    if v2:
        notes.append(
            f"- {current}: unseen letters read as NOTHING {mean_std([m['unseen_letters_called_nothing_pct'] for m in v2])}%; "
            f"NOTHING (digits 3/4/5/7/8) recognised {mean_std([m['unseen_nothing_recall_pct'] for m in v2])}%; "
            f"motion holdout J {mean_std([m['motion_holdout_per_letter_pct']['J'] for m in v2])}%, "
            f"Z {mean_std([m['motion_holdout_per_letter_pct']['Z'] for m in v2])}% (same signers as training)."
        )
        notes.append(
            f"- {current} calibration error on unseen signers: "
            f"{mean_std([m['unseen_calibration_error_pct']['before'] for m in v2])}% before temperature scaling, "
            f"{mean_std([m['unseen_calibration_error_pct']['after'] for m in v2])}% after."
        )

    OUT.write_text(
        "# Results\n\n"
        "Generated by `ml_backend/eval/summarize.py`. Accuracy on people the model never saw is the number that "
        "matters for a real user; the official WLASL split lets you compare with papers.\n\n"
        + "\n".join(rows)
        + "\n\n"
        + "\n".join(notes)
        + "\n"
        + ("\n## Letter experiments\n\nSame two participant folds for every row (test P3,P4 and P7,P8; calibration P10), "
           "so rows compare with each other, not with the 5-fold numbers above.\n\n"
           "| Letter model | ASL-HG unseen participants, top-1 % | CC0 photos, top-1 % |\n|---|---|---|\n"
           + "\n".join(exp_rows) + "\n" if exp_rows else "")
        + (NOTES.read_text() if NOTES.exists() else "")
    )
    print(OUT.read_text())


if __name__ == "__main__":
    main()
