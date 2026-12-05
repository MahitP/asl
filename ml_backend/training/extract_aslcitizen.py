#!/usr/bin/env python3
"""
ASL Citizen -> SignGCNTransformer training data (`(T, 67, 7)` holistic sequences).

Microsoft's ASL Citizen (about 84k crowdsourced videos, about 2.7k signs) is downloaded
manually from the Microsoft Download Center (ASL_Citizen.zip, 42.8 GB). Do NOT commit
the dataset to git; only the trained checkpoint belongs in the repo.

What this does
  1. Reads the official train/val/test CSV splits (signer-disjoint).
  2. Maps glosses onto the existing vocabulary (e.g. the WLASL-300 npz): a sign the app
     already knows is NOT added again; its ASL Citizen videos become extra training
     examples for the existing class. Only genuinely new words get new classes.
  3. Picks the `--new-words` new glosses with the most training videos.
  4. Runs MediaPipe Holistic in parallel using the exact same per-frame packing as
     `extract_phase2_wlasl.py` (`pack_holistic_67` + `HolisticFrameFeatureExtractor`),
     so features match the live app.
  5. Caches one small `.npy` per video, so the run can be stopped and resumed.
  6. Writes a single npz in the same format `train_phase2_wlasl.py --data` reads, including
     `<split>_signer` ids (ASL Citizen participants get ids from CITIZEN_SIGNER_OFFSET up, so
     they never collide with WLASL signer ids) for signer-held-out folds.

Usage (from the repo root, inside the ml_backend venv):
  python -m ml_backend.training.extract_aslcitizen \
      --root /path/to/ASL_Citizen \
      --base-npz ml_backend/data/phase2_wlasl300_signers.npz \
      --new-words 700

  # then train word_gcn_aslcitizen.pt (the live word_gcn_best.pt changes only with --install):
  python -m ml_backend.training.train_phase2_wlasl \
      --data ml_backend/data/phase2_aslcitizen.npz --name aslcitizen
  # and its unseen-signer accuracy (repeat for --fold 0..4):
  python -m ml_backend.training.train_phase2_wlasl \
      --data ml_backend/data/phase2_aslcitizen.npz --name aslcitizen --fold 0

ASL Citizen is research-only: never ship a model trained on it in a public or commercial build.

Use `--dry-run` first: it prints the word plan and video counts without running MediaPipe.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = BACKEND_DIR / "data" / "phase2_aslcitizen.npz"
DEFAULT_CACHE = BACKEND_DIR / "data" / "aslcitizen_cache"
MAX_READ_FRAMES = 180  # same cap as extract_phase2_wlasl.py
CITIZEN_SIGNER_OFFSET = 100_000

_HOLISTIC = None


# ----------------------------------------------------------------------------------
# Gloss handling
# ----------------------------------------------------------------------------------
def normalize_gloss(g: str) -> str:
    """Same convention as extract_phase2_wlasl.py: upper case, spaces -> '_'."""
    g = str(g).strip().upper()
    g = re.sub(r"[\s\-]+", "_", g)
    return g


def gloss_base(g: str) -> str:
    """Drop variant suffixes like BOOK1 / BOOK_2 / BOOK(2) so variants of a word match."""
    g = normalize_gloss(g)
    g = re.sub(r"[_(]?\d+\)?$", "", g)
    return g.strip("_") or g


# ----------------------------------------------------------------------------------
# Dataset discovery
# ----------------------------------------------------------------------------------
def ensure_extracted(root: Optional[str], zip_path: Optional[str]) -> Path:
    if root:
        r = Path(root)
        if not r.exists():
            raise FileNotFoundError(f"--root {r} does not exist")
        return r
    if not zip_path:
        raise SystemExit("Give --root (extracted folder) or --zip (ASL_Citizen.zip).")
    z = Path(zip_path)
    dest = z.with_suffix("")
    if not dest.exists():
        print(f"[unzip] Extracting {z} -> {dest} (needs about 45 GB free)...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
    return dest


def find_split_csvs(root: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for p in root.rglob("*.csv"):
        name = p.stem.lower()
        for split in ("train", "val", "test"):
            if name == split or name.endswith(split) or name.startswith(split):
                found.setdefault(split, p)
    if "train" not in found:
        raise FileNotFoundError(f"Could not find train/val/test CSVs under {root}")
    return found


def _pick_col(header: List[str], *keys: str) -> str:
    low = {h.lower().strip(): h for h in header}
    for k in keys:
        for lh, h in low.items():
            if k in lh:
                return h
    raise KeyError(f"None of {keys} in CSV columns {header}")


def read_split(csv_path: Path) -> List[Tuple[str, str, str]]:
    """Return (video_file, gloss, participant) rows."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        vcol = _pick_col(header, "video")
        gcol = _pick_col(header, "gloss")
        try:
            pcol = _pick_col(header, "participant", "signer", "user")
        except KeyError:
            pcol = None
        for r in reader:
            v, g = (r.get(vcol) or "").strip(), (r.get(gcol) or "").strip()
            if v and g:
                rows.append((v, g, (r.get(pcol) or "").strip() if pcol else ""))
    return rows


def index_videos(root: Path) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for ext in ("*.mp4", "*.MP4", "*.mov", "*.webm"):
        for p in root.rglob(ext):
            idx[p.name] = p
            idx.setdefault(p.stem, p)
    return idx


# ----------------------------------------------------------------------------------
# Vocabulary plan
# ----------------------------------------------------------------------------------
def build_plan(
    splits: Dict[str, List[Tuple[str, str, str]]],
    base_label2idx: Dict[str, int],
    new_words: int,
    min_train_videos: int,
    priority: List[str] = (),
) -> Tuple[Dict[str, int], Dict[str, int], Dict]:
    """
    Returns (label2idx, citizen_gloss -> class_idx, stats).
    Existing classes keep their indices; new words are appended.
    """
    label2idx = dict(base_label2idx)
    base_by_root = {gloss_base(k): v for k, v in base_label2idx.items()}

    train_counts = Counter(gloss_base(g) for _, g, _ in splits.get("train", []))
    raw_by_root: Dict[str, set] = defaultdict(set)
    for rows in splits.values():
        for _, g, _ in rows:
            raw_by_root[gloss_base(g)].add(g)

    mapping: Dict[str, int] = {}
    overlap = []
    for root_g in raw_by_root:
        if root_g in base_by_root:
            overlap.append(root_g)
            for raw in raw_by_root[root_g]:
                mapping[raw] = base_by_root[root_g]

    candidates = [
        (cnt, root_g)
        for root_g, cnt in train_counts.items()
        if root_g not in base_by_root and cnt >= min_train_videos
    ]
    # Words from --words-file first (in file order), then the most-recorded words.
    rank = {gloss_base(g): i for i, g in enumerate(priority)}
    candidates.sort(key=lambda t: (rank.get(t[1], len(rank)), -t[0], t[1]))
    chosen = [root_g for _, root_g in (candidates if new_words < 0 else candidates[:new_words])]
    for root_g in chosen:
        label2idx[root_g] = len(label2idx)
        for raw in raw_by_root[root_g]:
            mapping[raw] = label2idx[root_g]

    stats = {
        "existing_classes": len(base_label2idx),
        "existing_words_also_in_citizen": len(overlap),
        "new_words_added": len(chosen),
        "words_file_matched": sum(1 for c in chosen if c in rank),
        "words_file_missing": sorted(g for g in rank if g not in raw_by_root)[:50],
        "total_classes": len(label2idx),
        "citizen_words_total": len(raw_by_root),
        "new_word_train_videos_min": min((train_counts[c] for c in chosen), default=0),
        "new_word_train_videos_max": max((train_counts[c] for c in chosen), default=0),
    }
    return label2idx, mapping, stats


# ----------------------------------------------------------------------------------
# Extraction worker (mirrors extract_phase2_wlasl._extract_single_video)
# ----------------------------------------------------------------------------------
def _init_worker() -> None:
    global _HOLISTIC
    import cv2
    import mediapipe as mp

    cv2.setNumThreads(1)
    _HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )


def _extract(task: Tuple[str, str, int]) -> Tuple[str, str]:
    """Extract one video into its cache .npy. Returns (cache_path, status)."""
    import cv2

    from ml_backend.features.holistic_features import (
        HolisticFrameFeatureExtractor,
        pack_holistic_67,
    )

    video_path, cache_path, frame_step = task
    if os.path.exists(cache_path):
        return cache_path, "cached"
    fail_marker = cache_path + ".fail"
    if os.path.exists(fail_marker):
        return cache_path, "failed_before"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        Path(fail_marker).touch()
        return cache_path, "unreadable"

    frames_rgb = []
    f_idx = 0
    while len(frames_rgb) < MAX_READ_FRAMES:
        ok, bgr = cap.read()
        if not ok:
            break
        if f_idx % frame_step == 0:
            fh, fw = bgr.shape[:2]
            if max(fh, fw) > 384:
                sc = 384.0 / float(max(fh, fw))
                bgr = cv2.resize(bgr, (int(fw * sc), int(fh * sc)), interpolation=cv2.INTER_AREA)
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        f_idx += 1
    cap.release()

    if len(frames_rgb) < 5:
        Path(fail_marker).touch()
        return cache_path, "too_short"

    _HOLISTIC.process(np.zeros_like(frames_rgb[0]))  # reset tracking between videos
    feat_ext = HolisticFrameFeatureExtractor()
    feats, hands_seen = [], 0
    for rgb in frames_rgb:
        res = _HOLISTIC.process(rgb)
        pose_l = ([[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks.landmark]
                  if res.pose_landmarks else None)
        face_l = ([[lm.x, lm.y, lm.z, 1.0] for lm in res.face_landmarks.landmark]
                  if res.face_landmarks else None)
        lh_l = ([[lm.x, lm.y, lm.z, 1.0] for lm in res.left_hand_landmarks.landmark]
                if res.left_hand_landmarks else None)
        rh_l = ([[lm.x, lm.y, lm.z, 1.0] for lm in res.right_hand_landmarks.landmark]
                if res.right_hand_landmarks else None)
        if lh_l is not None or rh_l is not None:
            hands_seen += 1
        feats.append(feat_ext.process_packed(pack_holistic_67(pose_l, face_l, lh_l, rh_l)))

    if hands_seen < 2 or len(feats) < 5:
        Path(fail_marker).touch()
        return cache_path, "no_hands"

    tmp = cache_path + ".tmp.npy"
    np.save(tmp, np.stack(feats, axis=0).astype(np.float32))
    os.replace(tmp, cache_path)
    return cache_path, "ok"


# ----------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="Extracted ASL_Citizen folder")
    ap.add_argument("--zip", help="ASL_Citizen.zip (extracted next to it if --root not given)")
    ap.add_argument("--base-npz", default="", help="Existing vocabulary/data to keep, e.g. phase2_wlasl300.npz")
    ap.add_argument("--new-words", type=int, default=700, help="How many NEW words to add (-1 = every word)")
    ap.add_argument("--words-file", default="",
                    help="glosses to add first, one per line (# comments ok), e.g. a list your Deaf collaborator picked")
    ap.add_argument("--min-train-videos", type=int, default=10, help="Skip words with fewer training videos")
    ap.add_argument("--frame-step", type=int, default=2, help="Use every Nth frame (2 = about 2x faster)")
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dry-run", action="store_true", help="Only print the plan")
    args = ap.parse_args()

    root = ensure_extracted(args.root, args.zip)
    csvs = find_split_csvs(root)
    splits = {s: read_split(p) for s, p in csvs.items()}
    print("[splits] " + ", ".join(f"{s}: {len(r)} videos ({csvs[s].name})" for s, r in splits.items()))

    base = None
    base_l2i: Dict[str, int] = {}
    if args.base_npz:
        base = np.load(args.base_npz, allow_pickle=True)
        base_l2i = json.loads(str(base["label2idx_json"][0]))
        print(f"[base] {len(base_l2i)} existing words from {args.base_npz}")

    priority = []
    if args.words_file:
        lines = Path(args.words_file).read_text(encoding="utf-8").splitlines()
        priority = [l.split("#")[0].strip() for l in lines if l.split("#")[0].strip()]
    label2idx, mapping, stats = build_plan(splits, base_l2i, args.new_words, args.min_train_videos, priority)
    print("[plan] " + json.dumps(stats))

    vids = index_videos(root)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    jobs: List[Tuple[str, str, int, str, int, int]] = []  # (video, cache, step, split, class, signer)
    missing = 0
    participants = sorted({p for rows in splits.values() for _, _, p in rows})
    signer_id = {p: CITIZEN_SIGNER_OFFSET + i for i, p in enumerate(participants)}
    for split, rows in splits.items():
        for vfile, gloss, participant in rows:
            if gloss not in mapping:
                continue
            p = vids.get(Path(vfile).name) or vids.get(Path(vfile).stem)
            if p is None:
                missing += 1
                continue
            cp = str(cache / f"{p.stem}_s{args.frame_step}.npy")
            jobs.append((str(p), cp, args.frame_step, split, mapping[gloss], signer_id[participant]))
    todo = sum(1 for j in jobs if not os.path.exists(j[1]))
    print(f"[videos] {len(jobs)} selected | {len(jobs) - todo} already cached | {todo} to extract | {missing} missing files")

    if args.dry_run:
        print("[dry-run] stopping before extraction.")
        return

    try:
        from tqdm import tqdm
    except ImportError:  # progress bar is optional
        def tqdm(it, **_):
            return it

    status = Counter()
    if todo:
        import mediapipe as mp  # fail early with a clear message instead of a crashed pool

        if not hasattr(mp, "solutions"):
            raise SystemExit(
                f"mediapipe {mp.__version__} has no legacy `mp.solutions` API. "
                "Install the version from ml_backend/requirements.txt (pip install -r ml_backend/requirements.txt)."
            )
        print(f"[extract] {args.workers} parallel workers (Ctrl+C is safe; re-run to resume)")
        with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            for _, st in tqdm(ex.map(_extract, [(j[0], j[1], j[2]) for j in jobs], chunksize=8),
                              total=len(jobs), desc="ASL Citizen"):
                status[st] += 1
        print("[extract] " + json.dumps(dict(status)))

    out = {s: ([], [], []) for s in ("train", "val", "test")}  # X, y, signer
    if base is not None:
        for s in out:
            out[s][0].extend(list(base[f"{s}_X"]))
            out[s][1].extend(base[f"{s}_y"].tolist())
            sig = base[f"{s}_signer"] if f"{s}_signer" in base else np.full(len(base[f"{s}_y"]), -1)
            out[s][2].extend(sig.tolist())
    added = Counter()
    for vpath, cp, _, split, cls, signer in jobs:
        if os.path.exists(cp):
            s = split if split in out else "train"
            out[s][0].append(np.load(cp))
            out[s][1].append(cls)
            out[s][2].append(signer)
            added[split] += 1

    def obj(seqs):
        a = np.empty(len(seqs), dtype=object)
        for i, s in enumerate(seqs):
            a[i] = s
        return a

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        label2idx_json=np.array([json.dumps(label2idx)]),
        **{f"{s}_X": obj(out[s][0]) for s in out},
        **{f"{s}_y": np.array(out[s][1], dtype=np.int64) for s in out},
        **{f"{s}_signer": np.array(out[s][2], dtype=np.int64) for s in out},
    )
    print(f"\nSaved {args.out}\n  classes: {len(label2idx)} | ASL Citizen clips added: {dict(added)}")
    print("  " + " | ".join(f"{s}: {len(out[s][0])}" for s in out))


if __name__ == "__main__":
    sys.exit(main())
