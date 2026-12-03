#!/usr/bin/env python3
"""
Phase 1 Dataset Downloader & Multi-Process MediaPipe Hand Landmark Extractor.

Combines all three Phase 1 datasets cleanly:
  1. Hugging Face `juanjodurillo/asl-hg`:
     - Strict participant split (`P1–P8` train, `P9–P10` unseen-signer holdout test!)
     - Filters to the 24 static letters (`A–I`, `K–Y`), dropping digits `0–9` (handshape
       clashes `0/O`, `2/V`, `6/W`, `1/D`) and static mid-air snapshots of `J`/`Z`.
  2. Kaggle `grassknoted/asl-alphabet`:
     - Stratified sample of static `A–I`, `K–Y` + `SPACE` + `DELETE` (dropping `NOTHING`
       since empty frames are handled natively by MediaPipe no-hand detection).
  3. Mendeley `SignAlphaSet` (`8fmvr9m98w` v3 — `ASL_dynamic.zip` + `SignAlphaSet.zip`):
     - Real dynamic motion video sequences for **`J`** and **`Z`** (plus dynamic `A–Y`
       clips) so `TemporalLetterNet` learns true 16-frame trajectories for `J` and `Z`,
       plus stratified static `A–Y` samples!

Applies 20% edge border padding before MediaPipe Hands on cropped images to prevent
border fingertip clipping, and stores aspect-ratio-corrected `(21, 3)` landmarks and
`(16, 84)` sequence features in `translate/ml_backend/data/phase1_letters.npz`.
"""

from __future__ import annotations

import concurrent.futures as cf
import io
import os
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import kagglehub
import numpy as np
import requests
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from ml_backend.features.hand_features import (
    TOTAL_HAND_DIM,
    canonicalize_hand_landmarks,
    extract_hand_sequence_features,
    extract_static_hand_features,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw"
OUT_NPZ = BACKEND_DIR / "data" / "phase1_letters.npz"

STATIC_LETTERS_24 = [
    c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ("J", "Z")
]
ALL_28_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "DELETE"]
LABEL_TO_IDX: Dict[str, int] = {lbl: i for i, lbl in enumerate(ALL_28_LABELS)}

# Worker-local MediaPipe Hands instance
_MP_HANDS = None


def _init_worker() -> None:
    global _MP_HANDS
    import mediapipe as mp

    cv2.setNumThreads(1)
    _MP_HANDS = mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.35,
    )


def _detect_padded_rgb(rgb: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """Pad tight hand crops by 20% around all 4 edges and run MediaPipe Hands."""
    global _MP_HANDS
    h, w = rgb.shape[:2]
    pad_y = int(round(h * 0.20))
    pad_x = int(round(w * 0.20))
    padded = cv2.copyMakeBorder(
        rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
    )
    ph, pw = padded.shape[:2]
    aspect = float(pw) / max(float(ph), 1.0)

    res = _MP_HANDS.process(padded)
    if not res.multi_hand_landmarks:
        # Second attempt with higher contrast / unpadded if needed
        res = _MP_HANDS.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        aspect = float(w) / max(float(h), 1.0)

    hlm = res.multi_hand_landmarks[0]
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hlm.landmark], dtype=np.float32)
    canon = canonicalize_hand_landmarks(pts, is_left_hand=False, aspect_ratio=aspect)
    return canon, 1.0


def _worker_extract_bytes(task: Tuple[bytes, int]) -> Optional[Tuple[np.ndarray, int]]:
    img_bytes, label_idx = task
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = _detect_padded_rgb(rgb)
    if out is None:
        return None
    canon_lm, _ = out
    return canon_lm, label_idx


def _worker_extract_path(task: Tuple[str, int]) -> Optional[Tuple[np.ndarray, int]]:
    path_str, label_idx = task
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = _detect_padded_rgb(rgb)
    if out is None:
        return None
    canon_lm, _ = out
    return canon_lm, label_idx


def download_file_stream(url: str, dest: Path, desc: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[Cache Hit] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=desc
        ) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    tmp.replace(dest)
    return dest


def step1_extract_hf_asl_hg(
    executor: cf.ProcessPoolExecutor,
    max_train_per_class: int = 450,
) -> Tuple[List[Tuple[np.ndarray, int]], List[Tuple[np.ndarray, int]]]:
    print("\n=== [1/3] Loading Hugging Face `juanjodurillo/asl-hg` ===")
    ds = load_dataset("juanjodurillo/asl-hg")
    label_feat = ds["train"].features["label"]
    label_names = getattr(label_feat, "names", None)

    def _gather_tasks(split_name: str, per_class_cap: Optional[int]) -> List[Tuple[bytes, int]]:
        split = ds[split_name]
        buckets: Dict[str, List[bytes]] = {c: [] for c in STATIC_LETTERS_24}
        for row in tqdm(split, desc=f"Scanning asl-hg/{split_name}"):
            raw_lbl = row["label"]
            lbl_str = (
                str(label_names[raw_lbl]).strip().upper()
                if (label_names is not None and isinstance(raw_lbl, int))
                else str(raw_lbl).strip().upper()
            )
            if lbl_str not in buckets:
                continue
            img_obj = row["image"]
            if isinstance(img_obj, Image.Image):
                buf = io.BytesIO()
                img_obj.save(buf, format="JPEG", quality=92)
                b = buf.getvalue()
            elif isinstance(img_obj, dict) and img_obj.get("bytes"):
                b = img_obj["bytes"]
            else:
                continue
            buckets[lbl_str].append(b)

        rng = random.Random(42)
        tasks: List[Tuple[bytes, int]] = []
        for lbl_str, items in buckets.items():
            if per_class_cap and len(items) > per_class_cap:
                items = rng.sample(items, per_class_cap)
            idx = LABEL_TO_IDX[lbl_str]
            for b in items:
                tasks.append((b, idx))
        return tasks

    train_tasks = _gather_tasks("train", max_train_per_class)
    test_tasks = _gather_tasks("test", None)  # Keep 100% of unseen P9-P10 static letters!

    train_lms: List[Tuple[np.ndarray, int]] = []
    for res in tqdm(
        executor.map(_worker_extract_bytes, train_tasks, chunksize=32),
        total=len(train_tasks),
        desc="MediaPipe asl-hg train (P1-P8)",
    ):
        if res is not None:
            train_lms.append(res)

    test_lms: List[Tuple[np.ndarray, int]] = []
    for res in tqdm(
        executor.map(_worker_extract_bytes, test_tasks, chunksize=32),
        total=len(test_tasks),
        desc="MediaPipe asl-hg unseen test (P9-P10)",
    ):
        if res is not None:
            test_lms.append(res)

    print(
        f"[asl-hg] Extracted {len(train_lms)}/{len(train_tasks)} train, "
        f"{len(test_lms)}/{len(test_tasks)} unseen-signer test landmarks."
    )
    return train_lms, test_lms


def step2_extract_kaggle_grassknoted(
    executor: cf.ProcessPoolExecutor,
    per_letter_cap: int = 300,
    per_cmd_cap: int = 900,
) -> Tuple[List[Tuple[np.ndarray, int]], List[Tuple[np.ndarray, int]]]:
    print("\n=== [2/3] Downloading & Extracting Kaggle `grassknoted/asl-alphabet` ===")
    ds_root = Path(kagglehub.dataset_download("grassknoted/asl-alphabet"))
    print(f"[grassknoted] Path: {ds_root}")

    # Find directory containing 'A', 'B', ..., 'SPACE' or 'space'
    train_root = None
    for p in [ds_root] + list(ds_root.rglob("*")):
        if p.is_dir() and (p / "A").is_dir() and (p / "B").is_dir():
            train_root = p
            break
    if train_root is None:
        raise RuntimeError(f"Could not locate A-Z folders inside {ds_root}")

    rng = random.Random(42)
    train_tasks: List[Tuple[str, int]] = []
    val_tasks: List[Tuple[str, int]] = []

    for sub in sorted(train_root.iterdir()):
        if not sub.is_dir():
            continue
        lbl = sub.name.strip().upper()
        if lbl in ("NOTHING", "J", "Z"):
            continue
        if lbl == "DEL":
            lbl = "DELETE"
        if lbl not in LABEL_TO_IDX:
            continue

        files = sorted(
            [str(f) for f in sub.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        )
        if not files:
            continue

        cap = per_cmd_cap if lbl in ("SPACE", "DELETE") else per_letter_cap
        # Evenly stride across the 3,000 sequential video frames so we sample diverse poses
        if len(files) > cap:
            step_idx = np.linspace(0, len(files) - 1, cap).astype(int)
            sampled = [files[i] for i in step_idx]
        else:
            sampled = files

        idx = LABEL_TO_IDX[lbl]
        # Reserve last 15% of SPACE and DELETE for command test evaluation
        if lbl in ("SPACE", "DELETE"):
            cut = int(len(sampled) * 0.85)
            for fp in sampled[:cut]:
                train_tasks.append((fp, idx))
            for fp in sampled[cut:]:
                val_tasks.append((fp, idx))
        else:
            rng.shuffle(sampled)
            for fp in sampled:
                train_tasks.append((fp, idx))

    out_train: List[Tuple[np.ndarray, int]] = []
    for res in tqdm(
        executor.map(_worker_extract_path, train_tasks, chunksize=32),
        total=len(train_tasks),
        desc="MediaPipe grassknoted train",
    ):
        if res is not None:
            out_train.append(res)

    out_val: List[Tuple[np.ndarray, int]] = []
    for res in tqdm(
        executor.map(_worker_extract_path, val_tasks, chunksize=32),
        total=len(val_tasks),
        desc="MediaPipe grassknoted SPACE/DELETE val",
    ):
        if res is not None:
            out_val.append(res)

    print(
        f"[grassknoted] Extracted {len(out_train)}/{len(train_tasks)} train, "
        f"{len(out_val)}/{len(val_tasks)} SPACE/DELETE holdout landmarks."
    )
    return out_train, out_val


def _extract_video_hand_trajectories(
    video_path: Path,
) -> List[np.ndarray]:
    """Extract canonicalized (21, 3) hand landmark sequence from a dynamic letter video."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    frames_rgb = []
    while len(frames_rgb) < 300:
        ok, bgr = cap.read()
        if not ok:
            break
        fh, fw = bgr.shape[:2]
        if max(fh, fw) > 480:
            sc = 480.0 / float(max(fh, fw))
            bgr = cv2.resize(bgr, (int(fw * sc), int(fh * sc)), interpolation=cv2.INTER_AREA)
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        return []

    h, w = frames_rgb[0].shape[:2]
    aspect = float(w) / max(float(h), 1.0)

    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    seq: List[np.ndarray] = []
    for rgb in frames_rgb:
        res = mp_hands.process(rgb)
        if res.multi_hand_landmarks:
            hlm = res.multi_hand_landmarks[0]
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hlm.landmark], dtype=np.float32)
            seq.append(
                canonicalize_hand_landmarks(pts, is_left_hand=False, aspect_ratio=aspect)
            )
    mp_hands.close()
    return seq


def _extract_image_sequence_folder(
    img_files: List[Path],
) -> List[np.ndarray]:
    """Handle frame-by-frame `.jpg` sequences in SignAlphaSet dynamic folders."""
    import mediapipe as mp

    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    seq: List[np.ndarray] = []
    for fp in img_files[:240]:
        bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        aspect = float(w) / max(float(h), 1.0)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = mp_hands.process(rgb)
        if res.multi_hand_landmarks:
            hlm = res.multi_hand_landmarks[0]
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hlm.landmark], dtype=np.float32)
            seq.append(
                canonicalize_hand_landmarks(pts, is_left_hand=False, aspect_ratio=aspect)
            )
    mp_hands.close()
    return seq


def step3_extract_mendeley_sign_alpha_set(
    executor: cf.ProcessPoolExecutor,
    static_per_letter_cap: int = 200,
) -> Tuple[
    List[Tuple[np.ndarray, int]],
    List[Tuple[List[np.ndarray], int]],
    List[Tuple[List[np.ndarray], int]],
]:
    print("\n=== [3/3] Downloading & Extracting Mendeley `SignAlphaSet` (8fmvr9m98w v3) ===")
    meta = requests.get(
        "https://data.mendeley.com/public-api/datasets/8fmvr9m98w", timeout=20
    ).json()
    file_urls = {
        f["filename"]: f["content_details"]["download_url"]
        for f in meta.get("files", [])
        if f.get("content_details", {}).get("download_url")
    }

    mendeley_dir = RAW_DIR / "mendeley_signalphaset"
    mendeley_dir.mkdir(parents=True, exist_ok=True)

    # 3A. Download & extract static SignAlphaSet.zip (445 MB)
    static_lms: List[Tuple[np.ndarray, int]] = []
    if "SignAlphaSet.zip" in file_urls:
        static_zip = download_file_stream(
            file_urls["SignAlphaSet.zip"],
            mendeley_dir / "SignAlphaSet.zip",
            "SignAlphaSet.zip (static)",
        )
        static_extract = mendeley_dir / "static_extracted"
        if not static_extract.exists():
            print("Extracting SignAlphaSet.zip...")
            with zipfile.ZipFile(static_zip, "r") as zf:
                zf.extractall(static_extract)

        rng = random.Random(42)
        tasks: List[Tuple[str, int]] = []
        for folder in sorted(static_extract.rglob("*")):
            if not folder.is_dir():
                continue
            lbl = folder.name.strip().upper()
            if lbl in STATIC_LETTERS_24:
                imgs = [
                    str(p)
                    for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
                ]
                if imgs:
                    sampled = (
                        rng.sample(imgs, static_per_letter_cap)
                        if len(imgs) > static_per_letter_cap
                        else imgs
                    )
                    for fp in sampled:
                        tasks.append((fp, LABEL_TO_IDX[lbl]))

        for res in tqdm(
            executor.map(_worker_extract_path, tasks, chunksize=32),
            total=len(tasks),
            desc="MediaPipe SignAlphaSet static",
        ):
            if res is not None:
                static_lms.append(res)
        print(f"[SignAlphaSet Static] Extracted {len(static_lms)}/{len(tasks)} landmarks.")

    # 3B. Download & extract ASL_dynamic.zip (1.24 GB — dynamic J, Z, and A-Y videos!)
    dyn_train_seqs: List[Tuple[List[np.ndarray], int]] = []
    dyn_val_seqs: List[Tuple[List[np.ndarray], int]] = []
    if "ASL_dynamic.zip" in file_urls:
        dyn_zip = download_file_stream(
            file_urls["ASL_dynamic.zip"],
            mendeley_dir / "ASL_dynamic.zip",
            "ASL_dynamic.zip (dynamic videos)",
        )
        dyn_extract = mendeley_dir / "dynamic_extracted"
        if not dyn_extract.exists():
            print("Extracting ASL_dynamic.zip...")
            with zipfile.ZipFile(dyn_zip, "r") as zf:
                zf.extractall(dyn_extract)

        # Discover video files (.mp4, .mov, .avi) OR frame-sequence folders labeled A-Z
        by_letter: Dict[str, List[List[np.ndarray]]] = {c: [] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}

        video_files = sorted(
            [
                p
                for p in dyn_extract.rglob("*")
                if p.is_file()
                and p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm")
                and not p.name.startswith("._")
            ]
        )
        print(f"[SignAlphaSet Dynamic] Found {len(video_files)} video files.")

        for vp in tqdm(video_files, desc="Extracting dynamic letter videos"):
            # Parent folder or filename prefix indicates label
            cand = vp.parent.name.strip().upper()
            if cand not in by_letter:
                stem_tok = vp.stem.split("_")[0].split("-")[0].strip().upper()
                cand = stem_tok if stem_tok in by_letter else ""
            if cand not in by_letter:
                continue
            seq = _extract_video_hand_trajectories(vp)
            if len(seq) >= 5:
                by_letter[cand].append(seq)

        # Also check if any letter folders store frame-by-frame .jpg sequences instead of .mp4
        for d in sorted(dyn_extract.rglob("*")):
            if not d.is_dir() or d.name.startswith("._"):
                continue
            parent_lbl = d.parent.name.strip().upper()
            self_lbl = d.name.strip().upper()
            lbl = self_lbl if self_lbl in by_letter else (parent_lbl if parent_lbl in by_letter else "")
            if not lbl:
                continue
            jpgs = sorted(
                [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
            )
            if len(jpgs) >= 6 and len(by_letter[lbl]) < 30:
                seq = _extract_image_sequence_folder(jpgs)
                if len(seq) >= 5:
                    by_letter[lbl].append(seq)

        for lbl, seq_list in sorted(by_letter.items()):
            if not seq_list:
                continue
            idx = LABEL_TO_IDX[lbl]
            # Hold out 20% (at least 2 clips when >=6 available) for dynamic validation!
            n_val = max(2, int(round(len(seq_list) * 0.2))) if len(seq_list) >= 6 else max(1, len(seq_list) // 5)
            for s in seq_list[:-n_val] if n_val > 0 and len(seq_list) > n_val else seq_list:
                dyn_train_seqs.append((s, idx))
            if n_val > 0 and len(seq_list) > n_val:
                for s in seq_list[-n_val:]:
                    dyn_val_seqs.append((s, idx))

        j_cnt = sum(1 for _, i in dyn_train_seqs + dyn_val_seqs if ALL_28_LABELS[i] == "J")
        z_cnt = sum(1 for _, i in dyn_train_seqs + dyn_val_seqs if ALL_28_LABELS[i] == "Z")
        print(
            f"[SignAlphaSet Dynamic] Extracted {len(dyn_train_seqs)} train clips, "
            f"{len(dyn_val_seqs)} val clips (J={j_cnt}, Z={z_cnt})."
        )

    return static_lms, dyn_train_seqs, dyn_val_seqs


def main() -> None:
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    num_workers = min(6, max(2, (os.cpu_count() or 4) - 2))
    print(f"Starting Phase 1 extraction with {num_workers} MediaPipe worker processes...")

    with cf.ProcessPoolExecutor(max_workers=num_workers, initializer=_init_worker) as ex:
        hf_train, hf_test = step1_extract_hf_asl_hg(ex, max_train_per_class=450)
        gk_train, gk_val = step2_extract_kaggle_grassknoted(
            ex, per_letter_cap=300, per_cmd_cap=900
        )
        mn_static, mn_dyn_train, mn_dyn_val = step3_extract_mendeley_sign_alpha_set(
            ex, static_per_letter_cap=200
        )

    # Pack static landmarks (N, 21, 3) + labels (N,)
    all_static_train = hf_train + gk_train + mn_static
    static_train_X = np.stack([x for x, _ in all_static_train], axis=0).astype(np.float32)
    static_train_y = np.array([y for _, y in all_static_train], dtype=np.int64)

    all_static_test = hf_test + gk_val
    static_test_X = np.stack([x for x, _ in all_static_test], axis=0).astype(np.float32)
    static_test_y = np.array([y for _, y in all_static_test], dtype=np.int64)

    # Store variable-length dynamic landmark trajectories as object array of (T_i, 21, 3)
    # so the trainer can apply online temporal cropping, speed jitter, & 3D rotation!
    dyn_train_X = np.empty(len(mn_dyn_train), dtype=object)
    for i, (s, _) in enumerate(mn_dyn_train):
        dyn_train_X[i] = np.stack(s, axis=0).astype(np.float32)
    dyn_train_y = np.array([y for _, y in mn_dyn_train], dtype=np.int64)

    dyn_val_X = np.empty(len(mn_dyn_val), dtype=object)
    for i, (s, _) in enumerate(mn_dyn_val):
        dyn_val_X[i] = np.stack(s, axis=0).astype(np.float32)
    dyn_val_y = np.array([y for _, y in mn_dyn_val], dtype=np.int64)

    np.savez_compressed(
        OUT_NPZ,
        labels=np.array(ALL_28_LABELS),
        static_train_X=static_train_X,
        static_train_y=static_train_y,
        static_test_X=static_test_X,
        static_test_y=static_test_y,
        hf_unseen_count=np.array([len(hf_test)], dtype=np.int64),
        dyn_train_X=dyn_train_X,
        dyn_train_y=dyn_train_y,
        dyn_val_X=dyn_val_X,
        dyn_val_y=dyn_val_y,
    )
    print(f"\nSaved Phase 1 dataset bundle -> {OUT_NPZ}")
    print(f"  Static Train: {static_train_X.shape}, Unseen/Holdout Test: {static_test_X.shape}")
    print(f"  Dynamic Train Sequences: {len(dyn_train_X)}, Dynamic Val Sequences: {len(dyn_val_X)}")


if __name__ == "__main__":
    main()
