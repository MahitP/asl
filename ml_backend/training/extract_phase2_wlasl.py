#!/usr/bin/env python3
"""
Phase 2 Dataset Downloader & Multi-Process MediaPipe Holistic Extractor (`WLASL-100`).

Downloads `risangbaskoro/wlasl-processed` via `kagglehub`, selects the official
`WLASL-100` vocabulary (`WLASL_v0.3.json[:100]`, configurable via `--num-classes`),
and runs parallel `mediapipe.solutions.holistic` extraction to build `(T, 67, 7)`
skeletal feature sequences matching `SignGCNTransformer` and live browser Holistic!
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import kagglehub
import numpy as np
from tqdm import tqdm

from ml_backend.features.holistic_features import (
    HolisticFrameFeatureExtractor,
    pack_holistic_67,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
OUT_NPZ = BACKEND_DIR / "data" / "phase2_wlasl100.npz"

_HOLISTIC = None


def _init_holistic_worker() -> None:
    global _HOLISTIC
    import mediapipe as mp

    cv2.setNumThreads(1)
    _HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )


def _extract_single_video(
    task: Tuple[str, int, str, int, int, str, int]
) -> Optional[Tuple[np.ndarray, int, str, str, int]]:
    global _HOLISTIC
    video_path, class_idx, split_name, frame_start, frame_end, video_id, signer_id = task
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    start_0 = max(0, frame_start - 1) if frame_start and frame_start > 1 else 0
    end_0 = frame_end if (frame_end and frame_end > 0) else 999999

    frames_rgb = []
    f_idx = 0
    while len(frames_rgb) < 180:
        ok, bgr = cap.read()
        if not ok:
            break
        if start_0 <= f_idx <= end_0:
            fh, fw = bgr.shape[:2]
            if max(fh, fw) > 384:
                sc = 384.0 / float(max(fh, fw))
                bgr = cv2.resize(
                    bgr, (int(fw * sc), int(fh * sc)), interpolation=cv2.INTER_AREA
                )
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        f_idx += 1
    cap.release()

    if len(frames_rgb) < 5:
        return None

    # Reset MediaPipe Holistic temporal state across distinct videos by feeding a blank frame
    blank = np.zeros_like(frames_rgb[0])
    _HOLISTIC.process(blank)

    feat_ext = HolisticFrameFeatureExtractor()
    feats: List[np.ndarray] = []
    hands_seen = 0

    for rgb in frames_rgb:
        res = _HOLISTIC.process(rgb)
        pose_l = (
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks.landmark]
            if res.pose_landmarks
            else None
        )
        face_l = (
            [[lm.x, lm.y, lm.z, 1.0] for lm in res.face_landmarks.landmark]
            if res.face_landmarks
            else None
        )
        lh_l = (
            [[lm.x, lm.y, lm.z, 1.0] for lm in res.left_hand_landmarks.landmark]
            if res.left_hand_landmarks
            else None
        )
        rh_l = (
            [[lm.x, lm.y, lm.z, 1.0] for lm in res.right_hand_landmarks.landmark]
            if res.right_hand_landmarks
            else None
        )
        if lh_l is not None or rh_l is not None:
            hands_seen += 1
        packed = pack_holistic_67(pose_l, face_l, lh_l, rh_l)
        feats.append(feat_ext.process_packed(packed))

    # Discard corrupted clips where neither hand is ever detected
    if hands_seen < 2 or len(feats) < 5:
        return None

    return np.stack(feats, axis=0).astype(np.float32), class_idx, split_name, video_id, signer_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument(
        "--reuse-npz",
        type=str,
        default="",
        help="Optional existing lower-K npz (e.g. phase2_wlasl100.npz) to reuse already-extracted classes.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Output npz path (defaults to data/phase2_wlasl{num_classes}.npz).",
    )
    args = parser.parse_args()

    out_npz = (
        Path(args.out)
        if args.out
        else (BACKEND_DIR / "data" / f"phase2_wlasl{args.num_classes}.npz")
    )

    print(f"=== Preparing `risangbaskoro/wlasl-processed` for WLASL-{args.num_classes} ===")
    ds_root = Path(kagglehub.dataset_download("risangbaskoro/wlasl-processed"))
    print(f"[WLASL] Dataset root: {ds_root}")

    json_path = ds_root / "WLASL_v0.3.json"
    if not json_path.exists():
        matches = list(ds_root.rglob("WLASL_v0.3.json"))
        if not matches:
            raise FileNotFoundError(f"WLASL_v0.3.json not found in {ds_root}")
        json_path = matches[0]

    videos_dir = ds_root / "videos"
    if not videos_dir.exists():
        v_matches = [p for p in ds_root.rglob("videos") if p.is_dir()]
        videos_dir = v_matches[0] if v_matches else ds_root

    video_index: Dict[str, Path] = {}
    for mp4 in videos_dir.rglob("*.mp4"):
        video_index[mp4.stem] = mp4

    print(f"[WLASL] Indexed {len(video_index)} local `.mp4` files.")

    train_X, train_y = [], []
    # (video_id, signer_id) per clip, so training can split by signer (signer_id from WLASL_v0.3.json)
    meta: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}
    val_X, val_y = [], []
    test_X, test_y = [], []
    label2idx: Dict[str, int] = {}

    if args.reuse_npz and Path(args.reuse_npz).exists():
        prev = np.load(args.reuse_npz, allow_pickle=True)
        prev_l2i: Dict[str, int] = json.loads(str(prev["label2idx_json"][0]))
        label2idx.update(prev_l2i)
        train_X.extend(list(prev["train_X"]))
        train_y.extend(prev["train_y"].tolist())
        val_X.extend(list(prev["val_X"]))
        val_y.extend(prev["val_y"].tolist())
        test_X.extend(list(prev["test_X"]))
        test_y.extend(prev["test_y"].tolist())
        for k in meta:  # older bundles may lack ids; -1 = unknown signer
            n = len(prev[f"{k}_y"])
            vids = prev[f"{k}_vid"] if f"{k}_vid" in prev else [""] * n
            sigs = prev[f"{k}_signer"] if f"{k}_signer" in prev else [-1] * n
            meta[k].extend(zip(map(str, vids), map(int, sigs)))
        print(
            f"[Reuse] Loaded {len(prev_l2i)} classes from {args.reuse_npz} "
            f"(train={len(train_X)}, val={len(val_X)}, test={len(test_X)})!"
        )

    entries = json.loads(json_path.read_text(encoding="utf-8"))[: args.num_classes]
    tasks: List[Tuple[str, int, str, int, int, str, int]] = []

    for entry in entries:
        gloss = str(entry["gloss"]).strip().upper().replace(" ", "_")
        already_extracted = gloss in label2idx
        if not already_extracted:
            label2idx[gloss] = len(label2idx)
        if already_extracted:
            continue
        c_idx = label2idx[gloss]
        for inst in entry.get("instances", []):
            vid = str(inst.get("video_id", "")).strip()
            if vid not in video_index:
                continue
            split = str(inst.get("split", "train")).strip().lower()
            fs = int(inst.get("frame_start", 1) or 1)
            fe = int(inst.get("frame_end", -1) or -1)
            signer = int(inst.get("signer_id", -1))
            tasks.append((str(video_index[vid]), c_idx, split, fs, fe, vid, signer))

    print(
        f"[WLASL-{len(label2idx)}] Need to extract {len(tasks)} new video clips (total classes={len(label2idx)})."
    )

    num_workers = min(7, max(2, (os.cpu_count() or 4) - 1))

    if tasks:
        with cf.ProcessPoolExecutor(
            max_workers=num_workers, initializer=_init_holistic_worker
        ) as ex:
            for res in tqdm(
                ex.map(_extract_single_video, tasks, chunksize=4),
                total=len(tasks),
                desc=f"MediaPipe Holistic WLASL-{len(label2idx)} (new clips)",
            ):
                if res is None:
                    continue
                seq, c_idx, split, vid, signer = res
                key = split if split in ("train", "val") else "test"
                {"train": train_X, "val": val_X, "test": test_X}[key].append(seq)
                {"train": train_y, "val": val_y, "test": test_y}[key].append(c_idx)
                meta[key].append((vid, signer))

    def _to_obj_array(seqs: List[np.ndarray]) -> np.ndarray:
        arr = np.empty(len(seqs), dtype=object)
        for i, s in enumerate(seqs):
            arr[i] = s
        return arr

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        label2idx_json=np.array([json.dumps(label2idx)]),
        train_X=_to_obj_array(train_X),
        train_y=np.array(train_y, dtype=np.int64),
        val_X=_to_obj_array(val_X),
        val_y=np.array(val_y, dtype=np.int64),
        test_X=_to_obj_array(test_X),
        test_y=np.array(test_y, dtype=np.int64),
        **{f"{k}_vid": np.array([m[0] for m in meta[k]]) for k in meta},
        **{f"{k}_signer": np.array([m[1] for m in meta[k]], dtype=np.int64) for k in meta},
    )
    print(
        f"\nSaved Phase 2 WLASL-{len(label2idx)} dataset -> {out_npz}\n"
        f"  Train: {len(train_X)} | Val: {len(val_X)} | Test: {len(test_X)}"
    )


if __name__ == "__main__":
    main()
