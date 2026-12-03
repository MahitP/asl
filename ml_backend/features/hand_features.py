"""
Wrist-centered, palm-normalized 3D hand feature extraction for ASL Fingerspelling
(26 letters A-Z including dynamic J & Z + optional SPACE/DELETE commands).

Coordinate contract:
  - Input per frame: (21, 3) float32 array of MediaPipe hand landmarks (x, y, z)
    in unflipped image coordinates (matching @mediapipe/holistic in sign/translate
    and mp.solutions.hands on unflipped dataset images).
  - If `is_left_hand=True` (anatomical left hand), x is mirrored (1.0 - x) before
    feature extraction so both right-handed and left-handed signers map to the
    same canonical coordinate space.

Feature layout per frame (84 dims total = 78 static + 6 temporal velocity):
  - [0..59]  (60): 20 non-wrist joints (1..20) centered at wrist (0) and divided
                   by palm scale max(||lm[9]-lm[0]||, ||lm[5]-lm[17]||, 1e-4).
  - [60..66]  (7): Thumb-tip (4) normalized distances to fingertips (8,12,16,20)
                   and PIP joints (6,10,14) — disambiguates A/S/T/M/N/E/O.
  - [67..71]  (5): Finger extension lengths ||tip - mcp|| / scale for all 5 fingers.
  - [72..74]  (3): Adjacent fingertip spreads (||8-12||, ||12-16||, ||16-20||) / scale
                   — disambiguates U/V/R/K/W.
  - [75..77]  (3): Unit palm normal (nx, ny, nz) of triangle (0, 5, 17).
  - [78..83]  (6): Palm-scaled frame-to-frame velocity (dx, dy) of wrist (0),
                   index tip (8), and pinky tip (20) in raw image space / palm_scale
                   — captures J (pinky hook) and Z (index zig-zag) trajectories!
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

STATIC_HAND_DIM = 78
VELOCITY_HAND_DIM = 6
TOTAL_HAND_DIM = STATIC_HAND_DIM + VELOCITY_HAND_DIM  # 84

THUMB_DIST_TARGETS = (8, 12, 16, 20, 6, 10, 14)
FINGER_EXT_PAIRS = ((4, 1), (8, 5), (12, 9), (16, 13), (20, 17))
ADJ_SPREAD_PAIRS = ((8, 12), (12, 16), (16, 20))


def canonicalize_hand_landmarks(
    landmarks: np.ndarray, is_left_hand: bool = False, aspect_ratio: float = 1.0
) -> np.ndarray:
    """
    Convert (21, 3) landmarks to float32 canonical right-hand metric orientation.
    Multiplies x and z by `aspect_ratio = width / height` (matching MediaPipe's
    coordinate convention `X = x*W, Y = y*H, Z = z*W`) so 1:1 square crops,
    9:16 portrait videos, and 16:9 webcams share identical metric proportions!
    """
    lm = np.asarray(landmarks, dtype=np.float32).reshape(21, 3).copy()
    if is_left_hand:
        lm[:, 0] = 1.0 - lm[:, 0]
    if aspect_ratio > 0 and abs(aspect_ratio - 1.0) > 1e-4:
        lm[:, 0] *= float(aspect_ratio)
        lm[:, 2] *= float(aspect_ratio)
    return lm


def compute_palm_scale(lm: np.ndarray) -> float:
    """Robust 3D palm scale invariant to wrist/camera foreshortening."""
    wrist_to_mid_mcp = float(np.linalg.norm(lm[9] - lm[0]))
    index_to_pinky_mcp = float(np.linalg.norm(lm[5] - lm[17]))
    return max(wrist_to_mid_mcp, index_to_pinky_mcp, 1e-4)


def extract_static_hand_features(
    landmarks: np.ndarray, is_left_hand: bool = False
) -> np.ndarray:
    """Extract 78-dim static geometric feature vector from (21, 3) landmarks."""
    lm = canonicalize_hand_landmarks(landmarks, is_left_hand=is_left_hand)
    scale = compute_palm_scale(lm)

    # 1. Wrist-centered, palm-normalized non-wrist coordinates (20 * 3 = 60)
    centered = (lm[1:] - lm[0:1]) / scale
    coords_60 = centered.reshape(-1)

    # 2. Thumb-tip distances to fingertips & PIPs (7)
    thumb_tip = lm[4]
    thumb_dists = np.array(
        [np.linalg.norm(thumb_tip - lm[idx]) / scale for idx in THUMB_DIST_TARGETS],
        dtype=np.float32,
    )

    # 3. Finger extension ratios (5)
    exts = np.array(
        [np.linalg.norm(lm[tip] - lm[mcp]) / scale for tip, mcp in FINGER_EXT_PAIRS],
        dtype=np.float32,
    )

    # 4. Adjacent fingertip spreads (3)
    spreads = np.array(
        [np.linalg.norm(lm[a] - lm[b]) / scale for a, b in ADJ_SPREAD_PAIRS],
        dtype=np.float32,
    )

    # 5. Unit palm normal of (wrist=0, index_mcp=5, pinky_mcp=17) (3)
    v1 = lm[5] - lm[0]
    v2 = lm[17] - lm[0]
    normal = np.cross(v1, v2)
    n_norm = float(np.linalg.norm(normal))
    if n_norm > 1e-6:
        normal = normal / n_norm
    else:
        normal = np.zeros(3, dtype=np.float32)

    feat = np.concatenate(
        [coords_60, thumb_dists, exts, spreads, normal.astype(np.float32)], axis=0
    )
    return np.clip(feat, -10.0, 10.0).astype(np.float32)


def extract_hand_frame_features(
    landmarks: np.ndarray,
    prev_landmarks: Optional[np.ndarray] = None,
    is_left_hand: bool = False,
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Extract full 84-dim (78 static + 6 velocity) feature vector for one frame."""
    lm = canonicalize_hand_landmarks(
        landmarks, is_left_hand=is_left_hand, aspect_ratio=aspect_ratio
    )
    static_78 = extract_static_hand_features(lm, is_left_hand=False)

    vel_6 = np.zeros(VELOCITY_HAND_DIM, dtype=np.float32)
    if prev_landmarks is not None:
        prev_lm = canonicalize_hand_landmarks(
            prev_landmarks, is_left_hand=is_left_hand, aspect_ratio=aspect_ratio
        )
        # Use 2D palm scale in image plane so motion magnitude matches camera movement
        scale_2d = max(
            float(np.linalg.norm(lm[9, :2] - lm[0, :2])),
            float(np.linalg.norm(lm[5, :2] - lm[17, :2])),
            1e-3,
        )
        dw = (lm[0, :2] - prev_lm[0, :2]) / scale_2d
        di = (lm[8, :2] - prev_lm[8, :2]) / scale_2d
        dp = (lm[20, :2] - prev_lm[20, :2]) / scale_2d
        vel_6 = np.clip(np.concatenate([dw, di, dp], axis=0), -5.0, 5.0).astype(
            np.float32
        )

    return np.concatenate([static_78, vel_6], axis=0)


def extract_hand_sequence_features(
    landmarks_seq: Sequence[np.ndarray],
    is_left_hand: bool = False,
    target_len: int = 16,
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Convert a sequence of (21, 3) landmarks into a fixed (target_len, 84) array."""
    n = len(landmarks_seq)
    if n == 0:
        return np.zeros((target_len, TOTAL_HAND_DIM), dtype=np.float32)

    if n == 1:
        f0 = extract_hand_frame_features(
            landmarks_seq[0],
            prev_landmarks=None,
            is_left_hand=is_left_hand,
            aspect_ratio=aspect_ratio,
        )
        return np.repeat(f0[None, :], target_len, axis=0)

    # Resample landmarks along time to target_len before computing velocities so
    # trajectory step sizes are consistent across variable-FPS clips.
    indices = np.linspace(0, n - 1, target_len)
    raw = np.stack(
        [
            canonicalize_hand_landmarks(
                lm, is_left_hand=is_left_hand, aspect_ratio=aspect_ratio
            )
            for lm in landmarks_seq
        ],
        axis=0,
    )  # (N, 21, 3)

    t_orig = np.arange(n, dtype=np.float32)
    resampled = np.empty((target_len, 21, 3), dtype=np.float32)
    for j in range(21):
        for c in range(3):
            resampled[:, j, c] = np.interp(indices, t_orig, raw[:, j, c])

    feats = []
    for t in range(target_len):
        prev = resampled[t - 1] if t > 0 else None
        feats.append(extract_hand_frame_features(resampled[t], prev, is_left_hand=False))
    return np.stack(feats, axis=0)
