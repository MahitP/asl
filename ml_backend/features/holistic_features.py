"""
67-node MediaPipe Holistic feature extractor and CTR-GCN skeletal graph builder.

Adapted from `kokoc30/Sign2Text-ASL-English` (`backend/new_Inference.py` and
`curated600_resume2.yaml`), replacing the 133-node CPU RTMPose-WholeBody layout
with a unified 67-node MediaPipe Holistic graph shared identically between:
  1. Offline WLASL video extraction (`mp.solutions.holistic`)
  2. Live browser streaming (`@mediapipe/holistic` in `sign/translate`)

Node Layout (NUM_KPTS = 67):
  - [0..12]  (13 Upper-Body Pose nodes from MediaPipe Pose 33):
      0: nose(0), 1: left_eye(2), 2: right_eye(5), 3: left_ear(7), 4: right_ear(8),
      5: left_shoulder(11), 6: right_shoulder(12), 7: left_elbow(13), 8: right_elbow(14),
      9: left_wrist(15), 10: right_wrist(16), 11: left_hip(23), 12: right_hip(24)
  - [13..24] (12 Non-Manual Facial Grammar nodes from MediaPipe FaceMesh 468):
      13: nose_tip(1), 14: chin(152), 15: l_eye_out(33), 16: l_eye_in(133),
      17: r_eye_in(362), 18: r_eye_out(263), 19: l_brow(70), 20: r_brow(300),
      21: upper_lip(13), 22: lower_lip(14), 23: mouth_left(61), 24: mouth_right(291)
  - [25..45] (21 Left Hand nodes 0..20)
  - [46..66] (21 Right Hand nodes 0..20)

Per-node feature channels (FEAT_DIM = 7, matching Sign2Text CTR-GCN):
  [x, y, conf, vx, vy, ax, ay]
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Sequence, Tuple

import numpy as np

POSE_SUBSET_INDICES = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24)  # 13
FACE_SUBSET_INDICES = (1, 152, 33, 133, 362, 263, 70, 300, 13, 14, 61, 291)  # 12

NUM_KPTS = 67
FEAT_DIM = 7
FLAT_DIM = NUM_KPTS * FEAT_DIM  # 469

# Node indices inside the 67-node graph (mirrors Sign2Text constants!)
SHOULDER_L, SHOULDER_R = 5, 6
ELBOW_L, ELBOW_R = 7, 8
WRIST_L, WRIST_R = 9, 10
HIP_L, HIP_R = 11, 12
FACE_START, FACE_END = 13, 25
HAND_L = list(range(25, 46))
HAND_R = list(range(46, 67))

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

EMA_ALPHA = 0.25
CONF_THRESH = 0.2


def get_skeleton_edges_67() -> List[Tuple[int, int]]:
    """Physical edges for the 67-node MediaPipe Holistic graph."""
    edges: List[Tuple[int, int]] = [
        # Head & Torso (0..12)
        (0, 1), (0, 2), (1, 3), (2, 4),
        (0, 5), (0, 6), (5, 6),
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        # Anchor nose(0) to face nose_tip(13)
        (0, 13),
        # Face grammar links (13..24)
        (13, 14), (15, 16), (17, 18), (16, 13), (17, 13),
        (19, 15), (19, 16), (20, 17), (20, 18),
        (21, 23), (21, 24), (22, 23), (22, 24), (21, 22), (13, 21),
    ]
    # Left hand (25..45) anchored to WRIST_L (9)
    edges.append((WRIST_L, 25))
    for a, b in HAND_BONES:
        edges.append((25 + a, 25 + b))

    # Right hand (46..66) anchored to WRIST_R (10)
    edges.append((WRIST_R, 46))
    for a, b in HAND_BONES:
        edges.append((46 + a, 46 + b))

    return edges


def build_adjacency_67() -> np.ndarray:
    """Normalized symmetric physical adjacency matrix (67, 67)."""
    edges = get_skeleton_edges_67()
    A = np.zeros((NUM_KPTS, NUM_KPTS), dtype=np.float32)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    np.fill_diagonal(A, 1.0)
    D = A.sum(axis=1)
    D_inv_sqrt = np.zeros_like(D)
    pos = D > 0
    D_inv_sqrt[pos] = 1.0 / np.sqrt(D[pos])
    D_mat = np.diag(D_inv_sqrt)
    return (D_mat @ A @ D_mat).astype(np.float32)


def build_adjacency_subsets_67(num_subsets: int = 3) -> np.ndarray:
    """3-subset CTR-GCN adjacency (Identity, Centripetal, Centrifugal) via BFS from root=0."""
    if num_subsets == 1:
        return build_adjacency_67()[np.newaxis, ...]

    edges = get_skeleton_edges_67()
    adj_list = {i: set() for i in range(NUM_KPTS)}
    for i, j in edges:
        adj_list[i].add(j)
        adj_list[j].add(i)

    depth = [-1] * NUM_KPTS
    depth[0] = 0
    q = deque([0])
    while q:
        node = q.popleft()
        for nb in adj_list[node]:
            if depth[nb] == -1:
                depth[nb] = depth[node] + 1
                q.append(nb)
    for i in range(NUM_KPTS):
        if depth[i] == -1:
            depth[i] = 0

    A_id = np.eye(NUM_KPTS, dtype=np.float32)
    A_centripetal = np.zeros((NUM_KPTS, NUM_KPTS), dtype=np.float32)
    A_centrifugal = np.zeros((NUM_KPTS, NUM_KPTS), dtype=np.float32)

    for i, j in edges:
        di, dj = depth[i], depth[j]
        if di > dj:
            A_centripetal[i, j] = 1.0
            A_centrifugal[j, i] = 1.0
        elif dj > di:
            A_centripetal[j, i] = 1.0
            A_centrifugal[i, i] = 0.0
            A_centrifugal[i, j] = 1.0
        else:
            A_centripetal[i, j] = 1.0
            A_centripetal[j, i] = 1.0

    normed = []
    for A in (A_id, A_centripetal, A_centrifugal):
        D = A.sum(axis=1)
        D_inv_sqrt = np.zeros_like(D)
        pos = D > 0
        D_inv_sqrt[pos] = 1.0 / np.sqrt(D[pos])
        D_mat = np.diag(D_inv_sqrt)
        normed.append((D_mat @ A @ D_mat).astype(np.float32))

    return np.stack(normed, axis=0)


def pack_holistic_67(
    pose_landmarks: Optional[Sequence],
    face_landmarks: Optional[Sequence],
    left_hand_landmarks: Optional[Sequence],
    right_hand_landmarks: Optional[Sequence],
) -> np.ndarray:
    """
    Pack raw MediaPipe Holistic landmarks into a (67, 3) array of [x, y, conf].
    Works with either dicts `{'x':..,'y':..,'visibility':..}` (from browser JSON)
    or `(N, 3|4)` numpy arrays.
    """
    out = np.zeros((NUM_KPTS, 3), dtype=np.float32)

    def _get_xyc(item, default_conf: float = 0.95) -> Tuple[float, float, float]:
        if isinstance(item, dict):
            x = float(item.get("x", 0.0))
            y = float(item.get("y", 0.0))
            c = float(item.get("visibility", item.get("c", default_conf)))
            return x, y, c
        arr = np.asarray(item, dtype=np.float32).reshape(-1)
        x, y = float(arr[0]), float(arr[1])
        c = float(arr[3]) if arr.size >= 4 else default_conf
        return x, y, c

    if pose_landmarks is not None and len(pose_landmarks) >= 25:
        for dst_i, src_i in enumerate(POSE_SUBSET_INDICES):
            x, y, c = _get_xyc(pose_landmarks[src_i], default_conf=0.9)
            if 0.0 < x < 1.0 and 0.0 < y < 1.0:
                out[dst_i] = (x, y, c)

    if face_landmarks is not None and len(face_landmarks) >= 363:
        for dst_off, src_i in enumerate(FACE_SUBSET_INDICES):
            x, y, _ = _get_xyc(face_landmarks[src_i], default_conf=0.95)
            if 0.0 < x < 1.0 and 0.0 < y < 1.0:
                out[FACE_START + dst_off] = (x, y, 0.95)

    if left_hand_landmarks is not None and len(left_hand_landmarks) == 21:
        for i in range(21):
            x, y, _ = _get_xyc(left_hand_landmarks[i], default_conf=0.95)
            if 0.0 < x < 1.0 and 0.0 < y < 1.0:
                out[25 + i] = (x, y, 0.95)
        # If pose wrist confidence was weak, backfill WRIST_L from hand wrist!
        if out[WRIST_L, 2] < 0.4 and out[25, 2] > 0.5:
            out[WRIST_L] = out[25]

    if right_hand_landmarks is not None and len(right_hand_landmarks) == 21:
        for i in range(21):
            x, y, _ = _get_xyc(right_hand_landmarks[i], default_conf=0.95)
            if 0.0 < x < 1.0 and 0.0 < y < 1.0:
                out[46 + i] = (x, y, 0.95)
        if out[WRIST_R, 2] < 0.4 and out[46, 2] > 0.5:
            out[WRIST_R] = out[46]

    return out


class HolisticFrameFeatureExtractor:
    """Stateful per-frame (67, 7) feature extractor with EMA smoothing + v/a derivatives."""

    def __init__(self, ema_alpha: float = EMA_ALPHA):
        self.ema_alpha = ema_alpha
        self.reset()

    def reset(self) -> None:
        self.have_prev = False
        self.prev_xy = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        self.prev_v = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        self.prev_vis = np.zeros(NUM_KPTS, dtype=bool)
        self.sm_xy = np.zeros((NUM_KPTS, 2), dtype=np.float32)

    def process_packed(self, packed_67x3: np.ndarray) -> np.ndarray:
        feat = np.zeros((NUM_KPTS, FEAT_DIM), dtype=np.float32)
        feat[:, 0:3] = packed_67x3
        xy = feat[:, 0:2]
        sc = feat[:, 2]
        vis = sc >= CONF_THRESH

        if self.ema_alpha > 0:
            if not self.have_prev:
                self.sm_xy = xy.copy()
            else:
                self.sm_xy[vis] = (
                    (1.0 - self.ema_alpha) * self.sm_xy[vis]
                    + self.ema_alpha * xy[vis]
                )
            xy_use = self.sm_xy
        else:
            xy_use = xy

        v = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        a = np.zeros((NUM_KPTS, 2), dtype=np.float32)
        if self.have_prev:
            ok = vis & self.prev_vis
            if ok.any():
                v[ok] = xy_use[ok] - self.prev_xy[ok]
                a[ok] = v[ok] - self.prev_v[ok]

        feat[:, 0:2] = xy_use
        feat[:, 3:5] = v
        feat[:, 5:7] = a

        self.prev_xy = xy_use.copy()
        self.prev_v = v.copy()
        self.prev_vis = vis.copy()
        self.have_prev = True
        return feat


def preprocess_holistic_segment(
    seg: np.ndarray, max_frames: int = 64, cap: int = 192
) -> np.ndarray:
    """
    Hierarchical Macro-Body + Micro-Hand/Face Normalization (inspired by Sign2Text
    `curated600` multi-stream representation):
      1. Body & Wrist anchors (`0..12`, `25`, `46`) are centered at shoulder midpoint
         and scaled by shoulder width (preserving global sign location & trajectory).
      2. Left/Right finger joints (`26..45`, `47..66`) are centered at their own hand
         wrist (`25` / `46`) and scaled by palm size (isolating crisp handshape!).
      3. Face grammar nodes (`14..24`) are centered at nose tip (`13`) and scaled by
         outer-eye width (`15..18`).
    Input: (T, 67, 7) -> Output: (T', 469).
    """
    arr = np.asarray(seg, dtype=np.float32).copy()
    T = arr.shape[0]
    mx = max(max_frames, cap)
    if T > mx:
        arr = arr[np.linspace(0, T - 1, mx).astype(np.int64)]

    vis_mask = arr[:, :, 2] >= CONF_THRESH

    # 1. Compute macro shoulder center & scale
    sh_l = arr[:, SHOULDER_L, :2]
    sh_r = arr[:, SHOULDER_R, :2]
    both_sh = (arr[:, SHOULDER_L, 2] >= CONF_THRESH) & (
        arr[:, SHOULDER_R, 2] >= CONF_THRESH
    )
    if both_sh.any():
        sh_center = (sh_l + sh_r) / 2.0
        sh_dist = np.linalg.norm(sh_r - sh_l, axis=-1)
        body_scale = max(float(np.median(sh_dist[both_sh])), 0.08)
    else:
        sh_center = np.full((arr.shape[0], 2), 0.5, dtype=np.float32)
        body_scale = 0.25

    # Save raw coordinates before overwriting for micro-hand & micro-face centering
    raw_xy = arr[:, :, :2].copy()
    raw_v = arr[:, :, 3:5].copy()

    # Apply macro shoulder normalization to all nodes first (keeps body + hand wrists 25, 46 global)
    arr[:, :, 0] = np.where(vis_mask, (raw_xy[:, :, 0] - sh_center[:, 0:1]) / body_scale, 0.0)
    arr[:, :, 1] = np.where(vis_mask, (raw_xy[:, :, 1] - sh_center[:, 1:2]) / body_scale, 0.0)
    arr[:, :, 3:7] /= body_scale

    # 2. Micro-Hand normalization for Left Fingers (26..45) around Left Wrist (25)
    #    and Right Fingers (47..66) around Right Wrist (46)
    for w_idx, f_start, f_end in ((25, 26, 46), (46, 47, 67)):
        hand_ok = arr[:, w_idx, 2] >= CONF_THRESH
        if hand_ok.any():
            w_xy = raw_xy[:, w_idx : w_idx + 1, :]  # (T, 1, 2)
            w_v = raw_v[:, w_idx : w_idx + 1, :]
            # Palm scale: wrist(0) to middle_mcp(9) or index_mcp(5) to pinky_mcp(17)
            d_mid = np.linalg.norm(raw_xy[:, w_idx + 9] - raw_xy[:, w_idx], axis=-1)
            d_palm = np.linalg.norm(raw_xy[:, w_idx + 5] - raw_xy[:, w_idx + 17], axis=-1)
            p_scale = np.maximum(np.maximum(d_mid, d_palm), 0.025)[:, None]  # (T, 1)

            f_vis = vis_mask[:, f_start:f_end]
            arr[:, f_start:f_end, 0] = np.where(
                f_vis, (raw_xy[:, f_start:f_end, 0] - w_xy[:, :, 0]) / p_scale, 0.0
            )
            arr[:, f_start:f_end, 1] = np.where(
                f_vis, (raw_xy[:, f_start:f_end, 1] - w_xy[:, :, 1]) / p_scale, 0.0
            )
            # Finger velocity relative to wrist velocity!
            arr[:, f_start:f_end, 3] = np.where(
                f_vis, (raw_v[:, f_start:f_end, 0] - w_v[:, :, 0]) / p_scale, 0.0
            )
            arr[:, f_start:f_end, 4] = np.where(
                f_vis, (raw_v[:, f_start:f_end, 1] - w_v[:, :, 1]) / p_scale, 0.0
            )

    # 3. Micro-Face normalization for facial expression nodes (14..24) around nose_tip (13)
    face_ok = arr[:, 13, 2] >= CONF_THRESH
    if face_ok.any():
        nose_xy = raw_xy[:, 13:14, :]
        eye_dist = np.linalg.norm(raw_xy[:, 18] - raw_xy[:, 15], axis=-1)
        f_scale = np.maximum(eye_dist, 0.03)[:, None]
        fc_vis = vis_mask[:, 14:25]
        arr[:, 14:25, 0] = np.where(fc_vis, (raw_xy[:, 14:25, 0] - nose_xy[:, :, 0]) / f_scale, 0.0)
        arr[:, 14:25, 1] = np.where(fc_vis, (raw_xy[:, 14:25, 1] - nose_xy[:, :, 1]) / f_scale, 0.0)

    x2 = arr.reshape(arr.shape[0], -1).astype(np.float32)
    return np.clip(x2, -10.0, 10.0).astype(np.float32)
