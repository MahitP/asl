"""
Record a webcam letter test set: one person signs every letter, and only hand landmarks are saved.

No video or images are written: each clip is 21 (x, y, z) points per frame. Run it once per
person, ideally people who are not in any training data. Mark fluent signers vs learners.

Usage (from translate/):
  PYTHONPATH=. ml_backend/.venv/bin/python -m ml_backend.eval.record_letters --person p01 --level learner --hand right
Keys in the window: SPACE = record the shown letter, R = redo the previous one, ESC = save and quit.
Saves ml_backend/data/webcam_letters/<person>.npz; score it with eval_letters.py.
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "webcam_letters"
PROMPTS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["NOTHING"]
HINT = {"NOTHING": "rest your hand, or move it without signing", "J": "sign J with its motion", "Z": "sign Z with its motion"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="an ID, not a name (e.g. p01)")
    ap.add_argument("--level", required=True, choices=["fluent", "learner"])
    ap.add_argument("--hand", required=True, choices=["right", "left"], help="the hand they fingerspell with")
    ap.add_argument("--reps", type=int, default=2, help="clips per letter")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    print("This saves hand landmark points only (no video, no images) to", OUT_DIR / f"{args.person}.npz")
    if input("Has the person agreed to be recorded this way? Type yes: ").strip().lower() != "yes":
        raise SystemExit("Not recording without consent.")

    import mediapipe as mp

    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        raise SystemExit("Could not open the camera (on macOS, allow camera access for your terminal app).")

    queue = [p for p in PROMPTS for _ in range(args.reps)]
    clips, labels = [], []
    i, frame = 0, None
    while i < len(queue):
        ok, frame = cam.read()
        if not ok:
            break
        label = queue[i]
        view = cv2.flip(frame, 1)  # mirror only the preview; landmarks come from the raw frame
        cv2.putText(view, f"{i + 1}/{len(queue)}  show: {label}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 200, 0), 3)
        cv2.putText(view, HINT.get(label, "hold the letter still") + "  |  SPACE record, R redo, ESC quit",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("SignASL letter recorder", view)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord("r"), ord("R")) and clips:
            clips.pop(), labels.pop()
            i -= 1
            continue
        if key != 32:
            continue

        for n in (3, 2, 1):  # countdown
            t_end = time.time() + 0.6
            while time.time() < t_end:
                ok, frame = cam.read()
                if not ok:
                    break
                view = cv2.flip(frame, 1)
                cv2.putText(view, f"{label} in {n}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 140, 255), 4)
                cv2.imshow("SignASL letter recorder", view)
                cv2.waitKey(1)
        pts, t_end = [], time.time() + args.seconds
        while time.time() < t_end:
            ok, frame = cam.read()
            if not ok:
                break
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                pts.append([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark])
            view = cv2.flip(frame, 1)
            cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
            cv2.imshow("SignASL letter recorder", view)
            cv2.waitKey(1)
        if label != "NOTHING" and len(pts) < 5:
            print(f"{label}: hand not found, try again")
            continue
        clips.append(np.array(pts, dtype=np.float32).reshape(-1, 21, 3))
        labels.append(label)
        i += 1

    h, w = frame.shape[:2] if frame is not None else (720, 1280)
    cam.release()
    cv2.destroyAllWindows()
    if not clips:
        raise SystemExit("Nothing recorded.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(clips), dtype=object)
    arr[:] = clips
    out = OUT_DIR / f"{args.person}.npz"
    np.savez_compressed(out, clips=arr, labels=np.array(labels), left_hand=np.array([args.hand == "left"] * len(clips)),
                        aspect=np.array([w / h] * len(clips)), signer_level=args.level, recorded=str(date.today()))
    print(f"Saved {len(clips)} clips to {out}")


if __name__ == "__main__":
    main()
