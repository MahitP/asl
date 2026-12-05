"""
Live fingerspelling: turns a stream of hand landmarks into letters, words and a transcript.

Spec (written for SignASL, not adapted from other code):
  - Every frame with a hand adds one 84-dim feature vector to a rolling window; the letter
    model reads the window and returns calibrated probabilities.
  - Motion gate: when the hand is moving, only J and Z may be read; when it is still, only
    static letters may. A still hand whose top guess is J or Z (the end of a J/Z stroke still
    in the window) reads as nothing, so the stroke's final handshape is not typed twice.
  - A reading is the allowed label if its probability clears its threshold, else nothing.
    NOTHING (a hand that is not signing) also reads as nothing.
  - A static letter is typed after it is read for `hold_seconds` and `min_frames`. J and Z
    are typed after `motion_frames` readings, since the stroke is short.
  - A typed letter is locked: it is not typed again until the reading changes, including to
    nothing for two frames (a small bounce between double letters is enough).
  - J typed shortly after I replaces that I (signers often pause on I before the hook);
    Z typed shortly after D or X replaces it the same way.
  - No hand, or NOTHING, for `word_gap_seconds` ends the current word.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml_backend.features.hand_features import canonicalize_hand_landmarks, extract_hand_frame_features
from ml_backend.models.letter_net import LoadedLetterModel

MOTION_LETTERS = frozenset({"J", "Z"})
NOT_A_LETTER = "NOTHING"
STROKE_START = {"J": ("I",), "Z": ("D", "X")}  # handshape a signer may pause on before the stroke


class LetterRecognitionEngine:
    def __init__(
        self,
        loaded_model: Optional[LoadedLetterModel] = None,
        static_min_prob: float = 0.6,
        motion_min_prob: float = 0.5,
        hold_seconds: float = 0.35,
        min_frames: int = 3,
        motion_frames: int = 2,
        moving_speed: float = 0.08,
        speed_frames: int = 6,
        switch_frames: int = 2,
        stroke_merge_seconds: float = 1.5,
        word_gap_seconds: float = 2.0,
    ):
        self.static_min_prob = static_min_prob
        self.motion_min_prob = motion_min_prob
        self.hold_seconds = hold_seconds
        self.min_frames = min_frames
        self.motion_frames = motion_frames
        self.moving_speed = moving_speed
        self.speed_frames = speed_frames
        self.switch_frames = switch_frames
        self.stroke_merge_seconds = stroke_merge_seconds
        self.word_gap_seconds = word_gap_seconds
        self.model: Optional[LoadedLetterModel] = None
        self.set_model(loaded_model)

    # ----- public API used by server.py -------------------------------------------------
    def set_model(self, loaded_model: Optional[LoadedLetterModel]) -> None:
        self.model = loaded_model
        self._feats: deque = deque(maxlen=loaded_model.window_size if loaded_model else 16)
        self.reset()

    def reset(self) -> None:
        self._feats.clear()
        self._prev_hand: Optional[np.ndarray] = None
        self._candidate: Optional[str] = None  # None = "nothing" is the candidate
        self._candidate_since = 0.0
        self._candidate_frames = 0
        self._other_frames = 0
        self._locked: Optional[str] = None
        self._last_typed: Optional[Tuple[str, float]] = None
        self._idle_since: Optional[float] = None
        self.current_word = ""
        self.committed_words: List[str] = []

    @property
    def full_transcript(self) -> str:
        return " ".join(self.committed_words + ([self.current_word] if self.current_word else []))

    def backspace(self) -> Dict[str, Any]:
        if not self.current_word and self.committed_words:
            self.current_word = self.committed_words.pop()
        self.current_word = self.current_word[:-1]
        return self._snapshot("letter_deleted")

    def commit_space(self) -> Dict[str, Any]:
        if self.current_word:
            self.committed_words.append(self.current_word)
            self.current_word = ""
        return self._snapshot("word_completed")

    def process_hand_frame(
        self,
        landmarks_21x3: Optional[np.ndarray],
        is_left_hand: bool = False,
        aspect_ratio: float = 1.0,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = time.monotonic() if now is None else now
        if self.model is None:
            return self._snapshot("model_not_loaded")
        if landmarks_21x3 is None:
            self._feats.clear()
            self._prev_hand = None
            return self._idle(now, "no_hand")

        hand = canonicalize_hand_landmarks(landmarks_21x3, is_left_hand=is_left_hand, aspect_ratio=aspect_ratio)
        self._feats.append(extract_hand_frame_features(
            hand, prev_landmarks=self._prev_hand, feature_version=self.model.feature_version
        ))
        self._prev_hand = hand
        window = list(self._feats)
        window = [window[0]] * (self._feats.maxlen - len(window)) + window
        _, _, top5 = self.model.predict_sequence(np.stack(window))

        reading, shown, prob = self._read(top5, moving=self._speed() >= self.moving_speed)
        if top5[0][0] == NOT_A_LETTER:
            self._track(None, now)
            return self._idle(now, "nothing", top5)
        self._idle_since = None
        self._track(reading, now)
        if reading is None:
            return self._snapshot("letter_rejected", shown, prob, top5)
        if reading != self._locked and self._ready(reading, now):
            return self._type(reading, prob, top5, now)
        return self._snapshot("letter_detected", reading, prob, top5)

    # ----- internals --------------------------------------------------------------------
    def _speed(self) -> float:
        """Mean palm-scaled speed of wrist, index tip and pinky tip over the last few frames."""
        recent = np.stack(list(self._feats)[-self.speed_frames :])[:, 78:84]
        return float(np.linalg.norm(recent, axis=-1).mean())

    def _read(self, top5: List[Tuple[str, float]], moving: bool) -> Tuple[Optional[str], Optional[str], float]:
        """Returns (reading or None, label to show, its probability) after the motion gate."""
        if not moving and top5[0][0] in MOTION_LETTERS:
            return None, top5[0][0], top5[0][1]  # J/Z stroke still in the window
        allowed = [(l, p) for l, p in top5 if l != NOT_A_LETTER and (l in MOTION_LETTERS) == moving]
        if not allowed:
            return None, top5[0][0], top5[0][1]
        label, prob = allowed[0]
        need = self.motion_min_prob if moving else self.static_min_prob
        return (label if prob >= need else None), label, prob

    def _track(self, reading: Optional[str], now: float) -> None:
        """Follow the current reading; switch only after `switch_frames` frames of something else."""
        if reading == self._candidate:
            self._candidate_frames += 1
            self._other_frames = 0
            return
        self._other_frames += 1
        if self._other_frames >= self.switch_frames or self._candidate_frames == 0:
            self._candidate, self._candidate_since = reading, now
            self._candidate_frames, self._other_frames = 1, 0
            if reading != self._locked:
                self._locked = None

    def _ready(self, reading: str, now: float) -> bool:
        if reading != self._candidate:
            return False
        if reading in MOTION_LETTERS:
            return self._candidate_frames >= self.motion_frames
        return self._candidate_frames >= self.min_frames and now - self._candidate_since >= self.hold_seconds

    def _type(self, letter: str, prob: float, top5, now: float) -> Dict[str, Any]:
        last = self._last_typed
        merge = (
            letter in STROKE_START
            and last is not None
            and last[0] in STROKE_START[letter]
            and now - last[1] <= self.stroke_merge_seconds
            and self.current_word.endswith(last[0])
        )
        self.current_word = (self.current_word[:-1] if merge else self.current_word) + letter
        self._locked = letter
        self._last_typed = (letter, now)
        snap = self._snapshot("letter_accepted", letter, prob, top5)
        snap["accepted_letter"] = letter
        return snap

    def _idle(self, now: float, event: str, top5=None) -> Dict[str, Any]:
        """No hand or NOTHING: release the lock and end the word after a long enough gap."""
        self._locked = None
        if self._idle_since is None:
            self._idle_since = now
        if self.current_word and now - self._idle_since >= self.word_gap_seconds:
            done = self.current_word
            self.commit_space()
            snap = self._snapshot("word_completed")
            snap["completed_word"] = done
            return snap
        if top5:
            return self._snapshot(event, top5[0][0], top5[0][1], top5)
        return self._snapshot(event)

    def _snapshot(self, event: str, raw_letter: Optional[str] = None, confidence: float = 0.0, top5=None) -> Dict[str, Any]:
        return {
            "event": event,
            "mode": "letters",
            "raw_letter": raw_letter,
            "confidence": round(float(confidence), 4),
            "top5": [{"label": l, "confidence": round(float(p), 4)} for l, p in (top5 or [])],
            "current_word": self.current_word,
            "committed_words": list(self.committed_words),
            "transcript": self.full_transcript,
        }


if __name__ == "__main__":  # self-check with a scripted stand-in model
    class Scripted:
        labels, window_size = [], 16
        answer: List[Tuple[str, float]] = []

        def predict_sequence(self, _seq):
            return self.answer[0][0], self.answer[0][1], self.answer

    fake = Scripted()
    eng = LetterRecognitionEngine(fake)
    hand = np.random.default_rng(0).random((21, 3)).astype(np.float32) * 0.2 + 0.4
    t = [0.0]

    def run(answer, frames, move=0.0, present=True):
        fake.answer = answer
        out = None
        for i in range(frames):
            t[0] += 1 / 30
            h = hand.copy()
            h[:, 0] += move * (i % 2)  # wiggle the whole hand to create speed
            out = eng.process_hand_frame(h if present else None, now=t[0])
        return out

    A, B, I, J, N = ([("A", 0.9), ("S", 0.05)], [("B", 0.85), ("E", 0.1)], [("I", 0.9), ("J", 0.05)],
                     [("J", 0.8), ("I", 0.1)], [("NOTHING", 0.9), ("A", 0.05)])
    run(A, 20); assert eng.current_word == "A", eng.current_word                      # hold A once -> one A
    run(A, 40); assert eng.current_word == "A"                                         # holding longer adds nothing
    run(N, 3); run(A, 20); assert eng.current_word == "AA"                             # a short break allows a double letter
    run(B, 4); assert eng.current_word == "AA"                                         # too short a hold: not typed
    run(B, 12); assert eng.current_word == "AAB"
    run([("J", 0.9), ("I", 0.05)], 10); assert eng.current_word == "AAB"               # still hand never types J
    run(I, 15); run(J, 6, move=0.05); assert eng.current_word == "AABJ", eng.current_word  # I then J stroke -> J
    run([("A", 0.4), ("S", 0.3)], 20); assert eng.current_word == "AABJ"               # low confidence: nothing typed
    out = run(None, 70, present=False)
    assert eng.committed_words == ["AABJ"] and eng.current_word == "", out             # 2 s with no hand ends the word
    eng.backspace(); assert eng.full_transcript == "AAB"
    print("letter_engine self-check ok")
