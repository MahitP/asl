"""
Real-time ASL Fingerspelling Engine (`LetterRecognitionEngine`).

Ported from `kokoc30/Sign2Text-ASL-English` (`backend/letter_server.py` `LetterPipeline`)
and upgraded to:
  1. Maintain a rolling 16-frame 3D hand feature + velocity buffer (`84` dims/frame)
     so dynamic trajectory letters `J` and `Z` work cleanly alongside static `A–Y`.
  2. Handle `SPACE` (commits current word & inserts space) and `DELETE` (backspaces
     last character) commands instead of literally appending `"SPACEDELETE"`.
  3. Preserve Sign2Text's battle-tested stabilization gate (`2` frames + `0.28s`),
     high-confidence fast-accept (`>= 0.88` on static letters), noise-tolerant
     switch buffer, duplicate-letter lock, and `2.0s` no-hand word boundary!
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np

from ml_backend.features.hand_features import (
    canonicalize_hand_landmarks,
    extract_hand_frame_features,
)
from ml_backend.models.letter_net import LoadedLetterModel

DYNAMIC_LETTERS = frozenset({"J", "Z"})


class LetterRecognitionEngine:
    def __init__(
        self,
        loaded_model: Optional[LoadedLetterModel] = None,
        confidence_threshold: float = 0.65,
        fast_accept_threshold: float = 0.88,
        accept_min_frames: int = 2,
        accept_stable_seconds: float = 0.28,
        idle_word_timeout: float = 2.0,
    ):
        self.model = loaded_model
        self.window_size = loaded_model.window_size if loaded_model else 16
        self.confidence_threshold = confidence_threshold
        self.fast_accept_threshold = fast_accept_threshold
        self.accept_min_frames = accept_min_frames
        self.accept_stable_seconds = accept_stable_seconds
        self.idle_word_timeout = idle_word_timeout

        self._candidate_switch_threshold = 2
        self._weak_unlock_threshold = 3
        self._stable_diff_threshold = 3

        self._window: deque = deque(maxlen=self.window_size)
        self._prev_landmarks: Optional[np.ndarray] = None
        self.reset()

    def set_model(self, loaded_model: LoadedLetterModel) -> None:
        self.model = loaded_model
        self.window_size = loaded_model.window_size
        self._window = deque(maxlen=self.window_size)
        self.reset()

    def reset(self) -> None:
        self._window.clear()
        self._prev_landmarks = None
        self._current_candidate: Optional[str] = None
        self._current_candidate_count = 0
        self._current_candidate_started_at: Optional[float] = None
        self._switch_candidate: Optional[str] = None
        self._switch_candidate_count = 0
        self._switch_candidate_started_at: Optional[float] = None

        self._last_accepted_letter: Optional[str] = None
        self._last_accepted_at: float = 0.0
        self._weak_frame_count = 0
        self._last_detection_time = 0.0

        self.current_word: str = ""
        self.committed_words: List[str] = []

    @property
    def full_transcript(self) -> str:
        parts = list(self.committed_words)
        if self.current_word:
            parts.append(self.current_word)
        return " ".join(parts)

    def backspace(self) -> Dict[str, Any]:
        if self.current_word:
            self.current_word = self.current_word[:-1]
        elif self.committed_words:
            last_w = self.committed_words.pop()
            self.current_word = last_w[:-1]
        return self._snapshot(event="letter_deleted")

    def commit_space(self) -> Dict[str, Any]:
        if self.current_word:
            self.committed_words.append(self.current_word)
            self.current_word = ""
        self._last_accepted_letter = "SPACE"
        return self._snapshot(event="word_completed")

    def process_hand_frame(
        self,
        landmarks_21x3: Optional[np.ndarray],
        is_left_hand: bool = False,
        aspect_ratio: float = 1.0,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        if now is None:
            now = time.monotonic()

        if self.model is None:
            return {
                "event": "model_not_loaded",
                "transcript": self.full_transcript,
                "current_word": self.current_word,
            }

        if landmarks_21x3 is None:
            self._prev_landmarks = None
            self._window.clear()
            self._weak_frame_count += 1
            if self._weak_frame_count >= self._weak_unlock_threshold:
                self._weak_frame_count = 0
                self._last_accepted_letter = None
                self._reset_candidates()

            idle_time = (now - self._last_detection_time) if self._last_detection_time else 0.0
            if idle_time >= self.idle_word_timeout and self.current_word:
                completed = self.current_word
                self.committed_words.append(completed)
                self.current_word = ""
                self._last_accepted_letter = None
                self._weak_frame_count = 0
                self._reset_candidates()
                snap = self._snapshot(event="word_completed")
                snap["completed_word"] = completed
                return snap

            return self._snapshot(event="no_hand")

        # Hand present -> extract 84-dim feature vector and append to rolling window
        lm_canon = canonicalize_hand_landmarks(
            landmarks_21x3, is_left_hand=is_left_hand, aspect_ratio=aspect_ratio
        )
        feat_84 = extract_hand_frame_features(
            lm_canon,
            prev_landmarks=self._prev_landmarks,
            is_left_hand=False,
            aspect_ratio=1.0,
            feature_version=getattr(self.model, "feature_version", 1) if self.model else 1,
        )
        self._prev_landmarks = lm_canon
        self._window.append(feat_84)
        self._last_detection_time = now

        # Pad early window frames by left-repeating frame 0 so TemporalLetterNet
        # always sees a clean length-`window_size` tensor without zero-jump artifacts
        win_list = list(self._window)
        if len(win_list) < self.window_size:
            pad = [win_list[0]] * (self.window_size - len(win_list))
            seq = np.stack(pad + win_list, axis=0)
        else:
            seq = np.stack(win_list, axis=0)

        pred_raw, max_prob, top5 = self.model.predict_sequence(seq)
        pred_letter = pred_raw.upper()

        # Require actual motion in recent frames before allowing J or Z to fire so a
        # completely still 'I' or 'D' hand never spuriously triggers J/Z!
        recent_vel = float(np.linalg.norm(seq[-6:, 78:84], axis=-1).mean())
        if pred_letter in DYNAMIC_LETTERS and recent_vel < 0.08 and len(top5) > 1:
            pred_letter = top5[1][0].upper()
            max_prob = float(top5[1][1])

        if max_prob < self.confidence_threshold:
            self._weak_frame_count += 1
            if self._weak_frame_count >= self._weak_unlock_threshold:
                self._weak_frame_count = 0
                self._last_accepted_letter = None
                self._reset_candidates()
            return self._snapshot(
                event="letter_rejected",
                raw_letter=pred_letter,
                confidence=max_prob,
                top5=top5,
            )

        self._weak_frame_count = 0

        if pred_letter == self._last_accepted_letter:
            return self._snapshot(
                event="letter_detected",
                raw_letter=pred_letter,
                confidence=max_prob,
                top5=top5,
            )

        self._accumulate_candidate(pred_letter, now)

        if (
            self._last_accepted_letter is not None
            and self._current_candidate is not None
            and self._current_candidate != self._last_accepted_letter
            and self._current_candidate_count >= self._stable_diff_threshold
        ):
            self._last_accepted_letter = None

        stable_accept = (
            self._current_candidate is not None
            and self._current_candidate_count >= self.accept_min_frames
            and self._current_candidate_started_at is not None
            and (now - self._current_candidate_started_at) >= self.accept_stable_seconds
        )
        # Only fast-accept single frames on unambiguous static letters (never on J/Z/I/D/SPACE/DELETE,
        # since J starts from I and Z starts from D!)
        fast_accept = (
            self._current_candidate is not None
            and self._current_candidate == pred_letter
            and pred_letter not in DYNAMIC_LETTERS
            and pred_letter not in ("I", "D", "SPACE", "DELETE")
            and max_prob >= self.fast_accept_threshold
            and self._current_candidate_count >= 2
        )

        if stable_accept or fast_accept:
            accepted = self._current_candidate
            prev_accepted = self._last_accepted_letter
            prev_accepted_at = self._last_accepted_at
            self._last_accepted_letter = accepted
            self._last_accepted_at = now
            self._reset_candidates()

            if accepted == "DELETE":
                return self.backspace()
            if accepted == "SPACE":
                return self.commit_space()

            # Co-articulation upgrade: in ASL, J begins as static 'I' before hooking,
            # and Z begins as static 'D' before zig-zagging. Upgrade a fresh precursor!
            if (
                accepted == "J"
                and prev_accepted == "I"
                and self.current_word.endswith("I")
                and (now - prev_accepted_at) <= 1.8
            ):
                self.current_word = self.current_word[:-1] + "J"
            elif (
                accepted == "Z"
                and prev_accepted in ("D", "X")
                and len(self.current_word) > 0
                and self.current_word[-1] in ("D", "X")
                and (now - prev_accepted_at) <= 1.8
            ):
                self.current_word = self.current_word[:-1] + "Z"
            else:
                self.current_word += accepted
            snap = self._snapshot(
                event="letter_accepted",
                raw_letter=accepted,
                confidence=max_prob,
                top5=top5,
            )
            snap["accepted_letter"] = accepted
            return snap

        return self._snapshot(
            event="letter_detected",
            raw_letter=pred_letter,
            confidence=max_prob,
            top5=top5,
        )

    def _snapshot(
        self,
        event: str,
        raw_letter: Optional[str] = None,
        confidence: float = 0.0,
        top5: Optional[List] = None,
    ) -> Dict[str, Any]:
        return {
            "event": event,
            "mode": "letters",
            "raw_letter": raw_letter,
            "confidence": round(float(confidence), 4),
            "top5": [
                {"label": k.upper(), "confidence": round(float(v), 4)}
                for k, v in (top5 or [])
            ],
            "current_word": self.current_word,
            "committed_words": list(self.committed_words),
            "transcript": self.full_transcript,
        }

    def _reset_candidates(self) -> None:
        self._current_candidate = None
        self._current_candidate_count = 0
        self._current_candidate_started_at = None
        self._switch_candidate = None
        self._switch_candidate_count = 0
        self._switch_candidate_started_at = None

    def _accumulate_candidate(self, predicted_letter: str, now: float) -> None:
        if self._current_candidate is None:
            self._current_candidate = predicted_letter
            self._current_candidate_count = 1
            self._current_candidate_started_at = now
            self._switch_candidate = None
            self._switch_candidate_count = 0
            self._switch_candidate_started_at = None
            return

        if predicted_letter == self._current_candidate:
            self._current_candidate_count += 1
            self._switch_candidate = None
            self._switch_candidate_count = 0
            self._switch_candidate_started_at = None
            return

        if predicted_letter == self._switch_candidate:
            self._switch_candidate_count += 1
        else:
            self._switch_candidate = predicted_letter
            self._switch_candidate_count = 1
            self._switch_candidate_started_at = now

        if self._switch_candidate_count >= self._candidate_switch_threshold:
            self._current_candidate = predicted_letter
            self._current_candidate_count = self._switch_candidate_count
            self._current_candidate_started_at = self._switch_candidate_started_at or now
            self._switch_candidate = None
            self._switch_candidate_count = 0
            self._switch_candidate_started_at = None
