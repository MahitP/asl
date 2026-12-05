"""
Live word pipeline for the 67-node Holistic stream:
  - `SignSpotter`: cuts the stream into one-sign segments from hand motion
  - `GlossBuffer`: glosses for the sentence in progress + finished sentences
  - `SentenceBoundaryDetector`: decides when a sentence is over (hands at rest)
  - `AslOutputValidator`: rejects LLM English that adds meaning the glosses don't have
  - `AslFallbackNormalizer`: rule-based gloss -> English when the LLM is unavailable
  - `OllamaTranslator`: local Ollama LLM gloss -> English with validation + fallback

The overall spotter -> gloss buffer -> LLM design follows `kokoc30/Sign2Text-ASL-English`;
the classes here are SignASL's own implementation.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from typing import Callable, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import requests

from ml_backend.features.holistic_features import (
    CONF_THRESH,
    HAND_L,
    HAND_R,
    HIP_L,
    HIP_R,
    SHOULDER_L,
    SHOULDER_R,
    WRIST_L,
    WRIST_R,
)

WRIST_CONF_THRESH = 0.4
HAND_CONF_THRESH = 0.3
HAND_MAX_SPREAD_X = 0.38
HAND_MAX_SPREAD_Y = 0.38
SENTENCE_REST_FRAMES = 42  # ~1.5s at ~28fps browser stream
SENTENCE_MIN_SIGNS = 1

DEFAULT_OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
PREFERRED_OLLAMA_MODELS = (
    "qwen2.5:3b-instruct",
    "qwen2.5:3b",
    "llama3.2:3b",
    "kimi-k3:cloud",
    "minimax-m3:cloud",
    "gpt-oss:120b-cloud",
)


class SignSpotter:
    """Cuts the live frame stream into one-sign segments using wrist motion (hysteresis).

    Starts when the average wrist speed over the last few frames rises above
    `start_speed` while a plausible hand is raised; stops after `stop_patience`
    slow or hands-down frames, or at `max_frames`. The `lead_in` frames before the
    start are kept so the onset isn't clipped. Speeds are in image-width units/frame.
    Phase 5 of the plan replaces this with a learned per-frame segmenter.
    """

    IDLE, SIGNING, COOLDOWN = "idle", "signing", "cooldown"

    def __init__(
        self,
        start_speed: float = 0.007,
        stop_speed: float = 0.003,
        stop_patience: int = 5,
        min_frames: int = 8,
        max_frames: int = 72,
        lead_in: int = 4,
        cooldown: int = 10,
        speed_window: int = 5,
        min_hand_points: int = 8,
    ):
        self.start_speed, self.stop_speed = start_speed, stop_speed
        self.stop_patience, self.min_frames, self.max_frames = stop_patience, min_frames, max_frames
        self.lead_in, self.cooldown, self.speed_window = lead_in, cooldown, speed_window
        self.min_hand_points = min_hand_points
        self.reset()

    def reset(self) -> None:
        self.state = self.IDLE
        self._frames: List[np.ndarray] = []
        self._lead: deque = deque(maxlen=self.lead_in + 1)
        self._speeds: deque = deque(maxlen=self.speed_window)
        self._last_wrists: Optional[np.ndarray] = None
        self._slow = 0
        self._cool = 0
        self.dbg_motion = 0.0
        self.dbg_hands_raised = False
        self.dbg_hands_visible = False

    def _wrist_speed(self, feat: np.ndarray) -> float:
        wrists = feat[[WRIST_L, WRIST_R]]
        ok = wrists[:, 2] >= WRIST_CONF_THRESH
        speed = 0.0
        if self._last_wrists is not None and ok.any():
            speed = float(np.linalg.norm(wrists[ok, :2] - self._last_wrists[ok], axis=1).max())
        self._last_wrists = wrists[:, :2].copy()
        return speed

    @staticmethod
    def _waist_y(feat: np.ndarray) -> float:
        if feat[SHOULDER_L, 2] < CONF_THRESH or feat[SHOULDER_R, 2] < CONF_THRESH:
            return 0.88
        shoulders = (feat[SHOULDER_L, 1] + feat[SHOULDER_R, 1]) / 2.0
        hips = [feat[h, 1] for h in (HIP_L, HIP_R) if feat[h, 2] >= CONF_THRESH]
        return (shoulders + float(np.mean(hips))) / 2.0 if hips else min(0.92, shoulders + 0.25)

    def _plausible_hand(self, feat: np.ndarray, joints: List[int]) -> bool:
        pts = feat[joints]
        pts = pts[pts[:, 2] >= HAND_CONF_THRESH, :2]
        if len(pts) < self.min_hand_points:
            return False
        width, height = pts.max(0) - pts.min(0)
        return width <= HAND_MAX_SPREAD_X and height <= HAND_MAX_SPREAD_Y  # bigger = phantom hand

    def update(self, feat: np.ndarray) -> Optional[np.ndarray]:
        """Feed one (67, 7) frame. Returns a (T, 67, 7) segment when a sign ends."""
        self._lead.append(feat.copy())
        self._speeds.append(self._wrist_speed(feat))
        motion = float(np.mean(self._speeds))
        waist = self._waist_y(feat)
        raised = any(feat[w, 2] >= WRIST_CONF_THRESH and feat[w, 1] < waist for w in (WRIST_L, WRIST_R))
        visible = self._plausible_hand(feat, HAND_L) or self._plausible_hand(feat, HAND_R)
        self.dbg_motion, self.dbg_hands_raised, self.dbg_hands_visible = motion, raised, visible

        if self.state == self.COOLDOWN:
            self._cool -= 1
            if self._cool <= 0:
                self.state = self.IDLE
            return None
        if self.state == self.IDLE:
            if raised and visible and motion >= self.start_speed:
                self._frames = list(self._lead)
                self._slow = 0
                self.state = self.SIGNING
            return None

        self._frames.append(feat.copy())
        self._slow = self._slow + 1 if (motion < self.stop_speed or not (raised and visible)) else 0
        if self._slow >= self.stop_patience or len(self._frames) >= self.max_frames:
            return self.finish()
        return None

    def finish(self) -> Optional[np.ndarray]:
        """End the current sign now (also used for manual flush). None if too short."""
        seg = np.stack(self._frames) if len(self._frames) >= self.min_frames else None
        self._frames = []
        self._slow = 0
        self._cool = self.cooldown
        self.state = self.COOLDOWN
        return seg


class GlossBuffer:
    """Glosses for the sentence in progress (no immediate repeats) + finished sentences."""

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self._tokens: List[str] = []
        self._sentences: List[str] = []

    def add(self, label: str, confidence: float = 1.0) -> bool:
        token = label.strip().upper()
        if not token or self._tokens[-1:] == [token]:
            return False
        self._tokens.append(token)
        return True

    def flush(self) -> List[str]:
        tokens, self._tokens = self._tokens, []
        return tokens

    def add_translation(self, english: str) -> None:
        self._sentences.append(english)

    @property
    def current_gloss(self) -> List[str]:
        return list(self._tokens)

    @property
    def current_gloss_str(self) -> str:
        return " ".join(self._tokens)

    @property
    def is_active(self) -> bool:
        return bool(self._tokens)

    @property
    def size(self) -> int:
        return len(self._tokens)

    @property
    def translations(self) -> List[str]:
        return list(self._sentences)


class SentenceBoundaryDetector:
    """Reports "sentence over" once hands rest for `rest_frames_threshold` frames after a sign."""

    def __init__(
        self,
        rest_frames_threshold: int = SENTENCE_REST_FRAMES,
        min_signs: int = SENTENCE_MIN_SIGNS,
        motion_threshold: float = 0.004,
    ):
        self.rest_frames_threshold = rest_frames_threshold
        self.min_signs = min_signs
        self.motion_threshold = motion_threshold
        self.reset()

    def reset(self) -> None:
        self._armed = False
        self._rest = 0

    def notify_sign_added(self) -> None:
        self._armed = True
        self._rest = 0

    def update(self, hands_raised: bool, motion: float, gloss_size: int) -> bool:
        if not self._armed or gloss_size < self.min_signs:
            return False
        resting = not hands_raised or motion < self.motion_threshold
        self._rest = self._rest + 1 if resting else 0
        if self._rest < self.rest_frames_threshold:
            return False
        self.reset()
        return True


class AslOutputValidator:
    """Rejects LLM English that adds meaning the glosses don't contain.

    Every content word must trace back to a gloss (same word or a shared 4-letter
    stem); only function words may be added. Also: one sentence, bounded length,
    and a WH-gloss must produce a question.
    """

    FUNCTION_WORDS: ClassVar[frozenset] = frozenset(
        "a an the is are am was were be been do does did can will would to of and in on at "
        "for not with about have has had i you he she it we they my your his her its our "
        "their me him us them that this please what where how who why when".split()
    )
    WH_GLOSSES: ClassVar[frozenset] = frozenset({"HOW", "WHAT", "WHERE", "WHO", "WHY", "WHEN", "WHATFOR"})

    @staticmethod
    def _expand(word: str) -> List[str]:
        """Split a contraction into words: don't -> do not, I'm -> i (+ 'm is a helper)."""
        if "'" not in word:
            return [word]
        head, tail = word.split("'", 1)
        if tail == "t":  # n't
            return ["will" if head == "won" else ("can" if head == "can" else head[:-1]), "not"]
        return [head]

    @staticmethod
    def _traces(word: str, sources: set) -> bool:
        return word in sources or any(
            (len(src) >= 3 and (src.startswith(word[:4]) or word.startswith(src[:4])))
            or (len(src) >= 2 and word.startswith(src) and len(word) - len(src) <= 3)  # go -> going
            for src in sources
        )

    def validate(self, gloss_str: str, output_text: str) -> Tuple[bool, str]:
        text = (output_text or "").strip()
        if not text:
            return False, "empty output"
        glosses = gloss_str.upper().split()
        words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
        if len(words) > max(14, len(glosses) + 5):
            return False, "output too long"
        if len(re.findall(r"[.!?]", text)) > 1:
            return False, "more than one sentence"
        if self.WH_GLOSSES & set(glosses) and not text.endswith("?"):
            return False, "question sign but no question mark"
        sources = {part for g in glosses for part in re.split(r"[_\-]", g.lower()) if part}
        for word in words:
            for piece in self._expand(word):
                if piece and piece not in self.FUNCTION_WORDS and not self._traces(piece, sources):
                    return False, f"invented word '{piece}'"
        return True, "ok"


class AslFallbackNormalizer:
    """Deterministic rule-based ASL gloss -> English normalizer."""

    _PRONOUN_MAP = {
        "ME": "I", "I": "I", "MY": "my", "MINE": "mine",
        "YOU": "you", "YOUR": "your", "HE": "he", "SHE": "she",
        "WE": "we", "OUR": "our", "US": "us", "THEY": "they",
    }
    _QUESTION_WORDS = frozenset({"WHAT", "WHERE", "WHO", "WHY", "WHEN", "HOW", "WHATFOR"})
    _ADJECTIVES = frozenset({
        "FINE", "GOOD", "BAD", "HAPPY", "SAD", "TIRED", "SICK", "HUNGRY",
        "THIRSTY", "BUSY", "READY", "SORRY", "DEAF", "HEARING", "TALL", "SHORT",
        "HOT", "COLD", "COOL", "CUTE", "NICE", "WRONG", "RIGHT",
    })

    def normalize(self, gloss_tokens: List[str]) -> str:
        if not gloss_tokens:
            return ""
        toks = [t.strip().upper().replace(" ", "_") for t in gloss_tokens if t.strip()]
        is_q = any(t in self._QUESTION_WORDS for t in toks)

        # Common 2-3 token ASL idiomatic patterns (e.g. YOUR NAME WHAT -> What is your name?)
        if toks == ["YOUR", "NAME", "WHAT"] or toks == ["NAME", "YOU", "WHAT"]:
            return "What is your name?"
        if toks == ["HOW", "YOU"]:
            return "How are you?"
        if len(toks) == 2 and toks[0] in ("ME", "I") and toks[1] in self._ADJECTIVES:
            return f"I am {toks[1].lower().replace('_', ' ')}."
        if len(toks) == 2 and toks[0] == "YOU" and toks[1] in self._ADJECTIVES:
            return f"Are you {toks[1].lower().replace('_', ' ')}?" if is_q else f"You are {toks[1].lower().replace('_', ' ')}."
        if len(toks) == 2 and toks[0] in self._QUESTION_WORDS:
            q = toks[0].lower()
            noun = toks[1].lower().replace("_", " ")
            return f"{q.capitalize()} is the {noun}?"

        # Move trailing WH-word to front if present (ASL topic-comment -> English WH-fronting)
        if len(toks) >= 2 and toks[-1] in self._QUESTION_WORDS and toks[0] not in self._QUESTION_WORDS:
            wh = toks[-1].lower()
            rest = [self._PRONOUN_MAP.get(t, t.lower().replace("_", " ")) for t in toks[:-1]]
            copula = "are" if rest == ["you"] else "is"
            return f"{wh.capitalize()} {copula} {' '.join(rest)}?"

        parts = [self._PRONOUN_MAP.get(t, t.lower().replace("_", " ")) for t in toks]
        s = " ".join(parts)
        if s:
            s = s[0].upper() + s[1:]
        s = (s.rstrip(".!") + "?") if is_q else (s if s.endswith((".", "!", "?")) else s + ".")
        return s


OLLAMA_SYSTEM_PROMPT = """Rewrite ASL glosses as one natural English sentence.

The user message is a list of uppercase glosses, one per recognized sign, in ASL order
(ASL often puts the topic or time first and question words last). Reply with JSON only:
{"normalized_text": "<sentence>"}

- Use only the meaning of the glosses. You may add small grammar words (is, the, to, a, do), never new content.
- Exactly one sentence, capitalized and punctuated.
- WHO, WHAT, WHERE, WHEN, WHY or HOW means the sentence is a question ending in "?".

ME TIRED -> {"normalized_text": "I am tired."}
STORE ME GO -> {"normalized_text": "I am going to the store."}
NAME YOU WHAT -> {"normalized_text": "What is your name?"}
BATHROOM WHERE -> {"normalized_text": "Where is the bathroom?"}"""


class OllamaTranslator:
    """Async gloss-to-English translator with Ollama auto-detection and deterministic fallback."""

    def __init__(
        self,
        chat_url: str = DEFAULT_OLLAMA_CHAT_URL,
        tags_url: str = DEFAULT_OLLAMA_TAGS_URL,
        preferred_model: Optional[str] = None,
        timeout: float = 8.0,
    ):
        self.chat_url = chat_url
        self.tags_url = tags_url
        self.model: Optional[str] = preferred_model
        self.timeout = timeout
        self._available = False
        self._validator = AslOutputValidator()
        self._fallback = AslFallbackNormalizer()
        self.discover_model()

    def discover_model(self) -> bool:
        try:
            r = requests.get(self.tags_url, timeout=2.0)
            if not r.ok:
                self._available = False
                return False
            models = [
                m.get("name", "")
                for m in r.json().get("models", [])
                if "embed" not in m.get("name", "").lower()
            ]
            if not models:
                self._available = False
                return False
            for pref in PREFERRED_OLLAMA_MODELS:
                if pref in models:
                    self.model = pref
                    self._available = True
                    return True
            if self.model and self.model in models:
                self._available = True
                return True
            self.model = models[0]
            self._available = True
            return True
        except Exception:
            self._available = False
            return False

    def translate_sync(self, gloss_tokens: List[str]) -> Tuple[str, str]:
        """Returns (english_sentence, source='ollama'|'fallback')."""
        if not gloss_tokens:
            return "", "fallback"
        gloss_str = " ".join(t.upper() for t in gloss_tokens)
        if not self._available or not self.model:
            return self._fallback.normalize(gloss_tokens), "fallback"

        try:
            resp = requests.post(
                self.chat_url,
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": OLLAMA_SYSTEM_PROMPT},
                        {"role": "user", "content": gloss_str},
                    ],
                    "stream": False,
                },
                timeout=self.timeout,
            )
            if resp.ok:
                raw = resp.json().get("message", {}).get("content", "").strip()
                english = self._extract_text(raw, gloss_tokens)
                ok, _ = self._validator.validate(gloss_str, english)
                if ok:
                    return english, f"ollama:{self.model}"
        except Exception:
            pass

        return self._fallback.normalize(gloss_tokens), "fallback"

    def translate_async(
        self, gloss_tokens: List[str], callback: Callable[[str, str], None]
    ) -> None:
        def _worker() -> None:
            english, src = self.translate_sync(gloss_tokens)
            callback(english, src)

        threading.Thread(target=_worker, daemon=True).start()

    def _extract_text(self, raw: str, gloss_tokens: List[str]) -> str:
        if not raw:
            return self._fallback.normalize(gloss_tokens)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and "normalized_text" in parsed:
                return str(parsed["normalized_text"]).strip()
        except Exception:
            pass
        m = re.search(r'\{"normalized_text"\s*:\s*"([^"]+)"\}', raw)
        if m:
            return m.group(1).strip()
        if len(raw) < 120 and not raw.lstrip().startswith("{"):
            return raw.strip()
        return self._fallback.normalize(gloss_tokens)


if __name__ == "__main__":
    # Self-check: python -m ml_backend.pipeline.spotter_and_sentence
    from ml_backend.features.holistic_features import FEAT_DIM, NUM_KPTS

    v = AslOutputValidator()
    for gloss, english, expected in [
        ("ME HUNGRY", "I am hungry.", True),
        ("YOUR NAME WHAT", "What is your name?", True),
        ("ME GO STORE", "I am going to the store.", True),
        ("ME NOT LIKE", "I don't like it.", True),
        ("ME HUNGRY", "I am hungry and want pizza.", False),  # invented content
        ("WHERE BATHROOM", "Where is the bathroom.", False),  # question without ?
        ("ME FINE", "I'm fine. Thanks!", False),  # two sentences
    ]:
        ok, why = v.validate(gloss, english)
        assert ok == expected, (gloss, english, why)

    buf = GlossBuffer()
    assert buf.add("hello") and not buf.add("HELLO") and buf.add("you")
    assert buf.flush() == ["HELLO", "YOU"] and not buf.is_active

    det = SentenceBoundaryDetector(rest_frames_threshold=3)
    det.notify_sign_added()
    assert [det.update(False, 0.0, 1) for _ in range(3)] == [False, False, True]

    def frame(x: float) -> np.ndarray:  # body facing camera, right hand raised at height 0.4
        f = np.zeros((NUM_KPTS, FEAT_DIM), np.float32)
        f[SHOULDER_L, :3], f[SHOULDER_R, :3] = (0.4, 0.5, 1), (0.6, 0.5, 1)
        f[HIP_L, :3], f[HIP_R, :3] = (0.42, 0.9, 1), (0.58, 0.9, 1)
        f[WRIST_R, :3] = (x, 0.4, 1)
        for i, j in enumerate(HAND_R):
            f[j, :3] = (x + 0.005 * i, 0.35, 1)
        return f

    spotter = SignSpotter()
    still, moving = [0.5] * 10, [0.5 + 0.02 * i for i in range(20)]
    segments = [s for s in (spotter.update(frame(x)) for x in still + moving + [0.9] * 20) if s is not None]
    assert len(segments) == 1 and segments[0].shape[1:] == (NUM_KPTS, FEAT_DIM), [s.shape for s in segments]
    print("ok")
