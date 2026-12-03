"""
Ported from `kokoc30/Sign2Text-ASL-English` (`backend/new_Inference.py`, lines 1570-2258)
and adapted to the 67-node MediaPipe Holistic layout:
  - `SignSpotter`: Wrist-motion hysteresis + raised-hand posture gating + phantom-hand spread filter
  - `GlossBuffer`: Consecutive-duplicate-free gloss accumulator
  - `SentenceBoundaryDetector`: Fires sentence translation after ~1.5s of hands at rest
  - `AslOutputValidator`: Strict anti-hallucination guard for LLM gloss-to-English output
  - `AslFallbackNormalizer`: Deterministic offline ASL gloss -> English normalizer
  - `OllamaTranslator`: Non-blocking local Ollama LLM translator with auto-model discovery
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
    """Detects isolated/continuous word sign boundaries from 67-node Holistic features."""

    IDLE = "idle"
    SIGNING = "signing"
    COOLDOWN = "cooldown"
    MANUAL = "manual"

    def __init__(
        self,
        start_threshold: float = 0.007,
        stop_threshold: float = 0.003,
        stop_patience: int = 5,
        min_sign_frames: int = 8,
        max_sign_frames: int = 72,
        pre_frames: int = 4,
        cooldown_frames: int = 10,
        disp_window: int = 5,
        min_hand_kpts: int = 8,
    ):
        self.start_threshold = float(start_threshold)
        self.stop_threshold = float(stop_threshold)
        self.stop_patience = int(stop_patience)
        self.min_sign_frames = int(min_sign_frames)
        self.max_sign_frames = int(max_sign_frames)
        self.pre_frames = int(pre_frames)
        self.cooldown_frames = int(cooldown_frames)
        self.disp_window = int(disp_window)
        self.min_hand_kpts = int(min_hand_kpts)

        self._disp_hist: deque = deque(maxlen=self.disp_window)
        self._recent_feat: deque = deque(maxlen=self.pre_frames + 1)
        self._feat_buf: List[np.ndarray] = []
        self.reset()

    def reset(self) -> None:
        self.state = self.IDLE
        self._feat_buf.clear()
        self._low_count = 0
        self._cd_count = 0
        self._recent_feat.clear()
        self._disp_hist.clear()
        self._prev_wrist: Optional[np.ndarray] = None
        self.dbg_motion = 0.0
        self.dbg_hands_raised = False
        self.dbg_hands_visible = False

    def _wrist_xy(self, feat: np.ndarray) -> np.ndarray:
        return np.array(
            [feat[WRIST_L, 0], feat[WRIST_L, 1], feat[WRIST_R, 0], feat[WRIST_R, 1]],
            dtype=np.float32,
        )

    def _motion(self) -> float:
        return float(np.mean(list(self._disp_hist))) if len(self._disp_hist) >= 2 else 0.0

    def _hands_raised(self, feat: np.ndarray) -> bool:
        sh_ok = feat[SHOULDER_L, 2] >= CONF_THRESH and feat[SHOULDER_R, 2] >= CONF_THRESH
        if sh_ok:
            sh_y = (feat[SHOULDER_L, 1] + feat[SHOULDER_R, 1]) / 2.0
            hp_ok = feat[HIP_L, 2] >= CONF_THRESH or feat[HIP_R, 2] >= CONF_THRESH
            if hp_ok:
                hp_y = (feat[HIP_L, 1] + feat[HIP_R, 1]) / 2.0
                mid = (sh_y + hp_y) / 2.0
            else:
                mid = min(0.92, sh_y + 0.25)
        else:
            mid = 0.88

        return (feat[WRIST_L, 2] >= WRIST_CONF_THRESH and feat[WRIST_L, 1] < mid) or (
            feat[WRIST_R, 2] >= WRIST_CONF_THRESH and feat[WRIST_R, 1] < mid
        )

    def _hand_is_real(self, feat: np.ndarray, hand_idx: List[int]) -> bool:
        xs, ys = [], []
        for i in hand_idx:
            if feat[i, 2] >= HAND_CONF_THRESH:
                xs.append(float(feat[i, 0]))
                ys.append(float(feat[i, 1]))
        if len(xs) < self.min_hand_kpts:
            return False
        if (max(xs) - min(xs)) > HAND_MAX_SPREAD_X or (max(ys) - min(ys)) > HAND_MAX_SPREAD_Y:
            return False
        return True

    def _hands_visible(self, feat: np.ndarray) -> bool:
        return self._hand_is_real(feat, HAND_L) or self._hand_is_real(feat, HAND_R)

    def _posture_ok(self, feat: np.ndarray) -> bool:
        r = self._hands_raised(feat)
        v = self._hands_visible(feat)
        self.dbg_hands_raised = r
        self.dbg_hands_visible = v
        return r and v

    def manual_toggle(self) -> Optional[np.ndarray]:
        if self.state == self.MANUAL:
            return self._finalize()
        self._feat_buf = list(self._recent_feat)
        self.state = self.MANUAL
        return None

    def update(self, feat: np.ndarray) -> Optional[np.ndarray]:
        w = self._wrist_xy(feat)
        self._recent_feat.append(feat.copy())

        if self._prev_wrist is not None:
            lw_conf = feat[WRIST_L, 2]
            rw_conf = feat[WRIST_R, 2]
            if lw_conf >= WRIST_CONF_THRESH or rw_conf >= WRIST_CONF_THRESH:
                diffs = []
                if lw_conf >= WRIST_CONF_THRESH:
                    diffs.append(np.linalg.norm(w[0:2] - self._prev_wrist[0:2]))
                if rw_conf >= WRIST_CONF_THRESH:
                    diffs.append(np.linalg.norm(w[2:4] - self._prev_wrist[2:4]))
                self._disp_hist.append(float(max(diffs)))
            else:
                self._disp_hist.append(0.0)
        self._prev_wrist = w.copy()

        motion = self._motion()
        self.dbg_motion = motion
        posture = self._posture_ok(feat)

        if self.state == self.MANUAL:
            self._feat_buf.append(feat.copy())
            if len(self._feat_buf) >= 240:
                return self._finalize()
            return None

        if self.state == self.COOLDOWN:
            self._cd_count -= 1
            if self._cd_count <= 0:
                self.state = self.IDLE
            return None

        if self.state == self.IDLE:
            if motion >= self.start_threshold and posture:
                self._feat_buf = list(self._recent_feat)
                self._low_count = 0
                self.state = self.SIGNING
            return None

        if self.state == self.SIGNING:
            self._feat_buf.append(feat.copy())
            if len(self._feat_buf) >= self.max_sign_frames:
                return self._finalize()
            if motion < self.stop_threshold or not posture:
                self._low_count += 1
                if self._low_count >= self.stop_patience:
                    return self._finalize()
            else:
                self._low_count = 0
            return None

        return None

    def _finalize(self) -> Optional[np.ndarray]:
        seg = np.stack(self._feat_buf, axis=0) if self._feat_buf else None
        self._feat_buf.clear()
        self._low_count = 0
        self._cd_count = self.cooldown_frames
        self.state = self.COOLDOWN
        if seg is not None and seg.shape[0] >= self.min_sign_frames:
            return seg
        return None


class GlossBuffer:
    """Accumulates recognized ASL gloss tokens with consecutive deduplication."""

    def __init__(self):
        self._buffer: List[str] = []
        self._all_sentences: List[str] = []
        self._last_add_time: float = 0.0
        self._active: bool = False

    def add(self, label: str, confidence: float) -> bool:
        label_upper = label.strip().upper()
        if not label_upper:
            return False
        if self._buffer and self._buffer[-1] == label_upper:
            return False
        self._buffer.append(label_upper)
        self._last_add_time = time.time()
        self._active = True
        return True

    @property
    def current_gloss(self) -> List[str]:
        return list(self._buffer)

    @property
    def current_gloss_str(self) -> str:
        return " ".join(self._buffer)

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def size(self) -> int:
        return len(self._buffer)

    def flush(self) -> List[str]:
        tokens = list(self._buffer)
        self._buffer.clear()
        self._active = False
        return tokens

    def add_translation(self, english: str) -> None:
        self._all_sentences.append(english)

    @property
    def translations(self) -> List[str]:
        return list(self._all_sentences)

    def clear(self) -> None:
        self._buffer.clear()
        self._all_sentences.clear()
        self._active = False
        self._last_add_time = 0.0


class SentenceBoundaryDetector:
    """Fires a sentence boundary after hands rest following active signing."""

    def __init__(
        self,
        rest_frames_threshold: int = SENTENCE_REST_FRAMES,
        min_signs: int = SENTENCE_MIN_SIGNS,
        motion_threshold: float = 0.004,
    ):
        self.rest_frames_threshold = int(rest_frames_threshold)
        self.min_signs = int(min_signs)
        self.motion_threshold = float(motion_threshold)
        self.reset()

    def reset(self) -> None:
        self._rest_count = 0
        self._signing_detected = False

    def notify_sign_added(self) -> None:
        self._signing_detected = True
        self._rest_count = 0

    def update(self, hands_raised: bool, motion: float, gloss_size: int) -> bool:
        if not self._signing_detected or gloss_size < self.min_signs:
            return False
        at_rest = (not hands_raised) or (motion < self.motion_threshold)
        if at_rest:
            self._rest_count += 1
        else:
            self._rest_count = 0
        if self._rest_count >= self.rest_frames_threshold:
            self._rest_count = 0
            self._signing_detected = False
            return True
        return False


class AslOutputValidator:
    """Strict anti-hallucination validator ported from Sign2Text."""

    _QUESTION_SIGNS: ClassVar[frozenset] = frozenset(
        {"HOW", "WHAT", "WHERE", "WHO", "WHY", "WHEN", "WHATFOR"}
    )
    _CONTRACTIONS: ClassVar[Dict[str, List[str]]] = {
        "i'm": ["i", "am"], "i've": ["i", "have"], "i'll": ["i", "will"],
        "i'd": ["i", "would"], "you're": ["you", "are"], "you've": ["you", "have"],
        "you'll": ["you", "will"], "he's": ["he", "is"], "she's": ["she", "is"],
        "it's": ["it", "is"], "we're": ["we", "are"], "we've": ["we", "have"],
        "they're": ["they", "are"], "that's": ["that", "is"], "can't": ["can", "not"],
        "won't": ["will", "not"], "don't": ["do", "not"], "doesn't": ["does", "not"],
        "didn't": ["did", "not"], "isn't": ["is", "not"], "aren't": ["are", "not"],
    }

    def __init__(self):
        self._helper_words = frozenset({
            "is", "are", "am", "was", "were", "be", "been",
            "the", "a", "an", "do", "does", "did", "can", "will", "would",
            "what", "where", "how", "who", "why", "when",
            "to", "of", "and", "in", "on", "at", "for", "not", "with", "about",
            "have", "has", "had",
            "i", "you", "he", "she", "it", "we", "they",
            "my", "your", "his", "her", "its", "our", "their",
            "me", "him", "us", "them", "that", "this", "please",
        })

    def validate(self, gloss_str: str, output_text: str) -> Tuple[bool, str]:
        if not output_text or not output_text.strip():
            return False, "empty output"

        gloss_tokens = [t.upper() for t in gloss_str.split() if t.strip()]
        output_words = output_text.strip().split()

        if len(output_words) > max(14, len(gloss_tokens) + 5):
            return False, "output too expanded"

        punct_count = len(re.findall(r"[.!?]", output_text))
        if punct_count > 1:
            return False, "multiple sentences"

        if any(t in self._QUESTION_SIGNS for t in gloss_tokens) and not output_text.strip().endswith("?"):
            return False, "missing question mark"

        input_lookup = set()
        for tok in gloss_tokens:
            for part in tok.lower().replace("_", " ").replace("-", " ").split():
                input_lookup.add(part)

        for raw_word in output_words:
            base = re.sub(r"[^a-z']+", "", raw_word.lower())
            for word in self._CONTRACTIONS.get(base, [base]):
                if not word or word in self._helper_words or word in input_lookup:
                    continue
                pfx = word[:4] if len(word) >= 4 else word
                if any(
                    tok == pfx or tok.startswith(pfx) or pfx in tok
                    for tok in input_lookup
                    if len(tok) >= 3
                ):
                    continue
                return False, f"invented word '{word}'"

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


OLLAMA_SYSTEM_PROMPT = """You are a strict ASL gloss-to-English sentence normalizer. Do not act as a chatbot.
INPUT: Uppercase ASL gloss tokens representing individual signs (e.g. "ME HUNGRY" or "YOUR NAME WHAT").
OUTPUT: Respond ONLY with JSON: {"normalized_text": "Your single natural grammatical English sentence."}
Rules:
1. Convert ASL gloss grammar into natural English grammar using ONLY the meaning of the input words. Do NOT invent unrelated objects or facts.
2. One short sentence maximum, properly capitalized and punctuated.
3. If input has HOW, WHAT, WHERE, WHO, WHY, or WHEN, output MUST end with "?".
4. Allowed grammar helpers: is, are, am, the, a, an, do, to, and, I, you, my, your.

EXAMPLES:
Input: ME HUNGRY
Output: {"normalized_text": "I am hungry."}

Input: ME HUNGRY WANT EAT
Output: {"normalized_text": "I am hungry and want to eat."}

Input: HOW YOU
Output: {"normalized_text": "How are you?"}

Input: YOUR NAME WHAT
Output: {"normalized_text": "What is your name?"}

Input: WHERE BATHROOM
Output: {"normalized_text": "Where is the bathroom?"}"""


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
