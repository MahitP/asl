#!/usr/bin/env python3
"""
Unified ASL Signed-to-Spoken ML Backend (`translate/ml_backend/server.py`).

Serves both:
  1. Phase 1 — Fingerspelling letters (`A–Z` including dynamic `J` & `Z`; space and
     delete are UI commands) via `TemporalLetterNet` + `LetterRecognitionEngine`.
  2. Phase 2 — Isolated & Continuous ASL Words + Natural English Sentences via
     `SignSpotter` + `SignGCNTransformer` (CTR-GCN + Transformer) + `OllamaTranslator`.

Endpoints:
  - GET  /health           -> loaded model status, classes, Ollama availability, device
  - POST /reload           -> hot-reload latest checkpoints without restarting server
  - POST /analyze_video    -> run offline/uploaded `.mp4` through MediaPipe Hands/Holistic
                              (supports both tightly cropped hand videos AND full upper-body videos!)
  - WS   /ws/recognize     -> low-latency browser MediaPipe landmark stream (<1ms transport)
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from ml_backend.features.hand_features import extract_hand_sequence_features
from ml_backend.features.holistic_features import (
    HolisticFrameFeatureExtractor,
    pack_holistic_67,
)
from ml_backend.models.letter_net import LoadedLetterModel, load_letter_checkpoint
from ml_backend.models.sign_gcn_transformer import (
    SignGCNTransformer,
    classify_holistic_segment,
    load_word_checkpoint,
)
from ml_backend.pipeline.letter_engine import LetterRecognitionEngine
from ml_backend.pipeline.spotter_and_sentence import (
    GlossBuffer,
    OllamaTranslator,
    SentenceBoundaryDetector,
    SignSpotter,
)

torch.set_num_threads(2)
cv2.setNumThreads(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("asl_ml_backend")

BACKEND_DIR = Path(__file__).resolve().parent
CKPT_DIR = BACKEND_DIR / "checkpoints"
LETTER_CKPT_PATH = CKPT_DIR / "letter_net_best.pt"
WORD_CKPT_PATH = CKPT_DIR / "word_gcn_best.pt"


from ml_backend.device import select_device  # noqa: E402  (MPS, CUDA/ROCm, DirectML, CPU)


class ModelRegistry:
    """Holds cached GPU/MPS models and supports live hot-reloading after training."""

    def __init__(self) -> None:
        self.device = select_device()
        self.letter_model: Optional[LoadedLetterModel] = None
        self.letter_mtime: float = 0.0

        self.word_model: Optional[SignGCNTransformer] = None
        self.word_l2i: Dict[str, int] = {}
        self.word_i2l: Dict[int, str] = {}
        self.word_cfg: Dict[str, Any] = {}
        self.word_mtime: float = 0.0

        self.translator = OllamaTranslator()
        self.reload_if_updated(force=True)

    def reload_if_updated(self, force: bool = False) -> Dict[str, Any]:
        if LETTER_CKPT_PATH.exists():
            mtime = LETTER_CKPT_PATH.stat().st_mtime
            if force or mtime > self.letter_mtime or self.letter_model is None:
                try:
                    self.letter_model = load_letter_checkpoint(
                        LETTER_CKPT_PATH, device=self.device
                    )
                    self.letter_mtime = mtime
                    logger.info(
                        f"Loaded Phase 1 Letter checkpoint ({len(self.letter_model.labels)} classes) on {self.device}"
                    )
                except Exception as exc:
                    logger.error(f"Failed loading letter checkpoint: {exc}")

        if WORD_CKPT_PATH.exists():
            mtime = WORD_CKPT_PATH.stat().st_mtime
            if force or mtime > self.word_mtime or self.word_model is None:
                try:
                    m, l2i, i2l, cfg = load_word_checkpoint(
                        WORD_CKPT_PATH, device=self.device
                    )
                    self.word_model = m
                    self.word_l2i = l2i
                    self.word_i2l = i2l
                    self.word_cfg = cfg
                    self.word_mtime = mtime
                    logger.info(
                        f"Loaded Phase 2 Word CTR-GCN checkpoint ({len(l2i)} words) on {self.device}"
                    )
                except Exception as exc:
                    logger.error(f"Failed loading word checkpoint: {exc}")

        self.translator.discover_model()
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "device": str(self.device),
            "letter_model": {
                "loaded": self.letter_model is not None,
                "num_classes": len(self.letter_model.labels) if self.letter_model else 0,
                "labels": self.letter_model.labels if self.letter_model else [],
            },
            "word_model": {
                "loaded": self.word_model is not None,
                "num_classes": len(self.word_l2i),
                "sample_glosses": sorted(list(self.word_l2i.keys()))[:25],
            },
            "ollama": {
                "available": self.translator._available,
                "model": self.translator.model,
            },
        }


registry = ModelRegistry()

app = FastAPI(title="Sign Translate ASL Recognition Engine", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    registry.reload_if_updated(force=False)
    return registry.status()


@app.post("/reload")
def reload_models() -> Dict[str, Any]:
    return registry.reload_if_updated(force=True)


def _landmarks_dict_to_21x3(hand_lms: Optional[List[Dict[str, float]]]) -> Optional[np.ndarray]:
    if not hand_lms or len(hand_lms) != 21:
        return None
    arr = np.zeros((21, 3), dtype=np.float32)
    for i, pt in enumerate(hand_lms):
        arr[i, 0] = float(pt.get("x", 0.0))
        arr[i, 1] = float(pt.get("y", 0.0))
        arr[i, 2] = float(pt.get("z", 0.0))
    if np.allclose(arr[:, :2], 0.0):
        return None
    return arr


UNKNOWN_SIGN_MESSAGE = "I don't know this sign. Try fingerspelling it."
UNSURE_MAX_CONF = 0.45   # below this top score, a close runner-up means "unsure"
UNSURE_MIN_MARGIN = 0.10  # minimum gap between the top two words to trust the top one


class WordRecognitionSession:
    """Per-WebSocket session for Phase 2 Word + Sentence recognition."""

    def __init__(self, reg: ModelRegistry, conf_threshold: float = 0.25):
        self.reg = reg
        self.conf_threshold = conf_threshold
        self.feat_ext = HolisticFrameFeatureExtractor()
        self.spotter = SignSpotter()
        self.gloss_buf = GlossBuffer()
        self.sentence_det = SentenceBoundaryDetector()
        self.last_sentence: str = ""
        self.last_source: str = ""
        self.raw_label: Optional[str] = None
        self.raw_conf: float = 0.0
        # Unknown-sign feedback: a sign was detected (SignSpotter emitted a segment)
        # but the word model is not confident which word it is.
        self.unknown_sign: bool = False
        self.unknown_count: int = 0
        self.top5: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.feat_ext.reset()
        self.spotter.reset()
        self.gloss_buf.clear()
        self.sentence_det.reset()
        self.last_sentence = ""
        self.last_source = ""
        self.raw_label = None
        self.raw_conf = 0.0
        self.unknown_sign = False
        self.unknown_count = 0
        self.top5 = []

    @property
    def transcript(self) -> str:
        sentences = list(self.gloss_buf.translations)
        if self.gloss_buf.current_gloss_str:
            sentences.append(f"[{self.gloss_buf.current_gloss_str}]")
        return " ".join(sentences)

    def process_holistic(
        self,
        pose_lms: Optional[List],
        face_lms: Optional[List],
        left_hand_lms: Optional[List],
        right_hand_lms: Optional[List],
    ) -> Dict[str, Any]:
        if self.reg.word_model is None:
            return {
                "event": "word_model_not_loaded",
                "mode": "words",
                "spotter_state": "idle",
                "gloss_tokens": [],
                "transcript": "",
            }

        packed = pack_holistic_67(pose_lms, face_lms, left_hand_lms, right_hand_lms)
        feat = self.feat_ext.process_packed(packed)
        segment = self.spotter.update(feat)

        event = "tracking"
        if segment is not None:
            event = self._classify_segment(segment)

        # Check sentence boundary when hands return to rest
        if self.gloss_buf.is_active:
            if self.sentence_det.update(
                hands_raised=self.spotter.dbg_hands_raised,
                motion=self.spotter.dbg_motion,
                gloss_size=self.gloss_buf.size,
            ):
                tokens = self.gloss_buf.flush()
                if tokens:
                    english, src = self.reg.translator.translate_sync(tokens)
                    self.gloss_buf.add_translation(english)
                    self.last_sentence = english
                    self.last_source = src
                    event = "sentence_completed"
                self.sentence_det.reset()

        return self._snapshot(event)

    def flush_now(self) -> Dict[str, Any]:
        manual_seg = self.spotter.finish() if self.spotter.state == SignSpotter.SIGNING else None
        if manual_seg is not None:
            self._classify_segment(manual_seg)
        tokens = self.gloss_buf.flush()
        if tokens:
            english, src = self.reg.translator.translate_sync(tokens)
            self.gloss_buf.add_translation(english)
            self.last_sentence = english
            self.last_source = src
            self.sentence_det.reset()
            return self._snapshot("sentence_completed")
        return self._snapshot("flushed")

    def _classify_segment(self, segment: np.ndarray) -> str:
        mf = int(self.reg.word_cfg.get("max_frames", 64))
        probs = classify_holistic_segment(
            self.reg.word_model, segment, max_frames=mf, device=self.reg.device,
            temperature=float(self.reg.word_cfg.get("temperature", 1.0)),
        )
        k = min(5, len(self.reg.word_i2l))
        tv, ti = probs.topk(k)
        self.top5 = [
            {
                "label": self.reg.word_i2l.get(int(idx.item()), "?"),
                "confidence": round(float(val.item()), 4),
            }
            for val, idx in zip(tv, ti)
        ]
        self.raw_label = self.top5[0]["label"]
        self.raw_conf = self.top5[0]["confidence"]

        # Also treat a near-tie between the top two words as "unsure", even when the
        # top score clears the threshold (e.g. 30% vs 28% is a coin flip).
        second = self.top5[1]["confidence"] if len(self.top5) > 1 else 0.0
        ambiguous = self.raw_conf < UNSURE_MAX_CONF and (self.raw_conf - second) < UNSURE_MIN_MARGIN

        if self.raw_conf >= self.conf_threshold and not ambiguous:
            self.unknown_sign = False
            added = self.gloss_buf.add(self.raw_label, self.raw_conf)
            if added:
                self.sentence_det.notify_sign_added()
            return "sign_accepted"
        self.unknown_sign = True
        self.unknown_count += 1
        return "sign_unknown"

    def _snapshot(self, event: str) -> Dict[str, Any]:
        return {
            "event": event,
            "mode": "words",
            "spotter_state": self.spotter.state,
            "motion": round(self.spotter.dbg_motion, 5),
            "hands_visible": self.spotter.dbg_hands_visible,
            "raw_word": self.raw_label,
            "confidence": self.raw_conf,
            "top5": self.top5,
            "unknown_sign": self.unknown_sign,
            "unknown_message": UNKNOWN_SIGN_MESSAGE if self.unknown_sign else "",
            "unknown_count": self.unknown_count,
            "gloss_tokens": self.gloss_buf.current_gloss,
            "sentences": self.gloss_buf.translations,
            "last_sentence": self.last_sentence,
            "translation_source": self.last_source,
            "transcript": self.transcript,
        }


@app.websocket("/ws/recognize")
async def ws_recognize(websocket: WebSocket) -> None:
    await websocket.accept()
    registry.reload_if_updated(force=False)

    letter_engine = LetterRecognitionEngine(loaded_model=registry.letter_model)
    word_session = WordRecognitionSession(reg=registry)
    active_mode = "letters"

    await websocket.send_json(
        {
            "event": "connected",
            "mode": active_mode,
            **registry.status(),
        }
    )

    try:
        while True:
            raw_msg = await websocket.receive_text()
            msg = json.loads(raw_msg)
            msg_type = msg.get("type", "frame")

            if msg_type == "set_mode":
                active_mode = msg.get("mode", "letters")
                registry.reload_if_updated(force=False)
                if letter_engine.model is not registry.letter_model and registry.letter_model:
                    letter_engine.set_model(registry.letter_model)
                await websocket.send_json(
                    {"event": "mode_changed", "mode": active_mode, **registry.status()}
                )
                continue

            if msg_type == "command":
                cmd = msg.get("command")
                if cmd == "clear":
                    letter_engine.reset()
                    word_session.reset()
                    await websocket.send_json(
                        {"event": "cleared", "mode": active_mode, "transcript": "", "current_word": ""}
                    )
                elif cmd == "backspace" and active_mode == "letters":
                    await websocket.send_json(letter_engine.backspace())
                elif cmd == "space" and active_mode == "letters":
                    await websocket.send_json(letter_engine.commit_space())
                elif cmd == "flush" and active_mode == "words":
                    await websocket.send_json(await asyncio.to_thread(word_session.flush_now))
                continue

            if msg_type == "frame":
                if letter_engine.model is None and registry.letter_model is not None:
                    letter_engine.set_model(registry.letter_model)

                pose_lms = msg.get("poseLandmarks")
                face_lms = msg.get("faceLandmarks")
                left_lms = msg.get("leftHandLandmarks")
                right_lms = msg.get("rightHandLandmarks")
                frame_w = float(msg.get("width") or 1280.0)
                frame_h = float(msg.get("height") or 720.0)
                aspect = frame_w / max(frame_h, 1.0)

                if active_mode == "letters":
                    # Prefer dominant right hand; fall back to left hand (canonicalized)
                    rh = _landmarks_dict_to_21x3(right_lms)
                    lh = _landmarks_dict_to_21x3(left_lms)
                    if rh is not None:
                        res = letter_engine.process_hand_frame(
                            rh, is_left_hand=False, aspect_ratio=aspect
                        )
                    elif lh is not None:
                        res = letter_engine.process_hand_frame(
                            lh, is_left_hand=True, aspect_ratio=aspect
                        )
                    else:
                        res = letter_engine.process_hand_frame(None)
                    await websocket.send_json(res)
                else:
                    res = await asyncio.to_thread(
                        word_session.process_holistic,
                        pose_lms,
                        face_lms,
                        left_lms,
                        right_lms,
                    )
                    await websocket.send_json(res)

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning(f"WebSocket closed with error: {exc}")


@app.post("/analyze_video")
async def analyze_video(
    file: UploadFile = File(...),
    mode: str = Form("letters"),
) -> Dict[str, Any]:
    """
    Direct video file analyzer supporting BOTH tightly cropped hand videos
    (via standalone MediaPipe Hands) AND full upper-body videos (via MediaPipe Holistic)!
    """
    registry.reload_if_updated(force=False)
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames_bgr: List[np.ndarray] = []
        while len(frames_bgr) < 450:
            ok, frame = cap.read()
            if not ok:
                break
            frames_bgr.append(frame)
        cap.release()

        if not frames_bgr:
            return {"error": "Could not decode video frames", "transcript": ""}

        import mediapipe as mp

        if mode == "letters":
            if registry.letter_model is None:
                return {"error": "Letter model not loaded yet", "transcript": ""}

            mp_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            extracted_seq: List[np.ndarray] = []
            engine = LetterRecognitionEngine(loaded_model=registry.letter_model)
            sim_t = 0.0
            dt = 1.0 / max(fps, 10.0)
            vid_h, vid_w = frames_bgr[0].shape[:2]
            vid_aspect = float(vid_w) / max(float(vid_h), 1.0)
            for bgr in frames_bgr:
                sim_t += dt
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                res = mp_hands.process(rgb)
                if res.multi_hand_landmarks:
                    hlm = res.multi_hand_landmarks[0]
                    pts = np.array(
                        [[lm.x, lm.y, lm.z] for lm in hlm.landmark], dtype=np.float32
                    )
                    extracted_seq.append(pts)
                    engine.process_hand_frame(
                        pts, is_left_hand=False, aspect_ratio=vid_aspect, now=sim_t
                    )
                else:
                    engine.process_hand_frame(None, now=sim_t)
            mp_hands.close()

            # If clip was a single isolated letter video (e.g. J or Z clip where
            # static start/end frames show I or D around the dynamic trajectory),
            # prioritize high-confidence full-clip sequence classification!
            clip_top5 = []
            if extracted_seq:
                seq_feat = extract_hand_sequence_features(
                    extracted_seq,
                    is_left_hand=False,
                    target_len=registry.letter_model.window_size,
                    aspect_ratio=vid_aspect,
                    feature_version=getattr(registry.letter_model, "feature_version", 1),
                )
                best_l, best_p, top5 = registry.letter_model.predict_sequence(seq_feat)
                best_u = best_l.upper()
                clip_top5 = [
                    {"label": k.upper(), "confidence": round(float(v), 4)}
                    for k, v in top5
                ]
                cur_t = engine.full_transcript.replace(" ", "")
                if not cur_t and best_p >= 0.45 and best_u != "NOTHING":
                    engine.current_word = best_u
                elif (
                    best_u == "J"
                    and best_p >= 0.75
                    and cur_t
                    and set(cur_t).issubset({"I", "J"})
                ):
                    engine.committed_words.clear()
                    engine.current_word = "J"
                elif (
                    best_u == "Z"
                    and best_p >= 0.75
                    and cur_t
                    and set(cur_t).issubset({"D", "X", "Z"})
                ):
                    engine.committed_words.clear()
                    engine.current_word = "Z"

            return {
                "mode": "letters",
                "frames": len(frames_bgr),
                "transcript": engine.full_transcript,
                "top5": clip_top5,
            }

        # Word / Sentence mode on uploaded video
        if registry.word_model is None:
            return {"error": "Word model not loaded yet", "transcript": ""}

        holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        session = WordRecognitionSession(reg=registry, conf_threshold=0.20)
        all_feats: List[np.ndarray] = []

        for bgr in frames_bgr:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)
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
            packed = pack_holistic_67(pose_l, face_l, lh_l, rh_l)
            all_feats.append(session.feat_ext.process_packed(packed))
            seg = session.spotter.update(all_feats[-1])
            if seg is not None:
                session._classify_segment(seg)
        holistic.close()

        # If clip is a pre-trimmed isolated single-word video (like a WLASL clip),
        # classify the whole clip directly if SignSpotter didn't emit a completed segment!
        if not session.gloss_buf.current_gloss and not session.gloss_buf.translations and len(all_feats) >= 6:
            seg_all = np.stack(all_feats, axis=0)
            session._classify_segment(seg_all)

        raw_glosses = list(session.gloss_buf.current_gloss)
        final_snap = session.flush_now()
        return {
            "mode": "words",
            "frames": len(frames_bgr),
            "transcript": final_snap.get("last_sentence") or final_snap.get("transcript", ""),
            "gloss_tokens": raw_glosses,
            "top5": final_snap.get("top5", []),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8910)
