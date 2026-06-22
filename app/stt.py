"""Speech-to-text via faster-whisper.

Defaults to CPU (int8) because this machine's Blackwell GPU is busy serving the
LLM + Orpheus and older CTranslate2 CUDA builds may not support sm_120. The
device is configurable; if CUDA init fails we fall back to CPU automatically.
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from .audio_io import MIC_RATE


class STT:
    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: Optional[str] = "en",
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language or None
        self._model = None
        self._lock = threading.Lock()
        self.status = "not-loaded"

    def _ensure(self):
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        with self._lock:
            if self._model is not None:
                return
            try:
                self._model = WhisperModel(
                    self.model_size, device=self.device, compute_type=self.compute_type
                )
                self.status = f"loaded ({self.device}/{self.compute_type})"
            except Exception as exc:  # noqa: BLE001 — fall back to CPU
                if self.device != "cpu":
                    self._model = WhisperModel(
                        self.model_size, device="cpu", compute_type="int8"
                    )
                    self.device, self.compute_type = "cpu", "int8"
                    self.status = f"loaded (cpu fallback; {exc.__class__.__name__})"
                else:
                    self.status = f"error: {exc}"
                    raise

    def transcribe(self, audio_f32_16k: np.ndarray) -> str:
        if audio_f32_16k is None or len(audio_f32_16k) < MIC_RATE // 4:
            return ""  # shorter than ~0.25 s -> nothing useful
        self._ensure()
        segments, _info = self._model.transcribe(
            audio_f32_16k.astype(np.float32),
            language=self.language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    def warmup(self):
        """Load the model and run a tiny transcription so the first real turn is fast."""
        try:
            self._ensure()
            self.transcribe(np.zeros(MIC_RATE // 2, dtype=np.float32))
        except Exception:  # noqa: BLE001
            pass
