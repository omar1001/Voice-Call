"""Voice-activity detection (Silero) plus a small endpointing state machine.

`VAD.prob(frame)` returns the speech probability for one 512-sample / 32 ms frame.
`SpeechTracker` turns a stream of those probabilities into "speech started" /
"speech ended" events with a minimum-speech gate (so brief noise is ignored) and
a minimum-silence gate (so natural pauses don't end your turn too early).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .audio_io import MIC_BLOCK, MIC_RATE

FRAME_MS = 1000.0 * MIC_BLOCK / MIC_RATE  # 32 ms


class VAD:
    def __init__(self):
        self._model = None
        self._torch = None

    def _ensure(self):
        if self._model is not None:
            return
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()

    def reset(self):
        if self._model is not None:
            try:
                self._model.reset_states()
            except Exception:  # noqa: BLE001
                pass

    def prob(self, frame: np.ndarray) -> float:
        self._ensure()
        if len(frame) != MIC_BLOCK:
            # Pad/trim to the exact size Silero requires.
            if len(frame) < MIC_BLOCK:
                frame = np.pad(frame, (0, MIC_BLOCK - len(frame)))
            else:
                frame = frame[:MIC_BLOCK]
        t = self._torch.from_numpy(frame.astype(np.float32))
        with self._torch.no_grad():
            return float(self._model(t, MIC_RATE).item())

    def warmup(self):
        try:
            self._ensure()
            self.prob(np.zeros(MIC_BLOCK, dtype=np.float32))
            self.reset()
        except Exception:  # noqa: BLE001
            pass


class SpeechTracker:
    """Edge-detect speech start/end from a stream of per-frame probabilities."""

    def __init__(self, threshold: float, min_speech_ms: float, min_silence_ms: float):
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms
        self.in_speech = False
        self._speech_run = 0.0
        self._silence_run = 0.0

    def reset(self):
        self.in_speech = False
        self._speech_run = 0.0
        self._silence_run = 0.0

    def start_speech(self):
        """Force the tracker into the speaking state (e.g. right after a barge-in)."""
        self.in_speech = True
        self._speech_run = 0.0
        self._silence_run = 0.0

    def feed(self, prob: float) -> Optional[str]:
        """Return 'start', 'end', or None for this frame."""
        voiced = prob >= self.threshold
        if not self.in_speech:
            if voiced:
                self._speech_run += FRAME_MS
                if self._speech_run >= self.min_speech_ms:
                    self.in_speech = True
                    self._silence_run = 0.0
                    return "start"
            else:
                self._speech_run = 0.0
        else:
            if not voiced:
                self._silence_run += FRAME_MS
                if self._silence_run >= self.min_silence_ms:
                    self.in_speech = False
                    self._speech_run = 0.0
                    return "end"
            else:
                self._silence_run = 0.0
        return None
