"""Microphone capture and speaker playback built on sounddevice.

- MicStream: 16 kHz mono, fixed 512-sample blocks (ideal for Silero VAD). Always
  computes an input level for the UI meter, pushes frames to a queue for the VAD
  worker, and accumulates an "utterance" buffer while recording is enabled.
- SpeakerStream: 24 kHz mono playback (Orpheus' native rate) with a thread-safe
  buffer that can be flushed instantly for barge-in / interruption.
"""
from __future__ import annotations

import queue
import threading
from typing import List, Optional

import numpy as np
import sounddevice as sd

MIC_RATE = 16000
MIC_BLOCK = 512  # 32 ms @ 16 kHz — Silero VAD expects exactly this many samples
SPK_RATE = 24000


class MicStream:
    def __init__(self, device: Optional[int] = None, rate: int = MIC_RATE):
        self.device = device
        self.rate = rate
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()
        self._recording = False
        self._utterance: List[np.ndarray] = []
        self.level = 0.0  # latest RMS, ~0..1
        self.frames_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=64)

    def _callback(self, indata, frames, time_info, status):  # noqa: ARG002
        mono = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-9)
        # Light smoothing so the meter doesn't jitter.
        self.level = 0.6 * self.level + 0.4 * min(1.0, rms * 4.0)
        try:
            self.frames_q.put_nowait(mono)
        except queue.Full:
            try:
                self.frames_q.get_nowait()
                self.frames_q.put_nowait(mono)
            except queue.Empty:
                pass
        if self._recording:
            with self._lock:
                self._utterance.append(mono)

    def start(self):
        if self._stream:
            return
        self._stream = sd.InputStream(
            samplerate=self.rate,
            blocksize=MIC_BLOCK,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    # -- recording ---------------------------------------------------------- #
    def start_recording(self):
        with self._lock:
            self._utterance = []
            self._recording = True

    def stop_recording(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            data = (
                np.concatenate(self._utterance)
                if self._utterance
                else np.zeros(0, dtype=np.float32)
            )
            self._utterance = []
        return data.astype(np.float32)

    @property
    def recording(self) -> bool:
        return self._recording


class SpeakerStream:
    def __init__(self, device: Optional[int] = None, rate: int = SPK_RATE):
        self.device = device
        self.rate = rate
        self._stream: Optional[sd.OutputStream] = None
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)

    def _callback(self, outdata, frames, time_info, status):  # noqa: ARG002
        with self._lock:
            n = min(frames, len(self._buf))
            if n > 0:
                outdata[:n, 0] = self._buf[:n]
                self._buf = self._buf[n:]
            if n < frames:
                outdata[n:, 0] = 0.0

    def start(self):
        if self._stream:
            return
        self._stream = sd.OutputStream(
            samplerate=self.rate,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def play(self, pcm: np.ndarray):
        """Append float32 [-1, 1] mono samples at 24 kHz to the playback buffer."""
        if pcm is None or len(pcm) == 0:
            return
        with self._lock:
            self._buf = np.concatenate([self._buf, pcm.astype(np.float32)])

    def clear(self):
        """Flush immediately — used for barge-in / interruption."""
        with self._lock:
            self._buf = np.zeros(0, dtype=np.float32)

    def pending_samples(self) -> int:
        with self._lock:
            return len(self._buf)

    @property
    def is_playing(self) -> bool:
        return self.pending_samples() > 0


def list_devices():
    """Return input/output device lists for the settings UI."""
    inputs, outputs = [], []
    try:
        for idx, d in enumerate(sd.query_devices()):
            entry = {"index": idx, "name": d["name"]}
            if d["max_input_channels"] > 0:
                inputs.append(entry)
            if d["max_output_channels"] > 0:
                outputs.append(entry)
    except Exception:  # noqa: BLE001
        pass
    return {"input": inputs, "output": outputs}
