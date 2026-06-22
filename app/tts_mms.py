"""Multilingual TTS via Meta's MMS (VITS) through 🤗 transformers.

Reliable, dependency-light (no torchcodec/FFmpeg): each language is a small
`facebook/mms-tts-<iso3>` model downloaded on first use. Used for Arabic and
other non-English languages where Orpheus doesn't apply. Output is resampled to
24 kHz to match the speaker stream.

Note: MMS voices are clear but single-speaker and less emotive than Orpheus —
that's the trade-off for a robust local Arabic voice.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterator, Optional

import numpy as np

from .audio_io import SPK_RATE
from .llm import clean_for_speech, has_speech

# our language code -> MMS ISO 639-3 model code
LANG2MMS = {
    "ar": "ara", "en": "eng", "fr": "fra", "de": "deu", "es": "spa",
    "tr": "tur", "hi": "hin", "ur": "urd", "fa": "pes", "ru": "rus",
    "it": "ita", "pt": "por", "id": "ind",
}


class MmsTTS:
    def __init__(self, device: Optional[str] = None):
        self._device = device
        self.dev = None
        self._cache: Dict[str, tuple] = {}
        self.status = "not-loaded"

    def _ensure(self, language: str):
        code = LANG2MMS.get((language or "ar").lower(), "ara")
        if code in self._cache:
            return self._cache[code]
        import torch
        from transformers import AutoTokenizer, VitsModel

        self.dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        name = f"facebook/mms-tts-{code}"
        try:
            model = VitsModel.from_pretrained(name).to(self.dev).eval()
        except Exception:  # noqa: BLE001 — GPU issue -> CPU
            model = VitsModel.from_pretrained(name).to("cpu").eval()
            self.dev = "cpu"
        tok = AutoTokenizer.from_pretrained(name)
        self._cache[code] = (model, tok, torch)
        self.status = f"loaded ({self.dev}, {code})"
        return self._cache[code]

    def synthesize(
        self,
        text: str,
        language: Optional[str] = "ar",
        stop_flag: Optional[Callable[[], bool]] = None,
        **_ignored,
    ) -> Iterator[np.ndarray]:
        spoken = clean_for_speech(text, keep_tags=False)
        if not has_speech(spoken):
            return
        if stop_flag and stop_flag():
            return
        model, tok, torch = self._ensure(language)
        inputs = tok(spoken, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            wav = model(**inputs).waveform
        wav = wav.squeeze().detach().to("cpu").numpy().astype(np.float32).reshape(-1)
        sr = int(model.config.sampling_rate)
        if sr != SPK_RATE and len(wav) > 0:
            from scipy.signal import resample
            wav = resample(wav, int(len(wav) * SPK_RATE / sr)).astype(np.float32)
        if stop_flag and stop_flag():
            return
        yield wav

    def warmup(self):
        try:
            self._ensure("ar")
        except Exception as exc:  # noqa: BLE001
            self.status = f"error: {exc}"
