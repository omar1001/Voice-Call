"""Orpheus text-to-speech: stream audio tokens from LM Studio, decode with SNAC.

Orpheus is a Llama-3B model that, given `<|audio|>{voice}: {text}<|eot_id|>`,
emits a stream of `<custom_token_N>` strings. Every 7 tokens form one SNAC frame;
a sliding window of 28 tokens (4 frames) is decoded by the SNAC 24 kHz model and
the freshest 2048 samples are emitted, giving smooth low-latency streaming audio.

Token math and the 28-token / [2048:4096] windowing follow the reference
Orpheus-TTS / Orpheus-FastAPI implementations.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Iterator, List, Optional

import numpy as np
import requests

from .llm import clean_for_speech, has_speech

SNAC_MODEL_ID = "hubertsiuzdak/snac_24khz"
ENGLISH_VOICES = ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"]
_CUSTOM_TOKEN = re.compile(r"<custom_token_(\d+)>")


def format_prompt(text: str, voice: str) -> str:
    return f"<|audio|>{voice}: {text}<|eot_id|>"


def _token_to_id(token_text: str, index: int) -> Optional[int]:
    """Map a '<custom_token_N>' delta to a SNAC code id (or None)."""
    m = None
    for m in _CUSTOM_TOKEN.finditer(token_text):
        pass  # keep the last match in the delta
    if m is None:
        return None
    return int(m.group(1)) - 10 - ((index % 7) * 4096)


class OrpheusTTS:
    def __init__(self, base_url: str, api_key: str, model_id: str, device: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self._device = device
        self._snac = None
        self._torch = None
        self.dev = None
        self.status = "not-loaded"

    # -- SNAC decoder ------------------------------------------------------- #
    def _ensure_snac(self):
        if self._snac is not None:
            return
        import torch
        from snac import SNAC

        self._torch = torch
        want = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        snac = SNAC.from_pretrained(SNAC_MODEL_ID).eval()
        try:
            self._snac = snac.to(want)
            self.dev = want
        except Exception:  # noqa: BLE001 — Blackwell/cuda issue -> CPU (SNAC is tiny)
            self._snac = snac.to("cpu")
            self.dev = "cpu"
        self.status = f"loaded ({self.dev})"

    def _decode_window(self, ids: List[int]) -> Optional[np.ndarray]:
        torch = self._torch
        n = len(ids) // 7
        if n == 0:
            return None
        codes_0: List[int] = []
        codes_1: List[int] = []
        codes_2: List[int] = []
        for j in range(n):
            i = 7 * j
            codes_0.append(ids[i])
            codes_1.append(ids[i + 1])
            codes_1.append(ids[i + 4])
            codes_2.append(ids[i + 2])
            codes_2.append(ids[i + 3])
            codes_2.append(ids[i + 5])
            codes_2.append(ids[i + 6])
        if any(c < 0 or c > 4096 for c in codes_0 + codes_1 + codes_2):
            return None
        layers = [
            torch.tensor(codes_0, dtype=torch.long, device=self.dev).unsqueeze(0),
            torch.tensor(codes_1, dtype=torch.long, device=self.dev).unsqueeze(0),
            torch.tensor(codes_2, dtype=torch.long, device=self.dev).unsqueeze(0),
        ]
        with torch.inference_mode():
            audio = self._snac.decode(layers)
        audio = audio[:, :, 2048:4096]  # freshest samples for this step
        return audio.detach().to("cpu").numpy().reshape(-1).astype(np.float32)

    # -- token streaming ---------------------------------------------------- #
    def _stream_tokens(
        self,
        prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        stop_flag: Optional[Callable[[], bool]],
    ) -> Iterator[str]:
        payload = {
            "model": self.model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "repeat_penalty": 1.1,
            "stream": True,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with requests.post(
            f"{self.base_url}/completions",
            json=payload,
            headers=headers,
            stream=True,
            timeout=(10, 120),
        ) as r:
            r.raise_for_status()
            for raw in r.iter_lines():
                if stop_flag and stop_flag():
                    break
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore")
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    text = obj["choices"][0].get("text", "")
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if text:
                    yield text

    # -- public API --------------------------------------------------------- #
    def synthesize(
        self,
        text: str,
        voice: str = "tara",
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_tokens: int = 1200,
        stop_flag: Optional[Callable[[], bool]] = None,
        language: Optional[str] = None,  # ignored (Orpheus is English) — unifies the call
    ) -> Iterator[np.ndarray]:
        """Yield float32 mono audio chunks at 24 kHz for `text`."""
        spoken = clean_for_speech(text)
        if not has_speech(spoken):
            return  # nothing real to say (was only punctuation / tags)
        self._ensure_snac()
        prompt = format_prompt(spoken, voice)

        buffer: List[int] = []
        count = 0
        for delta in self._stream_tokens(prompt, temperature, top_p, max_tokens, stop_flag):
            if stop_flag and stop_flag():
                break
            tid = _token_to_id(delta, count)
            if tid is None or tid <= 0:
                continue
            buffer.append(tid)
            count += 1
            if count % 7 == 0 and count > 27:
                chunk = self._decode_window(buffer[-28:])
                if chunk is not None and len(chunk) > 0:
                    yield chunk

    def warmup(self):
        try:
            self._ensure_snac()
            # A tiny generation warms the LM Studio model so the first real reply
            # isn't delayed by cold first-token latency.
            for _ in self.synthesize("Hi.", voice="tara", max_tokens=64):
                break
        except Exception as exc:  # noqa: BLE001
            self.status = f"error: {exc}"
