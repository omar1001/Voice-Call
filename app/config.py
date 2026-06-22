"""Load / save settings.json and models.json with sane defaults.

Settings are deep-merged over DEFAULTS so that adding a new key to DEFAULTS in a
future version automatically appears for existing users without wiping their
saved preferences.
"""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
WEB_DIR = ROOT / "web"
SETTINGS_PATH = CONFIG_DIR / "settings.json"
MODELS_PATH = CONFIG_DIR / "models.json"

# Parent folder that holds the downloaded .gguf models.
MODELS_FOLDER = ROOT.parent

DEFAULTS: Dict[str, Any] = {
    "mode": "ptt",                 # "ptt" | "auto"
    "hotkey": "f9",
    "selected_model": "stheno-8b",
    "mute_voice": False,           # True = text-only replies (skip TTS)
    "stt": {
        "model_size": "base",
        "device": "cpu",           # "cpu" | "cuda"
        "compute_type": "int8",    # cpu -> int8, cuda -> float16
        "language": "en",
    },
    "vad": {
        "threshold": 0.5,
        "min_speech_ms": 250,
        "min_silence_ms": 700,
        "speech_pad_ms": 150,
        "barge_in_ms": 350,
    },
    "tts": {
        "engine": "orpheus",       # "orpheus" (English, emotional) | "xtts" (Arabic & multilingual)
        "lms_identifier": "orpheus",
        "voice": "tara",
        "temperature": 0.6,
        "top_p": 0.9,
        "max_tokens": 1200,
        "language": "en",          # used by XTTS (e.g. "ar" for Arabic)
        "xtts_speaker": "Claribel Dervla",
        "xtts_speaker_wav": None,  # optional path to a voice to clone
    },
    "audio": {
        "input_device": None,
        "output_device": None,
        "input_sample_rate": 16000,
        "output_sample_rate": 24000,
    },
    "lmstudio": {
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key": "lm-studio",
        "manage_loading": True,
    },
    "server": {"host": "127.0.0.1", "port": 8760},
}

_lock = threading.Lock()


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings() -> Dict[str, Any]:
    with _lock:
        saved: Dict[str, Any] = {}
        if SETTINGS_PATH.exists():
            try:
                saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                saved = {}
        return _deep_merge(DEFAULTS, saved)


def save_settings(settings: Dict[str, Any]) -> None:
    with _lock:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(
            json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def update_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge a partial patch into saved settings and persist it."""
    merged = _deep_merge(load_settings(), patch)
    save_settings(merged)
    return merged


def load_models() -> Dict[str, Any]:
    """Return the model presets dict, dropping comment keys (those starting '_')."""
    data: Dict[str, Any] = {}
    if MODELS_PATH.exists():
        data = json.loads(MODELS_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}
