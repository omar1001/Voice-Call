"""Persistent chat sessions, one JSON file per conversation.

A session = {id, model_key, title, created, updated, messages:[{role, content}]}.
Stored under config/sessions/. Used so each conversation is saved, listable,
re-openable, and deletable from the UI.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Dict, List, Optional

from . import config

SESS_DIR = config.CONFIG_DIR / "sessions"


def _ensure():
    SESS_DIR.mkdir(parents=True, exist_ok=True)


def _path(sid: str):
    return SESS_DIR / f"{sid}.json"


def create_session(model_key: str) -> Dict:
    _ensure()
    sid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    s = {
        "id": sid,
        "model_key": model_key,
        "title": "New chat",
        "created": time.time(),
        "updated": time.time(),
        "messages": [],
    }
    save_session(s)
    return s


def save_session(s: Dict):
    _ensure()
    s["updated"] = time.time()
    _path(s["id"]).write_text(
        json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_session(sid: str) -> Optional[Dict]:
    p = _path(sid)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def delete_session(sid: str):
    p = _path(sid)
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass


def list_sessions() -> List[Dict]:
    """Lightweight metadata for every saved session, newest first."""
    _ensure()
    out: List[Dict] = []
    for p in SESS_DIR.glob("*.json"):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        out.append(
            {
                "id": s.get("id", p.stem),
                "title": s.get("title", "Chat"),
                "model_key": s.get("model_key", ""),
                "created": s.get("created"),
                "updated": s.get("updated"),
                "turns": sum(1 for m in s.get("messages", []) if m.get("role") == "user"),
            }
        )
    out.sort(key=lambda x: x.get("updated") or 0, reverse=True)
    return out
