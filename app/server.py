"""FastAPI + WebSocket server.

Serves the browser UI, exposes /health and /api/bootstrap, and bridges the
threaded ConversationEngine to connected browsers over a WebSocket. The browser
only sends control messages (start/switch model, mode, push-to-talk, settings,
interrupt) and renders events; all audio + model work happens here in Python.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
from typing import Dict, List, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import audio_io, config, lmstudio, sessions
from .engine import ConversationEngine
from .tts_orpheus import ENGLISH_VOICES


def _deps_status() -> Dict[str, bool]:
    """Which heavy voice-engine packages are installed (no heavy import)."""
    pkgs = {"PyTorch": "torch", "Whisper": "faster_whisper",
            "Orpheus decoder": "snac", "Silero VAD": "silero_vad"}
    return {label: importlib.util.find_spec(mod) is not None for label, mod in pkgs.items()}

app = FastAPI(title="Voice Call")

_loop: asyncio.AbstractEventLoop | None = None
_subscribers: Set["asyncio.Queue"] = set()
_engine: ConversationEngine | None = None


def _broadcast(event: Dict):
    """Thread-safe: push an engine event to every connected browser."""
    if _loop is None:
        return
    for q in list(_subscribers):
        try:
            _loop.call_soon_threadsafe(q.put_nowait, event)
        except Exception:  # noqa: BLE001
            pass


@app.on_event("startup")
async def _startup():
    global _loop, _engine
    _loop = asyncio.get_running_loop()
    settings = config.load_settings()
    models = config.load_models()
    _engine = ConversationEngine(settings, models, _broadcast)


@app.on_event("shutdown")
async def _shutdown():
    if _engine:
        _engine.stop_session()


# ------------------------------------------------------------------- HTTP
# NOTE: these handlers do blocking I/O (LM Studio HTTP, PortAudio, subprocess),
# so they are plain `def` — Starlette runs them in a threadpool instead of on
# the event loop. They also fetch the model list ONCE and resolve in-memory.
@app.get("/")
def index():
    return FileResponse(config.WEB_DIR / "index.html")


def _model_list(settings: Dict, available: List[Dict]) -> List[Dict]:
    by_id = {m["id"]: m for m in available}
    ids = list(by_id.keys())
    out = []
    for key, preset in config.load_models().items():
        resolved = lmstudio.resolve_in(ids, preset.get("match", key))
        out.append(
            {
                "key": key,
                "display": preset.get("display", key),
                "voice": preset.get("orpheus_voice", "tara"),
                "persona": preset.get("persona", ""),
                "available": resolved is not None,
                "loaded": bool(resolved and by_id.get(resolved, {}).get("state") == "loaded"),
                "resolved_id": resolved,
            }
        )
    return out


def _snapshot() -> Dict:
    """Build the full UI state in one shot (used by hello/bootstrap/health)."""
    settings = config.load_settings()
    base = settings["lmstudio"]["base_url"]
    up = lmstudio.server_up(base)
    available = lmstudio.list_models(base) if up else []
    ids = [m["id"] for m in available]
    return {
        "settings": settings,
        "lmstudio_up": up,
        "orpheus_present": bool(lmstudio.resolve_in(ids, "orpheus")),
        "models": _model_list(settings, available),
        "voices": ENGLISH_VOICES,
        "devices": audio_io.list_devices(),
        "state": _engine.state() if _engine else "stopped",
        "current_model": _engine.current_key() if _engine else "",
        "deps": _deps_status(),
        "xtts_installed": importlib.util.find_spec("TTS") is not None,
        "sessions": sessions.list_sessions(),
    }


@app.get("/health")
def health():
    return JSONResponse(_snapshot())


@app.get("/api/bootstrap")
def bootstrap():
    return JSONResponse(_snapshot())


# -------------------------------------------------------------- WebSocket
async def _dispatch(msg: Dict):
    if _engine is None:
        return
    t = msg.get("type")
    if t == "start_session":
        _engine.start_session(msg["model"])
    elif t == "switch_model":
        _engine.switch_model(msg["model"])
    elif t == "set_mode":
        _engine.set_mode(msg["mode"])
    elif t == "ptt_down":
        _engine.ptt_down()
    elif t == "ptt_up":
        _engine.ptt_up()
    elif t == "interrupt":
        _engine.request_interrupt()
    elif t == "text_message":
        _engine.submit_text(msg.get("text", ""))
    elif t == "regenerate":
        _engine.regenerate()
    elif t == "set_mute":
        _engine.set_mute(bool(msg.get("on")))
    elif t == "apply_settings":
        _engine.apply_settings(msg.get("patch", {}))
    elif t == "stop_session":
        _engine.stop_session()
    elif t == "stop_model":
        _engine.unload_models()
    elif t == "unload_model":
        _engine.unload_one(msg["id"])
    elif t == "refresh":
        snap = await asyncio.to_thread(_snapshot)
        _broadcast({"type": "hello", **snap})
    elif t == "start_lmstudio":
        async def _start_lms():
            _broadcast({"type": "status", "message": "Starting LM Studio server…"})
            await asyncio.to_thread(lmstudio.start_server)
            _broadcast({"type": "hello", **await asyncio.to_thread(_snapshot)})
        asyncio.create_task(_start_lms())
    elif t == "list_sessions":
        _broadcast({"type": "sessions", "sessions": await asyncio.to_thread(sessions.list_sessions)})
    elif t == "open_session":
        _engine.open_session(msg["id"])
    elif t == "new_chat":
        _engine.start_session(msg["model"])
    elif t == "delete_session":
        await asyncio.to_thread(sessions.delete_session, msg["id"])
        _broadcast({"type": "sessions", "sessions": await asyncio.to_thread(sessions.list_sessions)})
    elif t == "quit":
        async def _quit():
            _broadcast({"type": "shutdown"})
            await asyncio.sleep(0.3)  # let the message reach the browser
            await asyncio.to_thread(_engine.shutdown_blocking)
            os._exit(0)  # fully stop the server process
        asyncio.create_task(_quit())


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=2000)
    _subscribers.add(q)

    snapshot = await asyncio.to_thread(_snapshot)
    await ws.send_json({"type": "hello", **snapshot})

    async def sender():
        while True:
            event = await q.get()
            await ws.send_json(event)

    sender_task = asyncio.create_task(sender())
    try:
        while True:
            msg = await ws.receive_json()
            await _dispatch(msg)
    except WebSocketDisconnect:
        pass
    except Exception:  # noqa: BLE001
        pass
    finally:
        sender_task.cancel()
        _subscribers.discard(q)


# Static assets (app.js, style.css, etc.)
app.mount("/static", StaticFiles(directory=str(config.WEB_DIR)), name="static")


def main():
    import os
    import threading
    import uvicorn
    import webbrowser

    settings = config.load_settings()
    host = settings["server"]["host"]
    port = int(settings["server"]["port"])
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"

    if os.environ.get("VC_NO_BROWSER") != "1":
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"\n  Voice Call running at {url}\n  (close this window to stop)\n", flush=True)

    uvicorn.run(app, host=host, port=port, log_level=os.environ.get("VC_LOG", "warning"))


if __name__ == "__main__":
    main()
