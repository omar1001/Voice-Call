"""ConversationEngine — the real-time voice loop and its state machine.

States: idle -> listening -> thinking -> speaking -> idle.

Two background workers run for the life of a session:
  * _vad_loop      : drains mic frames, drives the UI level meter, and (in auto
                     mode) does VAD endpointing + barge-in detection.
  * _pipeline_loop : for each finished utterance, runs STT -> streamed LLM ->
                     sentence chunks -> Orpheus TTS -> playback, all abortable.

Push-to-talk (F9 / button) and auto/hands-free mode share the same machinery;
only the trigger for a new turn differs (key vs. detected speech).
"""
from __future__ import annotations

import importlib.util
import queue
import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional

import numpy as np

from . import config, lmstudio, sessions
from .audio_io import MIC_RATE, MicStream, SpeakerStream
from .hotkey import HotkeyListener
from .llm import LLM, sentence_chunks
from .stt import STT
from .tts_orpheus import OrpheusTTS
from .vad import VAD, FRAME_MS, SpeechTracker

MAX_HISTORY = 24
_REGEN = object()  # sentinel pushed to the queue to re-run the last reply

# Output-style guides appended to the character prompt depending on mode.
SPEECH_STYLE = (
    "OUTPUT MODE: SPOKEN ALOUD. Everything you write is sent to a text-to-speech voice, "
    "so write ONLY what should be said out loud, as natural speech. Keep sentences short. "
    "Do NOT use markdown, bullet points, numbered lists, headings, asterisks, parentheses, "
    "emojis, URLs, or stage directions. Do NOT use '...'; use a comma or a period for a pause. "
    "Prefer words over symbols and digits (write 'twenty twenty' not '2020'). "
    "Convey emotion using ONLY these inline tags, sparingly, where they truly fit: "
    "<laugh> <chuckle> <giggle> <sigh> <gasp> <groan> <yawn> <sniffle> <cough>."
)
SPEECH_STYLE_PLAIN = (
    "OUTPUT MODE: SPOKEN ALOUD. Everything you write is sent to a text-to-speech voice, so "
    "write ONLY what should be said out loud, as natural speech. Keep sentences short. Do NOT "
    "use markdown, lists, headings, asterisks, parentheses, emojis, URLs, or stage directions. "
    "Do NOT use '...'; use a comma or period for a pause. Do not use bracketed emotion tags."
)
TEXT_STYLE = (
    "OUTPUT MODE: TEXT. This reply is read on screen, not spoken, so write normal, clear, "
    "readable text. Do not add spoken-style emotion tags."
)
LANG_NAMES = {
    "ar": "Arabic", "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "ru": "Russian", "tr": "Turkish", "hi": "Hindi",
    "zh-cn": "Chinese", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish",
}


class ConversationEngine:
    def __init__(self, settings: Dict, models: Dict, emit: Callable[[Dict], None]):
        self.settings = settings
        self.models = models
        self.emit = emit

        self._state = "stopped"
        self._state_lock = threading.Lock()
        self._interrupt = threading.Event()
        self._running = False

        # Components (built on session start).
        self.mic: Optional[MicStream] = None
        self.speaker: Optional[SpeakerStream] = None
        self.llm: Optional[LLM] = None
        self.stt: Optional[STT] = None
        self.vad: Optional[VAD] = None
        self.tts: Optional[OrpheusTTS] = None
        self.hotkey: Optional[HotkeyListener] = None

        # Per-session selections.
        self.model_key = ""
        self.model_id = ""
        self.orpheus_id = ""
        self.sampling: Dict = {}
        self.voice = "tara"
        self.persona = ""
        self.tts_engine = "orpheus"
        self.tts_lang = "en"
        self.mute_voice = bool(settings.get("mute_voice", False))
        self.session: Optional[Dict] = None  # {id, model_key, title, messages, ...}

        # Auto-mode buffers / trackers.
        self._auto_utt: List[np.ndarray] = []
        self.endpoint: Optional[SpeechTracker] = None
        self.barge: Optional[SpeechTracker] = None
        self._preroll_frames = max(4, int(300 / FRAME_MS))

        self.submit_q: "queue.Queue" = queue.Queue()
        self._threads: List[threading.Thread] = []

    # ------------------------------------------------------------------ state
    def state(self) -> str:
        with self._state_lock:
            return self._state

    def _set_state(self, s: str):
        with self._state_lock:
            self._state = s
        self.emit({"type": "state", "state": s})

    def is_busy(self) -> bool:
        return self.state() in ("thinking", "speaking")

    # ---------------------------------------------------------------- session
    def start_session(self, model_key: str, session_id: Optional[str] = None):
        """Kick off (or switch to) a model. Loading runs in the background."""
        self._set_state("loading")
        self.emit({"type": "status", "message": "Preparing…"})
        threading.Thread(
            target=self._start_session_worker, args=(model_key, session_id), daemon=True
        ).start()

    def open_session(self, session_id: str):
        """Re-open a saved conversation (restores its model + history)."""
        s = sessions.load_session(session_id)
        if not s:
            self.emit({"type": "error", "message": "That session could not be found."})
            return
        self.request_interrupt()
        self.start_session(s.get("model_key") or self.model_key, session_id=session_id)

    def _start_session_worker(self, model_key: str, session_id: Optional[str] = None):
        # If re-opening a saved session, take its model.
        saved = sessions.load_session(session_id) if session_id else None
        if saved and saved.get("model_key") in self.models:
            model_key = saved["model_key"]

        preset = self.models.get(model_key)
        if not preset:
            self.emit({"type": "error", "message": f"Unknown model '{model_key}'."})
            self._set_state("stopped")
            return
        s = self.settings
        base = s["lmstudio"]["base_url"]
        api = s["lmstudio"]["api_key"]

        if not lmstudio.server_up(base):
            self.emit({"type": "error", "message": "LM Studio server is not reachable. "
                                                     "Click “Start LM Studio” above, or open the LM Studio app."})
            self._set_state("stopped")
            return

        engine = (s["tts"].get("engine") or "orpheus").lower()
        use_orpheus = engine == "orpheus"

        if engine == "mms" and importlib.util.find_spec("transformers") is None:
            self.emit({"type": "error", "message": "The multilingual voice needs the 'transformers' "
                                                     "package, which is missing. Re-run setup.bat."})
            self._set_state("stopped")
            return

        chat_id = lmstudio.resolve_key(base, preset.get("match", model_key))
        if not chat_id:
            self.emit({"type": "error", "message": f"“{preset.get('display', model_key)}” isn't "
                                                     "imported into LM Studio. Run setup.bat."})
            self._set_state("stopped")
            return

        self.orpheus_id = ""
        if use_orpheus:
            self.orpheus_id = lmstudio.resolve_key(base, "orpheus")
            if not self.orpheus_id:
                self.emit({"type": "error", "message": "Orpheus voice model isn't in LM Studio yet. "
                                                         "Run setup.bat (or download_orpheus.py)."})
                self._set_state("stopped")
                return

        if s["lmstudio"].get("manage_loading", True):
            self.emit({"type": "status", "message": "Loading models into LM Studio (first time can take a minute)…"})
            keep = [chat_id] + ([self.orpheus_id] if self.orpheus_id else [])
            lmstudio.unload_all_except(base, keep=keep)
            if use_orpheus:
                ok_o, msg_o = lmstudio.ensure_loaded(base, self.orpheus_id, ttl=None)
                if not ok_o:
                    self.emit({"type": "error", "message": f"Couldn't load Orpheus (out of VRAM?): {msg_o}"})
                    self._set_state("stopped")
                    return
            ok_c, msg_c = lmstudio.ensure_loaded(
                base, chat_id, context_length=preset.get("context_length"), ttl=3600
            )
            if not ok_c:
                self.emit({"type": "error", "message": f"Couldn't load {chat_id} (out of VRAM? try a "
                                                         f"lighter model): {msg_c}"})
                self._set_state("stopped")
                return

        # Per-session selections.
        self.model_key = model_key
        self.model_id = chat_id
        self.sampling = dict(preset.get("sampling", {}))
        self.voice = self.settings["tts"].get("voice") or preset.get("orpheus_voice", "tara")
        override = (self.settings.get("persona_override") or "").strip()
        self.persona = override or preset.get("persona", "")
        self.mute_voice = bool(self.settings.get("mute_voice", False))
        self.tts_engine = engine
        self.tts_lang = (s["tts"].get("language") or "en") if engine == "mms" else "en"

        # Session: re-open the saved one, or start a fresh conversation.
        self.session = saved if saved else sessions.create_session(model_key)

        # Build components.
        self.llm = LLM(base, api)
        st = s["stt"]
        self.stt = STT(st["model_size"], st["device"], st["compute_type"], st.get("language"))
        self.vad = VAD()
        if engine == "mms":
            from .tts_mms import MmsTTS
            self.tts = MmsTTS()
        else:
            self.tts = OrpheusTTS(base, api, self.orpheus_id)

        self._build_trackers()
        self._start_audio_and_workers()

        # Warm up heavy bits so the first turn is snappy.
        self.emit({"type": "status", "message": "Warming up speech models…"})
        self.stt.warmup()
        self.vad.warmup()
        self.tts.warmup()

        self.emit({"type": "history", "messages": self.session.get("messages", []),
                   "title": self.session.get("title", "")})
        self._set_state("idle")
        self.emit({"type": "ready", "model": model_key, "voice": self.voice,
                   "mode": self.settings["mode"], "persona": self.persona,
                   "session_id": self.session["id"], "tts_engine": self.tts_engine,
                   "language": self.tts_lang,
                   "stt_status": self.stt.status, "tts_status": self.tts.status})

    def switch_model(self, model_key: str):
        self.request_interrupt()
        self._set_state("loading")
        self.start_session(model_key)

    def _build_trackers(self):
        v = self.settings["vad"]
        self.endpoint = SpeechTracker(v["threshold"], v["min_speech_ms"], v["min_silence_ms"])
        self.barge = SpeechTracker(
            min(0.85, v["threshold"] + 0.1), v["barge_in_ms"], v["min_silence_ms"]
        )

    def _start_audio_and_workers(self):
        if self._running:
            return
        a = self.settings["audio"]
        self.mic = MicStream(device=a.get("input_device"))
        self.speaker = SpeakerStream(device=a.get("output_device"))
        self.mic.start()
        self.speaker.start()

        self.hotkey = HotkeyListener(self.settings.get("hotkey", "f9"),
                                     self.ptt_down, self.ptt_up)
        self.hotkey.start()

        self._running = True
        for target in (self._vad_loop, self._pipeline_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)

    def stop_session(self):
        self.request_interrupt()
        self._running = False
        if self.hotkey:
            self.hotkey.stop()
        if self.mic:
            self.mic.stop()
        if self.speaker:
            self.speaker.stop()
        self._set_state("stopped")

    def current_key(self) -> str:
        return self.model_key

    def shutdown_blocking(self):
        """Stop everything synchronously: interrupt, unload models, stop audio/hotkey."""
        self.request_interrupt()
        base = self.settings["lmstudio"]["base_url"]
        if self.settings["lmstudio"].get("manage_loading", True):
            for ident in (self.model_id, self.orpheus_id):
                if ident:
                    try:
                        lmstudio.unload(ident)
                    except Exception:  # noqa: BLE001
                        pass
        self.stop_session()

    def unload_models(self):
        """Stop the session and unload the chat model + Orpheus from LM Studio."""
        threading.Thread(target=self._unload_worker, daemon=True).start()

    def _unload_worker(self):
        base = self.settings["lmstudio"]["base_url"]
        if self.settings["lmstudio"].get("manage_loading", True):
            for ident in (self.model_id, self.orpheus_id):
                if ident:
                    lmstudio.unload(ident)
        self.model_key = ""
        self.model_id = ""
        self.orpheus_id = ""
        self.stop_session()
        self.emit({"type": "status", "message": "Model stopped and unloaded from LM Studio."})
        self.emit({"type": "models_changed"})

    def unload_one(self, model_id: str):
        """Unload a specific LM Studio model id (used from the picker)."""
        def work():
            lmstudio.unload(model_id)
            if model_id == self.model_id:
                self.model_key = ""
                self.model_id = ""
                self.stop_session()
            self.emit({"type": "status", "message": f"Unloaded {model_id}."})
            self.emit({"type": "models_changed"})
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------- input
    def ptt_down(self):
        if self.settings["mode"] != "ptt" or not self._running:
            return
        if self.is_busy():
            self.request_interrupt()
        self._set_state("listening")
        if self.mic:
            self.mic.start_recording()

    def ptt_up(self):
        if self.settings["mode"] != "ptt" or not self._running:
            return
        if not self.mic or not self.mic.recording:
            return
        audio = self.mic.stop_recording()
        self._submit(audio)

    def request_interrupt(self):
        self._interrupt.set()
        if self.speaker:
            self.speaker.clear()
        self.emit({"type": "interrupted"})

    def _submit(self, audio: np.ndarray):
        self.submit_q.put(audio)

    def submit_text(self, text: str):
        """Send a typed message as a turn (no mic needed). Interrupts if speaking."""
        text = (text or "").strip()
        if not text or not self._running:
            return
        if self.is_busy():
            self.request_interrupt()
        self._auto_utt = []  # cancel any half-captured voice utterance
        self.submit_q.put(text)

    def set_mute(self, on: bool):
        self.mute_voice = bool(on)
        self.settings = config.update_settings({"mute_voice": self.mute_voice})
        self.emit({"type": "mute", "on": self.mute_voice})

    def regenerate(self):
        """Re-answer the last user message with a fresh response."""
        if not self._running or not self.session:
            return
        if not any(m.get("role") == "user" for m in self.session["messages"]):
            self.emit({"type": "error", "message": "Nothing to regenerate yet."})
            return
        if self.is_busy():
            self.request_interrupt()
        self.submit_q.put(_REGEN)

    def start_listening(self, seed_frames):
        self._auto_utt = list(seed_frames)
        if self.endpoint:
            self.endpoint.reset()
            self.endpoint.start_speech()
        if self.barge:
            self.barge.reset()
        self._set_state("listening")

    # --------------------------------------------------------------- VAD loop
    def _vad_loop(self):
        preroll: deque = deque(maxlen=self._preroll_frames)
        i = 0
        while self._running:
            try:
                frame = self.mic.frames_q.get(timeout=0.2)
            except queue.Empty:
                continue
            preroll.append(frame)
            i += 1
            if i % 3 == 0:
                self.emit({"type": "level", "value": round(float(self.mic.level), 3)})

            if self.settings["mode"] != "auto":
                continue

            try:
                prob = self.vad.prob(frame)
            except Exception:  # noqa: BLE001
                continue

            st = self.state()
            if st in ("thinking", "speaking"):
                if self.barge.feed(prob) == "start":
                    self.request_interrupt()
                    self.start_listening(preroll)
            elif st == "listening":
                self._auto_utt.append(frame)
                if self.endpoint.feed(prob) == "end":
                    audio = (
                        np.concatenate(self._auto_utt)
                        if self._auto_utt
                        else np.zeros(0, dtype=np.float32)
                    )
                    self._auto_utt = []
                    self.endpoint.reset()
                    self.vad.reset()
                    self._submit(audio)
            elif st == "idle":
                if self.endpoint.feed(prob) == "start":
                    self.start_listening(preroll)

    # ----------------------------------------------------------- pipeline loop
    def _pipeline_loop(self):
        while self._running:
            try:
                audio = self.submit_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if audio is None:
                continue
            try:
                if audio is _REGEN:
                    self._handle_regen()
                else:
                    self._handle_turn(audio)
            except Exception as exc:  # noqa: BLE001
                self.emit({"type": "error", "message": f"Turn failed: {exc}"})
                if not self._interrupt.is_set():
                    self._set_state("idle")

    def _handle_turn(self, item):
        """item is either captured audio (np.ndarray) or a typed string."""
        self._interrupt.clear()
        self._set_state("thinking")

        if isinstance(item, str):
            text = item.strip()
        else:
            text = self.stt.transcribe(item).strip()
        if not text or self._interrupt.is_set():
            if not self._interrupt.is_set():
                self._set_state("idle")
            return
        self.emit({"type": "user", "text": text})
        msgs = self.session["messages"]
        msgs.append({"role": "user", "content": text})
        if self.session.get("title") in ("", "New chat", None):
            self.session["title"] = (text[:42] + "…") if len(text) > 42 else text
        self._save_session()
        self._respond()

    def _handle_regen(self):
        """Re-run the last reply: drop the previous assistant turn, answer again."""
        self._interrupt.clear()
        if not self.session:
            self._set_state("idle")
            return
        msgs = self.session["messages"]
        while msgs and msgs[-1]["role"] == "assistant":
            msgs.pop()
        if not msgs or msgs[-1]["role"] != "user":
            self.emit({"type": "error", "message": "Nothing to regenerate yet."})
            self._set_state("idle")
            return
        self._save_session()
        self.emit({"type": "regen"})  # tell the UI to drop the last AI bubble
        self._set_state("thinking")
        self._respond()

    def _system_prompt(self) -> str:
        """Character/guidelines + the output-style guide for the current mode."""
        if self.mute_voice:
            guide = TEXT_STYLE
        elif self.tts_engine == "xtts":
            guide = SPEECH_STYLE_PLAIN  # no Orpheus emotion tags for XTTS
            if self.tts_lang and self.tts_lang != "en":
                guide += f" Always reply in {LANG_NAMES.get(self.tts_lang, self.tts_lang)}."
        else:
            guide = SPEECH_STYLE
        base = (self.persona or "").rstrip()
        return f"{base}\n\n{guide}" if base else guide

    def _respond(self):
        """Stream a reply for the current session history (last msg = user)."""
        msgs = self.session["messages"]
        messages = [{"role": "system", "content": self._system_prompt()}] + msgs[-MAX_HISTORY:]
        tts_cfg = self.settings["tts"]
        full = ""
        started = False
        stop = self._interrupt.is_set

        def gen():
            nonlocal full
            for d in self.llm.stream_reply(self.model_id, messages, self.sampling, stop):
                full += d
                self.emit({"type": "ai_delta", "text": d})
                yield d

        try:
            if self.mute_voice:
                # Text-only reply: just drain the stream (gen() emits the deltas).
                for _chunk in sentence_chunks(gen(), stop):
                    if stop():
                        break
            else:
                for chunk in sentence_chunks(gen(), stop):
                    if stop():
                        break
                    for pcm in self.tts.synthesize(
                        chunk,
                        voice=self.voice,
                        temperature=tts_cfg.get("temperature", 0.6),
                        top_p=tts_cfg.get("top_p", 0.9),
                        max_tokens=tts_cfg.get("max_tokens", 1200),
                        stop_flag=stop,
                        language=self.tts_lang,
                    ):
                        if stop():
                            break
                        if not started:
                            started = True
                            self._set_state("speaking")
                        self.speaker.play(pcm)
                    if stop():
                        break
        except Exception as exc:  # noqa: BLE001
            self.emit({"type": "error", "message": f"Speech generation error: {exc}"})

        while not self._interrupt.is_set() and self.speaker and self.speaker.is_playing:
            time.sleep(0.05)

        if full.strip():
            self.session["messages"].append({"role": "assistant", "content": full.strip()})
            self._save_session()
        self.emit({"type": "ai_done", "text": full.strip()})
        if not self._interrupt.is_set():
            self._set_state("idle")

    def _save_session(self):
        if self.session:
            try:
                sessions.save_session(self.session)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------- settings
    def set_mode(self, mode: str):
        if mode not in ("ptt", "auto"):
            return
        self.settings["mode"] = mode
        config.update_settings({"mode": mode})
        # Cancel any in-progress auto listening when leaving that flow.
        if self.state() == "listening":
            self._auto_utt = []
            if self.mic and self.mic.recording:
                self.mic.stop_recording()
            self._set_state("idle")
        self.emit({"type": "mode", "mode": mode})

    def apply_settings(self, patch: Dict):
        self.settings = config.update_settings(patch)
        restart_needed = False
        if "vad" in patch:
            self._build_trackers()
        if "hotkey" in patch and self.hotkey:
            self.hotkey.rebind(self.settings["hotkey"])
        if "tts" in patch:
            tts = self.settings["tts"]
            if tts.get("voice"):
                self.voice = tts["voice"]
        if "mode" in patch:
            self.set_mode(self.settings["mode"])
        if "persona_override" in patch:
            override = (self.settings.get("persona_override") or "").strip()
            preset = self.models.get(self.model_key, {})
            self.persona = override or preset.get("persona", "")
        if "mute_voice" in patch:
            self.mute_voice = bool(self.settings.get("mute_voice", False))
        if "stt" in patch or "audio" in patch:
            restart_needed = True
        if "tts" in patch and any(k in patch["tts"]
                                  for k in ("engine", "language", "xtts_speaker", "xtts_speaker_wav")):
            restart_needed = True
        self.emit({"type": "settings", "settings": self.settings,
                   "restart_needed": restart_needed})
