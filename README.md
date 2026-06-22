# 🎙️ Voice Call — talk to a local AI, out loud

A **double‑click desktop app** that lets you have a real, spoken conversation with an AI
that runs **entirely on your own computer**. You talk (or type), and it answers in a
**natural, emotional voice** — not a robotic text reader. Everything is local and private:
your microphone, the AI model, and the voice all stay on your machine.

It works with the models you run in **[LM Studio](https://lmstudio.ai)**, or with any
**OpenAI‑compatible API** if you'd rather use a cloud model.

```
You speak ─▶ Whisper (speech→text) ─▶ AI model ─▶ emotional voice ─▶ you hear it
            push‑to‑talk (F9)  ·  hands‑free  ·  or just type  ·  interrupt anytime
```

---

## ✨ Features
- 🗣️ **Real voice conversation** — speak and hear replies in a natural, expressive voice.
- ⌨️ **Type anytime** — a text box is always there; type instead of talking whenever you want.
- 🎚️ **Two ways to talk** — **push‑to‑talk on F9** (hold to speak), or **hands‑free** (it
  listens when you actually speak, and you can talk over it to interrupt).
- 🧠 **Pick your AI** — choose any model you have in LM Studio; each one has its own
  personality and settings. Edit the character/system prompt right in the app.
- 🌍 **Multilingual** — Arabic and many other languages for both listening and speaking.
- 💬 **Saved chats** — every conversation is saved; reopen, continue, or delete them.
- 🔊 **Voice or text replies** — toggle whether the AI speaks or just writes.
- ↻ **Regenerate**, ⏹ **stop & unload**, ⏻ **quit** — full control from the page.
- 🖥️ **Runs on your GPU** — fast, private, no subscriptions.

---

## 🚀 Quick start

### 1. Install (one time)
**Easiest:** double‑click **`VoiceCall-Setup.exe`** (or **`Install.bat`**). The setup wizard:
- checks your computer (GPU, memory),
- installs everything it needs,
- helps you pick a model that fits your hardware **or** set up a cloud API,
- and gets the voice ready.

> Prefer to do it yourself? Run `setup.bat` to create the environment and install
> dependencies, then import a model into LM Studio.

### 2. Run
Double‑click **`start_voice_call.bat`** (or `start_voice_call.vbs` for no console window).
Your browser opens the app. Pick a model and start talking.

---

## 🎛️ Using it
- **Readiness strip** (top): shows if LM Studio, the voice engine, and the model are ready.
  If LM Studio isn't running, a **Start LM Studio** button appears.
- **Push‑to‑talk:** hold **F9** (works even if the browser isn't focused) or the on‑screen
  button; release to get a reply. Press again to interrupt.
- **Hands‑free:** flip the switch and just talk; background noise won't trigger it.
- **Type:** use the text box at the bottom anytime — no mic needed.
- **🔊 / 🔇:** choose whether the AI speaks its replies or only shows them as text.
- **↻ Regenerate:** re‑answer your last message.
- **🕘 Chats:** browse, reopen, or delete saved conversations.
- **⚙ Settings:** voice, language, sensitivity, push‑to‑talk key, microphone/speakers,
  and the **Character / main prompt** (edit the AI's personality live).
- **⏹ Stop & unload / ⏻ Quit:** free your GPU or shut everything down.

> 💡 In hands‑free mode, use **headphones** so the AI's voice doesn't echo into your mic.

---

## 🌍 Arabic & other languages
- **You speaking** → Settings → *“I will speak in”* → **Arabic** (or Auto‑detect). A bigger
  Whisper model (small/medium) is more accurate.
- **AI speaking** → Settings → *AI voice engine* → **Multilingual**, then *voice language* →
  **Arabic**. It's built in — the voice downloads itself the first time. Also does French,
  German, Spanish, Turkish, Hindi, Urdu, Persian, Russian, and more.
- Tip: for Arabic, **Qwen** models write the best Arabic.

---

## ☁️ Use your own API instead of local models (optional)
Don't have a strong GPU? In the setup wizard choose **“Use a cloud API”** and paste an
**OpenAI‑compatible** base URL, API key, and model name. The AI's *brain* then runs in the
cloud while the **voice still runs locally** (the multilingual engine). You can also edit
this anytime in `config/settings.json`.

---

## 🧰 Requirements
- **Windows 10/11** (the launchers are `.bat`/`.vbs`; the core is cross‑platform Python).
- **Python 3.10+** (the setup wizard can install it for you).
- **[LM Studio](https://lmstudio.ai)** for local models — or an OpenAI‑compatible API.
- An **NVIDIA GPU** is recommended for the fastest, most natural voice (it also runs on CPU).

---

## 🗂️ Project layout
```
app/        backend: server, engine (state machine), audio, stt, vad, llm, tts, hotkey, lmstudio
web/        browser UI (index.html, app.js, style.css)
config/     models.json (per‑model presets)   ·   settings.json is created on first run
installer.py / Install.bat / build_exe.bat    ·   start_voice_call.bat | .vbs
setup.bat / requirements.txt / download_orpheus.py
```

---

## 🔧 Troubleshooting
- **“LM Studio not reachable”** — open LM Studio, or click **Start LM Studio** in the app.
- **No voice / first reply slow** — the voice models download/warm up once; later replies
  are fast. The decoder falls back to CPU if needed.
- **Garbled/odd speech** — usually a maxed‑out GPU. Pick a lighter model, keep Whisper on
  **CPU**, and unload models you aren't using.
- **F9 doesn't work globally** — a security tool may block key hooks; use the on‑screen
  button or **Spacebar** while the tab is focused.

---

## 🙏 Built with
[LM Studio](https://lmstudio.ai) · [faster‑whisper](https://github.com/SYSTRAN/faster-whisper) ·
[Orpheus TTS](https://github.com/canopyai/Orpheus-TTS) · [Silero VAD](https://github.com/snakers4/silero-vad) ·
[Meta MMS](https://huggingface.co/facebook/mms-tts) · [FastAPI](https://fastapi.tiangolo.com).

This app is a local voice interface — you choose which AI model to run with it.
Please use it responsibly and in line with the licenses of the models you load.
