"""Voice Call — friendly setup wizard.

Runs on a bare Python (standard library only for the early steps). It:
  1. Looks at your computer (GPU / memory).
  2. Lets you choose: run AI models locally (LM Studio) OR use a cloud API.
  3. Installs everything the app needs.
  4. Recommends a model that fits your hardware (local), or saves your API details.

Double-click Install.bat (or VoiceCall-Setup.exe) — that runs this.
"""
import ctypes
import webbrowser
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
CONFIG_DIR = ROOT / "config"
SETTINGS = CONFIG_DIR / "settings.json"
MODELS = CONFIG_DIR / "models.json"


# --------------------------------------------------------------------------- #
# pretty printing
# --------------------------------------------------------------------------- #
def banner(text):
    line = "═" * (len(text) + 2)
    print(f"\n╔{line}╗\n║ {text} ║\n╚{line}╝")


def say(text):
    print(f"  {text}")


def ask(prompt, default=None):
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"  ▶ {prompt}{suffix}: ").strip()
    except EOFError:
        ans = ""
    return ans or (default or "")


def ask_choice(prompt, options):
    print(f"\n  {prompt}")
    for i, (_, label) in enumerate(options, 1):
        print(f"     {i}) {label}")
    while True:
        a = ask("Choose a number", "1")
        if a.isdigit() and 1 <= int(a) <= len(options):
            return options[int(a) - 1][0]
        say("Please type one of the numbers above.")


# --------------------------------------------------------------------------- #
# hardware detection
# --------------------------------------------------------------------------- #
def detect_gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if not out:
            return None
        name, mem = out.splitlines()[0].split(",")
        return {"name": name.strip(), "vram_gb": round(int(mem.strip()) / 1024, 1)}
    except Exception:
        return None


def detect_ram_gb():
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        try:
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            return None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3), 1)
    except Exception:
        return None


def recommend_model(vram_gb):
    """Return (size_label, lms_search_hint) for the given VRAM."""
    if vram_gb is None:
        return ("a small 1B–3B model, or use a cloud API", "qwen2.5-3b-instruct")
    if vram_gb >= 22:
        return ("a 14B–32B model (Q4) — top quality", "qwen2.5-14b-instruct")
    if vram_gb >= 12:
        return ("an 8B–14B model (Q4) — great balance", "qwen2.5-14b-instruct")
    if vram_gb >= 8:
        return ("a 7B–8B model (Q4)", "qwen2.5-7b-instruct")
    if vram_gb >= 4:
        return ("a 3B–4B model (Q4)", "qwen2.5-3b-instruct")
    return ("a small 1B–3B model, or use a cloud API", "qwen2.5-3b-instruct")


# --------------------------------------------------------------------------- #
# python / dependencies
# --------------------------------------------------------------------------- #
def venv_python():
    p = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return p


def host_python():
    """A real Python interpreter to build the venv (sys.executable is the .exe when frozen)."""
    if getattr(sys, "frozen", False):
        return shutil.which("py") or shutil.which("python") or shutil.which("python3")
    return sys.executable


def run(cmd, **kw):
    say("· " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, **kw).returncode == 0


def setup_python_env(has_nvidia):
    banner("Installing the app's environment")
    if not venv_python().exists():
        hp = host_python()
        if not hp:
            say("Python 3.10+ is needed to build the environment.")
            say("Install it from https://www.python.org/downloads (tick 'Add to PATH'), then re-run.")
            webbrowser.open("https://www.python.org/downloads/")
            return False
        say("Creating a private Python environment (.venv)…")
        run([hp, "-m", "venv", str(VENV)])
    py = str(venv_python())
    run([py, "-m", "pip", "install", "--upgrade", "pip", "-q"])

    if has_nvidia:
        say("Installing PyTorch for your NVIDIA GPU (CUDA 12.8)…")
        ok = run([py, "-m", "pip", "install", "torch", "torchaudio",
                  "--index-url", "https://download.pytorch.org/whl/cu128"])
        if not ok:
            say("GPU build failed — installing the standard PyTorch instead.")
            run([py, "-m", "pip", "install", "torch", "torchaudio"])
    else:
        say("No NVIDIA GPU detected — installing the CPU build of PyTorch…")
        run([py, "-m", "pip", "install", "torch", "torchaudio"])

    say("Installing the rest of the dependencies…")
    run([py, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    # transformers must stay on the 4.x line for the multilingual voice engine.
    run([py, "-m", "pip", "install", "transformers>=4.57,<5"])
    return True


# --------------------------------------------------------------------------- #
# config writers
# --------------------------------------------------------------------------- #
def load_settings():
    if SETTINGS.exists():
        try:
            return json.loads(SETTINGS.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_settings(patch):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    cur = load_settings()
    cur.update(patch)
    SETTINGS.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")


def configure_api():
    banner("Use a cloud / remote API")
    say("Paste your OpenAI-compatible API details. The AI's brain runs in the cloud;")
    say("the voice still runs locally on your machine.")
    base = ask("API base URL (e.g. https://api.openai.com/v1)", "https://api.openai.com/v1")
    key = ask("API key", "")
    model = ask("Model name (e.g. gpt-4o-mini)", "gpt-4o-mini")

    save_settings({
        "selected_model": "my-api-model",
        "lmstudio": {"base_url": base, "api_key": key, "manage_loading": False},
        "tts": {**load_settings().get("tts", {}), "engine": "mms", "language": "en"},
    })
    # Register the API model so the picker can use it.
    try:
        models = json.loads(MODELS.read_text(encoding="utf-8"))
    except Exception:
        models = {}
    models["my-api-model"] = {
        "display": f"My API — {model}",
        "match": model,
        "context_length": 8192,
        "orpheus_voice": "tara",
        "sampling": {"temperature": 0.8, "top_p": 0.95, "max_tokens": 400},
        "persona": "You are a friendly, helpful companion. Keep replies conversational.",
    }
    MODELS.write_text(json.dumps(models, indent=2, ensure_ascii=False), encoding="utf-8")
    say("Saved. Voice engine set to the local multilingual voice (works without LM Studio).")


def configure_local(vram_gb):
    banner("Run models locally with LM Studio")
    size, hint = recommend_model(vram_gb)
    say(f"For your hardware, a good choice is: {size}.")
    if not shutil.which("lms"):
        say("LM Studio isn't detected. Install it (free) from https://lmstudio.ai,")
        say("open it once, then re-run this setup. It gives you the 'lms' command + a model catalog.")
        return
    say("LM Studio found. Make sure its local server is on…")
    run(["lms", "server", "start"])
    if ask(f"Download a recommended model now with LM Studio? (suggested: {hint})", "y").lower().startswith("y"):
        name = ask("Model to download (LM Studio catalog name)", hint)
        say("Downloading via LM Studio (this can take a while)…")
        subprocess.run(["lms", "get", name], stdin=subprocess.DEVNULL)
    # Optional: the expressive English voice (Orpheus) via LM Studio.
    if ask("Also set up the expressive English voice (Orpheus)? Recommended.", "y").lower().startswith("y"):
        subprocess.run([str(venv_python()), str(ROOT / "download_orpheus.py")], stdin=subprocess.DEVNULL)
    save_settings({"lmstudio": {**load_settings().get("lmstudio", {}),
                                "base_url": "http://127.0.0.1:1234/v1",
                                "api_key": "lm-studio", "manage_loading": True}})


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    banner("🎙️  Voice Call — Setup")
    say("This will get everything ready so you can talk to a local AI out loud.\n")

    gpu = detect_gpu()
    ram = detect_ram_gb()
    say("Your computer:")
    say(f"   • GPU : {gpu['name']} ({gpu['vram_gb']} GB)" if gpu else "   • GPU : none detected (CPU only)")
    say(f"   • RAM : {ram} GB" if ram else "   • RAM : unknown")
    say(f"   • OS  : {platform.system()} {platform.release()}")

    backend = ask_choice("How do you want to run the AI's 'brain'?", [
        ("local", "On THIS computer with LM Studio (best privacy; needs a decent GPU)"),
        ("api", "Use a cloud / remote API key (no strong GPU needed)"),
    ])

    if not setup_python_env(has_nvidia=gpu is not None):
        return

    if backend == "api":
        configure_api()
    else:
        configure_local(gpu["vram_gb"] if gpu else None)

    banner("✅  All set!")
    say("Start the app by double-clicking:  start_voice_call.bat")
    say("Then pick a model and start talking. Have fun!\n")
    if os.name == "nt":
        try:
            input("  Press Enter to close…")
        except EOFError:
            pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n  Cancelled.")
