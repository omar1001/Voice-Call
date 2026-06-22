"""Download the Orpheus TTS GGUF and import it into LM Studio (run once).

Override the source with env vars ORPHEUS_REPO / ORPHEUS_FILE if you prefer a
different quantisation or mirror.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = os.environ.get("ORPHEUS_REPO", "lex-au/Orpheus-3b-FT-Q4_K_M.gguf")
FILE = os.environ.get("ORPHEUS_FILE", "Orpheus-3b-FT-Q4_K_M.gguf")

LMS = shutil.which("lms") or "lms"
MODELS_DIR = Path(__file__).resolve().parent.parent  # the "AI MODELS" folder


def lms_has_orpheus() -> bool:
    try:
        out = subprocess.run([LMS, "ls"], capture_output=True, text=True, timeout=30)
        return "orpheus" in (out.stdout + out.stderr).lower()
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    if lms_has_orpheus():
        print("Orpheus already present in LM Studio — skipping download.")
        return 0

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub not installed. Run setup.bat first.")
        return 1

    print(f"Downloading {REPO} / {FILE} (this is a few GB, one time)…")
    try:
        path = hf_hub_download(repo_id=REPO, filename=FILE, local_dir=str(MODELS_DIR))
    except Exception as exc:  # noqa: BLE001
        print(f"Download failed: {exc}")
        print("You can manually download an Orpheus 3B FT GGUF and run: lms import <file>")
        return 1

    print(f"Importing into LM Studio: {path}")
    # -L hard-links (no extra disk, no interactive "move?" prompt); DEVNULL stdin
    # guarantees it never blocks on a prompt.
    res = subprocess.run([LMS, "import", path, "-L", "-y"], stdin=subprocess.DEVNULL)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
