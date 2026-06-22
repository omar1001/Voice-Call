"""Control LM Studio: list / resolve / load / unload / import models.

Listing and load-state come from LM Studio's native REST API
(GET {host}/api/v0/models). Actual load/unload/import is driven through the
`lms` CLI so we can control GPU offload, context length, identifier and TTL.
"""
from __future__ import annotations

import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import requests

_LMS = shutil.which("lms") or "lms"


def _api_base(base_url: str) -> str:
    # base_url is like "http://localhost:1234/v1" -> "http://localhost:1234"
    return base_url.rsplit("/v1", 1)[0].rstrip("/")


def _run_lms(args: List[str], timeout: int = 180) -> Tuple[bool, str]:
    try:
        proc = subprocess.run(
            [_LMS, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",  # lms prints emoji/box chars that crash cp1252 on Windows
            timeout=timeout,
            stdin=subprocess.DEVNULL,  # never block on an interactive prompt
        )
    except FileNotFoundError:
        return False, "lms CLI not found on PATH (install LM Studio CLI: `lms`)."
    except subprocess.TimeoutExpired:
        return False, f"lms {' '.join(args)} timed out after {timeout}s."
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, out.strip()


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def server_up(base_url: str, timeout: float = 3.0) -> bool:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/models", timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


def list_models(base_url: str) -> List[Dict]:
    """Return [{id, type, state}], using the rich /api/v0 endpoint when available."""
    api = _api_base(base_url)
    try:
        r = requests.get(f"{api}/api/v0/models", timeout=5)
        if r.status_code == 200:
            data = r.json().get("data", [])
            return [
                {
                    "id": m.get("id"),
                    "type": m.get("type", "llm"),
                    "state": m.get("state", "unknown"),
                }
                for m in data
            ]
    except requests.RequestException:
        pass
    # Fallback: /v1/models has no load-state info.
    try:
        r = requests.get(f"{base_url.rstrip('/')}/models", timeout=5)
        if r.status_code == 200:
            return [
                {"id": m.get("id"), "type": "llm", "state": "unknown"}
                for m in r.json().get("data", [])
            ]
    except requests.RequestException:
        pass
    return []


def loaded_ids(base_url: str) -> List[str]:
    return [m["id"] for m in list_models(base_url) if m.get("state") == "loaded"]


def resolve_in(ids: List[str], match: str) -> Optional[str]:
    """Resolve a 'match' substring against an already-fetched list of ids."""
    if not match:
        return None
    for mid in ids:
        if mid and mid.lower() == match.lower():
            return mid
    for mid in ids:
        if mid and match.lower() in mid.lower():
            return mid
    return None


def resolve_key(base_url: str, match: str) -> Optional[str]:
    """Find the real model id for a 'match' substring (exact id wins)."""
    ids = [m["id"] for m in list_models(base_url) if m.get("id")]
    return resolve_in(ids, match)


# --------------------------------------------------------------------------- #
# Mutations (via lms CLI)
# --------------------------------------------------------------------------- #
def load_model(
    model_key: str,
    gpu: str = "max",
    context_length: Optional[int] = None,
    identifier: Optional[str] = None,
    ttl: Optional[int] = None,
    timeout: int = 240,
) -> Tuple[bool, str]:
    args = ["load", model_key, "--gpu", gpu, "-y"]
    if context_length:
        args += ["-c", str(context_length)]
    if identifier:
        args += ["--identifier", identifier]
    if ttl:
        args += ["--ttl", str(ttl)]
    return _run_lms(args, timeout=timeout)


def unload(identifier: str) -> Tuple[bool, str]:
    return _run_lms(["unload", identifier], timeout=60)


def unload_all() -> Tuple[bool, str]:
    return _run_lms(["unload", "--all"], timeout=60)


def unload_all_except(base_url: str, keep: List[str]) -> None:
    """Unload every loaded model except those whose id is in `keep`."""
    keep_l = {k.lower() for k in keep if k}
    for mid in loaded_ids(base_url):
        if mid.lower() not in keep_l:
            unload(mid)


def start_server(timeout: int = 60) -> Tuple[bool, str]:
    """Start LM Studio's local server (no-op if already running)."""
    return _run_lms(["server", "start"], timeout=timeout)


def import_model(file_path: str, copy: bool = False, timeout: int = 120) -> Tuple[bool, str]:
    args = ["import", file_path, "-y"]
    if copy:
        args.append("--copy")
    return _run_lms(args, timeout=timeout)


def ensure_loaded(
    base_url: str,
    model_key: str,
    identifier: Optional[str] = None,
    context_length: Optional[int] = None,
    gpu: str = "max",
    ttl: Optional[int] = None,
) -> Tuple[bool, str]:
    """Load the model only if it isn't already loaded."""
    already = loaded_ids(base_url)
    target = (identifier or model_key).lower()
    if any(mid.lower() == target for mid in already) or any(
        model_key.lower() == mid.lower() for mid in already
    ):
        return True, f"{model_key} already loaded"
    return load_model(
        model_key,
        gpu=gpu,
        context_length=context_length,
        identifier=identifier,
        ttl=ttl,
    )
