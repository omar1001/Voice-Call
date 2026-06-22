"""Streaming chat against LM Studio + a sentence chunker for low-latency TTS.

The chunker flushes each complete sentence (or a long clause) as soon as it is
available, so the voice can start speaking ~one sentence behind generation
instead of waiting for the whole reply.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, Iterator, List, Optional

from openai import OpenAI

# Only these inline tags are real Orpheus paralinguistic cues; everything else
# in angle brackets is junk that makes the voice produce gibberish.
ORPHEUS_TAGS = {
    "laugh", "chuckle", "giggle", "sigh", "gasp", "groan",
    "yawn", "sniffle", "cough", "sob", "gulp",
}
_ASTERISK_ACTION = re.compile(r"\*[^*\n]*\*")           # *smiles softly*
_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_TAG = re.compile(r"<\s*/?\s*([a-zA-Z_]+)\s*>")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF\U00002B00-\U00002BFF\U0001F900-\U0001F9FF]",
    flags=re.UNICODE,
)


def clean_for_speech(text: str, keep_tags: bool = True) -> str:
    """Aggressively normalise text so a TTS voice speaks it cleanly.

    Removes markdown/asterisks/emojis/brackets/stray symbols and turns
    '...'/dashes into a single comma pause. When keep_tags is True (Orpheus),
    real <emotion> tags survive; when False (e.g. XTTS), all tags are stripped.
    Works for non-Latin scripts (e.g. Arabic) — those characters are preserved.
    """
    text = _CODE_BLOCK.sub(" ", text)
    text = _ASTERISK_ACTION.sub(" ", text)
    if keep_tags:
        # Protect real emotion tags with placeholders, drop every other <...>.
        text = _TAG.sub(lambda m: (f"\x00{m.group(1).lower()}\x01"
                                   if m.group(1).lower() in ORPHEUS_TAGS else " "), text)
    else:
        text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"[<>]", " ", text)
    text = _EMOJI.sub(" ", text)
    text = re.sub(r"[*_`#>|~]+", " ", text)             # markdown markers
    text = text.replace("…", ", ")
    text = re.sub(r"\.{2,}", ", ", text)                # ... -> pause
    text = re.sub(r"[—–]+|-{2,}", ", ", text)           # dashes -> pause
    text = re.sub(r'[“”„«»"]', "", text)                # fancy/double quotes
    text = re.sub(r"[()\[\]{}]", " ", text)             # brackets
    text = re.sub(r"[/\\^=+@%$&*]", " ", text)          # stray symbols
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)
    text = re.sub(r"(?:\s*,\s*){2,}", ", ", text)       # collapse comma runs
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)        # tidy space before punct
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\x00", "<").replace("\x01", ">")  # restore emotion tags
    return text.strip(" ,;:")


def has_speech(text: str) -> bool:
    """True if there's an actual word/number to say (any script, incl. Arabic)."""
    return bool(re.search(r"[^\W_]", text, re.UNICODE))


class LLM:
    def __init__(self, base_url: str, api_key: str):
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def stream_reply(
        self,
        model: str,
        messages: List[Dict[str, str]],
        sampling: Dict,
        stop_flag: Optional[Callable[[], bool]] = None,
    ) -> Iterator[str]:
        """Yield content deltas from a streamed chat completion."""
        kwargs: Dict = dict(
            model=model,
            messages=messages,
            stream=True,
            temperature=sampling.get("temperature", 0.9),
            top_p=sampling.get("top_p", 0.95),
            max_tokens=sampling.get("max_tokens", 350),
        )
        for opt in ("frequency_penalty", "presence_penalty"):
            if opt in sampling:
                kwargs[opt] = sampling[opt]

        stream = self.client.chat.completions.create(**kwargs)
        try:
            for chunk in stream:
                if stop_flag and stop_flag():
                    break
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        finally:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass


def _flush_point(buf: str, soft_limit: int) -> Optional[int]:
    """Index at which to cut `buf` into a speakable chunk, or None."""
    for i, ch in enumerate(buf):
        if ch in ".!?…\n":
            j = i + 1
            while j < len(buf) and buf[j] in '")]\'”’':
                j += 1
            return j
    if len(buf) >= soft_limit:
        for i in range(soft_limit, len(buf)):
            if buf[i] in ",;:":
                return i + 1
        if len(buf) >= soft_limit * 2:
            sp = buf.rfind(" ", 0, soft_limit * 2)
            if sp > 0:
                return sp + 1
    return None


def sentence_chunks(
    deltas: Iterable[str],
    stop_flag: Optional[Callable[[], bool]] = None,
    soft_limit: int = 80,
) -> Iterator[str]:
    """Turn a stream of content deltas into speakable sentence/clause chunks."""
    buf = ""
    for d in deltas:
        if stop_flag and stop_flag():
            return
        buf += d
        while True:
            idx = _flush_point(buf, soft_limit)
            if idx is None:
                break
            chunk = buf[:idx].strip()
            buf = buf[idx:].lstrip()
            if chunk:
                yield chunk
    tail = buf.strip()
    if tail and not (stop_flag and stop_flag()):
        yield tail
