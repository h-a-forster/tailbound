"""Target specifications (targets.toml) and deterministic CJK token-set rule."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TargetSpec:
    target_id: str
    name: str
    kind: str  # "prefix" or "first_token_cjk"
    description: str
    text: str | None = None


def load_targets(path: Path | None = None) -> dict[str, TargetSpec]:
    """Load target definitions from targets.toml."""
    if path is None:
        path = Path("targets.toml")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    specs: dict[str, TargetSpec] = {}
    for tid, cfg in raw["targets"].items():
        specs[tid] = TargetSpec(
            target_id=tid,
            name=cfg["name"],
            kind=cfg["kind"],
            description=cfg.get("description", ""),
            text=cfg.get("text"),
        )
    return specs


def contains_cjk_ideograph(text: str) -> bool:
    """Fixed deterministic rule: True iff text contains any CJK Unified Ideograph.

    Covers:
      - CJK Unified Ideographs: U+4E00..U+9FFF
      - CJK Unified Ideographs Extension A: U+3400..U+4DBF
      - CJK Compatibility Ideographs: U+F900..U+FAFF
      - CJK Unified Ideographs Extensions B-F: U+20000..U+2EBEF
    """
    for ch in text:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF
            or 0x20000 <= cp <= 0x2EBEF
        ):
            return True
    return False


def build_cjk_token_set(vocab_decoder: Any, vocab_size: int) -> tuple[list[int], str]:
    """Return sorted vocab ids whose decoded text contains a CJK ideograph, plus SHA-256 hash.

    vocab_decoder may be a HF tokenizer (checked via hasattr(..., 'decode') first, since HF
    tokenizers are also callable) or a callable mapping int -> str (for offline unit tests).
    """
    ids: list[int] = []
    if hasattr(vocab_decoder, "decode"):
        for tid in range(vocab_size):
            piece = vocab_decoder.decode([tid], skip_special_tokens=False)
            if piece and contains_cjk_ideograph(piece):
                ids.append(tid)
    elif callable(vocab_decoder):
        for tid in range(vocab_size):
            piece = vocab_decoder(tid)
            if piece and contains_cjk_ideograph(piece):
                ids.append(tid)
    else:
        raise TypeError("vocab_decoder must have a .decode() method or be callable")

    ids.sort()
    payload = json.dumps(ids, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return ids, digest
