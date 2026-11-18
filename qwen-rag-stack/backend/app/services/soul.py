"""Conversational voice loaded from ``app/prompts/SOUL.md``.

SOUL only changes tone. It never touches the frozen Planner prompt, the question
validator or the safety router, and the benchmark scripts do not use it.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from .dialogue.lexicon import fold_aligned

SOUL_PATH = Path(__file__).resolve().parents[1] / "prompts" / "SOUL.md"
PERSONA_HEADING = "Persona cho mô hình"
ACK_HEADING = "Lời ghi nhận"
UNSURE_ACK_HEADING = "Lời ghi nhận khi chưa rõ"
_UNSURE_REPLY = re.compile(r"^(?:toi |minh |em )?(?:khong (?:biet|ro|nho|chac)|chua (?:ro|biet)|khong co gi)\b")


def soul_enabled() -> bool:
    return os.getenv("MEDDIES_SOUL_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}


@lru_cache(maxsize=4)
def _sections(path: str) -> dict[str, str]:
    file = Path(path)
    if not file.is_file():
        return {}
    sections: dict[str, str] = {}
    current = None
    lines: list[str] = []
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if current is not None:
                sections[current] = "\n".join(lines).strip()
            current, lines = line[3:].strip(), []
        elif current is not None:
            lines.append(line)
    if current is not None:
        sections[current] = "\n".join(lines).strip()
    return sections


def _bullets(heading: str) -> list[str]:
    body = _sections(str(SOUL_PATH)).get(heading, "")
    return [line[2:].strip() for line in body.splitlines() if line.startswith("- ") and line[2:].strip()]


def persona_prompt() -> str:
    """Persona paragraph for free-form answers; empty when SOUL is off or missing."""
    if not soul_enabled():
        return ""
    return _sections(str(SOUL_PATH)).get(PERSONA_HEADING, "")


def with_persona(system_prompt: str) -> str:
    persona = persona_prompt()
    return f"{persona}\n\n{system_prompt}" if persona else system_prompt


def acknowledgements() -> list[str]:
    return _bullets(ACK_HEADING)


def unsure_acknowledgements() -> list[str]:
    return _bullets(UNSURE_ACK_HEADING)


def acknowledgement(messages: list[dict[str, str]]) -> str:
    """A short, fact-free opener for the next question; rotates so it does not repeat."""
    if not soul_enabled():
        return ""
    user_turns = [item.get("content", "") for item in messages if item.get("role") == "user"]
    if not user_turns:
        return ""
    unsure = bool(_UNSURE_REPLY.search(fold_aligned(user_turns[-1].strip().lower())))
    options = unsure_acknowledgements() if unsure else acknowledgements()
    if not options:
        return ""
    return options[(len(user_turns) - 1) % len(options)]


def with_acknowledgement(messages: list[dict[str, str]], question: str) -> str:
    opener = acknowledgement(messages)
    return f"{opener} {question}" if opener and question else question
