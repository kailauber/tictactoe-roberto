"""The local LLM: models, replies and their checks."""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from game import _boot  # noqa: F401

# isort: split
from game.phrases import (
    CHAT_BAD_REPLY,
    CHAT_MAX_CHARS,
    CHAT_PERSONA,
    LLM_MODELS,
    OLLAMA_TAGS,
)

# runner


def ollama_models(url: str = OLLAMA_TAGS, timeout: float = 1.0) -> list[str] | None:
    """The model names Ollama has installed; None when it does not answer."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return [str(m["name"]) for m in json.loads(r.read())["models"]]
    except Exception:
        return None


def chat_model(installed: Sequence[str] | None, wanted: str | None = None) -> str:
    """HRI_LLM_MODEL (`wanted`) if set; else the first of LLM_MODELS Ollama has;
    else the first of LLM_MODELS (the warm-up then fails: canned lines)."""
    if wanted:
        return wanted
    return next((m for m in LLM_MODELS if installed and m in installed), LLM_MODELS[0])


def chat_llm(model: str) -> Any:
    """The chat model, warmed with CHAT_PERSONA: every prompt starts with it."""
    from mac import llm

    return llm.Llm(model=model, persona=CHAT_PERSONA)


# A promise of an action the chat cannot carry out (lab 2026-12-09: "I'll make
# sure to clean my black cubes", "I'll reset my position" while nothing moved).
ACTION_PROMISE = re.compile(
    r"\bi(?:'ll| will|'m going to| am going to| shall|'m| am)\s+"
    r"(?:(?:just|now|quickly|first|then|also|gladly|happily|make sure to|go and|get to)\s+){0,3}"
    r"(?:(?:clean|clear|tidy|reset|restart|remove|stack)(?:s|ed|ing)?|put(?:ting)? (?:my|the|your)|pick(?:ing)? (?:up|them)|mov(?:e|ing) my)\b",
    re.IGNORECASE,
)


# Lab 2026-12-12: "I'll go with the top left corner", "How about we put my O
# in the top left?", "All cells are now empty", "Not exactly" (a robot?).
CLAIM_EXTRA = re.compile(
    r"\bi(?:'ll| will)\s+(?:go|take|play)\s+(?:with\s+)?(?:the\s+)?(?:top|middle|bottom|centre|center|corner|left|right|cell)"
    r"|\b(?:put|place)\s+my\s+(?:o|cube|black)\b|\b(?:all\s+)?cells\s+are\s+(?:now\s+)?empty\b"
    r"|\bboard\s+is\s+(?:now\s+)?(?:clear|empty|clean)\b|^\s*not\s+(?:exactly|really)\b",
    re.IGNORECASE,
)


def chat_reply_ok(reply: str) -> bool:
    """False for board art (| or ---), a claim that Roberto made a move, or a
    promise of an arm action (ACTION_PROMISE): actions come from the game."""
    r = (reply or "").replace("\u2019", "'")  # the model's typographic apostrophe
    return CHAT_BAD_REPLY.search(r) is None and ACTION_PROMISE.search(r) is None and CLAIM_EXTRA.search(r) is None


# Written laughter is read aloud: macOS says "Hehe" as "hee-hee". A line's
# leading laughter (hehe, haha, ha-ha, heh, teehee, lol...) is dropped before
# it is shown or spoken; voice.js has the same rule for the browser's voice.
LAUGH_START = re.compile(
    r"^(?:\s*(?:(?:he|ha|hi)(?:[\s-]*(?:he|ha|hi))+h?|heh|tee-?hee|lol|lmao|rofl)\b[\s,.!?:;~\u2026-]*)+",
    re.IGNORECASE,
)


def speakable(text: str) -> str:
    """`text` without leading written laughter, its first letter capitalised."""
    t = LAUGH_START.sub("", text or "")
    return t[:1].upper() + t[1:]


def chat_line(reply: str) -> str:
    """The model's reply as one spoken line: no stage directions or markdown,
    at most two sentences and CHAT_MAX_CHARS. "" when nothing is left."""
    t = re.sub(r"\*[^*]*\*|[#`_]", "", reply or "")
    t = speakable(" ".join(t.split()))
    parts = [p for p in re.split(r"(?<=[.!?][\"')\]])\s+|(?<=[.!?])\s+", t) if p]
    if len(parts) > 1 and not re.search(r"[.!?][\"')\]]*$", parts[-1]):
        parts = parts[:-1]  # cut by the token cap mid-sentence: end at the last full one
    t = " ".join(parts[:2]).strip()
    if len(t) > CHAT_MAX_CHARS:
        t = t[: CHAT_MAX_CHARS - 3].rsplit(" ", 1)[0] + "..."
    return t
