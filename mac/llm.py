"""Local language model, used only for open conversation.

Everything the game depends on is decided by rules in core/. This module is
allowed to be slow, wrong or absent: every call site treats a failure as
"say nothing" rather than an error.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from collections import deque
from collections.abc import Iterator

from core.dialogue import PERSONA
from core.understand import Understanding, build_messages, parse

OLLAMA = "http://127.0.0.1:11434/api/chat"


class Llm:
    def __init__(self, model: str = "llama3.2:3b", keep_alive: str = "60m",
                 max_tokens: int = 70, persona: str | None = None) -> None:
        self.model, self.keep_alive, self.max_tokens = model, keep_alive, max_tokens
        self.persona = persona or PERSONA  # the system prompt prefix the warm-up caches
        self.history: deque[dict[str, str]] = deque(maxlen=8)
        self.ready = False
        self.error: str | None = None
        threading.Thread(target=self._warm, daemon=True).start()

    def _post(self, payload: dict, timeout: float = 30.0):
        req = urllib.request.Request(OLLAMA, json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def _warm(self) -> None:
        """Load the model and cache the persona prefix. Measured: 640 ms cold,
        375 ms warm, and prompt evaluation drops from 177 ms to 18 ms once the
        prefix is cached. The prefix is `persona`: the caller's prompts start with it."""
        try:
            self._post({"model": self.model,
                        "messages": [{"role": "system",
                                      "content": getattr(self, "persona", PERSONA)},
                                     {"role": "user", "content": "hi"}],
                        "stream": False, "keep_alive": self.keep_alive,
                        "options": {"num_predict": 1}}, timeout=120)
            self.ready = True
            self.reachable = True
        except Exception as e:
            self.error = str(e)
            hint = ""
            if getattr(e, "code", None) == 404:  # Ollama runs, the model is not there
                hint = f" (model {self.model} is not in Ollama: ollama pull {self.model})"
            print(f"llm warmup failed: {e}{hint}", file=sys.stderr)

    def reset(self) -> None:
        self.history.clear()

    def understand(self, text: str, in_game: bool = False,
                   timeout: float = 6.0) -> Understanding:
        """Decide what one utterance meant.

        Short and deterministic: a small token budget, zero temperature and a
        hard timeout, because this sits in front of every reply. Any failure
        returns plain chat, and the caller falls back to patterns.
        """
        try:
            r = self._post({
                "model": self.model,
                "messages": build_messages(text, in_game),
                "stream": False, "keep_alive": self.keep_alive,
                "options": {"num_predict": 60, "temperature": 0.0},
            }, timeout=timeout)
            return parse(json.loads(r.read())["message"]["content"])
        except Exception:
            self.reachable = False
            return Understanding()

    def quick(self, text: str, system: str, timeout: float = 2.5,
              max_tokens: int = 50, temperature: float = 0.4, enough: int = 0) -> str:
        """One short answer, no history: the web runner's chat. Returns "" on
        any failure (Ollama not running, timeout, bad reply); the caller then
        says a canned line. Temperature 0.4: fewer made-up facts. `enough` > 0:
        streamed, and cut at the first sentence end once the answer has that
        many characters (qwen2.5:7b makes ~22 tokens/s on the M4: a second
        sentence cost ~0.5 s more, 2026-12-05); closing the stream stops Ollama."""
        if enough > 0:
            return self._quick_stream(text, system, timeout, max_tokens, temperature, enough)
        try:
            r = self._post({
                "model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": text}],
                "stream": False, "keep_alive": self.keep_alive,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            }, timeout=timeout)
            return str(json.loads(r.read())["message"]["content"]).strip()
        except Exception:
            return ""

    def _quick_stream(self, text: str, system: str, timeout: float, max_tokens: int,
                      temperature: float, enough: int) -> str:
        import time

        acc = ""
        end = time.monotonic() + timeout
        try:
            with self._post({
                "model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": text}],
                "stream": True, "keep_alive": self.keep_alive,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            }, timeout=timeout) as stream:
                for line in stream:
                    d = json.loads(line)
                    acc += d.get("message", {}).get("content", "")
                    done = d.get("done") or time.monotonic() > end
                    tail = acc.rstrip().rstrip("\"')]\u201d\u2019")  # '...fun!"' ends a sentence too
                    if done or (len(acc.strip()) >= enough and tail.endswith((".", "!", "?"))):
                        break
            return acc.strip() if time.monotonic() <= end else ""
        except Exception:
            return ""

    def reply(self, text: str, context: str = "") -> Iterator[str]:
        """Yield whole sentences as they complete.

        Speaking sentence by sentence is what makes the reply start before the
        model has finished thinking.
        """
        self.history.append({"role": "user", "content": text})
        msgs: list[dict[str, str]] = [{"role": "system", "content": PERSONA}]
        if context:
            msgs.append({"role": "system",
                         "content": f"Current situation: {context}."})
        msgs += list(self.history)

        acc, full = "", ""
        try:
            stream = self._post({
                "model": self.model, "messages": msgs, "stream": True,
                "keep_alive": self.keep_alive,
                "options": {"num_predict": self.max_tokens, "temperature": 0.7},
            })
            for line in stream:
                d = json.loads(line)
                tok = d.get("message", {}).get("content", "")
                if tok:
                    acc += tok
                    full += tok
                    if tok.rstrip().endswith((".", "!", "?")) and len(acc.strip()) > 8:
                        yield acc.strip()
                        acc = ""
                if d.get("done"):
                    break
            if acc.strip():
                yield acc.strip()
            if full.strip():
                self.history.append({"role": "assistant", "content": full})
        except Exception as e:
            self.error = str(e)
            print("llm:", e, file=sys.stderr)
