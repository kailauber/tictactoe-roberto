"""Filter transcription noise and identify urgent arm commands."""

import re

# During motion, stop/freeze/halt count anywhere. Wait must be an order, not “I can’t wait”.
VOICE_RESET = re.compile(
    r"^(?:(?:hey|roberto|okay|ok|alright|so|now|please),? )*(?:(?:can|could|would|will) you (?:please )?(?=reset (?:the |my )?(?:arm|robot|it)\b))?"
    r"(?:reset(?: (?:the |my )?(?:arm|robot|it))?|continue|undo)(?:[ ,]+(?:please|now|roberto))*[.!]*$"
)
_STOP_SURE = "stop|freeze|halt"
_STOP_WORDS = f"{_STOP_SURE}|wait|hold on|hold it"
VOICE_STOP = re.compile(rf"\b({_STOP_WORDS})\b")
VOICE_STOP_ANYWHERE = re.compile(rf"\b({_STOP_SURE})\b")
VOICE_STOP_COMMAND = re.compile(
    rf"^(?:(?:hey|roberto|okay|ok|please|no),? )*(?:{_STOP_WORDS})\b(?![?])"
    rf"(?:[ ,!.]+(?:a (?:moment|second|sec|minute)|please|roberto|there|now|it|{_STOP_WORDS}))*[.!]*$"
)

JUNK = {
    "you", "thank you.", "thanks for watching!", "bye.", "hello?", "oh.",
    "okay.", "ok.", ".", "!", "?", "[blank_audio]", "thank you", "bye",
    "yeah.", "hmm.", "mm-hmm.", "so.", "the", "bye, bye.", "bye bye.",
    "bye-bye.", "you're welcome.", "uh.", "um.", "right.", "mm.", "ah.",
    # whisper's known lines on silence and noise
    "thanks for watching.", "thank you for watching.", "thank you for watching!",
    "please subscribe.", "see you next time.", "thanks.", "thanks",
}  # fmt: skip
# Subtitle credits and web addresses whisper makes up on noise (lab
# 2026-12-11: "Subs by www.zeoranger.co.uk" was answered).
JUNK_RE = re.compile(
    r"\b(?:subs?|subtitles?|subtitled|captions?|captioned|transcri(?:bed|ption|pt))\b.{0,40}\bby\b"
    r"|www\.|\.(?:com|org|net|co\.uk|de|ch)\b|\bamara\b|\bsubscribe\b"
    # Whisper's video outros on noise (lab 2026-12-12: "And we'll see you next time." said goodbye)
    r"|\bsee you (?:all )?(?:in the )?next (?:time|video|week|episode)\b|\bthanks for watching\b"
    r"|^i'?m (?:very |so )?happy to be here\b"  # heard twice on noise, 2026-12-12
)
# Nothing but sounds ("Oh, oh, oh.", lab 2026-12-11): no words to act on.
FILLER = {
    "oh", "ah", "uh", "um", "umm", "hmm", "hm", "mm", "mhm", "ha", "haha", "hah", "huh", "eh", "wow", "whoa",
    "ooh", "aah", "aw", "aww", "shh", "shhh", "sh", "psst", "pst", "tsk", "phew", "whew", "whoosh", "woosh",
    "pfft", "ugh", "ta", "da", "tada", "boom", "bam", "yay", "woo", "woohoo",
}  # fmt: skip


def junk(text: str) -> str:
    """'' when `text` has words worth acting on, else why not (the junk list,
    a subtitle credit or web address, or nothing but filler sounds)."""
    t = text.strip().lower()
    if not t or t in JUNK or JUNK_RE.search(t):
        return "filtered"
    words = _words(t)
    if not words or all(w in FILLER for w in words):
        return "filler"
    if len(words) > 1 and all(len(w) == 1 for w in words):  # "T-t-t-t-t."
        return "stutter"
    return ""


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())
