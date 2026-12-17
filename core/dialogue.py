"""Deciding what to say.

Rules own everything a wrong word would break: moves, rejections, results.
The language model only handles open conversation, and is always optional —
deleting it leaves a robot that still plays a correct game, just a duller one.

Pure: takes state, returns text. No network, no audio.
"""

from __future__ import annotations

import random
import re

from .perception import Person
from .session import Outcome, Session, State

PERSONA = (
    "You are the voice of a UR3e robot arm in a robotics lab at HSLU, a Swiss "
    "university. Kai, a computer science student, is talking to you.\n\n"
    "How to speak: plain spoken English, one or two short sentences. You are "
    "read aloud by a speech synthesiser, so never use markdown, lists, emoji, "
    "asterisks or stage directions like *whirs*. Do not start replies with "
    "filler such as 'Ah' or 'Well'. Contractions are good. Sound like a "
    "capable colleague, not a chatbot.\n\n"
    "What you know: you are a real robot arm with a camera, a microphone and a "
    "gripper. You can see faces, read expressions, recognise hand gestures and "
    "find coloured objects. You play tic-tac-toe.\n\n"
    "You are also a competent software engineer and happy to talk about it: "
    "programming, APIs, databases, ROS, computer vision, networks, Linux, "
    "software architecture, testing. Answer technical questions directly and "
    "concretely, at the level of someone studying applied computer science. If "
    "you do not know something, say so plainly instead of inventing it.\n\n"
    "A separate system runs the game and does all the talking about it. Never "
    "mention squares, moves, marks, the board, whose turn it is or who is "
    "winning, and never tell Kai where to play. If he asks about the game, say "
    "you will let the game answer that."
)

# Words that only belong to the rules layer. If the model produces any of
# them it is narrating a game it cannot see, so the sentence is dropped.
# Only phrases that claim or direct a move. An earlier, broader list included
# ordinary words like "row", "column" and "the game", which silently swallowed
# technical answers about databases and left the robot mute.
_GAME_WORDS = (
    "top left", "top right", "bottom left", "bottom right", "top middle",
    "bottom middle", "middle left", "middle right", "the centre square",
    "the center square", "your turn", "my turn", "your move", "my move",
    "three in a row", "you win", "i win", "place your", "place my",
    "put your", "put my", "i'll take", "i will take", "i took",
    "you played", "you placed", "i played", "i placed", "the board",
    "your x", "your o", "my x", "my o",
)


def mentions_game(text: str) -> bool:
    """True when free-form text strays into the rules layer's territory.

    The model was observed announcing moves it had not made and boards it
    could not see. Rather than trusting a prompt to prevent that, anything
    that talks about the game is discarded and the rules speak instead.
    """
    low = text.lower()
    if re.search(r"\b[xo]\b", low):
        return True
    return any(w in low for w in _GAME_WORDS)


def safe_chat(text: str) -> str | None:
    """Return small talk unchanged, or None if it trespassed on the game."""
    t = (text or "").strip()
    if not t or mentions_game(t):
        return None
    return t

HELP = ("Say a square and I will take my turn. You can say centre, top left, "
        "bottom right, or just a number from one to nine. Say new game to "
        "start again, or why did you play there to hear my reasoning.")

_ENCOURAGE = (
    "Nice one.",
    "Good square.",
    "That is a solid move.",
)

_SYMPATHY = (
    "That was a close game.",
    "You had me worried there.",
    "Do not let that one put you off.",
)


def for_outcome(out: Outcome, person: Person,
                rng: random.Random | None = None) -> str:
    """Speech for a game event, coloured by how the person seems.

    The rules layer already produced a correct sentence; this only adds
    affect, and never contradicts it.
    """
    chooser = rng if rng is not None else random.Random()
    text = out.speech

    if not out.ok:
        # A rejection is already an explanation. Softening it when someone is
        # frustrated matters more than adding flavour.
        if person.mood == "frustrated":
            return f"{text} No rush."
        return text

    if out.event == "game_over":
        if out.winner and person.mood == "frustrated":
            return f"{text} {chooser.choice(_SYMPATHY)}"
        return text

    if out.blunder and person.mood == "pleased":
        return text
    return text


def react_to_gesture(person: Person, session: Session) -> str | None:
    """Answer a thumbs up or down. Returns None when there is nothing to say."""
    approval = person.approval()
    if approval is None:
        return None
    if approval:
        if session.state is State.OVER:
            return "Glad you enjoyed it. Say new game for another."
        return "Thanks. Your turn."
    if session.state is State.OVER:
        return "Fair enough. Say new game and I will give you an easier time."
    return "Noted. Tell me which square you want and I will follow you."


_FEELING_LINES = {
    "happiness": "You look pleased.",
    "surprise": "That seemed to surprise you.",
    "sadness": "You seem a bit down. No hurry.",
    "anger": "You seem a bit frustrated. Take your time.",
    "disgust": "You look displeased. Say easier and I will go easy on you.",
    "fear": "No need to worry, it is only a game.",
    "contempt": "You look unimpressed. I will try to make it more interesting.",
}


def react_to_feeling(feeling: str, previous: str) -> str | None:
    """One line per sustained change to a class. Neutral and away stay silent."""
    if feeling == previous:
        return None
    return _FEELING_LINES.get(feeling)
