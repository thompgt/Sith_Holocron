"""Conversation memory: what a follow-up question refers to, and what the model is shown.

"And who trained him?" names nobody, so neither search nor the graph can use it.
``resolve_follow_up`` puts the name back ("and who trained Darth Maul?") using
fixed rules and the names in the vault. No LLM is called: a rewrite by the model
would spend Groq quota and add a network wait on every follow-up, and could
invent a name. The rules only ever reuse a name that is already in the
conversation, and leave alone any question that stands on its own.

The server keeps no conversation. The client sends its recent turns with each
question, so all of them, "assistant" turns included, are untrusted input.
"""

import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from src.vault import Vault

#: Most earlier messages accepted with a question (six questions and answers),
#: and the longest one. All of them are used to work out who "him" is, which
#: costs no tokens.
MAX_HISTORY_MESSAGES = 12
MAX_HISTORY_MESSAGE_CHARS = 2000

#: What the model is shown is much less, because it is paid for on every
#: follow-up: the newest messages, each shortened, within one total.
PROMPT_MESSAGES = 6
PROMPT_MESSAGE_CHARS = 300
#: 1,200 characters is roughly 300 tokens. 0 shows the model no earlier messages.
PROMPT_TOTAL_CHARS = int(os.getenv("HOLOCRON_HISTORY_CHARS", "1200"))

#: Most names listed when a follow-up could mean several.
MAX_CANDIDATES = 3


class Turn(BaseModel):
    """One earlier message, as sent by the client."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_HISTORY_MESSAGE_CHARS)
    #: Who gave an assistant's answer; the persona can change mid-conversation.
    persona: str | None = Field(default=None, max_length=64)


# ------------------------------------------------------------ names in a text


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    title: str
    #: The name to put in place of a pronoun.
    name: str


#: Names everyone uses that are not aliases in the vault.
_EVERYDAY_NAMES = {
    "anakin": "Anakin Skywalker",
    "mace": "Mace Windu",
    "emperor": "Darth Sidious",
    "the emperor": "Darth Sidious",
}


class _Names:
    """Finds the vault's notes by name, and knows which pronoun fits each."""

    def __init__(self, vault: Vault):
        self.vault = vault
        self.titles = {
            **{name: title for name, title in _EVERYDAY_NAMES.items() if title in vault.notes},
            **vault.names(),
        }
        patterns = [
            r"[^\w-]+".join(map(re.escape, words))
            for name in sorted(self.titles, key=len, reverse=True)
            if (words := re.findall(r"[\w-]+", name))
        ]
        self.pattern = re.compile(
            rf"(?<![\w-])(?:{'|'.join(patterns) or '(?!)'})(?![\w-])", re.IGNORECASE
        )
        self._pronouns: dict[str, str] = {}
        self._found: dict[str, list[Mention]] = {}

    def find(self, text: str) -> list[Mention]:
        if text not in self._found:
            self._found[text] = self._search(text)
        return self._found[text]

    def _search(self, text: str) -> list[Mention]:
        found = []
        for match in self.pattern.finditer(text):
            key = " ".join(match[0].split()).casefold()
            title = self.titles.get(key)
            if title is None:  # Spelled with other punctuation than the note uses.
                if not (titles := self.vault.mentioned_in(match[0])):
                    continue
                title = titles[0]
            # A name only known here is replaced by the title, which the graph knows.
            name = title if key in _EVERYDAY_NAMES else match[0]
            found.append(Mention(match.start(), match.end(), title, name))
        return found

    def is_character(self, mention: Mention) -> bool:
        return self.vault.notes[mention.title].meta.type == "character"

    def fits(self, mention: Mention, pronoun: str) -> bool:
        """Whether "he", "she", "it" or "they" can stand for the note."""
        if pronoun == "they":
            return True
        if pronoun == "it" or not self.is_character(mention):
            return pronoun == "it" and not self.is_character(mention)
        if mention.title not in self._pronouns:
            # Notes have no gender field, but an article about Padmé says "she".
            body = self.vault.notes[mention.title].body
            he = len(re.findall(r"\b(?:he|him|his)\b", body, re.IGNORECASE))
            she = len(re.findall(r"\b(?:she|her|hers)\b", body, re.IGNORECASE))
            self._pronouns[mention.title] = "he" if he > she else "she" if she > he else ""
        return self._pronouns[mention.title] in ("", pronoun)


# ----------------------------------------------------------------- follow-ups

_PRONOUNS = {
    "he": "he", "him": "he", "his": "he",
    "she": "she", "her": "she", "hers": "she",
    "it": "it", "its": "it",
    "they": "they", "them": "they", "their": "they", "theirs": "they",
}
_PRONOUN_RE = re.compile(rf"\b(?:{'|'.join(_PRONOUNS)})\b", re.IGNORECASE)
_POSSESSIVE = {"his", "hers", "its", "their", "theirs"}
#: After "her", these show it is "who trained her and ...", not "her master".
_AFTER_OBJECT_HER = re.compile(
    r"\s*(?:$|[^\w\s]|(?:after|and|as|at|before|but|by|during|for|from|in|into|on|or|so|the|to|"
    r"up|when|while|with)\b)",
    re.IGNORECASE,
)
#: "Is it true that ...", "how long does it take to ...": "it" stands for nothing.
_EMPTY_IT = re.compile(r"\bit\b(?:\W+\w+){1,3}?\W+(?:to|that|if)\b", re.IGNORECASE)
#: "Did he fight Obi-Wan?": a subject here is never the person named after it.
_ASKED_SUBJECT = re.compile(
    r"\b(?:is|was|did|does|has|had|can|could|will|would|should|might|are|were|do|have)\s+$",
    re.IGNORECASE,
)
#: A capital inside a sentence: a name the vault may not have, such as Ahsoka.
_UNKNOWN_NAME = re.compile(r"(?<=[\w,;:] )(?!I\b)[A-Z][\w-]*")
#: Whole questions that only continue the last one.
_CONTINUES = re.compile(
    r"\W*(?:(?:and|but|so|ok|okay|please)\W+)?(?:(?:can you |please )?(?:tell me |say )?more"
    r"|go on|continue|elaborate|explain(?: that| more| further)?|why(?: not| is that)?"
    r"|how(?: so| come)?|what else|(?:and )?then(?: what)?"
    r"|what happened (?:next|then|after|after that|afterwards))(?:\W+please)?\W*",
    re.IGNORECASE,
)


def _asks_for_someone_else(question: str, names: _Names) -> bool:
    """Whether the answer is a person other than those named: "who trained Maul?",
    but not "who is Maul?"."""
    text = question
    for mention in reversed(names.find(question)):
        text = f"{text[:mention.start]}@{text[mention.end:]}"
    about = r"\bwho(?:\s+(?:is|was)|['’]?s)\s+@(?!['’]s\b|\s+\w+(?:ed|ght)\b)"
    return bool(
        re.search(r"\b(?:who|whom|whose|which)\b", text, re.IGNORECASE)
        and not re.search(about, text, re.IGNORECASE)
    )


def _unique(mentions: Sequence[Mention]) -> list[Mention]:
    return list({m.title: m for m in reversed(mentions)}.values())[::-1]


def _candidates(
    pronoun: str, exchanges: list[tuple[str, str]], names: _Names
) -> list[Mention]:
    """Who or what ``pronoun`` can mean, from the newest exchange that has any.

    One result is an answer; several are a choice that can't be settled here.
    """
    for question, answer in reversed(exchanges):
        asked = _unique([m for m in names.find(question) if names.fits(m, pronoun)])
        # Answers mention many things in passing, so only people are taken from them.
        others = _unique([
            m for m in names.find(answer)
            if names.is_character(m) and names.fits(m, pronoun)
        ])
        others = [m for m in others if m.title not in {a.title for a in asked}]
        if asked and not (others and _asks_for_someone_else(question, names)):
            return asked[:MAX_CANDIDATES]
        if len(others) == 1:
            return others
        if found := asked + others:
            return found[:MAX_CANDIDATES]
    return []


class _OwnNames:
    """What a question names itself, and so which of its pronouns need nothing."""

    def __init__(self, question: str, names: _Names):
        self.question = question
        self.names = names
        self.mentions = names.find(question)
        self.inside = {i for m in self.mentions for i in range(m.start, m.end)}
        unknown = (
            m.start() for m in _UNKNOWN_NAME.finditer(question) if m.start() not in self.inside
        )
        self.first_unknown = next(unknown, len(question))
        self._first: dict[str, int | None] = {}

    def first_fitting(self, pronoun: str) -> int | None:
        """Where the first name that ``pronoun`` could stand for begins."""
        if pronoun not in self._first:
            self._first[pronoun] = next(
                (m.start for m in self.mentions if self.names.fits(m, pronoun)), None
            )
        return self._first[pronoun]

    def explain(self, start: int, pronoun: str) -> bool:
        """Whether the pronoun at ``start`` needs nothing from the conversation."""
        if start in self.inside or self.first_unknown < start:
            return True
        # "It" is too often empty to replace beside a name: "or was it someone else?"
        if pronoun == "it" and (self.mentions or _EMPTY_IT.match(self.question, start)):
            return True
        first = self.first_fitting(pronoun)
        if first is None:
            return False
        asked_subject = pronoun in ("he", "she") and _ASKED_SUBJECT.search(
            self.question[max(0, start - 20):start]
        )
        return not (asked_subject and first > start)


def _resolve(question: str, exchanges: list[tuple[str, str]], names: _Names) -> str:
    own = _OwnNames(question, names)
    if not own.mentions and _CONTINUES.fullmatch(question):
        subjects = _candidates("they", exchanges, names)
        return _with_names(question, subjects)

    unsettled: list[Mention] = []
    meanings: dict[str, list[Mention]] = {}
    parts, position = [], 0
    for match in _PRONOUN_RE.finditer(question):
        word = match[0].casefold()
        pronoun = _PRONOUNS[word]
        if own.explain(match.start(), pronoun):
            continue
        if pronoun not in meanings:
            meanings[pronoun] = _candidates(pronoun, exchanges, names)
        found = meanings[pronoun]
        if len(found) != 1:
            unsettled += found
            continue
        possessive = word in _POSSESSIVE or (
            word == "her" and not _AFTER_OBJECT_HER.match(question, match.end())
        )
        parts += [question[position:match.start()], found[0].name + "'s" * possessive]
        position = match.end()
    return _with_names("".join(parts) + question[position:], _unique(unsettled))


def _with_names(question: str, mentions: list[Mention]) -> str:
    """Names beside the question rather than in it. Search finds them all, and the
    strict graph reader declines instead of guessing."""
    if not mentions:
        return question
    return f"{question} ({', '.join(m.name for m in mentions[:MAX_CANDIDATES])})"


def _exchanges(history: Sequence[Turn]) -> Iterator[tuple[str, str]]:
    """(question, answer) pairs. A question without an answer gets an empty one."""
    question = None
    for turn in history:
        if turn.role == "user":
            if question is not None:
                yield question, ""
            question = turn.content
        elif question is not None:
            yield question, turn.content
            question = None
    if question is not None:
        yield question, ""


def resolve_follow_up(question: str, history: Sequence[Turn], vault: Vault | None) -> str:
    """``question`` with what it refers to named, or unchanged if it needs nothing."""
    if not history or not vault or not vault.notes:
        return question
    if not (_PRONOUN_RE.search(question) or _CONTINUES.fullmatch(question)):
        return question
    names = _Names(vault)
    # Oldest first, so that a chain of "him" leads back to the name it began with.
    resolved: list[tuple[str, str]] = []
    for earlier, answer in _exchanges(history):
        resolved.append((_resolve(earlier, resolved, names), answer))
    return _resolve(question, resolved, names)


# ------------------------------------------------------------- for the prompt


def recent_turns(
    history: Sequence[Turn], total_chars: int | None = None
) -> list[tuple[Turn, str]]:
    """The newest turns that fit the prompt's limits, oldest first, with their
    shortened text. Each is put on one line, so a message can't imitate another."""
    left = PROMPT_TOTAL_CHARS if total_chars is None else total_chars
    kept: list[tuple[Turn, str]] = []
    for turn in reversed(history[-PROMPT_MESSAGES:]):
        text = " ".join(turn.content.split())
        if len(text) > PROMPT_MESSAGE_CHARS:
            text = text[: PROMPT_MESSAGE_CHARS - 1] + "…"
        if len(text) > left:
            break
        left -= len(text)
        if text:
            kept.append((turn, text))
    return kept[::-1]
