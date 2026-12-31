"""One Markdown note in the lore vault.

A note is an Obsidian-compatible Markdown file: a YAML frontmatter block of
typed properties, then a body that links other notes with ``[[Title]]`` or
``[[Title|shown text]]``. Links may also appear inside frontmatter values
(``masters: ["[[Darth Tenebrous]]"]``), which is how typed relations are
written so that Obsidian's graph view and this code read the same edges.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

#: ``[[Target]]``, ``[[Target|alias]]`` and ``[[Target#Heading]]``. The target is
#: group 1; anything after ``#`` or ``|`` is display-only.
WIKILINK_RE = re.compile(r"\[\[([^\]\|#]+)(?:#[^\]\|]*)?(?:\|([^\]]*))?\]\]")

NoteType = Literal["character", "concept", "organization", "event", "place", "object"]

#: Frontmatter fields whose values are lists of links to other notes. Each one is
#: a typed edge in the graph, named after the field.
RELATION_FIELDS = ("masters", "apprentices", "affiliation", "related")


class Training(BaseModel):
    """One entry of an apprentice's ``training``: what a ``masters`` link means.

    Kept on the apprentice's note only, so there is one place to correct it.
    """

    model_config = ConfigDict(extra="forbid")

    master: str
    order: Literal["Jedi", "Sith"]
    #: Free text, such as "44–32 BBY". Left out where the notes don't say.
    period: str | None = None
    note: str | None = None


class Participant(BaseModel):
    """One character in an event note's ``participants``."""

    model_config = ConfigDict(extra="forbid")

    who: str
    role: str


class Frontmatter(BaseModel):
    """The properties every note must carry, and the typed relations it may.

    Unknown keys are allowed, so a hand-edited note in Obsidian can add its own
    properties without failing validation.
    """

    model_config = ConfigDict(extra="allow")

    title: str = Field(min_length=1)
    type: NoteType
    aliases: list[str] = Field(default_factory=list)
    source: str | None = None
    license: str | None = None
    canon: bool = True
    masters: list[str] = Field(default_factory=list)
    apprentices: list[str] = Field(default_factory=list)
    affiliation: list[str] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)
    training: list[Training] = Field(default_factory=list)
    participants: list[Participant] = Field(default_factory=list)
    species: str | None = None
    homeworld: str | None = None
    #: Persona ids allowed to "know" this note. Empty means every persona.
    known_by: list[str] = Field(default_factory=list)


class NoteError(ValueError):
    """A file that is not a valid note: no frontmatter, bad YAML, or bad fields."""


@dataclass
class Note:
    path: Path
    meta: Frontmatter
    body: str
    #: Link targets as written, in order of first appearance, body and frontmatter.
    links: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.meta.title

    def relations(self) -> dict[str, list[str]]:
        """Typed edges from frontmatter: field name -> link targets."""
        out: dict[str, list[str]] = {}
        for name in RELATION_FIELDS:
            targets = [t for value in getattr(self.meta, name) for t in link_targets(value)]
            if targets:
                out[name] = targets
        return out

    def species_name(self) -> str | None:
        """The species without the infobox's aside: "Human ( Naboo )" -> "Human"."""
        return (self.meta.species or "").split("(")[0].strip() or None

    def plain_text(self) -> str:
        """The body with link syntax reduced to the words a reader sees."""
        return strip_wikilinks(self.body)


def link_targets(text: str) -> list[str]:
    return [m.group(1).strip() for m in WIKILINK_RE.finditer(text)]


def strip_wikilinks(text: str) -> str:
    """``[[A|b]]`` -> ``b`` and ``[[A]]`` -> ``A``, for embedding and display."""
    return WIKILINK_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), text)


def split_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise NoteError("missing YAML frontmatter (the file must start with ---)")
    parts = text.split("\n---", 1)
    if len(parts) != 2:
        raise NoteError("frontmatter is not closed with a --- line")
    try:
        data = yaml.safe_load(parts[0][3:]) or {}
    except yaml.YAMLError as e:
        raise NoteError(f"frontmatter is not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise NoteError("frontmatter must be a mapping of properties")
    return data, parts[1].lstrip("\n")


def parse_note(path: Path) -> Note:
    data, body = split_frontmatter(path.read_text(encoding="utf-8"))
    try:
        meta = Frontmatter(**data)
    except ValidationError as e:
        raise NoteError(f"invalid frontmatter: {e}") from e

    seen: dict[str, None] = {}
    for target in link_targets(body):
        seen.setdefault(target, None)
    for name in RELATION_FIELDS:
        for value in getattr(meta, name):
            for target in link_targets(value):
                seen.setdefault(target, None)
    for value in [t.master for t in meta.training] + [p.who for p in meta.participants]:
        for target in link_targets(value):
            seen.setdefault(target, None)
    return Note(path=path, meta=meta, body=body, links=list(seen))


def render_note(meta: dict, body: str) -> str:
    """Serialise a note the way the scraper writes it, stable for clean diffs."""
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000).strip()
    return f"---\n{front}\n---\n\n{body.strip()}\n"
