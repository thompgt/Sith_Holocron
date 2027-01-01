"""The lore vault: a folder of notes, the links between them, and checks on both.

The vault is the source of truth for lore. The FAISS and BM25 indexes are built
from it and can always be rebuilt; the vault is what gets reviewed, edited (in
Obsidian or any editor) and committed. Files that are not notes are skipped:
anything under a dot-folder such as ``.obsidian/``, and any file whose name
starts with ``_`` or is ``README.md``.
"""

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from src.vault.note import Note, NoteError, link_targets, parse_note

#: Where the committed vault lives, relative to the repo root.
VAULT_DIR = "vault"


def _is_note_file(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part.startswith(".") for part in rel.parts):
        return False
    return path.name != "README.md" and not path.name.startswith("_")


_WORD_RE = re.compile(r"[\w-]+")


def _padded_words(text: str) -> str:
    """Casefolded words joined by single spaces, with a space at each end.

    The padding makes substring search a whole-word search: " maul " is in
    " who trained darth maul " but " mau " is not.
    """
    return f" {' '.join(_WORD_RE.findall(text.casefold()))} "


def _key(name: str) -> str:
    """Link resolution is case-insensitive and ignores surrounding space, as in Obsidian."""
    return " ".join(name.split()).casefold()


@dataclass
class Vault:
    root: Path
    notes: dict[str, Note] = field(default_factory=dict)
    #: Files that failed to parse, with the reason. Reported by validate().
    broken_files: dict[Path, str] = field(default_factory=dict)
    _index: dict[str, str] = field(default_factory=dict)
    #: Name (title or alias) claimed by more than one note.
    _clashes: dict[str, list[str]] = field(default_factory=dict)

    # ------------------------------------------------------------- lookup

    def resolve(self, name: str) -> Note | None:
        """The note a link target points at, by title or alias, or None."""
        title = self._index.get(_key(name))
        return self.notes.get(title) if title else None

    def names(self) -> dict[str, str]:
        """Every title and alias, casefolded, with the title of its note."""
        return dict(self._index)

    def outgoing(self, title: str) -> list[str]:
        """Titles of notes ``title`` links to, resolved, without duplicates."""
        note = self.notes[title]
        out: dict[str, None] = {}
        for target in note.links:
            hit = self.resolve(target)
            if hit is not None and hit.title != title:
                out.setdefault(hit.title, None)
        return list(out)

    def backlinks(self, title: str) -> list[str]:
        return [t for t in self.notes if title in self.outgoing(t)]

    def neighbors(self, title: str, depth: int = 1) -> list[str]:
        """Notes within ``depth`` links of ``title``, either direction, nearest first."""
        adjacency = self.adjacency()
        seen = {title}
        order: list[str] = []
        queue = deque([(title, 0)])
        while queue:
            current, d = queue.popleft()
            if d == depth:
                continue
            for nxt in sorted(adjacency.get(current, ())):
                if nxt not in seen:
                    seen.add(nxt)
                    order.append(nxt)
                    queue.append((nxt, d + 1))
        return order

    def related(
        self, titles: list[str], relations: tuple[str, ...], depth: int = 1
    ) -> list[str]:
        """Notes within ``depth`` typed edges of any of ``titles``, nearest first.

        Only the named relation fields count as edges, in either direction, so a
        note that lists Darth Sidious under ``masters`` and Sidious's own
        ``apprentices`` list both connect the pair. Plain body links are left
        out on purpose: at roughly 18 links a note, one body-link hop reaches
        most of a 47-note vault, which is no narrower than searching all of it.
        The starting titles themselves are not returned.
        """
        graph: dict[str, set[str]] = {t: set() for t in self.notes}
        for title, note in self.notes.items():
            for name, targets in note.relations().items():
                if name not in relations:
                    continue
                for target in targets:
                    hit = self.resolve(target)
                    if hit is not None and hit.title != title:
                        graph[title].add(hit.title)
                        graph[hit.title].add(title)

        seen = {t for t in titles if t in self.notes}
        order: list[str] = []
        queue = deque((t, 0) for t in titles if t in self.notes)
        while queue:
            current, d = queue.popleft()
            if d == depth:
                continue
            for nxt in sorted(graph[current]):
                if nxt not in seen:
                    seen.add(nxt)
                    order.append(nxt)
                    queue.append((nxt, d + 1))
        return order

    def mentioned_in(self, text: str) -> list[str]:
        """Titles of notes whose title or alias appears in ``text`` as whole words.

        Longest names first, and a shorter name inside a longer one already
        matched is skipped, so "Darth Sidious" does not also count as a mention
        of a note aliased "Sidious" twice over. Case-insensitive, like links.
        """
        return self.tag_mentions(text)[1]

    def tag_mentions(self, text: str) -> tuple[str, list[str]]:
        """``text`` as plain words with each note named in it replaced by its number.

        "Who trained Maul?" -> ("who trained @0", ["Maul"]), so a caller can read
        the sentence without knowing any names.
        """
        found: list[str] = []
        consumed = _padded_words(text)
        for name in sorted(self._index, key=len, reverse=True):
            needle = _padded_words(name)
            if needle.strip() and needle in consumed:
                title = self._index[name]
                if title not in found:
                    found.append(title)
                consumed = consumed.replace(needle, f" @{found.index(title)} ")
        return consumed.strip(), found

    def adjacency(self) -> dict[str, set[str]]:
        """Undirected link graph: title -> titles linked from or to it."""
        graph: dict[str, set[str]] = {t: set() for t in self.notes}
        for title in self.notes:
            for target in self.outgoing(title):
                graph[title].add(target)
                graph[target].add(title)
        return graph

    # --------------------------------------------------------- validation

    def unresolved_links(self) -> dict[str, list[str]]:
        """Note title -> link targets that match no note's title or alias."""
        out: dict[str, list[str]] = {}
        for title, note in self.notes.items():
            missing = [t for t in note.links if self.resolve(t) is None]
            if missing:
                out[title] = missing
        return out

    def orphans(self) -> list[str]:
        """Notes with no links in or out. Allowed, but usually a scrape gap."""
        graph = self.adjacency()
        return sorted(t for t, edges in graph.items() if not edges)

    def validate(self) -> list[str]:
        """Every problem that should fail a build, as readable lines. Empty is clean."""
        problems = [f"{p.relative_to(self.root)}: {why}" for p, why in self.broken_files.items()]
        problems += [
            f"name {name!r} is claimed by several notes: {', '.join(titles)}"
            for name, titles in self._clashes.items()
        ]
        problems += [
            f"{title}: link to missing note [[{target}]]"
            for title, targets in self.unresolved_links().items()
            for target in targets
        ]
        return problems + self._relation_problems()

    def training_pairs(self) -> set[tuple[str, str]]:
        """Every (master, apprentice) recorded on either note's lists."""
        pairs = set()
        for title, note in self.notes.items():
            relations = note.relations()
            for name in relations.get("masters", []):
                if hit := self.resolve(name):
                    pairs.add((hit.title, title))
            for name in relations.get("apprentices", []):
                if hit := self.resolve(name):
                    pairs.add((title, hit.title))
        return pairs

    def _relation_problems(self) -> list[str]:
        """Rules about what the typed links mean. Free Neo4j can't enforce them."""
        problems = []
        described = []
        for title, note in self.notes.items():
            for entry in note.meta.training:
                hit = self._linked(entry.master)
                if hit is None:
                    problems.append(f"{title}: training master {entry.master!r} is not a note link")
                else:
                    described.append((hit.title, title))
            if note.meta.participants and note.meta.type != "event":
                problems.append(f"{title}: only an event can have participants")
            seen = set()
            for entry in note.meta.participants:
                hit = self._linked(entry.who)
                if hit is None or hit.meta.type != "character":
                    problems.append(f"{title}: participant {entry.who!r} is not a character link")
                elif hit.title in seen:
                    problems.append(f"{title}: {hit.title} is listed twice in participants")
                else:
                    seen.add(hit.title)
        pairs = self.training_pairs()
        for master, apprentice in sorted(pairs | set(described)):
            if {self.notes[master].meta.type, self.notes[apprentice].meta.type} != {"character"}:
                problems.append(f"{master} -> {apprentice}: only a character can train a character")
            if master == apprentice:
                problems.append(f"{master} is listed as their own master")
        problems += [
            f"{apprentice}: no training entry for {master}, so nothing says whether it was "
            "Jedi or Sith"
            for master, apprentice in sorted(pairs - set(described))
        ]
        problems += [
            f"{apprentice}: training by {master} is not in either note's masters or apprentices"
            for master, apprentice in sorted(set(described) - pairs)
        ]
        problems += [
            f"{apprentice}: training by {master} is described twice"
            for master, apprentice in sorted(set(described))
            if described.count((master, apprentice)) > 1
        ]
        return problems

    def _linked(self, value: str) -> Note | None:
        """The note a frontmatter value links to, or None."""
        targets = link_targets(value)
        return self.resolve(targets[0]) if len(targets) == 1 else None


def load_vault(root: str | Path = VAULT_DIR) -> Vault:
    """Read every note under ``root``. Bad files are recorded, not raised."""
    root = Path(root)
    vault = Vault(root=root)
    if not root.is_dir():
        return vault

    claims: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.md")):
        if not _is_note_file(path, root):
            continue
        try:
            note = parse_note(path)
        except NoteError as e:
            vault.broken_files[path] = str(e)
            continue
        if note.title in vault.notes:
            vault.broken_files[path] = (
                f"title {note.title!r} is already used by "
                f"{vault.notes[note.title].path.relative_to(root)}"
            )
            continue
        vault.notes[note.title] = note
        for name in [note.title, *note.meta.aliases]:
            claims.setdefault(_key(name), [])
            if note.title not in claims[_key(name)]:
                claims[_key(name)].append(note.title)

    for key, titles in claims.items():
        if len(titles) == 1:
            vault._index[key] = titles[0]
        else:
            # A title always wins over another note's alias of the same name;
            # two titles or two aliases colliding is a real ambiguity.
            owners = [t for t in titles if _key(t) == key]
            if len(owners) == 1:
                vault._index[key] = owners[0]
            else:
                vault._clashes[key] = titles
    return vault
