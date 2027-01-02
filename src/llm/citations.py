"""Numbered sources, and keeping the model's [n] markers honest.

The lore passages placed in the prompt are numbered, the model is asked to mark
its statements with those numbers, and any number that was not in the prompt is
removed before the reader sees it. A marker shows which passage the model points
at. It is not proof that the passage supports the sentence.
"""

import re

from langchain_core.documents import Document

#: Longest bracketed text held back while waiting for its closing bracket.
MAX_MARKER_CHARS = 40

#: [1], [1, 2], and the 【1†source】 form that gpt-oss models fall back to.
_MARKER = re.compile(
    r"\s*(?:\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]|【\s*(\d+(?:\s*,\s*\d+)*)\s*(?:†[^】]{0,40})?】)"
)
#: The end of a chunk that could still turn into a marker, with the space before it.
_UNFINISHED = re.compile(
    rf"(?:\s+|\s*(?:\[[\d\s,]{{0,{MAX_MARKER_CHARS}}}|【[^】]{{0,{MAX_MARKER_CHARS}}}))$"
)


def lore_passages(docs: list[Document]) -> list[Document]:
    """The retrieved passages that count as sources, in prompt order.

    Dialogue lines are left out: the prompt offers them as examples of a voice,
    not as facts.
    """
    return [doc for doc in docs if doc.metadata.get("type", "lore") != "dialogue"]


def sources(docs: list[Document]) -> list[dict]:
    """What the client is told about each passage, numbered as in the prompt."""
    found = []
    for number, doc in enumerate(lore_passages(docs), start=1):
        url = doc.metadata.get("url") or ""
        found.append(
            {
                "id": number,
                "title": doc.metadata.get("title") or "Lore",
                "passage": doc.page_content,
                # Shown as a link, so nothing but a web address may pass.
                "url": url if url.startswith(("https://", "http://")) else None,
            }
        )
    return found


def strip_markers(text: str) -> str:
    """Text without any [n]. Used on earlier answers, whose numbers meant other passages."""
    return _MARKER.sub("", text)


class MarkerFilter:
    """Passes streamed text through, dropping markers for passages that do not exist.

    A marker can be split across chunks, so text that may be the start of one is
    held until the next chunk settles it. Call ``finish`` after the last chunk.
    """

    def __init__(self, count: int):
        self.count = count
        self._held = ""

    def _replace(self, match: re.Match) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1) or match.group(2))]
        known = [n for n in dict.fromkeys(numbers) if 1 <= n <= self.count]
        if not known:
            return ""
        space = match.group(0)[: len(match.group(0)) - len(match.group(0).lstrip())]
        return space + "".join(f"[{n}]" for n in known)

    def feed(self, chunk: str) -> str:
        text = self._held + chunk
        unfinished = _UNFINISHED.search(text)
        cut = unfinished.start() if unfinished else len(text)
        self._held = text[cut:]
        return _MARKER.sub(self._replace, text[:cut])

    def finish(self) -> str:
        """Whatever is still held, unless it is a marker that was cut off."""
        held, self._held = self._held, ""
        return re.sub(r"\s*(?:\[[\d\s,]*|【[^】]*)$", "", held)
