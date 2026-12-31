"""Scrape Wookieepedia pages into the lore vault as linked Markdown notes.

    python scripts/scrape_wookieepedia.py              # add notes that are missing
    python scripts/scrape_wookieepedia.py --refresh    # re-scrape every seed page,
                                                       # keeping reviewed links
    python scripts/scrape_wookieepedia.py --only Yoda  # one page

Reads the page list from scripts/vault_seeds.yml and writes one note per page
under vault/<type>s/. It uses the MediaWiki API rather than the rendered site,
identifies itself honestly, and waits between requests: Fandom rate-limits
scrapers, and the old version of this script lost most of its pages to that.

Wookieepedia text is CC BY-SA 3.0, so every note records its source page and
licence in its frontmatter.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import requests
import yaml
from bs4 import BeautifulSoup, NavigableString, Tag

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vault import VAULT_DIR, render_note, split_frontmatter  # noqa: E402

API = "https://starwars.fandom.com/api.php"
WIKI = "https://starwars.fandom.com/wiki/"
SEEDS_PATH = Path(__file__).with_name("vault_seeds.yml")
USER_AGENT = "SithHolocronLoreVault/1.0 (+https://github.com/thompgt/Sith_Holocron)"
LICENSE = "CC BY-SA 3.0"

#: Seconds between API requests.
REQUEST_DELAY = 1.5

#: Longest note body kept, in characters. Character pages run to 100k+; the
#: lead and early biography carry most of what a question needs.
DEFAULT_MAX_CHARS = 15000

#: Most aliases kept per note. Popular pages have hundreds of redirects, most
#: of them misspellings.
MAX_ALIASES = 12

#: Sections after which an article stops being in-universe lore.
STOP_SECTIONS = (
    "behind the scenes", "appearances", "non-canon appearances", "sources",
    "notes and references", "external links", "explore all of wookieepedia",
)

#: Infobox fields that become typed [[link]] relations, by data-source name.
RELATION_SOURCES = {"masters": "masters", "apprentices": "apprentices", "affiliation": "affiliation"}

#: Note types a relation may point at. Infobox cells carry asides ("trained in
#: the dark side", "Jedi (formerly)"), so without this Sidious gets the dark
#: side as an apprentice.
RELATION_TARGET_TYPES = {
    "masters": {"character"},
    "apprentices": {"character"},
    "affiliation": {"organization", "concept"},
}

#: Infobox fields kept as plain text properties.
TEXT_SOURCES = ("species", "homeworld", "born", "died", "founded", "dissolved", "date", "outcome")

#: Properties reviewed or added by hand. A refresh keeps them exactly as the
#: note has them, including a link that was removed: the infoboxes list Tarkin as
#: Sidious's apprentice, for instance.
REVIEWED_FIELDS = (
    "masters", "apprentices", "affiliation", "related", "training", "participants",
    "species", "known_by",
)

FOLDERS = {
    "character": "characters", "concept": "concepts", "organization": "organizations",
    "event": "events", "place": "places", "object": "objects",
}

_ILLEGAL_FILENAME = re.compile(r'[<>:"/\\|?*]')
_CITATION = re.compile(r"\[\s*\d+\s*\]|\[source\]|\[[a-z]\]")


# --------------------------------------------------------------------- HTTP


class Client:
    def __init__(self, delay: float = REQUEST_DELAY):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delay = delay
        self._last = 0.0

    def get(self, **params) -> dict:
        params = {"format": "json", "formatversion": 2, **params}
        for attempt in range(4):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            response = self.session.get(API, params=params, timeout=30)
            if response.status_code == 429 or response.status_code >= 500:
                backoff = int(response.headers.get("Retry-After", 0)) or 10 * (attempt + 1)
                print(f"  HTTP {response.status_code}; waiting {backoff}s", file=sys.stderr)
                time.sleep(backoff)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError(f"gave up after repeated throttling: {params.get('page') or params}")


# ------------------------------------------------------------ name resolution


def resolve_titles(client: Client, names: list[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Map each seed name to its canonical page title, and each title to its redirects.

    Returns ``(canonical, aliases)``. Names that are not pages are left out of
    ``canonical`` and reported by the caller.
    """
    canonical: dict[str, str] = {}
    aliases: dict[str, list[str]] = {}
    for i in range(0, len(names), 50):
        batch = names[i : i + 50]
        params = {
            "action": "query", "titles": "|".join(batch), "redirects": 1,
            "prop": "redirects", "rdnamespace": 0, "rdlimit": "max",
        }
        while True:
            data = client.get(**params)
            query = data.get("query", {})
            hop = {n["from"]: n["to"] for n in query.get("normalized", [])}
            hop.update({r["from"]: r["to"] for r in query.get("redirects", [])})
            pages = {p["title"]: p for p in query.get("pages", [])}
            for name in batch:
                title = name
                for _ in range(3):
                    title = hop.get(title, title)
                if title in pages and not pages[title].get("missing"):
                    canonical[name] = title
            for title, page in pages.items():
                for r in page.get("redirects", []):
                    aliases.setdefault(title, []).append(r["title"])
            if "continue" not in data:
                break
            params.update(data["continue"])
    return canonical, aliases


def pick_aliases(title: str, redirects: list[str], seed_name: str) -> list[str]:
    """A short, useful alias list: the seed name first, then short clean redirects."""
    out: list[str] = []
    for name in [seed_name, *sorted(redirects, key=len)]:
        if (
            name.casefold() != title.casefold()
            and name not in out
            and len(name) <= 40
            and not any(c in name for c in "/()")
        ):
            out.append(name)
    return out[:MAX_ALIASES]


# --------------------------------------------------------------- conversion


def note_filename(title: str) -> str:
    return _ILLEGAL_FILENAME.sub("-", title).strip() + ".md"


def _clean(text: str) -> str:
    text = _CITATION.sub("", text)
    return re.sub(r"[ \t]+", " ", text).replace(" ,", ",").replace(" .", ".").strip()


def _inline(node: Tag, link_map: dict[str, str]) -> str:
    """Text of a paragraph, with links to vault pages as [[wikilinks]]."""
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag):
            if child.name == "sup" or "reference" in (child.get("class") or []):
                continue
            if child.name == "a" and child.get("title"):
                text = child.get_text()
                target = link_map.get(child["title"].casefold())
                if target and text.strip():
                    parts.append(f"[[{target}]]" if text == target else f"[[{target}|{text}]]")
                else:
                    parts.append(text)
            else:
                parts.append(_inline(child, link_map))
    return "".join(parts)


def _infobox(
    soup: BeautifulSoup, link_map: dict[str, str], title_types: dict[str, str] | None = None
) -> dict:
    fields: dict = {}
    box = soup.select_one("aside.portable-infobox")
    if box is None:
        return fields
    for item in box.select("[data-source]"):
        source = item.get("data-source")
        value = item.select_one(".pi-data-value") or item
        if source in RELATION_SOURCES:
            links = []
            for a in value.select("a[title]"):
                target = link_map.get(a["title"].casefold())
                allowed = RELATION_TARGET_TYPES[RELATION_SOURCES[source]]
                if title_types is not None and title_types.get(target) not in allowed:
                    continue
                if target and f"[[{target}]]" not in links:
                    links.append(f"[[{target}]]")
            if links:
                fields[RELATION_SOURCES[source]] = links
        elif source in TEXT_SOURCES:
            for sup in value.select("sup"):
                sup.decompose()
            text = _clean(" ".join(value.get_text(" ", strip=True).split()))
            if text:
                fields[source] = text
    return fields


def html_to_note(
    title: str,
    html: str,
    note_type: str,
    aliases: list[str],
    link_map: dict[str, str],
    max_chars: int = DEFAULT_MAX_CHARS,
    title_types: dict[str, str] | None = None,
) -> tuple[dict, str]:
    """Convert a parsed article into note frontmatter and a Markdown body."""
    soup = BeautifulSoup(html, "html.parser")
    meta: dict = {
        "title": title,
        "type": note_type,
        "aliases": aliases,
        "source": WIKI + title.replace(" ", "_"),
        "license": LICENSE,
        "canon": True,
    }
    meta.update(_infobox(soup, link_map, title_types))

    root = soup.select_one("div.mw-parser-output") or soup
    blocks: list[str] = []
    size = 0
    for node in root.find_all(["p", "h2", "h3", "div", "ul", "ol", "blockquote"], recursive=False):
        if node.name in ("h2", "h3"):
            heading = _clean(node.get_text().replace("[]", "").replace("[edit]", ""))
            if heading.casefold().startswith(STOP_SECTIONS):
                break
            if heading.casefold() == "contents":
                continue
            block = ("## " if node.name == "h2" else "### ") + heading
        elif node.name in ("ul", "ol"):
            items = [_clean(_inline(li, link_map)) for li in node.find_all("li", recursive=False)]
            block = "\n".join(f"- {item}" for item in items if item)
        elif node.name == "blockquote" or "poem" in (node.get("class") or []):
            # Poems carry mantras such as the Code of the Sith, one line per
            # <br>. Keep the line breaks, as a Markdown quote.
            for br in node.find_all("br"):
                br.replace_with("\n")
            lines = [_clean(line) for line in _inline(node, link_map).split("\n")]
            block = "\n".join(f"> {line}" for line in lines if line)
        elif node.name == "div":
            continue  # infobox wrappers, tables of contents, galleries, navboxes
        else:
            block = _clean(_inline(node, link_map))
        if not block:
            continue
        if size + len(block) > max_chars and size:
            break
        blocks.append(block)
        size += len(block)

    # Drop headings left with nothing under them: those followed by the end or
    # by a heading at the same or a higher level. "## Biography" directly
    # followed by "### Early life" is kept.
    def level(block: str) -> int:
        return len(block) - len(block.lstrip("#")) if block.startswith("#") else 0

    body: list[str] = []
    for i, block in enumerate(blocks):
        if level(block):
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            if nxt is None or 0 < level(nxt) <= level(block):
                continue
        body.append(block)
    return meta, "\n\n".join(body)


def keep_reviewed(meta: dict, path: Path) -> dict:
    """``meta`` with the reviewed properties of the note already at ``path``."""
    old, _ = split_frontmatter(path.read_text(encoding="utf-8"))
    kept = {name: value for name, value in meta.items() if name not in REVIEWED_FIELDS}
    merged = kept | {name: old[name] for name in REVIEWED_FIELDS if name in old}
    # The old order first, so a refresh shows only real changes in a diff.
    return {name: merged[name] for name in [*old, *merged] if name in merged}


# ---------------------------------------------------------------------- main


def load_seeds(path: Path = SEEDS_PATH) -> list[tuple[str, str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [(name, note_type) for note_type, names in data.items() for name in names]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--vault", default=VAULT_DIR)
    parser.add_argument("--refresh", action="store_true", help="re-scrape notes that already exist")
    parser.add_argument("--only", action="append", default=[], help="seed name to scrape (repeatable)")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    args = parser.parse_args(argv)

    seeds = load_seeds()
    client = Client()
    canonical, redirects = resolve_titles(client, [name for name, _ in seeds])
    missing = [name for name, _ in seeds if name not in canonical]
    for name in missing:
        print(f"  not found on Wookieepedia, skipped: {name}", file=sys.stderr)

    # Every name a link might use for a vault page -> the page's note title.
    link_map: dict[str, str] = {}
    alias_lists: dict[str, list[str]] = {}
    title_types: dict[str, str] = {}
    for name, note_type in seeds:
        if name not in canonical:
            continue
        title = canonical[name]
        title_types[title] = note_type
        alias_lists[title] = pick_aliases(title, redirects.get(title, []), name)
        for n in [title, name, *redirects.get(title, [])]:
            link_map.setdefault(n.casefold(), title)

    vault = Path(args.vault)
    wanted = {n.casefold() for n in args.only}
    written = skipped = failed = 0
    for name, note_type in seeds:
        if name not in canonical or (wanted and name.casefold() not in wanted):
            continue
        title = canonical[name]
        path = vault / FOLDERS[note_type] / note_filename(title)
        if path.exists() and not args.refresh:
            skipped += 1
            continue
        print(f"Scraping {title}...")
        try:
            data = client.get(action="parse", page=title, prop="text", redirects=1)
            html = data["parse"]["text"]
        except Exception as e:  # one bad page must not lose the rest
            print(f"  failed: {e}", file=sys.stderr)
            failed += 1
            continue
        meta, body = html_to_note(
            title, html, note_type, alias_lists[title], link_map, args.max_chars, title_types
        )
        if not body:
            print(f"  no article text found for {title}; not written", file=sys.stderr)
            failed += 1
            continue
        if path.exists():
            meta = keep_reviewed(meta, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_note(meta, body), encoding="utf-8", newline="\n")
        written += 1

    print(f"Wrote {written}, kept {skipped} existing, {failed} failed, {len(missing)} not found.")
    return 1 if written == 0 and skipped == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
