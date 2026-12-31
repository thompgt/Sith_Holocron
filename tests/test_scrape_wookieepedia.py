"""The page-to-note conversion, on fixed HTML. No network."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from scrape_wookieepedia import (  # noqa: E402
    html_to_note,
    keep_reviewed,
    note_filename,
    pick_aliases,
)

from src.vault import render_note  # noqa: E402

PAGE = """
<div class="mw-parser-output">
  <aside class="portable-infobox">
    <div data-source="species"><div class="pi-data-value">Muun<sup class="reference">[2]</sup></div></div>
    <div data-source="masters"><div class="pi-data-value"><a title="Darth Tenebrous">Darth Tenebrous</a></div></div>
    <div data-source="apprentices"><div class="pi-data-value">
      <a title="The Stranger">The Stranger</a> <a title="Palpatine">Darth Sidious</a></div></div>
    <div data-source="affiliation"><div class="pi-data-value"><a title="Sith">Sith</a></div></div>
  </aside>
  <p>Plagueis trained <a title="Palpatine">Sidious</a> in the ways of the
     <a title="Sith">Sith</a> and studied <a title="Midi-chlorian">midi-chlorians</a>.<sup class="reference">[1]</sup></p>
  <h2>Contents</h2>
  <h2>Biography[]</h2>
  <h3>Early life[]</h3>
  <p>He was born on <a title="Mygeeto">Mygeeto</a>.</p>
  <h3>Empty section[]</h3>
  <h2>Behind the scenes[]</h2>
  <p>Real-world production notes.</p>
</div>
"""

LINK_MAP = {"palpatine": "Darth Sidious", "darth sidious": "Darth Sidious", "sith": "Sith"}


def convert(max_chars=15000):
    return html_to_note("Darth Plagueis", PAGE, "character", ["Plagueis"], LINK_MAP, max_chars)


def test_frontmatter_has_source_licence_and_relations():
    meta, _ = convert()
    assert meta["title"] == "Darth Plagueis"
    assert meta["type"] == "character"
    assert meta["source"] == "https://starwars.fandom.com/wiki/Darth_Plagueis"
    assert meta["license"] == "CC BY-SA 3.0"
    assert meta["species"] == "Muun"
    # Only relations to pages in the vault become links; the rest are dropped.
    assert meta["apprentices"] == ["[[Darth Sidious]]"]
    assert meta["affiliation"] == ["[[Sith]]"]
    assert "masters" not in meta


def test_links_to_vault_pages_become_wikilinks_and_others_plain_text():
    _, body = convert()
    first = body.split("\n\n")[0]
    assert "[[Darth Sidious|Sidious]]" in first
    assert "[[Sith]]" in first
    assert "midi-chlorians" in first and "[[" not in first.split("studied")[1]
    assert "[1]" not in body


def test_headings_kept_empty_sections_and_out_of_universe_text_dropped():
    _, body = convert()
    assert "## Biography" in body
    assert "### Early life" in body
    assert "Empty section" not in body
    assert "Contents" not in body
    assert "production notes" not in body


def test_body_is_capped_at_a_block_boundary():
    _, body = convert(max_chars=50)
    assert body.startswith("Plagueis trained")
    assert "Biography" not in body


def test_relations_only_point_at_notes_of_the_right_type():
    types = {"Darth Sidious": "concept", "Sith": "organization"}
    meta, _ = html_to_note(
        "Darth Plagueis", PAGE, "character", [], LINK_MAP, title_types=types
    )
    assert "apprentices" not in meta  # Sidious typed as a concept here: refused
    assert meta["affiliation"] == ["[[Sith]]"]


def test_aliases_put_the_seed_name_first_and_drop_noise():
    redirects = ["Sheev Palpatine", "Palpatine", "Darth Sidious/Legends", "Emperor (Galactic Empire)"]
    assert pick_aliases("Darth Sidious", redirects, "Palpatine") == ["Palpatine", "Sheev Palpatine"]


def test_filenames_are_safe_on_windows():
    assert note_filename('What is "Order 66"?') == "What is -Order 66--.md"


POEM_PAGE = """
<div class="mw-parser-output">
  <p>The Code was a mantra of the <a title="Sith">Sith</a>.</p>
  <h2>The Code[]</h2>
  <div class="poem">Peace is a lie. There is only Passion.<br>Through Passion, I gain Strength.<br></div>
  <ul><li>Taught by <a title="Palpatine">Sidious</a></li><li>Recited by acolytes</li></ul>
  <div class="toc">Contents 1 The Code</div>
  <h2>Appearances[]</h2>
  <ul><li>Some comic (First appearance)</li></ul>
</div>
"""


def test_poems_and_lists_are_kept_but_navigation_is_not():
    _, body = html_to_note("Code of the Sith", POEM_PAGE, "concept", [], LINK_MAP)
    assert "> Peace is a lie. There is only Passion.\n> Through Passion, I gain Strength." in body
    assert "- Taught by [[Darth Sidious|Sidious]]\n- Recited by acolytes" in body
    assert "Contents" not in body
    assert "Some comic" not in body


def test_a_refresh_keeps_reviewed_links_and_removals(tmp_path):
    path = tmp_path / "Tarkin.md"
    old = {"title": "Tarkin", "type": "character", "homeworld": "Old",
           "training": [{"master": "[[Yoda]]", "order": "Jedi"}]}
    path.write_text(render_note(old, "Text."), encoding="utf-8")
    scraped = {"title": "Tarkin", "type": "character", "homeworld": "Eriadu",
               "masters": ["[[Darth Sidious]]"]}
    kept = keep_reviewed(scraped, path)
    assert "masters" not in kept
    assert kept["training"] == old["training"]
    assert kept["homeworld"] == "Eriadu"
