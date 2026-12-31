from pathlib import Path

import pytest

from src.vault import NoteError, load_vault, parse_note, render_note, strip_wikilinks


def write(root: Path, rel: str, meta: dict, body: str = "") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_note(meta, body), encoding="utf-8")
    return path


@pytest.fixture
def vault_dir(tmp_path):
    write(
        tmp_path, "characters/Darth Sidious.md",
        {"title": "Darth Sidious", "type": "character", "aliases": ["Palpatine"],
         "masters": ["[[Darth Plagueis]]"],
         "training": [{"master": "[[Darth Plagueis]]", "order": "Sith"}]},
        "Sidious ruled the [[Galactic Empire|Empire]] and betrayed [[Darth Plagueis]].",
    )
    write(
        tmp_path, "characters/Darth Plagueis.md",
        {"title": "Darth Plagueis", "type": "character", "apprentices": ["[[Darth Sidious]]"]},
        "The Wise. Trained [[palpatine]].",
    )
    write(
        tmp_path, "organizations/Galactic Empire.md",
        {"title": "Galactic Empire", "type": "organization"},
        "Founded by Sidious.",
    )
    return tmp_path


# ------------------------------------------------------------------ notes


def test_parse_note_reads_frontmatter_body_and_links(vault_dir):
    note = parse_note(vault_dir / "characters/Darth Sidious.md")
    assert note.title == "Darth Sidious"
    assert note.meta.type == "character"
    assert note.meta.aliases == ["Palpatine"]
    assert note.links == ["Galactic Empire", "Darth Plagueis"]
    assert note.relations() == {"masters": ["Darth Plagueis"]}


def test_strip_wikilinks_keeps_the_words_a_reader_sees():
    text = "Sidious ruled the [[Galactic Empire|Empire]] after [[Order 66#Execution]]."
    assert strip_wikilinks(text) == "Sidious ruled the Empire after Order 66."


def test_note_without_frontmatter_is_rejected(tmp_path):
    path = tmp_path / "bad.md"
    path.write_text("Just text.", encoding="utf-8")
    with pytest.raises(NoteError, match="frontmatter"):
        parse_note(path)


def test_note_with_unknown_type_is_rejected(tmp_path):
    path = write(tmp_path, "x.md", {"title": "X", "type": "spaceship"})
    with pytest.raises(NoteError, match="invalid frontmatter"):
        parse_note(path)


def test_render_then_parse_round_trips(tmp_path):
    meta = {"title": "Mustafar", "type": "place", "aliases": [], "related": ["[[Anakin Skywalker]]"]}
    note = parse_note(write(tmp_path, "Mustafar.md", meta, "A volcanic world."))
    assert note.meta.related == ["[[Anakin Skywalker]]"]
    assert note.body.strip() == "A volcanic world."


# ------------------------------------------------------------------ vault


def test_links_resolve_by_title_or_alias_case_insensitively(vault_dir):
    vault = load_vault(vault_dir)
    assert vault.resolve("palpatine").title == "Darth Sidious"
    assert vault.resolve("  darth   sidious ").title == "Darth Sidious"
    assert vault.resolve("Darth Vader") is None


def test_graph_edges_and_neighbors(vault_dir):
    vault = load_vault(vault_dir)
    assert set(vault.outgoing("Darth Plagueis")) == {"Darth Sidious"}
    assert set(vault.backlinks("Galactic Empire")) == {"Darth Sidious"}
    assert vault.neighbors("Darth Plagueis", depth=1) == ["Darth Sidious"]
    assert vault.neighbors("Darth Plagueis", depth=2) == ["Darth Sidious", "Galactic Empire"]


def test_related_follows_only_the_named_relations_in_either_direction(vault_dir):
    write(
        vault_dir, "characters/Maul.md",
        {"title": "Maul", "type": "character", "masters": ["[[Darth Sidious]]"],
         "affiliation": ["[[Galactic Empire]]"]},
    )
    vault = load_vault(vault_dir)
    lineage = ("masters", "apprentices")

    # Maul lists Sidious as master; nothing points back from Sidious, and the
    # edge is still followed.
    assert vault.related(["Darth Sidious"], lineage) == ["Darth Plagueis", "Maul"]
    assert vault.related(["Maul"], lineage, depth=1) == ["Darth Sidious"]
    assert vault.related(["Maul"], lineage, depth=2) == ["Darth Sidious", "Darth Plagueis"]
    # Body links and unlisted relations are not edges here.
    assert "Galactic Empire" not in vault.related(["Maul"], lineage, depth=3)
    assert vault.related(["Maul"], ("affiliation",)) == ["Galactic Empire"]


def test_related_skips_the_seeds_and_unknown_titles(vault_dir):
    vault = load_vault(vault_dir)
    lineage = ("masters", "apprentices")
    assert vault.related(["Darth Sidious", "Darth Plagueis"], lineage) == []
    assert vault.related(["No Such Note"], lineage) == []


def test_mentioned_in_finds_titles_and_aliases_as_whole_words(vault_dir):
    vault = load_vault(vault_dir)
    assert vault.mentioned_in("Who trained Palpatine's master?") == ["Darth Sidious"]
    assert set(vault.mentioned_in("darth plagueis and the galactic empire")) == {
        "Darth Plagueis", "Galactic Empire",
    }
    # Part of a word is not a mention.
    assert vault.mentioned_in("Palpatines everywhere") == []


def test_clean_vault_validates(vault_dir):
    assert load_vault(vault_dir).validate() == []


def test_broken_link_fails_validation(vault_dir):
    write(vault_dir, "events/Order 66.md", {"title": "Order 66", "type": "event"},
          "Issued by [[Darth Sidious]] against the [[Jedi Order]].")
    problems = load_vault(vault_dir).validate()
    assert problems == ["Order 66: link to missing note [[Jedi Order]]"]


def test_duplicate_alias_fails_validation(vault_dir):
    write(vault_dir, "characters/Sheev.md",
          {"title": "Sheev", "type": "character", "aliases": ["Palpatine"]})
    problems = load_vault(vault_dir).validate()
    assert any("'palpatine' is claimed by several notes" in p for p in problems)


def test_a_title_beats_another_notes_alias(vault_dir):
    write(vault_dir, "characters/Palpatine.md", {"title": "Palpatine", "type": "character"})
    vault = load_vault(vault_dir)
    assert vault.resolve("Palpatine").title == "Palpatine"
    assert vault.validate() == []


def test_unparseable_file_is_reported_not_raised(vault_dir):
    (vault_dir / "broken.md").write_text("---\ntitle: [unclosed\n---\n", encoding="utf-8")
    vault = load_vault(vault_dir)
    assert "Darth Sidious" in vault.notes
    assert any(p.startswith("broken.md:") for p in vault.validate())


def test_non_note_files_are_skipped(vault_dir):
    (vault_dir / "README.md").write_text("# About this vault", encoding="utf-8")
    (vault_dir / "_template.md").write_text("no frontmatter", encoding="utf-8")
    (vault_dir / ".obsidian").mkdir()
    (vault_dir / ".obsidian" / "x.md").write_text("no frontmatter", encoding="utf-8")
    assert load_vault(vault_dir).validate() == []


def test_missing_vault_is_empty_not_an_error(tmp_path):
    vault = load_vault(tmp_path / "nope")
    assert vault.notes == {}
    assert vault.validate() == []


def test_orphans_are_listed(vault_dir):
    write(vault_dir, "places/Exegol.md", {"title": "Exegol", "type": "place"}, "Hidden world.")
    assert load_vault(vault_dir).orphans() == ["Exegol"]


# ------------------------------------------------- what the typed links mean


def lineage(tmp_path, *, masters=("[[Sidious]]",), training=(), sidious_type="character", **event):
    write(tmp_path, "Sidious.md", {"title": "Sidious", "type": sidious_type})
    write(tmp_path, "Maul.md", {"title": "Maul", "type": "character", "masters": list(masters),
                                "training": list(training)})
    if event:
        write(tmp_path, "Duel.md", {"title": "Duel", "type": "event", **event})
    return load_vault(tmp_path).validate()


SITH = {"master": "[[Sidious]]", "order": "Sith"}


def test_a_described_training_link_is_valid(tmp_path):
    assert lineage(tmp_path, training=[SITH]) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({}, "no training entry for Sidious"),
        ({"training": [SITH, SITH]}, "described twice"),
        ({"training": [SITH], "masters": []}, "not in either note's"),
        ({"training": [{**SITH, "master": "Sidious"}]}, "not a note link"),
        ({"training": [{**SITH, "order": "Nightsister"}]}, "order"),
        ({"training": [{**SITH, "perod": "32 BBY"}]}, "perod"),
        ({"training": [SITH], "sidious_type": "place"}, "only a character can train"),
        ({"training": [SITH], "participants": [{"who": "[[Duel]]", "role": "x"}]},
         "not a character link"),
        ({"training": [SITH], "participants": [{"who": "[[Maul]]", "role": "x"}] * 2},
         "listed twice"),
    ],
)
def test_a_link_that_makes_no_sense_is_reported(tmp_path, change, problem):
    assert problem in "\n".join(lineage(tmp_path, **change))
