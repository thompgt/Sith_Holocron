import json

import pytest

from src.ingestion.lore_processor import LoreProcessor


@pytest.fixture
def sample_lore_json(tmp_path):
    data = [
        {
            "url": "https://wiki.com/sith",
            "title": "Sith Code",
            "content": "Peace is a lie. There is only Passion."
        },
        {
            "url": "https://wiki.com/jedi",
            "title": "Jedi Code",
            "content": "There is no emotion, there is peace."
        }
    ]
    p = tmp_path / "test_lore.json"
    p.write_text(json.dumps(data))
    return str(p)

def test_lore_processor_chunks(sample_lore_json):
    processor = LoreProcessor(chunk_size=10, chunk_overlap=0)
    chunks = processor.process_file(sample_lore_json)

    assert len(chunks) > 0
    assert "Sith Code" in chunks[0].metadata["title"]
    assert "Peace" in chunks[0].page_content

def test_lore_processor_metadata(sample_lore_json):
    processor = LoreProcessor()
    chunks = processor.process_file(sample_lore_json)

    for chunk in chunks:
        assert "url" in chunk.metadata
        assert "title" in chunk.metadata
        assert "source" in chunk.metadata


def test_lore_chunks_are_typed_as_lore(sample_lore_json):
    """The type key is a cross-module contract, not decoration.

    HybridRetriever routes on it, PersonaManager.format_context renders on it,
    and PersonaAuditor's grounding check used to require it -- so when lore
    chunks shipped without it, grounding scored 0% against every real index
    while every test passed, because the tests all hand-built their Documents.
    """
    chunks = LoreProcessor().process_file(sample_lore_json)

    assert chunks
    assert {chunk.metadata["type"] for chunk in chunks} == {"lore"}


def test_process_vault_chunks_notes_with_links_flattened(tmp_path):
    (tmp_path / "characters").mkdir()
    (tmp_path / "characters" / "Darth Plagueis.md").write_text(
        "---\ntitle: Darth Plagueis\ntype: character\naliases: [Plagueis]\n"
        "source: https://starwars.fandom.com/wiki/Darth_Plagueis\n---\n\n"
        "He trained [[Darth Sidious|Palpatine]] in the ways of the [[Sith]].\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("Not a note.", encoding="utf-8")

    chunks = LoreProcessor().process_vault(tmp_path)

    assert len(chunks) == 1
    assert chunks[0].page_content == "He trained Palpatine in the ways of the Sith."
    meta = chunks[0].metadata
    assert meta["type"] == "lore"
    assert meta["title"] == "Darth Plagueis"
    assert meta["note_type"] == "character"
    assert meta["aliases"] == "Plagueis"
    assert meta["url"] == "https://starwars.fandom.com/wiki/Darth_Plagueis"
    assert meta["source"] == "characters/Darth Plagueis.md"
