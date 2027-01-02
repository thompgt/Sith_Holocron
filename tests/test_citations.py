"""Tests for numbered sources and for dropping markers that point at nothing."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import src.api.server as server
from src.llm.citations import MarkerFilter, sources, strip_markers
from src.llm.persona_manager import PersonaManager
from src.retrieval.conversation import Turn
from tests.test_api_server import (  # noqa: F401  (the fixture resets module state)
    StubLLM,
    StubRetriever,
    make_engine,
    reset_rate_limiter,
    sse_frames,
)


def lore(text, title, url="https://starwars.fandom.com/wiki/X"):
    return Document(page_content=text, metadata={"type": "lore", "title": title, "url": url})


DOCS = [
    lore("Maul was trained by Sidious.", "Maul"),
    Document(page_content="At last.", metadata={"type": "dialogue", "character": "DARTH MAUL"}),
    lore("Sidious was born on Naboo.", "Darth Sidious"),
]


def filtered(chunks, count=2):
    markers = MarkerFilter(count)
    return "".join(markers.feed(chunk) for chunk in chunks) + markers.finish()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Trained by Sidious [1].", "Trained by Sidious [1]."),
        ("Trained by Sidious [3].", "Trained by Sidious."),
        ("Trained by Sidious [0].", "Trained by Sidious."),
        ("Both [1, 2].", "Both [1][2]."),
        ("Both [2, 9].", "Both [2]."),
        ("Both [1][2].", "Both [1][2]."),
        ("Both [1][1, 1].", "Both [1][1]."),
        ("Born there【2†L1-L3】.", "Born there[2]."),
        ("Born there【7†source】.", "Born there."),
        ("The [Rule of Two] stands.", "The [Rule of Two] stands."),
        ("Cut off [1", "Cut off"),
        ("An open [bracket", "An open [bracket"),
        ("Two  spaces\n\nand lines ", "Two  spaces\n\nand lines "),
    ],
)
def test_only_markers_for_real_passages_survive_however_the_text_is_split(text, expected):
    assert filtered([text]) == expected
    assert filtered(list(text)) == expected
    for cut in range(len(text)):
        assert filtered([text[:cut], text[cut:]]) == expected


def test_no_marker_survives_when_nothing_was_retrieved():
    assert filtered(["Surely [1]."], count=0) == "Surely."


def test_sources_are_the_lore_passages_in_order():
    found = sources(DOCS)
    assert [(s["id"], s["title"], s["passage"]) for s in found] == [
        (1, "Maul", "Maul was trained by Sidious."),
        (2, "Darth Sidious", "Sidious was born on Naboo."),
    ]


def test_source_numbers_match_the_prompt():
    context = PersonaManager().format_context(DOCS, numbered=True)
    for source in sources(DOCS):
        assert f"[{source['id']}] Source ({source['title']}): {source['passage']}" in context


def test_only_web_addresses_become_links():
    assert sources([lore("x", "X", url="javascript:alert(1)")])[0]["url"] is None


def test_numbers_from_earlier_answers_are_not_shown_to_the_model():
    history = [
        Turn(role="user", content="Who is Maul?"),
        Turn(role="assistant", content="An apprentice [1].", persona="VADER"),
    ]
    text = PersonaManager().format_conversation(history, "And then?", "And then?")
    assert "An apprentice." in text
    assert strip_markers("a [1][2] b [3, 4]") == "a b"


# --- in the stream ------------------------------------------------------


def ask(monkeypatch, chunks, **body):
    llm = StubLLM(chunks=chunks)
    monkeypatch.setattr(
        server, "engine", make_engine(retriever=StubRetriever(DOCS), llm=llm)
    )
    response = TestClient(server.app).post("/api/chat", json={"message": "hi", **body})
    frames = sse_frames(response.text)
    assert frames[-1] == "[DONE]"
    return [json.loads(f) for f in frames[:-1]], llm


def test_a_client_that_does_not_ask_gets_the_old_stream_and_prompt(monkeypatch):
    frames, llm = ask(monkeypatch, ("By Sidious", " [9]."))
    assert frames == [{"content": "By Sidious"}, {"content": " [9]."}]
    pm = PersonaManager()
    assert llm.calls[0] == (pm.get_system_prompt("VADER"), "hi", pm.format_context(DOCS))


def test_sources_come_first_and_invented_markers_are_removed(monkeypatch):
    frames, llm = ask(monkeypatch, ("By Sidious [", "1] of Naboo [", "9]", "."), citations=True)
    assert frames[0] == {"sources": sources(DOCS)}
    assert "".join(f["content"] for f in frames[1:]) == "By Sidious [1] of Naboo."
    system_prompt, _, context = llm.calls[0]
    assert "square brackets" in system_prompt
    for source in frames[0]["sources"]:
        assert source["passage"] in context


def test_an_answer_with_no_lore_has_an_empty_source_list(monkeypatch):
    monkeypatch.setattr(server, "engine", make_engine(retriever=StubRetriever([])))
    response = TestClient(server.app).post(
        "/api/chat", json={"message": "hi", "citations": True}
    )
    assert json.loads(sse_frames(response.text)[0]) == {"sources": []}
