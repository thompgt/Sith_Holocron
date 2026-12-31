"""The optional Neo4j graph: when it is used, and when the vault stands in.

The last tests need a real Neo4j and are skipped without one. They replace the
lore graph in it, so point them at the local one and reload afterwards if needed:

    HOLOCRON_TEST_NEO4J=1 pytest tests/test_graph.py
"""

import os

import pytest
from neo4j.exceptions import ServiceUnavailable

from src.graph import (
    GraphUnavailable,
    Neo4jGraph,
    graph_data,
    load_graph,
    neo4j_graph,
    open_graph,
)
from src.observability import metrics
from src.vault import load_vault, render_note

LINEAGE = ("masters", "apprentices")


class DownDriver:
    """A driver whose database is switched off."""

    def __init__(self):
        self.calls = 0
        self.closed = False

    def session(self, **_):
        self.calls += 1
        raise ServiceUnavailable("connection refused")

    def execute_query(self, *_, **__):
        raise ServiceUnavailable("connection refused")

    def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def vault():
    return load_vault("vault")


def fallbacks():
    return metrics.GRAPH_FALLBACKS._value.get()


def test_the_vault_is_used_unless_neo4j_is_asked_for(vault, monkeypatch):
    monkeypatch.delenv("HOLOCRON_GRAPH", raising=False)
    monkeypatch.setattr(neo4j_graph, "connect", lambda: pytest.fail("contacted Neo4j"))
    assert open_graph(vault) is vault


def test_an_unknown_choice_is_an_error(vault, monkeypatch):
    monkeypatch.setenv("HOLOCRON_GRAPH", "neo4")
    with pytest.raises(ValueError, match="HOLOCRON_GRAPH"):
        open_graph(vault)


def test_startup_uses_the_vault_when_neo4j_is_off(vault, monkeypatch):
    driver = DownDriver()
    monkeypatch.setenv("HOLOCRON_GRAPH", "neo4j")
    monkeypatch.setattr(neo4j_graph, "connect", lambda: driver)
    before = fallbacks()
    assert open_graph(vault) is vault
    assert driver.closed
    assert fallbacks() == before + 1


def test_an_outage_falls_back_and_does_not_retry_on_every_question(vault):
    driver = DownDriver()
    graph = Neo4jGraph(driver, fallback=vault)
    before = fallbacks()
    expected = vault.related(["Maul"], LINEAGE, depth=2)
    assert expected
    assert graph.related(["Maul"], LINEAGE, depth=2) == expected
    assert graph.related(["Maul"], LINEAGE, depth=2) == expected
    assert driver.calls == 1
    assert fallbacks() == before + 2


def test_without_a_fallback_an_outage_is_an_error(vault):
    with pytest.raises(GraphUnavailable):
        Neo4jGraph(DownDriver()).related(["Maul"], LINEAGE)


def test_both_sides_of_a_training_link_become_one_edge(vault):
    nodes, edges = graph_data(vault)
    assert len(nodes) == len(vault.notes)
    pairs = [(start, end) for start, end, _ in edges["TRAINED"]]
    assert pairs.count(("Darth Sidious", "Maul")) == 1
    assert ("Maul", "Darth Sidious") not in pairs


# ------------------------------------------------------------ real Neo4j

needs_neo4j = pytest.mark.skipif(
    not os.getenv("HOLOCRON_TEST_NEO4J"), reason="set HOLOCRON_TEST_NEO4J=1 with Neo4j running"
)


@pytest.fixture
def driver(vault):
    with neo4j_graph.connect() as driver:
        yield driver
        load_graph(driver, vault)


@needs_neo4j
def test_loading_twice_gives_the_same_graph(vault, driver):
    counts = load_graph(driver, vault)
    assert load_graph(driver, vault) == counts
    [notes] = driver.execute_query("MATCH (n:Note) RETURN count(n) AS n").records
    assert notes["n"] == counts["Note"] == len(vault.notes)
    stored = driver.execute_query(
        "MATCH (:Note)-[r]->(:Note) RETURN type(r) AS kind, count(r) AS n"
    ).records
    assert {r["kind"]: r["n"] for r in stored} == {
        kind: n for kind, n in counts.items() if kind != "Note" and n
    }


@needs_neo4j
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_neo4j_reaches_the_same_notes_as_the_vault(vault, driver, depth):
    load_graph(driver, vault)
    graph = Neo4jGraph(driver)
    for title in vault.notes:
        assert set(graph.related([title], LINEAGE, depth)) == set(
            vault.related([title], LINEAGE, depth)
        ), title
    seeds = ["Maul", "Luke Skywalker"]
    assert set(graph.related(seeds, LINEAGE, depth)) == set(vault.related(seeds, LINEAGE, depth))
    assert graph.related([], LINEAGE, depth) == []


@needs_neo4j
def test_a_graph_from_other_notes_is_refused(vault, driver, tmp_path):
    (tmp_path / "Maul.md").write_text(
        render_note({"title": "Maul", "type": "character"}, "Old."), encoding="utf-8"
    )
    load_graph(driver, load_vault(tmp_path))
    with pytest.raises(GraphUnavailable, match="load_graph"):
        Neo4jGraph(driver).check(vault)
    load_graph(driver, vault)
    Neo4jGraph(driver).check(vault)
