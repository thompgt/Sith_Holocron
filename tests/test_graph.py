"""The optional Neo4j graph: when it is used, and when the vault stands in.

The last tests need a real Neo4j and are skipped without one. They replace the
lore graph in it, so point them at the local one and reload afterwards if needed:

    HOLOCRON_TEST_NEO4J=1 pytest tests/test_graph.py
"""

import os
import time

import pytest
from neo4j.exceptions import ServiceUnavailable

from src.eval.graph_eval import load_graph_cases
from src.graph import (
    GraphUnavailable,
    Neo4jGraph,
    answer_question,
    explorer_graph,
    graph_data,
    load_graph,
    neo4j_graph,
    open_graph,
    try_answer,
)
from src.graph.questions import _Reader
from src.observability import metrics
from src.vault import load_vault, render_note

LINEAGE = ("masters", "apprentices")

#: "Which Sith fought in the Invasion of Naboo?" also returns Anakin, who was a
#: child then: affiliations have no dates.
KNOWN_WRONG = {"blind2-03"}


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


def test_edges_carry_what_the_notes_say_about_them(vault):
    _, edges = graph_data(vault)
    found = {(kind, a, b): p for kind, rows in edges.items() for a, b, p in rows}
    assert found["TRAINED", "Darth Sidious", "Dooku"] == {"order": "Sith", "period": "32–19 BBY"}
    assert found["TOOK_PART_IN", "Obi-Wan Kenobi", "Duel on Mustafar"] == {"role": "won the duel"}
    assert ("OF_SPECIES", "Padmé Amidala Naberrie", "Human") in found
    assert ("FROM", "Luke Skywalker", "Tatooine") in found


def test_the_map_has_every_note_and_only_edges_between_its_nodes(vault):
    graph = explorer_graph(vault)
    ids = [node["id"] for node in graph["nodes"]]
    assert len(ids) == len(set(ids))
    assert set(vault.notes) <= set(ids)
    assert {e[end] for e in graph["edges"] for end in ("source", "target")} <= set(ids)
    maul = next(node for node in graph["nodes"] if node["id"] == "Maul")
    assert maul["summary"].startswith("Maul was") and "[[" not in maul["summary"]
    assert maul["source"] and maul["license"]


def test_the_chat_gets_no_facts_without_neo4j(vault):
    question = "Who trained the most apprentices?"
    assert try_answer(question, vault, vault) is None
    assert try_answer(question, None, None) is None
    before = fallbacks()
    assert try_answer(question, vault, Neo4jGraph(DownDriver(), fallback=vault)) is None
    assert fallbacks() == before + 1


# ------------------------------------------------------- reading questions


def read(question, vault):
    """What the reader makes of a question, in words, or None."""
    reader = _Reader(question, vault)
    if ends := reader.connection():
        return ends
    reader.reduce_terms()
    measures = reader.read_measures()
    conditions = reader.read_conditions()
    return None if conditions is None else {c.words() for c in [*conditions, *measures]} or None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Which Sith apprentices were first trained by a Jedi?",
         {"had Sith training", "had Jedi training"}),
        ("How many apprentices did Darth Sidious train?", {"an apprentice of Darth Sidious"}),
        ("Who trained Maul?", {"a master of Maul"}),
        ("who has had more than one master", {"at least 2 masters"}),
        ("who only ever had a single apprentice", {"exactly 1 apprentice"}),
        ("which characters aren't human", {"not Human"}),
        ("was anybody at both Yavin and Endor? who",
         {"took part in Battle of Yavin", "took part in Battle of Endor"}),
        ("How is Yoda connected to Darth Vader?", ("Yoda", "Anakin Skywalker")),
    ],
)
def test_questions_about_links_are_understood(vault, question, expected):
    assert read(question, vault) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Who is Qui-Gon Jinn?",
        "Tell me about Darth Maul",
        "What did Obi-Wan Kenobi do during the Clone Wars?",
        # Each of these looks like a question about links but for a word or two.
        "Which Sith apprentices betrayed their master?",
        "Which Sith lord is the most powerful?",
        "Who was not trained by Yoda?",
        "Who was Anakin's first master?",
        "who killed the most jedi during order 66",
        "which jedi did Obi-Wan trust the most during the clone wars?",
        "",
        "???",
    ],
)
def test_a_question_with_anything_unclear_is_left_to_search(vault, question):
    assert read(question, vault) is None


@pytest.mark.parametrize(
    "question",
    ["more than " * 60, "the most " * 60, "trained by a jedi and " * 25, "a a a a " * 65,
     "Maul's master's " * 30, "at least two or more " * 25, "9" * 500, "who trained " * 45],
)
def test_no_message_takes_long_to_read(vault, question):
    # A slow pattern would let one message hold up the server.
    started = time.perf_counter()
    read(question[:500], vault)
    assert time.perf_counter() - started < 1


def test_the_reader_never_puts_the_question_into_cypher(vault):
    class Recorder(Neo4jGraph):
        def __init__(self):
            self.queries = []

        def read(self, query, **parameters):
            self.queries.append(query)
            return []

    graph = Recorder()
    for case in load_graph_cases(vault):
        answer_question(case.query, vault, graph)
    assert graph.queries
    for query in graph.queries:
        assert not [title for title in vault.notes if title in query], query
        assert "'" not in query and '"' not in query, query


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
        "MATCH (:Note)-[r]->() RETURN type(r) AS kind, count(r) AS n"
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


@needs_neo4j
def test_every_question_understood_is_answered_exactly(vault, driver):
    load_graph(driver, vault)
    graph = Neo4jGraph(driver)
    wrong = {}
    for case in load_graph_cases(vault):
        answer = answer_question(case.query, vault, graph)
        if answer is None or case.id in KNOWN_WRONG:
            continue
        missing = set(case.expect) - set(answer.answers)
        extra = set(answer.answers) - set(case.expect) if answer.kind != "connection" else set()
        if missing or extra:
            wrong[case.id] = (missing, extra)
    assert wrong == {}


@needs_neo4j
def test_facts_show_only_the_links_that_prove_the_answer(vault, driver):
    load_graph(driver, vault)
    answer = answer_question("How many apprentices did Sidious train?", vault, Neo4jGraph(driver))
    assert {(e.source, e.target) for e in answer.edges} == {
        ("Darth Sidious", name) for name in ("Maul", "Dooku", "Anakin Skywalker")
    }
    assert "3 found" in answer.facts()


@needs_neo4j
def test_no_match_says_nothing(vault, driver):
    load_graph(driver, vault)
    # Bane did have a master; the archive just doesn't record one.
    assert answer_question("Who trained Darth Bane?", vault, Neo4jGraph(driver)) is None
