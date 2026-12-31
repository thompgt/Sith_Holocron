"""The lore vault's graph in Neo4j: loading it, and following links in it.

The vault is the source of truth. Neo4j holds a rebuildable copy, like the FAISS
index does, so losing it costs nothing: with it off, unreachable or out of date,
lookups go to the in-memory vault, which gives the same answers.
"""

import hashlib
import json
import logging
import os
import time

from neo4j import READ_ACCESS, Driver, GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from src.observability import metrics
from src.vault import Vault

logger = logging.getLogger(__name__)

#: Vault relation field -> (relationship type, whether the note is the start).
#: ``masters`` and ``apprentices`` are two views of one fact, so both become
#: (master)-[:TRAINED]->(apprentice).
RELATIONSHIPS = {
    "masters": ("TRAINED", False),
    "apprentices": ("TRAINED", True),
    "affiliation": ("AFFILIATED_WITH", True),
    "related": ("RELATED_TO", True),
}

#: After a failed lookup, go straight to the vault for this long, so an outage
#: does not add a connection timeout to every question.
RETRY_AFTER_SECONDS = 60


class GraphUnavailable(RuntimeError):
    """Neo4j can't be used: unreachable, never loaded, or loaded from other notes."""


def _graph_data(vault: Vault) -> tuple[list[dict], dict[str, list[list[str]]]]:
    """The vault as node properties, and as [start, end] title pairs by type."""
    nodes = []
    edges: dict[str, set[tuple[str, str]]] = {kind: set() for kind, _ in RELATIONSHIPS.values()}
    edges["LINKS_TO"] = set()
    for title, note in vault.notes.items():
        extra = note.meta.model_extra or {}
        nodes.append(
            {
                "title": title,
                "type": note.meta.type,
                "aliases": note.meta.aliases,
                "source": note.meta.source,
                "license": note.meta.license,
                "canon": note.meta.canon,
                "species": str(extra["species"]) if extra.get("species") else None,
                "homeworld": str(extra["homeworld"]) if extra.get("homeworld") else None,
            }
        )
        for name, targets in note.relations().items():
            kind, outward = RELATIONSHIPS[name]
            for target in targets:
                hit = vault.resolve(target)
                if hit is not None and hit.title != title:
                    edges[kind].add((title, hit.title) if outward else (hit.title, title))
        edges["LINKS_TO"].update((title, target) for target in vault.outgoing(title))
    return nodes, {kind: [list(pair) for pair in sorted(pairs)] for kind, pairs in edges.items()}


def _fingerprint(nodes: list[dict], edges: dict[str, list[list[str]]]) -> str:
    return hashlib.sha256(json.dumps([nodes, edges], sort_keys=True).encode()).hexdigest()


def _replace_graph(tx, nodes, edges, fingerprint) -> None:
    # Only what this loader made, in case the database holds something else too.
    tx.run("MATCH (n) WHERE n:Note OR n:GraphBuild DETACH DELETE n").consume()
    for label in {node["type"] for node in nodes}:
        # Safe to format: the type is one of the vault's fixed NoteType values.
        tx.run(
            f"UNWIND $nodes AS node CREATE (n:Note:{label.capitalize()}) SET n = node",
            nodes=[node for node in nodes if node["type"] == label],
        ).consume()
    for kind, pairs in edges.items():
        tx.run(
            "UNWIND $pairs AS pair "
            "MATCH (a:Note {title: pair[0]}), (b:Note {title: pair[1]}) "
            f"CREATE (a)-[:{kind}]->(b)",
            pairs=pairs,
        ).consume()
    tx.run("CREATE (:GraphBuild {fingerprint: $fingerprint})", fingerprint=fingerprint).consume()


def load_graph(driver: Driver, vault: Vault) -> dict[str, int]:
    """Replace the graph with ``vault``'s, in one transaction. Returns the counts."""
    nodes, edges = _graph_data(vault)
    with driver.session() as session:
        session.run(
            "CREATE CONSTRAINT note_title IF NOT EXISTS FOR (n:Note) REQUIRE n.title IS UNIQUE"
        ).consume()
        session.execute_write(_replace_graph, nodes, edges, _fingerprint(nodes, edges))
    return {"Note": len(nodes), **{kind: len(pairs) for kind, pairs in edges.items()}}


def connect() -> Driver:
    """A driver for the configured database. Does not contact it yet."""
    return GraphDatabase.driver(
        os.getenv("HOLOCRON_NEO4J_URI", "bolt://127.0.0.1:7687"),
        auth=(
            os.getenv("HOLOCRON_NEO4J_USER", "neo4j"),
            os.getenv("HOLOCRON_NEO4J_PASSWORD", "holocron-local"),
        ),
        connection_timeout=2,
        max_transaction_retry_time=2,
    )


class Neo4jGraph:
    """Follows typed links in Neo4j, with the same contract as ``Vault.related``."""

    def __init__(self, driver: Driver, fallback: Vault | None = None):
        self.driver = driver
        #: Answers when Neo4j can't. None makes a failure raise, which is what
        #: the eval wants: a comparison must not quietly measure the vault twice.
        self.fallback = fallback
        self._retry_at = 0.0

    def check(self, vault: Vault) -> None:
        """Raise GraphUnavailable unless Neo4j holds exactly ``vault``'s graph."""
        try:
            records = self.driver.execute_query(
                "MATCH (b:GraphBuild) RETURN b.fingerprint AS fingerprint"
            ).records
        except (DriverError, Neo4jError) as e:
            raise GraphUnavailable(f"Neo4j is not reachable: {e}") from e
        if [r["fingerprint"] for r in records] != [_fingerprint(*_graph_data(vault))]:
            raise GraphUnavailable(
                "Neo4j was not loaded from the current vault; run python scripts/load_graph.py"
            )

    def related(self, titles: list[str], relations: tuple[str, ...], depth: int = 1) -> list[str]:
        """Notes within ``depth`` typed links of any of ``titles``, nearest first."""
        if self.fallback is not None and time.monotonic() < self._retry_at:
            return self._fall_back(titles, relations, depth)
        # Relationship types and path lengths can't be query parameters. Both are
        # safe to format: the types come from RELATIONSHIPS, the depth is an int.
        kinds = "|".join(sorted({RELATIONSHIPS[name][0] for name in relations}))
        query = (
            f"MATCH path = (seed:Note)-[:{kinds}*1..{int(depth)}]-(note:Note) "
            "WHERE seed.title IN $titles AND NOT note.title IN $titles "
            "RETURN note.title AS title, min(length(path)) AS hops ORDER BY hops, title"
        )
        try:
            with self.driver.session(default_access_mode=READ_ACCESS) as session:
                return session.execute_read(
                    lambda tx: [r["title"] for r in tx.run(query, titles=titles)]
                )
        except (DriverError, Neo4jError) as e:
            if self.fallback is None:
                raise GraphUnavailable(f"Neo4j lookup failed: {e}") from e
            logger.warning("Neo4j lookup failed, using the vault: %s", e)
            self._retry_at = time.monotonic() + RETRY_AFTER_SECONDS
            return self._fall_back(titles, relations, depth)

    def _fall_back(self, titles, relations, depth) -> list[str]:
        metrics.GRAPH_FALLBACKS.inc()
        return self.fallback.related(titles, relations, depth=depth)


def open_graph(vault: Vault) -> "Vault | Neo4jGraph":
    """The graph retrieval should follow, chosen by ``HOLOCRON_GRAPH``.

    ``vault`` (the default) or ``neo4j``. If Neo4j can't be used at startup the
    vault is used for the whole run.
    """
    choice = os.getenv("HOLOCRON_GRAPH", "vault").strip().lower() or "vault"
    if choice == "vault":
        return vault
    if choice != "neo4j":
        raise ValueError(f"HOLOCRON_GRAPH must be 'vault' or 'neo4j', not {choice!r}")
    driver = connect()
    graph = Neo4jGraph(driver, fallback=vault)
    try:
        graph.check(vault)
    except GraphUnavailable as e:
        driver.close()
        metrics.GRAPH_FALLBACKS.inc()
        logger.warning("%s. Using the vault's own graph instead.", e)
        return vault
    return graph
