"""The lore graph as JSON for the map in the web app.

Built from the vault, not from Neo4j, so the map works with Neo4j switched off.
"""

from src.graph.neo4j_graph import SPECIES, graph_data
from src.vault import Vault, strip_wikilinks

SUMMARY_CHARS = 420


def _summary(body: str) -> str:
    """The first paragraph of a note, cut at a word."""
    text = next(
        (p for p in strip_wikilinks(body).split("\n\n") if p.strip() and p.lstrip()[0] not in "#>-"),
        "",
    ).strip()
    if len(text) <= SUMMARY_CHARS:
        return text
    return text[:SUMMARY_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def explorer_graph(vault: Vault) -> dict:
    """Every note and species, and the typed links between them.

    Plain body links are given per note rather than as edges: at about 18 a note
    they would hide everything else on the map.
    """
    nodes, edges = graph_data(vault)
    mentions: dict[str, list[str]] = {}
    for source, target, _ in edges.pop("LINKS_TO"):
        mentions.setdefault(source, []).append(target)
    return {
        "nodes": [
            {
                "id": node["title"],
                "type": node["type"],
                "summary": _summary(vault.notes[node["title"]].body),
                "source": node["source"],
                "license": node["license"],
                "mentions": mentions.get(node["title"], []),
            }
            for node in nodes
        ]
        + [
            {"id": name, "type": "species", "summary": "", "source": None, "license": None,
             "mentions": []}
            for name in sorted({name for _, name, _ in edges[SPECIES]})
        ],
        "edges": [
            {"source": source, "target": target, "kind": kind, "properties": properties}
            for kind, rows in edges.items()
            for source, target, properties in rows
        ],
    }
