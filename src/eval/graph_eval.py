"""Scores questions about how characters relate, with or without Neo4j.

The retrieval suite asks whether the right passage came back. These questions
have no single right passage: the answer is a set of names, so this asks how many
of them the model would be shown. No LLM is called.
"""

import json
from dataclasses import dataclass

from src.vault import Vault

GRAPH_CASES_PATH = "src/eval/cases/graph.json"
KINDS = ("conditions", "count", "superlative", "connection")


@dataclass(frozen=True)
class GraphCase:
    id: str
    kind: str
    query: str
    expect: tuple[str, ...]


def load_graph_cases(vault: Vault, path: str = GRAPH_CASES_PATH) -> list[GraphCase]:
    with open(path, encoding="utf-8") as handle:
        cases = [
            GraphCase(c["id"], c["kind"], c["query"], tuple(c["expect"]))
            for c in json.load(handle)["cases"]
        ]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError(f"{path} has duplicate case ids")
    for case in cases:
        if case.kind not in KINDS:
            raise ValueError(f"Case {case.id}: unknown kind {case.kind!r}")
        if not case.expect or any(title not in vault.notes for title in case.expect):
            raise ValueError(f"Case {case.id} must expect at least one note, by its title")
    return cases


def score_graph_case(case: GraphCase, passages: list[str], vault: Vault) -> dict:
    """How much of the answer the passages name.

    recall      -- fraction of the expected names that appear anywhere.
    complete    -- every expected name appears somewhere.
    one_passage -- a single passage names them all, so nothing has to be pieced
                   together. Still generous: being named is not being the answer.
    """
    expected = set(case.expect)
    named = [expected & set(vault.mentioned_in(passage)) for passage in passages]
    found = set().union(*named)
    return {
        "id": case.id,
        "kind": case.kind,
        "query": case.query,
        "recall": len(found) / len(expected),
        "complete": found == expected,
        "one_passage": any(names == expected for names in named),
        "missed": sorted(expected - found),
    }


def summarize_graph(results: list[dict]) -> dict:
    def means(group: list[dict]) -> dict:
        return {
            "cases": len(group),
            **{
                name: sum(r[name] for r in group) / len(group)
                for name in ("recall", "complete", "one_passage")
            },
        }

    kinds = [kind for kind in KINDS if any(r["kind"] == kind for r in results)]
    return {
        **means(results),
        "by_kind": {kind: means([r for r in results if r["kind"] == kind]) for kind in kinds},
        "blind": means(blind) if (blind := [r for r in results if r["id"].startswith("blind")])
        else None,
    }
