"""Score the questions about how characters relate.

    python scripts/run_graph_eval.py              # ordinary search
    python scripts/run_graph_eval.py --k 8
    python scripts/run_graph_eval.py --graph neo4j   # with the graph's facts added

Needs a built index, but no API key: no LLM is called.
"""

import argparse
import json
import os
import sys

# Importable as a script from the repo root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.graph_eval import (  # noqa: E402
    GRAPH_CASES_PATH,
    load_graph_cases,
    score_graph_case,
    summarize_graph,
)
from src.graph import GraphUnavailable, Neo4jGraph, answer_question  # noqa: E402
from src.graph.neo4j_graph import connect  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from src.retrieval.vector_store import VectorStoreManager  # noqa: E402
from src.vault import VAULT_DIR, load_vault  # noqa: E402


def report(results: list[dict], summary: dict) -> str:
    lines = [f"{'case':<26}{'recall':<8}{'complete':<10}{'one passage':<13}missed"]
    for r in results:
        lines.append(
            f"{r['id']:<26}{r['recall']:<8.2f}{'yes' if r['complete'] else 'NO':<10}"
            f"{'yes' if r['one_passage'] else 'NO':<13}{', '.join(r['missed'])}"
        )
    lines.append("")
    for name, s in [*summary["by_kind"].items(), ("blind only", summary["blind"]), ("all", summary)]:
        if s is None:
            continue
        lines.append(
            f"{name:<14}cases={s['cases']:<4}recall={s['recall']:.3f} "
            f"complete={s['complete']:.3f} one_passage={s['one_passage']:.3f}"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=GRAPH_CASES_PATH)
    parser.add_argument("--k", type=int, nargs="+", default=[4], help="passages per question")
    parser.add_argument(
        "--graph",
        choices=("vault", "neo4j"),
        default="vault",
        help="neo4j adds the graph's facts as one more passage, as the chat does",
    )
    parser.add_argument("--json", dest="json_path", help="also write the results here")
    args = parser.parse_args(argv)

    vault = load_vault(VAULT_DIR)
    cases = load_graph_cases(vault, args.cases)
    manager = VectorStoreManager(persist_directory="data/vector_store")
    if not manager.load():
        print("No index at data/vector_store; build it first.", file=sys.stderr)
        return 2
    retriever = HybridRetriever(manager, vault=vault)

    answers = {}
    if args.graph == "neo4j":
        graph = Neo4jGraph(connect())
        try:
            graph.check(vault)
            answers = {case.id: answer_question(case.query, vault, graph) for case in cases}
        except GraphUnavailable as exc:
            print(exc, file=sys.stderr)
            return 2
        for case in cases:
            answer = answers[case.id]
            print(f"{case.id}: {answer.reading if answer else 'NOT UNDERSTOOD'}")
        # A connection may pass through others; every other answer must be exact.
        wrong = [
            case.id
            for case in cases
            if (answer := answers[case.id])
            and answer.kind != "connection"
            and set(answer.answers) != set(case.expect)
        ]
        understood = sum(answer is not None for answer in answers.values())
        print(f"\nunderstood {understood} of {len(cases)}; wrong answers: {wrong or 'none'}\n")

    out = {}
    for k in args.k:
        results = []
        for case in cases:
            # The prompt cites each passage's title, so a title counts as named.
            passages = [
                f"{doc.metadata.get('title', '')}: {doc.page_content}"
                for doc in retriever.retrieve(case.query, k=k)
            ]
            if answer := answers.get(case.id):
                passages.insert(0, answer.facts())
            results.append(score_graph_case(case, passages, vault))
        summary = summarize_graph(results)
        out[k] = {"summary": summary, "results": results}
        print(f"--- k={k}\n{report(results, summary)}\n")
    if args.json_path:
        os.makedirs(os.path.dirname(args.json_path) or ".", exist_ok=True)
        with open(args.json_path, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
