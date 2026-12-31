"""Rebuild the optional Neo4j graph from the lore vault.

    docker compose -f graph/docker-compose.yml up -d --wait
    python scripts/load_graph.py

Safe to run again at any time: it replaces the graph in one transaction.
"""

import os
import sys

# Importable as a script from the repo root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv  # noqa: E402
from neo4j.exceptions import DriverError, Neo4jError  # noqa: E402

from src.graph import load_graph  # noqa: E402
from src.graph.neo4j_graph import connect  # noqa: E402
from src.vault import VAULT_DIR, load_vault  # noqa: E402


def main() -> int:
    load_dotenv()
    vault = load_vault(VAULT_DIR)
    problems = vault.validate()
    if problems or not vault.notes:
        print("The vault has problems, so nothing was loaded:", file=sys.stderr)
        for problem in problems or [f"no notes under {VAULT_DIR}/"]:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    try:
        with connect() as driver:
            counts = load_graph(driver, vault)
    except (DriverError, Neo4jError) as e:
        print(f"Could not load Neo4j: {e}", file=sys.stderr)
        return 2
    for name, count in counts.items():
        print(f"{name:<16}{count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
