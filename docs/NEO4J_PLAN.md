# Plan: a Neo4j graph for the lore vault

Status: phases 1 and 2 built 2026-12-31; phases 3 to 5 not started. Product facts were
checked that day.

## Summary

- **Free:** yes. Neo4j Community Edition in local Docker costs nothing.
- **Recommendation:** add Neo4j beside the Markdown vault, not in place of it. The
  notes stay the source of truth and Neo4j is rebuilt from them, as FAISS and BM25
  already are.
- **Is it needed?** Not for what the app does today. 47 notes fit in memory and a
  two-hop lineage lookup takes about 1 ms. Neo4j is worth adding to answer new kinds
  of question, to support a graph explorer, or to learn it.
- **Decision point:** stop after phase 2 if the richer questions in phase 3 don't
  interest you.

## What exists today

Obsidian is only an optional editor here. The app never calls it: `src/vault` reads
the Markdown files and builds the graph in Python.

| | Count |
| --- | --- |
| Notes | 47 (16 characters, 8 concepts, 7 organizations, 6 events, 6 places, 4 objects) |
| Links between notes | 835 |
| Typed relations | 94 (62 affiliation, 16 masters, 16 apprentices) |
| Distinct master/apprentice pairs | 16, each recorded from both sides |
| Notes with a species / homeworld | 18 / 14, stored as plain text |

What limits it:

- Only `masters` and `apprentices` are followed in retrieval. Plain links are too
  dense: *Sith*, *Jedi* and *Anakin Skywalker* each touch 42 of the 47 notes.
- Relations carry no detail. "Yoda trained Luke" and "Sidious trained Maul" look the
  same, with no order (Jedi or Sith) or period.
- Species, homeworlds and dates are text, so nothing can be asked across them.
- Relations come from infoboxes and need review. For example, Sidious is listed as
  Wilhuff Tarkin's master.

**Neo4j will not raise the current eval scores by itself.** The multihop hit rate is
0.4 at `k=4` and 1.0 at `k=8` with the same traversal. The limit is that lore gets
two places in the context, not how the graph is stored.

## Options

| | A. Notes + Neo4j (recommended) | B. Replace the notes | C. Change nothing |
| --- | --- | --- | --- |
| Source of truth | Markdown in git | Neo4j | Markdown in git |
| Editing | Obsidian or any editor | Cypher, or a form you build | Obsidian or any editor |
| Review and history | Git diffs | Has to be built | Git diffs |
| Backup | None needed; rebuild | Dump with the database stopped | None needed |
| Runs without Docker | Yes, falls back to `src/vault` | No | Yes |
| New graph questions | Yes | Yes | Python code for each |

B gives up the editor, the diffs and the CI checks in `test_vault_content.py`
without gaining any query that A lacks.

## Pros and cons of Neo4j

**Pros**

- Path and pattern questions are short queries instead of new Python.
- Relationships can hold properties, such as order, period and source.
- Vector and full-text indexes are included, so search and traversal can share a query.
- Neo4j Browser shows the graph without building anything.
- Graph algorithms (centrality, communities, similarity) come with the free Graph
  Data Science plugin.

**Cons**

- Another server to run. It is a Java process: 570 to 730 MB of memory measured, capped
  at 1 GB.
- A second copy of the data, which goes stale if it isn't reloaded after an edit.
- Community Edition enforces uniqueness only. Required properties and property types
  need Enterprise, so the Pydantic checks must stay.
- At this size it is no faster than Python.
- Cypher is one more language to maintain.

## Cost

| | Price | Limits that matter here |
| --- | --- | --- |
| **Community Edition, local Docker** | Free, GPLv3 | Offline backup only; uniqueness constraints only |
| Graph Data Science, community | Free | 4 CPU cores, 3 models in the catalog |
| AuraDB Free (cloud) | Free, no card | 200,000 nodes, 400,000 relationships; **deleted after 30 days without activity** |

Use local Docker. The Aura deletion rule doesn't suit an app that is off most of the
time. Loading needs no LLM because the relations are already structured. Extracting
new relations with an LLM would use the Groq quota or a local model.

## Use cases

| Use case | Example | Needs |
| --- | --- | --- |
| Lineage paths | "How is Yoda connected to Darth Vader?" with the chain shown | Phase 2 |
| Combined conditions | "Which Sith apprentices were first trained by a Jedi?" | Phase 3 |
| Lists and counts | "Who trained the most apprentices?" Similarity search can't count | Phase 3 |
| Explained answers | Show the path beside the answer | Phase 4 |
| Lore explorer (on the roadmap) | Click through an interactive map | Phase 4 |
| Agent lookup (on the roadmap) | The model calls `find_path` or `get_relations` | Phase 4 |
| Persona knowledge limits | Vader can't cite what he never learned, using `known_by` (unused today) | Phase 3 |
| Lore quality checks | Suspicious or missing relations, isolated notes | Phase 1 |

## How it would work

```mermaid
flowchart LR
    V["vault/*.md<br/>source of truth"] --> T["pytest checks"]
    T --> L["scripts/load_graph.py"]
    L --> N[("Neo4j<br/>optional")]
    V --> I["FAISS + BM25"]
    V --> F["src/vault<br/>fallback"]
    N --> R["HybridRetriever"]
    F --> R
    I --> R
    R --> P["Persona prompt"]
```

### Graph model

| Nodes | Key | From |
| --- | --- | --- |
| `Note` plus one of `Character`, `Concept`, `Organization`, `Event`, `Place`, `Object` | `title` | Each note |
| `Species` | `name` | `species` frontmatter |
| `Persona` | `id` | `PersonaManager` |

| Relationship | Properties | From |
| --- | --- | --- |
| `(:Character)-[:TRAINED]->(:Character)` | `order`, `period`, `source` | `masters` + `apprentices`, merged into one |
| `(:Note)-[:AFFILIATED_WITH]->(:Note)` | `period` | `affiliation` |
| `(:Character)-[:FROM]->(:Place)` | | `homeworld`, when that place has a note |
| `(:Character)-[:OF_SPECIES]->(:Species)` | | `species` |
| `(:Character)-[:TOOK_PART_IN]->(:Event)` | `role` | New frontmatter field |
| `(:Persona)-[:KNOWS]->(:Note)` | | `known_by` |
| `(:Note)-[:LINKS_TO]->(:Note)` | | Body links; for the explorer, not for retrieval |

Keep each note's `source` URL and `license` on its node: the text is CC BY-SA 3.0.

### Example queries

```cypher
// Who trained the master of Darth Maul?
MATCH (:Character {title: 'Maul'})<-[:TRAINED]-(master)<-[:TRAINED]-(answer)
RETURN master.title, answer.title;

// Sith apprentices who had a Jedi master (needs `order` from phase 3)
MATCH (jedi)-[:TRAINED {order: 'Jedi'}]->(c:Character)<-[:TRAINED {order: 'Sith'}]-(sith)
RETURN c.title, collect(DISTINCT jedi.title), collect(DISTINCT sith.title);
```

## Phases

### 1. Load the graph (done)

- [x] `graph/docker-compose.yml`: Community Edition, pinned version, memory capped,
      ports bound to `127.0.0.1`, off unless started. A file of its own rather than a
      profile, because the only other Compose file is the monitoring stack.
- [x] `scripts/load_graph.py`: validate the vault, then rebuild the graph in one
      transaction. Running it twice gives the same graph.
- [x] Uniqueness constraint on `Note.title`.
- [x] Test: node and relationship counts match `src/vault`.

**Result:** 47 notes, 16 `TRAINED`, 62 `AFFILIATED_WITH` and 835 `LINKS_TO`
relationships. The first start took about 90 seconds.

### 2. Use it in retrieval (done)

- [x] `related` has two implementations, `Vault` and `Neo4jGraph`. `mentioned_in` stays
      in the vault: the notes are always loaded, and matching names in a question is
      text work, not graph work.
- [x] Setting `HOLOCRON_GRAPH=vault|neo4j`, default `vault`. If Neo4j is down or was
      loaded from different notes, the app logs it, counts it in Prometheus and uses
      the vault.
- [x] Parameterised values and read-only transactions.

**Result:** identical results on all 18 eval cases at `k=4` and `k=8`, as intended.
There is no score improvement at this stage.

### 3. Model more meaning

- [x] Review the 16 training pairs; add `order` and `period`.
- [x] Add `Species`, homeworld and event participation.
- [x] Extend the Pydantic model and vault tests to cover the new fields.
- [x] Add eval cases for combined conditions, counts and paths **before** writing the
      queries, and record the score without Neo4j.

**What the review changed**

| Link | Decision | Why |
| --- | --- | --- |
| Sidious → Tarkin | Removed | The note describes a political patron, not a teacher |
| Luke → Leia | Added | Her note says she trained as her brother's apprentice |
| Qui-Gon → Yoda | Kept, with a note | Qui-Gon's spirit taught him, after death |
| Yoda → Mace Windu | Kept, with a note | Infobox only; his Padawan master was Cyslin Myr |
| Yoda → Anakin | Kept, with a note | Infobox only |
| Grand Inquisitor | Species and affiliations added | They were in the text but not the infobox |

`period` is left out where the notes don't say.

**Done when** the new cases beat the vault-only score and no existing case gets worse.
If they don't, stop here and keep the vault.

**Result:** passed. On 62 questions at `k=4`, the passages name 98% of the expected
characters, against 30% with search alone. **That is not the score to expect on new
questions.** The first version answered all 15 questions written beforehand, but
understood 0 of 20 written by someone who hadn't seen it. After a rework it understood 19
of a new 30, with 17 right, and ignored all 15 that only looked similar. Both sets have
since been used to improve it, so the next fair test needs new questions.

**Known limits**

- Affiliations have no dates, so "Which Sith fought in the Invasion of Naboo?" includes
  Anakin. The prompt says so.
- Some affiliations are infobox noise: Leia and C-3PO are listed under the Empire.
- `known_by` is still unused, so there is no `KNOWS` relationship.

### 4. Use it in the app

- [x] Fixed query templates chosen by question type. The model never writes Cypher. The
      queries are read-only, with a timeout and a row limit.
- [x] Give the model the path as facts, and show it under the answer.
- [x] Lore explorer in the React app.

**Result:** a question is answered from the graph only when every word is understood;
otherwise the chat works as before. A new kind of question takes 1 to 3.5 seconds the
first time after Neo4j starts, then 0.1 to 0.2 seconds. The map reads the notes, so it
works without Neo4j.

**Next, if it's worth it:** let the model turn a question into the same conditions,
checked before use. That would cover more wordings, for one more Groq call per question.

### 5. Optional

- [ ] Move embeddings into Neo4j. Its vector index can filter by property during the
      search, which FAISS here can't, but 3,728 chunks don't need it.
- [ ] Graph algorithms for "similar characters" or grouping.

**Undoing it:** set `HOLOCRON_GRAPH=vault` and remove the profile. No data is lost,
because the notes never moved.

## Alternatives for storing the graph

| | Free licence | Server? | Query language | Fit |
| --- | --- | --- | --- | --- |
| Markdown + Python (today) | Yes | No | Python | Best while the graph is small |
| **LadybugDB** (continues Kuzu) | MIT | No, in-process | Cypher | **Best technical fit:** vector and full-text search, no container. Young project with frequent releases |
| **Neo4j Community** | GPLv3 | Yes | Cypher | Best tools, documentation and recognition |
| Apache AGE | Apache-2.0 | PostgreSQL extension | Cypher in SQL | Good if the app also needed PostgreSQL |
| SQLite, recursive queries | Public domain | No | SQL | Fine for lineage; awkward for patterns. Also suits saved chats |
| DuckPGQ | Not checked | No | SQL/PGQ | Calls itself a research project |
| Memgraph | BSL (source-available) | Yes | Cypher | In memory; no advantage here |
| FalkorDB | SSPL or AGPLv3 | Yes, Redis module | Cypher | Aimed at GraphRAG; no advantage here |
| Oxigraph | Apache-2.0 or MIT | Either | SPARQL | Choose it for RDF and formal ontologies |

LadybugDB and Neo4j both use Cypher, so most queries would carry over if you switched.

## Semantic modelling

A semantic model fixes what the terms mean and which statements are allowed, for
example "only a character can train a character". There are three levels:

1. **Typed property graph (recommended).** Labels, relationship types and Pydantic
   rules. Enough for every use case above.
2. **Shared vocabulary.** A hierarchy such as Sith Lord → Force user → character,
   stored as `IS_A` relationships. Lets "Force users" match Jedi and Sith.
3. **Formal ontology (RDF, OWL, SHACL).** Standard formats, validation rules and
   inferred facts. Oxigraph or `rdflib` suit this best. Neo4j's neosemantics plugin
   can import and validate RDF, but it only works on self-hosted Neo4j, and support
   for the current version needs checking first.

Start at level 1 and add level 2 when a question needs it. Level 3 is a separate
learning project.

The same approach would suit your other work:

- **Data lineage:** which source feeds which table, model and dashboard panel.
- **Rail networks:** stations, lines and transfers, for routes and knock-on delays.
- **Sports:** players, clubs, transfers and agents.
- **Fraud detection:** accounts sharing cards, devices or addresses.
- **Your notes:** the 72-note `Knowledge` vault as a map of topics and prerequisites.
  It is nearly all links with little text, so Obsidian already covers it.

## Sources

- Neo4j: [editions](https://neo4j.com/docs/operations-manual/current/introduction/),
  [pricing](https://neo4j.com/pricing/),
  [Aura limits](https://neo4j.com/docs/aura/quotas-and-limits/),
  [Aura FAQ](https://neo4j.com/cloud/platform/aura-graph-database/faq/),
  [constraints](https://neo4j.com/docs/cypher-manual/current/schema/constraints/),
  [filtered vector search](https://neo4j.com/docs/cypher-manual/current/clauses/search/),
  [Graph Data Science](https://neo4j.com/docs/graph-data-science/current/introduction/),
  [neosemantics](https://neo4j.com/labs/neosemantics/)
- Alternatives: [LadybugDB](https://github.com/LadybugDB/ladybug),
  [Apache AGE](https://github.com/apache/age), [DuckPGQ](https://duckpgq.org/),
  [Memgraph](https://github.com/memgraph/memgraph),
  [FalkorDB](https://github.com/FalkorDB/FalkorDB),
  [Oxigraph](https://github.com/oxigraph/oxigraph)
- Eval figures: `README.md` §10. Vault counts: measured from `vault/`.
