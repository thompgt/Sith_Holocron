# Sith Holocron

## About

> A retrieval-augmented Star Wars artifact: ask a question, get an answer grounded in Wookieepedia lore and delivered in the voice of Darth Vader, Emperor Palpatine, or a generic Sith Lord.

![RAG](https://img.shields.io/badge/RAG-5A4FCF?style=for-the-badge&logo=llamaindex&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0668E1?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?style=for-the-badge&logo=prometheus&logoColor=white)

[![CI](https://github.com/thompgt/Sith_Holocron/actions/workflows/ci.yml/badge.svg)](https://github.com/thompgt/Sith_Holocron/actions/workflows/ci.yml)

![Sith Holocron landing state — persona sidebar and idle holocron core](docs/images/holocron-landing.png)

*Landing state. The persona list in the sidebar is fetched live from the FastAPI backend at
`GET /api/personas`; the rotating diamond is the idle "holocron core".*

![Emperor Palpatine selected with a query typed into the prompt bar](docs/images/holocron-persona-query.png)

*Switching the active persona to Emperor Palpatine and composing a query. The selected persona is sent with
every request and drives both the retrieval filter and the system prompt.*

---

## Why this matters

Persona-driven assistants are usually built one of two ways, and both ways fail in a specific manner:

- **Prompt-only personas** ("you are Darth Vader") produce a character who sounds vaguely right but invents
  facts freely, because nothing constrains what the model can claim.
- **Plain RAG** grounds the facts but flattens the voice, because the retrieved context is all encyclopedia
  prose and the model regresses to a neutral assistant register.

Sith Holocron treats *facts* and *voice* as two separate retrieval problems solved over one index. Encyclopedic
lore chunks are retrieved to ground claims; actual screenplay lines spoken by the selected character are
retrieved alongside them as stylistic exemplars, and the two are injected into the prompt under distinct
labels (`LORE CONTEXT` vs. `PAST UTTERANCES`). The retriever deliberately rebalances the result set so neither
pool can starve the other. That is a general pattern — grounded-and-in-voice retrieval — that applies to any
brand voice, support agent, or character-driven product, not just a Sith artifact.

The second thing this repo takes seriously is that **a streaming LLM endpoint hides its own failures**. Once an
SSE response has sent headers, an exception mid-stream cannot become an HTTP 5xx: the request looks like a
clean 200 forever. A dead API key or a provider outage would appear as perfectly healthy traffic in any
HTTP-level dashboard. The observability layer here exists specifically to make that class of failure visible,
with domain metrics recorded inside the SSE generator where it is the only signal available.

## Skills demonstrated

**Retrieval-augmented generation**
- Two-corpus ingestion with different structures (JSON articles vs. line-level screenplay dialogue) normalized
  into one `Document` schema with type/character metadata.
- Recursive character chunking (`RecursiveCharacterTextSplitter`, 500 chars / 50 overlap) for prose.
- Custom hybrid retriever: `k*3` over-fetch, metadata partitioning, persona filtering, `lore_weight`-driven
  rebalancing, and surplus backfill when one pool is short.
- Prompt engineering with role separation, explicit anti-hallucination constraints, and a
  never-break-character contract.
- Local embeddings (Sentence-Transformers) to keep indexing free of API cost and API keys.

**Backend engineering (Python)**
- FastAPI service with Server-Sent Events streaming, hand-rolled over `StreamingResponse` — including the
  generator-lifecycle edge cases (`GeneratorExit`/`CancelledError` on client disconnect handled in `finally`).
- Layered package design (`ingestion` / `retrieval` / `llm` / `api` / `observability`) with dependency
  injection between layers.
- A second, independent frontend over the same core: a `rich`-powered terminal client with live token
  rendering and first-run index bootstrapping.

**Observability / SRE**
- Prometheus instrumentation designed around what the HTTP layer *cannot* see: chat outcome counters inside
  the SSE except-block, time-to-first-token measured at two altitudes (endpoint vs. model) so the RAG layer's
  own cost is the gap between them, retrieval lore:dialogue ratio as proof the rebalance works, and startup
  gauges answering "is the index even loaded?"
- Deliberate label-cardinality control: caller-supplied `persona` is normalized through an allowlist so an
  attacker cannot mint unbounded time series.
- Fully provisioned local Prometheus + Grafana stack via Docker Compose (datasource and dashboard providers in
  git, non-default ports to avoid collisions, `host.docker.internal` scraping of a host-run backend).

**Frontend**
- React 19 + TypeScript + Vite, Tailwind CSS, Framer Motion animation, Lucide icons.
- Manual SSE consumption via the `fetch` `ReadableStream` reader, parsing `data:` frames and mutating the
  trailing assistant message per chunk for a live-typing effect.

**Data engineering & testing**
- A lore vault: 47 Wookieepedia articles pulled through the MediaWiki API into linked Markdown notes
  (Obsidian-compatible, with typed relations in frontmatter), validated by tests and indexed from there.
- Script normalization across heterogeneous formats (`;`-delimited CSVs, tab-separated dialogue text).
- Instruction-tuning dataset synthesis into Alpaca-style JSONL.
- `pytest` unit suite across parsers, vector store, retriever, persona manager, and the LLM wrapper, plus a
  `PersonaAuditor` (`src/eval/persona_auditor.py`) that runs a full RAG cycle and applies heuristic
  tone/grounding checks.

## Architecture

### Models

| Role | Model | Where |
| --- | --- | --- |
| **Generation (LLM)** | `openai/gpt-oss-120b` on Groq, temperature 0.7, low reasoning effort, 400-token answer cap, via `langchain-groq`'s `ChatGroq`; streaming and non-streaming paths | `src/llm/groq_wrapper.py` |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) run locally through `langchain-huggingface` | `src/retrieval/vector_store.py` |
| **Vector index** | FAISS flat index, persisted as `sith_holocron_index.faiss` + `.pkl` | `data/vector_store/` |

No model is fine-tuned. `scripts/synthesize_dataset.py` produces an instruction-tuning JSONL
(`data/processed/sith_holocron_dataset.jsonl`) as a prepared artifact, but nothing in the runtime consumes it —
persona behaviour comes entirely from retrieval plus prompting.

**Data model.** Everything in the index is a LangChain `Document` with `page_content` plus metadata:

- *Lore* — `{title, url, source}`; `type` is absent and defaults to `"lore"` at read time.
- *Dialogue* — `{character, source, type: "dialogue"}`.

That single `type` field is what the hybrid retriever partitions on and what `PersonaManager.format_context`
uses to decide whether a snippet is evidence or a voice sample.

### Component layout

| Path | Purpose |
| --- | --- |
| `src/main.py` | Interactive Rich CLI; also bootstraps the vector index if it does not exist. |
| `src/ingestion/pipeline.py` | Corpus discovery and index building with no CLI and no LLM attached, so an index can be built without a TTY or an API key. |
| `src/api/server.py` | FastAPI app: `GET /healthz`, `GET /api/personas`, `GET /api/graph`, SSE-streaming `POST /api/chat`, `GET /metrics`. Builds the RAG engine in the `lifespan` handler and refuses to start without an index. |
| `src/ingestion/lore_processor.py` | Chunks the vault's notes into `Document`s with title, note type, aliases and source URL in metadata. |
| `src/vault/` | Note format (frontmatter + `[[wikilinks]]`) and the vault loader: link resolution by title or alias, backlinks, neighbours, validation. |
| `vault/` | The lore vault: one Markdown note per character, concept, organization, event, place or object. Open it in Obsidian. See [`vault/README.md`](vault/README.md). |
| `src/ingestion/script_parser.py` | Parses screenplay CSV and tab-separated dialogue files into per-line `Document`s tagged by character. |
| `src/retrieval/vector_store.py` | `VectorStoreManager` — embeddings, FAISS index creation, similarity search, save/load. |
| `src/retrieval/hybrid_retriever.py` | Fuses dense and lexical hits with RRF, balances lore vs. character dialogue, and applies the persona filter. |
| `src/retrieval/conversation.py` | Conversation memory: works out who "him" is in a follow-up, and picks the recent turns the model is shown. |
| `src/retrieval/keyword_index.py` | In-memory BM25 over the same documents as the dense index, for the proper nouns embeddings miss. |
| `src/llm/persona_manager.py` | Persona definitions, system-prompt templates, and context formatting. |
| `src/llm/citations.py` | Numbers the passages in the prompt and removes markers that point at none of them. |
| `src/api/client_address.py` | Which address a request is rate limited by, behind a proxy or not. |
| `src/llm/groq_wrapper.py` | Groq chat wrapper with `chat()` and `stream_chat()`. |
| `src/observability/metrics.py` | Prometheus metric families (`holocron_*`) and persona label normalization. |
| `frontend/src/App.tsx` | React chat UI: persona sidebar, SSE stream reader, CRT/holocron styling. |
| `frontend/src/history.ts` | The chat message type, and which recent turns are sent with a question. Failed answers are left out. |
| `frontend/src/LoreMap.tsx` | The lore map: an interactive graph of the vault, with a panel for the chosen note. |
| `frontend/src/index.css` | Holocron theme and the custom `sith-*` palette (red, glow, obsidian, charcoal, steel), in a Tailwind v4 `@theme` block. |
| `scripts/fetch_corpora.py` | Clones the two third-party screenplay corpora into `data/raw/`. Run this first; they are not vendored. |
| `scripts/scrape_wookieepedia.py` | Writes vault notes from the Wookieepedia MediaWiki API: links between vault pages become `[[wikilinks]]`, infobox masters/apprentices/affiliation become typed relations. Keeps existing notes unless `--refresh`. |
| `src/graph/` | Optional Neo4j copy of the vault's links: loading, lookup, and fallback to the vault. `questions.py` turns questions about links into fixed Cypher queries; `explorer.py` feeds the lore map. |
| `scripts/load_graph.py` | Rebuilds that Neo4j graph from the vault. |
| `graph/docker-compose.yml` | Local Neo4j Community Edition, off unless started. |
| `scripts/vault_seeds.yml` | The pages the scraper fetches, grouped by note type. |
| `scripts/parse_scripts.py` | Normalizes OT text + prequel CSVs into `data/processed/star_wars_dialogues.json`. |
| `scripts/synthesize_dataset.py` | Builds the instruction-tuning JSONL from dialogue + lore. |
| `tests/` | `pytest` suite for parsers, vector store, retriever, persona manager, and Groq wrapper. |
| `src/eval/persona_auditor.py` | `PersonaAuditor` — end-to-end RAG cycle plus heuristic tone/grounding checks. |
| `src/eval/retrieval_eval.py` | Retrieval-only eval: recall@k, hit rate, MRR, rank of the first correct document. No LLM call. |
| `src/eval/graph_eval.py`, `scripts/run_graph_eval.py` | Scores questions about how characters relate, with and without Neo4j. No LLM call. |
| `src/eval/cases/retrieval.json` | The frozen eval cases, each checked against corpus content that is actually in the repo. |
| `scripts/build_index.py` | Non-interactive index build. `--incremental` re-embeds only what changed; `--require-dialogue` refuses to write a lore-only index. |
| `scripts/run_retrieval_eval.py` | Runs the eval suite against a real index. `--min-hit-rate` / `--min-mrr` turn it into a gate. |
| `data/raw/` | Screenplay corpora: prequel CSVs, original-trilogy script text (fetched, not vendored). |
| `data/processed/` | Normalized dialogue JSON and the synthesized instruction dataset. |
| `data/vector_store/` | Generated FAISS index (gitignored). |
| `monitoring/` | Docker Compose Prometheus + Grafana stack with file-based provisioning, including the committed dashboard. |
| `.github/workflows/ci.yml` | CI: lint, type checks and unit tests. |
| `ruff.toml` | Lint config, committed so local and CI runs agree. |
| `PROTOCOL.md` | Engineering and validation protocol (red-green-refactor, commit gatekeeping, RAG QC). |
| `WORKPLAN.md` | Phased task breakdown, Phases 1–6. |

### Flow

```mermaid
flowchart TD
    subgraph Sources["Source Documents"]
        A1["Lore vault<br/>vault/*.md"]
        A2["Screenplay dialogue<br/>CSV + tab-separated TXT"]
    end

    subgraph Ingest["Ingestion — src/ingestion/"]
        B1["LoreProcessor<br/>RecursiveCharacterTextSplitter<br/>chunk 500 / overlap 50"]
        B2["ScriptParser<br/>one Document per line<br/>metadata: character, type=dialogue"]
    end

    subgraph Index["Indexing — src/retrieval/vector_store.py"]
        C1["HuggingFaceEmbeddings<br/>all-MiniLM-L6-v2"]
        C2[("FAISS index<br/>data/vector_store/<br/>sith_holocron_index")]
    end

    subgraph Retrieve["Retrieval — src/retrieval/hybrid_retriever.py"]
        D1["similarity_search k*3"]
        D2["Split lore vs. dialogue<br/>filter dialogue by character<br/>rebalance by lore_weight"]
        D3["Graph expansion<br/>master/apprentice links from the vault"]
    end

    subgraph Prompt["Prompting — src/llm/persona_manager.py"]
        E1["System prompt for persona<br/>VADER / PALPATINE / GENERIC_SITH"]
        E2["LORE CONTEXT + PAST UTTERANCES"]
    end

    F["GroqChatWrapper<br/>gpt-oss-120b, stream_chat()"]

    subgraph API["FastAPI — src/api/server.py"]
        G1["GET /api/personas"]
        G2["POST /api/chat<br/>StreamingResponse, text/event-stream"]
        G3["GET /metrics"]
    end

    subgraph UI["Clients"]
        H1["React + Vite web UI<br/>frontend/src/App.tsx"]
        H2["Rich terminal CLI<br/>src/main.py"]
    end

    subgraph Obs["Observability — monitoring/"]
        I1["Prometheus"]
        I2["Grafana"]
    end

    A1 --> B1 --> C1
    A2 --> B2 --> C1
    C1 --> C2

    H1 -- "POST /api/chat {message, persona, history}" --> G2
    G2 --> D1
    C2 --> D1
    D1 --> D2 --> E2
    D3 --> D2
    E1 --> F
    E2 --> F
    F -- "token chunks" --> G2
    G2 -- "SSE: data: {content}" --> H1
    G1 --> H1

    H2 -- "query + persona" --> D1
    F -- "rich.live stream" --> H2

    G3 -- "scrape 5s" --> I1 --> I2
```

## How it works

1. **Acquire and index.** `scripts/scrape_wookieepedia.py` writes Wookieepedia articles into the `vault/` notes;
   `scripts/parse_scripts.py` normalizes the film scripts. `LoreProcessor` chunks the vault notes and `ScriptParser` turns each
   script line into a `Document`. `VectorStoreManager` embeds everything with `all-MiniLM-L6-v2` and writes a
   FAISS index to `data/vector_store/`. The CLI does this automatically on first launch if no index is found;
   the API server only *loads* an existing one.
2. **Page load.** The React app calls `GET http://localhost:8000/api/personas`. FastAPI returns the three
   personas defined in `PersonaManager.personas`, which populate the sidebar.
3. **Send.** The user picks a persona and submits a question. The client `POST`s `{ message, persona, history }` to
   `/api/chat`, where `history` is its recent turns. A follow-up such as *"and who trained him?"* first gets its
   name back; see [Conversation memory](#conversation-memory).
4. **Retrieve.** The handler calls `HybridRetriever.retrieve(message, character=persona, k=4)`. That issues a
   FAISS similarity search for 12 candidates, partitions them by `metadata["type"]`, drops dialogue lines
   spoken by anyone other than the selected character, and returns a balanced 4 — roughly half lore, half
   in-character dialogue, backfilling from whichever pool has surplus if one comes up short.
5. **Assemble the prompt.** `PersonaManager.format_context` renders the survivors into `--- LORE CONTEXT ---`
   and `--- PAST UTTERANCES (FOR STYLISTIC REFERENCE) ---` sections. `get_system_prompt` produces the
   in-character system message with the anti-hallucination and never-break-character rules.
6. **Generate.** `GroqChatWrapper.stream_chat` sends `[SystemMessage, HumanMessage(context + query)]` to
   `openai/gpt-oss-120b` on Groq and yields content chunks as they arrive.
7. **Stream out.** The endpoint's async generator wraps each chunk as `data: {"content": "..."}\n\n` and
   terminates with `data: [DONE]`, returned as a `StreamingResponse` with media type `text/event-stream`.
   Exceptions become `data: {"error": "..."}` frames (a fixed message, never the exception text) — still HTTP 200, which is exactly why they are counted
   explicitly in `holocron_chat_errors_total`.
8. **Render.** The browser reads the response body with a `ReadableStream` reader, parses `data:` lines, and
   mutates the last assistant message on each token, producing the live-typing effect.
9. **Observe.** Every stage above records to the Prometheus default registry, served at `/metrics` together
   with `prometheus-fastapi-instrumentator`'s HTTP metrics. Prometheus scrapes it every 5s; Grafana reads
   Prometheus.

The CLI (`src/main.py`) runs steps 4–6 identically, rendering the stream with `rich.live.Live` instead of HTTP.
It has no HTTP server, so its metrics are never scraped.

### Conversation memory

After *"Who is Darth Maul?"*, the question *"and who trained him?"* works.

- **The server stores nothing.** The client sends up to 12 earlier messages with each question, each at most
  2,000 characters; anything else is a 422. Requests without `history` behave as before.
- **Follow-ups are completed by fixed rules, not by an LLM** (`src/retrieval/conversation.py`). "Him" becomes the
  last fitting character named in the conversation, so search and the graph are both asked *"and who trained Darth
  Maul?"*. An LLM rewrite would spend Groq quota and a network wait on every follow-up, and could invent a name.
  The UI and CLI show "Understood as: …", so a wrong guess is visible.
- **A question that stands alone is left alone.** Nothing is carried over when it has no pronoun, or names who the
  pronoun means (*"Why did Vader kill his master?"*). No question in the two eval suites is changed by earlier talk
  of Maul, Leia and the Death Star.
- **When it is unclear, it does not pick.** *"Who trained him?"* after *"Did Maul fight Obi-Wan?"* searches for both,
  and the graph gives no answer.
- **The model sees less than is sent**: the newest 6 messages, each cut to 300 characters, 1,200 in total. With
  headings, a full history added 1,244 characters to the prompt, about 300 tokens; one short exchange added 274.
  The rate limits are unchanged.
- **Earlier answers are not trusted**, because the client could send anything as "assistant". They are quoted in the
  user message, never put in the system prompt or sent as the model's own words.
- **Changing persona keeps the conversation.** Each earlier answer is labelled with who gave it, so Palpatine can be
  asked about what Vader said. **New conversation** in the sidebar (or `new` in the CLI) starts over.

Limits: it knows the names in the vault, plus a few everyday ones such as "Anakin" and "the Emperor". It does not
follow *"that"*, *"the other one"* or a lower-case name the vault lacks, though the model still sees the earlier turns.

### Source citations

Each answer in the web UI lists the lore passages it was written from, and marks its statements with `[n]`.

- **The list is the prompt.** The passages sent to the browser are the same ones, in the same order, that the
  model was given (`src/llm/citations.py`). Dialogue lines are left out, because the prompt offers them as examples
  of a voice and not as facts.
- **Invented numbers never reach the reader.** The model is asked to mark statements with passage numbers. The
  server drops any number that was not in the prompt, even when the marker arrives split across chunks.
- **A marker is the model's own claim.** It shows which passage the model points at, not that the passage supports
  the sentence. Passages that no marker points at are listed as "not cited".
- **It is opt-in for API clients.** With `"citations": true` the stream gains one frame before the answer,
  `data: {"sources": [{"id": 1, "title": "...", "passage": "...", "url": "..."}]}`, and the text may contain
  markers. Without it, the prompt and the stream are what they were before.

### Metrics reference

| Family | Answers |
| --- | --- |
| `holocron_retrieval_duration_seconds`, `holocron_retrieval_returned_documents` | Is retrieval fast, and is it returning fewer than `k` (empty index / over-aggressive filter)? |
| `holocron_retrieval_documents_total{source_type}`, `holocron_retrieval_candidates_total` | What lore:dialogue ratio did the LLM actually see, and how much did the persona filter discard? |
| `holocron_llm_requests_total`, `holocron_llm_time_to_first_chunk_seconds`, `holocron_llm_stream_duration_seconds`, `holocron_llm_stream_chunks_total`, `holocron_llm_{prompt,response}_characters_total` | Is the LLM healthy, how long is its think time, how much text moved? (Chunks/characters are proxies — the streaming API reports no token count.) |
| `holocron_chat_requests_total`, `holocron_chat_errors_total`, `holocron_chat_time_to_first_token_seconds`, `holocron_chat_stream_duration_seconds`, `holocron_chat_client_disconnects_total` | Endpoint-level outcomes, including the failures HTTP status codes cannot express. |
| `holocron_index_loaded`, `holocron_index_vectors`, `holocron_index_documents`, `holocron_index_dimension`, `holocron_personas_loaded` | Startup facts — is the index loaded at all? |

## How to run

### Prerequisites

- **Python 3.13** (a `venv/` is present in this checkout)
- **Node.js 18+** for the web UI
- **A Groq API key** (free at console.groq.com)
- **Docker** (optional) for the monitoring stack

### 1. Backend setup

```bash
python -m venv venv
source venv/Scripts/activate      # Windows Git Bash; use venv\Scripts\activate on cmd/PowerShell
pip install -r requirements.txt
```

Create a `.env` file in the repo root:

```
GROQ_API_KEY=your-groq-api-key
```

`GROQ_API_KEY` is the only required variable; without it the API server fails at startup, because
`GroqChatWrapper` refuses to start without one. `.env` and every other `.env.*` file except
`.env.example` are gitignored. The rest are optional:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | Groq credential |
| `HOLOCRON_GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model to generate with |
| `HOLOCRON_REASONING_EFFORT` | `low` | gpt-oss reasoning effort; empty sends none |
| `HOLOCRON_MAX_OUTPUT_TOKENS` | `400` | Hard cap on tokens per answer |
| `HOLOCRON_MAX_MESSAGE_CHARS` | `500` | Longest accepted question |
| `HOLOCRON_HISTORY_CHARS` | `1200` | Most characters of earlier messages shown to the model; `0` shows none |
| `HOLOCRON_ALLOWED_ORIGINS` | `http://localhost:5180,http://127.0.0.1:5180` | Comma-separated CORS origin allowlist |
| `HOLOCRON_RATE_LIMIT_REQUESTS` | `3` | Chat requests per IP per window; `0` disables the limit |
| `HOLOCRON_RATE_LIMIT_WINDOW` | `60` | Per-IP window, seconds |
| `HOLOCRON_IP_DAILY_LIMIT` | `20` | Chat requests per IP per day |
| `HOLOCRON_GLOBAL_MINUTE_LIMIT` | `4` | Chat requests per minute across all callers |
| `HOLOCRON_GLOBAL_DAILY_LIMIT` | `40` | Chat requests per day across all callers |
| `HOLOCRON_MAX_CONCURRENT_CHATS` | `2` | Answers generating at once |
| `HOLOCRON_TRUSTED_PROXIES` | *(none)* | Comma-separated proxy addresses or CIDR ranges whose `X-Forwarded-For` is believed. Without it, everyone behind a proxy shares one per-IP limit |
| `HOLOCRON_GRAPH` | `vault` | Where lineage links are followed: `vault` (in memory) or `neo4j` (see step 3) |
| `HOLOCRON_NEO4J_URI` / `_USER` / `_PASSWORD` | the local container | Neo4j connection, if not the one in `graph/docker-compose.yml` |
| `HOLOCRON_TRUST_INDEX` | unset | Load a vector index without verifying its manifest (see step 3) |

**Rate limits are strict on purpose.** Groq's free tier is metered in tokens: `gpt-oss-120b` allows roughly
8k a minute and 200k a day (check console.groq.com/settings/limits for your account), and one answer here costs
~1,500–2,000 tokens of context, question and capped answer. That is about 4 answers a minute for the whole
app, so the limits are layered, narrowest first: per IP per minute, per IP per day, global per minute, global
per day, then a cap on concurrent generations (held as 60-second leases, so a client that disconnects early
cannot leak a slot). Every refusal is a 429 with an accurate `Retry-After`, and the UI shows its message in
the conversation. Groq's own `RateLimitError`, if the shared quota runs out anyway, reaches the browser as a
plain message rather than the raw upstream error. Any other failure reaches it as a fixed message with a
reference number; the details are logged on the server under that number.

**Behind a proxy**, set `HOLOCRON_TRUSTED_PROXIES` to the proxy's address and start uvicorn with
`--no-proxy-headers`, so that this setting alone decides which forwarded addresses are believed. The header is
read from the right, past trusted proxies only, so a visitor cannot pick an address by sending the header
themselves.

The limiters are per-process, so with *N* uvicorn workers the effective limits are *N* times the configured
ones. They exist to protect one free-tier quota, not as a distributed quota system.

`requirements.txt` is fully pinned, including `requests` and `beautifulsoup4` for
`scripts/scrape_wookieepedia.py`, so `pip install -r requirements.txt` is the whole backend install.

### 2. Fetch the screenplay corpora

The dialogue half of the retriever comes from two public repositories that are **not** vendored here because
screenplay dialogue is third-party copyrighted text:

```bash
python scripts/fetch_corpora.py
```

| Corpus | Upstream | Used at runtime |
| --- | --- | --- |
| `data/raw/star-wars-scripts/` | [gastonstat/StarWars](https://github.com/gastonstat/StarWars) | **Yes** — `src/main.py` reads `Text_files/EpisodeIV_dialogues.txt` |
| `data/raw/prequel-scripts/` | [jcwieme/data-scripts-star-wars](https://github.com/jcwieme/data-scripts-star-wars) | Optional — `src/ingestion/pipeline.py` reads `5. Data CSV/star_wars_1_data.csv` (prequel dialogue) |

Both directories are gitignored. Skipping this step is not fatal but it is silent in the worst way: the index
builds lore-only, every persona's `PAST UTTERANCES` block is empty, and answers lose their voice with no
error. `src/main.py` now names the missing files and points back at this script rather than skipping quietly.

The script is idempotent; pass `--force` to re-clone. Only `5. Data CSV/` is checked out from the prequel
repo, because a full checkout fails on Windows — that repo carries a macOS resource file named `Icon\r`, and
`?`/control characters are not legal in Windows filenames.

### 3. Build the index

`data/vector_store/` is gitignored. The CLI builds it on first launch from whatever raw data is present:

```bash
python -m src.main
```

You will see `Holocron energy low. Initializing data core...` while it embeds, then `Data core stabilized.`
once `data/vector_store/sith_holocron_index.faiss` is written. Run this once before starting the web backend,
which only loads an existing index.

**The index is trusted code, not data.** FAISS stores its docstore as a pickle, so loading an index executes
whatever is in that file — at import time, before a single request is served. Because `data/vector_store/` is
gitignored, every index is built or obtained out-of-band, which is exactly the situation where a swapped `.pkl`
goes unnoticed. So `save()` also writes `sith_holocron_index.manifest.json` recording a SHA-256 of both files,
and `load()` re-verifies them before unpickling:

| Situation | Behaviour |
| --- | --- |
| No index on disk | `load()` returns `False` |
| Digests match the manifest | Loads |
| Manifest missing, unreadable, or digests differ | Raises `IndexTrustError` |
| `HOLOCRON_TRUST_INDEX=1` | Skips verification, prints a warning, loads anyway |

An index built before this check existed has no manifest and will be refused — rebuild it with
`python -m src.main`. Use `HOLOCRON_TRUST_INDEX=1` only for an index you deliberately took from elsewhere and
have decided to trust.

### Lore vault

Lore lives in `vault/` as linked Markdown notes, not in the index. The FAISS and BM25 indexes are built from the
notes and can always be rebuilt, so the vault is the thing to edit, review and diff:

```markdown
---
title: Darth Plagueis
type: character
aliases: [Plagueis]
source: https://starwars.fandom.com/wiki/Darth_Plagueis
license: CC BY-SA 3.0
species: Muun
apprentices: ['[[Darth Sidious]]']
affiliation: ['[[Sith]]']
---

Darth Plagueis was a Muun Dark Lord of the [[Sith]] who trained [[Darth Sidious]]...
```

- **Open `vault/` in Obsidian** for the graph view and properties. Obsidian's settings folder is gitignored.
- **Add a page** by adding its name to `scripts/vault_seeds.yml` and running `python scripts/scrape_wookieepedia.py`.
  Only links to pages that are in the vault become `[[wikilinks]]`, so a scrape never adds a broken link.
- **Edit by hand** freely. `tests/test_vault_content.py` fails the build on a broken link, a malformed note or a
  title claimed twice, or a training link that doesn't say whether it was Jedi or Sith. A normal scrape keeps
  existing notes; `--refresh` replaces their text but keeps the reviewed links.
- **Licence.** Note text is from Wookieepedia under CC BY-SA 3.0; each note's `source` links its page.

`src/vault` also answers graph questions (`backlinks`, `neighbors(title, depth)`, typed `relations()`,
`related(titles, relations, depth)`, `mentioned_in(text)`). Retrieval uses the last two to follow master and
apprentice links from the notes a question names; see §10.

After editing the vault, rebuild the index (`python scripts/build_index.py`) and restart the backend.

### Optional: the graph in Neo4j

The same links can be loaded into a local Neo4j Community Edition (free), to query them in Cypher and browse them
at <http://localhost:7474> (`neo4j` / `holocron-local`). The app doesn't need it, but with it the chat can answer
questions that search handles badly:

- *"Which of Yoda's apprentices fought in the Clone Wars?"* (conditions)
- *"How many masters did Anakin have?"* and *"Who trained the most apprentices?"* (counts)
- *"How is Mace Windu connected to Maul?"* (chains)

The links behind the answer are added to the prompt and listed under the reply. The model never writes Cypher:
`src/graph/questions.py` fills in fixed, read-only queries, and only when it understands every word. Anything else
goes to ordinary search. The **lore map** in the sidebar is drawn from the notes, so it works without Neo4j.

```bash
docker compose -f graph/docker-compose.yml up -d --wait
python scripts/load_graph.py                              # again after every vault edit
HOLOCRON_GRAPH=neo4j uvicorn src.api.server:app --port 8000
docker compose -f graph/docker-compose.yml down           # when finished
```

In PowerShell, set the variable first: `$env:HOLOCRON_GRAPH = "neo4j"`.

```cypher
// Who trained the master of Darth Maul?
MATCH (:Character {title: 'Maul'})<-[:TRAINED]-(master)<-[:TRAINED]-(answer)
RETURN master.title, answer.title
```

The vault stays the source of truth and Neo4j is a copy. If Neo4j is off at startup, or was loaded from different
notes, the app logs a warning and uses the vault. If it stops while the app is running, lookups move to the vault
and Neo4j is tried again a minute later. Until then the questions above are answered from search alone, and
`holocron_graph_fallbacks_total` shows it happening. Design and next phases: [`docs/NEO4J_PLAN.md`](docs/NEO4J_PLAN.md).

### 4. Run the web app

```bash
# terminal 1 — API on :8000
uvicorn src.api.server:app --reload --port 8000

# terminal 2 — UI on :5180
cd frontend
npm install
npm run dev
```

Open <http://localhost:5180>. The Vite dev port (5180) is set in `frontend/vite.config.ts`.

The API origin defaults to `http://localhost:8000`. To point the UI somewhere else, copy
`frontend/.env.example` to `frontend/.env.local` and set `VITE_API_URL`:

```
VITE_API_URL=https://holocron.example.com
```

Vite inlines `VITE_*` variables into the built bundle, so that value is public — never put a secret there.
Whatever origin the UI is *served from* must also appear in the backend's `HOLOCRON_ALLOWED_ORIGINS`, or the
browser blocks the request before it reaches FastAPI.

Styling is Tailwind v4, configured the v4 way: `@import "tailwindcss"` and an `@theme` block in
`frontend/src/index.css` carry the `sith-*` palette. There is no `tailwind.config.js` — v4 does not read one
unless an explicit `@config` points at it.

### 5. Run the monitoring stack (optional)

```bash
cd monitoring
docker compose up -d
```

- Grafana: <http://localhost:3005> (`admin` / `admin`; anonymous viewing is enabled for local demos)
- Prometheus: <http://localhost:9094>
- Raw metrics: <http://localhost:8000/metrics>

The backend runs on the host, not in Compose — Prometheus scrapes it via `host.docker.internal:8000`. If you
move the backend, edit `monitoring/prometheus/prometheus.yml` and reload without restarting:
`curl -X POST http://localhost:9094/-/reload`. Grafana's datasource is provisioned automatically.

The **Sith Holocron — RAG backend** dashboard is committed at
`monitoring/grafana/dashboards/holocron.json` and loads into the *Sith Holocron* folder at startup. Five rows,
top to bottom: startup facts (is an index even loaded), the chat endpoint, retrieval, the LLM, and raw HTTP.
The provider re-reads the directory every 30s, so edits to the JSON appear without a container restart.

Two panels are worth knowing about before you need them:

- **Chat requests by outcome** is the only place a chat failure is visible. `event_generator()` catches every
  exception and emits it as an SSE error frame with HTTP 200 already on the wire, so a total Groq outage
  looks like perfectly healthy traffic in the HTTP row.
- **Documents returned per call** should sit at `k` (4). A mean below that means the index is thin or the
  persona filter discarded every dialogue hit — answers are less grounded than they appear.

`tests/test_dashboard.py` asserts that every panel queries a metric that actually exists and that every
`holocron_*` family is plotted somewhere, because a panel pointed at a renamed metric renders an empty graph
rather than an error — indistinguishable from "no traffic yet".

### 6. Run the tests

```bash
pytest                       # the suite
pip install -r requirements-dev.txt && ruff check .   # the linter CI runs
```

The first `pytest` run downloads `all-MiniLM-L6-v2` (~90 MB) and takes a few minutes; later runs are quick.

`.github/workflows/ci.yml` runs three jobs in parallel on pushes to `master` and on pull requests:

| Job | Steps |
| --- | --- |
| `lint` | `ruff check .` |
| `frontend` | ESLint, `tsc -b` and `npm test` |
| `test` | `pytest` on Python 3.13, with CPU-only torch |

CI deploys nothing and does not build the frontend; run `npm run build` in `frontend/` before pushing changes there.

No Groq key is needed — the wrapper tests pass an explicit mock key and the API tests use a stub LLM — but
`GroqChatWrapper` refuses to start without *some* key, so CI supplies an obviously fake one.

`ruff.toml` is committed deliberately: without a config in the repo, ruff walks up the filesystem and can pick
up whatever `pyproject.toml` sits above the checkout, which is how a clean local run and a failing CI run
manage to coexist.

CI does not measure retrieval either. It never fetches a corpus, so an upstream corpus vanishing or a chunking
change tanking recall would pass both jobs; run the eval below by hand after changes like those.

### 7. Measure retrieval

`pytest` proves the retriever does what it was told. It does not prove that asking about the Rule of Two
returns the Rule of Two — every retrieval test stubs the vector store, so recall is untested by construction.
`src/eval/retrieval_eval.py` measures that, over a real index, with no LLM in the loop:

```bash
python scripts/build_index.py          # or --require-dialogue to refuse a lore-only index
python scripts/run_retrieval_eval.py
```

The scores of the original ten cases, over an index of 3,728 chunks (1,768 lore from the 47 vault notes, 1,960
dialogue). These are unchanged by graph expansion. The multihop and control cases added with it, and their
numbers, are in §10:

```
case                               hit   recall  rank  missed
lore-sith-code-passion             yes   1.00    2
lore-sith-code-paraphrase          yes   1.00    2
lore-rule-of-two-bane              yes   1.00    1
lore-rule-of-two-apprentice        NO    0.00    -     title=Rule of Two,phrase=kill the Sith Master
lore-threepio-protocol             yes   1.00    1
dialogue-vader-lack-of-faith       NO    0.00    -     speaker=VADER,phrase=lack of faith
dialogue-vader-plans-interrogation yes   1.00    3
dialogue-vader-force-is-strong     NO    0.00    -     speaker=VADER,phrase=Force is strong
mixed-sith-philosophy-vader        yes   0.50    4     title=Code of the Sith
persona-filter-excludes-others     yes   1.00    3

  dialogue   cases=4   hit_rate=0.500 recall@k=0.500
  lore       cases=5   hit_rate=0.800 recall@k=0.800
  mixed      cases=1   hit_rate=1.000 recall@k=0.500
cases=10 k=4 recall@k=0.650 hit_rate=0.700 mrr=0.392 empty=0
```

That is lower than before the vault, and for two reasons that are not regressions in the retriever:

- **The suite was written against three lore pages.** With 47 notes, *"Must the Sith apprentice kill their
  master?"* is answered by the Order 66 and Darth Bane notes, which say the same thing and outrank the Rule of
  Two chunk the case expects. The retrieved text is right; the case names one page.
- **Lore now fills its half of the context.** Retrieval returns `k/2` lore and `k/2` dialogue and backfills
  from the other side when one comes up short. With three lore chunks it almost always came up short, so
  dialogue got three or four of the four slots. Now it gets two, and *"Force is strong"*, which used to land
  at rank 4, does not make the cut.

Both are worth acting on: cases that accept any note that answers the question, and a persona-aware lore weight.
The scores before the vault, over 1,963 chunks (3 lore, 1,960 dialogue):

```
case                               hit   recall  rank  missed
lore-sith-code-passion             yes   1.00    2
lore-sith-code-paraphrase          yes   1.00    1
lore-rule-of-two-bane              yes   1.00    1
lore-rule-of-two-apprentice        yes   1.00    1
lore-threepio-protocol             yes   1.00    1
dialogue-vader-lack-of-faith       NO    0.00    -     speaker=VADER,phrase=lack of faith
dialogue-vader-plans-interrogation yes   1.00    1
dialogue-vader-force-is-strong     yes   1.00    4
mixed-sith-philosophy-vader        yes   0.50    2     title=Code of the Sith
persona-filter-excludes-others     yes   1.00    1

  dialogue   cases=4   hit_rate=0.750 recall@k=0.750
  lore       cases=5   hit_rate=1.000 recall@k=1.000
  mixed      cases=1   hit_rate=1.000 recall@k=0.500
cases=10 k=4 recall@k=0.850 hit_rate=0.900 mrr=0.725 empty=0
```

How it got there, each step measured on the same suite and the pre-vault index:

| | recall@k | hit_rate | mrr |
| --- | --- | --- | --- |
| dense only | 0.650 | 0.700 | 0.700 |
| \+ BM25 fusion | 0.750 | 0.800 | 0.700 |
| \+ persona-scoped retrieval | **0.850** | **0.900** | **0.725** |

Publishing the worst number first was the point — every step below came out of reading the one before it:

- **"What is the Code of the Sith?" did not retrieve the Code of the Sith**, while the near-verbatim
  `lore-sith-code-paraphrase` retrieved it at rank 1, and `lore-rule-of-two-bane` — whose expectation is the
  literal string "Darth Bane" — also hit at rank 1. Proper nouns landing while paraphrases missed is the
  argument for a lexical scorer rather than a larger embedding model. Adding one took lore retrieval to 100%.
- **MRR did not move for fusion**, because fusion is a reordering: two cases gained a rank and
  `mixed-sith-philosophy-vader` lost one. Hit rate is what improved. A single headline number would have hidden
  both halves of that.
- **The dialogue misses were not a chunk-length problem**, which is what they looked like — both were the
  shortest lines in the suite. Instrumenting the actual candidate pools showed something else: Vader speaks 41
  of 1,908 chunks, so a `k*3=12` general pool for *"Vader threatening an officer who doubts the Force"* came
  back TARKIN, LEIA, BEN and a single Vader line. The persona filter ran on that pool and had almost nothing to
  keep. Scored against Vader's own lines, the target ranked 2nd. The fix was to retrieve the persona's lines in
  a search of their own rather than filtering them out of a general top-k — see §9.

One case still misses. *"Vader threatening an officer who doubts the Force"* should retrieve "I find your lack
of faith disturbing", and shares no content word with it: BM25 has nothing to match, and the embedding gap
between "doubts the Force" and "lack of faith" is wider than the gap to Vader's several other Force lines. It
is a genuine semantic miss rather than a plumbing one, and the honest fix is a reranker or query expansion, not
another retrieval tweak.

Scores break out by corpus because the failure this project actually has is a missing corpus, and a
whole-suite hit rate near 50% reads as mediocre retrieval rather than as half the index being absent.

Pass `--min-hit-rate` / `--min-mrr` to turn a run into a gate; without them it only reports. Exit code 1 means
a floor was breached, 2 means the suite could not run at all — "retrieval got worse" and "there was nothing to
measure" are different problems and this project has shipped both.

Every expectation in `src/eval/cases/retrieval.json` was checked against corpus content that is in the repo, so
a failure means retrieval changed rather than that the case was aspirational. Add a case whenever a retrieval
bug is fixed; the suite is meant to grow into a record of what this system has gotten wrong before.

### 8. Rebuild the index incrementally

A full rebuild re-embeds all 1,963 chunks, which is most of a minute on CPU and grows linearly with the corpus.
Adding one Wookieepedia page should not cost that:

```bash
python scripts/build_index.py --incremental --dry-run   # what would change, embedding nothing
python scripts/build_index.py --incremental             # embed only the delta
```

Chunk ids are a SHA-256 of the chunk's text plus its identifying metadata (`type`, `title`, `character`) and
are used as the FAISS docstore keys, so the index itself records what it holds — there is no sidecar manifest
to drift out of sync with reality. Ids are content-derived rather than positional because chunk #7 of an
article is a different chunk after a re-scrape and re-split, while the *text* of an untouched passage hashes
the same either way.

`--no-prune` keeps chunks that are no longer in the local corpus. Reach for it when this machine's corpus is
knowingly partial — a rate-limited scrape, or corpora that were never fetched — so a sync does not delete data
it merely cannot see.

An index built before ids were content-derived holds UUID keys that can never match, so the first
`--incremental` run against it reports total churn and warns that a plain rebuild is cheaper. `--dry-run`
surfaces that before spending the embeddings.

### 9. Why a persona gets its own search

When a persona filter is active, `HybridRetriever` runs a **second, speaker-scoped pair of searches** — dense
and lexical, both filtered to the names that persona answers to — and builds the dialogue half of the result
from those. It does not filter dialogue out of the general top-k.

That is not a micro-optimisation; filter-after-fetch could not work here at all, and the eval is what proved
it. Vader speaks 41 of 1,908 chunks. A `k*3=12` candidate pool for *"Vader threatening an officer who doubts
the Force"* came back:

```
TARKIN, LEIA, TARKIN, TARKIN, TARKIN, TROOPER, MOTTI, BEN, LEIA, QUI-GON, VADER, BEN
```

One Vader line, and not the right one — so the most-quoted line in the corpus was unreachable no matter how the
rebalance was tuned. Scored against Vader's own 41 lines, the target ranks 2nd. The general pool still supplies
lore, because lore has no persona to scope to.

The cost is that FAISS has no filtered index: it fetches `fetch_k` neighbours and discards those failing the
predicate, so `fetch_k` has to be large enough that `k` survive. For a persona holding 2% of the corpus the
default `fetch_k=20` returns nothing, so `VectorStoreManager.search` scans the whole index when a filter is
given. That is honest at 1,908 chunks and it is the first thing that has to change past a few hundred thousand
— at that size the persona filter belongs in the index, not after it.

### 10. Graph expansion: following master and apprentice links

*"Who trained the Sith Lord who trained Palpatine?"* names Palpatine, so every retriever ranks Darth Sidious's
note first. The answer (Darth Tenebrous) is in Darth Plagueis's note, which shares almost no words with the
question. Retrieval that only measures similarity to the question cannot make that hop. The vault records it
in its `masters` / `apprentices` frontmatter.

When `HybridRetriever` is given the vault (the API and CLI both give it one), lore retrieval does this:

1. **Seeds.** The notes the question names by title or alias (`Vault.mentioned_in`), plus the note of the top
   lore hit, which covers a question that describes someone without naming them.
2. **Hops.** It follows master and apprentice links, in either direction, out to `graph_depth=2`
   (`Vault.related`). Affiliation links are left out on purpose: they point at hubs such as *Sith* and
   *Galactic Empire* that link to half the vault, so following them makes the search wider without aiming it.
3. **Scoped search.** It runs a dense + BM25 search over only the notes those hops reach, the same pattern as
   the persona-scoped search in §9.
4. **Fusion.** It fuses that ranking into the lore ranking with weighted RRF (`graph_weight=1.0`), keeping
   the top direct lore hit in first place.

The eval has two new kinds of case. Five `multihop` cases have answers one or two lineage links from the note the
question names. Three `lore-control-*` cases ask a plain question about a character with many lineage links
(*"Tell me about Darth Maul"*), where expansion must not crowd out the character's own note.

| | lore (incl. controls) | multihop | all 18 cases |
| --- | --- | --- | --- |
| k=4, no expansion (`--graph-depth 0`) | 0.875 | 0.200 | 0.611 |
| k=4, with expansion | 0.875 | **0.400** | **0.667** |
| k=8, no expansion | 1.000 | 0.400 | 0.778 |
| k=8, with expansion | 1.000 | **1.000** | **0.944** |

Hit rate throughout. Dialogue and mixed cases are identical with and without expansion. No case that hit before
misses after.

The control cases changed the design twice:

- **First version: graph ranking fused into the whole candidate list.** That list is half dialogue, so a
  lore-only graph ranking was competing against dialogue ranks. All three controls failed: *"Tell me about
  Darth Maul"* came back with Sidious's note and not Maul's. The graph ranking now fuses with the lore ranking
  only.
- **Second version: double counting.** Both searches read the same index, so a Sidious chunk that the main
  search had already found also came first in the graph ranking. RRF scored that as two retrievers agreeing,
  and the controls still failed. Dropping such chunks from the graph ranking fixed the controls but cut
  multihop back to 0.4 at k=8. The agreement was real signal: a chunk that matches the question *and* sits on
  the lineage path is usually the answer. The rule that keeps both is to put the top direct lore hit first and
  let the graph re-rank only the places after it.

At the app's k=4, lore gets two places in the context, so expansion can add at most one chunk. That is why
multihop stops at 0.4 there. *"What species was the master of Darth Vader's Sith Master?"* reaches Plagueis's
note, but not the chunk that says *Muun*. Raising k, or giving lore more places when the question names no
persona, would buy the rest, at the cost of tokens on every answer. The eval shows what that would gain; it is
a separate decision from this change.

```bash
python scripts/run_retrieval_eval.py                    # with expansion (default)
python scripts/run_retrieval_eval.py --graph-depth 0    # without, for comparison
python scripts/run_retrieval_eval.py --k 8 --graph-weight 1.5
python scripts/run_retrieval_eval.py --graph neo4j      # same links, followed in Neo4j
```

**Questions about links.** `scripts/run_graph_eval.py` asks 62 questions such as *"who has had more than one
master"* and checks whether the passages name every character in the answer (k=4):

| | Names found | Complete answers |
| --- | --- | --- |
| Search only | 30% | 18% |
| Search + Neo4j | 98% | 98% |

Those questions were used to improve the reader, so 98% is not what to expect on new ones. The fair figure is its
first run on 30 questions written by someone who hadn't seen it: it understood 19, answered 17 of those well, and
left the rest to search. It also ignored all 15 questions that only looked similar.

On the Grafana source panel, chunks that only the graph search reached appear as `retriever="graph"`.

### Other commands

**Chat from the terminal:**

```bash
python -m src.main
```

Choose a persona by number, then chat. `new` starts a new conversation; `exit`, `quit`, or `bye` closes the holocron.

**Chat over HTTP:**

```bash
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Tell me of the power of the dark side.", "persona": "PALPATINE"}'
```

Valid `persona` values: `VADER`, `PALPATINE`, `GENERIC_SITH`. Unknown values fall back to `GENERIC_SITH` in the
prompt and to the `other` label in metrics.

To ask a follow-up, add the earlier messages, oldest first. `persona` says who gave an answer and is optional:

```json
{"message": "and who trained him?", "persona": "VADER",
 "history": [{"role": "user", "content": "Who is Darth Maul?"},
             {"role": "assistant", "content": "...", "persona": "VADER"}]}
```

To get numbered sources, send `"citations": true`; see [Source citations](#source-citations).

A completed follow-up is reported first in the stream, as `data: {"understood": "and who trained Darth Maul?"}`.

**Regenerate the corpora** (only needed to rebuild raw data):

```bash
python scripts/scrape_wookieepedia.py   # Wookieepedia pages in scripts/vault_seeds.yml -> vault/*.md
python scripts/parse_scripts.py         # normalize film scripts -> data/processed/star_wars_dialogues.json
python scripts/synthesize_dataset.py    # build an instruction-tuning JSONL from the dialogue set
```

**Frontend scripts** (from `frontend/`): `npm run dev`, `npm run build`, `npm run preview`, `npm run lint`, `npm test`.

---

## Project status

Per `WORKPLAN.md`, Phases 1–5 are complete: ingestion, indexing, hybrid retrieval, persona prompting, the
LLM wrapper (Gemini, since replaced by Groq), the persona audit framework, and the CLI. Phase 6 (web migration) delivered the FastAPI
streaming backend and the React holocron UI, since extended with a Prometheus/Grafana observability layer.
Still outstanding: persona-filter/hybrid-search tuning, the end-to-end stress test, a committed Grafana
dashboard, and a deployment guide.

Development follows `PROTOCOL.md`: tests first, `pytest` green before every commit, no hardcoded secrets, and
a persona audit plus context logging for any change touching retrieval or prompting.
