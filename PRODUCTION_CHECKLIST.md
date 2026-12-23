# Production-readiness checklist

Audit of `feat/lore-vault` @ `ac31626` (2026-12-23). Items are ordered by priority
within each section. **P0** = blocks a public launch, **P1** = needed soon after,
**P2** = hardening / polish.

## What is already in good shape

- Pinned Python deps, CI (ruff + pytest + tsc/vite build + report-only retrieval eval).
- Layered rate limits (per-IP minute/day, global minute/day) and a concurrency gate.
- Readiness probe (`/healthz` 503 until the index loads); refuses to start without an index.
- Prometheus metrics for chat outcomes, TTFT, LLM errors, disconnects; Grafana dashboard.
- Index manifest checked before the FAISS pickle is loaded; output-token cap and LLM timeout.
- Strict CORS allow-list, request size limit, no secrets in the frontend bundle.

## 1. Security (P0)

- [ ] **Stop leaking raw exceptions to the browser.** `client_error_message()` in
      `src/api/server.py` returns `str(error)` for anything but a rate limit — upstream
      errors can include request IDs, URLs, or config details. Map to a fixed message +
      correlation ID; log the real error server-side.
- [ ] **Real client IP behind a proxy.** Rate limiting keys on `request.client.host`,
      which is the load balancer's IP in any hosted deployment — every user shares one
      bucket. Run uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy>` (or read
      a trusted `X-Forwarded-For` hop) and test it.
- [ ] **Lock down `/metrics`.** It is exposed on the public app. Serve it on a separate
      internal port, or require a token / network policy.
- [ ] **Prompt-injection guardrails.** The user query and retrieved lore are concatenated
      into one `HumanMessage`. Add: delimiters + "treat context as data" instruction in
      the system prompt, a cap on persona string (validate against known IDs → 422 instead
      of silently falling back), and a red-team eval set (jailbreaks, "ignore your
      instructions", system-prompt extraction).
- [ ] **Content moderation.** A "ruthless Sith" persona is a magnet for abuse. Add an input
      and/or output safety check (e.g. a moderation model on Groq or a Llama Guard pass),
      plus a refusal style that stays in character.
- [ ] **Secrets handling.** Load `GROQ_API_KEY` from the host's secret store, not `.env`;
      document key rotation. Confirm `.env` was never committed (`git log --all -- .env`).
- [ ] **Index artifact integrity.** `allow_dangerous_deserialization=True` is safe only if
      the index is built in CI and shipped as a signed/hashed artifact. Bake it into the
      image at build time; never load an index from a writable volume.
- [ ] **Security headers / TLS** at the edge (HSTS, CSP for the frontend, `X-Content-Type-Options`).
- [ ] **Dependency scanning**: Dependabot or `pip-audit` + `npm audit` in CI.

## 2. Deployment & infrastructure (P0)

- [ ] **Dockerfile for the API** (multi-stage, non-root user, embedding model pre-downloaded
      into the image so cold start does not hit the HF Hub, index baked in).
- [ ] **Frontend hosting** — static build to a CDN / GitHub Pages / Vercel with `VITE_API_URL`
      set per environment; matching `HOLOCRON_ALLOWED_ORIGINS`.
- [ ] **Pick a host** (Fly.io / Render / Cloud Run). Note MiniLM + FAISS need ~1 GB RAM;
      size accordingly and set the readiness probe to `/healthz`.
- [ ] **Single-worker or shared state.** Rate limits are in-process: N workers = N× quota.
      Either run one worker per instance with one instance, or move limits to Redis.
- [ ] **Deploy pipeline**: CI builds the index + image on merge to `master`, pushes to a
      registry, deploys to staging, smoke-tests, promotes to prod.
- [ ] **Environment config doc** — one table of every `HOLOCRON_*` variable, default, and
      recommended prod value (partially in README; make it the single source).
- [ ] **Graceful shutdown**: drain in-flight SSE streams on SIGTERM.
- [ ] Remove the `__main__` `0.0.0.0` launcher or gate it to dev.

## 3. LLM reliability & cost (P0/P1)

- [ ] **Provider fallback.** One Groq model on the free tier is a single point of failure.
      Add a fallback model (`gpt-oss-20b`) or second provider on 5xx / rate limit.
- [ ] **Paid tier or budget cap.** 40 answers/day globally is a demo, not production. Decide
      the budget, upgrade the Groq plan, and alert at 80% of daily spend.
- [ ] **Token accounting.** Metrics count characters; record actual prompt/completion tokens
      from the response usage field so cost dashboards are accurate.
- [ ] **Response caching** for repeated questions (hash of persona + normalised query) to
      save quota.
- [ ] **Streaming timeout** — the 30 s timeout is per request; also cap total stream wall
      time and handle a stalled stream.

## 4. Product features (P1)

- [ ] **Conversation history.** Each request is stateless — follow-ups ("and his master?")
      lose context. Send last N turns from the client (bounded) and use them for query
      rewriting before retrieval. (Workplan Task 9 is still open.)
- [ ] **Source citations** in the UI — return the retrieved doc titles alongside the stream so
      answers are verifiable.
- [ ] **Frontend robustness**: persona fetch failure shows nothing (only `console.error`);
      add an error/retry state, a stop-generation button (`AbortController`), and a
      reconnect message when the stream drops.
- [ ] **Accessibility**: keyboard nav for persona picker, `aria-live` on the streaming message,
      respect `prefers-reduced-motion` for CRT/framer effects.
- [ ] **Mobile layout** check.
- [ ] Legal: Star Wars is Lucasfilm IP and screenplay text is copyrighted — add a fan-project
      disclaimer, confirm the Wookieepedia CC BY-SA attribution is shown, and keep it non-commercial.
- [ ] Privacy notice: what is logged (queries? IPs?) and for how long.

## 5. Quality & evaluation (P1)

- [ ] **Promote the retrieval eval to a gate** (`--min-hit-rate`) once the case set grows; grow
      it to 50–100 cases across personas.
- [ ] **Generation eval**: LLM-as-judge for groundedness (answer supported by context),
      persona adherence and refusal correctness; run nightly against the live model to
      catch provider-side model changes. `PersonaAuditor` is heuristic only.
- [ ] **Safety eval set** (see §1) run in CI with a stub + nightly with the real model.
- [ ] **E2E test**: Playwright against the built frontend + API with a stub LLM.
- [ ] **Load test** (k6 / Locust) to confirm limits, concurrency gate, and memory under SSE load.
- [ ] Frontend lint in CI (`npm run lint` is defined but not run) and a few component tests.
- [ ] Type-check the backend (mypy/pyright) in CI.

## 6. Observability & operations (P1)

- [ ] **Structured logging** (JSON) with request ID, persona, latency, outcome, error type —
      there is currently no application logging at all.
- [ ] **Error tracking** (Sentry or similar) for both API and frontend.
- [ ] **Alerts**: chat error rate, TTFT p95, Groq 429s, daily quota usage, readiness failures.
- [ ] **Tracing** of retrieve → prompt → LLM spans (OpenTelemetry, or Langfuse for LLM traces).
- [ ] Grafana in `monitoring/` uses `admin/admin` + anonymous access — fine locally, must not
      ship; use the host's managed metrics or secure it.
- [ ] **Uptime check** on `/healthz` from outside.
- [ ] **Runbook**: Groq outage, key revoked, quota exhausted, index rebuild/rollback.

## 7. Data & index lifecycle (P2)

- [ ] Version the index (manifest hash in `/healthz`) so you know which index prod serves.
- [ ] Scheduled re-scrape of the vault with review before re-index; pin corpus commits in
      `fetch_corpora.py` so builds are reproducible.
- [ ] Index rollback: keep the previous image/index tag deployable.

## 8. Housekeeping (P2)

- [ ] Update `WORKPLAN.md` — most tasks are done but unchecked; it still mentions OpenAI/Anthropic.
- [ ] Two working copies exist (`C:\Users\thoma\Sith_Holocron` is 17 commits behind); retire the stale one.
- [ ] Add a `LICENSE`, `CHANGELOG`, and version the API (`/api/v1`).
- [ ] Move `pytest`/`httpx` from `requirements.txt` to `requirements-dev.txt` so the prod image is smaller.
- [ ] Add `pyproject.toml` (package metadata, tool config in one place).

## Suggested order

1. Security P0 (error leak, proxy IP, `/metrics`, persona validation) — small code changes.
2. Dockerfile + host + deploy pipeline → staging URL.
3. Structured logging, Sentry, alerts.
4. Moderation + prompt-injection eval.
5. Conversation history + citations.
6. Budget / provider fallback before announcing it publicly.
