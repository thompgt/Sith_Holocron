import json
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from src.graph import Neo4jGraph, explorer_graph, open_graph, try_answer
from src.llm.groq_wrapper import GroqChatWrapper
from src.llm.persona_manager import PersonaManager
from src.observability import metrics
from src.retrieval.conversation import MAX_HISTORY_MESSAGES, Turn, resolve_follow_up
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import VectorStoreManager
from src.vault import VAULT_DIR, Vault, load_vault

# --- configuration ------------------------------------------------------

#: Comma-separated list of browser origins allowed to call this API. Defaults to
#: the Vite dev server this repo's frontend runs on.
DEFAULT_ALLOWED_ORIGINS = "http://localhost:5180,http://127.0.0.1:5180"

#: Longest accepted chat message. Every request spends Groq quota, and the
#: retrieved context already makes each prompt ~1,500 tokens, so a question
#: does not need to be an essay.
MAX_MESSAGE_CHARS = int(os.getenv("HOLOCRON_MAX_MESSAGE_CHARS", "500"))

# Rate limits. The binding constraint on Groq's free tier is tokens, not
# requests: openai/gpt-oss-120b allows roughly 8k tokens a minute and 200k a
# day (see console.groq.com/settings/limits for your account), and one answer
# here costs ~1,500-2,000 (context + 400-token cap). That is about 4 answers a
# minute for the *whole app*, so the global minute limit sits at that and the
# daily and per-visitor limits are well inside the rest. Every value is
# overridable; 0 disables a limit.

#: Per-IP limit per short window.
RATE_LIMIT_REQUESTS = int(os.getenv("HOLOCRON_RATE_LIMIT_REQUESTS", "3"))
RATE_LIMIT_WINDOW_SECONDS = float(os.getenv("HOLOCRON_RATE_LIMIT_WINDOW", "60"))

#: Per-IP limit per day.
IP_DAILY_LIMIT = int(os.getenv("HOLOCRON_IP_DAILY_LIMIT", "20"))

#: Whole-app limits, shared by every caller.
GLOBAL_MINUTE_LIMIT = int(os.getenv("HOLOCRON_GLOBAL_MINUTE_LIMIT", "4"))
GLOBAL_DAILY_LIMIT = int(os.getenv("HOLOCRON_GLOBAL_DAILY_LIMIT", "40"))

#: Answers being generated at once. Each holds a Groq stream open.
MAX_CONCURRENT_CHATS = int(os.getenv("HOLOCRON_MAX_CONCURRENT_CHATS", "2"))

DAY_SECONDS = 24 * 60 * 60.0
GLOBAL_KEY = "*"


def allowed_origins() -> list[str]:
    raw = os.getenv("HOLOCRON_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# --- rate limiting ------------------------------------------------------


class RateLimiter:
    """Fixed-window per-key request limiter.

    In-process and therefore per-worker: with N uvicorn workers the effective
    limit is N times the configured one. It is a guard against a single client
    draining the Groq quota, not a distributed quota system -- that would need
    shared state.
    """

    def __init__(self, limit: int, window_seconds: float):
        self.limit = limit
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._windows: dict[str, tuple[float, int]] = {}

    def check(self, key: str, now: float | None = None) -> bool:
        """Record a request. Returns False when the caller is over its limit."""
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            window_start, count = self._windows.get(key, (now, 0))
            if now - window_start >= self.window_seconds:
                window_start, count = now, 0
            if count >= self.limit:
                return False
            self._windows[key] = (window_start, count + 1)

            # Opportunistic sweep so the dict cannot grow without bound from a
            # rotating set of source addresses.
            if len(self._windows) > 4096:
                self._windows = {
                    k: v
                    for k, v in self._windows.items()
                    if now - v[0] < self.window_seconds
                }
            return True

    def retry_after(self, key: str, now: float | None = None) -> int:
        """Whole seconds until ``key``'s current window resets (at least 1)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            window_start, _ = self._windows.get(key, (now, 0))
        return max(1, math.ceil(self.window_seconds - (now - window_start)))


class ConcurrencyGate:
    """At most ``limit`` chats generating at once.

    Slots are leases that expire after ``lease_seconds``. The slot is released
    in the SSE generator's ``finally``, but if a client disconnects before the
    generator first runs that ``finally`` never executes; the lease expiry
    stops a leaked slot from locking the endpoint forever.
    """

    def __init__(self, limit: int, lease_seconds: float = 60.0):
        self.limit = limit
        self.lease_seconds = lease_seconds
        self._lock = threading.Lock()
        self._leases: dict[int, float] = {}
        self._next = 0

    def acquire(self, now: float | None = None) -> int | None:
        """Take a slot. Returns a token to release, or None when full."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self._leases = {
                t: start for t, start in self._leases.items()
                if now - start < self.lease_seconds
            }
            if self.limit > 0 and len(self._leases) >= self.limit:
                return None
            self._next += 1
            self._leases[self._next] = now
            return self._next

    def release(self, token: int | None) -> None:
        if token is None:
            return
        with self._lock:
            self._leases.pop(token, None)


rate_limiter = RateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_SECONDS)
ip_daily_limiter = RateLimiter(IP_DAILY_LIMIT, DAY_SECONDS)
global_minute_limiter = RateLimiter(GLOBAL_MINUTE_LIMIT, 60.0)
global_daily_limiter = RateLimiter(GLOBAL_DAILY_LIMIT, DAY_SECONDS)
concurrency_gate = ConcurrencyGate(MAX_CONCURRENT_CHATS)


def _too_many(detail: str, retry_after: int) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=detail,
        headers={"Retry-After": str(retry_after)},
    )


def enforce_rate_limits(client_key: str) -> None:
    """Raise 429 if any limit is exceeded, checking the narrowest first.

    Each check records the request as it passes, so a request refused by a
    later (global) check has still used up the caller's own allowance. That is
    deliberate: it errs strict, which is the point.
    """
    if not rate_limiter.check(client_key):
        raise _too_many(
            "Too many requests. The dark side rewards patience.",
            rate_limiter.retry_after(client_key),
        )
    if not ip_daily_limiter.check(client_key):
        raise _too_many(
            "You have reached today's limit. Return tomorrow.",
            ip_daily_limiter.retry_after(client_key),
        )
    if not global_minute_limiter.check(GLOBAL_KEY):
        raise _too_many(
            "The Holocron is busy. Try again in a minute.",
            global_minute_limiter.retry_after(GLOBAL_KEY),
        )
    if not global_daily_limiter.check(GLOBAL_KEY):
        raise _too_many(
            "The Holocron has spent its power for today. Return tomorrow.",
            global_daily_limiter.retry_after(GLOBAL_KEY),
        )


# --- RAG engine ---------------------------------------------------------


@dataclass
class Engine:
    """The RAG components, assembled once at startup."""

    pm: PersonaManager
    retriever: HybridRetriever
    llm: GroqChatWrapper
    vs_manager: VectorStoreManager
    vault: Vault | None = None
    #: Neo4j when it is in use, else the vault itself.
    graph: Vault | Neo4jGraph | None = None


#: Populated by the lifespan handler. None until startup succeeds, which is what
#: /healthz reports on.
engine: Engine | None = None


def build_engine() -> Engine:
    """Construct the RAG engine, refusing to come up without an index.

    load() used to be called and its result thrown away. With the gitignored
    vector store absent that left search() returning nothing, so every answer was
    ungrounded and still HTTP 200 -- a fully broken deployment with no symptom
    anywhere. An index is a hard prerequisite, so failing to find one is a
    startup failure.
    """
    pm = PersonaManager()
    vs_manager = VectorStoreManager(persist_directory="data/vector_store")

    if not vs_manager.load():
        raise RuntimeError(
            "No vector index at data/vector_store/. The API only loads an "
            "existing index; build one first with `python -m src.main`."
        )

    vault = load_vault(VAULT_DIR)
    graph = open_graph(vault)
    return Engine(
        pm=pm,
        # The vault supplies the lineage edges graph expansion follows. A
        # missing vault loads as empty, which turns expansion off rather than
        # failing startup: the index alone still answers.
        retriever=HybridRetriever(
            vs_manager, persona_manager=pm, vault=vault, graph=graph
        ),
        llm=GroqChatWrapper(),
        vs_manager=vs_manager,
        vault=vault,
        graph=graph,
    )


def require_engine() -> Engine:
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Holocron is not initialised.",
        )
    return engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # A module-level singleton assigned from the lifespan handler is the shape
    # FastAPI's startup hook has; the alternative (app.state) is the same global
    # with extra indirection. require_engine() is the only reader.
    global engine  # noqa: PLW0603
    engine = build_engine()

    # Startup facts. Recorded once so /metrics answers "is the index even
    # loaded?" before any traffic arrives.
    metrics.record_index_stats(engine.vs_manager)
    metrics.record_persona_stats(engine.pm)

    yield

    engine = None


app = FastAPI(lifespan=lifespan)

# Adds http_requests_total / http_request_duration_seconds for every route and
# serves the whole default registry (these plus the holocron_* domain metrics)
# at GET /metrics. Must run before the app starts serving so the route exists.
Instrumentator().instrument(app).expose(app)

# No cookies or Authorization headers are used, so credentials are not enabled.
# allow_origins=["*"] with allow_credentials=True was doubly wrong: browsers
# reject that combination outright, and a wildcard is not the intent past
# localhost anyway.
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    persona: str = Field(default="VADER", max_length=64)
    #: Earlier messages, oldest first, without this one. The server stores none.
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)


@app.get("/healthz")
async def healthz():
    """Readiness, distinct from liveness.

    503 until the index is loaded, so an orchestrator does not route traffic to a
    process that would answer every question ungrounded.
    """
    if engine is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable", "index_loaded": False},
        )
    return {
        "status": "ok",
        "index_loaded": True,
        "personas": len(engine.pm.personas),
    }


@app.get("/api/personas")
async def get_personas():
    active = require_engine()
    return [
        {"id": k, "name": v["name"], "description": v["description"]}
        for k, v in active.pm.personas.items()
    ]


@app.get("/api/graph")
def get_graph():
    """The lore map: every note, and the typed links between them."""
    active = require_engine()
    return explorer_graph(active.vault) if active.vault else {"nodes": [], "edges": []}


def client_error_message(error: Exception) -> str:
    """What the browser is told when generation fails mid-stream."""
    # groq.RateLimitError, matched by name so this module does not import the
    # SDK. It means the shared Groq quota is spent, not that the app is broken.
    if type(error).__name__ == "RateLimitError":
        return "The Holocron's power is exhausted for now. Try again later."
    return str(error)


@app.post("/api/chat")
async def chat(request: ChatRequest, http_request: Request):
    active = require_engine()

    client_key = http_request.client.host if http_request.client else "unknown"
    enforce_rate_limits(client_key)
    slot = concurrency_gate.acquire()
    if slot is None:
        raise _too_many("The Holocron is answering others. Try again shortly.", 5)

    # Bounded label value; the raw request.persona is caller-controlled.
    persona_label = metrics.normalize_persona(request.persona)
    # Time-to-first-token is measured from here, not from the first generator
    # tick, so it includes retrieval and prompt assembly — the whole wait the
    # user actually experiences before text appears.
    request_start = time.perf_counter()

    try:
        # Search and the graph get the question with its "him" filled in; the
        # model gets it as asked, with the conversation beside it.
        question = resolve_follow_up(request.message, request.history, active.vault)
        docs = active.retriever.retrieve(question, character=request.persona, k=4)
        # In a thread, because a query waits on the network.
        links = await run_in_threadpool(
            try_answer, question, active.vault, active.graph
        )
        context = active.pm.format_context(
            docs,
            graph_facts=links.facts() if links else None,
            conversation=active.pm.format_conversation(
                request.history, request.message, question
            ),
        )
        system_prompt = active.pm.get_system_prompt(request.persona)
    except Exception as e:
        # This half runs before StreamingResponse, so a failure here is a real
        # HTTP 500 and the instrumentator will see it. Counted anyway to keep
        # holocron_chat_* a complete account of chat outcomes.
        metrics.CHAT_ERRORS.labels(
            persona=persona_label, phase="retrieval", error_type=type(e).__name__
        ).inc()
        metrics.CHAT_REQUESTS.labels(persona=persona_label, outcome="error").inc()
        metrics.CHAT_STREAM_DURATION.labels(
            persona=persona_label, outcome="error"
        ).observe(time.perf_counter() - request_start)
        concurrency_gate.release(slot)
        raise

    async def event_generator():
        first_token_seen = False
        completed = False
        try:
            if question != request.message:
                # Shown with the answer, so a wrong guess about "him" is visible.
                yield f"data: {json.dumps({'understood': question})}\n\n"
            if links:
                # Sent first, so the links are on screen while the answer is written.
                yield f"data: {json.dumps({'graph': {'reading': links.reading, 'edges': [vars(e) for e in links.edges]}})}\n\n"
            # llm.stream_chat is a synchronous generator, and each next() blocks
            # on the network. Iterating it directly inside an async def would
            # block the event loop for the whole response: a second caller would
            # see nothing until the first finished, and /metrics scrapes would
            # stall behind them. iterate_in_threadpool moves each next() to a
            # worker thread so only that thread waits.
            stream = iterate_in_threadpool(
                active.llm.stream_chat(system_prompt, request.message, context)
            )
            async for chunk in stream:
                if chunk:
                    if not first_token_seen:
                        first_token_seen = True
                        metrics.CHAT_TIME_TO_FIRST_TOKEN.labels(
                            persona=persona_label
                        ).observe(time.perf_counter() - request_start)
                    metrics.CHAT_STREAMED_FRAMES.labels(persona=persona_label).inc()
                    # SSE format: data: <content>\n\n
                    yield f"data: {json.dumps({'content': chunk})}\n\n"
            completed = True
            metrics.CHAT_REQUESTS.labels(persona=persona_label, outcome="success").inc()
            metrics.CHAT_STREAM_DURATION.labels(
                persona=persona_label, outcome="success"
            ).observe(time.perf_counter() - request_start)
            yield "data: [DONE]\n\n"
        except Exception as e:
            # THE ONLY PLACE A CHAT FAILURE IS OBSERVABLE.
            #
            # This except turns the exception into a 200-status SSE error frame.
            # By the time it runs the response headers are long gone, so no
            # FastAPI exception handler, no middleware, and nothing in
            # http_requests_total will ever record this as a failure — the
            # request looks like a clean 200 from the outside. A dead
            # GROQ_API_KEY or a Groq outage would show up as perfectly
            # healthy traffic. Incrementing here is what makes the failure
            # visible, so keep the counter inside this block.
            completed = True
            metrics.CHAT_ERRORS.labels(
                persona=persona_label, phase="llm_stream", error_type=type(e).__name__
            ).inc()
            metrics.CHAT_REQUESTS.labels(persona=persona_label, outcome="error").inc()
            metrics.CHAT_STREAM_DURATION.labels(
                persona=persona_label, outcome="error"
            ).observe(time.perf_counter() - request_start)
            yield f"data: {json.dumps({'error': client_error_message(e)})}\n\n"
        finally:
            concurrency_gate.release(slot)
            # Starlette throws GeneratorExit/CancelledError into the generator
            # when the client hangs up mid-stream. Neither reaches the except
            # above (GeneratorExit is a BaseException), so the request would
            # otherwise be counted nowhere at all.
            if not completed:
                metrics.CHAT_CLIENT_DISCONNECTS.labels(persona=persona_label).inc()
                metrics.CHAT_REQUESTS.labels(
                    persona=persona_label, outcome="disconnected"
                ).inc()
                metrics.CHAT_STREAM_DURATION.labels(
                    persona=persona_label, outcome="disconnected"
                ).observe(time.perf_counter() - request_start)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
