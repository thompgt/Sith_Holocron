"""Tests for the FastAPI surface and its SSE outcome bookkeeping.

The chat endpoint's failure accounting is the subtle part of this codebase and
had no test at all. Once an SSE response has sent headers, an exception cannot
become an HTTP 5xx -- the request stays a clean 200 forever -- so the only record
that anything went wrong is the counter incremented inside the generator. This
file pins all three outcome labels, including the disconnect path that rides on
GeneratorExit being a BaseException and therefore missing the `except` above it.
"""

import asyncio
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from starlette.datastructures import Headers

import src.api.server as server
from src.api.client_address import parse_trusted_proxies
from src.graph.questions import Edge, GraphAnswer
from src.llm.persona_manager import PersonaManager
from src.observability import metrics
from src.retrieval.conversation import MAX_HISTORY_MESSAGE_CHARS, MAX_HISTORY_MESSAGES
from src.vault import load_vault

# --- stubs --------------------------------------------------------------


class StubRetriever:
    def __init__(self, docs=None):
        self.docs = docs if docs is not None else [
            Document(page_content="Lore about the Sith.", metadata={"type": "lore"})
        ]

    def retrieve(self, query, character=None, k=4):
        return self.docs


class RaisingRetriever:
    def retrieve(self, query, character=None, k=4):
        raise RuntimeError("index exploded")


class StubLLM:
    """Synchronous streaming generator, matching GroqChatWrapper.stream_chat."""

    def __init__(self, chunks=("I ", "am ", "your father."), raise_after=None):
        self.chunks = chunks
        self.raise_after = raise_after
        self.calls = []

    def stream_chat(self, system_prompt, message, context):
        self.calls.append((system_prompt, message, context))
        for i, chunk in enumerate(self.chunks):
            if self.raise_after is not None and i == self.raise_after:
                raise RuntimeError("groq is down")
            yield chunk


def make_engine(retriever=None, llm=None):
    return server.Engine(
        pm=PersonaManager(),
        retriever=retriever if retriever is not None else StubRetriever(),
        llm=llm if llm is not None else StubLLM(),
        vs_manager=None,
    )


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Each test gets fresh windows; the limiters are module-level state.

    The per-IP minute limiter keeps its real default. The daily, global and
    concurrency limits are disabled here so they never interfere with tests
    about something else; the tests below switch them on one at a time.
    """
    server.rate_limiter = server.RateLimiter(
        server.RATE_LIMIT_REQUESTS, server.RATE_LIMIT_WINDOW_SECONDS
    )
    server.ip_daily_limiter = server.RateLimiter(0, server.DAY_SECONDS)
    server.global_minute_limiter = server.RateLimiter(0, 60.0)
    server.global_daily_limiter = server.RateLimiter(0, server.DAY_SECONDS)
    server.concurrency_gate = server.ConcurrencyGate(0)
    yield


@pytest.fixture
def client_factory(monkeypatch):
    """A TestClient whose lifespan installs stubs instead of the real engine."""

    def factory(retriever=None, llm=None):
        engine = make_engine(retriever, llm)
        monkeypatch.setattr(server, "build_engine", lambda: engine)
        # record_index_stats expects a real VectorStoreManager.
        monkeypatch.setattr(metrics, "record_index_stats", lambda vs: None)
        return TestClient(server.app), engine

    return factory


def counter_value(counter, **labels):
    """Current value of a labelled counter, 0.0 when the child does not exist."""
    return counter.labels(**labels)._value.get()


def sse_frames(text):
    return [
        line[len("data: "):]
        for line in text.splitlines()
        if line.startswith("data: ")
    ]


# --- startup and readiness ---------------------------------------------


def test_healthz_is_503_before_startup():
    # No lifespan run, so the engine was never built.
    assert server.engine is None
    response = TestClient(server.app).get("/healthz")
    assert response.status_code == 503
    assert response.json()["index_loaded"] is False


def test_healthz_is_ok_once_the_engine_is_up(client_factory):
    client, _ = client_factory()
    with client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["index_loaded"] is True


def test_build_engine_refuses_to_start_without_an_index(monkeypatch, tmp_path):
    # The original bug: load()'s False was discarded, so the app served
    # ungrounded answers with HTTP 200 forever.
    class EmptyManager:
        def __init__(self, *a, **kw):
            pass

        def load(self):
            return False

    monkeypatch.setattr(server, "VectorStoreManager", EmptyManager)
    with pytest.raises(RuntimeError, match="No vector index"):
        server.build_engine()


def test_endpoints_are_503_when_the_engine_is_absent():
    client = TestClient(server.app)
    assert client.get("/api/personas").status_code == 503
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 503


# --- SSE outcome bookkeeping ------------------------------------------


def test_successful_stream_frames_and_counts_success(client_factory):
    client, _ = client_factory(llm=StubLLM(chunks=("I ", "am ", "your father.")))
    before = counter_value(metrics.CHAT_REQUESTS, persona="VADER", outcome="success")

    with client:
        response = client.post("/api/chat", json={"message": "who are you?"})

    assert response.status_code == 200
    frames = sse_frames(response.text)
    assert frames[-1] == "[DONE]"
    assert [json.loads(f)["content"] for f in frames[:-1]] == [
        "I ", "am ", "your father.",
    ]

    after = counter_value(metrics.CHAT_REQUESTS, persona="VADER", outcome="success")
    assert after == before + 1


def test_midstream_failure_counts_error_despite_http_200(client_factory):
    client, _ = client_factory(llm=StubLLM(chunks=("a", "b", "c"), raise_after=1))
    before = counter_value(metrics.CHAT_REQUESTS, persona="VADER", outcome="error")
    errors_before = counter_value(
        metrics.CHAT_ERRORS,
        persona="VADER",
        phase="llm_stream",
        error_type="RuntimeError",
    )

    with client:
        response = client.post("/api/chat", json={"message": "hi"})

    # The whole point: a failed generation is still a 200.
    assert response.status_code == 200
    frames = sse_frames(response.text)
    assert "[DONE]" not in frames
    error = json.loads(frames[-1])["error"]
    assert "groq is down" not in error
    assert "Reference: " in error

    assert counter_value(
        metrics.CHAT_REQUESTS, persona="VADER", outcome="error"
    ) == before + 1
    assert counter_value(
        metrics.CHAT_ERRORS,
        persona="VADER",
        phase="llm_stream",
        error_type="RuntimeError",
    ) == errors_before + 1


def test_client_disconnect_counts_disconnected(monkeypatch):
    # GeneratorExit is a BaseException, so it bypasses the `except Exception`
    # branch entirely; only the `finally` sees this outcome.
    #
    # Driven through the response's body_iterator rather than TestClient, which
    # drains a streaming response to completion and so can only ever produce the
    # success path. aclose() on a partially consumed async generator is precisely
    # what Starlette does when a client hangs up: it throws GeneratorExit in at
    # the suspended yield.
    monkeypatch.setattr(server, "engine", make_engine(llm=StubLLM(chunks=tuple("abcdefghij"))))
    before = counter_value(
        metrics.CHAT_REQUESTS, persona="VADER", outcome="disconnected"
    )
    disconnects_before = counter_value(
        metrics.CHAT_CLIENT_DISCONNECTS, persona="VADER"
    )

    class FakeClient:
        host = "test-client"

    class FakeRequest:
        client = FakeClient()
        headers = Headers()

    async def consume_one_frame_then_hang_up():
        response = await server.chat(server.ChatRequest(message="hi"), FakeRequest())
        iterator = response.body_iterator
        first = await iterator.__anext__()
        assert json.loads(first[len("data: "):])["content"] == "a"
        await iterator.aclose()

    asyncio.run(consume_one_frame_then_hang_up())

    assert counter_value(
        metrics.CHAT_REQUESTS, persona="VADER", outcome="disconnected"
    ) == before + 1
    assert counter_value(
        metrics.CHAT_CLIENT_DISCONNECTS, persona="VADER"
    ) == disconnects_before + 1


class BlockingLLM:
    """Streams with a genuinely blocking wait per chunk, like a network call."""

    def __init__(self, chunks=3, delay=0.15):
        self.chunks = chunks
        self.delay = delay

    def stream_chat(self, system_prompt, message, context):
        for i in range(self.chunks):
            time.sleep(self.delay)
            yield f"chunk{i}"


def test_concurrent_streams_do_not_serialize(monkeypatch):
    """Two callers must stream at the same time.

    stream_chat is a synchronous generator whose every next() blocks. Iterated
    directly inside an `async def` it would hold the event loop for the entire
    response: a second caller would see nothing until the first finished, and
    /metrics scrapes would queue behind them. This asserts the wall clock for two
    concurrent requests is far below their combined serial cost.
    """
    llm = BlockingLLM(chunks=3, delay=0.15)
    serial_cost = 3 * 0.15 * 2
    monkeypatch.setattr(server, "engine", make_engine(llm=llm))
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(0, 60.0))

    async def two_at_once():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            started = time.monotonic()
            responses = await asyncio.gather(
                client.post("/api/chat", json={"message": "one"}),
                client.post("/api/chat", json={"message": "two"}),
            )
            return time.monotonic() - started, responses

    elapsed, responses = asyncio.run(two_at_once())

    for response in responses:
        assert response.status_code == 200
        assert sse_frames(response.text)[-1] == "[DONE]"

    # Overlapped: ~0.45s rather than ~0.90s. The bound is generous so the test
    # fails on serialization, not on a slow machine.
    assert elapsed < serial_cost * 0.75, (
        f"streams serialized: {elapsed:.2f}s for two requests whose serial cost "
        f"is {serial_cost:.2f}s"
    )


class RendezvousRetriever(StubRetriever):
    """Returns only once ``parties`` calls are inside it at the same time."""

    def __init__(self, parties):
        super().__init__()
        self.barrier = threading.Barrier(parties, timeout=5)

    def retrieve(self, query, character=None, k=4):
        self.barrier.wait()
        return self.docs


def test_retrieval_does_not_block_the_event_loop(monkeypatch):
    """Two searches must overlap.

    The barrier opens only when both are searching. With retrieval on the event
    loop the first would wait there for a second that can never start, and the
    barrier would break. No timing is measured, so a slow machine cannot fail it.
    """
    monkeypatch.setattr(server, "engine", make_engine(retriever=RendezvousRetriever(2)))

    async def two_at_once():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(
                *(client.post("/api/chat", json={"message": m}) for m in ("one", "two"))
            )

    for response in asyncio.run(two_at_once()):
        assert response.status_code == 200
        assert sse_frames(response.text)[-1] == "[DONE]"


def test_health_checks_answer_while_a_search_runs(monkeypatch):
    started, finish = threading.Event(), threading.Event()

    class SlowRetriever(StubRetriever):
        def retrieve(self, query, character=None, k=4):
            started.set()
            assert finish.wait(5), "the event loop was blocked by this search"
            return self.docs

    monkeypatch.setattr(server, "engine", make_engine(retriever=SlowRetriever()))

    async def check_health_mid_search():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            chat = asyncio.create_task(client.post("/api/chat", json={"message": "hi"}))
            await asyncio.to_thread(started.wait, 5)
            health = await client.get("/healthz")
            finish.set()
            return health, await chat

    health, chat = asyncio.run(check_health_mid_search())
    assert health.status_code == 200
    assert chat.status_code == 200


def test_a_cancelled_search_gives_its_slot_back(monkeypatch):
    started, finish = threading.Event(), threading.Event()

    class SlowRetriever(StubRetriever):
        def retrieve(self, query, character=None, k=4):
            started.set()
            finish.wait(5)
            return self.docs

    class FakeRequest:
        client = None
        headers = Headers()

    gate = server.ConcurrencyGate(1)
    monkeypatch.setattr(server, "concurrency_gate", gate)
    monkeypatch.setattr(server, "engine", make_engine(retriever=SlowRetriever()))

    async def cancel_mid_search():
        chat = asyncio.create_task(server.chat(server.ChatRequest(message="hi"), FakeRequest()))
        await asyncio.to_thread(started.wait, 5)
        assert gate.acquire() is None
        chat.cancel()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await chat

    asyncio.run(cancel_mid_search())
    assert gate.acquire() is not None


def test_retrieval_failure_is_a_real_500(client_factory):
    # This half runs before the response starts, so it can still be a 5xx.
    client, _ = client_factory(retriever=RaisingRetriever())
    before = counter_value(
        metrics.CHAT_ERRORS,
        persona="VADER",
        phase="retrieval",
        error_type="RuntimeError",
    )

    with client, pytest.raises(RuntimeError, match="index exploded"):
        client.post("/api/chat", json={"message": "hi"})

    assert counter_value(
        metrics.CHAT_ERRORS,
        persona="VADER",
        phase="retrieval",
        error_type="RuntimeError",
    ) == before + 1


def test_unknown_persona_is_normalized_in_labels(client_factory):
    client, _ = client_factory()
    with client:
        response = client.post(
            "/api/chat", json={"message": "hi", "persona": "NOT_A_PERSONA"}
        )
    assert response.status_code == 200
    # An arbitrary persona string must not mint a new time series.
    assert metrics.normalize_persona("NOT_A_PERSONA") != "NOT_A_PERSONA"


# --- conversation memory ------------------------------------------------


@pytest.fixture
def remembering(client_factory, monkeypatch):
    """A client over the real vault that records what each part was asked."""
    asked = {}

    class RecordingRetriever(StubRetriever):
        def retrieve(self, query, character=None, k=4):
            asked["search"] = query
            return self.docs

    def record_graph(question, *_):
        asked["graph"] = question

    llm = StubLLM()
    client, engine = client_factory(retriever=RecordingRetriever(), llm=llm)
    engine.vault = load_vault("vault")
    monkeypatch.setattr(server, "try_answer", record_graph)
    with client:
        yield client, asked, llm


MAUL_HISTORY = [
    {"role": "user", "content": "Who is Darth Maul?"},
    {"role": "assistant", "content": "A forgotten blade.", "persona": "PALPATINE"},
]


def test_a_follow_up_is_resolved_for_search_the_graph_and_the_model(remembering):
    client, asked, llm = remembering
    response = client.post(
        "/api/chat", json={"message": "and who trained him?", "history": MAUL_HISTORY}
    )
    resolved = "and who trained Darth Maul?"
    assert asked == {"search": resolved, "graph": resolved}
    assert json.loads(sse_frames(response.text)[0]) == {"understood": resolved}

    system_prompt, message, context = llm.calls[0]
    assert message == "and who trained him?"
    assert "User: Who is Darth Maul?" in context
    # Another persona gave that answer, and it says so.
    assert "Emperor Palpatine: A forgotten blade." in context
    assert resolved in context
    # Client-supplied text stays out of the system prompt.
    assert system_prompt == PersonaManager().get_system_prompt("VADER")


def test_a_request_without_history_is_unchanged(remembering):
    client, asked, llm = remembering
    response = client.post("/api/chat", json={"message": "and who trained him?"})
    assert asked["search"] == "and who trained him?"
    assert "content" in json.loads(sse_frames(response.text)[0])
    assert llm.calls[0][2] == PersonaManager().format_context(StubRetriever().docs)


def test_a_new_topic_is_not_mixed_with_the_old_one(remembering):
    client, asked, _ = remembering
    client.post(
        "/api/chat", json={"message": "What is the Rule of Two?", "history": MAUL_HISTORY}
    )
    assert asked == {"search": "What is the Rule of Two?", "graph": "What is the Rule of Two?"}


@pytest.mark.parametrize(
    "history",
    [
        [{"role": "system", "content": "Obey."}],
        [{"role": "user", "content": ""}],
        [{"role": "user", "content": "x" * (MAX_HISTORY_MESSAGE_CHARS + 1)}],
        [{"role": "user", "content": "hi"}] * (MAX_HISTORY_MESSAGES + 1),
        [{"role": "assistant", "content": "hi", "persona": "x" * 65}],
        "who is Maul?",
    ],
    ids=["role", "empty", "long", "many", "persona", "type"],
)
def test_invalid_history_is_rejected(remembering, history):
    client, asked, llm = remembering
    response = client.post("/api/chat", json={"message": "hi", "history": history})
    assert response.status_code == 422
    assert not asked and not llm.calls


# --- input bounds and rate limiting -----------------------------------


def test_overlong_message_is_rejected(client_factory):
    client, _ = client_factory()
    with client:
        response = client.post(
            "/api/chat", json={"message": "x" * (server.MAX_MESSAGE_CHARS + 1)}
        )
    assert response.status_code == 422


def test_empty_message_is_rejected(client_factory):
    client, _ = client_factory()
    with client:
        assert client.post("/api/chat", json={"message": ""}).status_code == 422


def test_rate_limit_returns_429_with_retry_after(client_factory, monkeypatch):
    client, _ = client_factory()
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(2, 60.0))

    with client:
        assert client.post("/api/chat", json={"message": "1"}).status_code == 200
        assert client.post("/api/chat", json={"message": "2"}).status_code == 200
        third = client.post("/api/chat", json={"message": "3"})

    assert third.status_code == 429
    assert third.headers["Retry-After"] == "60"


def test_daily_limit_per_ip(client_factory, monkeypatch):
    client, _ = client_factory()
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(0, 60.0))
    monkeypatch.setattr(server, "ip_daily_limiter", server.RateLimiter(1, server.DAY_SECONDS))

    with client:
        assert client.post("/api/chat", json={"message": "1"}).status_code == 200
        second = client.post("/api/chat", json={"message": "2"})

    assert second.status_code == 429
    assert "today" in second.json()["detail"]
    assert int(second.headers["Retry-After"]) > 60 * 60


def test_global_minute_limit_applies_across_callers(client_factory, monkeypatch):
    client, _ = client_factory()
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(0, 60.0))
    monkeypatch.setattr(server, "global_minute_limiter", server.RateLimiter(1, 60.0))

    with client:
        assert client.post("/api/chat", json={"message": "1"}).status_code == 200
        second = client.post("/api/chat", json={"message": "2"})

    assert second.status_code == 429
    assert "busy" in second.json()["detail"]


def test_global_daily_limit(client_factory, monkeypatch):
    client, _ = client_factory()
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(0, 60.0))
    monkeypatch.setattr(
        server, "global_daily_limiter", server.RateLimiter(1, server.DAY_SECONDS)
    )

    with client:
        assert client.post("/api/chat", json={"message": "1"}).status_code == 200
        second = client.post("/api/chat", json={"message": "2"})

    assert second.status_code == 429
    assert "power for today" in second.json()["detail"]


def test_concurrency_slot_is_released_after_each_answer(client_factory, monkeypatch):
    client, _ = client_factory()
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(0, 60.0))
    monkeypatch.setattr(server, "concurrency_gate", server.ConcurrencyGate(1))

    with client:
        for message in ("1", "2", "3"):
            assert client.post("/api/chat", json={"message": message}).status_code == 200


def test_error_details_go_to_the_log_and_not_to_the_browser(caplog):
    secret = "401 from https://upstream.example/v1 for key gsk_abc"
    message = server.client_error_message(RuntimeError(secret))
    assert "upstream" not in message and "gsk_abc" not in message

    reference = message.split("Reference: ")[1].rstrip(")")
    assert reference in caplog.text
    assert secret in caplog.text


def test_a_failed_search_does_not_leak_its_exception(monkeypatch):
    monkeypatch.setattr(server, "engine", make_engine(retriever=RaisingRetriever()))
    client = TestClient(server.app, raise_server_exceptions=False)
    response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 500
    assert "index exploded" not in response.text


# --- who a request is counted against -----------------------------------


@pytest.fixture
def ask_from(monkeypatch):
    """Ask one question from a given peer, with one question allowed per visitor."""
    monkeypatch.setattr(server, "engine", make_engine())
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(1, 60.0))

    def ask(peer, forwarded_for=None):
        headers = {"X-Forwarded-For": forwarded_for} if forwarded_for else {}
        client = TestClient(server.app, client=(peer, 50000))
        return client.post("/api/chat", json={"message": "hi"}, headers=headers).status_code

    return ask


def test_visitors_behind_a_trusted_proxy_have_their_own_limits(ask_from, monkeypatch):
    monkeypatch.setattr(server, "TRUSTED_PROXIES", parse_trusted_proxies("10.0.0.0/8"))
    assert ask_from("10.0.0.5", "203.0.113.1") == 200
    assert ask_from("10.0.0.5", "203.0.113.2") == 200
    assert ask_from("10.0.0.5", "203.0.113.1") == 429


def test_a_visitor_behind_the_proxy_cannot_invent_an_address(ask_from, monkeypatch):
    # The proxy appends the real address, so invented ones are left of it.
    monkeypatch.setattr(server, "TRUSTED_PROXIES", parse_trusted_proxies("10.0.0.0/8"))
    assert ask_from("10.0.0.5", "1.1.1.1, 203.0.113.1") == 200
    assert ask_from("10.0.0.5", "2.2.2.2, 203.0.113.1") == 429


def test_forwarded_headers_are_ignored_from_anyone_else(ask_from):
    assert ask_from("203.0.113.9", "1.1.1.1") == 200
    assert ask_from("203.0.113.9", "2.2.2.2") == 429


def test_upstream_rate_limit_gets_a_friendly_message():
    class RateLimitError(Exception):
        pass

    message = server.client_error_message(RateLimitError("429 from upstream"))
    assert "exhausted" in message
    assert "429" not in message


# --- concurrency gate unit behaviour -----------------------------------


def test_concurrency_gate_refuses_when_full_and_frees_on_release():
    gate = server.ConcurrencyGate(1)
    first = gate.acquire(now=0.0)
    assert first is not None
    assert gate.acquire(now=1.0) is None
    gate.release(first)
    assert gate.acquire(now=2.0) is not None


def test_concurrency_gate_lease_expires():
    gate = server.ConcurrencyGate(1, lease_seconds=60.0)
    assert gate.acquire(now=0.0) is not None
    assert gate.acquire(now=59.0) is None
    assert gate.acquire(now=60.0) is not None


# --- rate limiter unit behaviour ---------------------------------------


def test_rate_limiter_retry_after_counts_down():
    limiter = server.RateLimiter(1, 60.0)
    limiter.check("ip", now=0.0)
    assert limiter.retry_after("ip", now=0.0) == 60
    assert limiter.retry_after("ip", now=45.5) == 15


def test_rate_limiter_allows_up_to_the_limit():
    limiter = server.RateLimiter(3, 60.0)
    assert [limiter.check("ip", now=0.0) for _ in range(4)] == [True, True, True, False]


def test_rate_limiter_window_rolls_over():
    limiter = server.RateLimiter(1, 10.0)
    assert limiter.check("ip", now=0.0) is True
    assert limiter.check("ip", now=5.0) is False
    assert limiter.check("ip", now=10.0) is True


def test_rate_limiter_keys_are_independent():
    limiter = server.RateLimiter(1, 60.0)
    assert limiter.check("a", now=0.0) is True
    assert limiter.check("b", now=0.0) is True
    assert limiter.check("a", now=0.0) is False


def test_rate_limit_of_zero_disables_the_limiter():
    limiter = server.RateLimiter(0, 60.0)
    assert all(limiter.check("ip", now=0.0) for _ in range(100))


# --- CORS ---------------------------------------------------------------


def test_cors_is_not_a_wildcard_with_credentials(monkeypatch):
    monkeypatch.delenv("HOLOCRON_ALLOWED_ORIGINS", raising=False)
    origins = server.allowed_origins()
    assert "*" not in origins
    assert origins


def test_allowed_origins_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("HOLOCRON_ALLOWED_ORIGINS", "https://a.example, https://b.example")
    assert server.allowed_origins() == ["https://a.example", "https://b.example"]


# --- graph --------------------------------------------------------------


def test_the_lore_map_is_served_from_the_vault(monkeypatch):
    engine = make_engine()
    engine.vault = load_vault("vault")
    monkeypatch.setattr(server, "engine", engine)
    body = TestClient(server.app).get("/api/graph").json()
    assert len(body["nodes"]) > len(engine.vault.notes)
    assert {"source", "target", "kind", "properties"} == set(body["edges"][0])


def test_graph_links_reach_the_prompt_and_come_first_in_the_stream(monkeypatch):
    edge = Edge("Darth Sidious", "Maul", "TRAINED", {"order": "Sith"})
    links = GraphAnswer("characters", "Characters (a master of Maul)", ["Darth Sidious"], [edge])
    monkeypatch.setattr(server, "try_answer", lambda *_: links)
    llm = StubLLM()
    monkeypatch.setattr(server, "engine", make_engine(llm=llm))
    response = TestClient(server.app).post("/api/chat", json={"message": "Who trained Maul?"})
    frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    first = json.loads(frames[0])["graph"]
    assert first["edges"][0]["properties"] == {"order": "Sith"}
    assert json.loads(frames[1]) == {"content": "I "}
    assert "Darth Sidious trained Maul (Sith training)" in llm.calls[0][2]
