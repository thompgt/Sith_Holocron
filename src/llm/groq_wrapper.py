import os
import time
from collections.abc import Generator

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from src.observability import metrics

load_dotenv()

#: Groq retired its Llama chat models; gpt-oss-120b is the strongest chat model
#: it serves and holds a character voice well. Override with HOLOCRON_GROQ_MODEL
#: (e.g. openai/gpt-oss-20b for more headroom, or qwen/qwen3.8-27b).
DEFAULT_MODEL = "openai/gpt-oss-120b"

#: gpt-oss reasons before it answers, and those tokens count against
#: max_tokens and the quota. "low" spends ~10-20 on a short question; at the
#: default "medium" a 400-token cap can be used up before the answer starts.
#: Set HOLOCRON_REASONING_EFFORT to an empty string to send none.
DEFAULT_REASONING_EFFORT = "low"

#: Hard cap on generated tokens per answer. Groq meters tokens per minute and per
#: day, so an unbounded answer spends quota that other requests need. A Sith
#: Lord should be terse anyway.
DEFAULT_MAX_OUTPUT_TOKENS = 400

#: Seconds before an upstream call is abandoned, so a hung request cannot hold a
#: concurrency slot open.
DEFAULT_TIMEOUT_SECONDS = 30.0


class GroqChatWrapper:
    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Put it in .env (see README, 'Backend setup')."
            )
        self.model_name = model_name or os.getenv("HOLOCRON_GROQ_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens or int(
            os.getenv("HOLOCRON_MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS))
        )
        self.reasoning_effort = os.getenv(
            "HOLOCRON_REASONING_EFFORT", DEFAULT_REASONING_EFFORT
        )
        extra = {}
        # Only gpt-oss takes reasoning_effort; other models reject the field.
        if self.reasoning_effort and self.model_name.startswith("openai/gpt-oss"):
            extra["reasoning_effort"] = self.reasoning_effort
        self.llm = ChatGroq(
            model=self.model_name,
            api_key=self.api_key,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=DEFAULT_TIMEOUT_SECONDS,
            # One retry at most. The SDK backs off on 429 by default, which
            # turns a quota problem into minutes of silently held requests.
            max_retries=1,
            **extra,
        )

    def _prepare_messages(
        self,
        system_prompt: str,
        user_query: str,
        context: str
    ) -> list[BaseMessage]:
        """
        Prepares the message list for the model.
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"CONTEXT:\n{context}\n\nUSER QUERY: {user_query}")
        ]
        return messages

    def chat(
        self,
        system_prompt: str,
        user_query: str,
        context: str
    ) -> str:
        """
        Sends a synchronous chat request.
        """
        messages = self._prepare_messages(system_prompt, user_query, context)
        metrics.LLM_PROMPT_CHARACTERS.labels(
            model=self.model_name, method="chat"
        ).inc(sum(len(str(m.content)) for m in messages))

        started = time.perf_counter()
        try:
            response = self.llm.invoke(messages)
        except Exception:
            metrics.LLM_REQUESTS.labels(
                model=self.model_name, method="chat", outcome="error"
            ).inc()
            metrics.LLM_STREAM_DURATION.labels(
                model=self.model_name, outcome="error"
            ).observe(time.perf_counter() - started)
            raise

        metrics.LLM_REQUESTS.labels(
            model=self.model_name, method="chat", outcome="success"
        ).inc()
        metrics.LLM_STREAM_DURATION.labels(
            model=self.model_name, outcome="success"
        ).observe(time.perf_counter() - started)
        metrics.LLM_RESPONSE_CHARACTERS.labels(model=self.model_name).inc(
            len(response.content or "")
        )
        return response.content

    def stream_chat(
        self,
        system_prompt: str,
        user_query: str,
        context: str
    ) -> Generator[str]:
        """
        Streams the chat response.
        """
        messages = self._prepare_messages(system_prompt, user_query, context)
        metrics.LLM_PROMPT_CHARACTERS.labels(
            model=self.model_name, method="stream_chat"
        ).inc(sum(len(str(m.content)) for m in messages))

        started = time.perf_counter()
        first_chunk_seen = False
        try:
            for chunk in self.llm.stream(messages):
                if not first_chunk_seen:
                    first_chunk_seen = True
                    # Model think time only. The endpoint-level TTFT histogram
                    # additionally covers retrieval and prompt assembly; the gap
                    # between the two is where the RAG layer's cost shows up.
                    metrics.LLM_TIME_TO_FIRST_CHUNK.labels(
                        model=self.model_name
                    ).observe(time.perf_counter() - started)
                metrics.LLM_STREAM_CHUNKS.labels(model=self.model_name).inc()
                metrics.LLM_RESPONSE_CHARACTERS.labels(model=self.model_name).inc(
                    len(chunk.content or "")
                )
                yield chunk.content
        except Exception:
            # Errors here propagate to the API layer, where the SSE generator
            # swallows them into a 200-status error frame. Recording the outcome
            # at this level too means the LLM failure is attributable even when
            # the caller is the CLI, which has no HTTP metrics at all.
            metrics.LLM_REQUESTS.labels(
                model=self.model_name, method="stream_chat", outcome="error"
            ).inc()
            metrics.LLM_STREAM_DURATION.labels(
                model=self.model_name, outcome="error"
            ).observe(time.perf_counter() - started)
            raise

        metrics.LLM_REQUESTS.labels(
            model=self.model_name, method="stream_chat", outcome="success"
        ).inc()
        metrics.LLM_STREAM_DURATION.labels(
            model=self.model_name, outcome="success"
        ).observe(time.perf_counter() - started)
