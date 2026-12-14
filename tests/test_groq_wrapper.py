import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm.groq_wrapper import DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MODEL, GroqChatWrapper


@pytest.fixture
def groq_wrapper(monkeypatch):
    monkeypatch.delenv("HOLOCRON_GROQ_MODEL", raising=False)
    monkeypatch.delenv("HOLOCRON_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.delenv("HOLOCRON_REASONING_EFFORT", raising=False)
    return GroqChatWrapper(api_key="mock_key")


def test_groq_wrapper_init(groq_wrapper):
    assert groq_wrapper.model_name == DEFAULT_MODEL
    assert groq_wrapper.llm is not None


def test_output_is_capped_and_retries_are_limited(groq_wrapper):
    assert groq_wrapper.max_tokens == DEFAULT_MAX_OUTPUT_TOKENS
    assert groq_wrapper.llm.max_tokens == DEFAULT_MAX_OUTPUT_TOKENS
    assert groq_wrapper.llm.max_retries == 1


def test_gpt_oss_gets_low_reasoning_effort(groq_wrapper):
    assert groq_wrapper.llm.reasoning_effort == "low"


def test_other_models_are_not_sent_reasoning_effort(monkeypatch):
    monkeypatch.setenv("HOLOCRON_GROQ_MODEL", "qwen/qwen3.8-27b")
    wrapper = GroqChatWrapper(api_key="mock_key")
    assert wrapper.llm.reasoning_effort is None


def test_model_and_token_cap_come_from_env(monkeypatch):
    monkeypatch.setenv("HOLOCRON_GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("HOLOCRON_MAX_OUTPUT_TOKENS", "128")
    wrapper = GroqChatWrapper(api_key="mock_key")
    assert wrapper.model_name == "openai/gpt-oss-20b"
    assert wrapper.llm.max_tokens == 128


def test_missing_key_fails_loudly(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqChatWrapper()


def test_prompt_formatting(groq_wrapper):
    messages = groq_wrapper._prepare_messages("You are Vader.", "Who are you?", "Context info.")

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert "Context info." in messages[1].content
    assert "Who are you?" in messages[1].content
