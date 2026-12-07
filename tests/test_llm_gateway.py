"""Offline gateway contracts: fake providers, mocked SDK and no live credentials."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from review_agent.config import Settings, load_config
from review_agent.llm import (
    LLMGateway,
    LLMProviderFactory,
    LLMRequest,
    LLMRequestError,
    LLMResponse,
    ProviderError,
    ToolCall,
    Usage,
    create_llm_gateway,
    estimate_tokens,
)
from review_agent.llm import types as llm_types
from review_agent.llm.adapters.openai_compat import OpenAICompatAdapter

MESSAGES = [{"role": "user", "content": "review this"}]
RESERVATION = estimate_tokens({"messages": MESSAGES, "tools": []}) + 100


def test_token_estimate_uses_cached_tokenizer_and_accepts_special_token_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tiktoken
    from tiktoken import registry

    observed: list[Any] = []

    class Encoding:
        def encode(self, text: str, *, disallowed_special: tuple[()]) -> list[int]:
            assert disallowed_special == ()
            return [1, 2, 3]

    def get_encoding(name: str) -> Encoding:
        observed.append(name)
        return Encoding()

    llm_types._encoding.cache_clear()
    monkeypatch.setattr(registry, "ENCODINGS", {"cl100k_base": Encoding()})
    monkeypatch.setattr(tiktoken, "get_encoding", get_encoding)
    try:
        assert estimate_tokens({"code": "<|endoftext|>"}) == 131
        assert estimate_tokens("another input") == 131
        assert observed == ["cl100k_base"]
    finally:
        llm_types._encoding.cache_clear()


def test_tokenizer_cold_cache_falls_back_without_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tiktoken
    from tiktoken import registry

    llm_types._encoding.cache_clear()
    monkeypatch.setattr(registry, "ENCODINGS", {})
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "missing-cache"))
    monkeypatch.setattr(
        tiktoken, "get_encoding", lambda name: pytest.fail("cold cache must not download")
    )
    value = {"code": "变量 = 123\n"}
    try:
        assert (
            estimate_tokens(value)
            == len(json.dumps(value, ensure_ascii=False).encode("utf-8")) // 3 + 128
        )
    finally:
        llm_types._encoding.cache_clear()


def test_tokenizer_load_failure_is_cached_and_uses_byte_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tiktoken
    from tiktoken import registry

    calls: list[str] = []

    def unavailable(name: str) -> None:
        calls.append(name)
        raise OSError("offline")

    llm_types._encoding.cache_clear()
    monkeypatch.setattr(registry, "ENCODINGS", {"cl100k_base": object()})
    monkeypatch.setattr(tiktoken, "get_encoding", unavailable)
    try:
        assert estimate_tokens("abc") == len(b'"abc"') // 3 + 128
        assert estimate_tokens("abc") == 129 and calls == ["cl100k_base"]
    finally:
        llm_types._encoding.cache_clear()


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.upper().startswith(("REVIEW_AGENT_", "LLM_")) or key.upper() == "GITHUB_TOKEN":
            monkeypatch.delenv(key)


class FakeProvider:
    def __init__(self, *results: LLMResponse | BaseException) -> None:
        self.results = list(results)
        self.requests: list[LLMRequest] = []
        self.close_count = 0

    async def invoke(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        value = self.results.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    async def aclose(self) -> None:
        self.close_count += 1


async def no_sleep(delay: float) -> None:
    return None


def gateway(provider: FakeProvider, **settings: Any) -> LLMGateway:
    return LLMGateway(Settings(llm_model="default", **settings), provider=provider, sleep=no_sleep)


async def test_registered_provider_creates_working_gateway() -> None:
    provider = FakeProvider(LLMResponse(content="ok", input_tokens=12, output_tokens=3))
    factory = LLMProviderFactory()
    factory.register("fake", lambda settings: provider)
    client = create_llm_gateway(Settings(llm_model="test", llm_provider="fake"), factory=factory)
    result = await client.complete(MESSAGES, [], max_output_tokens=100)
    assert result.content == "ok" and provider.requests[0].model == "test"
    await client.aclose()
    await client.aclose()
    assert provider.close_count == 1


def test_factory_rejects_unknown_duplicate_and_blank_names() -> None:
    factory = LLMProviderFactory()
    with pytest.raises(ValueError, match="Unknown LLM provider: absent"):
        factory.create(Settings(llm_provider="absent"))
    with pytest.raises(ValueError, match="already registered"):
        factory.register("openai_compat", lambda settings: FakeProvider())
    with pytest.raises(ValueError, match="blank"):
        factory.register(" ", lambda settings: FakeProvider())
    # Registration belongs to the factory instance, not a process-global mutable registry.
    factory.register("fake", lambda settings: FakeProvider())
    with pytest.raises(ValueError, match="Unknown"):
        LLMProviderFactory().create(Settings(llm_provider="fake"))


async def test_routing_and_usage_accumulate_without_mutating_provider_results() -> None:
    raw = LLMResponse(input_tokens=10, output_tokens=5)
    provider = FakeProvider(raw, raw, raw)
    client = gateway(provider)
    for model in [None, "override", None]:
        await client.complete(MESSAGES, [], max_output_tokens=100, model=model)
    assert [request.model for request in provider.requests] == ["default", "override", "default"]
    assert client.usage == Usage(input_tokens=30, output_tokens=15, llm_calls=3)
    assert raw.attempts == 1 and raw.input_tokens == 10


async def test_retry_backoff_and_failed_attempts_are_charged() -> None:
    provider = FakeProvider(
        ProviderError("temporary", transient=True),
        ProviderError("temporary", transient=True),
        LLMResponse(input_tokens=10, output_tokens=5),
    )
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    client = LLMGateway(Settings(llm_model="test"), provider=provider, sleep=sleep)
    response = await client.complete(MESSAGES, [], max_output_tokens=100)
    assert delays == [1, 2] and response.attempts == 3 and response.estimated_usage
    assert response.input_tokens + response.output_tokens == 2 * RESERVATION + 15
    assert client.usage == Usage(response.input_tokens, response.output_tokens, 3)


@pytest.mark.parametrize("transient,count", [(False, 1), (True, 3)])
async def test_failure_limits_and_sanitization(transient: bool, count: int) -> None:
    provider = FakeProvider(*[ProviderError("secret", transient=transient) for _ in range(3)])
    client = gateway(provider)
    with pytest.raises(LLMRequestError) as error:
        await client.complete(MESSAGES, [], max_output_tokens=100)
    assert error.value.attempts == count and len(provider.requests) == count
    assert error.value.input_tokens + error.value.output_tokens == count * RESERVATION
    assert "secret" not in str(error.value)


async def test_budget_preflight_and_retry_budget_protection() -> None:
    provider = FakeProvider(ProviderError("timeout", transient=True), LLMResponse())
    client = gateway(provider, max_tokens_budget=RESERVATION - 1)
    with pytest.raises(LLMRequestError) as error:
        await client.complete(MESSAGES, [], max_output_tokens=100)
    assert not provider.requests and error.value.attempts == 0 and client.usage == Usage()
    client = gateway(provider, max_tokens_budget=RESERVATION)
    with pytest.raises(LLMRequestError) as error:
        await client.complete(MESSAGES, [], max_output_tokens=100)
    assert len(provider.requests) == 1 and error.value.attempts == 1
    assert client.usage.input_tokens + client.usage.output_tokens == RESERVATION


async def test_missing_usage_is_estimated_in_gateway() -> None:
    provider = FakeProvider(LLMResponse())
    client = gateway(provider)
    response = await client.complete(MESSAGES, [], max_output_tokens=100)
    assert (
        response.estimated_usage and response.input_tokens + response.output_tokens == RESERVATION
    )
    assert client.usage.llm_calls == 1


async def test_validation_and_calls_after_close_do_not_invoke_provider() -> None:
    provider = FakeProvider()
    client = gateway(provider)
    with pytest.raises(ValueError, match="positive"):
        await client.complete(MESSAGES, [], max_output_tokens=0)
    with pytest.raises(ValueError, match="blank"):
        await client.complete(MESSAGES, [], max_output_tokens=100, model=" ")
    await client.aclose()
    with pytest.raises(LLMRequestError) as error:
        await client.complete(MESSAGES, [], max_output_tokens=100)
    assert error.value.attempts == 0 and not provider.requests


async def test_cancelled_requests_still_consume_reservation() -> None:
    provider = FakeProvider(asyncio.CancelledError())
    client = gateway(provider)
    with pytest.raises(asyncio.CancelledError):
        await client.complete(MESSAGES, [], max_output_tokens=100)
    assert client.usage.input_tokens + client.usage.output_tokens == RESERVATION


def sdk_returning(*values: Any) -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    queued = list(values)

    async def create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        value = queued.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


async def test_adapter_translation_and_response_mapping() -> None:
    call = ToolCall("task_done", '{"summary":"done"}', "call_1")
    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="reviewed",
                    tool_calls=[
                        SimpleNamespace(
                            id=call.id,
                            function=SimpleNamespace(name=call.name, arguments=call.arguments),
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=7),
    )
    sdk, calls = sdk_returning(raw)
    adapter = OpenAICompatAdapter(Settings(), sdk=sdk)
    request = LLMRequest(MESSAGES, [{"type": "function"}], "chosen", 123)
    response = await adapter.invoke(request)
    assert calls == [
        {"messages": MESSAGES, "tools": request.tools, "model": "chosen", "max_tokens": 123}
    ]
    assert response == LLMResponse(
        content="reviewed", tool_calls=[call], input_tokens=20, output_tokens=7
    )
    assert response.to_message()["tool_calls"] == [call.to_message()]
    # Caller-owned SDK has no close method; adapter must leave it alone.
    await adapter.aclose()


@pytest.mark.parametrize(
    "status,transient",
    [(400, False), (401, False), (403, False), (429, True), (500, True), (503, True)],
)
async def test_adapter_status_classification_is_single_attempt(
    status: int, transient: bool
) -> None:
    raw = httpx.Response(status, request=httpx.Request("POST", "https://offline.invalid"))
    error = APIStatusError("secret", response=raw, body={"secret": "hidden"})
    sdk, calls = sdk_returning(error)
    with pytest.raises(ProviderError) as failure:
        await OpenAICompatAdapter(Settings(), sdk=sdk).invoke(LLMRequest(MESSAGES, [], "test", 10))
    assert failure.value.transient is transient and len(calls) == 1
    assert "secret" not in str(failure.value)


@pytest.mark.parametrize(
    "error,transient",
    [
        (TimeoutError("secret"), True),
        (APIConnectionError(request=httpx.Request("POST", "https://offline.invalid")), True),
        (RuntimeError("secret"), False),
    ],
)
async def test_adapter_connection_and_other_errors(error: Exception, transient: bool) -> None:
    sdk, calls = sdk_returning(error)
    with pytest.raises(ProviderError) as failure:
        await OpenAICompatAdapter(Settings(), sdk=sdk).invoke(LLMRequest(MESSAGES, [], "test", 10))
    assert failure.value.transient is transient and len(calls) == 1
    assert "secret" not in str(failure.value)


@pytest.mark.parametrize("raw", [SimpleNamespace(choices=[]), SimpleNamespace(choices=[None])])
async def test_invalid_sdk_responses_are_nontransient(raw: Any) -> None:
    sdk, _ = sdk_returning(raw)
    with pytest.raises(ProviderError) as failure:
        await OpenAICompatAdapter(Settings(), sdk=sdk).invoke(LLMRequest(MESSAGES, [], "test", 10))
    assert not failure.value.transient


def test_provider_defaults_and_env_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_config(env_file=None).llm_provider == "openai_compat"
    Path(".env").write_text(
        "LLM_MODEL=old-model\nLLM_API_KEY=fake\n", encoding="utf-8", errors="replace"
    )
    assert load_config().llm_provider == "openai_compat"
    monkeypatch.setenv("LLM_PROVIDER", "custom")
    assert load_config().llm_provider == "custom"


async def test_required_choice_falls_back_once_and_accounts_both_calls() -> None:
    error = APIStatusError(
        "secret-key",
        response=httpx.Response(400, request=httpx.Request("POST", "https://offline.invalid")),
        body={"error": {"param": "tool_choice", "message": "required is not supported"}},
    )
    raw = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    sdk, calls = sdk_returning(error, raw)
    provider = OpenAICompatAdapter(Settings(), sdk=sdk)
    client = LLMGateway(Settings(llm_model="fake"), provider=provider, sleep=no_sleep)
    response = await client.complete(
        MESSAGES, [{"type": "function"}], max_output_tokens=100, tool_choice="required"
    )
    assert calls[0]["tool_choice"] == "required" and "tool_choice" not in calls[1]
    assert response.attempts == 2 and response.estimated_usage
    assert client.usage.llm_calls == 2
    assert (
        client.usage.input_tokens + client.usage.output_tokens
        == response.input_tokens + response.output_tokens
    )


async def test_fallback_keeps_budget_guard_and_cannot_repeat() -> None:
    unsupported = ProviderError("secret", transient=False, category="tool_choice_unsupported")
    provider = FakeProvider(unsupported, unsupported)
    client = gateway(provider)
    with pytest.raises(LLMRequestError) as failure:
        await client.complete(MESSAGES, [], max_output_tokens=100, tool_choice="required")
    assert len(provider.requests) == 2
    assert [r.tool_choice for r in provider.requests] == ["required", None]
    assert failure.value.category == "tool_choice_unsupported"
    assert "secret" not in str(failure.value)
    provider = FakeProvider(unsupported, LLMResponse())
    client = gateway(provider, max_tokens_budget=RESERVATION)
    with pytest.raises(LLMRequestError) as failure:
        await client.complete(MESSAGES, [], max_output_tokens=100, tool_choice="required")
    assert failure.value.category == "budget_exceeded" and len(provider.requests) == 1


@pytest.mark.parametrize(
    "status,category",
    [(400, "api_error"), (401, "api_error"), (429, "rate_limit"), (503, "api_error")],
)
async def test_status_categories_do_not_leak_or_downgrade_unrelated_errors(
    status: int, category: str
) -> None:
    error = APIStatusError(
        "secret",
        response=httpx.Response(status, request=httpx.Request("POST", "https://offline.invalid")),
        body={"message": "secret"},
    )
    sdk, calls = sdk_returning(error)
    with pytest.raises(ProviderError) as failure:
        await OpenAICompatAdapter(Settings(), sdk=sdk).invoke(
            LLMRequest(MESSAGES, [], "fake", 10, tool_choice="required")
        )
    assert failure.value.category == category and len(calls) == 1
    assert "secret" not in str(failure.value)


@pytest.mark.parametrize(
    "error,category",
    [
        (TimeoutError("private"), "timeout"),
        (APITimeoutError(request=httpx.Request("POST", "https://offline.invalid")), "timeout"),
        (
            APIConnectionError(request=httpx.Request("POST", "https://offline.invalid")),
            "connection_error",
        ),
    ],
)
async def test_transport_error_categories(error: Exception, category: str) -> None:
    sdk, _ = sdk_returning(error)
    with pytest.raises(ProviderError) as failure:
        await OpenAICompatAdapter(Settings(), sdk=sdk).invoke(LLMRequest(MESSAGES, [], "fake", 10))
    assert failure.value.category == category


async def test_gateway_closed_and_budget_errors_have_safe_categories() -> None:
    client = gateway(FakeProvider())
    await client.aclose()
    with pytest.raises(LLMRequestError) as failure:
        await client.complete(MESSAGES, [], max_output_tokens=10)
    assert failure.value.category == "gateway_closed"
    assert ProviderError("private", transient=False, category="private-key").category == "api_error"



@pytest.mark.parametrize("attribute,extra,expected", [
    ("attribute value", {"reasoning_content":"extra value"}, "attribute value"),
    (None, {"reasoning_content":"extra value"}, "extra value"),
    ("", {"reasoning_content":"extra value"}, "extra value"),
    (None, None, None),
    (None, [], None),
    (17, {"reasoning_content":17}, None),
])
async def test_adapter_preserves_optional_reasoning_content(attribute: Any, extra: Any, expected: str | None) -> None:
    message = SimpleNamespace(content=None, tool_calls=[], model_extra=extra)
    if attribute is not None:
        message.reasoning_content = attribute
    raw = SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
    sdk, _ = sdk_returning(raw)
    response = await OpenAICompatAdapter(Settings(),sdk=sdk).invoke(LLMRequest(MESSAGES,[],"test",100))
    assert response.reasoning_content == expected
    if expected:
        assert response.to_message()["reasoning_content"] == expected
    else:
        assert "reasoning_content" not in response.to_message()


@pytest.mark.parametrize("reasoning", [None, ""])
def test_nonreasoning_messages_are_exactly_backward_compatible(reasoning: str | None) -> None:
    assert LLMResponse(reasoning_content=reasoning).to_message() == {"role":"assistant","content":None}
    call = ToolCall("task_done", '{"summary":"done"}', "call_fixed")
    assert LLMResponse(content="reviewed",tool_calls=[call],reasoning_content=reasoning).to_message() == {
        "role":"assistant", "content":"reviewed", "tool_calls":[call.to_message()]
    }


async def test_reasoning_roundtrip_reaches_next_sdk_request() -> None:
    reasoning = "offline reasoning continuation marker"
    first = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None,tool_calls=[],model_extra={"reasoning_content":reasoning}))],usage=None)
    second = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="done",tool_calls=[]))],usage=None)
    sdk, calls = sdk_returning(first,second)
    adapter = OpenAICompatAdapter(Settings(),sdk=sdk)
    response = await adapter.invoke(LLMRequest(MESSAGES,[],"test",100))
    next_messages = [*MESSAGES,response.to_message(),{"role":"user","content":"continue"}]
    await adapter.invoke(LLMRequest(next_messages,[],"test",100))
    assert calls[1]["messages"][len(MESSAGES)]["reasoning_content"] == reasoning


def test_tool_call_message_omits_empty_content_field() -> None:
    call = ToolCall("file_read", '{"path":"a.py"}', "call_1")
    plain = LLMResponse(tool_calls=[call]).to_message()
    assert plain == {"role": "assistant", "tool_calls": [call.to_message()]}
    assert "content" not in plain

    with_reasoning = LLMResponse(tool_calls=[call], reasoning_content="check caller").to_message()
    assert with_reasoning == {
        "role": "assistant",
        "reasoning_content": "check caller",
        "tool_calls": [call.to_message()],
    }
    assert "content" not in with_reasoning


async def test_gateway_budget_preflight_excludes_replay_reasoning_content() -> None:
    from review_agent.llm import estimate_request_tokens

    call = ToolCall("file_read", '{"path":"a.py"}', "call_1")
    heavy_reasoning = "step " * 4000
    messages = [
        *MESSAGES,
        LLMResponse(tool_calls=[call], reasoning_content=heavy_reasoning).to_message(),
        {"role": "tool", "tool_call_id": call.id, "content": "def ok(): pass"},
    ]
    visible_estimate = estimate_request_tokens(messages, [])
    full_estimate = estimate_tokens({"messages": messages, "tools": []})
    assert full_estimate > visible_estimate + 2000

    # Budget fits visible prompt + output, but NOT full_estimate with replay reasoning.
    budget = visible_estimate + 300
    assert budget < full_estimate
    provider = FakeProvider(LLMResponse(content="ok", input_tokens=100, output_tokens=20))
    client = gateway(provider, max_tokens_budget=budget)
    result = await client.complete(messages, [], max_output_tokens=200)
    assert result.content == "ok"
    assert provider.requests[0].messages[len(MESSAGES)]["reasoning_content"] == heavy_reasoning
