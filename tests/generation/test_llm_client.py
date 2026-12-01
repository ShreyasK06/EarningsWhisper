import pytest

import src.generation.llm_client as llm_client_mod


class _FakeModels:
    def __init__(self, side_effects):
        self._side_effects = list(side_effects)
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        effect = self._side_effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class _FakeGenaiClient:
    def __init__(self, side_effects):
        self.models = _FakeModels(side_effects)


class _FakeCandidate:
    def __init__(self, finish_reason):
        self.finish_reason = finish_reason


class _FakeResponse:
    def __init__(self, text, finish_reason=None):
        self.text = text
        self.candidates = [_FakeCandidate(finish_reason)] if finish_reason else []


def _make_client(monkeypatch, side_effects):
    client = llm_client_mod.GeminiClient.__new__(llm_client_mod.GeminiClient)
    client.client = _FakeGenaiClient(side_effects)
    client.model_name = "fake-model"
    monkeypatch.setattr(llm_client_mod.time, "sleep", lambda seconds: None)
    return client


def test_text_call_retries_on_server_error_then_succeeds(monkeypatch):
    from google.genai import errors

    server_error = errors.ServerError(503, {"error": {"message": "overloaded"}})
    client = _make_client(monkeypatch, [server_error, _FakeResponse("ok")])

    result = client.text_call("system", "user")

    assert result == "ok"
    assert client.client.models.calls == 2


def test_text_call_raises_after_exhausting_retries(monkeypatch):
    from google.genai import errors

    server_error = errors.ServerError(503, {"error": {"message": "overloaded"}})
    effects = [server_error] * (llm_client_mod.MAX_RETRIES + 1)
    client = _make_client(monkeypatch, effects)

    with pytest.raises(errors.ServerError):
        client.text_call("system", "user")

    assert client.client.models.calls == llm_client_mod.MAX_RETRIES + 1


def test_text_call_does_not_retry_client_error(monkeypatch):
    from google.genai import errors

    client_error = errors.ClientError(400, {"error": {"message": "bad request"}})
    client = _make_client(monkeypatch, [client_error, _FakeResponse("unreachable")])

    with pytest.raises(errors.ClientError):
        client.text_call("system", "user")

    assert client.client.models.calls == 1


def test_text_call_retries_on_timeout_then_succeeds(monkeypatch):
    import httpx

    timeout = httpx.ConnectTimeout("timed out")
    client = _make_client(monkeypatch, [timeout, _FakeResponse("ok")])

    result = client.text_call("system", "user")

    assert result == "ok"
    assert client.client.models.calls == 2


def _rate_limit_error(retry_delay="1s"):
    from google.genai import errors

    return errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": f"quota exceeded, retry in {retry_delay}",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay,
                    }
                ],
            }
        },
    )


def test_text_call_retries_on_rate_limit_with_retry_delay_then_succeeds(monkeypatch):
    client = _make_client(monkeypatch, [_rate_limit_error("1s"), _FakeResponse("ok")])

    result = client.text_call("system", "user")

    assert result == "ok"
    assert client.client.models.calls == 2


def test_text_call_stops_after_max_rate_limit_retries(monkeypatch):
    from google.genai import errors

    effects = [_rate_limit_error("1s")] * (llm_client_mod.MAX_RATE_LIMIT_RETRIES + 1)
    client = _make_client(monkeypatch, effects)

    with pytest.raises(errors.ClientError):
        client.text_call("system", "user")

    assert client.client.models.calls == llm_client_mod.MAX_RATE_LIMIT_RETRIES + 1


def test_text_call_does_not_retry_hard_quota_exhaustion_without_retry_delay(monkeypatch):
    from google.genai import errors

    hard_quota_error = errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "daily quota exceeded",
                "details": [],
            }
        },
    )
    client = _make_client(monkeypatch, [hard_quota_error, _FakeResponse("unreachable")])

    with pytest.raises(errors.ClientError):
        client.text_call("system", "user")

    assert client.client.models.calls == 1


def test_text_call_raises_blocked_response_error_when_text_is_none(monkeypatch):
    client = _make_client(monkeypatch, [_FakeResponse(None, finish_reason="SAFETY")])

    with pytest.raises(llm_client_mod.BlockedResponseError, match="SAFETY"):
        client.text_call("system", "user")


def test_structured_call_raises_blocked_response_error_when_text_is_none(monkeypatch):
    client = _make_client(monkeypatch, [_FakeResponse(None, finish_reason="MAX_TOKENS")])

    with pytest.raises(llm_client_mod.BlockedResponseError, match="MAX_TOKENS"):
        client.structured_call("system", "user", {"type": "object", "properties": {}})


def test_structured_call_returns_parsed_json_when_text_present(monkeypatch):
    client = _make_client(monkeypatch, [_FakeResponse('{"foo": "bar"}')])

    result = client.structured_call("system", "user", {"type": "object", "properties": {}})

    assert result == {"foo": "bar"}


def test_flatten_schema_inlines_nested_refs():
    import src.generation.schema as schema_mod

    schema = schema_mod.Signal.model_json_schema()
    assert "$defs" in schema  # sanity: the input actually has nested refs to flatten

    flat = llm_client_mod.flatten_schema(schema)

    assert "$defs" not in flat
    flat_str = str(flat)
    assert "$ref" not in flat_str
    # the nested SupportingClaim model's own fields must have been inlined,
    # not just stripped -- confirm its properties survived the flattening
    claims_schema = flat["properties"]["supporting_claims"]["items"]
    assert "properties" in claims_schema
    assert "chunk_id" in claims_schema["properties"]


# --- ClaudeClient ---


class _FakeBlock:
    def __init__(self, type, **fields):
        self.type = type
        for key, value in fields.items():
            setattr(self, key, value)


class _FakeUsage:
    def __init__(self, input_tokens=1000, output_tokens=500):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _FakeMessage:
    def __init__(self, content, stop_reason="end_turn", usage=None):
        self.content = content
        self.stop_reason = stop_reason
        self.usage = usage or _FakeUsage()


class _NoBudget:
    def check(self):
        pass

    def record(self, model, input_tokens, output_tokens):
        return 0.0


class _FakeMessages:
    def __init__(self, side_effects):
        self._side_effects = list(side_effects)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        effect = self._side_effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class _FakeAnthropicClient:
    def __init__(self, side_effects):
        self.messages = _FakeMessages(side_effects)


def _make_claude_client(monkeypatch, side_effects, budget=None):
    client = llm_client_mod.ClaudeClient.__new__(llm_client_mod.ClaudeClient)
    client.client = _FakeAnthropicClient(side_effects)
    client.model_name = "fake-claude"
    client.effort = "low"
    client.budget = budget or _NoBudget()
    monkeypatch.setattr(llm_client_mod.time, "sleep", lambda seconds: None)
    return client


def test_claude_structured_call_returns_forced_tool_input(monkeypatch):
    message = _FakeMessage(
        [_FakeBlock("text", text="thinking"), _FakeBlock("tool_use", input={"foo": "bar"})]
    )
    client = _make_claude_client(monkeypatch, [message])
    schema = {"type": "object", "properties": {"foo": {"type": "string"}}}

    result = client.structured_call("system", "user", schema)

    assert result == {"foo": "bar"}
    call = client.client.messages.calls[0]
    assert call["model"] == "fake-claude"
    assert call["system"].startswith("system")
    assert len(call["tools"]) == 1
    assert call["tools"][0]["input_schema"] == schema
    # forced tool_choice 400s on Sonnet 5.5 / Opus 5.5, so it must stay "auto"
    assert call["tool_choice"] == {"type": "auto"}
    assert call["tools"][0]["name"] in call["system"]
    assert call["output_config"] == {"effort": "low"}


def test_claude_budget_records_spend_and_blocks_at_cap(monkeypatch, tmp_path):
    from src.generation.budget import BudgetExceeded, BudgetGuard

    # haiku: 1000 in + 500 out = (1000*0.10 + 500*0.50)/1e6 = $0.00035 per call
    guard = BudgetGuard(tmp_path / "budget.json", cap_usd=0.0005)
    msgs = [_FakeMessage([_FakeBlock("text", text="ok")]) for _ in range(3)]
    client = _make_claude_client(monkeypatch, msgs, budget=guard)
    client.model_name = "claude-haiku-5-5"

    assert client.text_call("s", "u") == "ok"          # spent 0.00035 < cap
    assert client.text_call("s", "u") == "ok"          # check passes (0.00035 < 0.0005), spent 0.0007
    with pytest.raises(BudgetExceeded):
        client.text_call("s", "u")                     # 0.0007 >= cap: blocked before sending
    assert len(client.client.messages.calls) == 2
    assert guard.spent() == pytest.approx(0.0007)


def test_budget_unknown_model_priced_at_most_expensive_rate():
    from src.generation.budget import cost_usd

    assert cost_usd("mystery-model", 1_000_000, 0) == 4.00
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)


def test_get_client_claude_model_override(monkeypatch):
    seen = {}

    def fake_init(self, model=None, **kwargs):
        seen["model"] = model

    monkeypatch.setattr(llm_client_mod.ClaudeClient, "__init__", fake_init)
    llm_client_mod.get_client("claude:claude-sonnet-5-5")
    assert seen["model"] == "claude-sonnet-5-5"


def test_claude_structured_call_raises_when_no_tool_use_block(monkeypatch):
    client = _make_claude_client(
        monkeypatch, [_FakeMessage([_FakeBlock("text", text="hi")], stop_reason="max_tokens")]
    )

    with pytest.raises(llm_client_mod.BlockedResponseError, match="max_tokens"):
        client.structured_call("system", "user", {"type": "object", "properties": {}})


def test_claude_text_call_joins_text_blocks(monkeypatch):
    message = _FakeMessage(
        [
            _FakeBlock("text", text="hello "),
            _FakeBlock("tool_use", input={}),
            _FakeBlock("text", text="world"),
        ]
    )
    client = _make_claude_client(monkeypatch, [message])

    assert client.text_call("system", "user") == "hello world"


def test_claude_retries_on_transient_error_then_succeeds(monkeypatch):
    import anthropic
    import httpx

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    transient = anthropic.APIConnectionError(request=request)
    client = _make_claude_client(
        monkeypatch, [transient, _FakeMessage([_FakeBlock("text", text="ok")])]
    )

    assert client.text_call("system", "user") == "ok"
    assert len(client.client.messages.calls) == 2


def test_claude_raises_after_exhausting_retries(monkeypatch):
    import anthropic
    import httpx

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    effects = [anthropic.APITimeoutError(request=request)] * (llm_client_mod.MAX_RETRIES + 1)
    client = _make_claude_client(monkeypatch, effects)

    with pytest.raises(anthropic.APITimeoutError):
        client.text_call("system", "user")

    assert len(client.client.messages.calls) == llm_client_mod.MAX_RETRIES + 1


def test_claude_does_not_retry_other_errors(monkeypatch):
    client = _make_claude_client(monkeypatch, [ValueError("bad"), _FakeMessage([])])

    with pytest.raises(ValueError):
        client.text_call("system", "user")

    assert len(client.client.messages.calls) == 1


# --- get_client / config ---


def test_get_client_claude_returns_claude_client(monkeypatch):
    monkeypatch.setattr(llm_client_mod.ClaudeClient, "__init__", lambda self, *a, **k: None)

    assert isinstance(llm_client_mod.get_client("claude"), llm_client_mod.ClaudeClient)


def test_get_client_unknown_backend_raises_value_error():
    with pytest.raises(ValueError, match="unknown LLM_BACKEND: nope"):
        llm_client_mod.get_client("nope")


def test_agent_backends_only_includes_set_nonempty_vars():
    import config

    env = {
        "AGENT_BULL_BACKEND": "claude",
        "AGENT_BEAR_BACKEND": "",
        "AGENT_ARBITER_BACKEND": " gemini ",
        "UNRELATED": "x",
    }

    assert config._agent_backends(env) == {"bull": "claude", "arbiter": "gemini"}
    assert config._agent_backends({}) == {}
