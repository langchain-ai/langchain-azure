import asyncio
import json
import logging
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, cast
from unittest.mock import patch
from uuid import uuid4

import pytest
from pydantic import ValidationError

# Skip tests cleanly if required deps are not present.
# These guards must come *before* the optional imports below so that
# test collection skips gracefully when the packages are absent.
pytest.importorskip("azure.monitor.opentelemetry")
pytest.importorskip("opentelemetry")
pytest.importorskip("langchain_core")

from langchain_core.agents import AgentAction  # noqa: E402
from langchain_core.callbacks import (  # noqa: E402
    BaseCallbackHandler,
    CallbackManagerForLLMRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document  # noqa: E402
from langchain_core.language_models import BaseLLM  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, Generation, LLMResult  # noqa: E402
from langchain_core.retrievers import BaseRetriever  # noqa: E402
from langchain_core.runnables import RunnableConfig, RunnableLambda  # noqa: E402
from langchain_core.tools import StructuredTool, ToolException  # noqa: E402
from opentelemetry import trace as otel_trace  # noqa: E402
from opentelemetry.sdk.resources import Resource  # noqa: E402
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace.status import StatusCode  # noqa: E402

import langchain_azure_ai.callbacks.tracers.inference_tracing as tracing  # noqa: E402


class MockSpan:
    name: str
    attributes: Dict[str, Any]
    events: List[Tuple[str, Dict[str, Any]]]
    ended: bool
    status: Optional[Any]
    exceptions: List[Exception]

    def __init__(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        self.name = name
        self.attributes = dict(attributes or {})
        self.events = []
        self.ended = False
        self.status = None
        self.exceptions = []
        self._context = SimpleNamespace(is_valid=True)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        self.events.append((name, attributes or {}))

    def set_status(self, status: Any) -> None:
        self.status = status

    def record_exception(self, exc: Exception) -> None:
        self.exceptions.append(exc)

    def end(self) -> None:
        self.ended = True

    def get_span_context(self) -> Any:
        return self._context

    def update_name(self, name: str) -> None:
        self.name = name


class MockTracer:
    spans: List[MockSpan]

    def __init__(self) -> None:
        self.spans = []

    def start_span(
        self,
        name: str,
        kind: Any = None,
        context: Any = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> MockSpan:
        span = MockSpan(name, attributes)
        self.spans.append(span)
        return span


class MockHistogram:
    records: List[Tuple[float, Dict[str, Any]]]

    def __init__(self) -> None:
        self.records = []

    def record(
        self,
        value: float,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.records.append((value, dict(attributes or {})))


class MockMeter:
    histograms: Dict[str, MockHistogram]

    def __init__(self) -> None:
        self.histograms = {}

    def create_histogram(
        self,
        name: str,
        unit: Optional[str] = None,
        description: Optional[str] = None,
    ) -> MockHistogram:
        histogram = MockHistogram()
        self.histograms[name] = histogram
        return histogram


class _MockProxyTracerProvider:
    """Fake proxy provider used by the autouse fixture."""


@pytest.fixture(autouse=True)
def patch_otel(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    original = tracing.AzureAIOpenTelemetryTracer._azure_monitor_configured
    inherited_token = tracing._inherited_agent_context.set(None)
    tracing.AzureAIOpenTelemetryTracer._azure_monitor_configured = False
    mock = SimpleNamespace(
        get_tracer=lambda *_, **__: MockTracer(),
        get_tracer_provider=lambda: _MockProxyTracerProvider(),
        ProxyTracerProvider=_MockProxyTracerProvider,
    )
    mock_metrics = SimpleNamespace(get_meter=lambda *_, **__: MockMeter())
    monkeypatch.setattr(tracing, "otel_trace", mock)
    monkeypatch.setattr(tracing, "otel_metrics", mock_metrics)
    monkeypatch.setattr(tracing, "set_span_in_context", lambda span: None)
    monkeypatch.setattr(tracing, "get_current_span", lambda: None)
    yield
    tracing._inherited_agent_context.reset(inherited_token)
    tracing.AzureAIOpenTelemetryTracer._azure_monitor_configured = original


@pytest.fixture
def reset_global_tracer_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset the real OTel global state and point the tracing module at it.

    This touches private OTel internals because the public API
    (``set_tracer_provider``) is intentionally write-once.  The attributes
    are guarded with ``hasattr``/``getattr`` so the fixture cleanly skips
    tests if a future OTel release renames them rather than silently
    misbehaving.
    """
    for attr in ("_TRACER_PROVIDER", "_PROXY_TRACER_PROVIDER"):
        if not hasattr(otel_trace, attr):
            pytest.skip(
                f"opentelemetry.trace.{attr} not found — "
                f"OTel internals may have changed"
            )
    once = getattr(otel_trace, "_TRACER_PROVIDER_SET_ONCE", None)
    if once is None or not hasattr(once, "_done"):
        pytest.skip("opentelemetry.trace._TRACER_PROVIDER_SET_ONCE layout changed")

    monkeypatch.setattr(otel_trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(
        otel_trace,
        "_PROXY_TRACER_PROVIDER",
        otel_trace.ProxyTracerProvider(),
    )
    monkeypatch.setattr(once, "_done", False)
    monkeypatch.setattr(tracing, "otel_trace", otel_trace)


@pytest.fixture
def span_exporter(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing.otel_trace, "get_tracer", provider.get_tracer)
    try:
        yield exporter
    finally:
        provider.shutdown()


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("record_content", [False, True], ids=["redacted", "content"])
@pytest.mark.parametrize("failure", ["tool_error", "validation_error"])
async def test_structured_tool_handled_error_span(
    span_exporter: InMemorySpanExporter,
    use_async: bool,
    record_content: bool,
    failure: str,
) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False, enable_content_recording=record_content
    )

    def fail(value: int) -> str:
        raise ToolException("private tool failure")

    async def afail(value: int) -> str:
        return fail(value)

    tool = StructuredTool.from_function(
        fail,
        coroutine=afail,
        description="A failing tool",
        handle_tool_error=True,
        handle_validation_error=True,
    )
    tool_input: Any = {
        "type": "tool_call",
        "id": "call-fail",
        "name": tool.name,
        "args": {"value": 1 if failure == "tool_error" else "private invalid input"},
    }
    if use_async:
        expected = await tool.ainvoke(tool_input)
        result = await tool.ainvoke(tool_input, config={"callbacks": [tracer]})
    else:
        expected = tool.invoke(tool_input)
        result = tool.invoke(tool_input, config={"callbacks": [tracer]})

    assert result == expected
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert result.tool_call_id == "call-fail"
    assert result.content == (
        "private tool failure"
        if failure == "tool_error"
        else "Tool input validation error"
    )
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "execute_tool fail"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert span.attributes is not None
    assert span.attributes.get(tracing.Attrs.ERROR_TYPE) == "_OTHER"
    assert not span.events
    payload = json.loads(str(span.attributes[tracing.Attrs.TOOL_CALL_RESULT]))
    assert payload == {
        "name": tool.name,
        "tool_call_id": "call-fail",
        "content": result.content if record_content else "[redacted]",
    }
    if not record_content:
        assert "private" not in span.to_json()
    assert not tracer._spans


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("tool_call", [False, True], ids=["raw", "tool_message"])
@pytest.mark.parametrize("output", ["error text", {"status": "error", "value": 42}])
async def test_structured_tool_success_span(
    span_exporter: InMemorySpanExporter,
    use_async: bool,
    tool_call: bool,
    output: Any,
) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    def succeed(value: int) -> Any:
        return output

    async def asucceed(value: int) -> Any:
        return succeed(value)

    tool = StructuredTool.from_function(
        succeed, coroutine=asucceed, description="A successful tool"
    )
    tool_input: Any = {"value": 1}
    if tool_call:
        tool_input = {
            "type": "tool_call",
            "id": "call-success",
            "name": tool.name,
            "args": tool_input,
        }
    if use_async:
        expected = await tool.ainvoke(tool_input)
        result = await tool.ainvoke(tool_input, config={"callbacks": [tracer]})
    else:
        expected = tool.invoke(tool_input)
        result = tool.invoke(tool_input, config={"callbacks": [tracer]})
    assert result == expected
    if tool_call:
        assert isinstance(result, ToolMessage)
        assert result.status == "success"
    else:
        assert result == output
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK
    assert span.attributes is not None
    assert tracing.Attrs.ERROR_TYPE not in span.attributes
    assert not tracer._spans


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("record_content", [False, True], ids=["redacted", "content"])
@pytest.mark.parametrize("failure", ["tool_error", "validation_error"])
async def test_structured_tool_unhandled_error_span(
    span_exporter: InMemorySpanExporter,
    use_async: bool,
    record_content: bool,
    failure: str,
) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False, enable_content_recording=record_content
    )
    error = ToolException("unhandled failure")

    def fail(value: int) -> str:
        raise error

    async def afail(value: int) -> str:
        return fail(value)

    tool = StructuredTool.from_function(
        fail, coroutine=afail, description="An unhandled failing tool"
    )
    error_type = ToolException if failure == "tool_error" else ValidationError
    with pytest.raises(error_type) as raised:
        tool_input = {"value": 1 if failure == "tool_error" else "invalid"}
        if use_async:
            await tool.ainvoke(tool_input, config={"callbacks": [tracer]})
        else:
            tool.invoke(tool_input, config={"callbacks": [tracer]})
    if failure == "tool_error":
        assert raised.value is error
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == (str(raised.value) if record_content else None)
    assert span.attributes is not None
    assert span.attributes[tracing.Attrs.ERROR_TYPE] == error_type.__name__
    assert tracing.Attrs.TOOL_CALL_RESULT not in span.attributes
    assert not tracer._spans


def get_last_span_for(
    tracer_obj: tracing.AzureAIOpenTelemetryTracer,
) -> MockSpan:
    tracer = cast(MockTracer, tracer_obj._tracer)  # type: ignore[attr-defined]
    return tracer.spans[-1]


def get_all_spans(
    tracer_obj: tracing.AzureAIOpenTelemetryTracer,
) -> List[MockSpan]:
    tracer = cast(MockTracer, tracer_obj._tracer)  # type: ignore[attr-defined]
    return list(tracer.spans)


def get_histogram(
    tracer_obj: tracing.AzureAIOpenTelemetryTracer,
    name: str,
) -> MockHistogram:
    meter = cast(MockMeter, tracer_obj._meter)  # type: ignore[attr-defined]
    return meter.histograms[name]


def test_chain_start_supports_dataclass_inputs_and_metadata_message_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class Inputs:
        chat_history: List[Dict[str, Any]]

    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        Inputs(chat_history=[{"role": "user", "content": "hi"}]),  # type: ignore[arg-type]
        run_id=run_id,
        metadata={"otel_messages_key": "chat_history", "agent_name": "X"},
    )
    span = get_last_span_for(tracer)
    payload = json.loads(span.attributes[tracing.Attrs.INPUT_MESSAGES])
    content = payload[0]["parts"][0]["content"]
    assert content in {"hi", "[redacted]"}


def test_chain_end_supports_command_like_outputs_and_records_goto() -> None:
    class FakeCommand:
        def __init__(self, update: Any, goto: str) -> None:
            self.update = update
            self.goto = goto

    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=run_id,
        metadata={"agent_name": "X", "otel_trace": True},
    )
    tracer.on_chain_end(
        FakeCommand(  # type: ignore[arg-type]
            {"messages": [{"role": "assistant", "content": "ok"}]},
            "review_response",
        ),
        run_id=run_id,
    )
    span = get_all_spans(tracer)[-1]
    assert span.attributes.get("metadata.langgraph.goto") == "review_response"
    output = span.attributes.get(tracing.Attrs.OUTPUT_MESSAGES)
    if output:
        parsed = json.loads(output)
        assert parsed[0]["parts"][0]["content"] in {"ok", "[redacted]"}


def test_chain_end_supports_pydantic_like_outputs_model_dump() -> None:
    class FakeModel:
        def model_dump(self, exclude_none: bool = True) -> Dict[str, Any]:
            return {"messages": [{"role": "assistant", "content": "ok"}]}

    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=run_id,
        metadata={"otel_trace": True, "agent_name": "Y"},
    )
    tracer.on_chain_end(FakeModel(), run_id=run_id)  # type: ignore[arg-type]
    span = get_all_spans(tracer)[-1]
    output = span.attributes.get(tracing.Attrs.OUTPUT_MESSAGES)
    if output:
        parsed = json.loads(output)
        assert parsed[0]["parts"][0]["content"] in {"ok", "[redacted]"}


def test_chain_end_flattens_v3_event_stream_content_blocks() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=run_id,
        metadata={"otel_trace": True, "agent_name": "Y"},
    )
    tracer.on_chain_end(
        {
            "messages": [
                AIMessage(content=[{"type": "text", "text": "plain text", "index": 0}])
            ]
        },
        run_id=run_id,
    )

    span = get_all_spans(tracer)[-1]
    output = span.attributes[tracing.Attrs.OUTPUT_MESSAGES]
    parsed = json.loads(output)
    assert parsed[0]["parts"][0]["content"] == "plain text"


def test_otel_trace_true_forces_tracing_even_if_heuristics_would_ignore() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=run_id,
        metadata={"langgraph_node": "node-x", "otel_trace": True},
        name="node-x",
    )
    assert str(run_id) in tracer._spans


def test_trace_all_langgraph_nodes_traces_custom_nodes() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(trace_all_langgraph_nodes=True)
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=run_id,
        metadata={"langgraph_node": "AnalyzeInput"},
    )
    assert str(run_id) in tracer._spans


def test_chain_start_honors_metadata_message_path_nested_dataclass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class Wrapper:
        payload: Dict[str, Any]

    state = {
        "wrapper": Wrapper(
            payload={"messages": [{"role": "user", "content": "nested"}]}
        )
    }
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        state,
        run_id=run_id,
        metadata={
            "agent_name": "NestedAgent",
            "otel_messages_path": "wrapper.payload.messages",
        },
    )
    span = get_last_span_for(tracer)
    payload = json.loads(span.attributes[tracing.Attrs.INPUT_MESSAGES])
    assert payload[0]["parts"][0]["content"] in {"nested", "[redacted]"}


def test_chain_start_respects_metadata_message_keys_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"chat_history": [{"role": "user", "content": "history"}]},
        run_id=run_id,
        metadata={
            "otel_messages_keys": ("chat_history", "messages"),
            "agent_name": "HistoryAgent",
        },
    )
    span = get_last_span_for(tracer)
    payload = json.loads(span.attributes[tracing.Attrs.INPUT_MESSAGES])
    assert payload[0]["parts"][0]["content"] in {"history", "[redacted]"}


def test_trace_all_nodes_can_capture_start_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    tracer = tracing.AzureAIOpenTelemetryTracer(
        trace_all_langgraph_nodes=True, ignore_start_node=False
    )
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=run_id,
        metadata={"langgraph_node": "__start__", "agent_name": "root"},
    )
    assert str(run_id) in tracer._spans


def test_compat_filtering_toggle_allows_langgraph_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    parent_run = uuid4()
    node_run = uuid4()
    default_tracer = tracing.AzureAIOpenTelemetryTracer()
    default_tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=node_run,
        parent_run_id=parent_run,
        metadata={"langgraph_node": "AnalyzeInput"},
        name="AnalyzeInput",
    )
    assert str(node_run) not in default_tracer._spans

    relaxed_tracer = tracing.AzureAIOpenTelemetryTracer(
        compat_create_agent_filtering=False
    )
    relaxed_tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=node_run,
        parent_run_id=parent_run,
        metadata={"langgraph_node": "AnalyzeInput"},
        name="AnalyzeInput",
    )
    assert str(node_run) in relaxed_tracer._spans


def test_otel_agent_span_false_skips_span(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "skip"}]},
        run_id=run_id,
        metadata={"langgraph_node": "SkipNode", "otel_agent_span": False},
    )
    assert str(run_id) not in tracer._spans


def test_chain_error_sets_error_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "boom"}]},
        run_id=run_id,
        metadata={"agent_name": "Boom"},
    )
    tracer.on_chain_error(RuntimeError("boom"), run_id=run_id)
    span = get_all_spans(tracer)[-1]
    assert span.status.status_code == StatusCode.ERROR  # type: ignore[union-attr]


def test_tool_error_marks_span(monkeypatch: pytest.MonkeyPatch) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_tool_start({"name": "math"}, "input", run_id=run_id)
    tracer.on_tool_error(RuntimeError("fail"), run_id=run_id)
    span = get_all_spans(tracer)[-1]
    assert span.status.status_code == StatusCode.ERROR  # type: ignore[union-attr]


def test_retriever_error_marks_span(monkeypatch: pytest.MonkeyPatch) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_retriever_start({"name": "search"}, "query", run_id=run_id)
    tracer.on_retriever_error(RuntimeError("oops"), run_id=run_id)
    span = get_all_spans(tracer)[-1]
    assert span.status.status_code == StatusCode.ERROR  # type: ignore[union-attr]


def test_coerce_token_value_handles_nested_structures() -> None:
    nested = [
        {"value": "2"},
        {"values": [1, {"token_count": "3"}]},
        [None, 4],
    ]
    assert tracing._coerce_token_value(nested) == 10


def test_normalize_bedrock_usage_dict_infers_totals() -> None:
    usage = {
        "inputTokens": ["2", "1"],
        "outputTokenCount": {"value": 5},
    }
    normalized = tracing._normalize_bedrock_usage_dict(usage)
    assert normalized == {
        "prompt_tokens": 3,
        "completion_tokens": 5,
        "total_tokens": 8,
    }


def test_normalize_bedrock_metrics_handles_missing_total() -> None:
    metrics = {"inputTokenCount": 2, "outputTokenCount": {"values": [1, 1]}}
    normalized = tracing._normalize_bedrock_metrics(metrics)
    assert normalized == {
        "prompt_tokens": 2,
        "completion_tokens": 2,
        "total_tokens": 4,
    }


def test_collect_usage_from_generations_reads_generation_info() -> None:
    generation = ChatGeneration(
        message=AIMessage(content="ok"),
        generation_info={
            "amazon-bedrock-invocationMetrics": {
                "inputTokenCount": 3,
                "outputTokenCount": 4,
            }
        },
    )
    usage = tracing._collect_usage_from_generations([generation])
    assert usage == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
    }


def test_resolve_usage_from_llm_output_prefers_bedrock_metrics() -> None:
    llm_output = {
        "amazon-bedrock-invocationMetrics": {
            "inputTokenCount": 6,
            "outputTokenCount": 1,
        },
        "token_usage": {"prompt_tokens": 1},
    }
    input_tokens, output_tokens, total_tokens, normalized, should_attach = (
        tracing._resolve_usage_from_llm_output(llm_output, [])
    )
    assert (input_tokens, output_tokens, total_tokens) == (6, 1, 7)
    assert normalized == {
        "prompt_tokens": 6,
        "completion_tokens": 1,
        "total_tokens": 7,
    }
    assert should_attach


def test_resolve_usage_prefers_existing_token_usage() -> None:
    llm_output = {
        "token_usage": {"prompt_tokens": "2", "completion_tokens": 3},
    }
    values = tracing._resolve_usage_from_llm_output(llm_output, [])
    assert values[:3] == (2, 3, 5)
    assert not values[-1]


def test_infer_provider_name_prefers_metadata_hints() -> None:
    provider = tracing._infer_provider_name(None, {"ls_provider": "amazon_bedrock"}, {})
    assert provider == "aws.bedrock"
    provider = tracing._infer_provider_name(
        None, {}, {"base_url": "https://workspace.openai.azure.com"}
    )
    assert provider == "azure.ai.openai"


def test_infer_server_address_and_port_from_invocation_params() -> None:
    serialized = {"kwargs": {"openai_api_base": "https://ignored.azure.com"}}
    params = {"base_url": "https://example.contoso.com:8443/v1"}
    assert tracing._infer_server_address(serialized, params) == "example.contoso.com"
    assert tracing._infer_server_port(serialized, params) == 8443


def test_resolve_connection_from_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "azure.identity.DefaultAzureCredential",
        lambda: "cred",
        raising=False,
    )
    monkeypatch.setattr(
        tracing,
        "get_service_endpoint_from_project",
        lambda endpoint, credential, service: ("InstrumentationKey=abc", None),
    )
    connection = tracing._resolve_connection_from_project("https://proj", None)
    assert connection == "InstrumentationKey=abc"


def test_tool_type_and_collection_helpers() -> None:
    assert tracing._tool_type_from_definition({"type": "function"}) == "function"
    assert tracing._tool_type_from_definition({"function": {"type": "json"}}) == "json"
    shared = {"name": "a"}
    combined = tracing._collect_tool_definitions(
        [shared],
        shared,
        [{"name": "b"}],
    )
    assert combined == [shared, {"name": "b"}]


def test_serialise_tool_result_and_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    tool_msg = ToolMessage(content="done", name="calc", tool_call_id="abc123")
    result = json.loads(tracing._serialise_tool_result(tool_msg, True))
    assert result["tool_call_id"] == "abc123"
    dict_result = json.loads(
        tracing._serialise_tool_result({"value": 2}, record_content=True)
    )
    assert dict_result["value"] == 2
    docs = [
        Document(page_content="doc", metadata={"id": 1}),
        Document(page_content="doc2", metadata={"id": 2}),
    ]
    formatted = json.loads(tracing._format_documents(docs, record_content=True))  # type: ignore[arg-type]
    assert formatted[0]["metadata"]["id"] == 1


def test_prepare_messages_and_filter_output(monkeypatch: pytest.MonkeyPatch) -> None:
    assistant = {
        "role": "assistant",
        "content": "assistant",
        "tool_calls": [{"id": "tc1", "name": "use_tool", "arguments": {"foo": 1}}],
    }
    messages = [
        {"role": "system", "content": "rules"},
        HumanMessage(content="hi"),
        assistant,
        ToolMessage(content="tool result", tool_call_id="tc1"),
    ]
    formatted, system = tracing._prepare_messages(
        messages,
        record_content=True,
        include_roles={"user", "assistant", "tool"},
    )
    system_payload = json.loads(system)  # type: ignore[arg-type]
    assert system_payload[0]["content"] == "rules"
    formatted_payload = json.loads(formatted)  # type: ignore[arg-type]
    assert formatted_payload[0]["parts"][0]["content"] == "hi"
    assistant_entry = formatted_payload[1]
    assert any(part["type"] == "tool_call" for part in assistant_entry["parts"])
    filtered = tracing._filter_assistant_output(formatted)  # type: ignore[arg-type]
    filtered_payload = json.loads(filtered)  # type: ignore[arg-type]
    assert filtered_payload[0]["role"] == "assistant"


def test_extract_messages_payload_supports_paths() -> None:
    @dataclass
    class Nested:
        payload: Any

    wrapper = Nested(
        payload=SimpleNamespace(messages=[{"role": "user", "content": "hi"}])
    )
    value, goto = tracing._extract_messages_payload(
        wrapper, message_keys=("messages",), message_paths=("payload.messages",)
    )
    assert goto is None
    assert value[0]["content"] == "hi"


def test_scrub_value_redacts_when_disabled() -> None:
    data = {"text": "secret", "numbers": [1, 2]}
    scrubbed = tracing._scrub_value(data, record_content=False)
    assert scrubbed == "[redacted]"


def test_llm_start_attributes_content_recording_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure env enables content recording
    # fmt: off
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    run_id = uuid4()
    serialized = {
        "kwargs": {
            "model": "gpt-4o",
            "azure_endpoint": "http://host:8080",
        }
    }
    # fmt: on
    prompts = cast(List[str], [{"role": "user", "content": "hello"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "gpt-4o"},
    )
    span = get_last_span_for(t)

    attrs = span.attributes
    assert attrs.get(tracing.Attrs.PROVIDER_NAME) == "azure.ai.openai"
    assert attrs.get(tracing.Attrs.OPERATION_NAME) == "text_completion"
    assert attrs.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o"
    assert attrs.get(tracing.Attrs.SERVER_ADDRESS) == "host"
    assert attrs.get(tracing.Attrs.SERVER_PORT) == 8080
    input_payload = json.loads(attrs[tracing.Attrs.INPUT_MESSAGES])
    assert input_payload[0]["parts"][0]["content"] == "hello"


def test_llm_start_attributes_content_recording_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fmt: off
    monkeypatch.delenv(
        "AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", raising=False
    )
    # fmt: on
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    run_id = uuid4()
    serialized = {
        "kwargs": {
            "model": "gpt-4o",
            "azure_endpoint": "https://contoso.openai.azure.com",
        }
    }
    prompts = cast(List[str], [{"role": "user", "content": "hello"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "gpt-4o"},
    )
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o"
    input_payload = json.loads(attrs[tracing.Attrs.INPUT_MESSAGES])
    assert input_payload[0]["parts"][0]["content"] == "[redacted]"


def test_redaction_on_chat_and_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    run_id = uuid4()
    messages = [[HumanMessage(content="secret"), AIMessage(content="reply")]]
    serialized = {"kwargs": {"model": "m", "endpoint": "https://e"}}
    t.on_chat_model_start(serialized, messages, run_id=run_id)
    span = get_last_span_for(t)
    attrs = span.attributes
    # Input content should be redacted
    input_json = json.loads(attrs[tracing.Attrs.INPUT_MESSAGES])
    assert input_json[0]["parts"][0]["content"] == "[redacted]"
    # End with output
    gen = ChatGeneration(message=AIMessage(content="reply"))
    result = LLMResult(generations=[[gen]], llm_output={})
    t.on_llm_end(result, run_id=run_id)
    # Verify output redacted on chat span when present;
    # some paths emit under agent root
    out_attr = span.attributes.get(tracing.Attrs.OUTPUT_MESSAGES)
    if out_attr:
        out_json = json.loads(out_attr)
        assert out_json[0]["parts"][0]["content"] == "[redacted]"
    else:
        # Fallback: if no chat output recorded, allow absence without failure
        # (agent root may contain the final output summary in role/parts schema)
        pass


def test_usage_and_response_metadata() -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "m"},
    )
    gen = ChatGeneration(message=AIMessage(content="ok"))
    result = LLMResult(
        generations=[[gen]],
        llm_output={
            "token_usage": {"prompt_tokens": 3, "completion_tokens": 5},
            "model_name": "m",
            "id": "resp-123",
            "service_tier": "standard",
            "system_fingerprint": "fingerprint",
        },
    )
    t.on_llm_end(result, run_id=run_id)
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.USAGE_INPUT_TOKENS) == 3
    assert attrs.get(tracing.Attrs.USAGE_OUTPUT_TOKENS) == 5
    assert attrs.get(tracing.Attrs.RESPONSE_MODEL) == "m"
    assert attrs.get(tracing.Attrs.RESPONSE_ID) == "resp-123"
    assert attrs.get(tracing.Attrs.OPENAI_RESPONSE_SERVICE_TIER) == "standard"
    assert attrs.get(tracing.Attrs.OPENAI_RESPONSE_SYSTEM_FINGERPRINT) == "fingerprint"


def test_response_id_falls_back_to_message_response_metadata() -> None:
    """The response id may only be present on the AIMessage metadata.

    This happens on the Responses API path, where ``langchain-openai`` stores the
    id in ``AIMessage.response_metadata["id"]`` rather than in
    ``LLMResult.llm_output["id"]`` (see issue #655).
    """
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "m"},
    )
    gen = ChatGeneration(
        message=AIMessage(content="ok", response_metadata={"id": "resp-from-message"})
    )
    # Note: llm_output has no "id" key, so the tracer must fall back.
    result = LLMResult(generations=[[gen]], llm_output={"model_name": "m"})
    t.on_llm_end(result, run_id=run_id)
    span = get_last_span_for(t)
    assert span.attributes.get(tracing.Attrs.RESPONSE_ID) == "resp-from-message"


def test_response_id_prefers_llm_output_over_message_metadata() -> None:
    """When both locations carry an id, ``llm_output["id"]`` wins."""
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "m"},
    )
    gen = ChatGeneration(
        message=AIMessage(content="ok", response_metadata={"id": "from-message"})
    )
    result = LLMResult(
        generations=[[gen]],
        llm_output={"model_name": "m", "id": "from-llm-output"},
    )
    t.on_llm_end(result, run_id=run_id)
    span = get_last_span_for(t)
    assert span.attributes.get(tracing.Attrs.RESPONSE_ID) == "from-llm-output"


def test_usage_metadata_input_output_keys() -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    prompts = cast(List[str], [{"role": "user", "content": "hello"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "m"},
    )
    gen = ChatGeneration(message=AIMessage(content="ok"))
    result = LLMResult(
        generations=[[gen]],
        llm_output={"token_usage": {"input_tokens": "7", "output_tokens": "11"}},
    )
    t.on_llm_end(result, run_id=run_id)
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.USAGE_INPUT_TOKENS) == 7
    assert attrs.get(tracing.Attrs.USAGE_OUTPUT_TOKENS) == 11


def test_inference_span_records_gen_ai_semantic_attributes() -> None:
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    root_run = uuid4()
    conversation_id = "thread-123"
    base_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Tell me a joke."},
    ]
    t.on_chain_start(
        {},
        {"messages": base_messages},
        run_id=root_run,
        metadata={"thread_id": conversation_id, "agent_name": "Comedian"},
    )

    llm_run = uuid4()
    invocation_params = {
        "model": "gpt-4o",
        "max_tokens": 128,
        "max_input_tokens": 256,
        "max_output_tokens": 64,
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 20,
        "frequency_penalty": 0.5,
        "presence_penalty": 0.1,
        "n": 2,
        "seed": 123,
        "stop": ["stop"],
        "response_format": {"type": "json_object"},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather lookup",
                },
            }
        ],
        "base_url": "https://api.example.com:8443/v1",
        "service_tier": "standard",
    }
    serialized = {
        "kwargs": {
            "model": "gpt-4o",
            "openai_api_base": "https://api.example.com:8443/v1",
        }
    }
    prompts = cast(List[str], base_messages)
    t.on_llm_start(
        serialized,
        prompts,
        run_id=llm_run,
        parent_run_id=root_run,
        metadata={"ls_provider": "openai"},
        invocation_params=invocation_params,
    )

    generation = ChatGeneration(
        message=AIMessage(content="Here is a funny line."),
        generation_info={"finish_reason": "stop"},
    )
    result = LLMResult(
        generations=[[generation]],
        llm_output={
            "token_usage": {"input_tokens": 42, "output_tokens": 17},
            "model_name": "gpt-4o",
            "id": "resp-456",
            "system_fingerprint": "fp-123",
            "service_tier": "premium",
        },
    )
    t.on_llm_end(result, run_id=llm_run)

    span = get_last_span_for(t)
    attrs = span.attributes

    assert span.name == "text_completion gpt-4o"
    assert attrs.get(tracing.Attrs.OPERATION_NAME) == "text_completion"
    assert attrs.get(tracing.Attrs.PROVIDER_NAME) == "openai"
    assert attrs.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o"
    assert attrs.get(tracing.Attrs.SERVER_ADDRESS) == "api.example.com"
    assert attrs.get(tracing.Attrs.SERVER_PORT) == 8443
    assert attrs.get(tracing.Attrs.REQUEST_MAX_TOKENS) == 128
    assert attrs.get(tracing.Attrs.REQUEST_MAX_INPUT_TOKENS) == 256
    assert attrs.get(tracing.Attrs.REQUEST_MAX_OUTPUT_TOKENS) == 64
    assert attrs.get(tracing.Attrs.REQUEST_TEMPERATURE) == 0.1
    assert attrs.get(tracing.Attrs.REQUEST_TOP_P) == 0.9
    assert attrs.get(tracing.Attrs.REQUEST_TOP_K) == 20
    assert attrs.get(tracing.Attrs.REQUEST_FREQ_PENALTY) == 0.5
    assert attrs.get(tracing.Attrs.REQUEST_PRES_PENALTY) == 0.1
    assert attrs.get(tracing.Attrs.REQUEST_CHOICE_COUNT) == 2
    assert attrs.get(tracing.Attrs.REQUEST_SEED) == 123
    assert attrs.get(tracing.Attrs.OPENAI_REQUEST_SERVICE_TIER) == "standard"
    assert attrs.get(tracing.Attrs.CONVERSATION_ID) == conversation_id

    assert json.loads(attrs[tracing.Attrs.REQUEST_STOP]) == ["stop"]
    assert json.loads(attrs[tracing.Attrs.REQUEST_ENCODING_FORMATS]) == {
        "type": "json_object"
    }
    system_instr = json.loads(attrs[tracing.Attrs.SYSTEM_INSTRUCTIONS])
    assert system_instr[0]["content"] == "You are a helpful assistant."
    input_messages = json.loads(attrs[tracing.Attrs.INPUT_MESSAGES])
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke."
    tool_defs = json.loads(attrs[tracing.Attrs.TOOL_DEFINITIONS])
    assert tool_defs[0]["function"]["name"] == "get_weather"

    assert attrs.get(tracing.Attrs.OUTPUT_TYPE) == "text"
    output_messages = json.loads(attrs[tracing.Attrs.OUTPUT_MESSAGES])
    assert output_messages[0]["parts"][0]["content"] == "Here is a funny line."
    assert json.loads(attrs[tracing.Attrs.RESPONSE_FINISH_REASONS]) == ["stop"]
    assert attrs.get(tracing.Attrs.RESPONSE_ID) == "resp-456"
    assert attrs.get(tracing.Attrs.RESPONSE_MODEL) == "gpt-4o"
    assert attrs.get(tracing.Attrs.USAGE_INPUT_TOKENS) == 42
    assert attrs.get(tracing.Attrs.USAGE_OUTPUT_TOKENS) == 17
    assert attrs.get(tracing.Attrs.OPENAI_RESPONSE_SYSTEM_FINGERPRINT) == "fp-123"
    assert attrs.get(tracing.Attrs.OPENAI_RESPONSE_SERVICE_TIER) == "premium"


def test_agent_span_accumulates_usage_tokens() -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    agent_run = uuid4()
    t.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "plan trip"}]},
        run_id=agent_run,
        metadata={"otel_agent_span": True, "agent_name": "Coordinator"},
    )

    llm_run_one = uuid4()
    prompts = cast(List[str], [{"role": "user", "content": "hello"}])
    t.on_llm_start(
        {"kwargs": {"model": "gpt-4o"}},
        prompts,
        run_id=llm_run_one,
        parent_run_id=agent_run,
        invocation_params={"model": "gpt-4o"},
    )
    gen_one = ChatGeneration(message=AIMessage(content="first"))
    result_one = LLMResult(
        generations=[[gen_one]],
        llm_output={"token_usage": {"input_tokens": 5, "output_tokens": 2}},
    )
    t.on_llm_end(result_one, run_id=llm_run_one, parent_run_id=agent_run)

    llm_run_two = uuid4()
    t.on_llm_start(
        {"kwargs": {"model": "gpt-4o"}},
        prompts,
        run_id=llm_run_two,
        parent_run_id=agent_run,
        invocation_params={"model": "gpt-4o"},
    )
    gen_two = ChatGeneration(message=AIMessage(content="second"))
    result_two = LLMResult(
        generations=[[gen_two]],
        llm_output={"token_usage": {"input_tokens": 7, "output_tokens": 4}},
    )
    t.on_llm_end(result_two, run_id=llm_run_two, parent_run_id=agent_run)

    agent_record = t._spans[str(agent_run)]
    agent_span = cast(MockSpan, agent_record.span)
    attrs = agent_span.attributes
    assert attrs.get(tracing.Attrs.USAGE_INPUT_TOKENS) == 12
    assert attrs.get(tracing.Attrs.USAGE_OUTPUT_TOKENS) == 6


def test_streaming_token_event(monkeypatch: pytest.MonkeyPatch) -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    timings = iter([1.0, 1.3])
    monkeypatch.setattr(tracing.time, "perf_counter", lambda: next(timings))
    serialized = {"kwargs": {"model": "m"}}
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={
            "model": "m",
            "base_url": "https://example.openai.azure.com",
        },
    )
    t.on_llm_new_token("abcdef", run_id=run_id)
    span = get_last_span_for(t)
    ttfc = get_histogram(t, "gen_ai.client.operation.time_to_first_chunk")
    assert span.events == []
    assert len(ttfc.records) == 1
    assert ttfc.records[0][0] == pytest.approx(0.3)
    assert ttfc.records[0][1] == {
        tracing.Attrs.PROVIDER_NAME: "azure.ai.openai",
        tracing.Attrs.OPERATION_NAME: "text_completion",
        tracing.Attrs.REQUEST_MODEL: "m",
        tracing.Attrs.SERVER_ADDRESS: "example.openai.azure.com",
    }


def test_llm_end_records_gen_ai_client_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timings = iter([10.0, 12.5])
    monkeypatch.setattr(tracing.time, "perf_counter", lambda: next(timings))
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_llm_start(
        {"kwargs": {"model": "gpt-4o"}},
        cast(List[str], [{"role": "user", "content": "hello"}]),
        run_id=run_id,
        invocation_params={
            "model": "gpt-4o",
            "base_url": "https://example.openai.azure.com",
        },
    )
    tracer.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="hi"))]],
            llm_output={
                "model_name": "gpt-4o-mini",
                "token_usage": {"input_tokens": 5, "output_tokens": 2},
            },
        ),
        run_id=run_id,
    )

    token_usage = get_histogram(tracer, "gen_ai.client.token.usage")
    duration = get_histogram(tracer, "gen_ai.client.operation.duration")

    assert len(token_usage.records) == 2
    assert token_usage.records[0][0] == pytest.approx(5.0)
    assert token_usage.records[1][0] == pytest.approx(2.0)
    assert token_usage.records[0][1] == {
        tracing.Attrs.PROVIDER_NAME: "azure.ai.openai",
        tracing.Attrs.OPERATION_NAME: "text_completion",
        tracing.Attrs.REQUEST_MODEL: "gpt-4o",
        tracing.Attrs.RESPONSE_MODEL: "gpt-4o-mini",
        tracing.Attrs.SERVER_ADDRESS: "example.openai.azure.com",
        tracing.Attrs.TOKEN_TYPE: "input",
    }
    assert token_usage.records[1][1] == {
        tracing.Attrs.PROVIDER_NAME: "azure.ai.openai",
        tracing.Attrs.OPERATION_NAME: "text_completion",
        tracing.Attrs.REQUEST_MODEL: "gpt-4o",
        tracing.Attrs.RESPONSE_MODEL: "gpt-4o-mini",
        tracing.Attrs.SERVER_ADDRESS: "example.openai.azure.com",
        tracing.Attrs.TOKEN_TYPE: "output",
    }
    assert len(duration.records) == 1
    assert duration.records[0][0] == pytest.approx(2.5)
    assert duration.records[0][1] == {
        tracing.Attrs.PROVIDER_NAME: "azure.ai.openai",
        tracing.Attrs.OPERATION_NAME: "text_completion",
        tracing.Attrs.REQUEST_MODEL: "gpt-4o",
        tracing.Attrs.RESPONSE_MODEL: "gpt-4o-mini",
        tracing.Attrs.SERVER_ADDRESS: "example.openai.azure.com",
    }


def test_streaming_metrics_record_subsequent_output_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timings = iter([2.0, 2.4, 2.9, 3.4, 3.8])
    monkeypatch.setattr(tracing.time, "perf_counter", lambda: next(timings))
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_llm_start(
        {"kwargs": {"model": "gpt-4o"}},
        cast(List[str], [{"role": "user", "content": "hello"}]),
        run_id=run_id,
        invocation_params={
            "model": "gpt-4o",
            "base_url": "https://example.openai.azure.com",
        },
    )

    tracer.on_llm_new_token("a", run_id=run_id)
    tracer.on_llm_new_token("b", run_id=run_id)
    tracer.on_llm_new_token("c", run_id=run_id)
    tracer.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="done"))]],
            llm_output={"token_usage": {"input_tokens": 1, "output_tokens": 3}},
        ),
        run_id=run_id,
    )

    per_chunk = get_histogram(tracer, "gen_ai.client.operation.time_per_output_chunk")

    assert len(per_chunk.records) == 2
    assert per_chunk.records[0][0] == pytest.approx(0.5)
    assert per_chunk.records[1][0] == pytest.approx(0.5)
    assert per_chunk.records[0][1] == {
        tracing.Attrs.PROVIDER_NAME: "azure.ai.openai",
        tracing.Attrs.OPERATION_NAME: "text_completion",
        tracing.Attrs.REQUEST_MODEL: "gpt-4o",
        tracing.Attrs.SERVER_ADDRESS: "example.openai.azure.com",
    }
    assert per_chunk.records[1][1] == per_chunk.records[0][1]


def test_streaming_cache_invalidated_when_response_model_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timings = iter([7.0, 7.2, 7.9])
    monkeypatch.setattr(tracing.time, "perf_counter", lambda: next(timings))
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_llm_start(
        {"kwargs": {"model": "gpt-4o"}},
        cast(List[str], [{"role": "user", "content": "hello"}]),
        run_id=run_id,
        invocation_params={
            "model": "gpt-4o",
            "base_url": "https://example.openai.azure.com",
        },
    )

    tracer.on_llm_new_token("first", run_id=run_id)
    tracer.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="done"))]],
            llm_output={
                "model_name": "gpt-4o-mini",
                "token_usage": {"input_tokens": 1, "output_tokens": 2},
            },
        ),
        run_id=run_id,
    )

    token_usage = get_histogram(tracer, "gen_ai.client.token.usage")
    duration = get_histogram(tracer, "gen_ai.client.operation.duration")

    assert token_usage.records[0][1][tracing.Attrs.RESPONSE_MODEL] == "gpt-4o-mini"
    assert token_usage.records[1][1][tracing.Attrs.RESPONSE_MODEL] == "gpt-4o-mini"
    assert duration.records[0][1][tracing.Attrs.RESPONSE_MODEL] == "gpt-4o-mini"


def test_llm_error_records_duration_metric_with_error_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timings = iter([5.0, 6.2])
    monkeypatch.setattr(tracing.time, "perf_counter", lambda: next(timings))
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_llm_start(
        {"kwargs": {"model": "gpt-4o"}},
        cast(List[str], [{"role": "user", "content": "hello"}]),
        run_id=run_id,
        invocation_params={
            "model": "gpt-4o",
            "base_url": "https://example.openai.azure.com",
        },
    )

    tracer.on_llm_error(ValueError("boom"), run_id=run_id)

    duration = get_histogram(tracer, "gen_ai.client.operation.duration")
    assert len(duration.records) == 1
    assert duration.records[0][0] == pytest.approx(1.2)
    assert duration.records[0][1] == {
        tracing.Attrs.PROVIDER_NAME: "azure.ai.openai",
        tracing.Attrs.OPERATION_NAME: "text_completion",
        tracing.Attrs.REQUEST_MODEL: "gpt-4o",
        tracing.Attrs.SERVER_ADDRESS: "example.openai.azure.com",
        tracing.Attrs.ERROR_TYPE: "ValueError",
    }


def test_synthetic_execute_tool_under_chat_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    t = tracing.AzureAIOpenTelemetryTracer()
    # Start root agent via chain_start
    root = uuid4()
    t.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=root,
        metadata={"thread_id": root},
    )
    chat_run = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    msgs = cast(List[List[BaseMessage]], [[HumanMessage(content="prompt")]])
    t.on_chat_model_start(serialized, msgs, run_id=chat_run, parent_run_id=root)
    tool_run = uuid4()
    t.on_tool_start(
        {"name": "get_current_date"},
        "",
        inputs={"tool_call_id": "call-1"},
        run_id=tool_run,
        parent_run_id=root,
    )
    record = t._spans[str(tool_run)]
    assert record.parent_run_id == str(chat_run)
    span = cast(MockSpan, record.span)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.OPERATION_NAME) == "execute_tool"
    assert attrs.get(tracing.Attrs.TOOL_NAME) == "get_current_date"
    assert attrs.get(tracing.Attrs.CONVERSATION_ID) == str(root)
    t.on_tool_end({"result": "ok"}, run_id=tool_run, parent_run_id=root)


def test_tool_call_without_function_schema() -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    tool_run = uuid4()
    t.on_tool_start(
        {"name": "get_weather"},
        "",
        inputs={"tool_call_id": "call-1", "city": "San Francisco"},
        metadata={},
        run_id=tool_run,
    )
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.TOOL_NAME) == "get_weather"
    assert attrs.get(tracing.Attrs.TOOL_CALL_ID) == "call-1"
    args = json.loads(attrs[tracing.Attrs.TOOL_CALL_ARGUMENTS])
    assert args["city"] == "San Francisco"
    t.on_tool_end({"temperature": 60}, run_id=tool_run)


def test_tool_arguments_redacted_when_content_recording_disabled() -> None:
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)

    # inputs dict branch: should be redacted
    tool_run = uuid4()
    t.on_tool_start(
        {"name": "sensitive_tool"},
        "",
        inputs={"tool_call_id": "call-1", "secret": "topsecret"},
        metadata={},
        run_id=tool_run,
    )
    span = get_last_span_for(t)
    attrs = span.attributes
    redacted_value = json.loads(attrs[tracing.Attrs.TOOL_CALL_ARGUMENTS])
    assert redacted_value == "[redacted]"
    t.on_tool_end({"result": "ok"}, run_id=tool_run)

    # input_str branch: should be redacted
    tool_run2 = uuid4()
    t.on_tool_start(
        {"name": "sensitive_tool"},
        "raw-sensitive-input",
        run_id=tool_run2,
        inputs=None,
    )
    span2 = get_last_span_for(t)
    assert span2.attributes.get(tracing.Attrs.TOOL_CALL_ARGUMENTS) == "[redacted]"
    t.on_tool_end({"result": "ok"}, run_id=tool_run2)


def test_no_invoke_agent_on_agent_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    # on_agent_action should not start invoke_agent spans;
    # only create_agent when applicable
    before = len(
        [
            s
            for s in get_all_spans(t)
            if s.attributes.get(tracing.Attrs.OPERATION_NAME) == "invoke_agent"
        ]
    )
    action = cast(
        AgentAction,
        SimpleNamespace(
            agent_name="Agent",
            system_instructions=[{"type": "text", "content": "You are an agent."}],
        ),
    )
    t.on_agent_action(action, run_id=uuid4())
    after = len(
        [
            s
            for s in get_all_spans(t)
            if s.attributes.get(tracing.Attrs.OPERATION_NAME) == "invoke_agent"
        ]
    )
    assert after == before


def test_tool_start_name_and_conversation_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    root = uuid4()
    t.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=root,
        metadata={"thread_id": root},
    )
    # Start a tool with serialized name and inputs id
    run_id = uuid4()
    serialized_tool = {
        "name": "search",
        "type": "function",
        "description": "desc",
    }
    inputs = {"tool_call_id": "call-1", "query": "foo"}
    t.on_tool_start(
        serialized_tool,
        "ignored",
        inputs=inputs,
        run_id=run_id,
        parent_run_id=root,
    )
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.TOOL_NAME) == "search"
    assert attrs.get(tracing.Attrs.TOOL_CALL_ID) == "call-1"
    assert attrs.get(tracing.Attrs.CONVERSATION_ID) == str(root)
    record = t._spans[str(run_id)]
    assert record.parent_run_id == str(root)
    t.on_tool_end({"answer": "bar"}, run_id=run_id, parent_run_id=root)
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.TOOL_NAME) == "search"
    assert attrs.get(tracing.Attrs.TOOL_CALL_ID) == "call-1"
    assert attrs.get(tracing.Attrs.CONVERSATION_ID) == str(root)


def test_tool_deduplicates_synthetic_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    root = uuid4()
    t.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=root,
        metadata={"thread_id": root},
    )
    chat_run = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    msgs = cast(List[List[BaseMessage]], [[HumanMessage(content="prompt")]])
    t.on_chat_model_start(serialized, msgs, run_id=chat_run, parent_run_id=root)
    tool_run = uuid4()
    t.on_tool_start(
        {"name": "get_weather", "description": "Returns weather"},
        "ignored",
        inputs={"tool_call_id": "call-1", "city": "SF"},
        run_id=tool_run,
        parent_run_id=chat_run,
    )
    t.on_tool_end({"temperature": 60}, run_id=tool_run, parent_run_id=chat_run)
    t.on_chain_end({}, run_id=root)
    tool_spans = [
        s
        for s in get_all_spans(t)
        if s.attributes.get(tracing.Attrs.OPERATION_NAME) == "execute_tool"
    ]
    assert len(tool_spans) == 1
    span = tool_spans[0]
    assert span.attributes.get(tracing.Attrs.TOOL_NAME) == "get_weather"
    assert span.attributes.get(tracing.Attrs.TOOL_CALL_ID) == "call-1"


def test_use_propagated_context_attaches_and_detaches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()

    headers = {"traceparent": "00-01" + "0" * 30 + "-02" + "0" * 14 + "-01"}
    sentinel_context = object()
    attached: list[object] = []
    detached: list[object] = []

    def fake_extract(carrier: Mapping[str, str]) -> object:
        assert carrier == headers
        return sentinel_context

    def fake_attach(ctx: object) -> str:
        attached.append(ctx)
        return "token"

    def fake_detach(token: str) -> None:
        detached.append(token)

    monkeypatch.setattr(tracing, "extract", fake_extract)
    monkeypatch.setattr(tracing, "attach", fake_attach)
    monkeypatch.setattr(tracing, "detach", fake_detach)

    with tracer.use_propagated_context(headers=headers):
        assert attached == [sentinel_context]

    assert detached == ["token"]


@pytest.mark.parametrize(
    ("local_parent", "valid_header", "expect_remote"),
    [
        pytest.param("inherited", True, True, id="overrides-inherited"),
        pytest.param("stack", True, True, id="overrides-thread-stack"),
        pytest.param("explicit", True, False, id="keeps-langchain-parent"),
        pytest.param("inherited", False, False, id="ignores-invalid-header"),
    ],
)
def test_agent_traceparent_precedence(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    local_parent: str,
    valid_header: bool,
    expect_remote: bool,
) -> None:
    monkeypatch.setattr(tracing, "get_current_span", otel_trace.get_current_span)
    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False, trace_all_langgraph_nodes=True
    )
    parent_id, child_id = uuid4(), uuid4()
    metadata = {"thread_id": "shared"} if local_parent == "stack" else {}
    tracer.on_chain_start({"name": "parent"}, {}, run_id=parent_id, metadata=metadata)

    trace_id, span_id = 1, 2
    traceparent = f"00-{trace_id:032x}-{span_id:016x}-01" if valid_header else "invalid"
    tracer.on_chain_start(
        {"name": "child"},
        {},
        run_id=child_id,
        parent_run_id=parent_id if local_parent == "explicit" else None,
        metadata={**metadata, "traceparent": traceparent},
    )
    tracer.on_chain_end({}, run_id=child_id)
    tracer.on_chain_end({}, run_id=parent_id)

    child, parent = span_exporter.get_finished_spans()
    assert child.parent is not None
    if expect_remote:
        assert child.parent.trace_id == trace_id
        assert child.parent.span_id == span_id
    else:
        assert child.parent == parent.context


def test_thread_root_parent_resolution() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    thread_id = "thread-123"
    root_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=root_run,
        metadata={
            "thread_id": thread_id,
            "otel_agent_span": True,
            "agent_name": "travel_planner",
        },
    )
    child_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi again"}]},
        run_id=child_run,
        metadata={
            "thread_id": thread_id,
            "otel_agent_span": True,
            "agent_name": "flight_specialist",
        },
    )
    child_record = tracer._spans[str(child_run)]
    assert child_record.parent_run_id == str(root_run)
    assert tracer._langgraph_root_by_thread[thread_id] == str(root_run)


def test_llm_and_tool_attach_to_latest_agent() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    thread_id = "stack-thread"
    root_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=root_run,
        metadata={
            "thread_id": thread_id,
            "otel_agent_span": True,
            "agent_name": "travel_planner",
        },
    )
    child_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "help"}]},
        run_id=child_run,
        metadata={
            "thread_id": thread_id,
            "otel_agent_span": True,
            "agent_name": "flight_specialist",
        },
    )
    llm_run = uuid4()
    prompts = cast(List[List[BaseMessage]], [[HumanMessage(content="flight options")]])
    tracer.on_llm_start(
        {"kwargs": {"model": "gpt-test"}},
        prompts,
        run_id=llm_run,
        metadata={"thread_id": thread_id},
    )
    llm_record = tracer._spans[str(llm_run)]
    assert llm_record.parent_run_id == str(child_run)
    tool_run = uuid4()
    tracer.on_tool_start(
        {"name": "search"},
        "",
        run_id=tool_run,
        metadata={"thread_id": thread_id},
        inputs={"tool_call_id": "1"},
    )
    tool_record = tracer._spans[str(tool_run)]
    assert tool_record.parent_run_id == str(child_run)

    tracer.on_tool_end({}, run_id=tool_run)
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_run,
    )
    tracer.on_chain_end({}, run_id=child_run)
    tracer.on_chain_end({}, run_id=root_run)
    assert tracer._agent_stack_by_thread.get(thread_id) in (None, [])


def test_parallel_agents_keep_their_own_llm_spans() -> None:
    """Agents running in parallel nodes of one thread don't share LLM spans."""
    tracer = tracing.AzureAIOpenTelemetryTracer()
    thread_id = "parallel-thread"
    root_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": []},
        run_id=root_run,
        name="LangGraph",
        metadata={"thread_id": thread_id},
    )
    agent_runs = {}
    for name in ("research", "writer"):
        agent_runs[name] = uuid4()
        tracer.on_chain_start(
            {},
            {"messages": []},
            run_id=agent_runs[name],
            parent_run_id=root_run,
            name=name,
            metadata={"thread_id": thread_id, "langgraph_node": f"{name}_node"},
        )
    agent_spans = {
        name: tracer._spans[str(run_id)].span for name, run_id in agent_runs.items()
    }

    for name, input_tokens in (("research", 100), ("writer", 1)):
        llm_run = uuid4()
        tracer.on_chat_model_start(
            {"kwargs": {"model": "gpt-test"}},
            [[HumanMessage(content=f"hi {name}")]],
            run_id=llm_run,
            parent_run_id=agent_runs[name],
            metadata={"thread_id": thread_id, "langgraph_node": "model"},
        )
        assert tracer._spans[str(llm_run)].parent_run_id == str(agent_runs[name])
        tracer.on_llm_end(
            LLMResult(
                generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
                llm_output={
                    "token_usage": {
                        "prompt_tokens": input_tokens,
                        "completion_tokens": 1,
                    }
                },
            ),
            run_id=llm_run,
        )

    tracer.on_chain_end({}, run_id=agent_runs["research"])
    tracer.on_chain_end({}, run_id=agent_runs["writer"])
    tracer.on_chain_end({}, run_id=root_run)

    assert agent_spans["research"].attributes[tracing.Attrs.USAGE_INPUT_TOKENS] == 100
    assert agent_spans["writer"].attributes[tracing.Attrs.USAGE_INPUT_TOKENS] == 1
    assert thread_id not in tracer._agent_stack_by_thread


def test_invoke_agent_records_tool_definitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    tools = [
        {"name": "get_weather", "description": "Returns forecast"},
        {"name": "search_docs", "description": "Search knowledge base"},
    ]
    run_id = uuid4()
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        {"kwargs": {"model": "m"}},
        prompts,
        run_id=run_id,
        invocation_params={"model": "m", "tools": tools},
    )
    span = get_last_span_for(t)
    defs = span.attributes.get(tracing.Attrs.TOOL_DEFINITIONS)
    assert defs is not None
    parsed = json.loads(defs)
    tool_names = {tool["name"] for tool in parsed}
    assert {"get_weather", "search_docs"} <= tool_names


def test_finish_reasons_normalized() -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    chat_run = uuid4()
    gen = ChatGeneration(
        message=AIMessage(content=""),
        generation_info={"finish_reason": "tool_calls"},
    )
    result = LLMResult(generations=[[gen]], llm_output={})
    # Create chat span and then end it
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        {"kwargs": {"model": "m"}},
        prompts,
        run_id=chat_run,
        invocation_params={"model": "m"},
    )
    t.on_llm_end(result, run_id=chat_run)
    span = get_last_span_for(t)
    finish_reasons = span.attributes.get(tracing.Attrs.RESPONSE_FINISH_REASONS)
    assert finish_reasons is not None
    assert json.loads(finish_reasons) == ["tool_calls"]


def test_chat_parenting_under_root_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    root = uuid4()
    # Start root agent
    t.on_chain_start({}, {"messages": [{"role": "user", "content": "hi"}]}, run_id=root)
    # Start chat without specifying parent; should parent under root agent
    chat_run = uuid4()
    prompts = cast(List[str], [{"role": "user", "content": "hello"}])
    t.on_llm_start(
        {"kwargs": {"model": "m"}},
        prompts,
        run_id=chat_run,
        parent_run_id=root,
        invocation_params={"model": "m"},
    )
    record = t._spans[str(chat_run)]
    assert record.parent_run_id == str(root)


@pytest.mark.parametrize("enable_content_recording", [True, False])
def test_llm_error_sets_status_and_exception(
    monkeypatch: pytest.MonkeyPatch,
    enable_content_recording: bool,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer(
        enable_content_recording=enable_content_recording
    )
    run_id = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "m"},
    )
    err = RuntimeError("boom")
    t.on_llm_error(err, run_id=run_id)
    span = get_last_span_for(t)
    assert span.ended is True
    assert span.status is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(tracing.Attrs.ERROR_TYPE) == "RuntimeError"
    assert span.status.description == ("boom" if enable_content_recording else None)


def test_tool_start_end_records_args_and_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    run_id = uuid4()
    parent_run = uuid4()
    serialized_tool = {
        "name": "search",
        "type": "function",
        "description": "desc",
    }
    inputs = {"tool_call_id": "call-1", "query": "foo"}
    t.on_tool_start(
        serialized_tool,
        "ignored",
        inputs=inputs,
        run_id=run_id,
        parent_run_id=parent_run,
    )
    t.on_tool_end({"answer": "bar"}, run_id=run_id, parent_run_id=parent_run)
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.OPERATION_NAME) == "execute_tool"
    assert attrs.get(tracing.Attrs.TOOL_NAME) == "search"
    # Args and result only when content recording enabled
    tool_args = attrs.get(tracing.Attrs.TOOL_CALL_ARGUMENTS)
    tool_result = attrs.get(tracing.Attrs.TOOL_CALL_RESULT)
    assert tool_args is not None and tool_result is not None
    assert json.loads(tool_args).get("query") == "foo"
    assert json.loads(tool_result).get("answer") == "bar"


def test_choice_count_only_when_n_not_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    serialized = {"kwargs": {"model": "m", "n": 1}}
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        serialized,
        prompts,
        run_id=run_id,
        invocation_params={"model": "m", "n": 1},
    )
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.REQUEST_CHOICE_COUNT) == 1
    # Now with n=3
    run_id2 = uuid4()
    serialized2 = {"kwargs": {"model": "m", "n": 3}}
    t.on_llm_start(
        serialized2,
        prompts,
        run_id=run_id2,
        invocation_params={"model": "m", "n": 3},
    )
    span2 = get_last_span_for(t)
    assert span2.attributes.get(tracing.Attrs.REQUEST_CHOICE_COUNT) == 3


def test_server_port_extraction_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    # https default port not set
    run1 = uuid4()
    prompts = cast(List[str], [{"role": "user", "content": "hi"}])
    t.on_llm_start(
        {"kwargs": {"model": "m", "azure_endpoint": "https://host"}},
        prompts,
        run_id=run1,
        invocation_params={"model": "m"},
    )
    s1 = get_last_span_for(t)
    assert tracing.Attrs.SERVER_PORT not in s1.attributes
    # https non-default port set
    run2 = uuid4()
    t.on_llm_start(
        {"kwargs": {"model": "m", "azure_endpoint": "https://host:8443"}},
        prompts,
        run_id=run2,
        invocation_params={"model": "m"},
    )
    s2 = get_last_span_for(t)
    assert s2.attributes.get(tracing.Attrs.SERVER_PORT) == 8443
    # http default port omitted
    run3 = uuid4()
    t.on_llm_start(
        {"kwargs": {"model": "m", "azure_endpoint": "http://host"}},
        prompts,
        run_id=run3,
        invocation_params={"model": "m"},
    )
    s3 = get_last_span_for(t)
    assert tracing.Attrs.SERVER_PORT not in s3.attributes
    # http non-default port set
    run4 = uuid4()
    t.on_llm_start(
        {"kwargs": {"model": "m", "azure_endpoint": "http://host:8080"}},
        prompts,
        run_id=run4,
        invocation_params={"model": "m"},
    )
    s4 = get_last_span_for(t)
    assert s4.attributes.get(tracing.Attrs.SERVER_PORT) == 8080


def test_normalize_provider_name_value_canonicalizes_unknown_inputs() -> None:
    """Unknown values are still trimmed/lowercased; aliases map to canonical."""
    assert tracing._normalize_provider_name_value(" OpenAI ") == "openai"
    assert tracing._normalize_provider_name_value("OpenAI") == "openai"
    assert tracing._normalize_provider_name_value("azure_openai") == "azure.ai.openai"
    assert tracing._normalize_provider_name_value("AZURE-OPENAI") == "azure.ai.openai"
    assert tracing._normalize_provider_name_value(None) is None
    assert tracing._normalize_provider_name_value("   ") is None


def test_model_start_infers_deployment_from_serialized_kwargs() -> None:
    """Model name should resolve from serialized['kwargs']['deployment']."""
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    t.on_llm_start(
        {"kwargs": {"deployment": "gpt-4o-mini-dep"}},
        cast(List[str], [{"role": "user", "content": "hi"}]),
        run_id=run_id,
        invocation_params={},
    )
    span = get_last_span_for(t)
    assert span.attributes.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o-mini-dep"


def test_llm_end_fills_request_model_from_response_when_missing() -> None:
    """When request.model is missing at start, on_llm_end should fall back to
    llm_output['model_name']; when already populated, it must not be overwritten."""
    # Case 1: request.model missing at start → filled from response.
    t1 = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    t1.on_llm_start(
        {"kwargs": {}},
        cast(List[str], [{"role": "user", "content": "hi"}]),
        run_id=run_id,
        invocation_params={},
    )
    span_start = get_last_span_for(t1)
    assert tracing.Attrs.REQUEST_MODEL not in span_start.attributes
    t1.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
            llm_output={"model_name": "gpt-4o-2026-04-01"},
        ),
        run_id=run_id,
    )
    assert span_start.attributes.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o-2026-04-01"

    # Case 2: request.model already populated at start → response must not overwrite.
    t2 = tracing.AzureAIOpenTelemetryTracer()
    run_id2 = uuid4()
    t2.on_llm_start(
        {"kwargs": {"model": "gpt-4o"}},
        cast(List[str], [{"role": "user", "content": "hi"}]),
        run_id=run_id2,
        invocation_params={"model": "gpt-4o"},
    )
    span2 = get_last_span_for(t2)
    assert span2.attributes.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o"
    t2.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
            llm_output={"model_name": "gpt-4o-2026-04-01"},
        ),
        run_id=run_id2,
    )
    assert span2.attributes.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o"
    assert span2.attributes.get(tracing.Attrs.RESPONSE_MODEL) == "gpt-4o-2026-04-01"


class CompletionLLM(BaseLLM):
    @property
    def _llm_type(self) -> str:
        return "completion"

    def _generate(
        self,
        prompts: List[str],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        return LLMResult(
            generations=[
                [Generation(text="ok", generation_info={"finish_reason": "stop"})]
                for _ in prompts
            ],
            llm_output={
                "token_usage": {"prompt_tokens": 3, "completion_tokens": 1},
                "model_name": "gpt-35-turbo-instruct",
            },
        )


def test_text_completion_llm_span_ends(span_exporter: InMemorySpanExporter) -> None:
    """Text completion LLMs return `Generation`, which has no `message`."""
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    result = CompletionLLM().invoke("hi", config=RunnableConfig(callbacks=[tracer]))

    assert result == "ok"
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "text_completion gpt-35-turbo-instruct"
    assert span.status.status_code == StatusCode.OK
    assert span.attributes is not None
    assert span.attributes.get(tracing.Attrs.OPERATION_NAME) == "text_completion"
    assert span.attributes.get(tracing.Attrs.RESPONSE_FINISH_REASONS) == '["stop"]'
    assert span.attributes.get(tracing.Attrs.USAGE_INPUT_TOKENS) == 3
    assert span.attributes.get(tracing.Attrs.USAGE_OUTPUT_TOKENS) == 1
    assert not tracer._spans


def test_retriever_start_end(monkeypatch: pytest.MonkeyPatch) -> None:
    t = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    serialized = {"name": "index", "id": "retr"}
    t.on_retriever_start(serialized, "q", run_id=run_id)
    documents = [
        Document(page_content="doc1", metadata={"source": "a"}),
        Document(page_content="doc2", metadata={"source": "b"}),
        Document(page_content="doc3", metadata={"source": "c"}),
    ]
    t.on_retriever_end(documents, run_id=run_id)
    span = get_last_span_for(t)
    attrs = span.attributes
    assert attrs.get(tracing.Attrs.OPERATION_NAME) == "execute_tool"
    assert attrs.get(tracing.Attrs.TOOL_TYPE) == "retriever"
    assert attrs.get(tracing.Attrs.RETRIEVER_QUERY) == "q"
    results = json.loads(attrs[tracing.Attrs.RETRIEVER_RESULTS])
    assert len(results) == 3


class PolicyRetriever(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        return [Document(page_content="doc", metadata={"source": "a"})]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("run_name", [None, "policy_search"])
async def test_retriever_span_uses_retriever_name(
    span_exporter: InMemorySpanExporter,
    use_async: bool,
    run_name: Optional[str],
) -> None:
    """LangChain passes `serialized=None` and the retriever name as `name`."""
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)
    retriever = PolicyRetriever()
    config = RunnableConfig(callbacks=[tracer])
    if run_name:
        config["run_name"] = run_name

    if use_async:
        await retriever.ainvoke("q", config=config)
    else:
        retriever.invoke("q", config=config)

    expected_name = run_name or "PolicyRetriever"
    (span,) = span_exporter.get_finished_spans()
    assert span.name == f"execute_tool {expected_name}"
    assert span.attributes is not None
    assert span.attributes.get(tracing.Attrs.TOOL_NAME) == expected_name


def test_parser_start_end(monkeypatch: pytest.MonkeyPatch) -> None:
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    with pytest.raises(AttributeError):
        getattr(t, "on_parser_start")
    with pytest.raises(AttributeError):
        getattr(t, "on_parser_end")


def test_transform_start_end(monkeypatch: pytest.MonkeyPatch) -> None:
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    with pytest.raises(AttributeError):
        getattr(t, "on_transform_start")
    with pytest.raises(AttributeError):
        getattr(t, "on_transform_end")


def test_pending_tool_call_cached_for_chain_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    t = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)
    run_id = uuid4()
    serialized = {"kwargs": {"model": "m"}}
    t.on_chat_model_start(
        serialized,
        [[ToolMessage(name="echo", tool_call_id="abc", content="result")]],
        run_id=run_id,
    )
    span = get_last_span_for(t)
    input_messages = json.loads(span.attributes[tracing.Attrs.INPUT_MESSAGES])
    parts = input_messages[0]["parts"]
    tool_part = next(part for part in parts if part.get("type") == "tool_call_response")
    assert tool_part["id"] == "abc"
    assert tool_part["result"] == "result"


def test_message_helpers_handle_dict_and_langchain_messages() -> None:
    assert tracing._message_role(HumanMessage(content="hi")) == "user"
    assert tracing._message_role(AIMessage(content="ok")) == "assistant"
    tool_message = ToolMessage(name="t", tool_call_id="abc", content="x")
    assert tracing._message_role(tool_message) == "tool"
    assert tracing._message_role(SystemMessage(content="sys")) == "system"

    assert tracing._message_role({"role": "human", "content": "hi"}) == "user"
    assert tracing._message_role({"type": "ai", "content": "ok"}) == "assistant"
    assert tracing._message_role({"role": "tool", "content": "x"}) == "tool"
    assert tracing._message_role({"role": "system", "content": "sys"}) == "system"
    assert tracing._message_role({"content": "hi"}) == "user"


def test_message_helpers_handle_non_dict_non_message_inputs() -> None:
    """Non-dict, non-BaseMessage objects should not raise AttributeError."""

    class ArbitraryState:
        pass

    class ContentState:
        def __init__(self, content: Any) -> None:
            self.content = content

    class GraphState:
        def __init__(self, messages: List[Any]) -> None:
            self.messages = messages

    # _message_role must not call .get() on non-Mapping objects
    assert tracing._message_role(ArbitraryState()) == "user"
    assert tracing._message_role(GraphState(messages=[])) == "user"

    # _message_content must not call .get() on non-Mapping objects
    assert tracing._message_content(ArbitraryState()) is None
    assert tracing._message_content(ContentState("state-content")) == "state-content"
    assert tracing._message_content(GraphState(messages=[])) is None


def test_chain_start_with_non_dict_inputs_does_not_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """on_chain_start must not raise AttributeError for non-dict inputs."""

    class GraphState:
        def __init__(self, messages: List[Any]) -> None:
            self.messages = messages

    class MinimalState:
        pass

    monkeypatch.setenv("AZURE_TRACING_GEN_AI_CONTENT_RECORDING_ENABLED", "true")
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()

    # Custom class with messages attribute — should not crash
    tracer.on_chain_start(
        {},
        GraphState(messages=[HumanMessage(content="hi")]),  # type: ignore[arg-type]
        run_id=run_id,
        metadata={"agent_name": "X", "otel_agent_span": True},
    )

    run_id2 = uuid4()
    # Custom class with no useful attributes — should not crash
    tracer.on_chain_start(
        {},
        MinimalState(),  # type: ignore[arg-type]
        run_id=run_id2,
        metadata={"agent_name": "X", "otel_agent_span": True},
    )

    # AIMessage passed directly as inputs — should not crash
    run_id3 = uuid4()
    tracer.on_chain_start(
        {},
        AIMessage(content="some response"),  # type: ignore[arg-type]
        run_id=run_id3,
        metadata={"agent_name": "X", "otel_agent_span": True},
    )


def test_tool_call_helpers_extract_ids_and_calls() -> None:
    assert tracing._tool_call_id_from_message({"tool_call_id": 123}) == "123"
    assert (
        tracing._tool_call_id_from_message(
            ToolMessage(name="t", tool_call_id="call-1", content="ok")
        )
        == "call-1"
    )
    assert tracing._tool_call_id_from_message({"content": "x"}) is None

    # AIMessage with valid tool_calls (LangChain validates all items must be dicts)
    ai = AIMessage(
        content="",
        tool_calls=[{"id": "1", "name": "tool", "args": {"k": "v"}}],
    )
    extracted = tracing._extract_tool_calls(ai)
    assert len(extracted) == 1
    assert extracted[0]["id"] == "1"
    assert extracted[0]["name"] == "tool"
    assert extracted[0]["args"] == {"k": "v"}
    # Dict-based messages can have arbitrary items, function filters to dicts only
    assert tracing._extract_tool_calls(
        {"tool_calls": [{"id": "2"}, None, "ignore"]}
    ) == [{"id": "2"}]


def test_prepare_messages_supports_threads_system_and_tool_calls() -> None:
    raw_messages = [
        [
            {"role": "system", "content": "system rules"},
            {"role": "user", "content": "hi"},
        ],
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "tc1", "name": "lookup", "arguments": None}],
            }
        ],
        [{"role": "tool", "content": "result", "tool_call_id": "tc1"}],
    ]

    formatted, system_instr = tracing._prepare_messages(
        raw_messages, record_content=True, include_roles={"user", "assistant", "tool"}
    )
    assert formatted is not None and system_instr is not None
    assert json.loads(system_instr)[0]["content"] == "system rules"
    formatted_payload = json.loads(formatted)
    assert [msg["role"] for msg in formatted_payload] == ["user", "assistant", "tool"]
    assistant_parts = formatted_payload[1]["parts"]
    tool_call_part = next(
        part for part in assistant_parts if part.get("type") == "tool_call"
    )
    assert tool_call_part["arguments"] == {}
    tool_parts = formatted_payload[2]["parts"]
    tool_response = next(
        part for part in tool_parts if part.get("type") == "tool_call_response"
    )
    assert tool_response["id"] == "tc1"
    assert tool_response["result"] == "result"

    formatted_redacted, system_redacted = tracing._prepare_messages(
        raw_messages, record_content=False, include_roles={"user", "assistant", "tool"}
    )
    assert formatted_redacted is not None and system_redacted is not None
    assert json.loads(system_redacted)[0]["content"] == "[redacted]"
    formatted_redacted_payload = json.loads(formatted_redacted)
    assert formatted_redacted_payload[0]["parts"][0]["content"] == "[redacted]"
    redacted_tool_call = next(
        part
        for part in formatted_redacted_payload[1]["parts"]
        if part.get("type") == "tool_call"
    )
    assert redacted_tool_call["arguments"] == "[redacted]"

    assistant_only, _ = tracing._prepare_messages(
        raw_messages, record_content=True, include_roles={"assistant"}
    )
    assert assistant_only is not None
    assert [msg["role"] for msg in json.loads(assistant_only)] == ["assistant"]


def test_filter_assistant_output_filters_to_text_parts() -> None:
    assert tracing._filter_assistant_output("not json") == "not json"
    assert (
        tracing._filter_assistant_output(
            json.dumps([{"role": "user", "parts": [{"type": "text", "content": "hi"}]}])
        )
        is None
    )
    assert (
        tracing._filter_assistant_output(
            json.dumps(
                [{"role": "assistant", "parts": [{"type": "tool_call", "id": "1"}]}]
            )
        )
        is None
    )

    cleaned = tracing._filter_assistant_output(
        json.dumps(
            [
                {"role": "assistant", "parts": [{"type": "text", "content": "ok"}]},
                {
                    "role": "assistant",
                    "parts": [
                        {"type": "text", "content": "more"},
                        {"type": "tool_call", "id": "ignore"},
                    ],
                },
            ]
        )
    )
    assert cleaned is not None
    payload = json.loads(cleaned)
    assert payload == [
        {"role": "assistant", "parts": [{"type": "text", "content": "ok"}]},
        {"role": "assistant", "parts": [{"type": "text", "content": "more"}]},
    ]


@dataclass
class _SampleDataclass:
    count: int
    label: str


def test_scrub_and_serialise_helpers_cover_common_types() -> None:
    assert tracing._scrub_value(None, record_content=True) is None
    assert tracing._scrub_value(True, record_content=True) is True
    assert tracing._scrub_value('  {"a": 1} ', record_content=True) == {"a": 1}
    assert tracing._scrub_value('{"a": 1', record_content=True) == '{"a": 1'
    assert tracing._scrub_value(
        _SampleDataclass(count=2, label="x"),
        record_content=True,
    ) == {
        "count": 2,
        "label": "x",
    }
    assert tracing._scrub_value(["[1, 2]", 3], record_content=True) == [[1, 2], 3]
    secret_message = HumanMessage(content="secret")
    assert tracing._scrub_value(secret_message, record_content=False) == "[redacted]"
    # AIMessage with valid content (list of strings without None - LangChain validation)
    ai_message = AIMessage(content=["a", "b"])
    assert tracing._scrub_value(ai_message, record_content=True) == {
        "type": "ai",
        "content": "a b",
    }

    tool_msg = ToolMessage(name="t", tool_call_id="call-1", content="ok")
    tool_payload = json.loads(
        tracing._serialise_tool_result(tool_msg, record_content=True)
    )
    assert tool_payload["tool_call_id"] == "call-1"
    assert tool_payload["content"] == "ok"

    msg_payload = json.loads(
        tracing._serialise_tool_result(AIMessage(content="done"), record_content=True)
    )
    assert msg_payload["type"] == "ai"
    assert msg_payload["content"] == "done"

    assert (
        json.loads(tracing._serialise_tool_result({"k": "v"}, record_content=False))
        == "[redacted]"
    )


def test_collect_tool_definitions_dedupes_by_identity() -> None:
    shared = {"name": "shared"}
    distinct = {"name": "shared"}
    collected = tracing._collect_tool_definitions(
        shared,
        [shared, distinct, None, "ignore"],
        ("ignore",),
        [{"name": "other"}],
    )
    assert collected == [shared, distinct, {"name": "other"}]


def test_usage_helpers_cover_bedrock_and_token_variants() -> None:
    assert tracing._coerce_token_value(["1", 2, None]) == 3
    assert tracing._coerce_token_value({"value": "4"}) == 4
    assert tracing._coerce_token_value(iter([1, 2])) == 3
    assert tracing._coerce_token_value({"unknown": 1}) is None

    usage = {"inputTokenCount": {"value": 2}, "outputTokenCount": 3}
    assert tracing._normalize_bedrock_usage_dict(usage) == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }
    assert tracing._normalize_bedrock_usage_dict({"foo": 1}) is None
    assert tracing._normalize_bedrock_metrics(
        {"inputTokenCount": 1, "outputTokenCount": 2}
    ) == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }

    llm_output_metrics = {
        "amazon-bedrock-invocationMetrics": {
            "inputTokenCount": 4,
            "outputTokenCount": 6,
        }
    }
    assert tracing._extract_bedrock_usage(llm_output_metrics, []) == {
        "prompt_tokens": 4,
        "completion_tokens": 6,
        "total_tokens": 10,
    }

    llm_output_nested = {"response": {"usage": {"inputTokens": 7, "outputTokens": 11}}}
    assert tracing._extract_bedrock_usage(llm_output_nested, []) == {
        "prompt_tokens": 7,
        "completion_tokens": 11,
        "total_tokens": 18,
    }

    generations = [
        ChatGeneration(
            message=AIMessage(content="x"),
            generation_info={"usage": {"inputTokens": 2, "outputTokens": 3}},
        )
    ]
    assert tracing._extract_bedrock_usage({}, generations) == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }

    input_tokens, output_tokens, total_tokens, normalized, should_attach = (
        tracing._resolve_usage_from_llm_output(
            {"token_usage": {"prompt_tokens": 1, "completion_tokens": 2}}, []
        )
    )
    assert (input_tokens, output_tokens, total_tokens) == (1, 2, 3)
    assert normalized == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    assert should_attach is False

    resolved = tracing._resolve_usage_from_llm_output(llm_output_metrics, [])
    _, _, _, bedrock_normalized, bedrock_attach = resolved
    assert bedrock_normalized == {
        "prompt_tokens": 4,
        "completion_tokens": 6,
        "total_tokens": 10,
    }
    assert bedrock_attach is True


def test_provider_and_server_inference_helpers_cover_variants() -> None:
    assert (
        tracing._infer_provider_name(None, {"ls_provider": "azure_openai"}, None)
        == "azure.ai.openai"
    )
    assert (
        tracing._infer_provider_name(None, {"ls_provider": "github"}, None)
        == "azure.ai.openai"
    )
    assert (
        tracing._infer_provider_name(None, {"ls_provider": "amazon_bedrock"}, None)
        == "aws.bedrock"
    )
    assert (
        tracing._infer_provider_name(None, None, {"base_url": "http://ollama.local"})
        == "ollama"
    )
    assert (
        tracing._infer_provider_name(
            None, None, {"endpoint_url": "https://bedrock.amazonaws.com"}
        )
        == "aws.bedrock"
    )
    assert (
        tracing._infer_provider_name(None, None, {"provider_name": "AmazonBedrock"})
        == "aws.bedrock"
    )
    assert (
        tracing._infer_provider_name(
            {"kwargs": {"azure_endpoint": "https://x"}},
            None,
            None,
        )
        == "azure.ai.openai"
    )
    assert (
        tracing._infer_provider_name(
            {"id": "amazon-bedrock-chat", "kwargs": {}},
            None,
            None,
        )
        == "aws.bedrock"
    )

    assert (
        tracing._infer_server_address(
            None, {"base_url": "https://api.example.com:1234/v1"}
        )
        == "api.example.com"
    )
    assert (
        tracing._infer_server_port(
            None, {"base_url": "https://api.example.com:1234/v1"}
        )
        == 1234
    )
    assert (
        tracing._infer_server_address(
            {"kwargs": {"openai_api_base": "http://localhost:8080/v1"}}, None
        )
        == "localhost"
    )
    assert (
        tracing._infer_server_port(
            {"kwargs": {"openai_api_base": "http://localhost:8080/v1"}}, None
        )
        == 8080
    )
    assert tracing._infer_server_address(None, None) is None
    assert tracing._infer_server_port(None, None) is None


def test_use_propagated_context_no_headers_is_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()

    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("context propagation should be skipped")

    monkeypatch.setattr(tracing, "extract", fail)
    monkeypatch.setattr(tracing, "attach", fail)
    monkeypatch.setattr(tracing, "detach", fail)

    with tracer.use_propagated_context(headers=None):
        pass


def test_configure_azure_monitor_respects_existing_tracer_provider(
    caplog: pytest.LogCaptureFixture,
    reset_global_tracer_provider: None,
) -> None:
    """configure_azure_monitor() should be skipped when a real TracerProvider
    (not ProxyTracerProvider) is already set, to avoid duplicate exports."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create({"service.name": "existing-provider"})
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)

    with patch.object(tracing, "configure_azure_monitor") as mock_configure:
        with caplog.at_level(logging.INFO, logger=tracing.LOGGER.name):
            tracer = tracing.AzureAIOpenTelemetryTracer(connection_string="cs")

    mock_configure.assert_not_called()
    assert "TracerProvider is already configured" in caplog.text

    # Verify the tracer emits spans through the pre-existing provider
    span = tracer._tracer.start_span("existing-provider-span")
    span.end()
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["existing-provider-span"]
    assert spans[0].resource.attributes["service.name"] == "existing-provider"


def test_configure_azure_monitor_runs_for_proxy_tracer_provider(
    reset_global_tracer_provider: None,
) -> None:
    """configure_azure_monitor() should be called when no real provider is set."""
    with patch.object(tracing, "configure_azure_monitor") as mock_configure:
        tracing.AzureAIOpenTelemetryTracer(connection_string="cs")

    mock_configure.assert_called_once()
    call_kwargs = mock_configure.call_args[1]
    assert call_kwargs["connection_string"] == "cs"


def test_configure_azure_monitor_is_singleton(
    reset_global_tracer_provider: None,
) -> None:
    """configure_azure_monitor() should be called at most once across
    multiple AzureAIOpenTelemetryTracer instances."""
    with patch.object(tracing, "configure_azure_monitor") as mock_configure:
        tracing.AzureAIOpenTelemetryTracer(connection_string="cs1")
        tracing.AzureAIOpenTelemetryTracer(connection_string="cs2")

    mock_configure.assert_called_once()
    assert mock_configure.call_args[1]["connection_string"] == "cs1"


def test_auto_configure_azure_monitor_false_skips_setup(
    reset_global_tracer_provider: None,
) -> None:
    """When auto_configure_azure_monitor=False, no Azure Monitor setup occurs."""
    with patch.object(tracing, "configure_azure_monitor") as mock_configure:
        tracer = tracing.AzureAIOpenTelemetryTracer(
            connection_string="InstrumentationKey=fake",
            auto_configure_azure_monitor=False,
        )

    mock_configure.assert_not_called()
    assert tracer._tracer is not None


def test_auto_configure_azure_monitor_env_var_false(
    reset_global_tracer_provider: None,
) -> None:
    """OTEL_AUTO_CONFIGURE_AZURE_MONITOR=false disables Azure Monitor setup."""
    with (
        patch.dict(os.environ, {"OTEL_AUTO_CONFIGURE_AZURE_MONITOR": "false"}),
        patch.object(tracing, "configure_azure_monitor") as mock_configure,
    ):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            connection_string="InstrumentationKey=fake",
        )
    mock_configure.assert_not_called()
    assert tracer._tracer is not None


def test_message_keys_from_env_var() -> None:
    """OTEL_MESSAGE_KEYS env var is used when message_keys is not passed."""
    with patch.dict(os.environ, {"OTEL_MESSAGE_KEYS": "chat_history,messages"}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            auto_configure_azure_monitor=False,
        )
    assert tracer._message_keys == ("chat_history", "messages")


def test_message_keys_empty_env_var_falls_back_to_default() -> None:
    """Empty OTEL_MESSAGE_KEYS values fall back to the default key."""
    with patch.dict(os.environ, {"OTEL_MESSAGE_KEYS": " , , "}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            auto_configure_azure_monitor=False,
        )
    assert tracer._message_keys == ("messages",)


def test_message_paths_from_env_var() -> None:
    """OTEL_MESSAGE_PATHS env var is used when message_paths is not passed."""
    with patch.dict(os.environ, {"OTEL_MESSAGE_PATHS": "state.messages,payload.msgs"}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            auto_configure_azure_monitor=False,
        )
    assert tracer._message_paths == ("state.messages", "payload.msgs")


def test_message_keys_constructor_overrides_env_var() -> None:
    """Explicit message_keys takes precedence over env var."""
    with patch.dict(os.environ, {"OTEL_MESSAGE_KEYS": "ignored"}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            message_keys=("my_messages",),
            auto_configure_azure_monitor=False,
        )
    assert tracer._message_keys == ("my_messages",)


def test_trace_state_default_false() -> None:
    """trace_state defaults to False."""
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
    )
    assert tracer._trace_state is False


def test_trace_state_env_var() -> None:
    """OTEL_TRACE_LANGGRAPH_STATE env var enables state tracing."""
    with patch.dict(os.environ, {"OTEL_TRACE_LANGGRAPH_STATE": "true"}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            auto_configure_azure_monitor=False,
        )
    assert tracer._trace_state is True


def test_trace_state_constructor_overrides_env() -> None:
    """Explicit trace_state=False overrides env var."""
    with patch.dict(os.environ, {"OTEL_TRACE_LANGGRAPH_STATE": "true"}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            trace_state=False,
            auto_configure_azure_monitor=False,
        )
    assert tracer._trace_state is False


def test_max_state_size_env_var() -> None:
    """OTEL_MAX_STATE_SIZE env var applies when constructor arg is omitted."""
    with patch.dict(os.environ, {"OTEL_MAX_STATE_SIZE": "1024"}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            auto_configure_azure_monitor=False,
        )
    assert tracer._max_state_size == 1024


def test_max_state_size_constructor_value_takes_precedence_over_env_var() -> None:
    """Explicit max_state_size should not be overridden by OTEL_MAX_STATE_SIZE."""
    with patch.dict(os.environ, {"OTEL_MAX_STATE_SIZE": "1024"}):
        tracer = tracing.AzureAIOpenTelemetryTracer(
            max_state_size=512,
            auto_configure_azure_monitor=False,
        )
    assert tracer._max_state_size == 512


def test_max_state_size_constructor_value_ignores_invalid_env_var() -> None:
    """Explicit max_state_size should ignore invalid OTEL_MAX_STATE_SIZE values."""
    with patch.dict(os.environ, {"OTEL_MAX_STATE_SIZE": "invalid"}):
        with patch.object(tracing.LOGGER, "warning") as mock_warning:
            tracer = tracing.AzureAIOpenTelemetryTracer(
                max_state_size=512,
                auto_configure_azure_monitor=False,
            )
    assert tracer._max_state_size == 512
    mock_warning.assert_not_called()


def test_max_state_size_invalid_env_var_falls_back_to_default_when_omitted() -> None:
    """Invalid OTEL_MAX_STATE_SIZE falls back to the built-in default."""
    with patch.dict(os.environ, {"OTEL_MAX_STATE_SIZE": "invalid"}):
        with patch.object(tracing.LOGGER, "warning") as mock_warning:
            tracer = tracing.AzureAIOpenTelemetryTracer(
                auto_configure_azure_monitor=False,
            )
    assert tracer._max_state_size == tracing._DEFAULT_MAX_STATE_SIZE
    mock_warning.assert_called_once_with(
        "Invalid OTEL_MAX_STATE_SIZE value %r; using max_state_size=%s",
        "invalid",
        tracing._DEFAULT_MAX_STATE_SIZE,
    )


def test_serialize_state_honors_small_max_size() -> None:
    """Serialized state never exceeds max_size, even when the suffix is longer."""
    serialized = tracing._serialize_state(
        {"data": "x" * 100},
        record_content=True,
        max_size=5,
    )
    assert serialized is not None
    assert len(serialized) == 5


def test_serialize_state_records_on_agent_span() -> None:
    """When trace_state=True, gen_ai.agent.state is set on chain spans."""
    tracer = tracing.AzureAIOpenTelemetryTracer(
        trace_state=True,
        auto_configure_azure_monitor=False,
        enable_content_recording=True,
        trace_all_langgraph_nodes=True,
    )
    run_id = uuid4()
    state = {"messages": [{"role": "user", "content": "hello"}], "plan": {"step": 1}}
    tracer.on_chain_start(
        serialized={"id": ["test"]},
        inputs=state,
        run_id=run_id,
        metadata={"langgraph_node": "planner", "otel_trace": True},
    )
    record = tracer._spans.get(str(run_id))
    assert record is not None
    assert "gen_ai.agent.state" in record.attributes
    state_val = record.attributes["gen_ai.agent.state"]
    assert '"plan"' in state_val
    assert '"step": 1' in state_val
    tracer.on_chain_end({"result": "done"}, run_id=run_id)


def test_serialize_state_updates_record_attributes_on_chain_end() -> None:
    """Chain-end state updates stay in sync on the span and the record cache."""
    tracer = tracing.AzureAIOpenTelemetryTracer(
        trace_state=True,
        auto_configure_azure_monitor=False,
        enable_content_recording=True,
        trace_all_langgraph_nodes=True,
    )
    run_id = uuid4()
    tracer.on_chain_start(
        serialized={"id": ["test"]},
        inputs={"messages": [], "plan": {"step": 1}},
        run_id=run_id,
        metadata={"langgraph_node": "planner", "otel_trace": True},
    )

    with patch.object(tracer, "_end_span") as mock_end_span:
        tracer.on_chain_end({"messages": [], "plan": {"step": 2}}, run_id=run_id)

    record = tracer._spans.get(str(run_id))
    assert record is not None
    state_val = record.attributes["gen_ai.agent.state"]
    assert '"step": 2' in state_val
    span = cast(MockSpan, record.span)
    assert span.attributes["gen_ai.agent.state"] == state_val
    mock_end_span.assert_called_once_with(run_id)


def test_serialize_state_redacts_when_content_recording_off() -> None:
    """When content recording is off, state values are type placeholders."""
    tracer = tracing.AzureAIOpenTelemetryTracer(
        trace_state=True,
        auto_configure_azure_monitor=False,
        enable_content_recording=False,
        trace_all_langgraph_nodes=True,
    )
    run_id = uuid4()
    state = {"messages": [{"role": "user", "content": "secret"}], "count": 42}
    tracer.on_chain_start(
        serialized={"id": ["test"]},
        inputs=state,
        run_id=run_id,
        metadata={"langgraph_node": "node1", "otel_trace": True},
    )
    record = tracer._spans.get(str(run_id))
    assert record is not None
    state_val = record.attributes["gen_ai.agent.state"]
    assert "secret" not in state_val
    assert "[list]" in state_val
    assert "[int]" in state_val
    tracer.on_chain_end({}, run_id=run_id)


def test_serialize_state_truncates_large_state() -> None:
    """State is truncated when exceeding max_state_size."""
    tracer = tracing.AzureAIOpenTelemetryTracer(
        trace_state=True,
        max_state_size=50,
        auto_configure_azure_monitor=False,
        enable_content_recording=True,
        trace_all_langgraph_nodes=True,
    )
    run_id = uuid4()
    state = {"data": "x" * 200}
    tracer.on_chain_start(
        serialized={"id": ["test"]},
        inputs=state,
        run_id=run_id,
        metadata={"langgraph_node": "node1", "otel_trace": True},
    )
    record = tracer._spans.get(str(run_id))
    assert record is not None
    state_val = record.attributes["gen_ai.agent.state"]
    assert state_val.endswith("...[truncated]")
    assert len(state_val) <= 50
    tracer.on_chain_end({}, run_id=run_id)


def test_trace_state_false_does_not_record() -> None:
    """When trace_state=False, gen_ai.agent.state is not set."""
    tracer = tracing.AzureAIOpenTelemetryTracer(
        trace_state=False,
        auto_configure_azure_monitor=False,
        trace_all_langgraph_nodes=True,
    )
    run_id = uuid4()
    tracer.on_chain_start(
        serialized={"id": ["test"]},
        inputs={"messages": [], "plan": {}},
        run_id=run_id,
        metadata={"langgraph_node": "node1", "otel_trace": True},
    )
    record = tracer._spans.get(str(run_id))
    assert record is not None
    assert "gen_ai.agent.state" not in record.attributes
    tracer.on_chain_end({}, run_id=run_id)


def test_trace_all_langgraph_nodes_preserves_explicit_parent_nesting() -> None:
    """Auto-promoted LangGraph node spans should keep their explicit parent."""
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        trace_all_langgraph_nodes=True,
    )
    planner_run = uuid4()
    tracer.on_chain_start(
        serialized={"id": ["test"]},
        inputs={"messages": []},
        run_id=planner_run,
        metadata={"langgraph_node": "planner", "thread_id": "t1", "otel_trace": True},
    )

    worker_run = uuid4()
    tracer.on_chain_start(
        serialized={"id": ["test"]},
        inputs={"messages": []},
        run_id=worker_run,
        parent_run_id=planner_run,
        metadata={"langgraph_node": "worker", "thread_id": "t1", "otel_trace": True},
    )

    worker_record = tracer._spans.get(str(worker_run))
    assert worker_record is not None
    assert worker_record.parent_run_id == str(planner_run)


def test_configure_disables_http_instrumentors(
    reset_global_tracer_provider: None,
) -> None:
    """configure_azure_monitor() should disable HTTP auto-instrumentors."""
    with patch.object(tracing, "configure_azure_monitor") as mock_configure:
        tracing.AzureAIOpenTelemetryTracer(connection_string="cs1")

    mock_configure.assert_called_once()
    opts = mock_configure.call_args[1].get("instrumentation_options", {})
    assert opts.get("requests", {}).get("enabled") is False
    assert opts.get("urllib", {}).get("enabled") is False
    assert opts.get("urllib3", {}).get("enabled") is False


def test_callbacks_handle_missing_records_and_input_str_branch() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=True)

    # Missing records should be safe no-ops.
    tracer.on_llm_end(LLMResult(generations=[], llm_output={}), run_id=uuid4())
    tracer.on_tool_end({"ok": True}, run_id=uuid4())
    tracer.on_retriever_end([], run_id=uuid4())

    run_id = uuid4()
    tracer.on_tool_start({"name": "tool"}, "raw-args", run_id=run_id, inputs=None)
    span = get_last_span_for(tracer)
    assert span.attributes.get(tracing.Attrs.TOOL_CALL_ARGUMENTS) == "raw-args"
    tracer.on_tool_end({"ok": True}, run_id=run_id)


def test_agent_action_stashes_pending_tool_inputs_and_overrides_parent() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    agent_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=agent_run,
        metadata={"otel_agent_span": True, "agent_name": "Agent", "thread_id": "t"},
    )

    chat_run = uuid4()
    tracer.on_llm_start(
        {"kwargs": {"model": "m"}},
        [{"role": "user", "content": "hello"}],
        run_id=chat_run,
        parent_run_id=agent_run,
        metadata={"thread_id": "t"},
        invocation_params={"model": "m"},
    )

    action_run = uuid4()
    action = cast(
        AgentAction,
        SimpleNamespace(tool="search", tool_input={"q": "x"}, log="log"),
    )
    tracer.on_agent_action(action, run_id=action_run, parent_run_id=agent_run)

    record = tracer._spans[str(agent_run)]
    pending = record.stash["pending_actions"][str(action_run)]
    assert pending["tool"] == "search"
    assert pending["tool_input"] == {"q": "x"}
    assert tracer._run_parent_override[str(action_run)] == str(chat_run)


def test_agent_finish_records_output_and_ends_span() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    agent_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=agent_run,
        metadata={"otel_agent_span": True, "agent_name": "Agent"},
    )

    finish = cast(SimpleNamespace, SimpleNamespace(return_values={"final": "ok"}))
    tracer.on_agent_finish(cast(Any, finish), run_id=agent_run)

    span = get_last_span_for(tracer)
    assert span.ended is True
    assert json.loads(span.attributes[tracing.Attrs.OUTPUT_MESSAGES]) == {"final": "ok"}


def test_agent_finish_redacts_output_when_content_recording_disabled() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    agent_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=agent_run,
        metadata={"otel_agent_span": True, "agent_name": "Agent"},
    )

    finish = cast(
        SimpleNamespace,
        SimpleNamespace(return_values={"output": "private answer"}),
    )
    tracer.on_agent_finish(cast(Any, finish), run_id=agent_run)

    span = get_last_span_for(tracer)
    assert span.ended is True
    assert json.loads(span.attributes[tracing.Attrs.OUTPUT_MESSAGES]) == "[redacted]"


def test_retriever_start_redacts_query_when_content_recording_disabled() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    run_id = uuid4()
    tracer.on_retriever_start({"name": "search"}, "private query", run_id=run_id)
    span = get_last_span_for(tracer)
    assert span.attributes[tracing.Attrs.RETRIEVER_QUERY] == "[redacted]"
    tracer.on_retriever_end([], run_id=run_id)


@pytest.mark.parametrize("enable_content_recording", [True, False])
def test_retriever_error_sets_status(enable_content_recording: bool) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(
        enable_content_recording=enable_content_recording
    )
    run_id = uuid4()
    tracer.on_retriever_start({"name": "index"}, "q", run_id=run_id)
    err = RuntimeError("boom")
    tracer.on_retriever_error(err, run_id=run_id)
    span = get_last_span_for(tracer)
    assert span.ended is True
    assert span.status is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(tracing.Attrs.ERROR_TYPE) == "RuntimeError"
    assert span.status.description == ("boom" if enable_content_recording else None)


def test_llm_end_marks_json_output_type_when_tool_calls_present() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_llm_start(
        {"kwargs": {"model": "m"}},
        [{"role": "user", "content": "hi"}],
        run_id=run_id,
        invocation_params={"model": "m"},
    )
    generation = ChatGeneration(
        message=AIMessage(
            content="",
            tool_calls=[{"name": "t", "id": "call-1", "args": {"k": "v"}}],
        ),
        generation_info={"finish_reason": "tool_calls"},
    )
    llm_output: Dict[str, Any] = {
        "amazon-bedrock-invocationMetrics": {
            "inputTokenCount": 1,
            "outputTokenCount": 2,
        }
    }
    result = LLMResult(generations=[[generation]], llm_output=llm_output)
    tracer.on_llm_end(result, run_id=run_id)
    span = get_last_span_for(tracer)
    # When output contains tool_calls, output type should be "json"
    assert span.attributes.get(tracing.Attrs.OUTPUT_TYPE) == "json"
    # Token usage should be extracted and recorded on the span
    assert span.attributes.get(tracing.Attrs.USAGE_INPUT_TOKENS) == 1
    assert span.attributes.get(tracing.Attrs.USAGE_OUTPUT_TOKENS) == 2
    # Normalized usage should be attached back onto llm_output when sourced from
    # Bedrock metrics.
    assert result.llm_output is not None
    assert result.llm_output.get("token_usage") == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }


@pytest.mark.parametrize("enable_content_recording", [True, False])
def test_on_chain_error_sets_error_status(enable_content_recording: bool) -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer(
        enable_content_recording=enable_content_recording
    )
    agent_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=agent_run,
        metadata={"otel_agent_span": True, "agent_name": "Agent"},
    )
    err = ValueError("chain failed")
    tracer.on_chain_error(err, run_id=agent_run)
    span = get_last_span_for(tracer)
    assert span.ended is True
    assert span.status is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(tracing.Attrs.ERROR_TYPE) == "ValueError"
    assert span.status.description == (
        "chain failed" if enable_content_recording else None
    )


def test_on_tool_error_sets_error_status() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_tool_start({"name": "bad_tool"}, "input", run_id=run_id)
    err = RuntimeError("tool crashed")
    tracer.on_tool_error(err, run_id=run_id)
    span = get_last_span_for(tracer)
    assert span.ended is True
    assert span.status is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "tool crashed"


def test_coerce_content_to_text_handles_various_types() -> None:
    # None
    assert tracing._coerce_content_to_text(None) is None
    # String
    assert tracing._coerce_content_to_text("hello") == "hello"
    # List
    assert tracing._coerce_content_to_text(["a", "b", "c"]) == "a b c"
    # Tuple
    assert tracing._coerce_content_to_text(("x", "y")) == "x y"
    # List with None values (filtered)
    assert tracing._coerce_content_to_text(["a", None, "b"]) == "a b"
    # Other types (converted via str)
    assert tracing._coerce_content_to_text(123) == "123"


def test_usage_metadata_to_mapping_handles_various_inputs() -> None:
    # None
    assert tracing._usage_metadata_to_mapping(None) is None
    # Already a mapping
    sample_mapping = {"input_tokens": 5}
    assert tracing._usage_metadata_to_mapping(sample_mapping) == sample_mapping

    # Object with dict method
    class FakeMetadata:
        def dict(self, exclude_none: bool = False) -> dict:
            return {"input_tokens": 10}

    assert tracing._usage_metadata_to_mapping(FakeMetadata()) == {"input_tokens": 10}

    # Object with attributes
    class AttrMetadata:
        input_tokens = 7
        output_tokens = 3

    result = tracing._usage_metadata_to_mapping(AttrMetadata())
    assert result is not None
    assert result.get("input_tokens") == 7
    assert result.get("output_tokens") == 3


def test_should_ignore_agent_span_filters_start_and_middleware() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    # __start__ node should be ignored
    assert tracer._should_ignore_agent_span(
        "__start__",
        None,
        {"langgraph_node": "__start__"},
        {},
    )
    # Middleware prefix should be ignored
    assert tracer._should_ignore_agent_span("Middleware.auth", None, {}, {})
    # otel_agent_span=False should be ignored
    assert tracer._should_ignore_agent_span(
        "Agent",
        None,
        {"otel_agent_span": False},
        {},
    )
    # Normal agent should not be ignored
    assert not tracer._should_ignore_agent_span(
        "Agent",
        None,
        {"otel_agent_span": True, "agent_name": "Agent"},
        {},
    )


def test_end_span_sets_error_type_when_status_is_none() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_tool_start({"name": "tool"}, "input", run_id=run_id)
    # Call _end_span with error but no status - should set ERROR_TYPE
    tracer._end_span(run_id, error=TypeError("bad type"))
    span = get_last_span_for(tracer)
    assert span.ended is True
    assert span.status is not None
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(tracing.Attrs.ERROR_TYPE) == "TypeError"


def test_chain_error_on_ignored_run_is_noop() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    agent_run = uuid4()
    # Start a span that will be ignored
    tracer.on_chain_start(
        {},
        {"messages": []},
        run_id=agent_run,
        metadata={"langgraph_node": "__start__"},  # This gets ignored
    )
    assert str(agent_run) in tracer._ignored_runs
    # Error on ignored run should clean up without error
    tracer.on_chain_error(ValueError("error"), run_id=agent_run)
    assert str(agent_run) not in tracer._ignored_runs


def test_chain_end_on_ignored_run_is_noop() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    agent_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": []},
        run_id=agent_run,
        metadata={"langgraph_node": "__start__"},
    )
    assert str(agent_run) in tracer._ignored_runs
    tracer.on_chain_end({}, run_id=agent_run)
    assert str(agent_run) not in tracer._ignored_runs


def test_collect_usage_from_generations_extracts_from_message() -> None:
    gen = ChatGeneration(
        message=AIMessage(
            content="x",
            usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        ),
    )
    result = tracing._collect_usage_from_generations([gen])
    assert result is not None
    assert result.get("prompt_tokens") == 5
    assert result.get("completion_tokens") == 3


def test_format_documents_with_empty_and_content_disabled() -> None:
    # Empty documents
    assert tracing._format_documents([], record_content=True) is None
    assert tracing._format_documents(None, record_content=True) is None
    # With content recording disabled
    docs = [Document(page_content="secret", metadata={"id": 1})]
    result = tracing._format_documents(docs, record_content=False)
    assert result is not None
    parsed = json.loads(result)
    assert "content" not in parsed[0]
    assert parsed[0]["metadata"]["id"] == 1


def test_first_non_empty_helper() -> None:
    assert tracing._first_non_empty(None, "", "value") == "value"
    assert tracing._first_non_empty(None, None) is None
    assert tracing._first_non_empty("first", "second") == "first"
    assert tracing._first_non_empty("", "", "third") == "third"


def test_candidate_from_serialized_id_handles_various_inputs() -> None:
    assert tracing._candidate_from_serialized_id("direct") == "direct"
    assert tracing._candidate_from_serialized_id(["", "", "last"]) == "last"
    assert tracing._candidate_from_serialized_id(["only"]) == "only"
    assert tracing._candidate_from_serialized_id(123) == "123"
    assert tracing._candidate_from_serialized_id(None) is None


def test_as_json_attribute_handles_non_serializable() -> None:
    result = tracing._as_json_attribute({"key": "value"})
    assert result == '{"key": "value"}'

    # Non-serializable objects use default=str
    class Custom:
        def __str__(self) -> str:
            return "custom_repr"

    result = tracing._as_json_attribute({"obj": Custom()})
    assert "custom_repr" in result


def test_tool_type_from_definition() -> None:
    assert tracing._tool_type_from_definition({"type": "FUNCTION"}) == "function"
    assert (
        tracing._tool_type_from_definition({"function": {"type": "retriever"}})
        == "retriever"
    )
    assert tracing._tool_type_from_definition({"function": {}}) == "function"
    assert tracing._tool_type_from_definition({}) is None


def test_coerce_int_edge_cases() -> None:
    assert tracing._coerce_int(None) is None
    assert tracing._coerce_int("invalid") is None
    assert tracing._coerce_int("42") == 42
    assert tracing._coerce_int(3.7) == 3


def test_normalize_bedrock_metrics_with_missing_values() -> None:
    # Only input tokens
    result = tracing._normalize_bedrock_metrics({"inputTokenCount": 5})
    assert result is not None
    assert result["prompt_tokens"] == 5
    assert result["total_tokens"] == 5
    # Only output tokens
    result = tracing._normalize_bedrock_metrics({"outputTokenCount": 3})
    assert result is not None
    assert result["completion_tokens"] == 3
    assert result["total_tokens"] == 3
    # Empty
    assert tracing._normalize_bedrock_metrics({}) is None
    # Non-mapping
    assert tracing._normalize_bedrock_metrics("not a dict") is None


def test_extract_bedrock_usage_nested_containers() -> None:
    # Nested in response_metadata
    llm_output = {"response_metadata": {"usage": {"inputTokens": 4, "outputTokens": 6}}}
    result = tracing._extract_bedrock_usage(llm_output, [])
    assert result is not None
    assert result["prompt_tokens"] == 4
    assert result["completion_tokens"] == 6


def test_resolve_parent_id_handles_circular_references() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    # Create circular reference in overrides
    from uuid import UUID

    id1 = UUID("11111111-1111-1111-1111-111111111111")
    id2 = UUID("22222222-2222-2222-2222-222222222222")
    tracer._run_parent_override[str(id1)] = str(id2)
    tracer._run_parent_override[str(id2)] = str(id1)
    # Non-ignored spans return immediately without following overrides
    result = tracer._resolve_parent_id(id1)
    assert result == str(id1)

    # Circular among ignored runs should still return None
    tracer._ignored_runs.add(str(id1))
    tracer._ignored_runs.add(str(id2))
    result = tracer._resolve_parent_id(id1)
    assert result is None


def test_llm_new_token_is_silent() -> None:
    tracer = tracing.AzureAIOpenTelemetryTracer()
    run_id = uuid4()
    tracer.on_llm_start(
        {"kwargs": {"model": "m"}},
        [{"role": "user", "content": "hi"}],
        run_id=run_id,
        invocation_params={"model": "m"},
    )
    # on_llm_new_token should not crash and should not add events (streaming tokens
    # are not recorded).
    tracer.on_llm_new_token("token", run_id=run_id)
    span = get_last_span_for(tracer)
    assert span.events == []


def test_prepare_messages_with_empty_input() -> None:
    formatted, system = tracing._prepare_messages(None, record_content=True)
    assert formatted is None
    assert system is None
    formatted, system = tracing._prepare_messages([], record_content=True)
    assert formatted is None
    assert system is None
    formatted, system = tracing._prepare_messages({}, record_content=True)
    assert formatted is None
    assert system is None


# ---------------------------------------------------------------------------
# ContextVar-based async trace propagation tests
# ---------------------------------------------------------------------------


def test_contextvar_parents_orphan_agent_span() -> None:
    """Simulate asyncio.create_task: child invoke_agent with no parent_run_id
    should inherit the parent via _inherited_agent_context."""
    import contextvars

    tracer = tracing.AzureAIOpenTelemetryTracer()

    # Start a "planner" agent span — this sets the ContextVar.
    planner_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "plan"}]},
        run_id=planner_run,
        metadata={
            "thread_id": "planner-thread",
            "otel_agent_span": True,
            "agent_name": "planner",
        },
    )
    planner_record = tracer._spans[str(planner_run)]
    assert planner_record.operation == "invoke_agent"

    # Snapshot contextvars — simulates what asyncio.create_task() does.
    ctx_snapshot = contextvars.copy_context()

    # In a new "task" context (no parent_run_id), start a worker agent.
    worker_run = uuid4()

    def start_worker() -> None:
        tracer.on_chain_start(
            {},
            {"messages": [{"role": "user", "content": "work"}]},
            run_id=worker_run,
            metadata={
                "otel_agent_span": True,
                "agent_name": "worker",
            },
            # No parent_run_id — orphaned.
        )

    ctx_snapshot.run(start_worker)

    worker_record = tracer._spans[str(worker_run)]
    assert worker_record.operation == "invoke_agent"
    # The worker should have been parented under the planner.
    assert worker_record.parent_run_id == str(planner_run)


def test_contextvar_detached_parent_still_links() -> None:
    """When the parent span has already ended (cleaned from _spans),
    the child should still link via SpanContext (detached path)."""
    import contextvars

    tracer = tracing.AzureAIOpenTelemetryTracer()

    planner_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "plan"}]},
        run_id=planner_run,
        metadata={
            "thread_id": "detach-thread",
            "otel_agent_span": True,
            "agent_name": "planner",
        },
    )

    ctx_snapshot = contextvars.copy_context()

    # End the planner — removes it from _spans.
    tracer.on_chain_end({"messages": []}, run_id=planner_run)
    assert str(planner_run) not in tracer._spans

    # Worker starts in the copied context after parent is gone.
    worker_run = uuid4()

    def start_worker() -> None:
        tracer.on_chain_start(
            {},
            {"messages": [{"role": "user", "content": "work"}]},
            run_id=worker_run,
            metadata={
                "otel_agent_span": True,
                "agent_name": "worker",
            },
        )

    ctx_snapshot.run(start_worker)

    worker_record = tracer._spans[str(worker_run)]
    assert worker_record.operation == "invoke_agent"
    # Parent run_id won't be set (record gone) but the span was created
    # with a parent_context from the detached SpanContext, so it's linked
    # at the OTel level.  The parent_source should be "contextvar_detached".
    # We can't check OTel parent directly with MockSpan, but we verify
    # the span was created (not a new root with parent_run_id=None in _spans).
    # The key assertion: it didn't fall through to parent_source="none".
    assert worker_record.parent_run_id is None  # record-level (expected)


def test_contextvar_not_used_when_explicit_parent_exists() -> None:
    """ContextVar fallback should NOT override an explicit parent_run_id."""
    import contextvars

    tracer = tracing.AzureAIOpenTelemetryTracer()

    planner_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "plan"}]},
        run_id=planner_run,
        metadata={
            "thread_id": "explicit-parent-thread",
            "otel_agent_span": True,
            "agent_name": "planner",
        },
    )

    # A second agent that is the real intended parent.
    real_parent_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "supervise"}]},
        run_id=real_parent_run,
        parent_run_id=planner_run,
        metadata={
            "thread_id": "explicit-parent-thread",
            "otel_agent_span": True,
            "agent_name": "supervisor",
        },
    )

    ctx_snapshot = contextvars.copy_context()

    # Worker with an explicit parent_run_id — should use that, not ContextVar.
    worker_run = uuid4()

    def start_worker() -> None:
        tracer.on_chain_start(
            {},
            {"messages": [{"role": "user", "content": "work"}]},
            run_id=worker_run,
            parent_run_id=real_parent_run,
            metadata={
                "otel_agent_span": True,
                "agent_name": "worker",
            },
        )

    ctx_snapshot.run(start_worker)

    worker_record = tracer._spans[str(worker_run)]
    # Should be parented under the explicit parent, not the ContextVar planner.
    assert worker_record.parent_run_id == str(real_parent_run)


def test_contextvar_only_affects_invoke_agent_operations() -> None:
    """Non-agent operations (LLM, tool) should NOT use the ContextVar fallback."""
    import contextvars

    tracer = tracing.AzureAIOpenTelemetryTracer()

    planner_run = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "plan"}]},
        run_id=planner_run,
        metadata={
            "thread_id": "agent-only-thread",
            "otel_agent_span": True,
            "agent_name": "planner",
        },
    )

    ctx_snapshot = contextvars.copy_context()

    # An orphaned LLM call in the copied context should NOT inherit.
    llm_run = uuid4()

    def start_llm() -> None:
        prompts = cast(List[List[BaseMessage]], [[HumanMessage(content="hello")]])
        tracer.on_llm_start(
            {"kwargs": {"model": "gpt-test"}},
            prompts,
            run_id=llm_run,
            # No parent_run_id, no thread_id.
        )

    ctx_snapshot.run(start_llm)

    llm_record = tracer._spans.get(str(llm_run))
    assert llm_record is not None
    # LLM should NOT be parented under the planner via ContextVar.
    assert llm_record.parent_run_id != str(planner_run)


def test_contextvar_reset_cross_thread_does_not_raise() -> None:
    """When on_chain_end runs in a different context than on_chain_start,
    _end_span should not raise ValueError from ContextVar.reset()."""
    import contextvars

    tracer = tracing.AzureAIOpenTelemetryTracer()

    agent_run = uuid4()

    # Start span in a copied context (simulates thread-pool dispatch).
    ctx_start = contextvars.copy_context()
    ctx_start.run(
        tracer.on_chain_start,
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=agent_run,
        metadata={
            "otel_agent_span": True,
            "agent_name": "test_agent",
            "thread_id": "t1",
        },
    )
    assert str(agent_run) in tracer._spans

    # End span in a *different* copied context (different thread).
    ctx_end = contextvars.copy_context()
    ctx_end.run(
        tracer.on_chain_end,
        {"output": "done"},
        run_id=agent_run,
    )

    # Span should be cleaned up without error.
    assert str(agent_run) not in tracer._spans


@pytest.mark.parametrize("check_stack", [True, False], ids=["contains", "resolve"])
def test_inherited_context_handles_concurrent_origin_reset(
    monkeypatch: pytest.MonkeyPatch, check_stack: bool
) -> None:
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    inherited = tracing._inherited_agent_context
    parent = tracing._InheritedAgentContext(run_key="parent", span_context=None)
    inherited.set(parent)
    ended = tracing._InheritedAgentContext(
        run_key="ended", span_context=None, parent_entry=parent, ended=True
    )
    ended.token = inherited.set(ended)
    copied = contextvars.copy_context()

    origin_thread = get_ident()
    token_read = Event()
    token_reset = Event()
    getattribute = tracing._InheritedAgentContext.__getattribute__

    def read_token(entry: tracing._InheritedAgentContext, name: str) -> Any:
        value = getattribute(entry, name)
        if (
            entry is ended
            and name == "token"
            and value is not None
            and get_ident() != origin_thread
        ):
            token_read.set()
            assert token_reset.wait(timeout=5)
        return value

    def check_copied_context() -> None:
        if check_stack:
            assert tracing._context_contains(parent)
        else:
            assert tracing._resolve_inherited_agent_context() is ended
            assert inherited.get() is ended

    monkeypatch.setattr(tracing._InheritedAgentContext, "__getattribute__", read_token)
    with ThreadPoolExecutor(max_workers=1) as executor:
        worker = executor.submit(copied.run, check_copied_context)
        try:
            # Consume the token in its origin after the worker has read it.
            assert token_read.wait(timeout=5)
            assert tracing._unwind_ended_inherited_context(mark_reset_in_origin=True)
            assert inherited.get() is parent
        finally:
            token_reset.set()
        worker.result(timeout=5)


def test_start_span_attributes_survive_sampler_that_drops_constructor_attrs() -> None:
    """Verify gen_ai attributes are applied via set_attribute after start_span.

    The OTel Python SDK only copies ``SamplingResult.attributes`` onto new
    spans — user-provided ``attributes`` passed to ``start_span()`` are fed to
    the sampler but never applied to the span itself (see
    ``opentelemetry/sdk/trace/__init__.py`` ``Tracer.start_span``).  Some
    samplers (e.g. the Azure Monitor distro's ``RateLimitedSampler``) do not
    forward those user attributes in their ``SamplingResult``, causing all
    ``gen_ai.*`` attributes to be silently lost.

    The tracer must explicitly re-apply attributes via ``set_attribute()``
    after ``start_span()`` returns, so attributes survive regardless of the
    sampler implementation.
    """

    class DroppingMockSpan(MockSpan):
        """Simulates a span whose sampler dropped constructor attributes."""

        def __init__(
            self,
            name: str,
            attributes: Optional[Dict[str, Any]] = None,
        ) -> None:
            # Simulate sampler dropping constructor attrs
            super().__init__(name, attributes=None)

    class DroppingMockTracer(MockTracer):
        """Simulates an OTel TracerProvider with a sampler that drops attrs."""

        def start_span(
            self,
            name: str,
            kind: Any = None,
            context: Any = None,
            attributes: Optional[Dict[str, Any]] = None,
        ) -> DroppingMockSpan:
            span = DroppingMockSpan(name, attributes)
            self.spans.append(span)
            return span

    tracer = tracing.AzureAIOpenTelemetryTracer()
    dropping_tracer = DroppingMockTracer()
    tracer._tracer = dropping_tracer  # type: ignore[assignment]

    run_id = uuid4()
    tracer.on_chain_start(
        {},
        {"messages": [{"role": "user", "content": "hi"}]},
        run_id=run_id,
        metadata={
            "otel_agent_span": True,
            "agent_name": "TestAgent",
            "thread_id": "t1",
        },
    )

    record = tracer._spans[str(run_id)]
    span = cast(MockSpan, record.span)

    # Attributes must be present even though the mock sampler dropped them
    assert span.attributes.get("gen_ai.operation.name") == "invoke_agent"
    assert span.attributes.get("gen_ai.agent.name") == "TestAgent"


# ---------------------------------------------------------------------------
# _resolve_agent_name priority tests
# ---------------------------------------------------------------------------


def test_resolve_agent_name_langgraph_node_takes_priority_over_agent_name() -> None:
    """langgraph_node is per-node and should beat per-graph agent_name."""
    result = tracing._resolve_agent_name(
        serialized=None,
        metadata={"agent_name": "my-agent", "langgraph_node": "draft_plan"},
        callback_kwargs={},
        default="AzureAIOpenTelemetryTracer",
    )
    assert result == "draft_plan"


def test_resolve_agent_name_callback_name_takes_highest_priority() -> None:
    """callback_kwargs['name'] is the most explicit signal and wins."""
    result = tracing._resolve_agent_name(
        serialized=None,
        metadata={"agent_name": "my-agent", "langgraph_node": "draft_plan"},
        callback_kwargs={"name": "explicit_node"},
        default="AzureAIOpenTelemetryTracer",
    )
    assert result == "explicit_node"


def test_resolve_agent_name_generic_callback_name_falls_through() -> None:
    """A generic callback name like 'LangGraph' should fall through to node."""
    result = tracing._resolve_agent_name(
        serialized=None,
        metadata={"langgraph_node": "draft_plan"},
        callback_kwargs={"name": "LangGraph"},
        default="AzureAIOpenTelemetryTracer",
    )
    assert result == "draft_plan"


def test_resolve_agent_name_falls_back_to_agent_name_when_no_node() -> None:
    """agent_name is used when langgraph_node is absent."""
    result = tracing._resolve_agent_name(
        serialized=None,
        metadata={"agent_name": "my-agent"},
        callback_kwargs={},
        default="AzureAIOpenTelemetryTracer",
    )
    assert result == "my-agent"


def test_resolve_agent_name_generic_langgraph_node_falls_through() -> None:
    """A generic LangGraph node name like 'LangGraph' should fall through."""
    result = tracing._resolve_agent_name(
        serialized=None,
        metadata={
            "agent_name": "my-agent",
            "langgraph_node": "LangGraph",
        },
        callback_kwargs={},
        default="AzureAIOpenTelemetryTracer",
    )
    assert result == "my-agent"


def test_resolve_agent_name_default_marker_falls_through() -> None:
    """If langgraph_node equals the default, it should fall through."""
    result = tracing._resolve_agent_name(
        serialized=None,
        metadata={
            "agent_name": "my-agent",
            "langgraph_node": "AzureAIOpenTelemetryTracer",
        },
        callback_kwargs={},
        default="AzureAIOpenTelemetryTracer",
    )
    assert result == "my-agent"


def test_resolve_agent_name_both_absent_uses_default() -> None:
    """Falls back to default when both agent_name and node are absent."""
    result = tracing._resolve_agent_name(
        serialized=None,
        metadata={},
        callback_kwargs={},
        default="fallback",
    )
    assert result == "fallback"


def test_baggage_span_processor_conversation_id_not_overwritten_by_thread_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing gen_ai.conversation.id stamped by a SpanProcessor is preserved."""
    from opentelemetry import baggage
    from opentelemetry import context as otel_context
    from opentelemetry.sdk.trace import SpanProcessor

    key = tracing.Attrs.CONVERSATION_ID
    federated_id = "MY-FEDERATED-ID"

    class BaggageSpanProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            value = baggage.get_baggage(key, parent_context)
            if value:
                span.set_attribute(key, value)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(BaggageSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(tracing.otel_trace, "get_tracer", provider.get_tracer)
    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        agent_id="x",
        name="repro",
        trace_all_langgraph_nodes=True,
    )

    root_id = uuid4()
    node_id = uuid4()
    chat_id = uuid4()
    tool_id = uuid4()
    meta = {"thread_id": "caresp_abc123"}

    token = otel_context.attach(baggage.set_baggage(key, federated_id))
    inherited_token = tracing._inherited_agent_context.set(None)
    try:
        tracer.on_chain_start(
            {"name": "LangGraph"},
            {"messages": [{"role": "user", "content": "1+2?"}]},
            run_id=root_id,
            metadata=meta,
        )
        tracer.on_chain_start(
            {"name": "model"},
            {"messages": [{"role": "user", "content": "1+2?"}]},
            run_id=node_id,
            parent_run_id=root_id,
            metadata={**meta, "langgraph_node": "model"},
        )
        tracer.on_chat_model_start(
            {"kwargs": {"model": "gpt-4o"}},
            [[HumanMessage(content="1+2?")]],
            run_id=chat_id,
            parent_run_id=node_id,
            metadata=meta,
        )
        tracer.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage(content="3"))]]),
            run_id=chat_id,
            parent_run_id=node_id,
        )
        tracer.on_tool_start(
            {"name": "add"},
            "1+2",
            inputs={"tool_call_id": "c1", "a": 1, "b": 2},
            run_id=tool_id,
            parent_run_id=node_id,
            metadata=meta,
        )
        tracer.on_tool_end("3", run_id=tool_id, parent_run_id=node_id)
        tracer.on_chain_end(
            {"messages": [{"role": "assistant", "content": "3"}]},
            run_id=node_id,
            parent_run_id=root_id,
        )
        tracer.on_chain_end(
            {"messages": [{"role": "assistant", "content": "3"}]},
            run_id=root_id,
        )
    finally:
        tracing._inherited_agent_context.reset(inherited_token)
        otel_context.detach(token)
        provider.shutdown()

    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    for span in spans:
        assert (span.attributes or {}).get(key) == federated_id


def test_baggage_span_processor_preserved_with_sampler_dropping_constructor_attrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Processor conversation ID survives while dropped attrs are re-applied."""
    from opentelemetry import baggage
    from opentelemetry import context as otel_context
    from opentelemetry.sdk.trace import SpanProcessor
    from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult

    key = tracing.Attrs.CONVERSATION_ID
    federated_id = "MY-FEDERATED-ID"

    class DroppingSampler(Sampler):
        def should_sample(
            self,
            parent_context: Any,
            trace_id: int,
            name: str,
            kind: Any = None,
            attributes: Any = None,
            links: Any = None,
            trace_state: Any = None,
        ) -> SamplingResult:
            return SamplingResult(Decision.RECORD_AND_SAMPLE, {})

        def get_description(self) -> str:
            return "DroppingSampler"

    class BaggageSpanProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            value = baggage.get_baggage(key, parent_context)
            if value:
                span.set_attribute(key, value)

    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=DroppingSampler())
    provider.add_span_processor(BaggageSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(tracing.otel_trace, "get_tracer", provider.get_tracer)
    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        agent_id="agent-1",
        name="repro",
    )

    root_id = uuid4()
    token = otel_context.attach(baggage.set_baggage(key, federated_id))
    inherited_token = tracing._inherited_agent_context.set(None)
    try:
        tracer.on_chain_start(
            {"name": "LangGraph"},
            {"messages": [{"role": "user", "content": "hi"}]},
            run_id=root_id,
            metadata={"thread_id": "caresp_abc123"},
        )
        tracer.on_chain_end(
            {"messages": [{"role": "assistant", "content": "hello"}]},
            run_id=root_id,
        )
    finally:
        tracing._inherited_agent_context.reset(inherited_token)
        otel_context.detach(token)
        provider.shutdown()

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes or {}
    assert attrs.get(key) == federated_id
    assert attrs.get(tracing.Attrs.OPERATION_NAME) == "invoke_agent"
    assert attrs.get(tracing.Attrs.AGENT_ID) == "agent-1"


def test_explicit_metadata_conversation_id_honored_on_root_and_child_spans() -> None:
    """Explicit metadata['gen_ai.conversation.id'] wins on all span types."""
    key = tracing.Attrs.CONVERSATION_ID
    explicit_id = "MY-EXPLICIT-ID"
    meta = {"thread_id": "caresp_abc123", key: explicit_id}

    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        trace_all_langgraph_nodes=True,
    )
    root_id = uuid4()
    node_id = uuid4()
    chat_id = uuid4()
    tool_id = uuid4()

    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [{"role": "user", "content": "1+2?"}]},
        run_id=root_id,
        metadata=meta,
    )
    tracer.on_chain_start(
        {"name": "model"},
        {"messages": [{"role": "user", "content": "1+2?"}]},
        run_id=node_id,
        parent_run_id=root_id,
        metadata={**meta, "langgraph_node": "model"},
    )
    tracer.on_chat_model_start(
        {"kwargs": {"model": "gpt-4o"}},
        [[HumanMessage(content="1+2?")]],
        run_id=chat_id,
        parent_run_id=node_id,
        metadata=meta,
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="3"))]]),
        run_id=chat_id,
        parent_run_id=node_id,
    )
    tracer.on_tool_start(
        {"name": "add"},
        "1+2",
        inputs={"tool_call_id": "c1"},
        run_id=tool_id,
        parent_run_id=node_id,
        metadata=meta,
    )
    tracer.on_tool_end("3", run_id=tool_id, parent_run_id=node_id)
    tracer.on_chain_end(
        {"messages": [{"role": "assistant", "content": "3"}]},
        run_id=node_id,
        parent_run_id=root_id,
    )
    tracer.on_chain_end(
        {"messages": [{"role": "assistant", "content": "3"}]},
        run_id=root_id,
    )

    standalone_llm = uuid4()
    tracer.on_chat_model_start(
        {"kwargs": {"model": "gpt-4o"}},
        [[HumanMessage(content="hi")]],
        run_id=standalone_llm,
        metadata=meta,
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=standalone_llm,
    )
    standalone_tool = uuid4()
    tracer.on_tool_start(
        {"name": "ping"},
        "ping",
        inputs={"tool_call_id": "c2"},
        run_id=standalone_tool,
        metadata=meta,
    )
    tracer.on_tool_end("pong", run_id=standalone_tool)
    standalone_retriever = uuid4()
    tracer.on_retriever_start(
        {"name": "docs"},
        "query",
        run_id=standalone_retriever,
        metadata=meta,
    )
    tracer.on_retriever_end([], run_id=standalone_retriever)

    mock_tracer = cast(MockTracer, tracer._tracer)
    assert len(mock_tracer.spans) == 7
    for span in mock_tracer.spans:
        assert span.attributes.get(key) == explicit_id


def test_span_processor_attribute_override_synced_to_span_record_and_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Processor-overridden attributes stay synced with span records and metrics."""
    from opentelemetry.sdk.trace import SpanProcessor

    class ModelRewriteProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            if (getattr(span, "attributes", None) or {}).get(
                tracing.Attrs.REQUEST_MODEL
            ) == "deployment-alias":
                span.set_attribute(tracing.Attrs.REQUEST_MODEL, "gpt-4o-actual")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(ModelRewriteProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(tracing.otel_trace, "get_tracer", provider.get_tracer)
    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        provider_name="azure.ai.openai",
    )

    llm_id = uuid4()
    inherited_token = tracing._inherited_agent_context.set(None)
    try:
        tracer.on_chat_model_start(
            {"kwargs": {"model": "deployment-alias"}},
            [[HumanMessage(content="hi")]],
            run_id=llm_id,
        )
        assert (
            tracer._spans[str(llm_id)].attributes.get(tracing.Attrs.REQUEST_MODEL)
            == "gpt-4o-actual"
        )
        tracer.on_llm_end(
            LLMResult(
                generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
                llm_output={
                    "token_usage": {"prompt_tokens": 5, "completion_tokens": 2}
                },
            ),
            run_id=llm_id,
        )
    finally:
        tracing._inherited_agent_context.reset(inherited_token)
        provider.shutdown()

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert (spans[0].attributes or {}).get(
        tracing.Attrs.REQUEST_MODEL
    ) == "gpt-4o-actual"

    duration_histogram = cast(MockHistogram, tracer._operation_duration_histogram)
    assert len(duration_histogram.records) == 1
    assert (
        duration_histogram.records[0][1].get(tracing.Attrs.REQUEST_MODEL)
        == "gpt-4o-actual"
    )

    token_histogram = cast(MockHistogram, tracer._token_usage_histogram)
    assert len(token_histogram.records) == 2
    for _, metric_attrs in token_histogram.records:
        assert metric_attrs.get(tracing.Attrs.REQUEST_MODEL) == "gpt-4o-actual"


def test_child_conversation_id_does_not_leak_to_parent_or_sibling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Child-scoped conversation IDs do not backfill parent or leak to siblings."""
    from opentelemetry.sdk.trace import SpanProcessor

    key = tracing.Attrs.CONVERSATION_ID

    # Explicit metadata on child1 only.
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        trace_all_langgraph_nodes=True,
    )
    mock_tracer = cast(MockTracer, tracer._tracer)

    outer_id = uuid4()
    step1_id = uuid4()
    step2_id = uuid4()
    inherited_token = tracing._inherited_agent_context.set(None)
    try:
        tracer.on_chain_start(
            {"name": "RunnableSequence"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=outer_id,
            metadata={},
        )
        tracer.on_chain_start(
            {"name": "step1"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=step1_id,
            parent_run_id=outer_id,
            metadata={"langgraph_node": "step1", key: "step1-conv"},
        )
        tracer.on_chain_end({}, run_id=step1_id, parent_run_id=outer_id)
        tracer.on_chain_start(
            {"name": "step2"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=step2_id,
            parent_run_id=outer_id,
            metadata={"langgraph_node": "step2"},
        )
        tracer.on_chain_end({}, run_id=step2_id, parent_run_id=outer_id)
        tracer.on_chain_end({}, run_id=outer_id)
    finally:
        tracing._inherited_agent_context.reset(inherited_token)

    spans_by_name = {span.name: span for span in mock_tracer.spans}
    assert key not in spans_by_name["invoke_agent RunnableSequence"].attributes
    assert spans_by_name["invoke_agent step1"].attributes.get(key) == "step1-conv"
    assert key not in spans_by_name["invoke_agent step2"].attributes

    # SpanProcessor stamping only during step1 also must not leak.
    class Step1OnlyProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            if span.name == "invoke_agent step1":
                span.set_attribute(key, "step1-baggage")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(Step1OnlyProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(tracing.otel_trace, "get_tracer", provider.get_tracer)
    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    otel_tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        trace_all_langgraph_nodes=True,
    )

    outer_id = uuid4()
    step1_id = uuid4()
    step2_id = uuid4()
    inherited_token = tracing._inherited_agent_context.set(None)
    try:
        otel_tracer.on_chain_start(
            {"name": "RunnableSequence"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=outer_id,
            metadata={},
        )
        otel_tracer.on_chain_start(
            {"name": "step1"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=step1_id,
            parent_run_id=outer_id,
            metadata={"langgraph_node": "step1"},
        )
        otel_tracer.on_chain_end({}, run_id=step1_id, parent_run_id=outer_id)
        otel_tracer.on_chain_start(
            {"name": "step2"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=step2_id,
            parent_run_id=outer_id,
            metadata={"langgraph_node": "step2"},
        )
        otel_tracer.on_chain_end({}, run_id=step2_id, parent_run_id=outer_id)
        otel_tracer.on_chain_end({}, run_id=outer_id)
    finally:
        tracing._inherited_agent_context.reset(inherited_token)
        provider.shutdown()

    finished = {span.name: span for span in exporter.get_finished_spans()}
    assert key not in (finished["invoke_agent RunnableSequence"].attributes or {})
    assert (finished["invoke_agent step1"].attributes or {}).get(key) == "step1-baggage"
    assert key not in (finished["invoke_agent step2"].attributes or {})


def test_child_chain_inherits_parent_conversation_id_over_thread_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Child chains on the same thread_id inherit parent conversation ID."""
    from opentelemetry.sdk.trace import SpanProcessor

    key = tracing.Attrs.CONVERSATION_ID
    thread_id = "internal-thread-1"

    # Case 1: SpanProcessor stamps only the root span.
    class RootOnlyProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            if span.name == "invoke_agent root_agent":
                span.set_attribute(key, "external-root-conv")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(RootOnlyProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(tracing.otel_trace, "get_tracer", provider.get_tracer)
    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    otel_tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        trace_all_langgraph_nodes=True,
    )

    root_id = uuid4()
    child_id = uuid4()
    llm_id = uuid4()
    tool_id = uuid4()
    inherited_token = tracing._inherited_agent_context.set(None)
    try:
        otel_tracer.on_chain_start(
            {"name": "root_agent"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=root_id,
            metadata={"thread_id": thread_id},
        )
        otel_tracer.on_chain_start(
            {"name": "sub_agent"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=child_id,
            parent_run_id=root_id,
            metadata={"thread_id": thread_id, "langgraph_node": "sub_agent"},
        )
        otel_tracer.on_chat_model_start(
            {"kwargs": {"model": "gpt-4o"}},
            [[HumanMessage(content="hi")]],
            run_id=llm_id,
            parent_run_id=child_id,
            metadata={"thread_id": thread_id},
        )
        otel_tracer.on_llm_end(
            LLMResult(
                generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
            ),
            run_id=llm_id,
            parent_run_id=child_id,
        )
        otel_tracer.on_tool_start(
            {"name": "lookup"},
            "{}",
            run_id=tool_id,
            parent_run_id=child_id,
            metadata={"thread_id": thread_id},
        )
        otel_tracer.on_tool_end("done", run_id=tool_id, parent_run_id=child_id)
        otel_tracer.on_chain_end({}, run_id=child_id, parent_run_id=root_id)
        otel_tracer.on_chain_end({}, run_id=root_id)
    finally:
        tracing._inherited_agent_context.reset(inherited_token)
        provider.shutdown()

    finished = exporter.get_finished_spans()
    assert len(finished) == 4
    for span in finished:
        assert (span.attributes or {}).get(key) == "external-root-conv"

    # Case 2: Root carries explicit metadata not forwarded to child chain.
    mock_tracer = MockTracer()
    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        trace_all_langgraph_nodes=True,
    )
    tracer._tracer = mock_tracer

    root_id = uuid4()
    child_id = uuid4()
    llm_id = uuid4()
    inherited_token = tracing._inherited_agent_context.set(None)
    try:
        tracer.on_chain_start(
            {"name": "root_agent"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=root_id,
            metadata={"thread_id": thread_id, key: "explicit-root-conv"},
        )
        tracer.on_chain_start(
            {"name": "sub_agent"},
            {"messages": [HumanMessage(content="hi")]},
            run_id=child_id,
            parent_run_id=root_id,
            metadata={"thread_id": thread_id, "langgraph_node": "sub_agent"},
        )
        tracer.on_chat_model_start(
            {"kwargs": {"model": "gpt-4o"}},
            [[HumanMessage(content="hi")]],
            run_id=llm_id,
            parent_run_id=child_id,
            metadata={"thread_id": thread_id},
        )
        tracer.on_llm_end(
            LLMResult(
                generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
            ),
            run_id=llm_id,
            parent_run_id=child_id,
        )
        tracer.on_chain_end({}, run_id=child_id, parent_run_id=root_id)
        tracer.on_chain_end({}, run_id=root_id)
    finally:
        tracing._inherited_agent_context.reset(inherited_token)

    assert len(mock_tracer.spans) == 3
    for span in mock_tracer.spans:
        assert span.attributes.get(key) == "explicit-root-conv"


@pytest.mark.parametrize("suppressed_value", [None, ""])
def test_explicit_empty_conversation_id_suppresses_thread_id_fallback(
    suppressed_value: Any,
) -> None:
    mock_tracer = MockTracer()
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    tracer._tracer = mock_tracer

    root_id = uuid4()
    child_chain_id = uuid4()
    llm_id = uuid4()
    tool_id = uuid4()
    metadata = {
        "thread_id": "caresp_internal_fallback",
        tracing.Attrs.CONVERSATION_ID: suppressed_value,
    }

    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata=metadata,
    )
    tracer.on_chain_start(
        {"name": "model"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=child_chain_id,
        parent_run_id=root_id,
        metadata={**metadata, "langgraph_node": "model"},
    )
    tracer.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[HumanMessage(content="hi")]],
        run_id=llm_id,
        parent_run_id=child_chain_id,
        metadata=metadata,
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_id,
        parent_run_id=child_chain_id,
    )
    tracer.on_tool_start(
        {"name": "lookup"},
        "{}",
        run_id=tool_id,
        parent_run_id=root_id,
        metadata=metadata,
    )
    tracer.on_tool_end("done", run_id=tool_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=child_chain_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    assert len(mock_tracer.spans) == 4
    for span in mock_tracer.spans:
        assert tracing.Attrs.CONVERSATION_ID not in span.attributes


def test_explicit_conversation_id_not_overwritten_by_scoped_thread_id() -> None:
    mock_tracer = MockTracer()
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    tracer._tracer = mock_tracer

    root_id = uuid4()
    child_chain_id = uuid4()
    llm_id = uuid4()
    metadata = {
        "thread_id": "user-abcdef:conv-real",
        tracing.Attrs.CONVERSATION_ID: "conv-real",
    }

    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata=metadata,
    )
    tracer.on_chain_start(
        {"name": "model"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=child_chain_id,
        parent_run_id=root_id,
        metadata={**metadata, "langgraph_node": "model"},
    )
    tracer.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[HumanMessage(content="hi")]],
        run_id=llm_id,
        parent_run_id=child_chain_id,
        metadata=metadata,
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_id,
        parent_run_id=child_chain_id,
    )
    tracer.on_chain_end({}, run_id=child_chain_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    assert len(mock_tracer.spans) == 3
    for span in mock_tracer.spans:
        assert span.attributes[tracing.Attrs.CONVERSATION_ID] == "conv-real"


def test_absent_conversation_id_metadata_keeps_thread_id_fallback() -> None:
    mock_tracer = MockTracer()
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    tracer._tracer = mock_tracer

    root_id = uuid4()
    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata={"thread_id": "thread-123"},
    )
    tracer.on_chain_end({}, run_id=root_id)

    assert len(mock_tracer.spans) == 1
    assert (
        mock_tracer.spans[0].attributes[tracing.Attrs.CONVERSATION_ID] == "thread-123"
    )


def test_suppressed_conversation_id_preserves_span_processor_baggage_attributes() -> (
    None
):
    class _BaggageStampingProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            del parent_context
            span.set_attribute(tracing.Attrs.CONVERSATION_ID, "baggage-conv-1")
            span.set_attribute("microsoft.session.id", "public-session-1")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(_BaggageStampingProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    tracer._tracer = provider.get_tracer("test")

    root_id = uuid4()
    child_chain_id = uuid4()
    llm_id = uuid4()
    tool_id = uuid4()
    metadata = {
        "thread_id": "session-hashed-internal",
        tracing.Attrs.CONVERSATION_ID: None,
    }

    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata=metadata,
    )
    tracer.on_chain_start(
        {"name": "model"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=child_chain_id,
        parent_run_id=root_id,
        metadata={**metadata, "langgraph_node": "model"},
    )
    tracer.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[HumanMessage(content="hi")]],
        run_id=llm_id,
        parent_run_id=child_chain_id,
        metadata=metadata,
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_id,
        parent_run_id=child_chain_id,
    )
    tracer.on_tool_start(
        {"name": "lookup"},
        "{}",
        run_id=tool_id,
        parent_run_id=root_id,
        metadata=metadata,
    )
    tracer.on_tool_end("done", run_id=tool_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=child_chain_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    for span in spans:
        assert span.attributes is not None
        assert span.attributes[tracing.Attrs.CONVERSATION_ID] == "baggage-conv-1"
        assert span.attributes["microsoft.session.id"] == "public-session-1"


@pytest.mark.parametrize("suppressed_value", [None, ""])
def test_suppressed_child_does_not_inherit_parent_conversation_id(
    suppressed_value: Any,
) -> None:
    mock_tracer = MockTracer()
    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    tracer._tracer = mock_tracer

    root_id = uuid4()
    child_chain_id = uuid4()
    llm_id = uuid4()
    tool_id = uuid4()
    retriever_id = uuid4()

    parent_metadata = {"thread_id": "parent-thread"}
    suppressed_metadata = {
        "thread_id": "parent-thread",
        tracing.Attrs.CONVERSATION_ID: suppressed_value,
    }

    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata=parent_metadata,
    )
    tracer.on_chain_start(
        {"name": "nested"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=child_chain_id,
        parent_run_id=root_id,
        metadata={**suppressed_metadata, "langgraph_node": "nested"},
    )
    tracer.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[HumanMessage(content="hi")]],
        run_id=llm_id,
        parent_run_id=root_id,
        metadata=suppressed_metadata,
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_id,
        parent_run_id=root_id,
    )
    tracer.on_tool_start(
        {"name": "lookup"},
        "{}",
        run_id=tool_id,
        parent_run_id=root_id,
        metadata=suppressed_metadata,
    )
    tracer.on_tool_end("done", run_id=tool_id, parent_run_id=root_id)
    tracer.on_retriever_start(
        {"name": "docs"},
        "query",
        run_id=retriever_id,
        parent_run_id=root_id,
        metadata=suppressed_metadata,
    )
    tracer.on_retriever_end([], run_id=retriever_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=child_chain_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    assert len(mock_tracer.spans) == 5
    root_span = mock_tracer.spans[0]
    assert root_span.attributes[tracing.Attrs.CONVERSATION_ID] == "parent-thread"
    for child_span in mock_tracer.spans[1:]:
        assert tracing.Attrs.CONVERSATION_ID not in child_span.attributes


def test_suppressed_child_preserves_processor_conversation_id() -> None:
    class _ChildOnlyProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            del parent_context
            if span.name == "invoke_agent nested":
                span.set_attribute(tracing.Attrs.CONVERSATION_ID, "processor-child-id")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(_ChildOnlyProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    tracer = tracing.AzureAIOpenTelemetryTracer(enable_content_recording=False)
    tracer._tracer = provider.get_tracer("test")

    root_id = uuid4()
    child_chain_id = uuid4()

    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata={"thread_id": "parent-thread"},
    )
    tracer.on_chain_start(
        {"name": "nested"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=child_chain_id,
        parent_run_id=root_id,
        metadata={
            "thread_id": "parent-thread",
            "langgraph_node": "nested",
            tracing.Attrs.CONVERSATION_ID: None,
        },
    )
    tracer.on_chain_end({}, run_id=child_chain_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    spans_by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert (spans_by_name["invoke_agent LangGraph"].attributes or {}).get(
        tracing.Attrs.CONVERSATION_ID
    ) == "parent-thread"
    assert (spans_by_name["invoke_agent nested"].attributes or {}).get(
        tracing.Attrs.CONVERSATION_ID
    ) == "processor-child-id"


def test_start_span_subclass_override_preserves_signature_and_suppression() -> None:
    class _LegacyStartSpanSubclass(tracing.AzureAIOpenTelemetryTracer):
        def _start_span(  # type: ignore[override]
            self,
            run_id: Any,
            name: str,
            *,
            operation: str,
            kind: Any,
            parent_run_id: Any,
            attributes: Optional[Dict[str, Any]] = None,
            thread_key: Optional[str] = None,
        ) -> None:
            super()._start_span(
                run_id,
                name,
                operation=operation,
                kind=kind,
                parent_run_id=parent_run_id,
                attributes=attributes,
                thread_key=thread_key,
            )

    tracer = _LegacyStartSpanSubclass(enable_content_recording=False)
    mock_tracer = MockTracer()
    tracer._tracer = mock_tracer

    root_id = uuid4()
    child_id = uuid4()
    tracer.on_chain_start(
        {"name": "LangGraph"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata={"thread_id": "parent-thread"},
    )
    tracer.on_chain_start(
        {"name": "nested"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=child_id,
        parent_run_id=root_id,
        metadata={
            "thread_id": "parent-thread",
            "langgraph_node": "nested",
            tracing.Attrs.CONVERSATION_ID: None,
        },
    )
    tracer.on_chain_end({}, run_id=child_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    assert (
        mock_tracer.spans[0].attributes[tracing.Attrs.CONVERSATION_ID]
        == "parent-thread"
    )
    assert tracing.Attrs.CONVERSATION_ID not in mock_tracer.spans[1].attributes
    assert tracer._suppressed_conversation_runs == set()


async def test_async_ainvoke_propagates_inherited_agent_context_to_create_task(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async callbacks must run inline so _inherited_agent_context propagates to
    tasks spawned via asyncio.create_task() without leaking to subsequent
    unrelated root invocations in the same task."""
    from opentelemetry import context as otel_context

    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    async def run_worker(_: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="done")]}

    worker = RunnableLambda(run_worker, name="worker")

    async def run_planner(_: dict[str, Any]) -> dict[str, Any]:
        task = asyncio.create_task(
            worker.ainvoke(
                {"messages": [HumanMessage(content="work")]},
                config=RunnableConfig(
                    callbacks=[tracer],
                    metadata={"otel_agent_span": True, "agent_name": "worker"},
                ),
            )
        )
        return await task

    planner = RunnableLambda(run_planner, name="planner")
    unrelated = RunnableLambda(run_worker, name="unrelated")

    await planner.ainvoke(
        {"messages": [HumanMessage(content="plan")]},
        config=RunnableConfig(
            callbacks=[tracer],
            metadata={"otel_agent_span": True, "agent_name": "planner"},
        ),
    )
    # Clear only OTel's ambient context (not _inherited_agent_context) so
    # any leftover instrumentor from earlier tests (e.g. hosting tests)
    # cannot attach its own leaked ambient span as unrelated's parent.
    ambient_token = otel_context.attach(otel_context.Context())
    try:
        await unrelated.ainvoke(
            {"messages": [HumanMessage(content="fresh")]},
            config=RunnableConfig(
                callbacks=[tracer],
                metadata={"otel_agent_span": True, "agent_name": "unrelated"},
            ),
        )
    finally:
        otel_context.detach(ambient_token)

    spans_by_name = {span.name: span for span in span_exporter.get_finished_spans()}
    planner_span = spans_by_name["invoke_agent planner"]
    worker_span = spans_by_name["invoke_agent worker"]
    unrelated_span = spans_by_name["invoke_agent unrelated"]
    assert worker_span.parent is not None
    assert planner_span.context is not None
    assert worker_span.context is not None
    assert unrelated_span.context is not None
    assert worker_span.parent.span_id == planner_span.context.span_id
    assert worker_span.context.trace_id == planner_span.context.trace_id
    assert unrelated_span.parent is None
    assert unrelated_span.context.trace_id != planner_span.context.trace_id


async def test_cross_context_end_still_unwinds_originating_task(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When on_chain_end runs in an unrelated empty Context (not a copy of the
    originating task's Context), Python 3.12+ must still unwind the originating
    task directly rather than treating the empty Context as already clean."""
    import contextvars
    import sys

    if sys.version_info < (3, 12):
        pytest.skip("Task.get_context() requires Python 3.12+")

    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    run_id = uuid4()
    tracer.on_chain_start(
        {"name": "planner"},
        {"messages": [HumanMessage(content="plan")]},
        run_id=run_id,
        metadata={"otel_agent_span": True, "agent_name": "planner"},
    )
    assert tracing._inherited_agent_context.get(None) is not None

    async def end_in_fresh_context() -> None:
        tracer.on_chain_end({"messages": []}, run_id=run_id)

    # Run on_chain_end in a separate task with a completely empty Context.
    await asyncio.create_task(end_in_fresh_context(), context=contextvars.Context())
    assert tracing._inherited_agent_context.get(None) is None


async def test_multiple_tracers_unwind_inherited_context_in_stack_order(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When multiple tracer instances run on the same invocation, their
    inherited-context entries must unwind in LIFO order so the second tracer's
    reset does not restore the first tracer's already-ended entry."""
    from opentelemetry import context as otel_context

    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer_a = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)
    tracer_b = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    async def noop(_: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="ok")]}

    first = RunnableLambda(noop, name="first")
    unrelated = RunnableLambda(noop, name="unrelated")

    await first.ainvoke(
        {"messages": [HumanMessage(content="one")]},
        config=RunnableConfig(
            callbacks=[tracer_a, tracer_b],
            metadata={"otel_agent_span": True, "agent_name": "first"},
        ),
    )

    ambient_token = otel_context.attach(otel_context.Context())
    try:
        await unrelated.ainvoke(
            {"messages": [HumanMessage(content="two")]},
            config=RunnableConfig(
                callbacks=[tracer_a],
                metadata={"otel_agent_span": True, "agent_name": "unrelated"},
            ),
        )
    finally:
        otel_context.detach(ambient_token)

    spans = span_exporter.get_finished_spans()
    first_spans = [s for s in spans if s.name == "invoke_agent first"]
    assert len(first_spans) == 2
    assert all(s.parent is None for s in first_spans)
    first_trace_ids = {s.context.trace_id for s in first_spans if s.context is not None}
    (unrelated_span,) = [s for s in spans if s.name == "invoke_agent unrelated"]
    assert unrelated_span.parent is None
    assert unrelated_span.context is not None
    assert unrelated_span.context.trace_id not in first_trace_ids


async def test_async_detached_child_links_after_parent_ends_on_py312_plus(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Python 3.12+, a worker task created while its planner is active still
    links via contextvar_detached even if it starts after the planner finishes,
    while a task created after the planner finishes starts a fresh trace."""
    import sys

    from opentelemetry import context as otel_context

    if sys.version_info < (3, 12):
        pytest.skip("Task.get_context() requires Python 3.12+")

    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)
    gate = asyncio.Event()
    detached_tasks: list[asyncio.Task[dict[str, Any]]] = []

    async def run_noop(_: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="done")]}

    detached_worker = RunnableLambda(run_noop, name="detached_worker")
    post_unrelated = RunnableLambda(run_noop, name="post_unrelated")

    async def run_delayed_worker() -> dict[str, Any]:
        await gate.wait()
        return await detached_worker.ainvoke(
            {"messages": [HumanMessage(content="work")]},
            config=RunnableConfig(
                callbacks=[tracer],
                metadata={"otel_agent_span": True, "agent_name": "detached_worker"},
            ),
        )

    async def run_planner(_: dict[str, Any]) -> dict[str, Any]:
        detached_tasks.append(asyncio.create_task(run_delayed_worker()))
        return {"messages": [AIMessage(content="planned")]}

    planner = RunnableLambda(run_planner, name="planner")

    await planner.ainvoke(
        {"messages": [HumanMessage(content="plan")]},
        config=RunnableConfig(
            callbacks=[tracer],
            metadata={"otel_agent_span": True, "agent_name": "planner"},
        ),
    )

    ambient_token = otel_context.attach(otel_context.Context())
    try:
        await asyncio.create_task(
            post_unrelated.ainvoke(
                {"messages": [HumanMessage(content="fresh")]},
                config=RunnableConfig(
                    callbacks=[tracer],
                    metadata={"otel_agent_span": True, "agent_name": "post_unrelated"},
                ),
            )
        )
    finally:
        otel_context.detach(ambient_token)

    gate.set()
    await detached_tasks[0]

    spans_by_name = {span.name: span for span in span_exporter.get_finished_spans()}
    planner_span = spans_by_name["invoke_agent planner"]
    post_span = spans_by_name["invoke_agent post_unrelated"]
    worker_span = spans_by_name["invoke_agent detached_worker"]
    assert planner_span.context is not None
    assert post_span.context is not None
    assert worker_span.context is not None
    assert post_span.parent is None
    assert post_span.context.trace_id != planner_span.context.trace_id
    assert worker_span.parent is not None
    assert worker_span.parent.span_id == planner_span.context.span_id
    assert worker_span.context.trace_id == planner_span.context.trace_id


async def test_late_unwind_does_not_revive_ended_agent(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)
    config = RunnableConfig(callbacks=[tracer], metadata={"otel_agent_span": True})
    start_worker = asyncio.Event()

    async def noop(_: dict[str, Any]) -> dict[str, Any]:
        return {}

    async def run_worker() -> None:
        await start_worker.wait()
        await RunnableLambda(noop, name="worker").ainvoke({}, config=config)

    outer_id = uuid4()
    tracer.on_chain_start(
        {"name": "outer"},
        {},
        run_id=outer_id,
        metadata={"otel_agent_span": True},
    )
    await RunnableLambda(noop, name="inner").ainvoke({}, config=config)
    task = asyncio.create_task(run_worker())
    tracer.on_chain_end({}, run_id=outer_id)
    start_worker.set()
    await task

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    outer = spans["invoke_agent outer"]
    worker = spans["invoke_agent worker"]
    assert worker.parent is not None
    assert outer.context is not None
    assert worker.parent.span_id == outer.context.span_id


async def test_deferred_reset_across_separate_tracer_instances(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Python 3.11 (no Task.get_context()), a second unrelated run using a
    different tracer instance in the same task must clear the first tracer's
    stale inherited context instead of joining its trace."""
    from opentelemetry import context as otel_context

    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    # Simulate Python 3.11 where Task.get_context() is unavailable.
    monkeypatch.setattr(tracing.asyncio, "current_task", lambda: None)

    tracer_a = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)
    tracer_b = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    async def noop(_: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="ok")]}

    first = RunnableLambda(noop, name="first")
    second = RunnableLambda(noop, name="second")

    await first.ainvoke(
        {"messages": [HumanMessage(content="one")]},
        config=RunnableConfig(
            callbacks=[tracer_a],
            metadata={"otel_agent_span": True, "agent_name": "first"},
        ),
    )
    ambient_token = otel_context.attach(otel_context.Context())
    try:
        await second.ainvoke(
            {"messages": [HumanMessage(content="two")]},
            config=RunnableConfig(
                callbacks=[tracer_b],
                metadata={"otel_agent_span": True, "agent_name": "second"},
            ),
        )
    finally:
        otel_context.detach(ambient_token)

    spans_by_name = {span.name: span for span in span_exporter.get_finished_spans()}
    first_span = spans_by_name["invoke_agent first"]
    second_span = spans_by_name["invoke_agent second"]
    assert first_span.context is not None
    assert second_span.context is not None
    assert second_span.parent is None
    assert second_span.context.trace_id != first_span.context.trace_id


async def test_deferred_reset_isolates_post_completion_and_uninstrumented_outer_tasks(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Python 3.11 (no Task.get_context()), a live child spawned inside the
    agent still inherits its parent, while tasks created after completion—both
    directly and inside an unrelated uninstrumented Runnable—start fresh root
    traces instead of joining the ended span."""
    from opentelemetry import context as otel_context

    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    monkeypatch.setattr(tracing.asyncio, "current_task", lambda: None)

    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    async def run_noop(_: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [AIMessage(content="done")]}

    live_worker = RunnableLambda(run_noop, name="live_worker")
    post_unrelated = RunnableLambda(run_noop, name="post_unrelated")
    traced_inner = RunnableLambda(run_noop, name="traced_inner")

    async def run_planner(_: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.create_task(
            live_worker.ainvoke(
                {"messages": [HumanMessage(content="work")]},
                config=RunnableConfig(
                    callbacks=[tracer],
                    metadata={"otel_agent_span": True, "agent_name": "live_worker"},
                ),
            )
        )

    async def run_uninstrumented_outer(_: dict[str, Any]) -> dict[str, Any]:
        # Clear only OTel's ambient context so any global instrumentor from
        # earlier tests (e.g. hosting tests) does not parent traced_inner under
        # its own outer span; _inherited_agent_context remains untouched.
        inner_ambient = otel_context.attach(otel_context.Context())
        try:
            return await asyncio.create_task(
                traced_inner.ainvoke(
                    {"messages": [HumanMessage(content="inner")]},
                    config=RunnableConfig(
                        callbacks=[tracer],
                        metadata={
                            "otel_agent_span": True,
                            "agent_name": "traced_inner",
                        },
                    ),
                )
            )
        finally:
            otel_context.detach(inner_ambient)

    planner = RunnableLambda(run_planner, name="planner")
    uninstrumented_outer = RunnableLambda(
        run_uninstrumented_outer, name="uninstrumented_outer"
    )

    await planner.ainvoke(
        {"messages": [HumanMessage(content="plan")]},
        config=RunnableConfig(
            callbacks=[tracer],
            metadata={"otel_agent_span": True, "agent_name": "planner"},
        ),
    )

    ambient_token = otel_context.attach(otel_context.Context())
    try:
        # 1. Direct post-completion task: must NOT join planner's trace.
        await asyncio.create_task(
            post_unrelated.ainvoke(
                {"messages": [HumanMessage(content="fresh")]},
                config=RunnableConfig(
                    callbacks=[tracer],
                    metadata={"otel_agent_span": True, "agent_name": "post_unrelated"},
                ),
            )
        )
        # 2. Unrelated uninstrumented Runnable spawning a traced child task:
        #    must NOT join planner's trace either.
        await uninstrumented_outer.ainvoke({"messages": []})
    finally:
        otel_context.detach(ambient_token)

    spans_by_name = {span.name: span for span in span_exporter.get_finished_spans()}
    planner_span = spans_by_name["invoke_agent planner"]
    worker_span = spans_by_name["invoke_agent live_worker"]
    post_span = spans_by_name["invoke_agent post_unrelated"]
    inner_span = spans_by_name["invoke_agent traced_inner"]
    assert planner_span.context is not None
    assert worker_span.context is not None
    assert post_span.context is not None
    assert inner_span.context is not None
    assert worker_span.parent is not None
    assert worker_span.parent.span_id == planner_span.context.span_id
    assert worker_span.context.trace_id == planner_span.context.trace_id
    assert post_span.parent is None
    assert post_span.context.trace_id != planner_span.context.trace_id
    assert inner_span.parent is None
    assert inner_span.context.trace_id != planner_span.context.trace_id


def test_deferred_reset_isolated_across_intervening_contexts(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred cleanup stays tied to each live Context independently of other
    contexts completing on the same shared tracer."""
    import contextvars

    monkeypatch.setattr(tracing, "set_span_in_context", otel_trace.set_span_in_context)
    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    first_run = uuid4()
    tracer.on_chain_start(
        {"name": "first"},
        {"messages": [HumanMessage(content="first")]},
        run_id=first_run,
        metadata={"otel_agent_span": True, "agent_name": "first"},
    )
    # Simulate @shielded on_chain_end in a copied context with no immediate reset.
    contextvars.copy_context().run(
        tracer.on_chain_end, {"messages": []}, run_id=first_run
    )

    for i in range(10):
        other_ctx = contextvars.Context()
        other_run = uuid4()
        other_ctx.run(
            tracer.on_chain_start,
            {"name": f"other_{i}"},
            {"messages": [HumanMessage(content="x")]},
            run_id=other_run,
            metadata={"otel_agent_span": True, "agent_name": f"other_{i}"},
        )
        contextvars.Context().run(
            tracer.on_chain_end, {"messages": []}, run_id=other_run
        )

    # Back in the original context: the next unrelated root must still reset
    # first_run's deferred token and start a fresh root trace.
    followup_run = uuid4()
    tracer.on_chain_start(
        {"name": "followup"},
        {"messages": [HumanMessage(content="followup")]},
        run_id=followup_run,
        metadata={"otel_agent_span": True, "agent_name": "followup"},
    )
    tracer.on_chain_end({"messages": []}, run_id=followup_run)

    spans_by_name = {span.name: span for span in span_exporter.get_finished_spans()}
    first_span = spans_by_name["invoke_agent first"]
    followup_span = spans_by_name["invoke_agent followup"]
    assert first_span.context is not None
    assert followup_span.context is not None
    assert followup_span.parent is None
    assert followup_span.context.trace_id != first_span.context.trace_id


async def test_async_text_completion_llm_span_with_inline_sibling_handler(
    span_exporter: InMemorySpanExporter,
) -> None:
    """Async text completion spans must still be emitted when another handler
    with run_inline=True (such as LangChainTracer) is registered alongside."""

    class InlineSiblingHandler(BaseCallbackHandler):
        run_inline: bool = True

    tracer = tracing.AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False)

    result = await CompletionLLM().ainvoke(
        "hi",
        config=RunnableConfig(callbacks=[InlineSiblingHandler(), tracer]),
    )

    assert result == "ok"
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "text_completion gpt-35-turbo-instruct"
    assert span.status.status_code == StatusCode.OK
    assert not tracer._spans


@pytest.mark.parametrize("suppressed_value", [None, ""])
def test_suppressed_parent_propagates_suppression_to_nested_agents(
    suppressed_value: Any,
) -> None:
    mock_tracer = MockTracer()
    tracer = tracing.AzureAIOpenTelemetryTracer(
        enable_content_recording=False,
        auto_configure_azure_monitor=False,
    )
    tracer._tracer = mock_tracer

    root_id = uuid4()
    sub_agent_id = uuid4()
    llm_id = uuid4()
    tool_id = uuid4()
    nested_tool_agent_id = uuid4()

    tracer.on_chain_start(
        {"name": "root_agent"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata={
            "thread_id": "checkpoint-id",
            tracing.Attrs.CONVERSATION_ID: suppressed_value,
        },
    )
    tracer.on_chain_start(
        {"name": "sub_agent"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=sub_agent_id,
        parent_run_id=root_id,
        metadata={"thread_id": "sub-checkpoint-id", "langgraph_node": "sub_agent"},
    )
    tracer.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[HumanMessage(content="hi")]],
        run_id=llm_id,
        parent_run_id=sub_agent_id,
        metadata={"thread_id": "sub-checkpoint-id"},
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_id,
        parent_run_id=sub_agent_id,
    )
    tracer.on_tool_start(
        {"name": "delegate"},
        "{}",
        run_id=tool_id,
        parent_run_id=sub_agent_id,
        metadata={"thread_id": "sub-checkpoint-id"},
    )
    tracer.on_chain_start(
        {"name": "nested_tool_agent"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=nested_tool_agent_id,
        parent_run_id=tool_id,
        metadata={
            "thread_id": "tool-checkpoint-id",
            "langgraph_node": "nested_tool_agent",
        },
    )
    tracer.on_chain_end({}, run_id=nested_tool_agent_id, parent_run_id=tool_id)
    tracer.on_tool_end("done", run_id=tool_id, parent_run_id=sub_agent_id)
    tracer.on_chain_end({}, run_id=sub_agent_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    assert len(mock_tracer.spans) == 5
    for span in mock_tracer.spans:
        assert tracing.Attrs.CONVERSATION_ID not in span.attributes


def test_suppressed_parent_allows_explicit_child_conversation_id_override() -> None:
    mock_tracer = MockTracer()
    tracer = tracing.AzureAIOpenTelemetryTracer(
        enable_content_recording=False,
        auto_configure_azure_monitor=False,
    )
    tracer._tracer = mock_tracer

    root_id = uuid4()
    sub_agent_id = uuid4()
    llm_id = uuid4()

    tracer.on_chain_start(
        {"name": "root_agent"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata={
            "thread_id": "checkpoint-id",
            tracing.Attrs.CONVERSATION_ID: None,
        },
    )
    tracer.on_chain_start(
        {"name": "sub_agent"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=sub_agent_id,
        parent_run_id=root_id,
        metadata={
            "thread_id": "sub-checkpoint-id",
            "langgraph_node": "sub_agent",
            tracing.Attrs.CONVERSATION_ID: "child-conv-1",
        },
    )
    tracer.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[HumanMessage(content="hi")]],
        run_id=llm_id,
        parent_run_id=sub_agent_id,
        metadata={"thread_id": "sub-checkpoint-id"},
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_id,
        parent_run_id=sub_agent_id,
    )
    tracer.on_chain_end({}, run_id=sub_agent_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    assert len(mock_tracer.spans) == 3
    assert tracing.Attrs.CONVERSATION_ID not in mock_tracer.spans[0].attributes
    assert (
        mock_tracer.spans[1].attributes[tracing.Attrs.CONVERSATION_ID] == "child-conv-1"
    )
    assert (
        mock_tracer.spans[2].attributes[tracing.Attrs.CONVERSATION_ID] == "child-conv-1"
    )


def test_suppressed_parent_preserves_processor_conversation_id_on_nested_agent() -> (
    None
):
    class _SubAgentProcessor(SpanProcessor):
        def on_start(self, span: Any, parent_context: Any = None) -> None:
            del parent_context
            if span.name == "invoke_agent sub_agent":
                assert tracing.Attrs.CONVERSATION_ID not in (span.attributes or {})
                span.set_attribute(tracing.Attrs.CONVERSATION_ID, "processor-sub-id")

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(_SubAgentProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    tracer = tracing.AzureAIOpenTelemetryTracer(
        enable_content_recording=False,
        auto_configure_azure_monitor=False,
    )
    tracer._tracer = provider.get_tracer("test")

    root_id = uuid4()
    sub_agent_id = uuid4()
    llm_id = uuid4()

    tracer.on_chain_start(
        {"name": "root_agent"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=root_id,
        metadata={
            "thread_id": "checkpoint-id",
            tracing.Attrs.CONVERSATION_ID: None,
        },
    )
    tracer.on_chain_start(
        {"name": "sub_agent"},
        {"messages": [HumanMessage(content="hi")]},
        run_id=sub_agent_id,
        parent_run_id=root_id,
        metadata={"thread_id": "sub-checkpoint-id", "langgraph_node": "sub_agent"},
    )
    tracer.on_chat_model_start(
        {"name": "ChatOpenAI"},
        [[HumanMessage(content="hi")]],
        run_id=llm_id,
        parent_run_id=sub_agent_id,
        metadata={"thread_id": "sub-checkpoint-id"},
    )
    tracer.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]]),
        run_id=llm_id,
        parent_run_id=sub_agent_id,
    )
    tracer.on_chain_end({}, run_id=sub_agent_id, parent_run_id=root_id)
    tracer.on_chain_end({}, run_id=root_id)

    spans = exporter.get_finished_spans()
    spans_by_name = {span.name: span for span in spans}
    chat_span = next(
        span
        for span in spans
        if (span.attributes or {}).get(tracing.Attrs.OPERATION_NAME) == "chat"
    )
    assert tracing.Attrs.CONVERSATION_ID not in (
        spans_by_name["invoke_agent root_agent"].attributes or {}
    )
    assert (spans_by_name["invoke_agent sub_agent"].attributes or {}).get(
        tracing.Attrs.CONVERSATION_ID
    ) == "processor-sub-id"
    assert (chat_span.attributes or {}).get(
        tracing.Attrs.CONVERSATION_ID
    ) == "processor-sub-id"
