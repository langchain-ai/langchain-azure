"""Stress test: W3C traceparent async trace propagation.

Demonstrates explicit W3C trace context propagation for detached async workers:
1. Happy path - one planner dispatches two concurrent workers in one trace.
2. Concurrent planners - two independent planners stay in separate traces.
3. Late worker - a worker started after the planner ends still links to it.

Usage:
    python samples/async_trace_propagation_stress_test.py
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import langchain_azure_ai.callbacks.tracers.inference_tracing as tracing
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from opentelemetry import propagate
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def _make_simple_agent(name: str, response: str) -> StateGraph:
    """Build a 1-node agent graph with a fake LLM."""
    llm = FakeListChatModel(responses=[response])

    def call_model(state: MessagesState) -> dict[str, list]:
        msgs: Sequence[BaseMessage] = state["messages"]
        return {"messages": [llm.invoke(msgs)]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(name=name)


async def _run_planner(
    tracer: tracing.AzureAIOpenTelemetryTracer,
    exporter: InMemorySpanExporter,
    planner_name: str,
    worker_names: Sequence[str],
    *,
    delay: float = 0.0,
    after_parent_ends: bool = False,
) -> otel_trace.SpanContext:
    """Create a parent span, inject W3C headers, dispatch workers, and verify IDs."""
    workers = [_make_simple_agent(n, f"result from {n}") for n in worker_names]

    async def dispatch(headers: dict[str, str]) -> None:
        config = {"callbacks": [tracer], "metadata": headers}
        tasks = [
            asyncio.create_task(
                w.ainvoke(
                    {"messages": [HumanMessage(content=f"task for {n}")]}, config=config
                )
            )
            for n, w in zip(worker_names, workers, strict=True)
        ]
        await asyncio.gather(*tasks)

    headers: dict[str, str] = {}
    with otel_trace.get_tracer(__name__).start_as_current_span(
        f"invoke_agent {planner_name}"
    ) as span:
        propagate.inject(headers)
        parent_ctx = span.get_span_context()
        if delay:
            await asyncio.sleep(delay)
        if not after_parent_ends:
            await dispatch(headers)

    if after_parent_ends:
        await dispatch(headers)

    assert parent_ctx.trace_id != 0 and parent_ctx.span_id != 0
    spans = {s.name: s for s in exporter.get_finished_spans()}
    for name in worker_names:
        worker_span = spans[f"invoke_agent {name}"]
        assert worker_span.context is not None
        assert worker_span.context.trace_id == parent_ctx.trace_id
        assert worker_span.parent is not None
        assert worker_span.parent.span_id == parent_ctx.span_id
    return parent_ctx


async def main() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)

    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False, enable_content_recording=True
    )
    try:
        exporter.clear()
        ctx = await _run_planner(tracer, exporter, "planner", ("worker-a", "worker-b"))
        print(f"1. Happy path: trace_id={ctx.trace_id:032x} span_id={ctx.span_id:016x}")

        exporter.clear()
        ctx_a, ctx_b = await asyncio.gather(
            asyncio.create_task(
                _run_planner(
                    tracer, exporter, "planner-A", ("worker-alpha",), delay=0.05
                )
            ),
            asyncio.create_task(
                _run_planner(tracer, exporter, "planner-B", ("worker-beta",))
            ),
        )
        assert ctx_a.trace_id != ctx_b.trace_id
        print(
            f"2. Concurrent planners: A={ctx_a.trace_id:032x} B={ctx_b.trace_id:032x}"
        )

        exporter.clear()
        late = await _run_planner(
            tracer, exporter, "fast-planner", ("late-worker",), after_parent_ends=True
        )
        print(
            f"3. Late worker: trace_id={late.trace_id:032x} span_id={late.span_id:016x}"
        )
    finally:
        provider.shutdown()

    print("All 3 scenarios verified against exported OpenTelemetry spans.")


if __name__ == "__main__":
    asyncio.run(main())
