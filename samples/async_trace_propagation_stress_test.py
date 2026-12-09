"""Stress test: W3C trace context propagation for detached async tasks.

This sample demonstrates the supported way to propagate OpenTelemetry trace
context across detached ``asyncio.create_task()`` boundaries using standard
W3C ``traceparent`` / ``tracestate`` headers passed via ``RunnableConfig``
``metadata``:

1. **Happy path** — a planner span injects W3C headers and dispatches two
   workers via ``asyncio.create_task()``; both worker spans are parented
   under the planner's span and share its ``trace_id``.

2. **Concurrent independent planners** — two independent planners run
   concurrently on the same tracer instance (even with the same
   ``thread_id``). Each planner injects its own W3C headers, so Worker-A
   parents under Planner-A and Worker-B parents under Planner-B with no
   cross-contamination.

3. **Late worker** — a worker that starts *after* the planner span has
   already ended still links to the planner's ``trace_id`` and ``span_id``
   via the captured W3C headers.

Usage:
    python samples/async_trace_propagation_stress_test.py

The sample uses mock LLMs and an in-memory OpenTelemetry span exporter so no
API keys are needed. It prints the exported parent-child relationships and
asserts correctness.
"""

from __future__ import annotations

import asyncio
from typing import Dict, Sequence

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from opentelemetry import propagate, trace as otel_trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanContext

import langchain_azure_ai.callbacks.tracers.inference_tracing as tracing


def _make_simple_agent(name: str, response: str) -> CompiledStateGraph:
    """Build a trivial 1-node agent graph with a fake LLM."""
    llm = FakeListChatModel(responses=[response])

    def call_model(state: MessagesState) -> Dict[str, list]:
        msgs: Sequence[BaseMessage] = state["messages"]
        result = llm.invoke(msgs)
        return {"messages": [result]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile(name=name)


def _dump_spans(spans: Sequence[ReadableSpan]) -> None:
    print("\n--- Exported spans ---")
    for s in spans:
        assert s.context is not None
        tid = format(s.context.trace_id, "032x")[:12]
        sid = format(s.context.span_id, "016x")[:8]
        pid = format(s.parent.span_id, "016x")[:8] if s.parent else "(root)"
        print(f"  {s.name:<30} trace={tid}  span={sid}  parent={pid}")
    print()


# ---------------------------------------------------------------------------
# Test scenarios
# ---------------------------------------------------------------------------


async def test_happy_path(
    tracer: tracing.AzureAIOpenTelemetryTracer,
    exporter: InMemorySpanExporter,
) -> None:
    """One planner dispatches two workers. All three should share a trace."""
    print("=== Test 1: Happy path (single planner -> 2 workers) ===")
    exporter.clear()

    worker_a = _make_simple_agent("worker-a", "I am worker A")
    worker_b = _make_simple_agent("worker-b", "I am worker B")

    otel_tracer = otel_trace.get_tracer(__name__)
    with otel_tracer.start_as_current_span("planner") as planner_span:
        headers: Dict[str, str] = {}
        propagate.inject(headers)
        planner_ctx = planner_span.get_span_context()

        config = {
            "callbacks": [tracer],
            "metadata": {"thread_id": "happy-path", **headers},
        }
        task_a = asyncio.create_task(
            worker_a.ainvoke(
                {"messages": [HumanMessage(content="task A")]}, config=config
            )
        )
        task_b = asyncio.create_task(
            worker_b.ainvoke(
                {"messages": [HumanMessage(content="task B")]}, config=config
            )
        )
        await asyncio.gather(task_a, task_b)

    spans = exporter.get_finished_spans()
    _dump_spans(spans)
    by_name = {s.name: s for s in spans}
    for worker_name in ("invoke_agent worker-a", "invoke_agent worker-b"):
        w_span = by_name[worker_name]
        assert w_span.context.trace_id == planner_ctx.trace_id
        assert w_span.parent is not None
        assert w_span.parent.span_id == planner_ctx.span_id
    print("  OK: Both workers parented under planner with matching trace_id\n")


async def test_concurrent_independent_planners(
    tracer: tracing.AzureAIOpenTelemetryTracer,
    exporter: InMemorySpanExporter,
) -> None:
    """Two independent planners run concurrently on the same tracer."""
    print("=== Test 2: Concurrent independent planners (no cross-contamination) ===")
    exporter.clear()

    worker_a = _make_simple_agent("worker-alpha", "alpha result")
    worker_b = _make_simple_agent("worker-beta", "beta result")
    otel_tracer = otel_trace.get_tracer(__name__)
    both_started = asyncio.Event()
    started = 0

    async def planner_a() -> SpanContext:
        nonlocal started
        with otel_tracer.start_as_current_span("planner-A") as span:
            headers: Dict[str, str] = {}
            propagate.inject(headers)
            started += 1
            if started == 2:
                both_started.set()
            await both_started.wait()
            await worker_a.ainvoke(
                {"messages": [HumanMessage(content="task for alpha")]},
                config={
                    "callbacks": [tracer],
                    "metadata": {"thread_id": "shared-thread", **headers},
                },
            )
            return span.get_span_context()

    async def planner_b() -> SpanContext:
        nonlocal started
        with otel_tracer.start_as_current_span("planner-B") as span:
            headers: Dict[str, str] = {}
            propagate.inject(headers)
            started += 1
            if started == 2:
                both_started.set()
            await both_started.wait()
            await worker_b.ainvoke(
                {"messages": [HumanMessage(content="task for beta")]},
                config={
                    "callbacks": [tracer],
                    "metadata": {"thread_id": "shared-thread", **headers},
                },
            )
            return span.get_span_context()

    ctx_a, ctx_b = await asyncio.gather(
        asyncio.create_task(planner_a()),
        asyncio.create_task(planner_b()),
    )

    spans = exporter.get_finished_spans()
    _dump_spans(spans)
    by_name = {s.name: s for s in spans}
    alpha = by_name["invoke_agent worker-alpha"]
    beta = by_name["invoke_agent worker-beta"]

    assert ctx_a.trace_id != ctx_b.trace_id
    assert alpha.context.trace_id == ctx_a.trace_id
    assert alpha.parent is not None and alpha.parent.span_id == ctx_a.span_id
    assert beta.context.trace_id == ctx_b.trace_id
    assert beta.parent is not None and beta.parent.span_id == ctx_b.span_id
    print("  OK: Separate trace_ids and zero cross-contamination\n")


async def test_late_worker_after_planner_ends(
    tracer: tracing.AzureAIOpenTelemetryTracer,
    exporter: InMemorySpanExporter,
) -> None:
    """Worker starts AFTER the planner span has already ended."""
    print("=== Test 3: Late worker (planner already ended) ===")
    exporter.clear()

    worker = _make_simple_agent("late-worker", "late result")
    otel_tracer = otel_trace.get_tracer(__name__)

    headers: Dict[str, str] = {}
    with otel_tracer.start_as_current_span("fast-planner") as span:
        propagate.inject(headers)
        planner_ctx = span.get_span_context()

    # Planner span has ended; late worker still links via explicit W3C headers.
    await asyncio.create_task(
        worker.ainvoke(
            {"messages": [HumanMessage(content="late task")]},
            config={
                "callbacks": [tracer],
                "metadata": {"thread_id": "late-thread", **headers},
            },
        )
    )

    spans = exporter.get_finished_spans()
    _dump_spans(spans)
    by_name = {s.name: s for s in spans}
    late = by_name["invoke_agent late-worker"]
    assert late.context.trace_id == planner_ctx.trace_id
    assert late.parent is not None
    assert late.parent.span_id == planner_ctx.span_id
    print("  OK: Late worker linked under ended fast-planner via W3C traceparent\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    print("\nAsync trace propagation stress test (W3C traceparent)")
    print("=" * 55)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)

    tracer = tracing.AzureAIOpenTelemetryTracer(
        auto_configure_azure_monitor=False,
        enable_content_recording=True,
    )

    try:
        await test_happy_path(tracer, exporter)
        await test_concurrent_independent_planners(tracer, exporter)
        await test_late_worker_after_planner_ends(tracer, exporter)
    finally:
        provider.shutdown()

    print("All scenarios passed.")


if __name__ == "__main__":
    asyncio.run(main())
