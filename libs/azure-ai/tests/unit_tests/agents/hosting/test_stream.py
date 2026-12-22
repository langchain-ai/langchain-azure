# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Unit tests for the streaming converter (``_stream``)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("azure.ai.agentserver.responses")

from azure.ai.agentserver.responses import ResponseEventStream  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    AIMessageChunk,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402

from langchain_azure_ai.agents.hosting._converters._stream import (  # noqa: E402
    UsageAccumulator,
    _extract_checkpoint_ref,
    stream_graph_to_events,
)
from langchain_azure_ai.agents.hosting._responses import (  # noqa: E402
    METADATA_LANGGRAPH_CHECKPOINT_ID,
    METADATA_LANGGRAPH_THREAD_ID,
    CheckpointRef,
)


def _reasoning_chunk(
    text: str,
    *,
    message_id: str | None = None,
) -> AIMessageChunk:
    """Return an ``AIMessageChunk`` carrying a single reasoning summary fragment.

    Mirrors the content shape produced by a chat model configured with
    ``reasoning={"summary": "auto"}`` on the Responses path.
    """
    return AIMessageChunk(
        id=message_id,
        content=[
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": text}],
            },
        ],
    )


async def _agen(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


async def _drive(items: list[Any]) -> list[Any]:
    """Run *items* through the converter and return the emitted events.

    The host is responsible for the surrounding ``response.created`` /
    ``response.in_progress`` (and terminal ``response.completed``)
    lifecycle events, so emit those here too — the SDK's event-stream
    validator rejects any output item that is not bracketed by them.
    """
    stream = ResponseEventStream(response_id="resp-test")
    stream.emit_created()
    stream.emit_in_progress()
    events: list[Any] = []
    async for event in stream_graph_to_events(
        _agen(items),
        stream,
        cancellation_signal=asyncio.Event(),
    ):
        events.append(event)
    stream.emit_completed()
    return events


def _types(events: list[Any]) -> list[str]:
    return [event["type"] for event in events]


def _ai_message_with_usage(metadata: Any) -> AIMessage:
    message = AIMessage(content="")
    message.usage_metadata = cast(Any, metadata)
    return message


def test_usage_accumulator_accepts_partial_and_object_metadata() -> None:
    usage = UsageAccumulator()
    usage.add(
        _ai_message_with_usage(
            {
                "prompt_tokens": "7",
                "completion_tokens": 3,
                "input_token_details": None,
                "output_token_details": "invalid",
            }
        )
    )
    usage.add(
        _ai_message_with_usage(
            SimpleNamespace(
                input_tokens=5,
                output_tokens="2",
                input_token_details=SimpleNamespace(cache_read="4", cache_creation="6"),
                output_token_details=SimpleNamespace(reasoning=1),
            )
        )
    )

    assert usage.response_usage == {
        "input_tokens": 12,
        "input_tokens_details": {
            "cached_tokens": 4,
            "cache_write_tokens": 6,
        },
        "output_tokens": 5,
        "output_tokens_details": {"reasoning_tokens": 1},
        "total_tokens": 17,
    }


def test_usage_accumulator_preserves_cache_writes_in_completed_response() -> None:
    usage = UsageAccumulator()
    usage.add(
        AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "input_token_details": {"cache_read": 3, "cache_creation": 4},
            },
        )
    )
    stream = ResponseEventStream(response_id="resp-usage")
    stream.emit_created()
    stream.emit_in_progress()

    event = stream.emit_completed(usage=usage.response_usage)

    assert event["response"]["usage"]["input_tokens_details"] == {
        "cached_tokens": 3,
        "cache_write_tokens": 4,
    }


def test_usage_accumulator_ignores_malformed_metadata() -> None:
    usage = UsageAccumulator()

    usage.add(
        _ai_message_with_usage(
            {
                "input_tokens": "invalid",
                "input_token_details": object(),
            }
        )
    )

    assert usage.response_usage is None


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (None, None),
        ({}, None),
        ({"config": None}, None),
        ({"config": {"configurable": None}}, None),
        ({"config": {"configurable": {"checkpoint_id": ""}}}, None),
        ({"config": {"configurable": {"checkpoint_id": 1}}}, None),
        (
            {"config": {"configurable": {"thread_id": "thread-1"}}},
            None,
        ),
        (
            {
                "config": {
                    "configurable": {
                        "thread_id": "thread-1",
                        "checkpoint_id": "checkpoint-1",
                    }
                }
            },
            CheckpointRef("thread-1", "checkpoint-1"),
        ),
    ],
)
def test_extract_checkpoint_ref(
    payload: Any,
    expected: CheckpointRef | None,
) -> None:
    assert _extract_checkpoint_ref(payload) == expected


async def test_reasoning_chunk_emits_summary_text_delta() -> None:
    """A reasoning content block is surfaced as a ``reasoning`` output item
    with streaming ``reasoning_summary_text.delta`` events."""
    events = await _drive(
        [
            (
                "messages",
                (_reasoning_chunk("Let me think", message_id="msg-1"), {}),
            ),
            (
                "messages",
                (_reasoning_chunk(" about it.", message_id="msg-1"), {}),
            ),
        ]
    )

    types = _types(events)
    assert "response.output_item.added" in types
    assert "response.reasoning_summary_part.added" in types
    assert "response.reasoning_summary_text.delta" in types
    assert "response.reasoning_summary_text.done" in types
    assert "response.reasoning_summary_part.done" in types
    assert "response.output_item.done" in types

    deltas = [
        event["delta"]
        for event in events
        if event["type"] == "response.reasoning_summary_text.delta"
    ]
    assert deltas == ["Let me think", " about it."]


async def test_new_message_id_opens_a_new_reasoning_output_item() -> None:
    """Reasoning from separate AI messages must not share an output item."""
    events = await _drive(
        [
            (
                "messages",
                (_reasoning_chunk("first", message_id="msg-1"), {}),
            ),
            (
                "messages",
                (_reasoning_chunk("second", message_id="msg-2"), {}),
            ),
        ]
    )

    reasoning_items_added = [
        event
        for event in events
        if event["type"] == "response.output_item.added"
        and event["item"]["type"] == "reasoning"
    ]
    reasoning_items_done = [
        event
        for event in events
        if event["type"] == "response.output_item.done"
        and event["item"]["type"] == "reasoning"
    ]
    assert len(reasoning_items_added) == 2
    assert len(reasoning_items_done) == 2


async def test_reasoning_item_closes_before_assistant_text() -> None:
    """The reasoning item is finalized before any assistant message text,
    so the two output items never interleave."""
    events = await _drive(
        [
            ("messages", (_reasoning_chunk("thinking"), {})),
            ("messages", (AIMessageChunk(content="The answer is 42."), {})),
        ]
    )

    types = _types(events)
    reasoning_done = types.index("response.reasoning_summary_part.done")
    first_text_delta = types.index("response.output_text.delta")
    assert reasoning_done < first_text_delta

    text_deltas = [
        event["delta"]
        for event in events
        if event["type"] == "response.output_text.delta"
    ]
    assert "".join(text_deltas) == "The answer is 42."


async def test_empty_reasoning_fragment_separates_sections() -> None:
    """An empty summary fragment marks a new section and is rendered as a
    newline delta (only once content already exists)."""
    events = await _drive(
        [
            ("messages", (_reasoning_chunk("first"), {})),
            ("messages", (_reasoning_chunk(""), {})),
            ("messages", (_reasoning_chunk("second"), {})),
        ]
    )

    deltas = [
        event["delta"]
        for event in events
        if event["type"] == "response.reasoning_summary_text.delta"
    ]
    assert deltas == ["first", "\n", "second"]


async def test_leading_empty_reasoning_fragment_is_dropped() -> None:
    """A leading empty fragment does not emit a spurious newline, and does not
    open a reasoning output item or summary part before real content arrives."""
    events = await _drive(
        [
            ("messages", (_reasoning_chunk(""), {})),
            ("messages", (_reasoning_chunk("body"), {})),
        ]
    )

    deltas = [
        event["delta"]
        for event in events
        if event["type"] == "response.reasoning_summary_text.delta"
    ]
    assert deltas == ["body"]

    reasoning_items_added = [
        event
        for event in events
        if event["type"] == "response.output_item.added"
        and event["item"]["type"] == "reasoning"
    ]
    assert len(reasoning_items_added) == 1


async def test_lone_leading_empty_reasoning_fragment_opens_no_item() -> None:
    """A lone leading empty fragment opens no reasoning item or part, so the
    stream emits no reasoning output at all and ``flush`` cannot close a
    spurious empty reasoning item."""
    events = await _drive([("messages", (_reasoning_chunk(""), {}))])

    types = _types(events)
    assert not any(typename.startswith("response.reasoning") for typename in types)
    assert not any(
        event["type"] == "response.output_item.added"
        and event["item"]["type"] == "reasoning"
        for event in events
    )


async def test_reasoning_item_closes_before_tool_call() -> None:
    """The reasoning item is finalized before a function call opens."""
    update = {
        "agent": {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_weather", "id": "call_1", "args": {"city": "X"}}
                    ],
                )
            ]
        }
    }
    events = await _drive(
        [
            ("messages", (_reasoning_chunk("deciding to call a tool"), {})),
            ("updates", update),
        ]
    )

    types = _types(events)
    reasoning_done = types.index("response.reasoning_summary_part.done")
    function_call = types.index("response.function_call_arguments.delta")
    assert reasoning_done < function_call


async def test_reasoning_item_closes_before_tool_output() -> None:
    """The reasoning item is finalized before a function-call output opens."""
    update = {
        "tools": {"messages": [ToolMessage(content="sunny", tool_call_id="call_1")]}
    }
    events = await _drive(
        [
            ("messages", (_reasoning_chunk("inspecting the tool result"), {})),
            ("updates", update),
        ]
    )

    types = _types(events)
    assert "response.reasoning_summary_part.done" in types

    reasoning_item_done = next(
        index
        for index, event in enumerate(events)
        if event["type"] == "response.output_item.done"
        and event["item"]["type"] == "reasoning"
    )
    tool_output_item_added = next(
        index
        for index, event in enumerate(events)
        if event["type"] == "response.output_item.added"
        and event["item"]["type"] == "function_call_output"
    )
    assert reasoning_item_done < tool_output_item_added


async def test_chunk_without_reasoning_emits_no_reasoning_events() -> None:
    """Plain text chunks must not produce any reasoning events."""
    events = await _drive([("messages", (AIMessageChunk(content="hello world"), {}))])

    types = _types(events)
    assert not any(typename.startswith("response.reasoning") for typename in types)
    assert "response.output_text.delta" in types


async def test_whole_ai_message_is_streamed() -> None:
    """A node that returns an ``AIMessage`` without calling an LLM publishes a
    whole message (not a chunk) on the ``messages`` channel; its text must
    still reach the client."""
    events = await _drive(
        [
            (
                "messages",
                (AIMessage(content="Trip confirmed.", id="msg-1"), {}),
            ),
            (
                "updates",
                {"finalize": {"messages": [AIMessage(content="ignored", id=None)]}},
            ),
        ]
    )

    text_deltas = [
        event["delta"]
        for event in events
        if event["type"] == "response.output_text.delta"
    ]
    assert text_deltas == ["Trip confirmed."]


async def test_ai_message_in_updates_does_not_duplicate_text() -> None:
    """LangGraph deduplicates on the ``messages`` channel, so the finished
    ``AIMessage`` echoed back in ``updates`` must not re-emit its text."""
    message = AIMessage(content="The answer is 42.", id="msg-1")
    events = await _drive(
        [
            ("messages", (AIMessageChunk(content="The answer ", id="msg-1"), {})),
            ("messages", (AIMessageChunk(content="is 42.", id="msg-1"), {})),
            ("updates", {"agent": {"messages": [message]}}),
        ]
    )

    text_deltas = [
        event["delta"]
        for event in events
        if event["type"] == "response.output_text.delta"
    ]
    assert text_deltas == ["The answer ", "is 42."]
    assert _types(events).count("response.output_item.added") == 1


async def test_new_message_id_opens_a_new_output_item() -> None:
    """Two messages emitted within one superstep must not be glued into a
    single ``message`` output item."""
    events = await _drive(
        [
            ("messages", (AIMessage(content="first", id="msg-1"), {})),
            ("messages", (AIMessage(content="second", id="msg-2"), {})),
        ]
    )

    types = _types(events)
    assert types.count("response.output_item.added") == 2
    done_texts = [
        event["text"]
        for event in events
        if event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["first", "second"]


async def test_tool_message_on_messages_channel_is_ignored() -> None:
    """``ToolMessage`` also reaches the ``messages`` channel; it is surfaced
    from ``updates`` instead, so it must produce no message item here."""
    events = await _drive(
        [("messages", (ToolMessage(content="sunny", tool_call_id="call_1"), {}))]
    )

    assert events == []


async def test_tool_results_from_a_list_of_node_updates_are_emitted() -> None:
    """``ToolNode`` writes each result separately when a parallel tool returns
    a ``Command``, so LangGraph emits the node's update as a list."""
    update = {
        "tools": [
            {"messages": [ToolMessage(content="sunny", tool_call_id="call_1")]},
            {"messages": [ToolMessage(content="rainy", tool_call_id="call_2")]},
        ]
    }
    events = await _drive([("updates", update)])

    added = [
        (event["item"]["type"], event["item"]["call_id"])
        for event in events
        if event["type"] == "response.output_item.added"
    ]
    assert added == [
        ("function_call_output", "call_1"),
        ("function_call_output", "call_2"),
    ]


async def test_single_message_node_updates_are_emitted() -> None:
    """Nodes can return one message instead of a list, which
    ``add_messages`` accepts."""
    tool_call = AIMessage(
        content="",
        id="msg-1",
        tool_calls=[{"name": "get_weather", "id": "call_1", "args": {"city": "X"}}],
    )
    events = await _drive(
        [
            ("updates", {"agent": {"messages": tool_call}}),
            (
                "updates",
                {
                    "tools": {
                        "messages": ToolMessage(content="sunny", tool_call_id="call_1")
                    }
                },
            ),
        ]
    )

    added = [
        (event["item"]["type"], event["item"]["call_id"])
        for event in events
        if event["type"] == "response.output_item.added"
    ]
    assert added == [
        ("function_call", "call_1"),
        ("function_call_output", "call_1"),
    ]


async def test_message_like_text_in_node_updates_is_emitted() -> None:
    """``add_messages`` accepts tuples and dicts, which LangGraph never
    publishes on the ``messages`` channel, so their text comes from
    ``updates``."""
    events = await _drive(
        [
            ("updates", {"agent": {"messages": [("ai", "first")]}}),
            (
                "updates",
                {"agent": {"messages": {"role": "assistant", "content": "second"}}},
            ),
        ]
    )

    assert _types(events).count("response.output_item.added") == 2
    done_texts = [
        event["text"]
        for event in events
        if event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["first", "second"]


async def test_message_like_tool_items_in_node_updates_are_emitted() -> None:
    tool_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"name": "get_weather", "id": "call_1", "args": {"city": "X"}}],
    }
    tool_result = {"role": "tool", "content": "sunny", "tool_call_id": "call_1"}
    events = await _drive(
        [
            ("updates", {"agent": {"messages": [tool_call]}}),
            ("updates", {"tools": {"messages": [tool_result]}}),
        ]
    )

    added = [
        (event["item"]["type"], event["item"]["call_id"])
        for event in events
        if event["type"] == "response.output_item.added"
    ]
    assert added == [
        ("function_call", "call_1"),
        ("function_call_output", "call_1"),
    ]


@pytest.mark.parametrize(
    "value",
    [
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "content": "", "tool_calls": [None]},
    ],
)
async def test_malformed_message_like_value_is_skipped(value: dict[str, Any]) -> None:
    """A custom reducer can accept values that ``add_messages`` rejects. The
    rest of the update is still emitted."""
    events = await _drive(
        [("updates", {"agent": {"messages": [value, ("ai", "hello")]}})]
    )

    done_texts = [
        event["text"]
        for event in events
        if event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["hello"]


async def test_message_only_in_node_updates_is_emitted() -> None:
    """LangGraph 1.3 converts tuples to messages with an id in ``updates``, but
    still doesn't publish them on the ``messages`` channel."""
    events = await _drive(
        [
            (
                "updates",
                {"agent": {"messages": [AIMessage(content="hello", id="msg-1")]}},
            )
        ]
    )

    done_texts = [
        event["text"]
        for event in events
        if event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["hello"]


async def test_message_like_values_keep_their_order_behind_a_streaming_message() -> (
    None
):
    """Output that waits for a parallel message is published in the order of
    the update."""
    tool_call = {"name": "get_weather", "id": "call_1", "args": {}}
    events = await _drive(
        [
            ("messages", (AIMessageChunk(content="streamed", id="msg-1"), {})),
            (
                "updates",
                {
                    "other": {
                        "messages": [
                            ("ai", "first"),
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [tool_call],
                            },
                            {
                                "role": "tool",
                                "content": "sunny",
                                "tool_call_id": "call_1",
                            },
                            ("ai", "second"),
                        ]
                    }
                },
            ),
            (
                "updates",
                {"agent": {"messages": [AIMessage(content="streamed", id="msg-1")]}},
            ),
        ]
    )

    added = [
        event["item"]["type"]
        for event in events
        if event["type"] == "response.output_item.added"
    ]
    assert added == [
        "message",
        "message",
        "function_call",
        "function_call_output",
        "message",
    ]


async def test_streamed_message_returned_with_its_id_is_not_duplicated() -> None:
    """Only the id tells a copy of a streamed message from another message that
    has the same text."""
    message = AIMessage(content="The answer is 42.", id="msg-1")
    events = await _drive(
        [
            ("messages", (AIMessageChunk(content="The answer ", id="msg-1"), {})),
            ("messages", (AIMessageChunk(content="is 42.", id="msg-1"), {})),
            (
                "updates",
                {
                    "agent": {
                        "messages": [
                            message.model_dump(),
                            {**message.model_dump(), "id": "msg-2"},
                            ("ai", "The answer is 42."),
                        ]
                    }
                },
            ),
        ]
    )

    done_texts = [
        event["text"]
        for event in events
        if event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["The answer is 42."] * 3


@pytest.mark.parametrize("as_dict", [False, True])
async def test_checkpointed_message_like_text_is_not_emitted_again(
    as_dict: bool,
) -> None:
    """A node can return the messages of earlier turns as dicts, and a reducer
    can keep them as dicts in the state."""
    previous = AIMessage(content="first", id="msg-1")
    events = await _drive(
        [
            (
                "checkpoints",
                {
                    "config": {"configurable": {"thread_id": "t"}},
                    "values": {
                        "messages": [previous.model_dump() if as_dict else previous]
                    },
                },
            ),
            (
                "updates",
                {"agent": {"messages": [previous.model_dump(), ("ai", "second")]}},
            ),
        ]
    )

    done_texts = [
        event["text"]
        for event in events
        if isinstance(event, dict) and event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["second"]


async def test_node_cache_hit_after_a_repeated_update_is_emitted() -> None:
    """On resume, LangGraph first repeats the update of each finished run, also
    of one that returned nothing. A node cache hit of the interrupted run is
    marked the same way."""
    cached = {"__metadata__": {"cached": True}}
    events = await _drive(
        [
            (
                "checkpoints",
                {
                    "config": {"configurable": {"thread_id": "t"}},
                    "values": {"messages": []},
                    "tasks": [
                        {"name": "worker", "result": None},
                        {"name": "worker", "result": {"messages": [("ai", "first")]}},
                        {"name": "worker", "interrupts": [{"value": "question"}]},
                    ],
                },
            ),
            ("updates", {"worker": None, **cached}),
            ("updates", {"worker": {"messages": [("ai", "first")]}, **cached}),
            ("updates", {"worker": {"messages": [("ai", "second")]}, **cached}),
        ]
    )

    done_texts = [
        event["text"]
        for event in events
        if isinstance(event, dict) and event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["second"]


async def test_message_like_text_of_finished_node_is_emitted_after_failure() -> None:
    """Without an interrupt, no earlier response has a finished node's text."""
    failed = False

    def finished(state: MessagesState) -> dict[str, Any]:
        return {"messages": [("ai", "finished")]}

    async def retried(state: MessagesState) -> dict[str, Any]:
        nonlocal failed
        if not failed:
            failed = True
            # Let the other node finish first.
            await asyncio.sleep(0.05)
            raise RuntimeError("failed")
        return {"messages": [("ai", "retried")]}

    builder = StateGraph(MessagesState)
    builder.add_node("finished", finished)
    builder.add_node("retried", retried)
    builder.add_edge(START, "finished")
    builder.add_edge(START, "retried")
    graph = builder.compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "t"}}
    with pytest.raises(RuntimeError, match="failed"):
        await graph.ainvoke(cast(Any, {"messages": [("user", "hi")]}), config)
    chunks = [
        chunk
        async for chunk in graph.astream(
            None, config, stream_mode=["updates", "messages", "checkpoints"]
        )
    ]
    events = await _drive(chunks)

    done_texts = [
        event["text"]
        for event in events
        if isinstance(event, dict) and event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["finished", "retried"]


async def test_finished_node_output_is_emitted_after_parallel_failure() -> None:
    """A step in which a node failed ends in a failed response, even if another
    node was interrupted in it."""
    events = await _drive(
        [
            (
                "checkpoints",
                {
                    "config": {"configurable": {"thread_id": "t"}},
                    "values": {"messages": []},
                    "tasks": [
                        {"name": "finished", "result": {"messages": [("ai", "hi")]}},
                        {"name": "asking", "interrupts": [{"value": "question"}]},
                        {"name": "failed", "error": "RuntimeError('failed')"},
                    ],
                },
            ),
            (
                "updates",
                {
                    "finished": {"messages": [("ai", "hi")]},
                    "__metadata__": {"cached": True},
                },
            ),
        ]
    )

    done_texts = [
        event["text"]
        for event in events
        if isinstance(event, dict) and event["type"] == "response.output_text.done"
    ]
    assert done_texts == ["hi"]


async def test_checkpoint_event_captures_config_and_commits_response() -> None:
    stream = ResponseEventStream(response_id="resp-test")
    stream.emit_created()
    stream.emit_in_progress()
    events = [
        event
        async for event in stream_graph_to_events(
            _agen(
                [
                    (
                        "messages",
                        (AIMessage(content="committed", id="msg-1"), {}),
                    ),
                    (
                        "checkpoints",
                        {
                            "config": {
                                "configurable": {
                                    "thread_id": "thread-1",
                                    "checkpoint_id": "checkpoint-1",
                                }
                            }
                        },
                    ),
                ]
            ),
            stream,
            cancellation_signal=asyncio.Event(),
        )
    ]
    stream.emit_completed()

    assert events[-2]["type"] == "response.output_item.done"
    assert type(events[-1]).__name__ == "ResponseCheckpointEvent"
    assert stream.internal_metadata[METADATA_LANGGRAPH_CHECKPOINT_ID] == "checkpoint-1"
    assert stream.internal_metadata[METADATA_LANGGRAPH_THREAD_ID] == "thread-1"


async def test_checkpoint_encodes_internal_metadata() -> None:
    stream = ResponseEventStream(response_id="resp-test")
    stream.emit_created()
    stream.emit_in_progress()
    events = stream_graph_to_events(
        _agen(
            [
                (
                    "checkpoints",
                    {
                        "config": {
                            "configurable": {
                                "thread_id": "thread-1",
                                "checkpoint_id": "checkpoint-1",
                            }
                        }
                    },
                )
            ]
        ),
        stream,
        cancellation_signal=asyncio.Event(),
    )

    checkpoint = await anext(events)
    persisted_metadata = checkpoint.response["metadata"]["_internal_metadata"]

    assert isinstance(persisted_metadata, str)
    assert json.loads(persisted_metadata) == {
        METADATA_LANGGRAPH_THREAD_ID: "thread-1",
        METADATA_LANGGRAPH_CHECKPOINT_ID: "checkpoint-1",
    }

    with pytest.raises(StopAsyncIteration):
        await anext(events)
    assert stream.internal_metadata == {
        METADATA_LANGGRAPH_THREAD_ID: "thread-1",
        METADATA_LANGGRAPH_CHECKPOINT_ID: "checkpoint-1",
    }


async def test_checkpoint_without_id_does_not_store_metadata() -> None:
    stream = ResponseEventStream(response_id="resp-test")
    stream.emit_created()
    stream.emit_in_progress()

    events = [
        event
        async for event in stream_graph_to_events(
            _agen(
                [
                    (
                        "checkpoints",
                        {"config": {"configurable": {"thread_id": "thread-1"}}},
                    )
                ]
            ),
            stream,
            cancellation_signal=asyncio.Event(),
        )
    ]

    assert type(events[-1]).__name__ == "ResponseCheckpointEvent"
    assert METADATA_LANGGRAPH_CHECKPOINT_ID not in stream.internal_metadata
    assert METADATA_LANGGRAPH_THREAD_ID not in stream.internal_metadata


async def test_checkpointed_tool_items_are_not_emitted_again() -> None:
    """A node can return messages from earlier turns, e.g.
    ``SummarizationMiddleware`` keeping recent messages. Tool calls and
    results already in the checkpointed state were emitted by earlier
    responses, so only the new tool call is emitted."""
    earlier_call = AIMessage(
        content="",
        id="msg-1",
        tool_calls=[{"name": "get_weather", "id": "call_1", "args": {"city": "X"}}],
    )
    earlier_result = ToolMessage(content="sunny", tool_call_id="call_1", id="msg-2")
    new_call = AIMessage(
        content="",
        id="msg-3",
        tool_calls=[{"name": "get_weather", "id": "call_2", "args": {"city": "Y"}}],
    )
    events = await _drive(
        [
            (
                "checkpoints",
                {
                    "config": {"configurable": {"thread_id": "thread-1"}},
                    "values": {"messages": [earlier_call, earlier_result]},
                },
            ),
            (
                "updates",
                {"model": {"messages": [earlier_call, earlier_result, new_call]}},
            ),
        ]
    )

    added = [
        (event["item"]["type"], event["item"]["call_id"])
        for event in events
        if isinstance(event, dict) and event["type"] == "response.output_item.added"
    ]
    assert added == [("function_call", "call_2")]


async def test_tool_call_of_message_without_id_is_not_taken_for_history() -> None:
    """Without an id, a message can't be matched with one in the state."""
    tool_call = {"name": "get_weather", "id": "call_1", "args": {}}
    events = await _drive(
        [
            ("values", {"messages": [AIMessage(content="", tool_calls=[tool_call])]}),
            (
                "updates",
                {
                    "model": {
                        "messages": [AIMessage(content="", tool_calls=[tool_call])]
                    }
                },
            ),
        ]
    )

    added = [
        event["item"]["call_id"]
        for event in events
        if event["type"] == "response.output_item.added"
    ]
    assert added == ["call_1"]


async def test_checkpoint_event_is_committed_after_cancellation() -> None:
    stream = ResponseEventStream(response_id="resp-test")
    stream.emit_created()
    stream.emit_in_progress()
    cancellation_signal = asyncio.Event()

    async def graph_stream() -> AsyncIterator[Any]:
        yield ("updates", {})
        cancellation_signal.set()
        yield (
            "checkpoints",
            {
                "config": {
                    "configurable": {
                        "thread_id": "thread-1",
                        "checkpoint_id": "checkpoint-1",
                    }
                }
            },
        )

    events = [
        event
        async for event in stream_graph_to_events(
            graph_stream(),
            stream,
            cancellation_signal=cancellation_signal,
        )
    ]
    stream.emit_completed()

    assert len(events) == 1
    assert type(events[0]).__name__ == "ResponseCheckpointEvent"
