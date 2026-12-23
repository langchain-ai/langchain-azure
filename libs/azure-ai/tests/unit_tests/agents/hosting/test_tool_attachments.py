# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tool attachments reach Responses clients without exposing private artifacts."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Annotated, Any, cast

import pytest

pytest.importorskip("azure.ai.agentserver.responses")

from anthropic.types import DocumentBlockParam  # noqa: E402
from azure.ai.agentserver.responses import ResponseEventStream  # noqa: E402
from langchain_anthropic import ChatAnthropic  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.tools import InjectedToolCallId, tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode  # noqa: E402
from langgraph.types import Command  # noqa: E402
from openai.types.responses import ResponseOutputItem  # noqa: E402
from pydantic import SecretStr, TypeAdapter  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from langchain_azure_ai.agents.hosting import ResponsesHostServer  # noqa: E402
from langchain_azure_ai.agents.hosting._converters import (
    items_to_messages,  # noqa: E402
    state_to_events,  # noqa: E402
)
from langchain_azure_ai.agents.hosting._converters._utils import tool_output  # noqa: E402

IMAGE = {
    "type": "input_image",
    "image_url": "https://example.com/chart.png",
    "detail": "high",
}
FILE = {"type": "input_file", "file_id": "file-report", "filename": "report.pdf"}
ATTACHMENTS = [
    IMAGE,
    FILE,
    {"type": "input_image", "file_id": "file-image"},
    {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="},
    {"type": "input_file", "file_url": "https://example.com/report.pdf"},
    {
        "type": "input_file",
        "file_data": "data:application/pdf;base64,aGVsbG8=",
        "filename": "report.pdf",
    },
]


@pytest.mark.parametrize("block", ATTACHMENTS)
def test_replayed_tool_attachments_round_trip(block: dict[str, Any]) -> None:
    content = [{"type": "input_text", "text": "before"}, block]
    original = deepcopy(content)
    message = items_to_messages(
        [{"type": "function_call_output", "call_id": "call-1", "output": content}]
    )[0]
    expected = deepcopy(original)
    if expected[1]["type"] == "input_image":
        expected[1].setdefault("detail", "auto")
    assert tool_output(message.content) == expected
    assert content == original


def test_replayed_empty_mime_data_url_round_trips() -> None:
    attachment = {
        "type": "input_file",
        "file_data": "data:;base64,aGVsbG8=",
        "filename": "report.pdf",
    }
    message = items_to_messages(
        [{"type": "function_call_output", "call_id": "call-1", "output": [attachment]}]
    )[0]
    assert tool_output(message.content) == [
        {
            "type": "input_file",
            "file_data": "data:application/pdf;base64,aGVsbG8=",
            "filename": "report.pdf",
        }
    ]


def test_replayed_empty_base64_file_data_round_trips() -> None:
    attachment = {
        "type": "input_file",
        "file_data": "data:application/pdf;base64,",
        "filename": "empty.pdf",
    }
    message = items_to_messages(
        [{"type": "function_call_output", "call_id": "call-1", "output": [attachment]}]
    )[0]
    assert tool_output(message.content) == [attachment]


@pytest.mark.parametrize(
    "block,expected",
    [
        (
            {"type": "image", "base64": "aGVsbG8=", "mime_type": "image/png"},
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,aGVsbG8=",
                "detail": "auto",
            },
        ),
        (
            {"type": "image", "file_id": "file-image"},
            {"type": "input_image", "file_id": "file-image", "detail": "auto"},
        ),
        (
            {
                "type": "file",
                "base64": "aGVsbG8=",
                "mime_type": "application/pdf",
                "extras": {"filename": "report.pdf"},
            },
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,aGVsbG8=",
                "filename": "report.pdf",
            },
        ),
        (
            {
                "type": "image",
                "base64": "aGVsbG8=",
                "mime_type": "image/png",
                "extras": {"detail": None},
            },
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,aGVsbG8=",
                "detail": "auto",
            },
        ),
        (
            {
                "type": "image",
                "base64": "aGVsbG8=",
                "mime_type": "image/png",
                "extras": "not-a-dict",
            },
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,aGVsbG8=",
                "detail": "auto",
            },
        ),
        (
            {"type": "input_image", "file_id": "file-image", "detail": None},
            {"type": "input_image", "file_id": "file-image", "detail": "auto"},
        ),
        (
            {"type": "input_image", "file_id": "file-image", "detail": ""},
            {"type": "input_image", "file_id": "file-image", "detail": "auto"},
        ),
        (
            {"type": "image_url", "image_url": "https://example.com/chart.png"},
            {
                "type": "input_image",
                "image_url": "https://example.com/chart.png",
                "detail": "auto",
            },
        ),
        (
            {
                "type": "file",
                "file": {
                    "file_data": "data:application/pdf;base64,aGVsbG8=",
                    "filename": "report.pdf",
                },
            },
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,aGVsbG8=",
                "filename": "report.pdf",
            },
        ),
        (
            {"type": "file", "file": {"file_id": "file-report"}},
            {"type": "input_file", "file_id": "file-report"},
        ),
        (
            {"type": "image", "source_type": "id", "id": "file-image"},
            {"type": "input_image", "file_id": "file-image", "detail": "auto"},
        ),
        (
            {
                "type": "file",
                "source_type": "id",
                "id": "file-report",
                "metadata": {"filename": "report.pdf"},
            },
            {
                "type": "input_file",
                "file_id": "file-report",
                "filename": "report.pdf",
            },
        ),
        (
            {
                "type": "file",
                "id": "lc_block_1",
                "url": "https://example.com/report.pdf",
            },
            {"type": "input_file", "file_url": "https://example.com/report.pdf"},
        ),
        (
            {
                "type": "file",
                "url": "data:application/pdf;base64,aGVsbG8=",
                "extras": {"filename": "report.pdf"},
            },
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,aGVsbG8=",
                "filename": "report.pdf",
            },
        ),
        (
            {
                "type": "file",
                "file": {
                    "url": "data:application/pdf;base64,aGVsbG8=",
                    "filename": "report.pdf",
                },
            },
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,aGVsbG8=",
                "filename": "report.pdf",
            },
        ),
        (
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/chart.png", "detail": "auto"},
                "prompt_cache_breakpoint": {"mode": "explicit"},
            },
            {
                "type": "input_image",
                "image_url": "https://example.com/chart.png",
                "detail": "auto",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            },
        ),
        (
            {
                "type": "file",
                "file_id": "file-report",
                "extras": {"prompt_cache_breakpoint": {"mode": "explicit"}},
            },
            {
                "type": "input_file",
                "file_id": "file-report",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            },
        ),
    ],
)
def test_standard_tool_attachments_reach_client(
    block: dict[str, Any], expected: dict[str, Any]
) -> None:
    content = [{"type": "text", "text": "before"}, block]
    original = deepcopy(content)
    output = tool_output(content)
    assert output == [{"type": "input_text", "text": "before"}, expected]
    TypeAdapter(ResponseOutputItem).validate_python(
        {
            "id": "fco_1",
            "type": "function_call_output",
            "call_id": "call-1",
            "status": "completed",
            "output": output,
        },
        strict=True,
    )
    assert content == original


@pytest.mark.parametrize("block", ATTACHMENTS)
@pytest.mark.parametrize("mode", ["state", "json", "sse"])
async def test_tool_attachments_reach_client(block: dict[str, Any], mode: str) -> None:
    message = ToolMessage(
        content=[{"type": "text", "text": "before"}, block, "after"],
        tool_call_id="call-1",
        artifact={"private": "not-for-the-client"},
    )
    original = message.model_copy(deep=True)
    messages = [
        AIMessage(
            content="", tool_calls=[{"id": "call-1", "name": "report", "args": {}}]
        ),
        message,
        AIMessage(content="Report ready"),
    ]
    events: list[Any] = []
    if mode == "state":
        stream = ResponseEventStream(response_id="resp-tools")
        stream.emit_created()
        stream.emit_in_progress()
        events = [e async for e in state_to_events({"messages": messages}, stream)]
        response = stream.emit_completed()["response"]
    else:
        graph = StateGraph(MessagesState)
        graph.add_node("report", lambda _: {"messages": deepcopy(messages)})
        graph.add_edge(START, "report")
        graph.add_edge("report", END)
        with TestClient(ResponsesHostServer(graph.compile()).app) as client:
            result = client.post(
                "/responses",
                json={
                    "input": "Make a report",
                    "stream": mode == "sse",
                },
            )
            assert result.status_code == 200, result.text
            if mode == "sse":
                events = [
                    json.loads(line[5:].strip())
                    for line in result.text.splitlines()
                    if line.startswith("data:") and line[5:].strip() != "[DONE]"
                ]
                response = next(
                    e["response"] for e in events if e["type"] == "response.completed"
                )
            else:
                response = result.json()
    assert response["status"] == "completed"
    outputs = [
        item for item in response["output"] if item["type"] == "function_call_output"
    ]
    assert len(outputs) == 1
    parsed: ResponseOutputItem = TypeAdapter(ResponseOutputItem).validate_python(
        outputs[0], strict=True
    )
    assert parsed.type == "function_call_output"
    assert parsed.model_dump(exclude_none=True)["output"] == outputs[0]["output"]
    expected = deepcopy(block)
    if expected["type"] == "input_image":
        expected.setdefault("detail", "auto")
    expected_parts = [
        {"type": "input_text", "text": "before"},
        expected,
        {"type": "input_text", "text": "after"},
    ]
    assert outputs[0]["call_id"] == "call-1"
    assert outputs[0]["output"] == expected_parts
    assert "not-for-the-client" not in json.dumps(response)
    assert message == original
    if events:
        for event_type in ("response.output_item.added", "response.output_item.done"):
            items = [
                e["item"]
                for e in events
                if e["type"] == event_type
                and e["item"]["type"] == "function_call_output"
            ]
            assert len(items) == 1
            assert items[0]["output"] == expected_parts
    cast(dict[str, Any], outputs[0]["output"][1])["mutated"] = True
    assert message == original


@pytest.mark.parametrize(
    "content,expected",
    [
        ("plain", "plain"),
        (["one", {"type": "text", "text": "two"}], "onetwo"),
        ([], ""),
    ],
)
async def test_text_only_tool_output_is_unchanged(content: Any, expected: str) -> None:
    stream = ResponseEventStream(response_id="resp-text")
    stream.emit_created()
    stream.emit_in_progress()
    message = ToolMessage(
        content=content, tool_call_id="call-1", artifact={"private": "data"}
    )
    _ = [e async for e in state_to_events({"messages": [message]}, stream)]
    item = stream.emit_completed()["response"]["output"][0]
    assert item["type"] == "function_call_output"
    assert item["output"] == expected


@pytest.mark.parametrize("block", [IMAGE, FILE])
async def test_attachment_only_tool_result_is_not_empty(block: dict[str, Any]) -> None:
    stream = ResponseEventStream(response_id="resp-attachment")
    stream.emit_created()
    stream.emit_in_progress()
    message = ToolMessage(content=[block], tool_call_id="call-1")
    _ = [e async for e in state_to_events({"messages": [message]}, stream)]
    item = stream.emit_completed()["response"]["output"][0]
    assert item["type"] == "function_call_output"
    assert item["output"] == [block]


@pytest.mark.parametrize("streaming", [False, True])
def test_tool_node_mixed_attachments_reach_http_client(streaming: bool) -> None:
    expected: list[Any] = [{"type": "input_text", "text": "report"}, IMAGE, FILE]

    @tool
    def report(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        """Return native attachment parts through a graph state update."""
        # ToolNode stringifies a direct ToolMessage with unknown block types.
        # Command is the supported state-update path for native Responses parts.
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        tool_call_id=tool_call_id,
                        content=deepcopy(expected),
                    )
                ]
            }
        )

    graph = StateGraph(MessagesState)
    graph.add_node(
        "plan",
        lambda _: {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "report", "id": "call-report", "args": {}}],
                )
            ]
        },
    )
    graph.add_node("tools", ToolNode([report]))
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "tools")
    graph.add_edge("tools", END)
    with TestClient(ResponsesHostServer(graph.compile()).app) as client:
        result = client.post(
            "/responses",
            json={
                "input": "Make a report",
                "stream": streaming,
            },
        )
    assert result.status_code == 200
    if streaming:
        events = [
            json.loads(line[5:].strip())
            for line in result.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        response = next(
            e["response"] for e in events if e["type"] == "response.completed"
        )
        for event_type in ("response.output_item.added", "response.output_item.done"):
            items = [
                e["item"]
                for e in events
                if e["type"] == event_type
                and e["item"]["type"] == "function_call_output"
            ]
            assert len(items) == 1
            assert items[0]["output"] == expected
    else:
        response = result.json()
    assert response["status"] == "completed"
    items = [i for i in response["output"] if i["type"] == "function_call_output"]
    assert len(items) == 1
    assert items[0]["call_id"] == "call-report"
    assert items[0]["output"] == expected


@pytest.mark.parametrize("streaming", [False, True])
def test_tool_node_standard_attachments_reach_http_client(streaming: bool) -> None:
    @tool
    def report() -> list[dict[str, Any]]:
        """Return standard LangChain attachment blocks directly without Command."""
        return [
            {"type": "text", "text": "report"},
            {
                "type": "image",
                "url": "https://example.com/chart.png",
                "extras": {"detail": "high"},
            },
            {
                "type": "file",
                "base64": "aGVsbG8=",
                "mime_type": "application/pdf",
                "extras": {"filename": "report.pdf"},
            },
        ]

    expected: list[Any] = [
        {"type": "input_text", "text": "report"},
        IMAGE,
        {
            "type": "input_file",
            "file_data": "data:application/pdf;base64,aGVsbG8=",
            "filename": "report.pdf",
        },
    ]
    graph = StateGraph(MessagesState)
    graph.add_node(
        "plan",
        lambda _: {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "report", "id": "call-report", "args": {}}],
                )
            ]
        },
    )
    graph.add_node("tools", ToolNode([report]))
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "tools")
    graph.add_edge("tools", END)
    with TestClient(ResponsesHostServer(graph.compile()).app) as client:
        result = client.post(
            "/responses",
            json={
                "input": "Make a report",
                "stream": streaming,
            },
        )
    assert result.status_code == 200
    if streaming:
        events = [
            json.loads(line[5:].strip())
            for line in result.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        response = next(
            e["response"] for e in events if e["type"] == "response.completed"
        )
    else:
        response = result.json()
    assert response["status"] == "completed"
    items = [i for i in response["output"] if i["type"] == "function_call_output"]
    assert len(items) == 1
    TypeAdapter(ResponseOutputItem).validate_python(items[0], strict=True)
    assert items[0]["call_id"] == "call-report"
    assert items[0]["output"] == expected


def test_named_pdf_tool_attachment_survives_response_replay() -> None:
    pdf_url = "https://example.com/report.pdf"
    expected_file = {
        "type": "input_file",
        "file_url": pdf_url,
        "filename": "report.pdf",
    }
    anthropic = ChatAnthropic(model="test", api_key=SecretStr("test"))
    openai = ChatOpenAI(model="test", api_key=SecretStr("test"), use_responses_api=True)
    anthropic_outputs: list[Any] = []
    openai_outputs: list[Any] = []

    @tool
    def report() -> list[dict[str, Any]]:
        """Return a named PDF by URL."""
        return [{"type": "file", "url": pdf_url, "extras": {"filename": "report.pdf"}}]

    def next_node(state: MessagesState) -> str:
        return (
            "read_result"
            if any(isinstance(message, ToolMessage) for message in state["messages"])
            else "plan"
        )

    def read_result(state: MessagesState) -> dict[str, Any]:
        messages = state["messages"]
        anthropic_payload = anthropic._get_request_payload(messages)["messages"]
        anthropic_outputs.extend(
            block["content"]
            for message in anthropic_payload
            if isinstance(message["content"], list)
            for block in message["content"]
            if block["type"] == "tool_result"
        )
        openai_outputs.extend(
            item["output"]
            for item in openai._get_request_payload(messages)["input"]
            if item["type"] == "function_call_output"
        )
        return {"messages": [AIMessage(content="Read the report")]}

    graph = StateGraph(MessagesState)
    graph.add_node(
        "plan",
        lambda _: {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "report", "id": "call-report", "args": {}}],
                )
            ]
        },
    )
    graph.add_node("tools", ToolNode([report]))
    graph.add_node("read_result", read_result)
    graph.add_conditional_edges(START, next_node, ["plan", "read_result"])
    graph.add_edge("plan", "tools")
    graph.add_edge("tools", "read_result")
    graph.add_edge("read_result", END)

    with TestClient(ResponsesHostServer(graph.compile()).app) as client:
        first = client.post("/responses", json={"input": "Get the report"})
        assert first.status_code == 200
        first_response = first.json()
        assert first_response["status"] == "completed"
        second = client.post(
            "/responses",
            json={"input": "Use it", "previous_response_id": first_response["id"]},
        )
        assert second.status_code == 200
        assert second.json()["status"] == "completed"

    outputs = [
        item["output"]
        for item in first_response["output"]
        if item["type"] == "function_call_output"
    ]
    assert outputs == [[expected_file]]
    expected_document = {"type": "document", "source": {"type": "url", "url": pdf_url}}
    assert anthropic_outputs == [[expected_document], [expected_document]]
    for (document,) in anthropic_outputs:
        TypeAdapter(DocumentBlockParam).validate_python(document, strict=True)
    assert openai_outputs[-1] == [expected_file]
