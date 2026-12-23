# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Request attachments survive hosting conversion and conversation history."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest

pytest.importorskip("azure.ai.agentserver.responses")

from langchain_anthropic import ChatAnthropic  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from openai.types.chat import ChatCompletionMessageParam  # noqa: E402
from openai.types.responses.response_input_param import ResponseInputParam  # noqa: E402
from pydantic import SecretStr, TypeAdapter  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from langchain_azure_ai.agents.hosting import ResponsesHostServer  # noqa: E402
from langchain_azure_ai.agents.hosting._converters import (  # noqa: E402
    items_to_messages,
)
from langchain_azure_ai.agents.hosting._converters._openai import (  # noqa: E402
    HOSTED_FILE_REFERENCE,
)

ATTACHMENTS = [
    {
        "type": "input_image",
        "image_url": "https://example.com/chart.png",
        "detail": "high",
    },
    {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="},
    {"type": "input_image", "file_id": "file-image", "detail": "auto"},
    {"type": "input_file", "file_url": "https://example.com/report.pdf"},
    {
        "type": "input_file",
        "file_url": "https://example.com/report.pdf",
        "filename": "report.pdf",
    },
    {"type": "input_file", "file_id": "file-report", "filename": "report.pdf"},
    {
        "type": "input_file",
        "file_data": "data:application/pdf;base64,aGVsbG8=",
        "filename": "report.pdf",
    },
]


@pytest.mark.parametrize("role", ["user", "tool"])
@pytest.mark.parametrize(
    "attachment,expected",
    [
        (
            {"type": "input_image", "image_url": "https://example.com/image.png"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png", "detail": "auto"},
            },
        ),
        (
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,aGVsbG8=",
                "filename": "report.pdf",
            },
            {
                "type": "file",
                "file": {
                    "file_data": "data:application/pdf;base64,aGVsbG8=",
                    "filename": "report.pdf",
                },
            },
        ),
        (
            {"type": "input_file", "file_id": "file-report"},
            {"type": "file", "file": {"file_id": "file-report"}},
        ),
    ],
)
def test_attachments_reach_chat_completions(
    attachment: dict[str, Any], expected: dict[str, Any], role: str
) -> None:
    item = (
        {"type": "function_call_output", "call_id": "call-1", "output": [attachment]}
        if role == "tool"
        else {"type": "message", "role": role, "content": [attachment]}
    )
    model = ChatOpenAI(model="test", api_key=SecretStr("test"), use_responses_api=False)
    payload = model._get_request_payload(items_to_messages([item]))
    if role == "user":
        TypeAdapter(ChatCompletionMessageParam).validate_python(
            payload["messages"][0], strict=True
        )
    assert payload["messages"][0]["content"] == [expected]


@pytest.mark.parametrize(
    "attachment,expected",
    [
        (
            {"type": "input_image", "image_url": "https://example.com/image.png"},
            {
                "type": "image",
                "source": {"type": "url", "url": "https://example.com/image.png"},
            },
        ),
        (
            {"type": "input_file", "file_url": "https://example.com/report.pdf"},
            {
                "type": "document",
                "source": {"type": "url", "url": "https://example.com/report.pdf"},
            },
        ),
        (
            {"type": "input_file", "file_id": "file-report"},
            {"type": "document", "source": {"type": "file", "file_id": "file-report"}},
        ),
        (
            {"type": "input_file", "file_data": "aGVsbG8=", "filename": "report.pdf"},
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": "aGVsbG8=",
                },
            },
        ),
        (
            {
                "type": "input_image",
                "image_url": "DATA:image/png;charset=utf-8;BASE64,aGVsbG8=",
            },
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "aGVsbG8=",
                },
            },
        ),
    ],
)
def test_attachments_reach_anthropic(
    attachment: dict[str, Any], expected: dict[str, Any]
) -> None:
    messages = items_to_messages(
        [{"type": "message", "role": "user", "content": [attachment]}]
    )
    model = ChatAnthropic(model="test", api_key=SecretStr("test"))
    assert model._get_request_payload(messages)["messages"][0]["content"] == [expected]


@pytest.mark.parametrize("role", ["user", "tool"])
@pytest.mark.parametrize(
    ("attachment", "media_type"),
    [
        (
            {"type": "input_image", "image_url": "data:image/png;base64,+%2F8%3D"},
            "image/png",
        ),
        (
            {"type": "input_file", "file_data": "data:application/pdf;base64,+%2F8%3D"},
            "application/pdf",
        ),
    ],
)
def test_percent_encoded_base64_reaches_anthropic(
    attachment: dict[str, Any], media_type: str, role: str
) -> None:
    if role == "tool":
        items = [
            {
                "type": "function_call",
                "call_id": "call-1",
                "name": "inspect",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call-1",
                "output": [attachment],
            },
        ]
    else:
        items = [{"type": "message", "role": role, "content": [attachment]}]
    model = ChatAnthropic(model="test", api_key=SecretStr("test"))
    content = model._get_request_payload(items_to_messages(items))["messages"][-1][
        "content"
    ]
    block = content[0]["content"][0] if role == "tool" else content[0]
    assert block["source"] == {
        "type": "base64",
        "media_type": media_type,
        "data": "+/8=",
    }


@pytest.mark.parametrize(
    "attachment,expected_mime,expected_base64",
    [
        (
            {
                "type": "input_file",
                "file_data": "data:text/plain;charset=utf-8;base64,aGVsbG8=",
                "filename": "notes.txt",
            },
            "text/plain",
            "aGVsbG8=",
        ),
        (
            {
                "type": "input_file",
                "file_data": "data:;base64,aGVsbG8=",
                "filename": "report.pdf",
            },
            "application/pdf",
            "aGVsbG8=",
        ),
        (
            {"type": "input_file", "file_data": "data:;base64,aGVsbG8="},
            "application/octet-stream",
            "aGVsbG8=",
        ),
        (
            {
                "type": "input_file",
                "file_data": "DATA:application/pdf;BASE64,aGVsbG8=",
                "filename": "report.pdf",
            },
            "application/pdf",
            "aGVsbG8=",
        ),
        (
            {
                "type": "input_file",
                "file_data": "data:text/plain,hello%20world",
                "filename": "notes.txt",
            },
            "text/plain",
            "aGVsbG8gd29ybGQ=",
        ),
        (
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,",
                "filename": "empty.pdf",
            },
            "application/pdf",
            "",
        ),
    ],
)
def test_file_data_url_mime_normalization(
    attachment: dict[str, Any], expected_mime: str, expected_base64: str
) -> None:
    messages = items_to_messages(
        [{"type": "message", "role": "user", "content": [attachment]}]
    )
    assert isinstance(messages[0].content, list)
    block = messages[0].content[0]
    assert isinstance(block, dict)
    assert block["mime_type"] == expected_mime
    assert block["base64"] == expected_base64


@pytest.mark.parametrize(
    "attachment",
    [
        {
            "type": "input_image",
            "image_url": "https://example.com/chart.png",
            "detail": "auto",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        },
        {
            "type": "input_file",
            "file_id": "file-report",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        },
    ],
)
def test_prompt_cache_breakpoint_survives_responses_payload(
    attachment: dict[str, Any],
) -> None:
    messages = items_to_messages(
        [{"type": "message", "role": "user", "content": [attachment]}]
    )
    model = ChatOpenAI(model="test", api_key=SecretStr("test"), use_responses_api=True)
    payload = model._get_request_payload(messages)["input"]
    TypeAdapter(ResponseInputParam).validate_python(payload, strict=True)
    assert payload[0]["content"] == [attachment]


@pytest.mark.parametrize("detail", [None, ""])
def test_preserved_input_image_normalizes_empty_detail(detail: Any) -> None:
    item = {"type": "input_image", "file_id": "file-image", "detail": detail}
    messages = items_to_messages(
        [{"type": "message", "role": "user", "content": [item]}]
    )
    assert messages[0].content == [
        {"type": "input_image", "file_id": "file-image", "detail": "auto"}
    ]


@pytest.mark.parametrize("role", ["user", "tool"])
@pytest.mark.parametrize(
    "file_source",
    [
        {"file_data": "data:application/pdf;base64,aGVsbG8="},
        {"file_url": "https://example.com/report.pdf"},
        {"file_id": "file-report"},
    ],
)
def test_file_detail_survives_responses_payload(
    file_source: dict[str, str], role: str
) -> None:
    attachment = {
        "type": "input_file",
        "detail": "high",
        "filename": "report.pdf",
        **file_source,
    }
    item = (
        {"type": "function_call_output", "call_id": "call-1", "output": [attachment]}
        if role == "tool"
        else {"type": "message", "role": role, "content": [attachment]}
    )
    model = ChatOpenAI(model="test", api_key=SecretStr("test"), use_responses_api=True)
    payload = model._get_request_payload(items_to_messages([item]))["input"]
    TypeAdapter(ResponseInputParam).validate_python(payload, strict=True)
    assert payload[0]["output" if role == "tool" else "content"] == [attachment]


def expected_attachment(attachment: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(attachment)
    if result["type"] == "input_image":
        result.setdefault("detail", "auto")
    return result


def expected_message_attachment(attachment: dict[str, Any]) -> dict[str, Any]:
    if attachment.get("image_url"):
        return {
            "type": "image_url",
            "image_url": {
                "url": attachment["image_url"],
                "detail": attachment.get("detail", "auto"),
            },
        }
    if attachment["type"] == "input_image":
        return expected_attachment(attachment)
    result: dict[str, Any] = {"type": "file"}
    if "filename" in attachment:
        result["extras"] = {"filename": attachment["filename"]}
        if attachment.get("file_id") or attachment.get("file_url"):
            result["extras"][HOSTED_FILE_REFERENCE] = True
    if "file_id" in attachment:
        result["file_id"] = attachment["file_id"]
    elif "file_url" in attachment:
        result["url"] = attachment["file_url"]
    else:
        result.update(mime_type="application/pdf", base64="aGVsbG8=")
    return result


@pytest.mark.parametrize("attachment", ATTACHMENTS)
@pytest.mark.parametrize("role", ["user", "system", "developer", "tool"])
def test_attachments_reach_responses_model_payload(
    attachment: dict[str, Any], role: str
) -> None:
    content = [
        {"type": "input_text", "text": "before"},
        attachment,
        {"type": "input_text", "text": "after"},
    ]
    original = deepcopy(content)
    item = (
        {"type": "function_call_output", "call_id": "call-1", "output": content}
        if role == "tool"
        else {"type": "message", "role": role, "content": content}
    )
    messages = items_to_messages([item])
    model = ChatOpenAI(model="test", api_key=SecretStr("test"), use_responses_api=True)
    payload = model._get_request_payload(messages)["input"][0]
    TypeAdapter(ResponseInputParam).validate_python([payload], strict=True)
    assert payload["output" if role == "tool" else "content"] == [
        original[0],
        expected_attachment(attachment),
        original[2],
    ]
    assert content == original
    assert isinstance(messages[0].content, list)
    assert isinstance(messages[0].content[1], dict)
    messages[0].content[1]["file_id"] = "changed"
    assert content == original


@pytest.mark.parametrize("attachment", ATTACHMENTS)
@pytest.mark.parametrize("with_text", [False, True])
def test_assistant_attachments_preserve_role_and_content_in_graph_input(
    attachment: dict[str, Any], with_text: bool
) -> None:
    content = [{"type": "input_text", "text": "prior context"}] if with_text else []
    content.append(attachment)
    messages = items_to_messages(
        [{"type": "message", "role": "assistant", "content": content}]
    )
    assert len(messages) == 1
    assert isinstance(messages[0], AIMessage)
    expected = [{"type": "text", "text": "prior context"}] if with_text else []
    assert messages[0].content == [*expected, expected_message_attachment(attachment)]
    assert isinstance(messages[0].content, list)
    assert isinstance(messages[0].content[-1], dict)
    messages[0].content[-1]["file_id"] = "changed"
    assert content[-1] == attachment


@pytest.mark.parametrize("attachment", ATTACHMENTS)
def test_attachment_only_input_matches_protocol(attachment: dict[str, Any]) -> None:
    item = {"type": "message", "role": "user", "content": [attachment]}
    messages = items_to_messages([item])
    model = ChatOpenAI(model="test", api_key=SecretStr("test"), use_responses_api=True)
    payload = model._get_request_payload(messages)["input"]
    TypeAdapter(ResponseInputParam).validate_python(payload, strict=True)
    assert len(payload) == 1
    assert payload[0]["content"] == [expected_attachment(attachment)]


@pytest.mark.parametrize(
    ("filename", "mime"),
    [
        ("report.pdf", "application/pdf"),
        ("REPORT.PDF", "application/pdf"),
        ("notes.txt", "text/plain"),
        ("table.csv", "text/csv"),
        ("table.tsv", "text/tsv"),
        ("notes.rtf", "application/rtf"),
        ("main.c", "text/x-c"),
        ("main.h", "text/x-c"),
        ("main.cpp", "text/x-c++"),
        ("main.hpp", "text/x-c++"),
        ("Main.java", "text/x-java"),
        ("app.rb", "text/x-ruby"),
        ("main.ts", "application/typescript"),
        ("component.tsx", "application/typescript"),
        ("paper.tex", "text/x-tex"),
        (
            "report.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        (
            "sheet.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
        (
            "slides.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ),
    ],
)
def test_octet_stream_file_uses_filename_mime(filename: str, mime: str) -> None:
    attachment = {
        "type": "input_file",
        "file_data": ("data:application/octet-stream;base64,aGVsbG8="),
        "filename": filename,
    }
    original = deepcopy(attachment)
    messages = items_to_messages(
        [{"type": "message", "role": "user", "content": [attachment]}]
    )
    assert messages[0].content == [
        {
            "type": "file",
            "mime_type": mime,
            "base64": "aGVsbG8=",
            "extras": {"filename": filename},
        }
    ]
    assert attachment == original


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("detail", [None, "high"])
def test_http_octet_stream_file_reaches_graph_with_inferred_mime(
    streaming: bool, detail: str | None
) -> None:
    captured: list[Any] = []

    def inspect_input(state: MessagesState) -> dict[str, Any]:
        captured.extend(state["messages"])
        return {"messages": [AIMessage(content="received")]}

    graph = StateGraph(MessagesState)
    graph.add_node("inspect", inspect_input)
    graph.add_edge(START, "inspect")
    graph.add_edge("inspect", END)
    server = ResponsesHostServer(graph.compile())
    attachment = {
        "type": "input_file",
        "file_data": "data:application/octet-stream;base64,aGVsbG8=",
        "filename": "report.pdf",
    }
    if detail is not None:
        attachment["detail"] = detail
    with TestClient(server.app) as client:
        response = client.post(
            "/responses",
            json={
                "input": [{"type": "message", "role": "user", "content": [attachment]}],
                "stream": streaming,
            },
        )
    assert response.status_code == 200
    expected = (
        {**attachment, "file_data": "data:application/pdf;base64,aGVsbG8="}
        if detail is not None
        else {
            "type": "file",
            "mime_type": "application/pdf",
            "base64": "aGVsbG8=",
            "extras": {"filename": "report.pdf"},
        }
    )
    assert captured[0].content == [expected]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "filename",
    [
        None,
        ".pdf",
        "dir.pdf/README",
        "file.unknownextension",
        "image.png",
        "calendar.ics",
    ],
)
def test_http_rejects_unresolvable_octet_stream(
    streaming: bool, filename: str | None
) -> None:
    called = False

    def inspect_input(state: MessagesState) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"messages": [AIMessage(content="received")]}

    graph = StateGraph(MessagesState)
    graph.add_node("inspect", inspect_input)
    graph.add_edge(START, "inspect")
    graph.add_edge("inspect", END)
    server = ResponsesHostServer(graph.compile())
    attachment = {
        "type": "input_file",
        "file_data": "data:application/octet-stream;base64,aGVsbG8=",
    }
    if filename is not None:
        attachment["filename"] = filename
    with TestClient(server.app) as client:
        response = client.post(
            "/responses",
            json={
                "input": [{"type": "message", "role": "user", "content": [attachment]}],
                "stream": streaming,
            },
        )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "MIME" in response.json()["error"]["message"]
    assert not called


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_http_attachments_survive_second_turn(
    streaming: bool, checkpointed: bool
) -> None:
    captured: list[list[Any]] = []

    def inspect_input(state: MessagesState) -> dict[str, Any]:
        captured.append(deepcopy(state["messages"]))
        return {"messages": [AIMessage(content="received")]}

    graph = StateGraph(MessagesState)
    graph.add_node("inspect", inspect_input)
    graph.add_edge(START, "inspect")
    graph.add_edge("inspect", END)
    server = ResponsesHostServer(
        graph.compile(checkpointer=InMemorySaver() if checkpointed else None)
    )
    content = [{"type": "input_text", "text": "Inspect attachments"}, *ATTACHMENTS]

    def completed(response: Any) -> dict[str, Any]:
        assert response.status_code == 200, response.text
        if not streaming:
            return response.json()
        events = [
            json.loads(line.removeprefix("data:").strip())
            for line in response.text.splitlines()
            if line.startswith("data:")
            and line.removeprefix("data:").strip() != "[DONE]"
        ]
        return next(e["response"] for e in events if e["type"] == "response.completed")

    with TestClient(server.app) as client:
        first = completed(
            client.post(
                "/responses",
                json={
                    "input": [{"type": "message", "role": "user", "content": content}],
                    "stream": streaming,
                },
            )
        )
        second = completed(
            client.post(
                "/responses",
                json={
                    "input": "continue",
                    "previous_response_id": first["id"],
                    "stream": streaming,
                },
            )
        )
    assert first["status"] == second["status"] == "completed"
    expected = [
        {"type": "text", "text": "Inspect attachments"},
        *[expected_message_attachment(part) for part in ATTACHMENTS],
    ]
    assert captured[0][0].content == expected
    assert captured[1][0].content == expected
    assert sum(message.content == expected for message in captured[1]) == 1
