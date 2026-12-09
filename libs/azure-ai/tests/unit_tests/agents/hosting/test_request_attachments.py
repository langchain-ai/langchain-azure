# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Request attachments survive hosting conversion and conversation history."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest

pytest.importorskip("azure.ai.agentserver.responses")

from langchain_core.messages import AIMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from openai.types.responses.response_input_param import ResponseInputParam  # noqa: E402
from pydantic import SecretStr, TypeAdapter  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from langchain_azure_ai.agents.hosting import ResponsesHostServer  # noqa: E402
from langchain_azure_ai.agents.hosting._converters import (  # noqa: E402
    items_to_messages,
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
    {"type": "input_file", "file_id": "file-report", "filename": "report.pdf"},
    {
        "type": "input_file",
        "file_data": "data:application/pdf;base64,aGVsbG8=",
        "filename": "report.pdf",
    },
]


def expected_attachment(attachment: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(attachment)
    if result["type"] == "input_image":
        result.setdefault("detail", "auto")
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
    assert messages[0].content == [*expected, expected_attachment(attachment)]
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
        ("notes.txt", "text/plain"),
        ("table.csv", "text/csv"),
        ("table.tsv", "text/tsv"),
        (
            "report.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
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
        {**original, "file_data": f"data:{mime};base64,aGVsbG8="}
    ]
    assert attachment == original


@pytest.mark.parametrize(
    ("filename", "detected_mime", "expected_mime"),
    [
        ("main.c", "text/x-csrc", "text/x-c"),
        ("main.h", "text/x-chdr", "text/x-c"),
        ("main.cpp", "text/x-c++src", "text/x-c++"),
        ("main.hpp", "text/x-c++hdr", "text/x-c++"),
        ("Main.java", "text/x-java-source", "text/x-java"),
        ("paper.tex", "application/x-tex", "text/x-tex"),
        ("table.tsv", "text/tab-separated-values", "text/tsv"),
    ],
)
def test_octet_stream_normalizes_mime_aliases(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    detected_mime: str,
    expected_mime: str,
) -> None:
    from langchain_azure_ai.agents.hosting._converters import _request as request_mod

    monkeypatch.setattr(request_mod, "get_mime_from_path", lambda _path: detected_mime)
    attachment = {
        "type": "input_file",
        "file_data": "data:application/octet-stream;base64,aGVsbG8=",
        "filename": filename,
    }
    item = {"type": "message", "role": "user", "content": [attachment]}
    request_mod.validate_input_file_mimes([item])
    messages = items_to_messages([item])
    assert messages[0].content == [
        {**attachment, "file_data": f"data:{expected_mime};base64,aGVsbG8="}
    ]


@pytest.mark.parametrize(
    ("filename", "allowed_mimes"),
    [
        ("main.c", {"text/x-c", "text/plain"}),
        ("main.cpp", {"text/x-c++", "text/plain"}),
    ],
)
def test_octet_stream_accepts_c_and_cpp_filenames(
    filename: str, allowed_mimes: set[str]
) -> None:
    from langchain_azure_ai.agents.hosting._converters import _request as request_mod

    attachment = {
        "type": "input_file",
        "file_data": "data:application/octet-stream;base64,aGVsbG8=",
        "filename": filename,
    }
    item = {"type": "message", "role": "user", "content": [attachment]}
    request_mod.validate_input_file_mimes([item])
    messages = items_to_messages([item])
    assert isinstance(messages[0].content, list)
    part = messages[0].content[0]
    assert isinstance(part, dict)
    assert part["file_data"] in {
        f"data:{mime};base64,aGVsbG8=" for mime in allowed_mimes
    }


@pytest.mark.parametrize("streaming", [False, True])
def test_http_octet_stream_file_reaches_graph_with_inferred_mime(
    streaming: bool,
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
    with TestClient(server.app) as client:
        response = client.post(
            "/responses",
            json={
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_file",
                                "file_data": (
                                    "data:application/octet-stream;base64,aGVsbG8="
                                ),
                                "filename": "report.pdf",
                            }
                        ],
                    }
                ],
                "stream": streaming,
            },
        )
    assert response.status_code == 200
    assert captured[0].content == [
        {
            "type": "input_file",
            "file_data": "data:application/pdf;base64,aGVsbG8=",
            "filename": "report.pdf",
        }
    ]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "filename", [None, "file.unknownextension", "image.png", "calendar.ics"]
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
        *[expected_attachment(part) for part in ATTACHMENTS],
    ]
    assert captured[0][0].content == expected
    assert captured[1][0].content == expected
    assert sum(message.content == expected for message in captured[1]) == 1
