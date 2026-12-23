# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""End-to-end tests for ``InvocationsHostServer`` via Starlette TestClient."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import threading
import uuid
from collections.abc import AsyncIterator, Iterator, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

pytest.importorskip("starlette")

from azure.ai.agentserver.core import (
    FoundryAgentRequestContext,
    get_request_context,
    reset_request_context,
    set_request_context,
)
from azure.ai.agentserver.core.streaming import EventStream, streams
from azure.ai.agentserver.core.tasks import TaskCancelled, TaskContext, TaskRun
from azure.ai.agentserver.invocations import InvocationAgentServerHost
from azure.ai.agentserver.responses import (
    InMemoryResponseProvider,
    ResponsesAgentServerHost,
    ResponsesServerOptions,
)
from azure.core.exceptions import HttpResponseError
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command, Interrupt
from opentelemetry.trace import StatusCode
from starlette.requests import Request
from starlette.testclient import TestClient

from langchain_azure_ai._api.base import ExperimentalWarning
from langchain_azure_ai.agents.hosting import (
    HostingFeature,
    InvocationsHostServer,
    ResponsesHostServer,
)
from langchain_azure_ai.agents.hosting._converters import (  # noqa: E402
    HITL_FUNCTION_NAME,
)
from langchain_azure_ai.agents.hosting._invoke_host import (  # noqa: E402
    _internal_session_id,
)

from .conftest import (  # noqa: E402
    make_checkpointed_echo_graph,
    make_checkpointed_steering_graph,
    make_custom_state_graph,
    make_echo_graph,
    make_recovery_probe_graph,
    make_shutdown_checkpoint_graph,
    make_streaming_graph,
)
from .hitl.conftest import REAL_INTERRUPT_ASYNC_XFAIL  # noqa: E402
from .hitl.graphs import (  # noqa: E402
    build_parallel_empty_update_interrupt_graph,
    build_parallel_interrupt_graph,
    build_simple_interrupt_graph,
)

if TYPE_CHECKING:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )


def _client(server: InvocationsHostServer) -> TestClient:
    return TestClient(server.app)


@pytest.fixture
def invocation_error_exporter(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[InMemorySpanExporter]:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        "langchain_azure_ai.agents.hosting._invoke_host._tracer",
        provider.get_tracer(__name__),
    )
    try:
        yield exporter
    finally:
        provider.shutdown()


async def _set_recovery_state(
    server: InvocationsHostServer,
    invocation_id: str,
    state: dict[str, Any],
) -> None:
    assert server._invocation_state_store is not None
    await server._invocation_state_store.set_recovery_state(invocation_id, state)


def test_internal_session_id_is_stable_and_user_partitioned() -> None:
    first = _internal_session_id("shared-session", "user-a")

    assert first == _internal_session_id("shared-session", "user-a")
    assert first != _internal_session_id("shared-session", "user-b")
    assert first.startswith("session-")
    assert len(first) <= 128


def test_constructor_registers_invocations_feature() -> None:
    with patch(
        "langchain_azure_ai.agents.hosting._invoke_host._add_process_hosting_features"
    ) as add_process_features:
        server = InvocationsHostServer(make_echo_graph())

    assert server._hosting_features == HostingFeature.INVOCATIONS
    add_process_features.assert_called_once_with(HostingFeature.INVOCATIONS)


def test_constructor_registers_resilient_background_feature() -> None:
    with patch(
        "langchain_azure_ai.agents.hosting._invoke_host._add_process_hosting_features"
    ) as add_process_features:
        server = InvocationsHostServer(
            make_checkpointed_echo_graph(),
            options=ResponsesServerOptions(resilient_background=True),
        )

    expected = HostingFeature.INVOCATIONS | HostingFeature.RESILIENT_BACKGROUND
    assert server._hosting_features == expected
    add_process_features.assert_called_once_with(expected)


def test_constructor_registers_steerable_conversations_feature() -> None:
    with patch(
        "langchain_azure_ai.agents.hosting._invoke_host._add_process_hosting_features"
    ) as add_process_features:
        server = InvocationsHostServer(
            make_echo_graph(),
            options=ResponsesServerOptions(steerable_conversations=True),
        )

    expected = HostingFeature.INVOCATIONS | HostingFeature.STEERABLE_CONVERSATIONS
    assert server._hosting_features == expected
    add_process_features.assert_called_once_with(expected)


@pytest.mark.parametrize("host_class", [InvocationsHostServer, ResponsesHostServer])
@pytest.mark.parametrize(
    ("options", "expected_features"),
    [
        (None, ()),
        (ResponsesServerOptions(), ()),
        (
            ResponsesServerOptions(resilient_background=True),
            ("resilient_background",),
        ),
        (
            ResponsesServerOptions(steerable_conversations=True),
            ("steerable_conversations",),
        ),
        (
            ResponsesServerOptions(
                resilient_background=True, steerable_conversations=True
            ),
            ("resilient_background", "steerable_conversations"),
        ),
    ],
)
def test_constructor_warns_only_for_enabled_experimental_features(
    host_class: type[InvocationsHostServer] | type[ResponsesHostServer],
    options: ResponsesServerOptions | None,
    expected_features: tuple[str, ...],
    recwarn: pytest.WarningsRecorder,
) -> None:
    host_class(make_checkpointed_echo_graph(), options=options)

    warnings = [item for item in recwarn if item.category is ExperimentalWarning]
    assert len(warnings) == len(expected_features)
    for feature in expected_features:
        assert any(feature in str(item.message) for item in warnings)
    assert all(item.filename == __file__ for item in warnings)


@pytest.mark.parametrize(
    "options",
    [
        ResponsesServerOptions(resilient_background=True),
        ResponsesServerOptions(steerable_conversations=True),
    ],
)
@pytest.mark.parametrize("already_enabled", [False, True])
def test_constructor_enables_resilient_tasks_only_when_needed(
    options: ResponsesServerOptions,
    already_enabled: bool,
) -> None:
    graph = (
        make_checkpointed_echo_graph()
        if options.resilient_background
        else make_echo_graph()
    )
    with (
        patch(
            "langchain_azure_ai.agents.hosting._invoke_host.resilient_tasks_enabled",
            return_value=already_enabled,
        ) as enabled,
        patch(
            "langchain_azure_ai.agents.hosting._invoke_host.set_resilient_tasks_enabled"
        ) as enable,
    ):
        InvocationsHostServer(graph, options=options)

    enabled.assert_called_once_with()
    if already_enabled:
        enable.assert_not_called()
    else:
        enable.assert_called_once_with(True)


def test_non_streaming_invocation_returns_response_text() -> None:
    server = InvocationsHostServer(make_echo_graph())
    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "hi"})
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"response": "Echo: hi"}


def test_non_streaming_invocation_accepts_runnable_without_builder() -> None:
    def invoke(payload: dict[str, object]) -> dict[str, list[AIMessage]]:
        del payload
        return {"messages": [AIMessage(content="Runnable response")]}

    server = InvocationsHostServer(RunnableLambda(invoke))
    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "hi"})
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"response": "Runnable response"}


def test_streaming_invocation_accepts_runnable_without_builder() -> None:
    async def stream(payload: dict[str, object]) -> AsyncIterator[AIMessageChunk]:
        del payload
        for token in ["Runnable", " response"]:
            yield AIMessageChunk(content=token)

    server = InvocationsHostServer(RunnableLambda(stream))
    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "hi", "stream": True})

    assert resp.status_code == 200, resp.text
    tokens = [
        json.loads(line.removeprefix("data: "))["token"]
        for line in resp.text.splitlines()
        if line.startswith('data: {"token"')
    ]
    assert tokens == ["Runnable", " response"]
    assert "event: done" in resp.text


def test_non_streaming_invocation_uses_output_parser() -> None:
    def invoke(payload: dict[str, object]) -> dict[str, str]:
        del payload
        return {"answer": "custom response"}

    def parse_output(output: dict[str, str]) -> str:
        return output["answer"]

    server = InvocationsHostServer(
        RunnableLambda(invoke),
        output_parser=parse_output,
    )
    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "hi"})
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"response": "custom response"}


def test_streaming_invocation_emits_sse_tokens_and_done() -> None:
    server = InvocationsHostServer(make_streaming_graph())
    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "ignored", "stream": True})
    assert resp.status_code == 200, resp.text
    body = resp.text
    tokens: list[str] = []
    saw_done = False
    for line in body.splitlines():
        if line.startswith("data:"):
            data = line.split(":", 1)[1].strip()
            if not data or data == "{}":
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            if "token" in payload:
                tokens.append(payload["token"])
        elif line.startswith("event:") and line.split(":", 1)[1].strip() == "done":
            saw_done = True
    assert "".join(tokens) == "Hello, world!"
    assert saw_done


@pytest.mark.parametrize(
    ("checkpointed", "options"),
    [
        (False, None),
        (True, None),
        (False, ResponsesServerOptions(steerable_conversations=True)),
        (True, ResponsesServerOptions(resilient_background=True)),
    ],
    ids=["direct", "direct-checkpointed", "steering", "resilient"],
)
def test_streaming_invocation_emits_whole_ai_message(
    checkpointed: bool,
    options: ResponsesServerOptions | None,
) -> None:
    graph = make_checkpointed_echo_graph() if checkpointed else make_echo_graph()
    server = InvocationsHostServer(graph, options=options)

    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "hi", "stream": True})

    assert resp.status_code == 200, resp.text
    tokens = [
        json.loads(line.removeprefix("data: "))["token"]
        for line in resp.text.splitlines()
        if line.startswith('data: {"token"')
    ]
    assert tokens == ["Echo: hi"]
    assert "event: done" in resp.text


def test_session_id_is_propagated_to_response_headers() -> None:
    server = InvocationsHostServer(make_echo_graph())
    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "hi"})
    assert resp.status_code == 200
    assert resp.headers.get("x-agent-session-id")
    assert resp.headers.get("x-agent-invocation-id")


def test_missing_message_returns_400() -> None:
    server = InvocationsHostServer(make_echo_graph())
    with _client(server) as client:
        resp = client.post("/invocations", json={})
    assert resp.status_code == 400
    assert "message" in resp.json()["error"].lower()


@REAL_INTERRUPT_ASYNC_XFAIL
def test_invocation_emits_and_resumes_structured_hitl_items() -> None:
    server = InvocationsHostServer(build_simple_interrupt_graph())
    session_id = "invocations-hitl"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask for my name."},
        )
        assert first.status_code == 200, first.text
        pending = [
            item
            for item in first.json()["output"]
            if item.get("type") == "function_call"
            and item.get("name") == HITL_FUNCTION_NAME
        ]
        assert len(pending) == 1

        second = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "function_call_output",
                        "call_id": pending[0]["call_id"],
                        "output": json.dumps({"resume": "Alice"}),
                    }
                ]
            },
        )

    assert second.status_code == 200, second.text
    assert second.json() == {"response": "ok:Alice"}


@REAL_INTERRUPT_ASYNC_XFAIL
def test_invocation_accepts_mcp_approval_response() -> None:
    server = InvocationsHostServer(build_simple_interrupt_graph())
    session_id = "invocations-mcp-approval"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask for my name."},
        )
        approval = next(
            item
            for item in first.json()["output"]
            if item.get("type") == "mcp_approval_request"
        )
        assert approval["id"].startswith("mcpr_")

        second = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "mcp_approval_response",
                        "approval_request_id": approval["id"],
                        "approve": True,
                    }
                ]
            },
        )

    assert second.status_code == 200, second.text
    assert second.json() == {"response": "ok:name?"}


@pytest.mark.parametrize(
    "options",
    [None, ResponsesServerOptions(steerable_conversations=True)],
)
@REAL_INTERRUPT_ASYNC_XFAIL
def test_partial_parallel_resume_emits_only_active_interrupts(
    options: ResponsesServerOptions | None,
) -> None:
    server = InvocationsHostServer(build_parallel_interrupt_graph(), options=options)
    session_id = f"parallel-active-{options is not None}"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask both."},
        )
        assert first.status_code == 200, first.text
        pending = {
            json.loads(item["arguments"])["value"]: item["call_id"]
            for item in first.json()["output"]
            if item.get("type") == "function_call"
        }
        assert set(pending) == {"question_a", "question_b"}

        second = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "function_call_output",
                        "call_id": pending["question_a"],
                        "output": json.dumps({"resume": "A"}),
                    }
                ]
            },
        )

    assert second.status_code == 200, second.text
    remaining = [
        json.loads(item["arguments"])["value"]
        for item in second.json()["output"]
        if item.get("type") == "function_call"
    ]
    assert remaining == ["question_b"]


@pytest.mark.parametrize(
    "options",
    [None, ResponsesServerOptions(steerable_conversations=True)],
)
@REAL_INTERRUPT_ASYNC_XFAIL
def test_parallel_rejection_blocks_other_resume(
    options: ResponsesServerOptions | None,
) -> None:
    server = InvocationsHostServer(build_parallel_interrupt_graph(), options=options)
    session_id = f"parallel-rejection-{options is not None}"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask both."},
        )
        assert first.status_code == 200, first.text
        function_calls = {
            json.loads(item["arguments"])["value"]: item["call_id"]
            for item in first.json()["output"]
            if item.get("type") == "function_call"
        }
        approvals = {
            json.loads(item["arguments"])["value"]: item["id"]
            for item in first.json()["output"]
            if item.get("type") == "mcp_approval_request"
        }

        second = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "function_call_output",
                        "call_id": function_calls["question_a"],
                        "output": json.dumps({"resume": "A"}),
                    },
                    {
                        "type": "mcp_approval_response",
                        "approval_request_id": approvals["question_b"],
                        "approve": False,
                        "reason": "Not authorized",
                    },
                ]
            },
        )

    assert second.status_code == 409, second.text
    assert "Not authorized" in second.json()["error"]


@REAL_INTERRUPT_ASYNC_XFAIL
def test_streaming_partial_resume_omits_answered_empty_update_branch() -> None:
    server = InvocationsHostServer(build_parallel_empty_update_interrupt_graph())
    session_id = "streaming-parallel-empty-update"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask both."},
        )
        pending = {
            json.loads(item["arguments"])["value"]: item["call_id"]
            for item in first.json()["output"]
            if item.get("type") == "function_call"
        }
        second = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "function_call_output",
                        "call_id": pending["question_a"],
                        "output": json.dumps({"resume": "A"}),
                    }
                ],
                "stream": True,
            },
        )

    assert second.status_code == 200, second.text
    output_items = [
        json.loads(line.removeprefix("data: "))
        for line in second.text.splitlines()
        if line.startswith("data: {") and line != "data: {}"
    ]
    remaining = [
        json.loads(item["arguments"])["value"]
        for item in output_items
        if item.get("type") == "function_call"
    ]
    assert remaining == ["question_b"]


@pytest.mark.parametrize(
    ("item", "field"),
    [
        (
            {
                "type": "mcp_approval_response",
                "approval_request_id": "mcpr_1",
                "approve": "false",
            },
            "approve",
        ),
        (
            {"type": "function_call_output", "output": "Alice"},
            "call_id",
        ),
        (
            {
                "type": "function_call_output",
                "call_id": "interrupt-1",
                "output": 42,
            },
            "output",
        ),
    ],
)
def test_malformed_structured_hitl_items_return_400(
    item: dict[str, object], field: str
) -> None:
    server = InvocationsHostServer(build_simple_interrupt_graph())

    with _client(server) as client:
        response = client.post("/invocations", json={"message": [item]})

    assert response.status_code == 400, response.text
    assert field in response.json()["error"]


@REAL_INTERRUPT_ASYNC_XFAIL
def test_pending_string_honors_command_build_input_override() -> None:
    class LegacyApprovalHost(InvocationsHostServer):
        def build_input(self, message: str) -> object:
            if message == "deny":
                return Command(resume=False)
            return super().build_input(message)

    server = LegacyApprovalHost(build_simple_interrupt_graph())
    session_id = "legacy-build-input-command"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask for my name."},
        )
        assert first.status_code == 200, first.text
        second = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "deny"},
        )

    assert second.status_code == 200, second.text
    assert second.json() == {"response": "ok:False"}


@REAL_INTERRUPT_ASYNC_XFAIL
def test_task_backed_foreground_invocation_preserves_hitl_output() -> None:
    server = InvocationsHostServer(
        build_simple_interrupt_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )

    with _client(server) as client:
        response = client.post(
            "/invocations?agent_session_id=foreground-hitl",
            json={"message": "Ask for my name."},
        )

    assert response.status_code == 200, response.text
    assert any(
        item.get("type") == "function_call" and item.get("name") == HITL_FUNCTION_NAME
        for item in response.json()["output"]
    )


@REAL_INTERRUPT_ASYNC_XFAIL
def test_task_backed_mcp_rejection_does_not_resume_interrupt() -> None:
    server = InvocationsHostServer(
        build_simple_interrupt_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )
    session_id = "foreground-hitl-rejection"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask for my name."},
        )
        approval = next(
            item
            for item in first.json()["output"]
            if item.get("type") == "mcp_approval_request"
        )
        rejected = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "mcp_approval_response",
                        "approval_request_id": approval["id"],
                        "approve": False,
                        "reason": "Not authorized",
                    }
                ]
            },
        )

    assert rejected.status_code == 409, rejected.text
    assert "rejected" in rejected.json()["error"]


@pytest.mark.parametrize("stream", [False, True])
def test_task_backed_invalid_hitl_input_records_failure(
    invocation_error_exporter: InMemorySpanExporter, stream: bool
) -> None:
    server = InvocationsHostServer(
        make_echo_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )

    with _client(server) as client:
        response = client.post(
            "/invocations?agent_session_id=no-pending-hitl",
            json={
                "message": [
                    {
                        "type": "function_call_output",
                        "call_id": "not-pending",
                        "output": "Alice",
                    }
                ],
                "stream": stream,
            },
        )

    message = "Structured HITL items require a pending LangGraph interrupt."
    if stream:
        assert response.status_code == 200, response.text
        assert response.text == (
            'event: error\ndata: {"code": "invalid_hitl_input", '
            f'"message": "{message}"}}\n\n'
        )
    else:
        assert response.status_code == 400, response.text
        assert response.json() == {"error": message}

    (span,) = invocation_error_exporter.get_finished_spans()
    assert span.name == "invocation.failure"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes == {
        "error.code": "invalid_hitl_input",
        "invocation.failure_stage": "task_worker",
        "invocation.id": response.headers["x-agent-invocation-id"],
    }
    assert not span.events


@REAL_INTERRUPT_ASYNC_XFAIL
def test_streaming_invocation_emits_structured_hitl_items() -> None:
    server = InvocationsHostServer(build_simple_interrupt_graph())

    with _client(server) as client:
        response = client.post(
            "/invocations?agent_session_id=streaming-hitl",
            json={"message": "Ask for my name.", "stream": True},
        )

    assert response.status_code == 200, response.text
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {") and line != "data: {}"
    ]
    pending = [
        item
        for item in events
        if item.get("type") == "function_call"
        and item.get("name") == HITL_FUNCTION_NAME
    ]
    assert len(pending) == 1
    assert "event: done" in response.text


@REAL_INTERRUPT_ASYNC_XFAIL
def test_streaming_invocation_reemits_unmatched_pending_hitl_items() -> None:
    server = InvocationsHostServer(build_simple_interrupt_graph())
    session_id = "streaming-unmatched-hitl"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask for my name."},
        )
        assert first.status_code == 200, first.text
        response = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "function_call_output",
                        "call_id": "not-the-pending-interrupt",
                        "output": "Alice",
                    }
                ],
                "stream": True,
            },
        )

    assert response.status_code == 200, response.text
    assert "event: output_item" in response.text
    assert HITL_FUNCTION_NAME in response.text
    assert "event: done" in response.text


@REAL_INTERRUPT_ASYNC_XFAIL
def test_background_invocation_emits_and_resumes_structured_hitl_items() -> None:
    server = InvocationsHostServer(
        build_simple_interrupt_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    session_id = "background-hitl"

    with _client(server) as client:
        first = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={"message": "Ask for my name.", "background": True},
        )
        assert first.status_code == 202, first.text
        first_result = client.get(f"/invocations/{first.json()['id']}")
        for _ in range(20):
            if first_result.json().get("status") == "completed":
                break
            first_result = client.get(f"/invocations/{first.json()['id']}")
        pending = [
            item
            for item in first_result.json()["output"]
            if item.get("type") == "function_call"
            and item.get("name") == HITL_FUNCTION_NAME
        ]
        assert len(pending) == 1

        second = client.post(
            f"/invocations?agent_session_id={session_id}",
            json={
                "message": [
                    {
                        "type": "function_call_output",
                        "call_id": pending[0]["call_id"],
                        "output": json.dumps({"resume": "Alice"}),
                    }
                ],
                "background": True,
                "previous_invocation_id": first.json()["id"],
            },
        )
        assert second.status_code == 202, second.text
        second_result = client.get(f"/invocations/{second.json()['id']}")
        for _ in range(20):
            if second_result.json().get("status") == "completed":
                break
            second_result = client.get(f"/invocations/{second.json()['id']}")

    assert second_result.status_code == 200, second_result.text
    assert second_result.json()["response"] == "ok:Alice"
    assert "output" not in second_result.json()


def test_constructor_rejects_non_messages_state_schema() -> None:
    with pytest.raises(ValueError, match="messages"):
        InvocationsHostServer(make_custom_state_graph())


def test_constructor_rejects_resilient_background_without_checkpointer() -> None:
    options = ResponsesServerOptions(resilient_background=True)

    with (
        patch(
            "langchain_azure_ai.agents.hosting._invoke_host."
            "_add_process_hosting_features"
        ) as add_process_features,
        pytest.raises(
            ValueError,
            match="requires a LangGraph checkpointer when resilient_background=True",
        ),
    ):
        InvocationsHostServer(make_echo_graph(), options=options)

    add_process_features.assert_not_called()


def test_constructor_accepts_resilient_background_with_checkpointer() -> None:
    options = ResponsesServerOptions(resilient_background=True)

    InvocationsHostServer(make_checkpointed_echo_graph(), options=options)


def test_resilient_background_invocation_can_be_retrieved() -> None:
    options = ResponsesServerOptions(resilient_background=True)
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=options,
    )

    with _client(server) as client:
        accepted = client.post(
            "/invocations",
            json={"message": "hi", "background": True},
        )
        assert accepted.status_code == 202, accepted.text
        invocation = accepted.json()
        assert invocation["id"] == accepted.headers["x-agent-invocation-id"]
        assert invocation["status"] in {"queued", "in_progress"}

        result = client.get(f"/invocations/{invocation['id']}")
        for _ in range(20):
            if result.json().get("status") == "completed":
                break
            result = client.get(f"/invocations/{invocation['id']}")

    assert result.status_code == 200, result.text
    assert result.json()["status"] == "completed"
    assert result.json()["response"] == "Echo: hi"


@pytest.mark.asyncio
async def test_completed_invocation_survives_replay_stream_deletion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("AGENTSERVER_STATE_ROOT", str(tmp_path))
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"durable-get-{uuid.uuid4()}"
    event_stream = await streams.get_or_create(invocation_id)
    await server._emit_invocation_status(
        event_stream,
        invocation_id=invocation_id,
        session_id="durable-get-session",
        status="completed",
        response="Stored result",
        close=True,
    )
    await streams.delete(invocation_id)
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": f"/invocations/{invocation_id}",
            "headers": [],
            "path_params": {"invocation_id": invocation_id},
        }
    )

    result = await server._handle_get_invocation(request)

    assert result.status_code == 200
    assert json.loads(bytes(result.body)) == {
        "id": invocation_id,
        "status": "completed",
        "agent_session_id": "durable-get-session",
        "response": "Stored result",
    }


@pytest.mark.asyncio
async def test_get_invocation_restores_user_partition_from_request() -> None:
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"partitioned-get-{uuid.uuid4()}"
    event_stream = await streams.get_or_create(invocation_id)
    context_token = set_request_context(FoundryAgentRequestContext(user_id="user-a"))
    try:
        await server._emit_invocation_status(
            event_stream,
            invocation_id=invocation_id,
            session_id="partitioned-get-session",
            status="completed",
            response="Stored result",
            close=True,
        )
    finally:
        reset_request_context(context_token)

    def request_for(user_id: str) -> Request:
        return Request(
            {
                "type": "http",
                "method": "GET",
                "path": f"/invocations/{invocation_id}",
                "headers": [(b"x-agent-user-id", user_id.encode())],
                "path_params": {"invocation_id": invocation_id},
                "state": {"session_id": "partitioned-get-session"},
            }
        )

    owner_result = await server._handle_get_invocation(request_for("user-a"))
    other_result = await server._handle_get_invocation(request_for("user-b"))

    assert owner_result.status_code == 200
    assert json.loads(bytes(owner_result.body))["response"] == "Stored result"
    assert other_result.status_code == 404


def test_background_streaming_is_rejected() -> None:
    options = ResponsesServerOptions(resilient_background=True)
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=options,
    )

    with _client(server) as client:
        response = client.post(
            "/invocations",
            json={"message": "hi", "stream": True, "background": True},
        )

    assert response.status_code == 400
    assert "background" in response.json()["error"].lower()


def test_get_unknown_invocation_returns_404() -> None:
    server = InvocationsHostServer(make_echo_graph())

    with _client(server) as client:
        response = client.get("/invocations/missing")

    assert response.status_code == 404


def test_steerable_conversation_supersedes_active_turn() -> None:
    first_turn_started = threading.Event()
    options = ResponsesServerOptions(steerable_conversations=True)
    server = InvocationsHostServer(
        make_checkpointed_steering_graph(first_turn_started),
        options=options,
    )

    with _client(server) as client, ThreadPoolExecutor(max_workers=1) as executor:
        first_future = executor.submit(
            client.post,
            "/invocations?agent_session_id=steer-session",
            json={"message": "first"},
        )
        assert first_turn_started.wait(timeout=5)

        second = client.post(
            "/invocations?agent_session_id=steer-session",
            json={"message": "second"},
        )
        first = first_future.result(timeout=5)

    assert first.status_code == 409, first.text
    assert "steered" in first.json()["error"].lower()
    assert second.status_code == 200, second.text
    assert second.json() == {"response": "Echo: second"}


def test_task_backed_session_is_isolated_by_user() -> None:
    first_turn_started = threading.Event()
    server = InvocationsHostServer(
        make_checkpointed_steering_graph(first_turn_started),
        options=ResponsesServerOptions(steerable_conversations=True),
    )
    first_invocation_id = f"user-a-{uuid.uuid4()}"

    with _client(server) as client, ThreadPoolExecutor(max_workers=1) as executor:
        first_future = executor.submit(
            client.post,
            "/invocations?agent_session_id=shared-session",
            json={"message": "first"},
            headers={
                "x-agent-invocation-id": first_invocation_id,
                "x-agent-user-id": "user-a",
            },
        )
        assert first_turn_started.wait(timeout=5)

        second = client.post(
            "/invocations?agent_session_id=shared-session",
            json={"message": "second"},
            headers={"x-agent-user-id": "user-b"},
        )
        try:
            assert second.status_code == 200, second.text
            assert second.json() == {"response": "Echo: second"}
            assert not first_future.done()
        finally:
            client.post(
                f"/invocations/{first_invocation_id}/cancel",
                headers={"x-agent-user-id": "user-a"},
            )
            first = first_future.result(timeout=5)

    assert first.status_code == 409, first.text
    assert "cancelled" in first.json()["error"].lower()


def test_queued_steering_turn_can_be_cancelled() -> None:
    first_turn_started = threading.Event()
    cancellation_started = threading.Event()
    release_cancellation = threading.Event()
    server = InvocationsHostServer(
        make_checkpointed_steering_graph(
            first_turn_started,
            cancellation_started,
            release_cancellation,
        ),
        options=ResponsesServerOptions(steerable_conversations=True),
    )
    second_invocation_id = f"queued-{uuid.uuid4()}"

    with _client(server) as client, ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(
            client.post,
            "/invocations?agent_session_id=queued-session",
            json={"message": "first"},
        )
        assert first_turn_started.wait(timeout=5)

        second_future = executor.submit(
            client.post,
            "/invocations?agent_session_id=queued-session",
            json={"message": "second"},
            headers={"x-agent-invocation-id": second_invocation_id},
        )
        assert cancellation_started.wait(timeout=5)

        cancelled = client.post(f"/invocations/{second_invocation_id}/cancel")
        second = second_future.result(timeout=5)
        release_cancellation.set()
        first = first_future.result(timeout=5)

    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["status"] == "cancelled"
    assert second.status_code == 409, second.text
    assert "cancelled" in second.json()["error"].lower()
    assert first.status_code == 409, first.text


def test_background_invocation_can_be_cancelled() -> None:
    first_turn_started = threading.Event()
    options = ResponsesServerOptions(resilient_background=True)
    server = InvocationsHostServer(
        make_checkpointed_steering_graph(first_turn_started),
        options=options,
    )

    with _client(server) as client:
        accepted = client.post(
            "/invocations",
            json={"message": "first", "background": True},
        )
        assert accepted.status_code == 202, accepted.text
        assert first_turn_started.wait(timeout=5)

        invocation_id = accepted.json()["id"]
        cancelled = client.post(f"/invocations/{invocation_id}/cancel")
        assert cancelled.status_code == 200, cancelled.text

        result = client.get(f"/invocations/{invocation_id}")
        for _ in range(20):
            if result.json().get("status") == "cancelled":
                break
            result = client.get(f"/invocations/{invocation_id}")

    assert result.status_code == 200, result.text
    assert result.json()["status"] == "cancelled"


def test_steerable_streaming_invocation_emits_tokens_and_done() -> None:
    options = ResponsesServerOptions(steerable_conversations=True)
    server = InvocationsHostServer(make_streaming_graph(), options=options)

    with _client(server) as client:
        response = client.post(
            "/invocations?agent_session_id=stream-session",
            json={"message": "ignored", "stream": True},
        )

    assert response.status_code == 200, response.text
    tokens: list[str] = []
    saw_done = False
    for line in response.text.splitlines():
        if line.startswith("data:"):
            data = line.split(":", 1)[1].strip()
            if data and data != "{}":
                payload = json.loads(data)
                if "token" in payload:
                    tokens.append(payload["token"])
        elif line == "event: done":
            saw_done = True

    assert "".join(tokens) == "Hello, world!"
    assert saw_done


def test_steerable_conversation_does_not_require_checkpointer() -> None:
    options = ResponsesServerOptions(steerable_conversations=True)
    server = InvocationsHostServer(make_echo_graph(), options=options)

    with _client(server) as client:
        response = client.post(
            "/invocations?agent_session_id=no-checkpointer",
            json={"message": "hi"},
        )

    assert response.status_code == 200, response.text
    assert response.json() == {"response": "Echo: hi"}


def test_steerable_conversation_accepts_runnable_without_builder() -> None:
    def invoke(payload: dict[str, object]) -> dict[str, list[AIMessage]]:
        del payload
        return {"messages": [AIMessage(content="Runnable response")]}

    server = InvocationsHostServer(
        RunnableLambda(invoke),
        options=ResponsesServerOptions(steerable_conversations=True),
    )

    with _client(server) as client:
        response = client.post(
            "/invocations?agent_session_id=runnable-session",
            json={"message": "hi"},
        )

    assert response.status_code == 200, response.text
    assert response.json() == {"response": "Runnable response"}


def test_resilient_foreground_invocation_honors_chain_precondition() -> None:
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )

    with _client(server) as client:
        first = client.post(
            "/invocations?agent_session_id=resilient-session",
            json={"message": "first"},
        )
        assert first.status_code == 200, first.text

        second = client.post(
            "/invocations?agent_session_id=resilient-session",
            json={
                "message": "second",
                "previous_invocation_id": "wrong-id",
            },
        )

    assert second.status_code == 409, second.text
    assert "previous_invocation_id" in second.json()["error"]


@pytest.mark.parametrize("session_id", ["public-session", None, ""])
def test_build_runnable_config_omits_conversation_id_metadata(
    session_id: str | None,
) -> None:
    server = InvocationsHostServer(make_checkpointed_echo_graph())
    request = SimpleNamespace(
        state=SimpleNamespace(session_id=session_id, user_id="user-a")
    )

    config = server.build_runnable_config(request)  # type: ignore[arg-type]

    assert config["configurable"]["thread_id"] == _internal_session_id(
        session_id if isinstance(session_id, str) else "default",
        "user-a",
    )
    assert config["metadata"]["gen_ai.conversation.id"] is None


@pytest.mark.parametrize("session_id", ["task-session", ""])
def test_build_task_runnable_config_omits_conversation_id_metadata(
    session_id: str,
) -> None:
    server = InvocationsHostServer(make_checkpointed_echo_graph())
    context = SimpleNamespace(
        task_id=_internal_session_id(session_id or "default", "user-a"),
        cancel=asyncio.Event(),
    )

    config = server.build_task_runnable_config(session_id, context)  # type: ignore[arg-type]

    assert config["configurable"]["thread_id"] == context.task_id
    assert config["metadata"]["gen_ai.conversation.id"] is None


async def test_invocations_host_tracer_end_to_end_omits_conversation_id() -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    pytest.importorskip("azure.monitor.opentelemetry")
    from langchain_core.messages import HumanMessage
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from langchain_azure_ai.callbacks.tracers.inference_tracing import (
        Attrs,
        AzureAIOpenTelemetryTracer,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = AzureAIOpenTelemetryTracer(
        enable_content_recording=False,
        auto_configure_azure_monitor=False,
    )
    tracer._tracer = provider.get_tracer("test")

    server = InvocationsHostServer(make_checkpointed_echo_graph())
    request = SimpleNamespace(
        state=SimpleNamespace(session_id="public-session", user_id="user-a")
    )
    config = server.build_runnable_config(request)  # type: ignore[arg-type]
    await server.graph.ainvoke(
        {"messages": [HumanMessage(content="hello")]},
        config={**config, "callbacks": [tracer]},
    )

    spans = exporter.get_finished_spans()
    assert spans
    assert all(Attrs.CONVERSATION_ID not in (span.attributes or {}) for span in spans)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "hi",
        [
            {
                "type": "mcp_approval_response",
                "approval_request_id": "interrupt-1",
                "approve": True,
            }
        ],
        [
            {
                "type": "mcp_approval_response",
                "approval_request_id": "interrupt-1",
                "approve": False,
            }
        ],
    ],
)
async def test_recovered_background_invocation_resumes_checkpoint(
    message: Any,
) -> None:
    captured: dict[str, object] = {}
    options = ResponsesServerOptions(resilient_background=True)
    server = InvocationsHostServer(
        make_recovery_probe_graph(captured),
        options=options,
    )
    invocation_id = f"recovery-{uuid.uuid4()}"
    session_id = "recovery-session"
    await _set_recovery_state(
        server,
        invocation_id,
        {
            "langgraph_thread_id": session_id,
            "langgraph_checkpoint_id": "checkpoint-1",
        },
    )
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": message,
            "stream": False,
        },
        input_id=invocation_id,
        entry_mode="recovered",
    )

    result = await server._execute_task_invocation(context)

    assert captured["input"] is None
    configurable = captured["config"]["configurable"]  # type: ignore[index]
    assert configurable["thread_id"] == session_id
    assert configurable["checkpoint_id"] == "checkpoint-1"
    assert result["status"] == "completed"
    assert result["response"] == "Recovered"


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [None, True, False])
async def test_recovered_background_invocation_replays_without_checkpoint(
    approve: bool | None,
) -> None:
    captured: dict[str, object] = {}
    pending = (
        Interrupt(value="Approve recovered action?", id="interrupt-1")
        if approve is not None
        else None
    )
    server = InvocationsHostServer(
        make_recovery_probe_graph(captured, pending),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"replay-{uuid.uuid4()}"
    session_id = "replay-session"
    message: Any = (
        "hi"
        if approve is None
        else [
            {
                "type": "mcp_approval_response",
                "approval_request_id": "interrupt-1",
                "approve": approve,
            }
        ]
    )
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": message,
            "stream": False,
        },
        input_id=invocation_id,
        entry_mode="recovered",
    )

    result = await server._execute_task_invocation(context)

    state_config = captured["state_config"]
    assert isinstance(state_config, dict)
    assert state_config["configurable"]["thread_id"] == session_id
    if approve is None:
        graph_input = captured["input"]
        assert isinstance(graph_input, dict)
        assert graph_input["messages"][0].content == "hi"
    elif approve:
        graph_input = captured["input"]
        assert isinstance(graph_input, Command)
        assert pending is not None
        assert graph_input.resume == pending.value
    else:
        assert "input" not in captured
        assert result["status"] == "failed"
        assert result["error"]["code"] == "interrupt_rejected"


@pytest.mark.asyncio
async def test_recovered_invocation_reclaims_stale_replay_stream_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("AGENTSERVER_STATE_ROOT", str(tmp_path))
    captured: dict[str, object] = {}
    server = InvocationsHostServer(
        make_recovery_probe_graph(captured),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"stale-lock-{uuid.uuid4()}"
    session_id = "stale-lock-recovery-session"
    stream_path = tmp_path / "streams" / f"{invocation_id}.jsonl"
    stream_path.touch()
    lock_path = stream_path.with_suffix(".jsonl.lock")
    lock_path.touch()
    original_get_or_create = streams.get_or_create
    attempts = 0

    async def fail_once(candidate_id: str) -> EventStream:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            cause = FileExistsError(
                errno.EEXIST,
                "File exists",
                str(lock_path),
            )
            raise RuntimeError("replay stream lock contention") from cause
        return await original_get_or_create(candidate_id)

    monkeypatch.setattr(streams, "get_or_create", fail_once)
    await _set_recovery_state(
        server,
        invocation_id,
        {
            "langgraph_thread_id": session_id,
            "langgraph_checkpoint_id": "checkpoint-1",
        },
    )
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hi",
            "stream": False,
        },
        input_id=invocation_id,
        entry_mode="recovered",
    )

    try:
        result = await server._execute_task_invocation(context)
    finally:
        await streams.delete(invocation_id)

    assert attempts > 1
    assert not lock_path.exists()
    assert captured["input"] is None
    assert result["status"] == "completed"


@pytest.mark.asyncio
async def test_fresh_invocation_does_not_reclaim_replay_stream_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("AGENTSERVER_STATE_ROOT", str(tmp_path))
    server = InvocationsHostServer(
        make_recovery_probe_graph({}),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"live-lock-{uuid.uuid4()}"
    session_id = "live-lock-session"
    stream_path = tmp_path / "streams" / f"{invocation_id}.jsonl"
    stream_path.touch()
    lock_path = stream_path.with_suffix(".jsonl.lock")
    lock_path.touch()

    async def locked(_candidate_id: str) -> EventStream:
        cause = FileExistsError(
            errno.EEXIST,
            "File exists",
            str(lock_path),
        )
        raise RuntimeError("replay stream lock contention") from cause

    monkeypatch.setattr(streams, "get_or_create", locked)
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hi",
            "stream": False,
        },
        input_id=invocation_id,
    )

    with pytest.raises(RuntimeError, match="lock contention"):
        await server._execute_task_invocation(context)

    assert lock_path.exists()


@pytest.mark.asyncio
async def test_recovered_invocation_reads_pending_hitl_from_latest_checkpoint() -> None:
    captured: dict[str, object] = {}
    pending = Interrupt(value="Approve recovered action?", id="recovered-interrupt")
    server = InvocationsHostServer(
        make_recovery_probe_graph(captured, pending),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"recovered-hitl-{uuid.uuid4()}"
    session_id = "recovered-hitl-session"
    await _set_recovery_state(
        server,
        invocation_id,
        {
            "langgraph_thread_id": session_id,
            "langgraph_checkpoint_id": "checkpoint-before-recovery",
        },
    )
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hi",
            "stream": False,
        },
        input_id=invocation_id,
        entry_mode="recovered",
    )

    result = await server._execute_task_invocation(context)

    assert any(
        item.get("type") == "function_call"
        and item.get("call_id") == "recovered-interrupt"
        for item in result["output"]
    )


@pytest.mark.asyncio
async def test_recovered_completed_invocation_tolerates_closed_stream() -> None:
    captured: dict[str, object] = {}
    server = InvocationsHostServer(
        make_recovery_probe_graph(captured),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"completed-recovery-{uuid.uuid4()}"
    session_id = "completed-recovery-session"
    event_stream = await streams.get_or_create(invocation_id)
    await server._emit_invocation_status(
        event_stream,
        invocation_id=invocation_id,
        session_id=session_id,
        status="completed",
        response="Recovered",
        close=True,
    )
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hi",
            "stream": False,
        },
        input_id=invocation_id,
        entry_mode="recovered",
    )

    try:
        result = await server._execute_task_invocation(context)
    finally:
        await streams.delete(invocation_id)

    assert result["status"] == "completed"
    assert result["response"] == "Recovered"
    assert captured == {}


@pytest.mark.asyncio
async def test_recovery_without_replay_stream_persists_completion() -> None:
    captured: dict[str, object] = {}
    server = InvocationsHostServer(
        make_recovery_probe_graph(captured),
        options=ResponsesServerOptions(resilient_background=True),
    )
    assert server._invocation_state_store is not None
    invocation_id = f"lost-stream-{uuid.uuid4()}"
    session_id = "lost-stream-session"
    event_stream = await streams.get_or_create(invocation_id)
    await server._emit_invocation_status(
        event_stream,
        invocation_id=invocation_id,
        session_id=session_id,
        status="in_progress",
    )
    await _set_recovery_state(
        server,
        invocation_id,
        {"invocation_response": "Recovered", "invocation_output": []},
    )
    # The replay stream doesn't survive a restart on another replica.
    await streams.delete(invocation_id)
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hi",
            "stream": False,
        },
        input_id=invocation_id,
        entry_mode="recovered",
    )

    try:
        result = await server._execute_task_invocation(context)
    finally:
        await streams.delete(invocation_id)

    assert result["status"] == "completed"
    assert captured == {}
    stored = await server._invocation_state_store.get(invocation_id)
    assert stored is not None
    assert stored["status"] == "completed"
    assert stored["response"] == "Recovered"


@pytest.mark.parametrize(
    "ambient_context",
    [
        pytest.param(
            FoundryAgentRequestContext(user_id="user-a", call_id="stale-call"),
            id="different-call-id",
        ),
        pytest.param(
            FoundryAgentRequestContext(
                user_id="user-a",
                call_id="call-a",
                session_id="stale-session",
            ),
            id="different-session-id",
        ),
    ],
)
@pytest.mark.asyncio
async def test_recovered_invocation_restores_platform_identity(
    monkeypatch: pytest.MonkeyPatch,
    ambient_context: FoundryAgentRequestContext,
) -> None:
    server = InvocationsHostServer(
        make_recovery_probe_graph({}),
        options=ResponsesServerOptions(resilient_background=True),
    )
    context = TaskContext(
        task_id="partition-session",
        session_id="partition-session",
        input={
            "invocation_id": "partition-invocation",
            "session_id": "partition-session",
            "user_id": "user-a",
            "call_id": "call-a",
            "message": "hi",
            "stream": False,
        },
        input_id="partition-invocation",
        entry_mode="recovered",
    )
    captured: dict[str, object] = {}

    async def execute_with_context(
        _context: TaskContext[dict[str, object]],
    ) -> dict[str, object]:
        captured["user_id"] = get_request_context().user_id
        captured["call_id"] = get_request_context().call_id
        captured["session_id"] = get_request_context().session_id
        return {"status": "completed"}

    monkeypatch.setattr(
        server,
        "_execute_task_invocation_with_context",
        execute_with_context,
    )

    context_token = set_request_context(ambient_context)
    try:
        await server._execute_task_invocation(context)
        assert get_request_context() is ambient_context
    finally:
        reset_request_context(context_token)

    assert captured["user_id"] == "user-a"
    assert captured["call_id"] == "call-a"
    assert captured["session_id"] == "partition-session"


@pytest.mark.asyncio
async def test_recovered_cancelled_invocation_uses_terminal_stream() -> None:
    captured: dict[str, object] = {}
    server = InvocationsHostServer(
        make_recovery_probe_graph(captured),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"cancelled-recovery-{uuid.uuid4()}"
    session_id = "cancelled-recovery-session"
    event_stream = await streams.get_or_create(invocation_id)
    await server._emit_invocation_status(
        event_stream,
        invocation_id=invocation_id,
        session_id=session_id,
        status="cancelled",
        error={"code": "cancelled", "message": "Invocation was cancelled."},
        close=True,
    )
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hi",
            "stream": False,
        },
        input_id=invocation_id,
        entry_mode="recovered",
    )

    try:
        result = await server._execute_task_invocation(context)
    finally:
        await streams.delete(invocation_id)

    assert result["status"] == "cancelled"
    assert result["error"]["code"] == "cancelled"
    assert captured == {}


@pytest.mark.asyncio
async def test_shutdown_persists_ready_checkpoint_before_recovery_exit() -> None:
    server = InvocationsHostServer(
        make_shutdown_checkpoint_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"shutdown-checkpoint-{uuid.uuid4()}"
    session_id = "shutdown-checkpoint-session"
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hi",
            "stream": False,
        },
        input_id=invocation_id,
    )

    try:
        await server._execute_task_invocation(context)
    finally:
        await streams.delete(invocation_id)

    assert server._invocation_state_store is not None
    recovery_state = await server._invocation_state_store.get_recovery_state(
        invocation_id
    )
    assert recovery_state is not None
    assert recovery_state["langgraph_thread_id"] == "shutdown-thread"
    assert recovery_state["langgraph_checkpoint_id"] == "checkpoint-ready"


@pytest.mark.asyncio
async def test_invocation_cancel_request_stops_running_turn() -> None:
    turn_started = threading.Event()
    server = InvocationsHostServer(
        make_checkpointed_steering_graph(turn_started),
        options=ResponsesServerOptions(steerable_conversations=True),
    )
    invocation_id = f"promoted-cancel-{uuid.uuid4()}"
    session_id = "promoted-cancel-session"
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "first",
            "stream": False,
        },
        input_id=invocation_id,
    )

    execution = asyncio.create_task(server._execute_task_invocation(context))
    assert await asyncio.to_thread(turn_started.wait, 5)
    server._cancel_requests[invocation_id].set()

    try:
        result = await asyncio.wait_for(execution, timeout=5)
    finally:
        await streams.delete(invocation_id)

    assert result["status"] == "cancelled"
    assert result["error"]["code"] == "cancelled"
    assert invocation_id not in server._cancel_requests


def test_invocations_and_responses_streams_can_share_host() -> None:
    class CombinedHost(InvocationAgentServerHost, ResponsesAgentServerHost):
        pass

    options = ResponsesServerOptions(steerable_conversations=True)
    app = CombinedHost(options=options, store=InMemoryResponseProvider())
    ResponsesHostServer(make_streaming_graph(), app=app, options=options)
    InvocationsHostServer(make_streaming_graph(), app=app, options=options)

    with TestClient(app) as client:
        invocation = client.post(
            "/invocations?agent_session_id=combined-session",
            json={"message": "ignored", "stream": True},
        )
        response = client.post(
            "/responses",
            json={"input": "ignored", "stream": True, "model": "test"},
        )

    assert invocation.status_code == 200, invocation.text
    assert "event: done" in invocation.text
    assert response.status_code == 200, response.text
    assert "event: response.completed" in response.text


def test_previous_invocation_id_mismatch_returns_conflict() -> None:
    options = ResponsesServerOptions(steerable_conversations=True)
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=options,
    )

    with _client(server) as client:
        first = client.post(
            "/invocations?agent_session_id=linear-session",
            json={"message": "first"},
        )
        assert first.status_code == 200, first.text

        second = client.post(
            "/invocations?agent_session_id=linear-session",
            json={
                "message": "second",
                "previous_invocation_id": "wrong-id",
            },
        )

    assert second.status_code == 409, second.text
    assert "previous_invocation_id" in second.json()["error"]


@pytest.mark.parametrize("status", [429, 500])
def test_task_backed_sse_sanitizes_mid_stream_worker_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invocation_error_exporter: InMemorySpanExporter,
    status: int,
) -> None:
    monkeypatch.setenv("AGENTSERVER_STATE_ROOT", str(tmp_path))
    secret = "SECRET-TASK-WORKER-BOOM"
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )

    async def _failing_stream(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
        yield ("messages", (AIMessageChunk(content="hi "), {}))
        exc = HttpResponseError(message=secret)
        exc.status_code = status
        raise exc

    monkeypatch.setattr(server.graph, "astream", _failing_stream)

    with _client(server) as client:
        resp = client.post(
            "/invocations?agent_session_id=task-sse-err",
            json={"message": "hello", "stream": True},
        )
        invocation_id = resp.headers["x-agent-invocation-id"]
        polled = client.get(f"/invocations/{invocation_id}")

    assert resp.status_code == 200, resp.text
    assert secret not in resp.text
    assert resp.text == (
        'data: {"token": "hi "}\n\n'
        'event: error\ndata: {"code": "internal_error", '
        '"message": "Internal server error."}\n\n'
    )
    assert polled.status_code == 200, polled.text
    assert secret not in polled.text
    assert polled.json()["status"] == "failed"
    assert polled.json()["error"] == {
        "code": "internal_error",
        "message": "Internal server error.",
    }
    (span,) = invocation_error_exporter.get_finished_spans()
    assert span.name == "invocation.failure"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes == {
        "error.code": "rate_limit_exceeded"
        if status == 429
        else "upstream_server_error",
        "invocation.failure_stage": "task_worker",
        "invocation.id": invocation_id,
        "error.upstream_http_status_code": status,
    }
    assert not span.events


_TOKEN_FRAME = b'data: {"token": "hi "}\n\n'
_INTERNAL_ERROR_FRAME = (
    b'event: error\ndata: {"code": "internal_error", '
    b'"message": "Internal server error."}\n\n'
)
_CANCELLED_ERROR_FRAME = (
    b'event: error\ndata: {"code": "cancelled", '
    b'"message": "Invocation was cancelled."}\n\n'
)


@pytest.mark.parametrize(
    ("mode", "expected_frames"),
    [
        ("subscribe_error", [_INTERNAL_ERROR_FRAME]),
        ("read_error", [_TOKEN_FRAME, _INTERNAL_ERROR_FRAME]),
        ("premature_eof", [_TOKEN_FRAME, _INTERNAL_ERROR_FRAME]),
        (
            "encoding_error",
            [
                _TOKEN_FRAME,
                b'event: output_item\ndata: {"type": "message", "text": "ok"}\n\n',
                _INTERNAL_ERROR_FRAME,
            ],
        ),
        (
            "close_after_domain_error",
            [
                _TOKEN_FRAME,
                b'event: error\ndata: {"code": "interrupt_rejected", '
                b'"message": "Rejected."}\n\n',
            ],
        ),
    ],
)
async def test_stream_task_events_guards_reader_failures_and_cleanup(
    mode: str,
    expected_frames: list[bytes],
    invocation_error_exporter: InMemorySpanExporter,
) -> None:
    secret = "SECRET-READER-ERR"
    subscriber_closed = False
    stream_closed = False

    async def _sub() -> AsyncIterator[dict[str, Any]]:
        nonlocal subscriber_closed
        try:
            yield {"status": "in_progress", "token": "hi "}
            if mode == "read_error":
                raise RuntimeError(secret)
            if mode == "encoding_error":
                yield {
                    "status": "completed",
                    "output": [{"type": "message", "text": "ok"}, {"bad": object()}],
                }
            elif mode == "close_after_domain_error":
                yield {
                    "status": "failed",
                    "error": {"code": "interrupt_rejected", "message": "Rejected."},
                }
        finally:
            subscriber_closed = True
            if mode == "close_after_domain_error":
                raise RuntimeError(secret)

    def _subscribe() -> AsyncIterator[dict[str, Any]]:
        if mode == "subscribe_error":
            raise RuntimeError(secret)
        return _sub()

    async def _close_stream() -> None:
        nonlocal stream_closed
        stream_closed = True

    server = InvocationsHostServer(make_echo_graph())
    fake_stream = SimpleNamespace(subscribe=_subscribe, close=_close_stream)
    frames = [
        frame
        async for frame in server._stream_task_events(fake_stream)  # type: ignore[arg-type]
    ]

    assert frames == expected_frames
    assert secret.encode() not in b"".join(frames)
    assert stream_closed is False
    if mode != "subscribe_error":
        assert subscriber_closed is True
    expected_codes = {
        "subscribe_error": ["internal_error"],
        "read_error": ["internal_error"],
        "encoding_error": ["internal_error"],
        "premature_eof": ["stream_ended_without_final_event"],
        "close_after_domain_error": [],
    }
    assert [
        (span.attributes or {})["error.code"]
        for span in invocation_error_exporter.get_finished_spans()
        if (span.attributes or {}).get("invocation.failure_stage") == "stream_delivery"
    ] == expected_codes[mode]


async def test_stream_task_events_early_close_closes_only_subscriber() -> None:
    subscriber_closed = False
    stream_closed = False

    async def _sub() -> AsyncIterator[dict[str, Any]]:
        nonlocal subscriber_closed
        try:
            yield {"status": "in_progress", "token": "hi "}
            yield {"status": "completed", "output": []}
        finally:
            subscriber_closed = True

    async def _close_stream() -> None:
        nonlocal stream_closed
        stream_closed = True

    server = InvocationsHostServer(make_echo_graph())
    fake_stream = SimpleNamespace(subscribe=_sub, close=_close_stream)
    sse = server._stream_task_events(fake_stream)  # type: ignore[arg-type]

    assert await anext(sse) == _TOKEN_FRAME
    await getattr(sse, "aclose")()
    assert subscriber_closed is True
    assert stream_closed is False


@pytest.mark.parametrize("invalid_hitl", [False, True])
def test_direct_input_preparation_records_failure(
    monkeypatch: pytest.MonkeyPatch,
    invocation_error_exporter: InMemorySpanExporter,
    invalid_hitl: bool,
) -> None:
    server = InvocationsHostServer(make_echo_graph())
    if invalid_hitl:
        message: str | list[dict[str, str]] = [
            {"type": "function_call_output", "call_id": "missing", "output": "ok"}
        ]
    else:
        message = "hello"

        def fail_build_input(_: str) -> Any:
            raise RuntimeError("SECRET-INPUT-PREPARATION")

        monkeypatch.setattr(server, "build_input", fail_build_input)

    with _client(server) as client:
        resp = client.post("/invocations", json={"message": message, "stream": True})

    assert resp.status_code == (400 if invalid_hitl else 500), resp.text
    assert resp.headers["content-type"] == "application/json"
    if invalid_hitl:
        assert resp.json() == {
            "error": "Structured HITL items require a pending LangGraph interrupt."
        }
    else:
        assert "SECRET-INPUT-PREPARATION" not in resp.text
    (span,) = invocation_error_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes == {
        "error.code": "invalid_hitl_input" if invalid_hitl else "internal_error",
        "invocation.failure_stage": "direct_execution",
        "invocation.id": resp.headers["x-agent-invocation-id"],
    }
    assert not span.events


@pytest.mark.parametrize("hook", ["build_runnable_config", "parse_output"])
def test_direct_hook_timeout_records_failure(
    monkeypatch: pytest.MonkeyPatch,
    invocation_error_exporter: InMemorySpanExporter,
    hook: str,
) -> None:
    server = InvocationsHostServer(make_echo_graph())

    def fail_hook(_: Any) -> Any:
        raise TimeoutError("SECRET-DIRECT-HOOK")

    monkeypatch.setattr(server, hook, fail_hook)
    with _client(server) as client:
        response = client.post("/invocations", json={"message": "hello"})

    assert response.status_code == 500, response.text
    assert response.headers["content-type"] == "application/json"
    assert "SECRET-DIRECT-HOOK" not in response.text
    (span,) = invocation_error_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes == {
        "error.code": "timeout",
        "invocation.failure_stage": "direct_execution",
        "invocation.id": response.headers["x-agent-invocation-id"],
    }
    assert not span.events


def test_direct_sse_records_langgraph_node_timeout(
    invocation_error_exporter: InMemorySpanExporter,
) -> None:
    from langgraph.graph import END, START, MessagesState, StateGraph

    async def blocked_node(_: MessagesState) -> dict[str, Any]:
        await asyncio.sleep(0.25)
        return {}

    graph = StateGraph(MessagesState)
    graph.add_node("blocked", RunnableLambda(blocked_node), timeout=0.01)
    graph.add_edge(START, "blocked")
    graph.add_edge("blocked", END)
    server = InvocationsHostServer(graph.compile())
    with _client(server) as client:
        response = client.post(
            "/invocations", json={"message": "hello", "stream": True}
        )

    assert response.status_code == 200, response.text
    assert (
        response.text == 'event: error\ndata: {"error": "Internal server error."}\n\n'
    )
    (span,) = invocation_error_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes == {
        "error.code": "timeout",
        "invocation.failure_stage": "direct_execution",
        "invocation.id": response.headers["x-agent-invocation-id"],
    }
    assert not span.events


@pytest.mark.parametrize(
    ("scenario", "code", "status"),
    [
        ("internal", "internal_error", None),
        ("overflow", "context_length_exceeded", None),
        ("adapted_overflow", "context_length_exceeded", 400),
        ("openai_timeout", "timeout", None),
        ("anthropic_timeout", "timeout", None),
        ("azure_request_timeout", "timeout", None),
        ("azure_response_timeout", "timeout", None),
    ],
)
def test_direct_sse_sanitizes_mid_stream_graph_error(
    monkeypatch: pytest.MonkeyPatch,
    invocation_error_exporter: InMemorySpanExporter,
    scenario: str,
    code: str,
    status: int | None,
) -> None:
    import anthropic
    import httpx
    import openai
    from azure.core.exceptions import (
        ServiceRequestTimeoutError,
        ServiceResponseTimeoutError,
    )

    class _AdapterOverflowError(ContextOverflowError, openai.BadRequestError):
        pass

    server = InvocationsHostServer(make_echo_graph())
    message = "SECRET-DIRECT-GRAPH-BOOM"
    # The SDK versions can annotate these transport objects with different HTTPX types.
    request: Any = httpx.Request("POST", "https://example.invalid/responses")
    bad_response: Any = httpx.Response(400, request=request)
    errors = {
        "internal": RuntimeError(message),
        "overflow": ContextOverflowError(message),
        "adapted_overflow": _AdapterOverflowError(
            message,
            response=bad_response,
            body={"code": "other"},
        ),
        "openai_timeout": openai.APITimeoutError(request=request),
        "anthropic_timeout": anthropic.APITimeoutError(request=request),
        "azure_request_timeout": ServiceRequestTimeoutError(message),
        "azure_response_timeout": ServiceResponseTimeoutError(message),
    }

    async def _failing_stream(*_: Any, **__: Any) -> AsyncIterator[Any]:
        yield (AIMessageChunk(content="hi "), {})
        raise errors[scenario]

    monkeypatch.setattr(server.graph, "astream", _failing_stream)

    with _client(server) as client:
        resp = client.post(
            "/invocations",
            json={"message": "hello", "stream": True},
        )

    assert resp.status_code == 200, resp.text
    assert resp.text == (
        'data: {"token": "hi "}\n\n'
        'event: error\ndata: {"error": "Internal server error."}\n\n'
    )
    (span,) = invocation_error_exporter.get_finished_spans()
    assert span.name == "invocation.failure"
    assert span.status.status_code is StatusCode.ERROR
    expected: dict[str, str | int] = {
        "error.code": code,
        "invocation.failure_stage": "direct_execution",
        "invocation.id": resp.headers["x-agent-invocation-id"],
    }
    if status is not None:
        expected["error.upstream_http_status_code"] = status
    assert span.attributes == expected
    assert not span.events


@pytest.mark.parametrize(
    ("scenario", "spec_version", "keepalive_interval"),
    [
        ("graph_cancel", "2.3", 0),
        ("graph_cancel", "2.3", 15),
        ("graph_cancel", "2.4", 0),
        ("graph_cancel", "2.4", 15),
        ("http_disconnect", "2.3", 0),
        ("http_disconnect", "2.3", 15),
    ],
)
async def test_direct_sse_cancellation(
    scenario: str,
    spec_version: str,
    keepalive_interval: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SSE_KEEPALIVE_INTERVAL", str(keepalive_interval))
    secret = "SECRET-DIRECT-GRAPH-CANCEL"
    server = InvocationsHostServer(make_echo_graph())
    token_received = asyncio.Event()
    awaiting_next = asyncio.Event()
    graph_cancelled = asyncio.Event()
    graph_closed = asyncio.Event()

    async def _stream(*_: Any, **__: Any) -> AsyncIterator[Any]:
        try:
            yield (AIMessageChunk(content="hi "), {})
            await token_received.wait()
            if scenario == "graph_cancel":
                raise asyncio.CancelledError(secret)
            awaiting_next.set()
            await asyncio.Future()
        except asyncio.CancelledError:
            graph_cancelled.set()
            raise
        finally:
            graph_closed.set()

    monkeypatch.setattr(server.graph, "astream", _stream)

    request_body = json.dumps({"message": "hello", "stream": True}).encode("utf-8")
    sent_request = False
    status_code: int | None = None
    chunks: list[bytes] = []
    completed_response = False

    async def _receive() -> dict[str, Any]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": request_body, "more_body": False}
        if scenario == "http_disconnect":
            await awaiting_next.wait()
            return {"type": "http.disconnect"}
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def _send(message: MutableMapping[str, Any]) -> None:
        nonlocal status_code, completed_response
        if message["type"] == "http.response.start":
            status_code = message["status"]
            return
        if message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
            if chunk == _TOKEN_FRAME:
                token_received.set()
            if not message.get("more_body", False):
                completed_response = True

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/invocations",
        "raw_path": b"/invocations",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(request_body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    async with server.app.router.lifespan_context(server.app):
        async with asyncio.timeout(5.0):
            await server.app(scope, _receive, _send)
            await graph_closed.wait()

    assert status_code == 200
    assert graph_closed.is_set()
    body = b"".join(chunks)
    if scenario == "graph_cancel":
        assert completed_response is True
        assert body == (
            _TOKEN_FRAME
            + b'event: error\ndata: {"error": "Invocation was cancelled."}\n\n'
        )
        assert secret.encode() not in body
    else:
        assert graph_cancelled.is_set()
        assert body == _TOKEN_FRAME
        assert completed_response is False


def test_direct_sse_guards_post_graph_hitl_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = InvocationsHostServer(make_checkpointed_echo_graph())

    class _UnstringableValue:
        def __str__(self) -> str:
            raise RuntimeError("SECRET-DIRECT-HITL-TAIL-BOOM")

    async def _stream_with_interrupt(
        *_: Any, **__: Any
    ) -> AsyncIterator[tuple[str, Any]]:
        yield ("messages", (AIMessageChunk(content="hi "), {}))
        yield (
            "updates",
            {"__interrupt__": (Interrupt(value=_UnstringableValue(), id="int-1"),)},
        )

    monkeypatch.setattr(server.graph, "astream", _stream_with_interrupt)

    with _client(server) as client:
        resp = client.post(
            "/invocations?agent_session_id=direct-hitl-tail-err",
            json={"message": "hello", "stream": True},
        )

    assert resp.status_code == 200, resp.text
    assert resp.text == (
        'data: {"token": "hi "}\n\n'
        'event: error\ndata: {"error": "Internal server error."}\n\n'
    )


@pytest.mark.parametrize(
    "scenario",
    ["file_replay_enospc", "early_worker_setup_error", "worker_cancelled_error"],
)
async def test_task_backed_sse_terminates_without_terminal_replay_event(
    scenario: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("AGENTSERVER_STATE_ROOT", str(tmp_path))
    secret = "SECRET-UNPUBLISHED-TERMINAL-BOOM"
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )

    token_received = asyncio.Event()
    real_fsync = os.fsync
    target_stat: os.stat_result | None = None
    fsync_enospc_count = 0
    active_run: TaskRun[dict[str, Any]] | None = None

    if scenario == "file_replay_enospc":

        async def _gated_stream(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
            yield ("messages", (AIMessageChunk(content="hi "), {}))
            await token_received.wait()
            yield ("values", {"messages": [AIMessage(content="hi ")]})

        def _scoped_fsync(fd: int) -> None:
            nonlocal fsync_enospc_count
            if target_stat is not None and os.path.samestat(os.fstat(fd), target_stat):
                fsync_enospc_count += 1
                raise OSError(errno.ENOSPC, "No space left on device")
            real_fsync(fd)

        monkeypatch.setattr(server.graph, "astream", _gated_stream)
        monkeypatch.setattr(os, "fsync", _scoped_fsync)
    elif scenario == "worker_cancelled_error":

        async def _cancelled_stream(
            *_: Any, **__: Any
        ) -> AsyncIterator[tuple[str, Any]]:
            yield ("messages", (AIMessageChunk(content="hi "), {}))
            await token_received.wait()
            raise asyncio.CancelledError(secret)

        monkeypatch.setattr(server.graph, "astream", _cancelled_stream)
    else:

        def _boom(*_: Any, **__: Any) -> Any:
            raise RuntimeError(secret)

        monkeypatch.setattr(server, "build_task_runnable_config", _boom)

    request_body = json.dumps({"message": "hello", "stream": True}).encode("utf-8")
    sent_request = False
    status_code: int | None = None
    invocation_id: str | None = None
    chunks: list[bytes] = []
    completed_response = False

    async def _receive() -> dict[str, Any]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": request_body, "more_body": False}
        await asyncio.Future()
        return {"type": "http.disconnect"}

    async def _send(message: MutableMapping[str, Any]) -> None:
        nonlocal status_code, invocation_id, target_stat, active_run, completed_response
        if message["type"] == "http.response.start":
            status_code = message["status"]
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message["headers"]
            }
            invocation_id = headers["x-agent-invocation-id"]
            return
        if message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
            if (
                scenario in {"file_replay_enospc", "worker_cancelled_error"}
                and not token_received.is_set()
                and chunk == _TOKEN_FRAME
            ):
                assert invocation_id is not None
                if scenario == "file_replay_enospc":
                    stream_path = tmp_path / "streams" / f"{invocation_id}.jsonl"
                    assert stream_path.is_file()
                    target_stat = os.stat(stream_path)
                else:
                    active_run = server._active_runs[invocation_id]
                token_received.set()
            if not message.get("more_body", False):
                completed_response = True

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/invocations",
        "raw_path": b"/invocations",
        "query_string": f"agent_session_id=task-sse-{scenario}".encode("ascii"),
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(request_body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    persisted: dict[str, Any] | None = None
    try:
        async with server.app.router.lifespan_context(server.app):
            async with asyncio.timeout(5.0):
                await server.app(scope, _receive, _send)
            assert invocation_id is not None
            persisted = await server._latest_invocation_event(invocation_id)
            if scenario == "worker_cancelled_error":
                assert active_run is not None
                with pytest.raises(TaskCancelled):
                    await active_run.result()
    finally:
        target_stat = None
        if invocation_id is not None:
            await streams.delete(invocation_id)

    assert status_code == 200
    assert completed_response is True
    body = b"".join(chunks)
    if scenario == "file_replay_enospc":
        assert fsync_enospc_count >= 1
        assert body == _TOKEN_FRAME + _INTERNAL_ERROR_FRAME
        assert persisted is not None
        assert persisted["status"] == "completed"
    elif scenario == "worker_cancelled_error":
        assert body == _TOKEN_FRAME + _CANCELLED_ERROR_FRAME
        assert persisted is not None
        assert persisted["status"] == "in_progress"
    else:
        assert body == _INTERNAL_ERROR_FRAME
