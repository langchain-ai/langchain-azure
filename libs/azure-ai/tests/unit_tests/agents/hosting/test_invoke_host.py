# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""End-to-end tests for ``InvocationsHostServer`` via Starlette TestClient."""

from __future__ import annotations

import asyncio
import errno
import json
import threading
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

pytest.importorskip("starlette")

from azure.ai.agentserver.core import (
    FoundryAgentRequestContext,
    get_request_context,
    reset_request_context,
    set_request_context,
)
from azure.ai.agentserver.core.streaming import (
    EventStream,
    EventStreamClosedError,
    streams,
)
from azure.ai.agentserver.core.tasks import TaskContext
from azure.ai.agentserver.invocations import InvocationAgentServerHost
from azure.ai.agentserver.responses import (
    InMemoryResponseProvider,
    ResponsesAgentServerHost,
    ResponsesServerOptions,
)
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command, Interrupt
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


def _client(server: InvocationsHostServer) -> TestClient:
    return TestClient(server.app)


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


def test_task_backed_invalid_hitl_input_returns_400() -> None:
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
                ]
            },
        )

    assert response.status_code == 400, response.text
    assert "pending" in response.json()["error"]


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


def _parse_invocation_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = ""
    for line in body.splitlines():
        if not line:
            event_name = ""
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            raw = line.split(":", 1)[1].strip()
            events.append((event_name, json.loads(raw)))
    return events


async def _collect_chunks(iterator: AsyncIterator[bytes]) -> list[bytes]:
    return [chunk async for chunk in iterator]


def _httpx_request(url: str = "https://example.invalid/v1/invocations") -> Any:
    import httpx

    return httpx.Request("POST", url)


def _httpx_response(status_code: int) -> Any:
    import httpx

    return httpx.Response(status_code, request=_httpx_request())


def test_map_invocation_error_is_allowlisted_and_static() -> None:
    import anthropic
    import httpx
    import openai
    from azure.core.exceptions import HttpResponseError
    from langchain_core.exceptions import ContextOverflowError
    from pydantic import BaseModel, ValidationError

    from langchain_azure_ai.agents.hosting._invoke_host import _map_invocation_error

    secret = "SECRET-INVOCATION-999"

    class _AdapterOverflowError(ContextOverflowError, openai.BadRequestError):
        pass

    class _SecretModel(BaseModel):
        count: int

    try:
        _SecretModel(count=secret)  # type: ignore[arg-type]
    except ValidationError as exc:
        validation_err = exc
    else:
        raise AssertionError("Expected ValidationError")

    def _azure_err(status_code: int) -> HttpResponseError:
        err = HttpResponseError(message=secret)
        err.status_code = status_code
        return err

    cases: list[tuple[Exception, str, str]] = [
        (
            ContextOverflowError(secret),
            "context_length_exceeded",
            "The request exceeds the model's context limit.",
        ),
        (
            _AdapterOverflowError(
                secret, response=_httpx_response(400), body={"code": "other"}
            ),
            "context_length_exceeded",
            "The request exceeds the model's context limit.",
        ),
        (
            openai.BadRequestError(
                secret,
                response=_httpx_response(400),
                body={"code": "context_length_exceeded", "message": secret},
            ),
            "context_length_exceeded",
            "The request exceeds the model's context limit.",
        ),
        (
            openai.BadRequestError(
                secret,
                response=_httpx_response(400),
                body={"code": "content_filter", "message": secret},
            ),
            "content_filter",
            "The model provider blocked the request under its content policy.",
        ),
        (
            openai.BadRequestError(
                secret,
                response=_httpx_response(400),
                body={"code": "unsupported_value", "message": secret},
            ),
            "unsupported_value",
            "The model provider rejected an unsupported request value.",
        ),
        (
            openai.BadRequestError(
                secret,
                response=_httpx_response(400),
                body={"code": "custom_code", "message": secret},
            ),
            "invalid_request_error",
            "The model provider rejected the request.",
        ),
        (
            anthropic.BadRequestError(
                secret,
                response=_httpx_response(400),
                body={"error": {"message": secret}},
            ),
            "invalid_request_error",
            "The model provider rejected the request.",
        ),
        (
            openai.RateLimitError(
                secret, response=_httpx_response(429), body={"message": secret}
            ),
            "rate_limit_exceeded",
            "An upstream service rate limit was exceeded.",
        ),
        (
            anthropic.RateLimitError(
                secret,
                response=_httpx_response(429),
                body={"error": {"message": secret}},
            ),
            "rate_limit_exceeded",
            "An upstream service rate limit was exceeded.",
        ),
        (
            _azure_err(429),
            "rate_limit_exceeded",
            "An upstream service rate limit was exceeded.",
        ),
        (
            openai.AuthenticationError(
                secret, response=_httpx_response(401), body={"message": secret}
            ),
            "authentication_error",
            "The agent could not authenticate to an upstream service.",
        ),
        (
            _azure_err(401),
            "authentication_error",
            "The agent could not authenticate to an upstream service.",
        ),
        (
            openai.PermissionDeniedError(
                secret, response=_httpx_response(403), body={"message": secret}
            ),
            "permission_denied",
            "An upstream service denied access.",
        ),
        (
            _azure_err(403),
            "permission_denied",
            "An upstream service denied access.",
        ),
        (
            openai.APITimeoutError(
                request=_httpx_request(f"https://internal.local/{secret}")
            ),
            "timeout",
            "An upstream request timed out.",
        ),
        (
            httpx.ReadTimeout(secret),
            "timeout",
            "An upstream request timed out.",
        ),
        (
            validation_err,
            "validation_error",
            "Validation failed during agent execution.",
        ),
        (
            openai.InternalServerError(
                secret, response=_httpx_response(500), body={"message": secret}
            ),
            "internal_error",
            "Internal server error.",
        ),
        (_azure_err(500), "internal_error", "Internal server error."),
        (TimeoutError(secret), "timeout", "Execution timed out."),
        (RuntimeError(secret), "internal_error", "Internal server error."),
    ]
    for case_exc, expected_code, expected_message in cases:
        code, message = _map_invocation_error(case_exc)
        assert (code, message) == (expected_code, expected_message)
        assert secret not in message


@pytest.mark.parametrize(
    "failure_stage",
    ["during_stream", "post_stream_encoding"],
)
def test_direct_streaming_mid_stream_error_sanitizes_and_closes_raw_stream(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    import openai

    secret = "SECRET-DIRECT-SSE-999"
    server = InvocationsHostServer(make_checkpointed_echo_graph())
    raw_closed = False

    class _TrackingStream:
        def __init__(self) -> None:
            self._emitted = False

        def __aiter__(self) -> "_TrackingStream":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            if not self._emitted:
                self._emitted = True
                return ("messages", (AIMessageChunk(content="hello "), {}))
            if failure_stage == "during_stream":
                raise openai.RateLimitError(
                    secret,
                    response=_httpx_response(429),
                    body={"code": "rate_limit_exceeded", "message": secret},
                )
            raise StopAsyncIteration

        async def aclose(self) -> None:
            nonlocal raw_closed
            raw_closed = True

    monkeypatch.setattr(server.graph, "astream", lambda *_, **__: _TrackingStream())
    if failure_stage == "post_stream_encoding":
        monkeypatch.setattr(
            "langchain_azure_ai.agents.hosting._invoke_host.interrupt_output_items",
            lambda _: [{"type": "function_call", "bad": object()}],
        )

    with _client(server) as client:
        resp = client.post("/invocations", json={"message": "hi", "stream": True})

    assert resp.status_code == 200, resp.text
    assert secret not in resp.text
    assert raw_closed is True
    events = _parse_invocation_sse(resp.text)
    assert events[0] == ("", {"token": "hello "})
    assert all(name != "done" for name, _ in events)
    error_events = [payload for name, payload in events if name == "error"]
    assert len(error_events) == 1
    if failure_stage == "during_stream":
        expected = {
            "code": "rate_limit_exceeded",
            "message": "An upstream service rate limit was exceeded.",
            "error": "An upstream service rate limit was exceeded.",
        }
    else:
        expected = {
            "code": "internal_error",
            "message": "Internal server error.",
            "error": "Internal server error.",
        }
    assert error_events[0] == expected


async def test_direct_streaming_client_cancel_closes_raw_stream_without_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = InvocationsHostServer(make_checkpointed_echo_graph())
    raw_closed = False

    class _CancelStream:
        def __init__(self) -> None:
            self._emitted = False

        def __aiter__(self) -> "_CancelStream":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            if not self._emitted:
                self._emitted = True
                return ("messages", (AIMessageChunk(content="hello "), {}))
            raise asyncio.CancelledError()

        async def aclose(self) -> None:
            nonlocal raw_closed
            raw_closed = True

    monkeypatch.setattr(server.graph, "astream", lambda *_, **__: _CancelStream())
    gen = server._stream_tokens({"messages": []}, {})
    first = await anext(gen)
    assert b'"token": "hello "' in first

    with pytest.raises(asyncio.CancelledError):
        await anext(gen)

    assert raw_closed is True


async def test_stream_pending_items_encoding_failure_emits_sanitized_error() -> None:
    chunks = [
        chunk
        async for chunk in InvocationsHostServer._stream_pending_items(
            [{"type": "function_call", "bad": object()}]
        )
    ]
    events = _parse_invocation_sse(b"".join(chunks).decode("utf-8"))
    assert events == [
        (
            "error",
            {
                "code": "internal_error",
                "message": "Internal server error.",
                "error": "Internal server error.",
            },
        )
    ]


@pytest.mark.parametrize("failure_mode", ["subscribe_error", "premature_eof"])
async def test_stream_task_events_guards_subscriber_error_and_premature_eof(
    failure_mode: str,
) -> None:
    secret = "SECRET-SUBSCRIBER-ERR"
    subscriber_closed = False
    stream_closed = False

    class _FakeSubscriber:
        def __init__(self) -> None:
            self._emitted = False

        def __aiter__(self) -> "_FakeSubscriber":
            return self

        async def __anext__(self) -> dict[str, Any]:
            if not self._emitted:
                self._emitted = True
                return {"status": "in_progress", "token": "hi "}
            if failure_mode == "subscribe_error":
                raise RuntimeError(secret)
            raise StopAsyncIteration

        async def aclose(self) -> None:
            nonlocal subscriber_closed
            subscriber_closed = True

    class _FakeEventStream:
        def subscribe(self) -> _FakeSubscriber:
            return _FakeSubscriber()

        async def close(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    server = InvocationsHostServer(make_echo_graph())
    chunks = [
        chunk
        async for chunk in server._stream_task_events(_FakeEventStream())  # type: ignore[arg-type]
    ]
    body = b"".join(chunks).decode("utf-8")
    assert secret not in body
    assert subscriber_closed is True
    assert stream_closed is False
    assert _parse_invocation_sse(body) == [
        ("", {"token": "hi "}),
        ("error", {"code": "internal_error", "message": "Internal server error."}),
    ]


@pytest.mark.parametrize(
    "failure_point",
    ["in_progress", "prepare_input", "sync_astream"],
)
async def test_task_writer_sanitizes_early_failures_and_closes_stream(
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    import openai

    secret = "SECRET-TASK-WRITER-777"
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"early-fail-{failure_point}-{uuid.uuid4()}"
    session_id = f"early-fail-session-{failure_point}"
    event_stream = await streams.get_or_create(invocation_id)
    rate_limit_exc = openai.RateLimitError(
        secret,
        response=_httpx_response(429),
        body={"code": "rate_limit_exceeded", "message": secret},
    )

    if failure_point == "in_progress":
        original_emit = server._emit_invocation_status
        calls = 0

        async def _fail_in_progress(*args: Any, **kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            if calls == 1 and kwargs.get("status") == "in_progress":
                raise RuntimeError(secret)
            await original_emit(*args, **kwargs)

        monkeypatch.setattr(server, "_emit_invocation_status", _fail_in_progress)
    elif failure_point == "prepare_input":

        async def _fail_prepare(*_: Any, **__: Any) -> Any:
            raise rate_limit_exc

        monkeypatch.setattr(server, "_prepare_graph_input", _fail_prepare)
    else:
        monkeypatch.setattr(
            server.graph,
            "astream",
            lambda *_, **__: (_ for _ in ()).throw(rate_limit_exc),
        )

    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hello",
            "stream": True,
        },
        input_id=invocation_id,
    )

    try:
        with pytest.raises(
            RuntimeError if failure_point == "in_progress" else openai.RateLimitError
        ):
            await server._execute_task_invocation(context)

        sse_chunks = await asyncio.wait_for(
            _collect_chunks(server._stream_task_events(event_stream)),
            timeout=5,
        )
        sse_body = b"".join(sse_chunks).decode("utf-8")
        assert secret not in sse_body
        expected_error = (
            {"code": "internal_error", "message": "Internal server error."}
            if failure_point == "in_progress"
            else {
                "code": "rate_limit_exceeded",
                "message": "An upstream service rate limit was exceeded.",
            }
        )
        assert _parse_invocation_sse(sse_body) == [("error", expected_error)]
        latest = await server._latest_invocation_event(invocation_id)
        assert latest is not None
        assert latest["status"] == "failed"
        assert secret not in json.dumps(latest)
        with pytest.raises(EventStreamClosedError):
            await event_stream.emit({"sequence_number": 999, "status": "failed"})
    finally:
        await streams.delete(invocation_id)


def test_task_backed_http_streaming_mid_stream_error_emits_single_sanitized_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openai

    secret = "SECRET-TASK-HTTP-SSE"
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )

    async def _failing_stream(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
        yield ("messages", (AIMessageChunk(content="hello "), {}))
        raise openai.RateLimitError(
            secret,
            response=_httpx_response(429),
            body={"code": "rate_limit_exceeded", "message": secret},
        )

    monkeypatch.setattr(server.graph, "astream", _failing_stream)

    with _client(server) as client:
        resp = client.post(
            "/invocations?agent_session_id=task-http-sse-err",
            json={"message": "hi", "stream": True},
        )

    assert resp.status_code == 200, resp.text
    assert secret not in resp.text
    events = _parse_invocation_sse(resp.text)
    assert events == [
        ("", {"token": "hello "}),
        (
            "error",
            {
                "code": "rate_limit_exceeded",
                "message": "An upstream service rate limit was exceeded.",
            },
        ),
    ]


async def test_stream_task_events_terminates_when_replay_emit_and_close_both_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"enospc-{uuid.uuid4()}"
    session_id = "enospc-session"
    event_stream = await streams.get_or_create(invocation_id)
    original_emit = event_stream.emit

    async def _fail_terminal_emit(event: Any, *, close: bool = False) -> None:
        if close:
            raise OSError("No space left on device")
        await original_emit(event, close=False)

    async def _fail_close() -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(event_stream, "emit", _fail_terminal_emit)
    monkeypatch.setattr(event_stream, "close", _fail_close)

    async def _failing_stream(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
        yield ("messages", (AIMessageChunk(content="partial "), {}))
        raise RuntimeError("SECRET-ENOSPC")

    from langchain_azure_ai.agents.hosting._invoke_host import _TaskCompletionSignal

    monkeypatch.setattr(server.graph, "astream", _failing_stream)
    producer_completion = _TaskCompletionSignal()

    async def _run_producer() -> None:
        context = TaskContext(
            task_id=session_id,
            session_id=session_id,
            input={
                "invocation_id": invocation_id,
                "session_id": session_id,
                "message": "hi",
                "stream": True,
            },
            input_id=invocation_id,
        )
        try:
            await server._execute_task_invocation(context)
        except RuntimeError:
            pass
        finally:
            producer_completion.done.set()

    try:
        producer_task = asyncio.create_task(_run_producer())
        sse_chunks = await asyncio.wait_for(
            _collect_chunks(
                server._stream_task_events(
                    event_stream, producer_completion=producer_completion
                )
            ),
            timeout=5,
        )
        await asyncio.wait_for(producer_task, timeout=5)
        sse_body = b"".join(sse_chunks).decode("utf-8")
        assert "SECRET-ENOSPC" not in sse_body
        assert _parse_invocation_sse(sse_body) == [
            ("", {"token": "partial "}),
            ("error", {"code": "internal_error", "message": "Internal server error."}),
        ]
    finally:
        await streams.delete(invocation_id)


async def test_task_writer_fails_instead_of_done_when_post_drain_aclose_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingTeardownStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_FailingTeardownStream":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            if not self._done:
                self._done = True
                return ("values", {"messages": [AIMessage(content="ok")]})
            raise StopAsyncIteration

        async def aclose(self) -> None:
            raise OSError("SECRET-TEARDOWN-FAIL")

    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    monkeypatch.setattr(
        server.graph, "astream", lambda *_, **__: _FailingTeardownStream()
    )
    invocation_id = f"teardown-fail-{uuid.uuid4()}"
    session_id = "teardown-fail-session"
    event_stream = await streams.get_or_create(invocation_id)
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hello",
            "stream": True,
        },
        input_id=invocation_id,
    )
    try:
        with pytest.raises(OSError, match="SECRET-TEARDOWN-FAIL"):
            await server._execute_task_invocation(context)

        sse_chunks = await asyncio.wait_for(
            _collect_chunks(server._stream_task_events(event_stream)),
            timeout=5,
        )
        sse_body = b"".join(sse_chunks).decode("utf-8")
        assert "SECRET-TEARDOWN-FAIL" not in sse_body
        assert _parse_invocation_sse(sse_body) == [
            ("error", {"code": "internal_error", "message": "Internal server error."})
        ]
        with pytest.raises(EventStreamClosedError):
            await event_stream.emit({"sequence_number": 999, "status": "completed"})
    finally:
        await streams.delete(invocation_id)


async def test_task_cancellation_write_failure_closes_replay_and_clears_cancel_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn_started = threading.Event()
    server = InvocationsHostServer(
        make_checkpointed_steering_graph(turn_started),
        options=ResponsesServerOptions(resilient_background=True),
    )
    invocation_id = f"cancel-write-fail-{uuid.uuid4()}"
    session_id = "cancel-write-fail-session"
    event_stream = await streams.get_or_create(invocation_id)
    original_emit = server._emit_invocation_status

    async def _fail_cancelled_emit(*args: Any, **kwargs: Any) -> None:
        if kwargs.get("status") == "cancelled":
            raise OSError("disk full")
        await original_emit(*args, **kwargs)

    monkeypatch.setattr(server, "_emit_invocation_status", _fail_cancelled_emit)

    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "first",
            "stream": True,
        },
        input_id=invocation_id,
    )

    try:
        execution = asyncio.create_task(server._execute_task_invocation(context))
        assert await asyncio.to_thread(turn_started.wait, 5)
        server._cancel_requests[invocation_id].set()

        with pytest.raises(OSError, match="disk full"):
            await asyncio.wait_for(execution, timeout=5)

        assert invocation_id not in server._cancel_requests
        with pytest.raises(EventStreamClosedError):
            await event_stream.emit({"sequence_number": 999, "status": "cancelled"})

        sse_chunks = await asyncio.wait_for(
            _collect_chunks(server._stream_task_events(event_stream)),
            timeout=5,
        )
        assert _parse_invocation_sse(b"".join(sse_chunks).decode("utf-8")) == [
            ("error", {"code": "internal_error", "message": "Internal server error."})
        ]
    finally:
        await streams.delete(invocation_id)


async def test_cleanup_originated_cancelled_error_preserves_primary_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import openai

    class _FalseCancelCloseStream:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc
            self._emitted = False

        def __aiter__(self) -> "_FalseCancelCloseStream":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            if not self._emitted:
                self._emitted = True
                return ("messages", (AIMessageChunk(content="part "), {}))
            raise self._exc

        async def aclose(self) -> None:
            child = asyncio.create_task(asyncio.sleep(10))
            child.cancel()
            await child

    rate_limit = openai.RateLimitError(
        "SECRET-CLEANUP-CANCEL",
        response=_httpx_response(429),
        body={"code": "rate_limit_exceeded", "message": "SECRET-CLEANUP-CANCEL"},
    )

    direct_server = InvocationsHostServer(make_checkpointed_echo_graph())
    monkeypatch.setattr(
        direct_server.graph,
        "astream",
        lambda *_, **__: _FalseCancelCloseStream(rate_limit),
    )
    direct_body = b"".join(
        [chunk async for chunk in direct_server._stream_tokens({"messages": []}, {})]
    ).decode("utf-8")
    assert "SECRET-CLEANUP-CANCEL" not in direct_body
    assert _parse_invocation_sse(direct_body) == [
        ("", {"token": "part "}),
        (
            "error",
            {
                "code": "rate_limit_exceeded",
                "message": "An upstream service rate limit was exceeded.",
                "error": "An upstream service rate limit was exceeded.",
            },
        ),
    ]

    task_server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    monkeypatch.setattr(
        task_server.graph,
        "astream",
        lambda *_, **__: _FalseCancelCloseStream(rate_limit),
    )
    invocation_id = f"false-cancel-close-{uuid.uuid4()}"
    session_id = "false-cancel-session"
    event_stream = await streams.get_or_create(invocation_id)
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hello",
            "stream": True,
        },
        input_id=invocation_id,
    )
    try:
        with pytest.raises(openai.RateLimitError):
            await task_server._execute_task_invocation(context)

        with pytest.raises(EventStreamClosedError):
            await event_stream.emit({"sequence_number": 999, "status": "failed"})
        latest = await task_server._latest_invocation_event(invocation_id)
        assert latest is not None
        assert latest["status"] == "failed"
        assert latest["error"] == {
            "code": "rate_limit_exceeded",
            "message": "An upstream service rate limit was exceeded.",
        }
    finally:
        await streams.delete(invocation_id)


async def test_task_writer_closes_graph_stream_once_when_output_parser_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close_calls = 0

    class _SingleCloseStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_SingleCloseStream":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            if not self._done:
                self._done = True
                return ("values", {"messages": [AIMessage(content="ok")]})
            raise StopAsyncIteration

        async def aclose(self) -> None:
            nonlocal close_calls
            close_calls += 1

    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        output_parser=lambda _: (_ for _ in ()).throw(
            RuntimeError("SECRET-PARSER-FAIL")
        ),
        options=ResponsesServerOptions(resilient_background=True),
    )
    monkeypatch.setattr(server.graph, "astream", lambda *_, **__: _SingleCloseStream())
    invocation_id = f"parser-fail-{uuid.uuid4()}"
    session_id = "parser-fail-session"
    event_stream = await streams.get_or_create(invocation_id)
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hello",
            "stream": False,
        },
        input_id=invocation_id,
    )
    try:
        with pytest.raises(RuntimeError, match="SECRET-PARSER-FAIL"):
            await server._execute_task_invocation(context)

        assert close_calls == 1
        with pytest.raises(EventStreamClosedError):
            await event_stream.emit({"sequence_number": 999, "status": "failed"})
    finally:
        await streams.delete(invocation_id)


async def test_caller_cancellation_during_second_close_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    second_close_started = asyncio.Event()

    class _RawStream:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_RawStream":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            if not self._done:
                self._done = True
                return ("values", {"messages": [AIMessage(content="ok")]})
            raise StopAsyncIteration

        async def aclose(self) -> None:
            second_close_started.set()
            await asyncio.Event().wait()

    class _FailingCloseWrapper:
        def __init__(self, inner: _RawStream) -> None:
            self._inner = inner

        def __aiter__(self) -> "_FailingCloseWrapper":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            return await self._inner.__anext__()

        async def aclose(self) -> None:
            raise OSError("first close failed")

    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    monkeypatch.setattr(server.graph, "astream", lambda *_, **__: _RawStream())
    monkeypatch.setattr(
        "langchain_azure_ai.agents.hosting._invoke_host.track_pending_interrupts",
        lambda raw, _pending: _FailingCloseWrapper(raw),
    )

    invocation_id = f"cancel-second-close-{uuid.uuid4()}"
    session_id = "cancel-second-close-session"
    event_stream = await streams.get_or_create(invocation_id)
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hello",
            "stream": False,
        },
        input_id=invocation_id,
    )
    try:
        execution = asyncio.create_task(server._execute_task_invocation(context))
        await asyncio.wait_for(second_close_started.wait(), timeout=5)
        assert execution.cancel() is True

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(execution, timeout=5)

        latest = await server._latest_invocation_event(invocation_id)
        assert latest is None or latest.get("status") != "completed"
        assert invocation_id not in server._cancel_requests
        with pytest.raises(EventStreamClosedError):
            await event_stream.emit({"sequence_number": 999, "status": "completed"})
    finally:
        await streams.delete(invocation_id)


async def test_queued_streaming_cancellation_with_delayed_persistence_emits_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from azure.ai.agentserver.core.tasks import TaskCancelled

    from langchain_azure_ai.agents.hosting._invoke_host import _TaskCompletionSignal

    monkeypatch.setattr(
        "langchain_azure_ai.agents.hosting._invoke_host._PRODUCER_EXIT_DRAIN_SECONDS",
        0.02,
    )
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )
    invocation_id = f"queued-cancel-slow-{uuid.uuid4()}"
    event_stream = await streams.get_or_create(invocation_id)
    await event_stream.emit(
        {
            "id": invocation_id,
            "status": "queued",
            "agent_session_id": "queued-session",
            "sequence_number": 0,
        }
    )

    class _CancelledRun:
        async def result(self) -> dict[str, Any]:
            raise TaskCancelled()

    completion = _TaskCompletionSignal()
    await server._remove_active_run_when_done(
        invocation_id,
        _CancelledRun(),  # type: ignore[arg-type]
        completion,
    )

    try:
        sse_chunks = await asyncio.wait_for(
            _collect_chunks(
                server._stream_task_events(event_stream, producer_completion=completion)
            ),
            timeout=5,
        )
        assert _parse_invocation_sse(b"".join(sse_chunks).decode("utf-8")) == [
            (
                "error",
                {
                    "code": "cancelled",
                    "message": "Invocation was cancelled.",
                },
            )
        ]
    finally:
        await streams.delete(invocation_id)


@pytest.mark.parametrize("shutdown", [False, True], ids=["cancel", "shutdown"])
async def test_error_teardown_cancellation_cleans_up_non_shutdown_replay(
    monkeypatch: pytest.MonkeyPatch,
    shutdown: bool,
) -> None:
    close_started = asyncio.Event()

    class _FailThenBlockCloseStream:
        def __aiter__(self) -> "_FailThenBlockCloseStream":
            return self

        async def __anext__(self) -> tuple[str, Any]:
            raise RuntimeError("graph boom")

        async def aclose(self) -> None:
            close_started.set()
            await asyncio.Event().wait()

    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(resilient_background=True),
    )
    monkeypatch.setattr(
        server.graph, "astream", lambda *_, **__: _FailThenBlockCloseStream()
    )

    invocation_id = f"cancel-error-teardown-{shutdown}-{uuid.uuid4()}"
    session_id = f"cancel-error-teardown-session-{shutdown}"
    event_stream = await streams.get_or_create(invocation_id)
    context = TaskContext(
        task_id=session_id,
        session_id=session_id,
        input={
            "invocation_id": invocation_id,
            "session_id": session_id,
            "message": "hello",
            "stream": True,
        },
        input_id=invocation_id,
    )
    try:
        execution = asyncio.create_task(server._execute_task_invocation(context))
        await asyncio.wait_for(close_started.wait(), timeout=5)
        cancel_request = server._cancel_requests[invocation_id]
        if shutdown:
            context.shutdown.set()
        assert execution.cancel() is True

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(execution, timeout=5)

        if shutdown:
            assert server._cancel_requests.get(invocation_id) is cancel_request
            await event_stream.emit({"sequence_number": 999, "status": "in_progress"})
        else:
            assert invocation_id not in server._cancel_requests
            with pytest.raises(EventStreamClosedError):
                await event_stream.emit({"sequence_number": 999, "status": "failed"})
    finally:
        await streams.delete(invocation_id)


@pytest.mark.parametrize("outcome", ["completed", "rate_limit"])
def test_slow_replay_read_after_closed_stream_preserves_terminal_event(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    import openai

    monkeypatch.setattr(
        "langchain_azure_ai.agents.hosting._invoke_host._PRODUCER_EXIT_DRAIN_SECONDS",
        0.02,
    )
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )

    if outcome == "completed":

        async def _graph_stream(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
            yield ("messages", (AIMessageChunk(content="hello "), {}))
            yield ("values", {"messages": [AIMessage(content="hello ")]})

    else:

        async def _graph_stream(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
            yield ("messages", (AIMessageChunk(content="hello "), {}))
            raise openai.RateLimitError(
                "SECRET-SLOW-REPLAY",
                response=_httpx_response(429),
                body={"code": "rate_limit_exceeded", "message": "SECRET-SLOW-REPLAY"},
            )

    monkeypatch.setattr(server.graph, "astream", _graph_stream)

    producer_done_seen = asyncio.Event()
    original_remove = server._remove_active_run_when_done

    async def _observe_remove(*args: Any, **kwargs: Any) -> None:
        try:
            await original_remove(*args, **kwargs)
        finally:
            producer_done_seen.set()

    monkeypatch.setattr(server, "_remove_active_run_when_done", _observe_remove)

    original_get_or_create = streams.get_or_create

    async def _slow_replay_get_or_create(stream_id: str) -> EventStream:
        event_stream = await original_get_or_create(stream_id)
        if getattr(event_stream, "_slow_wrapped", False):
            return event_stream
        original_subscribe = event_stream.subscribe

        def _slow_subscribe(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            inner = original_subscribe(*args, **kwargs)

            async def _delayed() -> AsyncIterator[Any]:
                async for item in inner:
                    if isinstance(item, dict) and item.get("status") in {
                        "completed",
                        "failed",
                    }:
                        await asyncio.wait_for(producer_done_seen.wait(), timeout=5)
                        await asyncio.sleep(0.06)
                    yield item

            return _delayed()

        monkeypatch.setattr(event_stream, "subscribe", _slow_subscribe)
        setattr(event_stream, "_slow_wrapped", True)
        return event_stream

    monkeypatch.setattr(streams, "get_or_create", _slow_replay_get_or_create)

    with _client(server) as client:
        resp = client.post(
            f"/invocations?agent_session_id=slow-replay-{outcome}",
            json={"message": "hi", "stream": True},
        )

    assert resp.status_code == 200, resp.text
    assert "SECRET-SLOW-REPLAY" not in resp.text
    events = _parse_invocation_sse(resp.text)
    if outcome == "completed":
        assert events == [("", {"token": "hello "}), ("done", {})]
    else:
        assert events == [
            ("", {"token": "hello "}),
            (
                "error",
                {
                    "code": "rate_limit_exceeded",
                    "message": "An upstream service rate limit was exceeded.",
                },
            ),
        ]


async def test_failed_same_id_retry_preserves_existing_stream_completion_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from azure.ai.agentserver.core.tasks import TaskConflictError

    from langchain_azure_ai.agents.hosting._invoke_host import _TaskCompletionSignal

    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )
    invocation_id = f"same-id-retry-{uuid.uuid4()}"
    event_stream = await streams.get_or_create(invocation_id)
    existing = _TaskCompletionSignal()
    retry = _TaskCompletionSignal()
    server._stream_completions.setdefault(id(event_stream), set()).add(existing)

    assert server._invocation_task is not None

    async def _fail_start(**_: Any) -> Any:
        raise TaskConflictError(current_status="in_progress")

    monkeypatch.setattr(server._invocation_task, "start", _fail_start)
    request = SimpleNamespace(
        state=SimpleNamespace(
            invocation_id=invocation_id,
            session_id="same-id-session",
            user_id=None,
            call_id=None,
        )
    )

    try:
        with pytest.raises(TaskConflictError):
            await server._start_task_invocation(
                request,  # type: ignore[arg-type]
                "retry",
                stream=True,
                previous_invocation_id=None,
                completion=retry,
            )

        assert existing in server._stream_completions[id(event_stream)]
        assert retry not in server._stream_completions[id(event_stream)]

        server._mark_replay_closed(event_stream)
        assert existing.replay_closed is True
        assert retry.replay_closed is False
    finally:
        server._discard_stream_completion(event_stream, existing)
        await streams.delete(invocation_id)


async def test_stale_writer_not_found_does_not_mark_replacement_replay_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from azure.ai.agentserver.core.streaming import EventStreamNotFoundError

    from langchain_azure_ai.agents.hosting._invoke_host import _TaskCompletionSignal

    monkeypatch.setattr(
        "langchain_azure_ai.agents.hosting._invoke_host._PRODUCER_EXIT_DRAIN_SECONDS",
        0.02,
    )
    server = InvocationsHostServer(
        make_checkpointed_echo_graph(),
        options=ResponsesServerOptions(steerable_conversations=True),
    )
    invocation_id = f"stale-replace-{uuid.uuid4()}"
    old_stream = await streams.get_or_create(invocation_id)
    old_completion = _TaskCompletionSignal()
    server._stream_completions.setdefault(id(old_stream), set()).add(old_completion)

    replacement_stream: EventStream | None = None
    replacement_completion = _TaskCompletionSignal()
    assert server._invocation_state_store is not None
    original_store_set = server._invocation_state_store.set
    replaced = False

    async def _replace_during_persist(envelope: dict[str, Any]) -> None:
        nonlocal replacement_stream, replaced
        await original_store_set(envelope)
        if not replaced:
            replaced = True
            await streams.delete(invocation_id)
            replacement_stream = await streams.get_or_create(invocation_id)
            server._stream_completions.setdefault(id(replacement_stream), set()).add(
                replacement_completion
            )

    monkeypatch.setattr(server._invocation_state_store, "set", _replace_during_persist)

    try:
        with pytest.raises(EventStreamNotFoundError):
            await server._emit_invocation_status(
                old_stream,
                invocation_id=invocation_id,
                session_id="stale-session",
                status="completed",
                response="stale",
                close=True,
            )
        assert replacement_stream is not None
        assert old_completion.replay_closed is True
        assert replacement_completion.replay_closed is False

        original_emit = replacement_stream.emit

        async def _fail_close_emit(event: Any, *, close: bool = False) -> None:
            if close:
                raise OSError("No space left on device")
            await original_emit(event, close=False)

        async def _fail_close() -> None:
            raise OSError("No space left on device")

        monkeypatch.setattr(replacement_stream, "emit", _fail_close_emit)
        monkeypatch.setattr(replacement_stream, "close", _fail_close)

        await replacement_stream.emit(
            {
                "id": invocation_id,
                "status": "in_progress",
                "agent_session_id": "stale-session",
                "token": "fresh ",
                "sequence_number": 0,
            }
        )
        with pytest.raises(OSError, match="No space left on device"):
            await server._emit_invocation_status(
                replacement_stream,
                invocation_id=invocation_id,
                session_id="stale-session",
                status="failed",
                error={"code": "internal_error", "message": "Internal server error."},
                close=True,
            )
        await server._close_event_stream_quietly(replacement_stream, invocation_id)
        assert replacement_completion.replay_closed is False

        replacement_completion.done.set()
        sse_chunks = await asyncio.wait_for(
            _collect_chunks(
                server._stream_task_events(
                    replacement_stream,
                    producer_completion=replacement_completion,
                )
            ),
            timeout=5,
        )
        assert _parse_invocation_sse(b"".join(sse_chunks).decode("utf-8")) == [
            ("", {"token": "fresh "}),
            ("error", {"code": "internal_error", "message": "Internal server error."}),
        ]
    finally:
        server._discard_stream_completion(old_stream, old_completion)
        if replacement_stream is not None:
            server._discard_stream_completion(
                replacement_stream, replacement_completion
            )
        await streams.delete(invocation_id)
