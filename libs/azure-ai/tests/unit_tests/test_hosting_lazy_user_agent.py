"""Fresh-process checks for lazy model imports and outgoing User-Agent headers."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _run_fresh_process(source: str, *args: str) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKAGE_ROOT)
    env.pop("LANGCHAIN_AZURE_AI_USER_AGENT_DISABLED", None)
    for key in (
        "APPLICATIONINSIGHTS_CONNECTION_STRING",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
    ):
        env.pop(key, None)
    env["OTEL_SDK_DISABLED"] = "true"
    env["APPLICATIONINSIGHTS_STATSBEAT_DISABLED_ALL"] = "true"
    env["MICROSOFT_OTEL_SDKSTATS_DISABLED"] = "true"
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source), *args],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=PACKAGE_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("host_name", ["ResponsesHostServer", "InvocationsHostServer"])
def test_public_host_import_does_not_load_model_sdks(host_name: str) -> None:
    _run_fresh_process(
        """
        import sys
        import langchain_azure_ai.agents.hosting as hosting

        assert getattr(hosting, sys.argv[1])
        assert "openai" not in sys.modules
        assert "anthropic" not in sys.modules
        """,
        host_name,
    )


@pytest.mark.parametrize("protocol", ["responses", "invocations"])
def test_config_driven_echo_startup_does_not_load_model_sdks(
    protocol: str, tmp_path: Path
) -> None:
    (tmp_path / "langgraph.json").write_text(
        '{"graphs": {"agent": "./main.py:graph"}}', encoding="utf-8"
    )
    (tmp_path / "main.py").write_text(
        textwrap.dedent(
            """
            from typing import Annotated
            from typing_extensions import TypedDict
            from langchain_core.messages import AIMessage, BaseMessage
            from langgraph.graph import END, START, StateGraph
            from langgraph.graph.message import add_messages

            class State(TypedDict):
                messages: Annotated[list[BaseMessage], add_messages]

            def echo(state):
                return {"messages": [AIMessage(content=state["messages"][-1].content)]}

            builder = StateGraph(State)
            builder.add_node("echo", echo)
            builder.add_edge(START, "echo")
            builder.add_edge("echo", END)
            graph = builder.compile()
            """
        ),
        encoding="utf-8",
    )
    _run_fresh_process(
        """
        import asyncio
        import os
        from pathlib import Path
        import runpy
        import sys
        from unittest.mock import patch

        protocol, directory = sys.argv[1:]
        os.environ["AGENTSERVER_STATE_ROOT"] = str(Path(directory) / "state")
        os.chdir(directory)
        from azure.ai.agentserver.core import AgentServerHost

        # Keep CLI config loading, graph loading and host construction; skip listening.
        argv = ["run", "--protocol", protocol, "--host", "127.0.0.1", "--port", "18088"]
        with (
            patch.object(AgentServerHost, "run", autospec=True) as serve,
            patch.object(sys, "argv", argv),
        ):
            runpy.run_module(
                "langchain_azure_ai.agents.hosting.run", run_name="__main__"
            )
        serve.assert_called_once()
        assert "openai" not in sys.modules
        assert "anthropic" not in sys.modules
        if protocol == "invocations":
            assert "azure.ai.agentserver.responses" not in sys.modules

        from langchain_core.messages import HumanMessage
        from main import graph
        from langchain_azure_ai.agents.hosting._converters._text import text_deltas

        result = asyncio.run(
            graph.ainvoke({"messages": [HumanMessage(content="hello")]})
        )
        deltas = list(text_deltas(result["messages"][-1].content))
        assert len(deltas) == 1 and deltas[0].text == "hello"
        assert deltas[0].annotations == []
        assert "openai" not in sys.modules
        assert "anthropic" not in sys.modules
        """,
        protocol,
        str(tmp_path),
    )


def test_annotation_validation_loads_and_reuses_adapter_on_demand() -> None:
    _run_fresh_process(
        """
        from copy import deepcopy
        import sys

        from langchain_azure_ai.agents.hosting._converters import _text

        assert "openai" not in sys.modules
        assert list(_text.text_deltas("hello"))[0].annotations == []
        assert _text._response_annotation("not an object") is None
        assert "openai" not in sys.modules

        citation = {
            "type": "file_citation", "file_id": "file-test",
            "filename": "test.txt", "file_index": 0,
        }
        original = deepcopy(citation)
        expected = {k: v for k, v in citation.items() if k != "file_index"}
        expected["index"] = 0
        assert _text._response_annotation(citation) == expected
        assert citation == original
        assert "openai" in sys.modules
        assert "anthropic" not in sys.modules

        from unittest.mock import patch
        # Reusing the validator must not rebuild its Pydantic schema.
        with patch.object(_text, "TypeAdapter", side_effect=AssertionError("rebuilt")):
            assert _text._response_annotation(citation) == expected
            assert _text._response_annotation({**citation, "file_index": "0"}) is None
            assert _text._response_annotation({"type": "unsupported"}) is None
        """
    )


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("import_order", ["hosting_first", "sdk_first"])
def test_user_agent_installed_for_either_import_order(
    provider: str, import_order: str
) -> None:
    _run_fresh_process(
        """
        import importlib
        import sys

        provider, order = sys.argv[1:]
        if order == "sdk_first":
            sdk = importlib.import_module(provider)

        import langchain_azure_ai.agents.hosting as hosting
        if order == "hosting_first":
            assert "openai" not in sys.modules
            assert "anthropic" not in sys.modules
            sdk = importlib.import_module(provider)
        other = "anthropic" if provider == "openai" else "openai"
        assert other not in sys.modules

        cls = sdk.OpenAI if provider == "openai" else sdk.Anthropic
        with cls(api_key="test-key") as client:
            ua = client.default_headers["User-Agent"]
            assert ua.count(hosting.HOSTING_USER_AGENT) == 1
        """,
        provider,
        import_order,
    )


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_langchain_client_created_later_sends_dynamic_user_agent(
    provider: str, mode: str
) -> None:
    _run_fresh_process(
        """
        import asyncio
        import sys
        from unittest.mock import patch

        import langchain_azure_ai.agents.hosting as hosting

        assert "openai" not in sys.modules
        assert "anthropic" not in sys.modules

        import httpx
        from langchain_azure_ai._user_agent import BASE_USER_AGENT

        provider, mode = sys.argv[1:]
        http = httpx
        if provider == "anthropic":
            from anthropic import DefaultHttpxClient

            if not issubclass(DefaultHttpxClient, httpx.Client):
                import httpx2

                http = httpx2
        sent_headers = []

        def respond(request):
            sent_headers.append(dict(request.headers))
            if provider == "openai":
                body = {
                    "id": "test", "object": "chat.completion", "created": 0,
                    "model": "test", "choices": [{"index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
                    },
                }
            else:
                body = {
                    "id": "test", "type": "message", "role": "assistant",
                    "model": "test", "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn", "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            return http.Response(200, json=body, request=request)

        sync_http = http.Client(transport=http.MockTransport(respond))
        async_http = http.AsyncClient(transport=http.MockTransport(respond))
        options = dict(
            model="test", api_key="test-key",
            default_headers={"User-Agent": "test-app/1.0", "X-Test": "preserved"},
        )

        if provider == "openai":
            from langchain_openai import ChatOpenAI
            model = ChatOpenAI(**options, http_client=sync_http,
                               http_async_client=async_http, use_responses_api=False)
            assert "anthropic" not in sys.modules
        else:
            from langchain_anthropic import ChatAnthropic
            model = ChatAnthropic(**options)
            # Replace transports only; LangChain constructs the actual SDK clients.
            with patch("langchain_anthropic.chat_models._get_default_httpx_client",
                       return_value=sync_http):
                assert model._client
            with patch(
                "langchain_anthropic.chat_models._get_default_async_httpx_client",
                return_value=async_http,
            ):
                assert model._async_client
            assert "openai" not in sys.modules

        async def invoke():
            if mode == "async":
                return await model.ainvoke("hello")
            return model.invoke("hello")

        async def check_requests():
            try:
                assert (await invoke()).content == "ok"
                with hosting._hosting_feature_scope(hosting.HostingFeature.RESPONSES):
                    hosting._add_request_hosting_features(hosting.HostingFeature.HITL)
                    assert (await invoke()).content == "ok"
                assert len(sent_headers) == 2
                for headers, mask in zip(sent_headers, ("0", "5")):
                    ua = headers["user-agent"]
                    assert ua.count(hosting.HOSTING_USER_AGENT) == 1, ua
                    assert BASE_USER_AGENT in ua, ua
                    assert "(features=" + mask + ")" in ua, ua
                    assert ua.endswith("test-app/1.0"), ua
                    assert headers["x-test"] == "preserved"
            finally:
                sync_http.close()
                await async_http.aclose()

        asyncio.run(check_requests())
        """,
        provider,
        mode,
    )


def test_default_invocations_host_defers_responses_sdk() -> None:
    _run_fresh_process(
        """
        import sys
        from typing import Optional, get_type_hints

        from langchain_core.messages import AIMessage
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, MessagesState, StateGraph
        from langgraph.types import interrupt
        from starlette.testclient import TestClient

        from langchain_azure_ai.agents.hosting import InvocationsHostServer

        assert "azure.ai.agentserver.responses" not in sys.modules

        def agent(state: MessagesState):
            answer = interrupt("Continue?")
            return {"messages": [AIMessage(content=f"Resumed: {answer}")]}

        builder = StateGraph(MessagesState)
        builder.add_node("agent", agent)
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)
        graph = builder.compile(checkpointer=InMemorySaver())

        with TestClient(InvocationsHostServer(graph).app) as client:
            path = "/invocations?agent_session_id=approval"
            pending = client.post(path, json={"message": "hello"})
            assert pending.status_code == 200, pending.text
            call = pending.json()["output"][0]
            assert call["type"] == "function_call"
            resumed = client.post(
                path,
                json={
                    "stream": True,
                    "message": [
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": "yes",
                        }
                    ],
                },
            )
            assert resumed.status_code == 200, resumed.text
            assert "Resumed: yes" in resumed.text
            assert "event: done" in resumed.text
            background = client.post(
                "/invocations",
                json={"message": "hello", "background": True},
            )
            assert background.status_code == 400, background.text

        assert "azure.ai.agentserver.responses" not in sys.modules

        hints = get_type_hints(InvocationsHostServer.__init__)
        from azure.ai.agentserver.responses import ResponsesServerOptions
        from langchain_azure_ai.agents.hosting import run

        assert hints["options"] == Optional[ResponsesServerOptions]
        assert run.ResponsesServerOptions is ResponsesServerOptions
        """,
    )
