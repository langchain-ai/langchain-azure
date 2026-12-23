"""Unit tests for the OpenTelemetry loading spans of AzureAIProjectToolbox."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from langchain_core.documents.base import Blob
from langchain_core.tools import tool

from langchain_azure_ai.tools._toolbox import AzureAIProjectToolbox
from tests.unit_tests.test_toolbox import (
    _FakeClient,
    _install_fake_deepagents_module,
    _install_fake_resources_module,
)

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace as otel_trace  # noqa: E402
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore::langchain_azure_ai._api.base.ExperimentalWarning"
)

_CONSENT_URL = "https://consent.azure-apim.net/login?code=secret-consent-code"


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[TracerProvider]:
    tracer_provider = TracerProvider()
    monkeypatch.setattr(otel_trace, "get_tracer", tracer_provider.get_tracer)
    yield tracer_provider
    tracer_provider.shutdown()


@pytest.fixture
def exporter(provider: TracerProvider) -> InMemorySpanExporter:
    span_exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return span_exporter


def _toolbox(**kwargs: Any) -> AzureAIProjectToolbox:
    return AzureAIProjectToolbox(
        project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
        toolbox_name="tb",
        credential="token",
        **kwargs,
    )


def _toolbox_spans(exporter: InMemorySpanExporter) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.name.startswith("toolbox.")]


def _only_span(exporter: InMemorySpanExporter, name: str) -> ReadableSpan:
    spans = _toolbox_spans(exporter)
    assert [s.name for s in spans] == [name]
    return spans[0]


@tool
def _echo(text: str) -> str:
    """Echo text."""
    return text


@tool
def _upper(text: str) -> str:
    """Upper-case text."""
    return text.upper()


class _ToolsClient:
    def __init__(self, result: Any) -> None:
        self._result = result

    async def get_tools(self) -> list[Any]:
        if isinstance(self._result, BaseException):
            raise self._result
        return list(self._result)


def _skill_blobs(uris: list[str]) -> list[Blob]:
    return [
        Blob.from_data(
            data=f"# {uri}", mime_type="text/markdown", metadata={"uri": uri}
        )
        for uri in uris
    ]


class TestToolsSpans:
    @pytest.mark.parametrize("method", ["get_tools", "aget_tools"])
    async def test_get_tools_records_count_and_success(
        self,
        method: str,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox(toolbox_version="3")
        monkeypatch.setattr(
            toolbox, "_build_mcp_client", lambda: _ToolsClient([_echo, _upper])
        )

        tools = await getattr(toolbox, method)()

        assert len(tools) == 2
        # aget_tools is an alias: still exactly one span.
        span = _only_span(exporter, "toolbox.get_tools")
        assert span.kind == SpanKind.INTERNAL
        assert span.status.status_code == StatusCode.UNSET
        assert span.end_time is not None and span.start_time is not None
        assert dict(span.attributes or {}) == {
            "azure.ai.toolbox.operation": "get_tools",
            "azure.ai.toolbox.name": "tb",
            "azure.ai.toolbox.version": "3",
            "azure.ai.toolbox.item_count": 2,
            "azure.ai.toolbox.outcome": "success",
        }

    async def test_consent_fallback_is_not_reported_as_a_load(
        self,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()
        consent_error = RuntimeError("Consent required")
        consent_error.error = SimpleNamespace(  # type: ignore[attr-defined]
            code=-32006, message=_CONSENT_URL
        )
        monkeypatch.setattr(
            toolbox, "_build_mcp_client", lambda: _ToolsClient(consent_error)
        )

        tools = await toolbox.get_tools()

        assert [t.name for t in tools] == ["oauth_consent_required"]
        span = _only_span(exporter, "toolbox.get_tools")
        attributes = dict(span.attributes or {})
        assert attributes["azure.ai.toolbox.outcome"] == "consent_required"
        assert attributes["azure.ai.toolbox.consent_required"] is True
        assert "azure.ai.toolbox.item_count" not in attributes
        assert "consent.azure-apim.net" not in str(attributes)
        assert not span.events

    async def test_failure_records_error_type_without_message(
        self,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()
        monkeypatch.setattr(
            toolbox,
            "_build_mcp_client",
            lambda: _ToolsClient(ConnectionError("Bearer secret-token rejected")),
        )

        with pytest.raises(ConnectionError, match="secret-token"):
            await toolbox.get_tools()

        span = _only_span(exporter, "toolbox.get_tools")
        assert span.status.status_code == StatusCode.ERROR
        assert span.status.description == "ConnectionError"
        attributes = dict(span.attributes or {})
        assert attributes["azure.ai.toolbox.outcome"] == "error"
        assert attributes["error.type"] == "ConnectionError"
        assert "azure.ai.toolbox.item_count" not in attributes
        assert "secret-token" not in str(attributes)
        assert not span.events

    async def test_get_tools_requiring_approval_records_count(
        self,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()

        async def fake_fetch(*args: Any, **kwargs: Any) -> dict[str, str]:
            return {"a": "always", "b": "never", "c": "always"}

        monkeypatch.setattr(
            "langchain_azure_ai.tools._toolbox._fetch_require_approval_tools",
            fake_fetch,
        )
        monkeypatch.setattr(toolbox, "_build_auth_and_headers", lambda: (None, {}))

        assert await toolbox.get_tools_requiring_approval() == ["a", "c"]

        span = _only_span(exporter, "toolbox.get_tools_requiring_approval")
        attributes = dict(span.attributes or {})
        assert attributes["azure.ai.toolbox.item_count"] == 2
        assert attributes["azure.ai.toolbox.outcome"] == "success"


class TestResourceAndSkillSpans:
    async def test_aget_resources_records_scheme_and_count(
        self,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()
        uris = ["skill://alpha", "skill://beta", "file://notes.txt"]
        monkeypatch.setattr(toolbox, "_build_mcp_client", lambda: _FakeClient(uris, {}))

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            return _skill_blobs(uris)

        _install_fake_resources_module(monkeypatch, fake_load)

        blobs = await toolbox.aget_resources(scheme="skills")

        assert len(blobs) == 2
        span = _only_span(exporter, "toolbox.get_resources")
        attributes = dict(span.attributes or {})
        assert attributes["azure.ai.toolbox.resource_scheme"] == "skill"
        assert attributes["azure.ai.toolbox.item_count"] == 2
        assert attributes["azure.ai.toolbox.outcome"] == "success"
        # Resource contents and URIs are not recorded.
        assert "alpha" not in str(attributes)

    async def test_aget_skills_nests_the_resource_load(
        self,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()
        uris = ["skill://alpha/SKILL.md", "skill://index.json", "skill://beta/SKILL.md"]
        monkeypatch.setattr(toolbox, "_build_mcp_client", lambda: _FakeClient(uris, {}))

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            return _skill_blobs(uris)

        _install_fake_resources_module(monkeypatch, fake_load)
        _install_fake_deepagents_module(monkeypatch)

        skill_files = await toolbox.aget_skills()

        assert len(skill_files) == 2
        spans = {s.name: s for s in _toolbox_spans(exporter)}
        assert sorted(spans) == ["toolbox.get_resources", "toolbox.get_skills"]
        skills_span = spans["toolbox.get_skills"]
        resources_span = spans["toolbox.get_resources"]
        assert resources_span.parent is not None
        assert resources_span.parent.span_id == skills_span.context.span_id
        assert (skills_span.attributes or {})["azure.ai.toolbox.item_count"] == 2
        assert (resources_span.attributes or {})["azure.ai.toolbox.item_count"] == 3

    async def test_invalid_skills_base_path_is_an_error_span(
        self, exporter: InMemorySpanExporter
    ) -> None:
        with pytest.raises(ValueError):
            await _toolbox().aget_skills(base_path="skills")

        span = _only_span(exporter, "toolbox.get_skills")
        assert span.status.status_code == StatusCode.ERROR
        assert (span.attributes or {})["error.type"] == "ValueError"


class TestSyncWrappers:
    async def test_sync_wrapper_in_running_loop_keeps_the_caller_trace(
        self,
        provider: TracerProvider,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()
        uris = ["skill://alpha/SKILL.md"]
        monkeypatch.setattr(toolbox, "_build_mcp_client", lambda: _FakeClient(uris, {}))

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            return _skill_blobs(uris)

        _install_fake_resources_module(monkeypatch, fake_load)
        _install_fake_deepagents_module(monkeypatch)

        # Called from inside a running loop, so the work runs on a worker thread.
        with provider.get_tracer("test").start_as_current_span("caller") as caller:
            skill_files = toolbox.get_skills()

        assert list(skill_files) == ["/skills/alpha/SKILL.md"]
        spans = {s.name: s for s in _toolbox_spans(exporter)}
        # get_skills is a sync alias of aget_skills: no duplicate span.
        assert sorted(spans) == ["toolbox.get_resources", "toolbox.get_skills"]
        skills_span = spans["toolbox.get_skills"]
        assert skills_span.parent is not None
        assert skills_span.parent.span_id == caller.get_span_context().span_id
        assert skills_span.context.trace_id == caller.get_span_context().trace_id


async def test_loading_works_without_opentelemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    toolbox = _toolbox()
    monkeypatch.setattr(toolbox, "_build_mcp_client", lambda: _ToolsClient([_echo]))

    tools = await toolbox.get_tools()

    assert [t.name for t in tools] == ["_echo"]


class TestReviewFeedback:
    @pytest.mark.parametrize(
        "scheme",
        [
            "skill://sample/private-path?tag=synthetic-value",
            "skill://sample",
            "https://example.test/x",
            "1skill",
            "sk ill",
            "",
        ],
    )
    async def test_resource_scheme_is_omitted_unless_it_is_a_uri_scheme(
        self,
        scheme: str,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()
        uris = ["skill://alpha", "file://notes.txt"]
        monkeypatch.setattr(toolbox, "_build_mcp_client", lambda: _FakeClient(uris, {}))

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            return _skill_blobs(uris)

        _install_fake_resources_module(monkeypatch, fake_load)

        await toolbox.aget_resources(scheme=scheme)

        span = _only_span(exporter, "toolbox.get_resources")
        attributes = dict(span.attributes or {})
        assert "azure.ai.toolbox.resource_scheme" not in attributes
        assert "private-path" not in str(attributes)
        assert "synthetic-value" not in str(attributes)

    @pytest.mark.parametrize(
        ("scheme", "expected"),
        [("skill", "skill"), ("Skills", "skill"), ("x-custom.v1+a", "x-custom.v1+a")],
    )
    async def test_valid_resource_scheme_is_still_recorded(
        self,
        scheme: str,
        expected: str,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = _toolbox()
        monkeypatch.setattr(
            toolbox, "_build_mcp_client", lambda: _FakeClient(["skill://alpha"], {})
        )

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            return _skill_blobs(uris)

        _install_fake_resources_module(monkeypatch, fake_load)

        await toolbox.aget_resources(scheme=scheme)

        span = _only_span(exporter, "toolbox.get_resources")
        assert (span.attributes or {})["azure.ai.toolbox.resource_scheme"] == expected

    async def test_jsonrpc_error_is_an_error_outcome_and_returns_empty_list(
        self,
        exporter: InMemorySpanExporter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import httpx

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "error": {"code": -32601, "message": "secret-detail"},
                },
            )

        real_client = httpx.AsyncClient

        def client_with_mock_transport(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client_with_mock_transport)
        toolbox = _toolbox()

        assert await toolbox.get_tools_requiring_approval() == []

        span = _only_span(exporter, "toolbox.get_tools_requiring_approval")
        attributes = dict(span.attributes or {})
        assert attributes["azure.ai.toolbox.outcome"] == "error"
        assert attributes["error.type"] == "JSONRPCError"
        assert span.status.status_code == StatusCode.ERROR
        assert "azure.ai.toolbox.item_count" not in attributes
        assert "secret-detail" not in str(attributes)
        assert not span.events

    async def test_sync_get_resources_in_running_loop_forwards_foundry_call_id(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pytest.importorskip("azure.ai.agentserver.core")
        pytest.importorskip("langchain_mcp_adapters")
        import json

        import httpx
        import langchain_mcp_adapters.sessions as sessions
        from azure.ai.agentserver.core import (
            FoundryAgentRequestContext,
            reset_request_context,
            set_request_context,
        )

        # Fake toolbox MCP endpoint: record the Foundry call ID on each request.
        seen: list[tuple[str, str | None]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            try:
                body = json.loads(request.content or b"{}")
            except ValueError:
                body = {}
            if not isinstance(body, dict) or "id" not in body:
                return httpx.Response(202)
            method = body.get("method", "")
            seen.append((method, request.headers.get("x-agent-foundry-call-id")))
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": body["params"]["protocolVersion"],
                    "capabilities": {"resources": {}, "tools": {}},
                    "serverInfo": {"name": "fake-toolbox", "version": "1"},
                }
            elif method == "resources/list":
                result = {"resources": [{"uri": "skill://alpha", "name": "alpha"}]}
            elif method == "resources/read":
                result = {
                    "contents": [
                        {
                            "uri": body["params"]["uri"],
                            "mimeType": "text/plain",
                            "text": "hi",
                        }
                    ]
                }
            else:
                result = {}
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": body["id"], "result": result},
                headers={"content-type": "application/json"},
            )

        create_client = sessions.create_mcp_http_client

        def create_mock_client(
            headers: Any = None, timeout: Any = None, auth: Any = None
        ) -> httpx.AsyncClient:
            client = create_client(headers=headers, timeout=timeout, auth=auth)
            client._transport = httpx.MockTransport(handler)
            return client

        monkeypatch.setattr(sessions, "create_mcp_http_client", create_mock_client)
        toolbox = _toolbox()

        token = set_request_context(FoundryAgentRequestContext(call_id="call-123"))
        try:
            # Inside a running loop, the sync wrapper runs on a worker thread.
            # It copies the caller's context, so it forwards the call ID like
            # the async method does.
            assert len(toolbox.get_resources()) == 1
            sync_seen = list(seen)
            seen.clear()
            assert len(await toolbox.aget_resources()) == 1
            async_seen = list(seen)
        finally:
            reset_request_context(token)

        assert "resources/list" in [m for m, _ in sync_seen]
        assert {call_id for _, call_id in sync_seen} == {"call-123"}
        assert {call_id for _, call_id in async_seen} == {"call-123"}
