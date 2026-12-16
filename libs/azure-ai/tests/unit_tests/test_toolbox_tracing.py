"""Unit tests for the OpenTelemetry loading spans of AzureAIProjectToolbox."""

from __future__ import annotations

import sys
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
        consent_error = RuntimeError(f"Authorize at {_CONSENT_URL}")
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

        async def fake_fetch(*args: Any) -> dict[str, str]:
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
