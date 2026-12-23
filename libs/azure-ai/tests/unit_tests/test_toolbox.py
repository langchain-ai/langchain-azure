"""Unit tests for AzureAIProjectToolbox."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
import traceback
from contextvars import ContextVar
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from langchain_azure_ai.tools._toolbox import (
    _DEFAULT_FEATURES,
    _FEATURES_HEADER,
    AzureAIProjectToolbox,
    _fetch_require_approval_tools,
    _normalize_scheme,
    _resource_name_from_uri,
    _run_async,
    _ToolboxToolErrorWrapper,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::langchain_azure_ai._api.base.ExperimentalWarning"
)


class TestAzureAIProjectToolboxEndpoint:
    def test_omitted_version_uses_default_endpoint(self) -> None:
        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://example.test/api/projects/p", toolbox_name="tb"
        )

        assert toolbox.toolbox_endpoint == (
            "https://example.test/api/projects/p/toolboxes/tb/mcp?api-version=v1"
        )

    @pytest.mark.parametrize(
        ("toolbox_version", "toolbox_path"),
        [
            (None, "tb"),
            ("1", "tb/versions/1"),
            ("foo", "tb/versions/foo"),
            ("1/2?x#y", "tb/versions/1%2F2%3Fx%23y"),
        ],
    )
    def test_toolbox_version_is_separate_from_api_version(
        self, toolbox_version: str | None, toolbox_path: str
    ) -> None:
        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://example.test/api/projects/p/",
            toolbox_name="tb",
            toolbox_version=toolbox_version,
            api_version="custom-api",
        )

        assert toolbox.toolbox_endpoint == (
            f"https://example.test/api/projects/p/toolboxes/{toolbox_path}"
            "/mcp?api-version=custom-api"
        )

    @pytest.mark.parametrize("toolbox_version", ["", ".", ".."])
    def test_invalid_version_is_rejected(self, toolbox_version: str) -> None:
        with pytest.raises(ValidationError, match="toolbox_version"):
            AzureAIProjectToolbox(
                project_endpoint="https://example.test/api/projects/p",
                toolbox_name="tb",
                toolbox_version=toolbox_version,
            )


class TestFetchRequireApprovalTools:
    async def test_filters_tools_with_require_approval(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        observed: dict[str, Any] = {}

        class FakeResponse:
            def __init__(self, payload: dict[str, Any]) -> None:
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return self._payload

        class FakeAsyncClient:
            def __init__(
                self,
                *,
                auth: Any,
                headers: dict[str, str],
                timeout: float,
            ) -> None:
                observed["auth"] = auth
                observed["headers"] = headers
                observed["timeout"] = timeout

            async def __aenter__(self) -> "FakeAsyncClient":
                return self

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                return None

            async def post(self, endpoint: str, json: dict[str, Any]) -> FakeResponse:
                observed["endpoint"] = endpoint
                observed["payload"] = json
                return FakeResponse(
                    {
                        "result": {
                            "tools": [
                                {
                                    "name": "send_email",
                                    "_meta": {
                                        "tool_configuration": {
                                            "require_approval": "always"
                                        }
                                    },
                                },
                                {
                                    "name": "read_calendar",
                                    "_meta": {
                                        "tool_configuration": {
                                            "require_approval": "never"
                                        }
                                    },
                                },
                                {
                                    "name": "echo",
                                },
                            ]
                        }
                    }
                )

        fake_httpx = ModuleType("httpx")
        fake_httpx.AsyncClient = FakeAsyncClient  # type: ignore[attr-defined]
        monkeypatch.setitem(__import__("sys").modules, "httpx", fake_httpx)

        result = await _fetch_require_approval_tools(
            endpoint="https://example.test/mcp",
            auth="AUTH",
            extra_headers={"X-Test": "1"},
        )

        assert result == {"send_email": "always", "read_calendar": "never"}
        assert observed["endpoint"] == "https://example.test/mcp"
        assert observed["payload"] == {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {},
        }
        assert observed["auth"] == "AUTH"
        assert observed["headers"] == {"X-Test": "1"}
        assert observed["timeout"] == 30.0


class TestAzureAIProjectToolboxApproval:
    async def test_get_tools_requiring_approval_returns_always_only(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="token",
        )

        monkeypatch.setattr(
            toolbox,
            "_build_auth_and_headers",
            lambda: ("AUTH", {"X-Test": "1"}),
        )

        async def fake_fetch(
            endpoint: str,
            auth: Any,
            extra_headers: dict[str, str],
            **kwargs: Any,
        ) -> dict[str, str]:
            assert endpoint == toolbox.toolbox_endpoint
            assert auth == "AUTH"
            assert extra_headers == {"X-Test": "1"}
            return {
                "send_email": "always",
                "list_files": "never",
                "delete_item": "always",
            }

        monkeypatch.setattr(
            "langchain_azure_ai.tools._toolbox._fetch_require_approval_tools",
            fake_fetch,
        )

        names = await toolbox.get_tools_requiring_approval()

        assert names == ["send_email", "delete_item"]

    async def test_get_tools_requiring_approval_requires_project_endpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("AZURE_AI_PROJECT_ENDPOINT", raising=False)
        monkeypatch.delenv("FOUNDRY_PROJECT_ENDPOINT", raising=False)
        toolbox = AzureAIProjectToolbox(project_endpoint="", toolbox_name="tb")

        with pytest.raises(ValueError, match="project_endpoint is required"):
            await toolbox.get_tools_requiring_approval()


class TestAzureAIProjectToolboxTools:
    @pytest.mark.parametrize(
        ("domain", "message_format"),
        [
            (
                "azure-apim.net",
                'tools/list failed: {{"errors":['
                '{{"error":{{"code":"OTHER","message":"https://example.test"}}}},'
                '{{"error":{{"code":"CONSENT_REQUIRED","message":"{url}"}}}}]}}'
                " (gateway diagnostic)",
            ),
            ("azure-apihub.net", "Consent required ({url})."),
            ("azure-apihub.net", "Consent required '{url}'."),
            ("azure-apihub.net", "Consent required {{connection}}. Open {url}"),
            ("azure-apihub.net", "Consent required ('{url}')."),
        ],
    )
    async def test_loading_finds_consent_in_nested_error(
        self, domain: str, message_format: str
    ) -> None:
        url = f"https://logic-region.consent.{domain}/login?state=O'Reilly(opaque)&code=abc"
        consent = RuntimeError("Consent required")
        consent.error = SimpleNamespace(  # type: ignore[attr-defined]
            code=-32006,
            message=message_format.format(url=url),
        )
        error = ExceptionGroup(
            "outer", [RuntimeError("unrelated"), ExceptionGroup("inner", [consent])]
        )
        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://example.test/api/projects/p", toolbox_name="tb"
        )
        client = SimpleNamespace(get_tools=AsyncMock(side_effect=error))

        tools = await toolbox._fetch_tools(client)

        assert [tool.name for tool in tools] == ["oauth_consent_required"]
        result = await tools[0].ainvoke({"query": "authorize"})
        assert result.splitlines()[-1].strip() == url

    async def test_get_tools_preserves_all_distinct_valid_consent_urls(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        first_url = "https://first.consent.azure-apim.net/login?code=first"
        second_url = "https://second.consent.azure-apihub.net/login?code=second"
        errors = [
            ("OTHER", "https://example.test/unrelated"),
            ("CONSENT_REQUIRED", first_url),
            ("CONSENT_REQUIRED", "https://example.test/invalid"),
            ("CONSENT_REQUIRED", second_url),
            ("CONSENT_REQUIRED", first_url),
        ]
        message = json.dumps(
            {
                "errors": [
                    {"error": {"code": code, "message": url}} for code, url in errors
                ]
            }
        )
        consent = RuntimeError("Consent required")
        consent.error = SimpleNamespace(  # type: ignore[attr-defined]
            code=-32006, message=message
        )
        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://example.test/api/projects/p", toolbox_name="tb"
        )
        client = SimpleNamespace(
            get_tools=AsyncMock(
                side_effect=ExceptionGroup("tools/list failed", [consent])
            )
        )
        monkeypatch.setattr(toolbox, "_build_mcp_client", lambda: client)

        tools = await toolbox.get_tools()

        assert [tool.name for tool in tools] == ["oauth_consent_required"]
        result = await tools[0].ainvoke({"query": "authorize"})
        assert [line.strip() for line in result.splitlines()[2:]] == [
            first_url,
            second_url,
        ]
        warning = next(
            record.getMessage()
            for record in caplog.records
            if record.name == "langchain_azure_ai.tools._toolbox"
        )
        assert [line.strip() for line in warning.splitlines()[2:]] == [
            first_url,
            second_url,
        ]

    @pytest.mark.parametrize("code", [None, -32007])
    async def test_loading_does_not_infer_consent_from_url(
        self, code: int | None
    ) -> None:
        url = "https://logic-region.consent.azure-apim.net/login?data=test"
        error = RuntimeError(url)
        if code is not None:
            error.error = SimpleNamespace(code=code)  # type: ignore[attr-defined]
        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://example.test/api/projects/p", toolbox_name="tb"
        )
        client = SimpleNamespace(get_tools=AsyncMock(side_effect=error))

        with pytest.raises(RuntimeError) as raised:
            await toolbox._fetch_tools(client)

        assert raised.value is error

    @pytest.mark.parametrize(
        "message",
        [
            "http://consent.azure-apim.net/login",
            "http://example.test/login?redirect_uri=https://consent.azure-apim.net/",
            "HTTP://example.test/login?redirect_uri=https://consent.azure-apim.net/",
            '{"errors":[{"error":{"code":"OTHER",'
            '"message":"https://consent.azure-apim.net/"}}]}',
            "https://user@consent.azure-apim.net/login",
            "https://consent.azure-apim.net:invalid/login",
            "https://consent.azure-apim.net:65536/login",
            "https://example.test/login",
            "https://consent.azure-apim.net.example.test/login",
            "https://notconsent.azure-apihub.net/login",
        ],
    )
    async def test_loading_rejects_invalid_consent_url(
        self, message: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        error = RuntimeError(message)
        error.error = SimpleNamespace(  # type: ignore[attr-defined]
            code=-32006, message=message
        )
        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://example.test/api/projects/p", toolbox_name="tb"
        )
        client = SimpleNamespace(get_tools=AsyncMock(side_effect=error))

        with pytest.raises(
            RuntimeError, match="did not provide a trusted consent URL"
        ) as raised:
            await toolbox._fetch_tools(client)

        assert "http" not in "".join(traceback.format_exception(raised.value))
        assert "http" not in caplog.text

    @pytest.mark.parametrize("message_format", ["{url}", "Consent required ('{url}')."])
    async def test_nested_consent_survives_tool_execution(
        self, message_format: str
    ) -> None:
        from langchain_core.tools import StructuredTool

        url = (
            "https://logic-region.consent.azure-apihub.net/login?state=O'Reilly(opaque)"
        )
        consent = RuntimeError("Consent required")
        consent.error = SimpleNamespace(  # type: ignore[attr-defined]
            code=-32006,
            message=(
                "https://example.test/first "
                + message_format.format(url=url)
                + " https://consent.azure-apim.net/last"
            ),
        )

        def fail() -> str:
            raise ExceptionGroup("tool call failed", [consent])

        async def afail() -> str:
            return fail()

        tool = StructuredTool.from_function(
            func=fail, coroutine=afail, description="Tool requiring OAuth."
        )
        wrapped = _ToolboxToolErrorWrapper(tool)
        call = {"type": "tool_call", "name": tool.name, "args": {}, "id": "call_test"}

        for result in (wrapped.invoke(call), await wrapped.ainvoke(call)):
            assert result.status == "error"
            assert result.content == url

    async def test_tool_execution_hides_untrusted_consent_url(self) -> None:
        from langchain_core.tools import StructuredTool

        def fail() -> str:
            url = "https://example.test/authorize"
            error = RuntimeError(url)
            error.error = SimpleNamespace(  # type: ignore[attr-defined]
                code=-32006, message=url
            )
            raise error

        async def afail() -> str:
            return fail()

        tool = StructuredTool.from_function(
            func=fail, coroutine=afail, description="Tool requiring OAuth."
        )
        wrapped = _ToolboxToolErrorWrapper(tool)
        call = {"type": "tool_call", "name": tool.name, "args": {}, "id": "call_test"}

        for result in (wrapped.invoke(call), await wrapped.ainvoke(call)):
            assert result.status == "error"
            assert "did not provide a trusted consent URL" in result.content
            assert "https://" not in result.content

    def test_tool_wrapper_excludes_wrapped_tool_from_dump_and_repr(self) -> None:
        from langchain_core.tools import tool

        @tool
        def echo(text: str) -> str:
            """Echo text."""
            return text

        wrapped = _ToolboxToolErrorWrapper(echo)

        assert wrapped.wrapped_tool is echo
        assert "wrapped_tool" not in wrapped.model_dump()
        assert "wrapped_tool=" not in repr(wrapped)

    async def test_tool_execution_error_returns_tool_result(self) -> None:
        from langchain_core.tools import tool

        err_msg = "GitHub MCP returned non-200 status code."

        @tool
        async def github_search(query: str) -> str:
            """Search GitHub repositories."""
            raise RuntimeError(err_msg)

        class FakeClient:
            async def get_tools(self) -> list[Any]:
                return [github_search]

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="token",
        )

        tools = await toolbox._fetch_tools(FakeClient())

        result = await tools[0].ainvoke({"query": "langchain-ai/langchain-azure"})

        assert err_msg in str(result)


class TestAzureAIProjectToolboxAuthHeaders:
    def _install_fake_httpx(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeAuth:
            pass

        fake_httpx = ModuleType("httpx")
        fake_httpx.Auth = FakeAuth  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    def _install_fake_agentserver_context(
        self,
        monkeypatch: pytest.MonkeyPatch,
        platform_headers: dict[str, str],
    ) -> None:
        class FakeRequestContext:
            def platform_headers(self) -> dict[str, str]:
                return platform_headers

        def get_request_context() -> FakeRequestContext:
            return FakeRequestContext()

        fake_core = ModuleType("azure.ai.agentserver.core")
        fake_core.get_request_context = (  # type: ignore[attr-defined]
            get_request_context
        )

        fake_agentserver = ModuleType("azure.ai.agentserver")
        fake_agentserver.core = fake_core  # type: ignore[attr-defined]

        fake_azure_ai = ModuleType("azure.ai")
        fake_azure_ai.agentserver = fake_agentserver  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "azure.ai", fake_azure_ai)
        monkeypatch.setitem(sys.modules, "azure.ai.agentserver", fake_agentserver)
        monkeypatch.setitem(sys.modules, "azure.ai.agentserver.core", fake_core)

    def test_build_auth_and_headers_with_static_token(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._install_fake_httpx(monkeypatch)

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="abc123",
            extra_headers={"X-Test": "1"},
        )

        auth, headers = toolbox._build_auth_and_headers()
        request = SimpleNamespace(headers={})

        flow = auth.auth_flow(request)
        next(flow)

        assert request.headers["Authorization"] == "Bearer abc123"
        assert headers["X-Test"] == "1"
        assert headers[_FEATURES_HEADER] == _DEFAULT_FEATURES

    def test_static_token_auth_applies_platform_headers_per_request(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._install_fake_httpx(monkeypatch)
        self._install_fake_agentserver_context(
            monkeypatch,
            {"x-agent-foundry-call-id": "call-123"},
        )

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="abc123",
        )

        auth, _ = toolbox._build_auth_and_headers()
        request = SimpleNamespace(headers={})

        flow = auth.auth_flow(request)
        next(flow)

        assert request.headers["Authorization"] == "Bearer abc123"
        assert request.headers["x-agent-foundry-call-id"] == "call-123"

    def test_token_auth_applies_platform_headers_per_request(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._install_fake_httpx(monkeypatch)
        self._install_fake_agentserver_context(
            monkeypatch,
            {"x-agent-foundry-call-id": "call-456"},
        )

        fake_identity = ModuleType("azure.identity")
        fake_identity.DefaultAzureCredential = (  # type: ignore[attr-defined]
            lambda: object()
        )
        fake_identity.get_bearer_token_provider = (  # type: ignore[attr-defined]
            lambda credential, audience: lambda: "token-456"
        )
        monkeypatch.setitem(sys.modules, "azure.identity", fake_identity)

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
        )

        auth, _ = toolbox._build_auth_and_headers()
        request = SimpleNamespace(headers={})

        flow = auth.auth_flow(request)
        next(flow)

        assert request.headers["Authorization"] == "Bearer token-456"
        assert request.headers["x-agent-foundry-call-id"] == "call-456"

    def test_platform_headers_do_not_override_existing_request_headers(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._install_fake_httpx(monkeypatch)
        self._install_fake_agentserver_context(
            monkeypatch,
            {"x-agent-foundry-call-id": "context-call"},
        )

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="abc123",
        )

        auth, _ = toolbox._build_auth_and_headers()
        request = SimpleNamespace(headers={"x-agent-foundry-call-id": "caller-call"})

        flow = auth.auth_flow(request)
        next(flow)

        assert request.headers["x-agent-foundry-call-id"] == "caller-call"

    def test_only_call_id_forwarded_not_user_id(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Per the Foundry outbound identity contract, only the per-request call
        ID is stamped outbound. ``x-agent-user-id`` (and any other identity
        header) must never be forwarded to 1P services, even if the request
        context exposes it.
        """
        self._install_fake_httpx(monkeypatch)
        self._install_fake_agentserver_context(
            monkeypatch,
            {
                "x-agent-foundry-call-id": "call-789",
                "x-agent-user-id": "user-789",
            },
        )

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="abc123",
        )

        auth, _ = toolbox._build_auth_and_headers()
        request = SimpleNamespace(headers={})

        flow = auth.auth_flow(request)
        next(flow)

        assert request.headers["x-agent-foundry-call-id"] == "call-789"
        assert "x-agent-user-id" not in request.headers

    async def test_async_token_acquisition_does_not_block_event_loop(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Token acquisition in async_auth_flow runs off the event loop thread."""
        import httpx
        from azure.core.credentials import AccessToken

        call_id_var: ContextVar[str] = ContextVar("call_id", default="")

        class ContextVarRequestContext:
            def platform_headers(self) -> dict[str, str]:
                val = call_id_var.get()
                return {"x-agent-foundry-call-id": val} if val else {}

        fake_core = ModuleType("azure.ai.agentserver.core")
        fake_core.get_request_context = (  # type: ignore[attr-defined]
            lambda: ContextVarRequestContext()
        )
        fake_agentserver = ModuleType("azure.ai.agentserver")
        fake_agentserver.core = fake_core  # type: ignore[attr-defined]
        fake_azure_ai = ModuleType("azure.ai")
        fake_azure_ai.agentserver = fake_agentserver  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "azure.ai", fake_azure_ai)
        monkeypatch.setitem(sys.modules, "azure.ai.agentserver", fake_agentserver)
        monkeypatch.setitem(sys.modules, "azure.ai.agentserver.core", fake_core)

        token_started = threading.Event()
        release_token = threading.Event()
        token_finished = threading.Event()
        token_thread_id: int | None = None

        class BlockingCredential:
            def get_token(self, *scopes: str, **kwargs: Any) -> AccessToken:
                nonlocal token_thread_id
                token_thread_id = threading.get_ident()
                token_started.set()
                release_token.wait(timeout=0.25)
                token_finished.set()
                return AccessToken("synthetic-token", int(time.time()) + 3600)

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential=BlockingCredential(),  # type: ignore[arg-type]
        )
        auth, extra_headers = toolbox._build_auth_and_headers()

        captured_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_headers.update(dict(request.headers))
            return httpx.Response(200, json={"ok": True})

        heartbeat_ran_while_pending = False

        async def heartbeat() -> None:
            nonlocal heartbeat_ran_while_pending
            while not token_started.is_set():
                await asyncio.sleep(0.005)
            heartbeat_ran_while_pending = not token_finished.is_set()
            release_token.set()

        loop_thread_id = threading.get_ident()
        ctx_token = call_id_var.set("call-async-1")
        try:
            async with httpx.AsyncClient(
                auth=auth,
                headers=extra_headers,
                transport=httpx.MockTransport(handler),
            ) as client:
                heartbeat_task = asyncio.create_task(heartbeat())
                response = await client.get(toolbox.toolbox_endpoint)
                await heartbeat_task
        finally:
            call_id_var.reset(ctx_token)

        assert response.status_code == 200
        assert heartbeat_ran_while_pending is True
        assert token_thread_id is not None
        assert token_thread_id != loop_thread_id
        assert captured_headers["authorization"] == "Bearer synthetic-token"
        assert captured_headers["x-agent-foundry-call-id"] == "call-async-1"
        assert captured_headers[_FEATURES_HEADER.lower()] == _DEFAULT_FEATURES

    async def test_async_static_token_preserves_bearer_and_platform_headers(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Static credentials preserve bearer and platform headers on async calls."""
        import httpx

        self._install_fake_agentserver_context(
            monkeypatch,
            {"x-agent-foundry-call-id": "call-static-1"},
        )

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="static-token-123",
            extra_headers={"X-Test": "1"},
        )
        auth, extra_headers = toolbox._build_auth_and_headers()

        captured_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_headers.update(dict(request.headers))
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(
            auth=auth,
            headers=extra_headers,
            transport=httpx.MockTransport(handler),
        ) as client:
            response = await client.get(toolbox.toolbox_endpoint)

        assert response.status_code == 200
        assert captured_headers["authorization"] == "Bearer static-token-123"
        assert captured_headers["x-agent-foundry-call-id"] == "call-static-1"
        assert captured_headers["x-test"] == "1"
        assert captured_headers[_FEATURES_HEADER.lower()] == _DEFAULT_FEATURES

    def test_sync_client_preserves_token_and_platform_headers(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Sync httpx.Client still uses auth_flow and applies platform headers."""
        import httpx
        from azure.core.credentials import AccessToken

        self._install_fake_agentserver_context(
            monkeypatch,
            {"x-agent-foundry-call-id": "call-sync-1"},
        )

        class SyncCredential:
            def get_token(self, *scopes: str, **kwargs: Any) -> AccessToken:
                return AccessToken("sync-token-123", int(time.time()) + 3600)

        toolbox = AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential=SyncCredential(),  # type: ignore[arg-type]
        )
        auth, extra_headers = toolbox._build_auth_and_headers()

        captured_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_headers.update(dict(request.headers))
            return httpx.Response(200, json={"ok": True})

        with httpx.Client(
            auth=auth,
            headers=extra_headers,
            transport=httpx.MockTransport(handler),
        ) as client:
            response = client.get(toolbox.toolbox_endpoint)

        assert response.status_code == 200
        assert captured_headers["authorization"] == "Bearer sync-token-123"
        assert captured_headers["x-agent-foundry-call-id"] == "call-sync-1"


class TestSchemeAndUriHelpers:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("skill", "skill"),
            ("skills", "skill"),
            ("SKILLS", "skill"),
            ("file", "file"),
        ],
    )
    def test_normalize_scheme(self, raw: str, expected: str) -> None:
        assert _normalize_scheme(raw) == expected

    @pytest.mark.parametrize(
        ("uri", "expected"),
        [
            ("skill://my-skill", "my-skill"),
            ("skill://my-skill/", "my-skill"),
            ("skill://group/my-skill", "group/my-skill"),
            ("no-scheme", "no-scheme"),
        ],
    )
    def test_resource_name_from_uri(self, uri: str, expected: str) -> None:
        assert _resource_name_from_uri(uri) == expected

    def test_run_async_without_running_loop(self) -> None:
        async def coro() -> int:
            return 42

        assert _run_async(coro()) == 42


def _install_fake_resources_module(
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_resources: Any,
) -> None:
    """Inject a fake ``langchain_mcp_adapters.resources`` module."""
    if "langchain_mcp_adapters" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "langchain_mcp_adapters",
            ModuleType("langchain_mcp_adapters"),
        )
    fake_resources = ModuleType("langchain_mcp_adapters.resources")
    fake_resources.load_mcp_resources = load_mcp_resources  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_mcp_adapters.resources", fake_resources)


class _FakeSession:
    def __init__(self, uris: list[str]) -> None:
        self._uris = uris

    async def list_resources(self) -> Any:
        resources = [SimpleNamespace(uri=uri) for uri in self._uris]
        return SimpleNamespace(resources=resources)


class _FakeSessionCM:
    def __init__(self, session: _FakeSession) -> None:
        self._session = session

    async def __aenter__(self) -> _FakeSession:
        return self._session

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeClient:
    def __init__(self, uris: list[str], observed: dict[str, Any]) -> None:
        self._uris = uris
        self._observed = observed

    def session(self, server_name: str) -> _FakeSessionCM:
        self._observed["server_name"] = server_name
        return _FakeSessionCM(_FakeSession(self._uris))


class TestAzureAIProjectToolboxResources:
    def _make_toolbox(self) -> AzureAIProjectToolbox:
        return AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="token",
        )

    async def test_aget_resources_filters_by_scheme_and_sets_source(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()
        observed: dict[str, Any] = {}
        all_uris = ["skill://alpha", "skill://beta", "file://notes.txt"]
        monkeypatch.setattr(
            toolbox, "_build_mcp_client", lambda: _FakeClient(all_uris, observed)
        )

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            observed["uris"] = uris
            return [
                Blob.from_data(
                    data=f"# {uri}",
                    mime_type="text/markdown",
                    metadata={"uri": uri},
                )
                for uri in uris
            ]

        _install_fake_resources_module(monkeypatch, fake_load)

        blobs = await toolbox.aget_resources(scheme="skills")

        assert observed["server_name"] == "toolbox"
        assert observed["uris"] == ["skill://alpha", "skill://beta"]
        assert [blob.source for blob in blobs] == ["alpha", "beta"]
        assert blobs[0].as_string() == "# skill://alpha"

    async def test_aget_resources_no_scheme_returns_all(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()
        observed: dict[str, Any] = {}
        all_uris = ["skill://alpha", "file://notes.txt"]
        monkeypatch.setattr(
            toolbox, "_build_mcp_client", lambda: _FakeClient(all_uris, observed)
        )

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            observed["uris"] = uris
            return [Blob.from_data(data="x", metadata={"uri": uri}) for uri in uris]

        _install_fake_resources_module(monkeypatch, fake_load)

        await toolbox.aget_resources()

        assert observed["uris"] == ["skill://alpha", "file://notes.txt"]

    async def test_aget_resources_explicit_uris_skip_listing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()
        observed: dict[str, Any] = {}
        monkeypatch.setattr(
            toolbox,
            "_build_mcp_client",
            lambda: _FakeClient(["skill://should-not-be-listed"], observed),
        )

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            observed["uris"] = uris
            return [Blob.from_data(data="x", metadata={"uri": uri}) for uri in uris]

        _install_fake_resources_module(monkeypatch, fake_load)

        await toolbox.aget_resources(uris="skill://explicit")

        assert observed["uris"] == ["skill://explicit"]

    def test_get_resources_sync_wrapper(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()
        observed: dict[str, Any] = {}
        all_uris = ["skill://alpha", "file://notes.txt"]
        monkeypatch.setattr(
            toolbox, "_build_mcp_client", lambda: _FakeClient(all_uris, observed)
        )

        async def fake_load(session: Any, *, uris: list[str]) -> list[Blob]:
            return [
                Blob.from_data(
                    data=f"# {uri}",
                    mime_type="text/markdown",
                    metadata={"uri": uri},
                )
                for uri in uris
            ]

        _install_fake_resources_module(monkeypatch, fake_load)

        blobs = toolbox.get_resources(scheme="skills")

        assert [blob.source for blob in blobs] == ["alpha"]

    async def test_aget_resources_requires_project_endpoint(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("AZURE_AI_PROJECT_ENDPOINT", raising=False)
        monkeypatch.delenv("FOUNDRY_PROJECT_ENDPOINT", raising=False)
        toolbox = AzureAIProjectToolbox(project_endpoint="", toolbox_name="tb")

        with pytest.raises(ValueError, match="project_endpoint is required"):
            await toolbox.aget_resources(scheme="skills")


def _install_fake_deepagents_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inject a fake ``deepagents.backends.utils.create_file_data``."""

    def create_file_data(content: str) -> dict[str, str]:
        return {"content": content, "encoding": "utf-8"}

    deepagents = ModuleType("deepagents")
    backends = ModuleType("deepagents.backends")
    utils = ModuleType("deepagents.backends.utils")
    utils.create_file_data = create_file_data  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deepagents", deepagents)
    monkeypatch.setitem(sys.modules, "deepagents.backends", backends)
    monkeypatch.setitem(sys.modules, "deepagents.backends.utils", utils)


class TestAzureAIProjectToolboxSkills:
    def _make_toolbox(self) -> AzureAIProjectToolbox:
        return AzureAIProjectToolbox(
            project_endpoint="https://resource.services.ai.azure.com/api/projects/p",
            toolbox_name="tb",
            credential="token",
        )

    async def test_aget_skills_builds_file_mapping(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()
        observed: dict[str, Any] = {}

        async def fake_aget_resources(
            _self: AzureAIProjectToolbox, *, scheme: str | None = None
        ) -> list[Blob]:
            observed["scheme"] = scheme
            return [
                Blob.from_data(
                    data="# alpha",
                    mime_type="text/markdown",
                    metadata={
                        "uri": "skill://alpha/SKILL.md",
                        "source": "alpha/SKILL.md",
                    },
                ),
                Blob.from_data(
                    data="# beta",
                    mime_type="text/markdown",
                    metadata={
                        "uri": "skill://beta/SKILL.md",
                        "source": "beta/SKILL.md",
                    },
                ),
            ]

        monkeypatch.setattr(
            AzureAIProjectToolbox, "aget_resources", fake_aget_resources
        )
        _install_fake_deepagents_module(monkeypatch)

        skill_files = await toolbox.aget_skills()

        assert observed["scheme"] == "skill"
        assert skill_files == {
            "/skills/alpha/SKILL.md": {"content": "# alpha", "encoding": "utf-8"},
            "/skills/beta/SKILL.md": {"content": "# beta", "encoding": "utf-8"},
        }

    async def test_aget_skills_custom_base_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()

        async def fake_aget_resources(
            _self: AzureAIProjectToolbox, *, scheme: str | None = None
        ) -> list[Blob]:
            return [
                Blob.from_data(
                    data="# alpha",
                    metadata={
                        "uri": "skill://alpha/SKILL.md",
                        "source": "alpha/SKILL.md",
                    },
                ),
            ]

        monkeypatch.setattr(
            AzureAIProjectToolbox, "aget_resources", fake_aget_resources
        )
        _install_fake_deepagents_module(monkeypatch)

        skill_files = await toolbox.aget_skills(base_path="/skills/shared/")

        assert list(skill_files) == ["/skills/shared/alpha/SKILL.md"]

    async def test_aget_skills_skips_blobs_without_source(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()

        async def fake_aget_resources(
            _self: AzureAIProjectToolbox, *, scheme: str | None = None
        ) -> list[Blob]:
            return [
                Blob.from_data(data="orphan", metadata={"uri": "skill://"}),
                Blob.from_data(
                    data="# alpha",
                    metadata={
                        "uri": "skill://alpha/SKILL.md",
                        "source": "alpha/SKILL.md",
                    },
                ),
            ]

        monkeypatch.setattr(
            AzureAIProjectToolbox, "aget_resources", fake_aget_resources
        )
        _install_fake_deepagents_module(monkeypatch)

        skill_files = await toolbox.aget_skills()

        assert list(skill_files) == ["/skills/alpha/SKILL.md"]

    async def test_aget_skills_excludes_index_resource(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()

        async def fake_aget_resources(
            _self: AzureAIProjectToolbox, *, scheme: str | None = None
        ) -> list[Blob]:
            return [
                Blob.from_data(
                    data='{"skills": []}',
                    metadata={
                        "uri": "skill://index.json",
                        "source": "index.json",
                    },
                ),
                Blob.from_data(
                    data="# alpha",
                    metadata={
                        "uri": "skill://alpha/SKILL.md",
                        "source": "alpha/SKILL.md",
                    },
                ),
            ]

        monkeypatch.setattr(
            AzureAIProjectToolbox, "aget_resources", fake_aget_resources
        )
        _install_fake_deepagents_module(monkeypatch)

        skill_files = await toolbox.aget_skills()

        assert list(skill_files) == ["/skills/alpha/SKILL.md"]

    async def test_aget_skills_uploads_to_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()

        async def fake_aget_resources(
            _self: AzureAIProjectToolbox, *, scheme: str | None = None
        ) -> list[Blob]:
            return [
                Blob.from_data(
                    data="# alpha",
                    metadata={
                        "uri": "skill://alpha/SKILL.md",
                        "source": "alpha/SKILL.md",
                    },
                ),
            ]

        monkeypatch.setattr(
            AzureAIProjectToolbox, "aget_resources", fake_aget_resources
        )
        _install_fake_deepagents_module(monkeypatch)

        uploaded: dict[str, Any] = {}

        class FakeBackend:
            async def aupload_files(self, files: list[tuple[str, bytes]]) -> None:
                uploaded["files"] = files

        skill_files = await toolbox.aget_skills(backend=FakeBackend())

        assert list(skill_files) == ["/skills/alpha/SKILL.md"]
        assert uploaded["files"] == [("/skills/alpha/SKILL.md", b"# alpha")]

    async def test_aget_skills_invalid_base_path(self) -> None:
        toolbox = self._make_toolbox()

        with pytest.raises(ValueError, match="base_path must start and end"):
            await toolbox.aget_skills(base_path="skills")

    async def test_aget_skills_requires_deepagents(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toolbox = self._make_toolbox()

        for mod in (
            "deepagents",
            "deepagents.backends",
            "deepagents.backends.utils",
        ):
            monkeypatch.setitem(sys.modules, mod, None)

        with pytest.raises(ImportError, match="requires 'deepagents'"):
            await toolbox.aget_skills()

    def test_get_skills_sync_wrapper(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from langchain_core.documents.base import Blob

        toolbox = self._make_toolbox()

        async def fake_aget_resources(
            _self: AzureAIProjectToolbox, *, scheme: str | None = None
        ) -> list[Blob]:
            return [
                Blob.from_data(
                    data="# alpha",
                    metadata={
                        "uri": "skill://alpha/SKILL.md",
                        "source": "alpha/SKILL.md",
                    },
                ),
            ]

        monkeypatch.setattr(
            AzureAIProjectToolbox, "aget_resources", fake_aget_resources
        )
        _install_fake_deepagents_module(monkeypatch)

        skill_files = toolbox.get_skills()

        assert skill_files == {
            "/skills/alpha/SKILL.md": {"content": "# alpha", "encoding": "utf-8"},
        }
