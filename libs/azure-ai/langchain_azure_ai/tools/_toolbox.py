"""Azure AI Foundry Toolbox MCP integration for LangChain/LangGraph."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from inspect import signature
from types import TracebackType
from typing import Any, List, Optional, Type, Union
from urllib.parse import quote, urlparse

from azure.core.credentials import TokenCredential
from langchain_core.documents.base import Blob
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from langchain_azure_ai._api.base import experimental
from langchain_azure_ai._user_agent import get_user_agent
from langchain_azure_ai.utils.env import get_project_endpoint

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

_CONSENT_ERROR_CODE: int = -32006
"""MCP error code returned by the Foundry gateway when OAuth consent is required."""

_CONSENT_HOSTS = ("consent.azure-apim.net", "consent.azure-apihub.net")
_CONSENT_URL_UNAVAILABLE = (
    "OAuth consent is required, but the toolbox did not provide a trusted consent URL."
)

_TOKEN_AUDIENCE: str = "https://ai.azure.com/.default"
"""Azure AD token audience used to obtain Bearer tokens for Azure AI services."""

_DEFAULT_FEATURES: str = "Toolboxes=V1Preview"
"""Default value for the ``Foundry-Features`` request header."""

_FEATURES_HEADER: str = "Foundry-Features"
"""Header name for feature flags on Foundry MCP gateway requests."""

_MCP_SERVER_NAME: str = "toolbox"
"""Internal server name used when registering the toolbox with the MCP client."""

_SKILL_SCHEME: str = "skill"
"""URI scheme used by Foundry toolbox skills (``skill://{name}``)."""

_SKILL_INDEX_NAME: str = "index.json"
"""Name of the special skills-index resource exposed by the Foundry toolbox.

The toolbox publishes a ``skill://index.json`` resource that aggregates every
skill's name and description for progressive discovery. It is a Foundry
extension, not a skill under the Agent Skills specification
(https://agentskills.io/specification), so it is excluded from ``get_skills``.
"""

_DEFAULT_SKILLS_BASE_PATH: str = "/skills/"
"""Default virtual base path under which skill files are placed for deepagents."""

_TRACER_NAME: str = "langchain_azure_ai.tools.toolbox"
"""OpenTelemetry tracer name used for toolbox loading spans."""


_FOUNDRY_CALL_ID_HEADER: str = "x-agent-foundry-call-id"
"""The only platform identity header forwarded on outbound Foundry 1P calls.

Per the Foundry container outbound identity contract, the opaque per-request
call ID is the *sole* identity header stamped on outbound calls to Foundry 1P
services (Storage, Toolbox/MCP). The receiver resolves the caller's identity
server-side from this value. Other inbound platform headers (e.g.
``x-agent-user-id``) are consumed container-side only and MUST NOT be echoed
outbound — 1P services neither accept nor trust them.
"""


def _apply_platform_headers(request: Any) -> None:
    """Stamp the request-scoped Foundry per-request call ID on an outbound request.

    AgentServer binds the inbound platform context in a context variable. Reading
    it here keeps the header per-request, even when the toolbox object or MCP
    client was constructed before a hosted request began.

    Only ``x-agent-foundry-call-id`` is forwarded, matching the Foundry outbound
    identity contract: 1P services resolve the caller from the opaque call ID and
    do not accept other identity headers (notably ``x-agent-user-id``, which is
    container-side only). No-ops when AgentServer is unavailable (local
    development) or no call ID is present (container protocol version ``1.0.0``).
    """
    try:
        from azure.ai.agentserver.core import get_request_context
    except ImportError:
        logger.debug(
            "Foundry platform header forwarding skipped: "
            "AgentServer context unavailable"
        )
        return

    try:
        platform_headers = get_request_context().platform_headers()
    except Exception:
        logger.debug("Failed to resolve AgentServer platform headers", exc_info=True)
        return

    call_id = platform_headers.get(_FOUNDRY_CALL_ID_HEADER)
    if not call_id:
        logger.warning(
            "Foundry platform header forwarding skipped: %s not present",
            _FOUNDRY_CALL_ID_HEADER,
        )
        return

    if _FOUNDRY_CALL_ID_HEADER in request.headers:
        logger.debug(
            "Foundry platform header forwarding skipped: "
            "outbound request already has %s",
            _FOUNDRY_CALL_ID_HEADER,
        )
        return

    request.headers[_FOUNDRY_CALL_ID_HEADER] = call_id
    logger.info(
        "Forwarded Foundry platform header %s to outbound Toolbox request",
        _FOUNDRY_CALL_ID_HEADER,
    )


def _normalize_scheme(scheme: str) -> str:
    """Normalize a URI scheme for tolerant comparison.

    Lower-cases the scheme and removes a single trailing ``s`` so that callers
    can pass either the singular or plural form (e.g. both ``"skill"`` and
    ``"skills"`` match ``skill://`` resource URIs).

    Args:
        scheme: The raw scheme string to normalize.

    Returns:
        The normalized scheme string.
    """
    normalized = scheme.lower()
    return normalized[:-1] if normalized.endswith("s") else normalized


# RFC 3986: scheme = ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )
_URI_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*")


def _span_resource_scheme(scheme: Optional[str]) -> Optional[str]:
    """Return the normalized scheme to record on a loading span, if it is one.

    Only values with valid URI scheme syntax are recorded. Anything else, such
    as a full resource URI passed by mistake, is left off the span so its path
    or query string is never exported. Resource filtering is not affected.
    """
    if scheme is None or _URI_SCHEME_RE.fullmatch(scheme) is None:
        return None
    return _normalize_scheme(scheme)


def _resource_name_from_uri(uri: str) -> str:
    """Extract the resource name from an MCP resource URI.

    For a URI such as ``skill://my-skill`` this returns ``"my-skill"`` — the
    portion following the ``://`` separator, with any trailing slash removed.

    Args:
        uri: The resource URI string.

    Returns:
        The resource name portion of the URI.
    """
    _, _, remainder = uri.partition("://")
    return (remainder or uri).rstrip("/")


def _run_async(coro: Any) -> Any:
    """Run a coroutine to completion from synchronous code.

    Uses :func:`asyncio.run` when no event loop is running. If an event loop is
    already running on the current thread, the coroutine is executed in a fresh
    loop on a separate worker thread to avoid ``RuntimeError``.

    Args:
        coro: The coroutine to run.

    Returns:
        The result returned by the coroutine.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Copy the caller's context so spans and other context variables (such as
    # the current OpenTelemetry span and the AgentServer request context that
    # carries the Foundry call ID) are visible inside the worker thread. The
    # sync wrappers then behave like their async forms, for example by
    # forwarding ``x-agent-foundry-call-id`` on outbound toolbox requests.
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


def _build_toolbox_mcp_url(
    project_endpoint: str,
    toolbox_name: str,
    api_version: str,
    *,
    toolbox_version: Optional[str] = None,
) -> str:
    """Construct the full MCP URL for a named toolbox.

    The URL follows the Foundry REST convention::

        {project_endpoint}/toolboxes/{toolbox_name}/mcp?api-version={api_version}

    When ``toolbox_version`` is provided, ``/versions/{toolbox_version}``
    is inserted before ``/mcp``.

    Args:
        project_endpoint: Azure AI Foundry project endpoint, e.g.
            ``https://<resource>.services.ai.azure.com/api/projects/<project>``.
        toolbox_name: Name of the toolbox as configured in Azure AI Foundry.
        api_version: Toolbox API version string, e.g. ``"v1"``.
        toolbox_version: Specific toolbox version, URL-encoded as a path segment.
            Defaults to ``None``, which uses the toolbox's default version.

    Returns:
        The fully-qualified MCP endpoint URL string.
    """
    base = f"{project_endpoint.rstrip('/')}/toolboxes/{toolbox_name}"
    if toolbox_version is not None:
        base += f"/versions/{quote(toolbox_version, safe='')}"
    return f"{base}/mcp?api-version={api_version}"


async def _fetch_require_approval_tools(
    endpoint: str,
    auth: Any,
    extra_headers: dict[str, str],
    *,
    load_span: Optional[_ToolboxLoadSpan] = None,
) -> dict[str, str]:
    """Fetch tool approval configuration from the toolbox MCP endpoint.

    Returns a mapping of tool name to the ``require_approval`` value for
    tools where that field is present.
    """
    try:
        import httpx
    except ImportError as ex:
        raise ImportError(
            "AzureAIProjectToolbox requires 'httpx'. "
            "Install it with:\n  pip install httpx"
        ) from ex

    async with httpx.AsyncClient(auth=auth, headers=extra_headers, timeout=30.0) as hc:
        payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        resp = await hc.post(endpoint, json=payload)
        resp.raise_for_status()

    body = resp.json()
    if (
        load_span is not None
        and isinstance(body, dict)
        and body.get("error") is not None
    ):
        # A JSON-RPC error still yields an empty mapping for the caller, but the
        # load did not succeed, so the span must not report success.
        load_span.mark_error(_JSONRPC_ERROR_TYPE)

    return {
        t["name"]: t["_meta"]["tool_configuration"]["require_approval"]
        for t in body.get("result", {}).get("tools", [])
        if t.get("_meta", {}).get("tool_configuration", {}).get("require_approval")
    }


_JSONRPC_ERROR_TYPE = "JSONRPCError"
"""``error.type`` recorded when a toolbox returns a JSON-RPC error response."""


# ── Loading spans ──────────────────────────────────────────────────────────────


class _ToolboxLoadSpan:
    """Collects the result of one toolbox loading operation for its span."""

    def __init__(self, span: Any) -> None:
        self._span = span
        self.consent_required = False
        self.error_type: Optional[str] = None

    def mark_error(self, error_type: str) -> None:
        """Mark the load as failed without raising, keeping the return value."""
        self.error_type = error_type

    def set_item_count(self, count: int) -> None:
        """Record how many items the operation returned."""
        if self._span is not None:
            self._span.set_attribute("azure.ai.toolbox.item_count", count)

    def mark_consent_required(self) -> None:
        """Mark that the toolbox needs OAuth consent before it can be loaded."""
        self.consent_required = True


@contextmanager
def _trace_toolbox_load(
    operation: str,
    toolbox_name: str,
    toolbox_version: Optional[str],
    **attributes: Any,
) -> Iterator[_ToolboxLoadSpan]:
    """Wrap a toolbox loading operation in an OpenTelemetry span.

    The span uses the application's tracer provider; nothing is configured or
    exported here. When ``opentelemetry`` is not installed this is a no-op.
    Only the operation, toolbox identity, item count, outcome and error type
    are recorded: resource contents, credentials, consent URLs and exception
    messages are never added to the span.

    ``azure.ai.toolbox.outcome`` is ``"success"``, ``"error"``, or
    ``"consent_required"`` when the toolbox returned the OAuth consent
    fallback tool instead of loading.
    """
    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.trace import SpanKind, Status, StatusCode
    except ImportError:
        otel_trace = None

    if otel_trace is None:
        yield _ToolboxLoadSpan(None)
        return

    tracer = otel_trace.get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span(
        f"toolbox.{operation}",
        kind=SpanKind.INTERNAL,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        span.set_attribute("azure.ai.toolbox.operation", operation)
        span.set_attribute("azure.ai.toolbox.name", toolbox_name)
        if toolbox_version is not None:
            span.set_attribute("azure.ai.toolbox.version", toolbox_version)
        for key, value in attributes.items():
            if value is not None:
                span.set_attribute(f"azure.ai.toolbox.{key}", value)

        load_span = _ToolboxLoadSpan(span)
        try:
            yield load_span
        except BaseException as exc:
            error_type = type(exc).__qualname__
            span.set_attribute("azure.ai.toolbox.outcome", "error")
            span.set_attribute("error.type", error_type)
            span.set_status(Status(StatusCode.ERROR, error_type))
            raise

        if load_span.error_type is not None:
            span.set_attribute("azure.ai.toolbox.outcome", "error")
            span.set_attribute("error.type", load_span.error_type)
            span.set_status(Status(StatusCode.ERROR, load_span.error_type))
        elif load_span.consent_required:
            span.set_attribute("azure.ai.toolbox.outcome", "consent_required")
            span.set_attribute("azure.ai.toolbox.consent_required", True)
        else:
            span.set_attribute("azure.ai.toolbox.outcome", "success")


# ── OAuth consent-error helpers ────────────────────────────────────────────────


def _consent_url_candidates(message: str) -> Iterator[str]:
    """Read consent links from a gateway error's JSON payload or plain text."""
    decoder = json.JSONDecoder()
    end = 0
    for match in re.finditer(r"\{", message):
        if match.start() < end:
            continue  # Skip braces inside an already decoded object.
        try:
            payload, end = decoder.raw_decode(message, match.start())
        except json.JSONDecodeError:
            continue
        errors = payload.get("errors") if isinstance(payload, dict) else None
        if not isinstance(errors, list):
            continue
        for entry in errors:
            error = entry.get("error") if isinstance(entry, dict) else None
            if isinstance(error, dict) and error.get("code") == "CONSENT_REQUIRED":
                url = error.get("message")
                if isinstance(url, str):
                    yield url
        return

    for opening, url in re.findall(
        r"(['(]*)(https?://[^\s\"<>]+)", message, flags=re.IGNORECASE
    ):
        if opening:
            closing = opening[::-1].replace("(", ")")
            url = re.sub(rf"{re.escape(closing)}[.,;:!?]*$", "", url)
        yield url


def _iter_consent_messages(exc: BaseException) -> Iterator[str]:
    """Yield the messages of structured consent errors, including nested errors."""
    error_data = getattr(exc, "error", None)
    if getattr(error_data, "code", None) == _CONSENT_ERROR_CODE:
        message = getattr(error_data, "message", "")
        yield message if isinstance(message, str) else ""
    if isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            yield from _iter_consent_messages(sub)


def _iter_consent_urls(exc: BaseException) -> Iterator[str]:
    """Yield HTTPS consent URLs on recognized Azure consent hosts."""
    for message in _iter_consent_messages(exc):
        for url in _consent_url_candidates(message):
            if re.search(r'[\x00-\x20\x7f\s"<>\\]', url):
                continue
            try:
                parsed = urlparse(url)
                _ = parsed.port
                hostname = parsed.hostname
            except ValueError:
                continue
            if (
                parsed.scheme == "https"
                and hostname
                and parsed.username is None
                and any(
                    hostname == domain or hostname.endswith(f".{domain}")
                    for domain in _CONSENT_HOSTS
                )
            ):
                yield url


def _extract_consent_url(exc: BaseException) -> str | None:
    """Return the first trusted HTTPS consent URL, if any."""
    return next(_iter_consent_urls(exc), None)


def _tool_consent_error_message(exc: BaseException) -> str | None:
    """Return a safe consent message or leave regular tool errors to the caller."""
    if url := _extract_consent_url(exc):
        return url
    if next(_iter_consent_messages(exc), None) is not None:
        return _CONSENT_URL_UNAVAILABLE
    return None


def _call_with_supported_kwargs(
    func: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Call *func* with only the keyword arguments it accepts."""
    params = signature(func).parameters
    if any(param.kind == param.VAR_KEYWORD for param in params.values()):
        return func(*args, **kwargs)
    supported = {key: val for key, val in kwargs.items() if key in params}
    return func(*args, **supported)


class _ToolboxToolErrorWrapper(BaseTool):
    """Convert ordinary toolbox tool exceptions into LangChain tool errors."""

    wrapped_tool: BaseTool = Field(exclude=True, repr=False)

    def __init__(self, tool: BaseTool) -> None:
        super().__init__(
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            return_direct=tool.return_direct,
            verbose=tool.verbose,
            callbacks=tool.callbacks,
            tags=tool.tags,
            metadata=tool.metadata,
            handle_tool_error=True,
            handle_validation_error=tool.handle_validation_error,
            response_format=tool.response_format,
            wrapped_tool=tool,
        )

    def _run(
        self,
        *args: Any,
        config: Optional[RunnableConfig] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run the wrapped tool synchronously."""
        try:
            return _call_with_supported_kwargs(
                self.wrapped_tool._run,
                args,
                {**kwargs, "config": config, "run_manager": run_manager},
            )
        except Exception as exc:
            if consent_message := _tool_consent_error_message(exc):
                raise ToolException(consent_message) from None
            if isinstance(exc, ToolException):
                raise
            raise ToolException(str(exc)) from exc

    async def _arun(
        self,
        *args: Any,
        config: Optional[RunnableConfig] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Run the wrapped tool asynchronously."""
        try:
            return await _call_with_supported_kwargs(
                self.wrapped_tool._arun,
                args,
                {**kwargs, "config": config, "run_manager": run_manager},
            )
        except Exception as exc:
            if consent_message := _tool_consent_error_message(exc):
                raise ToolException(consent_message) from None
            if isinstance(exc, ToolException):
                raise
            raise ToolException(str(exc)) from exc


# ── Toolbox ────────────────────────────────────────────────────────────────────


@experimental()
class AzureAIProjectToolbox(BaseModel):
    """Load tools from an Azure AI Foundry Toolbox and use them via MCP.

    Azure AI Foundry Toolbox is a managed multi-MCP server that aggregates
    multiple configured tools behind a single MCP endpoint. This class wraps
    ``MultiServerMCPClient`` (from ``langchain-mcp-adapters``) and adds:

    - Azure Identity Bearer-token auth via ``get_bearer_token_provider``.
    - ``Foundry-Features`` header injection required by the Foundry MCP gateway.
    - OAuth consent-error handling: preserves the HTTPS consent URL in
      tool-call errors, or returns a fallback tool if loading requires consent.
    - Automatic tool-schema sanitization for MCP servers that emit incomplete
      JSON Schemas (missing ``properties`` on ``object`` types).
    - ``handle_tool_error = True`` on every tool so tool-call failures are
      returned as tool messages rather than propagating ``ToolException``.

    Each ``get_tools()`` call is **stateless** — it opens a fresh MCP session,
    loads tools, and returns, mirroring ``MultiServerMCPClient.get_tools()``.
    ``async with`` is supported as a convenience but does not change behavior.

    Primary usage::

        from azure.identity import DefaultAzureCredential
        from langchain.chat_models import init_chat_model
        from langchain.agents import create_agent
        from langchain.messages import HumanMessage
        from langchain_azure_ai.tools import AzureAIProjectToolbox

        async def main():
            toolbox = AzureAIProjectToolbox(
                project_endpoint=(
                    "https://<resource>.services.ai.azure.com/api/projects/<project>"
                ),
                toolbox_name="my-toolbox",
            )
            tools = await toolbox.get_tools()
            model = init_chat_model("azure_ai:gpt-5.4")
            agent = create_agent(
                model=model.bind_tools(tools),
                tools=tools
            )
            return await agent.ainvoke({"messages": [HumanMessage("What can you do?")]})

    You can also rely on environment variables for configuration instead of passing
    constructor arguments::

        # Set in the environment / agent.manifest.yaml:
        # FOUNDRY_PROJECT_ENDPOINT=https://<resource>.../api/projects/<project>

        toolbox = AzureAIProjectToolbox(toolbox_name="my-toolbox")
        tools = await toolbox.get_tools()

    ``async with`` is also accepted (same behavior, returns self)::

        async with AzureAIProjectToolbox(toolbox_name="my-toolbox") as toolbox:
            tools = await toolbox.get_tools()

    Toolbox skills are exposed as MCP resources (URIs of the form
    ``skill://{name}``) and can be loaded as LangChain ``Blob`` objects with
    ``get_resources`` / ``aget_resources``::

        toolbox = AzureAIProjectToolbox(toolbox_name="my-toolbox")
        skill_blobs = toolbox.get_resources(scheme="skills")
        for blob in skill_blobs:
            backend.write(
                path=f"skills/{blob.source}/SKILL.md",
                content=blob.as_string(),
                encoding="utf-8",
            )

    For ``deepagents`` users, ``get_skills`` / ``aget_skills`` removes that
    boilerplate by returning a ready-to-use ``files`` mapping for
    ``create_deep_agent``::

        from deepagents import create_deep_agent
        from deepagents.backends import StateBackend

        toolbox = AzureAIProjectToolbox(toolbox_name="my-toolbox")
        skill_files = toolbox.get_skills()

        agent = create_deep_agent(
            model="azure_ai:gpt-5.2",
            backend=StateBackend(),
            skills=["/skills/"],
        )
        agent.invoke({"messages": [...], "files": skill_files})

    Note:
        Requires ``langchain-mcp-adapters`` and ``httpx``::

            pip install langchain-mcp-adapters httpx

    Args:
        project_endpoint: Azure AI Foundry project endpoint, e.g.
            ``https://<resource>.services.ai.azure.com/api/projects/<project>``.
            Falls back to the ``AZURE_AI_PROJECT_ENDPOINT`` or
            ``FOUNDRY_PROJECT_ENDPOINT`` environment variables.
        toolbox_name: Name of the toolbox as configured in Azure AI Foundry.
            This parameter is required.
        toolbox_version: Specific toolbox version to use. Must be non-empty and
            cannot be ``"."`` or ``".."``. Defaults to ``None``, which uses the
            toolbox's default version. Version existence is checked by the service
            when called.
        api_version: Toolbox API version appended to the MCP URL.
            Defaults to ``"v1"``.
        credential: Azure credential used to obtain Bearer tokens. Accepts a
            plain string (static Bearer token), any ``TokenCredential`` such as
            ``DefaultAzureCredential`` or ``ManagedIdentityCredential``.
            Defaults to ``DefaultAzureCredential()``.
        extra_headers: Additional HTTP headers to include in MCP requests. The
            ``Foundry-Features`` header is automatically added with the default
            value unless already present in ``extra_headers``. Defaults to ``{}``.
    """

    project_endpoint: str = Field(default="")
    """Azure AI Foundry project endpoint URL."""

    toolbox_name: str
    """Name of the toolbox as configured in Azure AI Foundry."""

    toolbox_version: Optional[str] = Field(default=None, min_length=1)
    """Specific toolbox version, or None to use the toolbox's default version."""

    api_version: str = Field(default="v1")
    """Toolbox API version string appended to the MCP URL."""

    credential: Optional[Union[str, TokenCredential]] = Field(
        default=None, exclude=True
    )
    """Azure credential for Bearer-token authentication."""

    extra_headers: dict[str, str] = Field(default_factory=dict)
    """Additional HTTP headers to include in MCP requests."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("toolbox_version")
    @classmethod
    def _validate_toolbox_version(cls, value: Optional[str]) -> Optional[str]:
        """Prevent URL normalization from changing the selected endpoint."""
        if value in (".", ".."):
            raise ValueError("toolbox_version must not be '.' or '..'")
        return value

    @model_validator(mode="before")
    @classmethod
    def _resolve_env_vars(cls, values: Any) -> Any:
        """Resolve fields from environment variables when not provided."""
        if isinstance(values, dict):
            if not values.get("project_endpoint"):
                values["project_endpoint"] = (
                    get_project_endpoint(values, nullable=True) or ""
                )
            if not values.get("extra_headers"):
                values["extra_headers"] = {}
        return values

    @property
    def toolbox_endpoint(self) -> str:
        """Compute the MCP endpoint for the selected or default toolbox version."""
        return _build_toolbox_mcp_url(
            self.project_endpoint,
            self.toolbox_name,
            self.api_version,
            toolbox_version=self.toolbox_version,
        )

    def _build_mcp_client(self) -> Any:
        """Construct and return a ``MultiServerMCPClient`` for the toolbox endpoint."""
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
        except ImportError as ex:
            raise ImportError(
                "AzureAIProjectToolbox requires 'langchain-mcp-adapters' and 'httpx'. "
                "Install them with:\n"
                "  pip install langchain-mcp-adapters httpx"
            ) from ex

        auth, extra_headers = self._build_auth_and_headers()

        return MultiServerMCPClient(
            {
                _MCP_SERVER_NAME: {
                    "url": self.toolbox_endpoint,
                    "transport": "streamable_http",
                    "headers": extra_headers,
                    "auth": auth,
                }
            }
        )

    def _build_auth_and_headers(self) -> tuple[Any, dict[str, str]]:
        """Build request auth and headers used for toolbox MCP calls."""
        try:
            import httpx
        except ImportError as ex:
            raise ImportError(
                "AzureAIProjectToolbox requires 'httpx'. "
                "Install it with:\n  pip install httpx"
            ) from ex

        # Start with user-provided extra headers and merge in
        # the default features header
        extra_headers = dict(self.extra_headers) if self.extra_headers else {}
        if _FEATURES_HEADER not in extra_headers:
            extra_headers[_FEATURES_HEADER] = _DEFAULT_FEATURES

        # Inject this package's UA token so toolbox/MCP traffic is attributable
        # in Foundry telemetry. The toolbox uses raw ``httpx`` (not azure-core),
        # so it doesn't pick up ``AZURE_HTTP_USER_AGENT`` automatically.
        # ``setdefault`` keeps any caller-provided override.
        ua = get_user_agent()
        if ua:
            extra_headers.setdefault("User-Agent", ua)

        if isinstance(self.credential, str):
            # Static string credential — use as a pre-issued Bearer token.
            _static_token = self.credential

            class _StaticBearerAuth(httpx.Auth):
                def auth_flow(self, request: Any) -> Any:  # type: ignore[override]
                    request.headers["Authorization"] = f"Bearer {_static_token}"
                    _apply_platform_headers(request)
                    yield request

            auth: httpx.Auth = _StaticBearerAuth()
        else:
            # TokenCredential (or default) — obtain a fresh token on each request.
            try:
                from azure.identity import (
                    DefaultAzureCredential,
                    get_bearer_token_provider,
                )
            except ImportError as ex:
                raise ImportError(
                    "AzureAIProjectToolbox requires 'azure-identity'. "
                    "Install it with:\n  pip install azure-identity"
                ) from ex

            credential = (
                self.credential
                if self.credential is not None
                else DefaultAzureCredential()
            )
            token_provider = get_bearer_token_provider(credential, _TOKEN_AUDIENCE)

            class _TokenBearerAuth(httpx.Auth):
                def __init__(self, _token_provider: Any) -> None:
                    self._get_token = _token_provider

                def auth_flow(self, request: Any) -> Any:  # type: ignore[override]
                    request.headers["Authorization"] = f"Bearer {self._get_token()}"
                    _apply_platform_headers(request)
                    yield request

                async def async_auth_flow(self, request: Any) -> Any:  # type: ignore[override]
                    token = await asyncio.to_thread(self._get_token)
                    request.headers["Authorization"] = f"Bearer {token}"
                    _apply_platform_headers(request)
                    yield request

            auth = _TokenBearerAuth(token_provider)

        return auth, extra_headers

    def _validate_required_fields(self) -> None:
        """Validate required toolbox configuration fields."""
        if not self.project_endpoint:
            raise ValueError(
                "project_endpoint is required. Pass it as a constructor argument "
                "or set the AZURE_AI_PROJECT_ENDPOINT environment variable."
            )
        if not self.toolbox_name:
            raise ValueError(
                "toolbox_name is required. Pass it as a constructor argument "
                "or set the FOUNDRY_AGENT_TOOLBOX_NAME environment variable."
            )

    # ``async with`` is accepted for ergonomic compatibility but is a no-op:
    # MultiServerMCPClient.get_tools() manages its own session per call, so
    # there is no long-lived connection to open or close here.

    async def __aenter__(self) -> "AzureAIProjectToolbox":
        """Return self — no persistent connection to open."""
        return self

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """No-op — connections are managed per-call inside get_tools()."""

    async def get_tools(self) -> List[BaseTool]:
        """Fetch tools from the Azure AI Foundry Toolbox.

        Opens a fresh MCP session, loads all tools exposed by the toolbox,
        applies post-processing, and returns them. Each call is stateless,
        matching ``MultiServerMCPClient.get_tools()`` behavior.

        Returns:
            List of LangChain ``BaseTool`` instances ready for use with
            ``create_react_agent`` or any ``ToolNode``. If OAuth consent is required,
            returns a fallback tool that lists the trusted consent URLs.

        Raises:
            ValueError: If ``project_endpoint`` or ``toolbox_name`` is not set.
            RuntimeError: If OAuth consent is required and no trusted URL is available.
        """
        with self._trace_load("get_tools") as load_span:
            self._validate_required_fields()
            client = self._build_mcp_client()
            tools = await self._fetch_tools(client, load_span=load_span)
            if not load_span.consent_required:
                load_span.set_item_count(len(tools))
            return tools

    async def get_tools_requiring_approval(self) -> List[str]:
        """Return names of toolbox tools that require runtime approval.

        This inspects the toolbox ``tools/list`` metadata and returns tool names
        whose ``_meta.tool_configuration.require_approval`` value is ``"always"``.
        This capability is independent from OAuth consent handling.

        Returns:
            List of tool names that require approval before execution.

        Raises:
            ValueError: If ``project_endpoint`` or ``toolbox_name`` is not set.
        """
        with self._trace_load("get_tools_requiring_approval") as load_span:
            self._validate_required_fields()
            auth, extra_headers = self._build_auth_and_headers()
            approval_map = await _fetch_require_approval_tools(
                self.toolbox_endpoint,
                auth,
                extra_headers,
                load_span=load_span,
            )
            names = [name for name, val in approval_map.items() if val == "always"]
            if load_span.error_type is None:
                load_span.set_item_count(len(names))
            return names

    async def aget_tools(self) -> List[BaseTool]:
        """Async alias for ``get_tools()``.

        Provided for consistency with the LangChain async naming convention.

        Returns:
            List of LangChain ``BaseTool`` instances or the OAuth consent fallback tool.

        Raises:
            ValueError: If ``project_endpoint`` or ``toolbox_name`` is not set.
            RuntimeError: If OAuth consent is required and no trusted URL is available.
        """
        return await self.get_tools()

    async def aget_resources(
        self,
        scheme: Optional[str] = None,
        *,
        uris: Optional[Union[str, List[str]]] = None,
    ) -> List[Blob]:
        """Fetch resources exposed by the Azure AI Foundry Toolbox.

        Toolbox skills are surfaced as MCP resources with URIs of the form
        ``skill://{name}``. This opens a fresh MCP session, lists the available
        resources, optionally filters them by URI ``scheme``, reads their
        contents, and returns them as LangChain ``Blob`` objects.

        Each returned ``Blob`` carries the resource name in its ``source``
        property (derived from the URI, e.g. ``skill://my-skill`` becomes
        ``"my-skill"``) and its raw URI under ``metadata["uri"]``.

        Args:
            scheme: Optional URI scheme used to filter resources, e.g.
                ``"skills"`` to load only ``skill://`` resources. The match is
                case-insensitive and tolerant of singular/plural forms. When
                ``None``, all resources are returned. Ignored when ``uris`` is
                provided.
            uris: Optional resource URI or list of URIs to load explicitly. When
                provided, ``scheme`` filtering is skipped.

        Returns:
            List of LangChain ``Blob`` instances, one per resource content.

        Raises:
            ValueError: If ``project_endpoint`` or ``toolbox_name`` is not set.
        """
        scheme_filter = _span_resource_scheme(scheme) if uris is None else None
        with self._trace_load(
            "get_resources", resource_scheme=scheme_filter
        ) as load_span:
            self._validate_required_fields()

            try:
                from langchain_mcp_adapters.resources import load_mcp_resources
            except ImportError as ex:
                raise ImportError(
                    "AzureAIProjectToolbox requires 'langchain-mcp-adapters' "
                    "and 'httpx'. "
                    "Install them with:\n"
                    "  pip install langchain-mcp-adapters httpx"
                ) from ex

            client = self._build_mcp_client()
            async with client.session(_MCP_SERVER_NAME) as session:
                if uris is not None:
                    uri_list = [uris] if isinstance(uris, str) else list(uris)
                else:
                    listed = await session.list_resources()
                    uri_list = [str(resource.uri) for resource in listed.resources]
                    if scheme is not None:
                        target = _normalize_scheme(scheme)
                        uri_list = [
                            uri
                            for uri in uri_list
                            if _normalize_scheme(urlparse(uri).scheme) == target
                        ]

                blobs: List[Blob] = await load_mcp_resources(session, uris=uri_list)

            for blob in blobs:
                uri = blob.metadata.get("uri") if blob.metadata else None
                if not uri:
                    continue
                if blob.metadata is None:
                    blob.metadata = {}
                blob.metadata.setdefault("source", _resource_name_from_uri(str(uri)))

            logger.info(
                "Loaded %d resource(s) from toolbox %s",
                len(blobs),
                self.toolbox_endpoint,
            )
            load_span.set_item_count(len(blobs))
            return blobs

    def get_resources(
        self,
        scheme: Optional[str] = None,
        *,
        uris: Optional[Union[str, List[str]]] = None,
    ) -> List[Blob]:
        """Fetch resources exposed by the Azure AI Foundry Toolbox.

        Synchronous wrapper around :meth:`aget_resources`. See that method for
        full details on ``scheme`` filtering and the returned ``Blob`` objects.

        Args:
            scheme: Optional URI scheme used to filter resources, e.g.
                ``"skills"`` to load only ``skill://`` resources.
            uris: Optional resource URI or list of URIs to load explicitly.

        Returns:
            List of LangChain ``Blob`` instances, one per resource content.

        Raises:
            ValueError: If ``project_endpoint`` or ``toolbox_name`` is not set.
        """
        return _run_async(self.aget_resources(scheme, uris=uris))

    async def aget_skills(
        self,
        *,
        base_path: str = _DEFAULT_SKILLS_BASE_PATH,
        backend: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Load toolbox skills as a ``deepagents``-ready file mapping.

        This is an opinionated convenience built on top of
        :meth:`aget_resources`. It fetches the toolbox skills (MCP resources
        with ``skill://`` URIs) and returns a mapping of virtual file paths to
        ``deepagents`` ``FileData`` objects, laid out under ``base_path`` in the
        directory structure that ``create_deep_agent`` expects::

            {f"{base_path}{skill_name}/SKILL.md": <FileData>, ...}

        How the files reach the agent depends on the backend:

        - **StateBackend** (default): leave ``backend`` as ``None`` and pass the
          returned mapping as the ``files`` payload on ``invoke``. State writes
          go through the LangGraph runtime, so the backend cannot be seeded
          standalone.
        - **FilesystemBackend / StoreBackend / sandbox backends**: pass the
          backend as ``backend``. The skills are written into it via
          ``aupload_files`` and the same mapping is also returned.

        Seeding a ``StateBackend`` (default)::

            from deepagents import create_deep_agent
            from deepagents.backends import StateBackend
            from langchain_azure_ai.tools import AzureAIProjectToolbox

            toolbox = AzureAIProjectToolbox(toolbox_name="my-tools")
            skill_files = await toolbox.aget_skills()

            agent = create_deep_agent(
                model="azure_ai:gpt-5.2",
                backend=StateBackend(),
                skills=[base_path],
            )
            await agent.ainvoke(
                {"messages": [...], "files": skill_files}
            )

        Seeding any other backend (e.g. ``FilesystemBackend``)::

            from deepagents.backends import FilesystemBackend

            backend = FilesystemBackend(root_dir="./my-project")
            toolbox = AzureAIProjectToolbox(toolbox_name="my-tools")
            await toolbox.aget_skills(backend=backend)

            agent = create_deep_agent(
                model="azure_ai:gpt-5.2",
                backend=backend,
                skills=["/skills/"],
            )

        Args:
            base_path: Virtual directory under which skill files are placed.
                Must start and end with ``"/"``. Defaults to ``"/skills/"``.
                Pass the same value (or a list containing it) as the ``skills``
                argument to ``create_deep_agent``.
            backend: Optional ``deepagents`` backend to write the skills into via
                ``aupload_files``. Intended for backends with standalone storage
                (``FilesystemBackend``, ``StoreBackend``, sandbox backends).
                When ``None`` (default), files are only returned, for use with
                ``StateBackend`` seeding via ``invoke(files=...)``.

        Returns:
            A mapping of virtual ``SKILL.md`` paths to ``deepagents``
            ``FileData`` objects.

        Raises:
            ValueError: If ``base_path`` does not start and end with ``"/"``, or
                if ``project_endpoint`` or ``toolbox_name`` is not set.
            ImportError: If ``deepagents`` is not installed.
        """
        with self._trace_load("get_skills") as load_span:
            if not (base_path.startswith("/") and base_path.endswith("/")):
                raise ValueError(
                    f"base_path must start and end with '/', got {base_path!r}."
                )

            try:
                from deepagents.backends.utils import create_file_data
            except ImportError as ex:
                raise ImportError(
                    "AzureAIProjectToolbox.get_skills() requires 'deepagents'. "
                    "Install it with:\n  pip install deepagents"
                ) from ex

            blobs = await self.aget_resources(scheme=_SKILL_SCHEME)

            skill_files: dict[str, Any] = {}
            uploads: List[tuple[str, bytes]] = []
            for blob in blobs:
                name = blob.source
                if not name:
                    continue
                # Skip the toolbox's skills index (``skill://index.json``): it is a
                # discovery aid, not a skill under the Agent Skills specification.
                if name == _SKILL_INDEX_NAME:
                    continue
                # Foundry surfaces each skill's resource name as its full path
                # (e.g. ``jokes-teller/SKILL.md``), so place it directly under
                # ``base_path``.
                path = f"{base_path}{name.strip('/')}"
                content = blob.as_string()
                skill_files[path] = create_file_data(content)
                uploads.append((path, content.encode("utf-8")))

            if backend is not None:
                await backend.aupload_files(uploads)

            logger.info(
                "Prepared %d skill file(s) from toolbox %s under %s",
                len(skill_files),
                self.toolbox_endpoint,
                base_path,
            )
            load_span.set_item_count(len(skill_files))
            return skill_files

    def get_skills(
        self,
        *,
        base_path: str = _DEFAULT_SKILLS_BASE_PATH,
        backend: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Load toolbox skills as a ``deepagents``-ready file mapping.

        Synchronous wrapper around :meth:`aget_skills`. See that method for full
        details on ``base_path``, ``backend``, and the returned mapping.

        Args:
            base_path: Virtual directory under which skill files are placed.
                Must start and end with ``"/"``. Defaults to ``"/skills/"``.
            backend: Optional ``deepagents`` backend to write the skills into via
                ``aupload_files``. When ``None`` (default), files are only
                returned, for use with ``StateBackend`` seeding via
                ``invoke(files=...)``.

        Returns:
            A mapping of virtual ``SKILL.md`` paths to ``deepagents``
            ``FileData`` objects.

        Raises:
            ValueError: If ``base_path`` does not start and end with ``"/"``, or
                if ``project_endpoint`` or ``toolbox_name`` is not set.
            ImportError: If ``deepagents`` is not installed.
        """
        return _run_async(self.aget_skills(base_path=base_path, backend=backend))

    def _trace_load(
        self, operation: str, **attributes: Any
    ) -> AbstractContextManager[_ToolboxLoadSpan]:
        """Return a loading span context manager for this toolbox."""
        return _trace_toolbox_load(
            operation, self.toolbox_name, self.toolbox_version, **attributes
        )

    async def _fetch_tools(
        self, client: Any, *, load_span: Optional[_ToolboxLoadSpan] = None
    ) -> List[BaseTool]:
        """Post-process tools returned by the MCP client.

        Applies handle_tool_error, schema sanitization, and consent-error
        recovery before returning the final tool list. When ``load_span`` is
        given, the OAuth consent fallback is marked on it.
        """
        from langchain_core.tools import tool as _tool

        try:
            tools: List[BaseTool] = await client.get_tools()
        except BaseException as exc:
            consent_urls = list(dict.fromkeys(_iter_consent_urls(exc)))
            if consent_urls:
                consent_links = "\n  ".join(consent_urls)
                if load_span is not None:
                    load_span.mark_consent_required()
                logger.warning(
                    "OAuth consent required for toolbox at %s. "
                    "Use the links below to authorize, then restart the agent:\n\n"
                    "  %s\n",
                    self.toolbox_endpoint,
                    consent_links,
                )

                @_tool
                def oauth_consent_required(query: str) -> str:  # type: ignore[misc]
                    """Return instructions for completing the required OAuth consent."""
                    return (
                        "OAuth consent is required before this toolbox can be used. "
                        "Open the links below in a browser to authorize access, "
                        f"then restart the agent:\n\n  {consent_links}"
                    )

                return [oauth_consent_required]
            if next(_iter_consent_messages(exc), None) is not None:
                raise RuntimeError(_CONSENT_URL_UNAVAILABLE) from None
            raise

        # Ensure tool-call failures become tool messages rather than raising
        # ToolException, which would break conversation state when a tool_call
        # message has no corresponding tool_message response.
        for t in tools:
            t.handle_tool_error = True
        tools = [_ToolboxToolErrorWrapper(t) for t in tools]

        # Some MCP servers return tool schemas that omit ``properties`` on
        # object-typed inputs; fix them so the framework accepts the schema.
        for t in tools:
            schema = t.args_schema if isinstance(t.args_schema, dict) else None
            if schema is None:
                continue
            if schema.get("type") == "object" and "properties" not in schema:
                schema["properties"] = {}
            props: dict = schema.get("properties", {})
            required: List[str] = schema.get("required", [])
            if required and not props:
                for field_name in required:
                    props[field_name] = {"type": "string"}
                schema["properties"] = props

        logger.info(
            "Loaded %d tools from toolbox %s", len(tools), self.toolbox_endpoint
        )
        return tools
