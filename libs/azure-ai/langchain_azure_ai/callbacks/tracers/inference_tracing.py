"""OpenTelemetry tracer for LangChain/LangGraph inference aligned with GenAI spec.

This implementation emits spans for agent execution, model invocations, tool
calls, and retriever activity and records attributes in line with the
OpenTelemetry GenAI semantic conventions.  It supports simultaneous export to
Azure Monitor (when a connection string is supplied) and to any OTLP collector
configured via environment variables (for example::

    export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
    export OTEL_EXPORTER_OTLP_PROTOCOL=grpc

The tracer focuses on three design goals:

1.  Emit spec-compliant spans with the required/conditional GenAI attributes.
2.  Capture as much context as LangChain exposes (messages, tool schemas,
    model parameters, token usage) while allowing content redaction.
3.  Provide safe defaults that work across Azure OpenAI, public OpenAI,
    GitHub Models, Ollama, and other OpenAI-compatible deployments.

The module exports the ``AzureAIOpenTelemetryTracer`` callback handler.  Attach
an instance to LangChain run configs (for example in ``config["callbacks"]``)
to instrument your applications.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import logging
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass, field, is_dataclass
from inspect import signature
from threading import Lock
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
    cast,
)
from uuid import UUID

from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    GenerationChunk,
    LLMResult,
)

from langchain_azure_ai.utils.utils import get_service_endpoint_from_project

_TRACING_DEPENDENCY_ERROR_MESSAGE = (
    "Azure OpenTelemetry tracing requires the packages from "
    "'langchain-azure-ai[opentelemetry]' (including "
    "'azure-monitor-opentelemetry', 'opentelemetry-sdk', "
    "'opentelemetry-semantic-conventions', and "
    "'opentelemetry-semantic-conventions-ai'). Install them via:\n"
    "    pip install 'langchain-azure-ai[opentelemetry]'"
)
_DEFAULT_MAX_STATE_SIZE = 32768
_PACKAGE_NAME = "langchain-azure-ai"
try:
    _PACKAGE_VERSION = importlib.metadata.version(_PACKAGE_NAME)
except importlib.metadata.PackageNotFoundError:
    _PACKAGE_VERSION = "0.0.0"

try:  # pragma: no cover - imported lazily in production environments
    from azure.monitor.opentelemetry import configure_azure_monitor
    from opentelemetry import metrics as otel_metrics
    from opentelemetry import trace as otel_trace
    from opentelemetry.context import (
        attach,
        create_key,
        detach,
        get_current,
        get_value,
        set_value,
    )
    from opentelemetry.propagate import extract
    from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
        GEN_AI_AGENT_DESCRIPTION,
        GEN_AI_AGENT_ID,
        GEN_AI_AGENT_NAME,
        GEN_AI_CONVERSATION_ID,
        GEN_AI_DATA_SOURCE_ID,
        GEN_AI_INPUT_MESSAGES,
        GEN_AI_OPERATION_NAME,
        GEN_AI_OUTPUT_MESSAGES,
        GEN_AI_OUTPUT_TYPE,
        GEN_AI_PROVIDER_NAME,
        GEN_AI_REQUEST_CHOICE_COUNT,
        GEN_AI_REQUEST_ENCODING_FORMATS,
        GEN_AI_REQUEST_FREQUENCY_PENALTY,
        GEN_AI_REQUEST_MAX_TOKENS,
        GEN_AI_REQUEST_MODEL,
        GEN_AI_REQUEST_PRESENCE_PENALTY,
        GEN_AI_REQUEST_SEED,
        GEN_AI_REQUEST_STOP_SEQUENCES,
        GEN_AI_REQUEST_TEMPERATURE,
        GEN_AI_REQUEST_TOP_K,
        GEN_AI_REQUEST_TOP_P,
        GEN_AI_RESPONSE_FINISH_REASONS,
        GEN_AI_RESPONSE_ID,
        GEN_AI_RESPONSE_MODEL,
        GEN_AI_SYSTEM_INSTRUCTIONS,
        GEN_AI_TOKEN_TYPE,
        GEN_AI_TOOL_CALL_ARGUMENTS,
        GEN_AI_TOOL_CALL_ID,
        GEN_AI_TOOL_CALL_RESULT,
        GEN_AI_TOOL_DEFINITIONS,
        GEN_AI_TOOL_DESCRIPTION,
        GEN_AI_TOOL_NAME,
        GEN_AI_TOOL_TYPE,
        GEN_AI_USAGE_INPUT_TOKENS,
        GEN_AI_USAGE_OUTPUT_TOKENS,
    )
    from opentelemetry.semconv.schemas import Schemas
    from opentelemetry.trace import (
        Span,
        SpanKind,
        Status,
        StatusCode,
        get_current_span,
        set_span_in_context,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError(_TRACING_DEPENDENCY_ERROR_MESSAGE) from exc

LOGGER = logging.getLogger(__name__)
_DEBUG_THREAD_STACK = os.getenv("AZURE_TRACING_DEBUG_THREAD_STACK", "").lower() in {
    "1",
    "true",
    "yes",
}
if _DEBUG_THREAD_STACK:
    logging.basicConfig(level=logging.INFO)

_LANGGRAPH_GENERIC_NAME = "LangGraph"
_LANGGRAPH_START_NODE = "__start__"
_LANGGRAPH_MIDDLEWARE_PREFIX = "Middleware."
_TRACEPARENT_RUN_KEY = create_key("langchain_azure_ai.traceparent_run")


@dataclass
class _InheritedAgentContext:
    run_key: str
    span_context: Any
    token: Optional[Token[Optional[_InheritedAgentContext]]] = None
    origin_task: Optional[Any] = None
    parent_entry: Optional[_InheritedAgentContext] = None
    ended: bool = False
    reset_in_origin: bool = False
    deferred_reset: bool = False


# ContextVar that carries the parent agent span context across asyncio
# task boundaries.  When ``asyncio.create_task()`` copies contextvars the
# worker task inherits the planner's span context automatically, allowing
# the tracer to parent orphaned ``invoke_agent`` spans under the
# dispatching agent without requiring explicit ``traceparent`` headers.
# Storing the token and lifecycle flags directly on the entry ties cleanup
# lifetime to the Context itself and shares it across tracer instances.
_inherited_agent_context: ContextVar[Optional[_InheritedAgentContext]] = ContextVar(
    "_inherited_agent_context", default=None
)


def _current_asyncio_task() -> Optional[Any]:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


def _context_contains(target: _InheritedAgentContext) -> bool:
    entry: Any = _inherited_agent_context.get(None)
    while isinstance(entry, _InheritedAgentContext):
        if entry is target:
            return True
        token = entry.token
        if token is None:
            return False
        entry = token.old_value
    return False


def _unwind_ended_inherited_context(
    *,
    mark_reset_in_origin: bool,
    target: Optional[_InheritedAgentContext] = None,
) -> bool:
    """Reset contiguous ended entries from the top of the current Context.

    Entries beneath a still-live top entry are left in place so out-of-order
    endings (such as multiple tracer handlers on the same invocation) unwind
    strictly in LIFO order once the top entry finishes.  When *target* is
    provided, returns ``False`` if *target* is not present in the current
    Context's stack or cannot be reset from this Context.
    """
    if target is not None and not _context_contains(target):
        return False
    unwound = False
    while True:
        entry = _inherited_agent_context.get(None)
        if entry is None or not entry.ended:
            return True
        token = entry.token
        if token is None:
            return unwound
        try:
            _inherited_agent_context.reset(token)
        except (ValueError, RuntimeError):
            # This Context cannot reset a foreign token, which the origin
            # may already have consumed.
            return unwound
        entry.token = None
        if mark_reset_in_origin and not entry.deferred_reset:
            entry.reset_in_origin = True
        if target is None or entry is target:
            unwound = True


def _resolve_inherited_agent_context(
    *, exclude_run_key: Optional[str] = None
) -> Optional[_InheritedAgentContext]:
    """Return the nearest live or validly detached inherited agent context.

    Entries whose completion could not reset in the originating Context are
    ineligible as detached parents, even if a later unwind clears their tokens.
    """
    _unwind_ended_inherited_context(mark_reset_in_origin=False)
    entry = _inherited_agent_context.get(None)
    while entry is not None:
        if (
            not entry.ended or entry.reset_in_origin
        ) and entry.run_key != exclude_run_key:
            return entry
        entry = entry.parent_entry
    return None


class Attrs:
    """Semantic convention attribute names used throughout the tracer.

    Attributes sourced from the OpenTelemetry GenAI semantic conventions SDK
    (``opentelemetry.semconv._incubating.attributes.gen_ai_attributes``).
    Custom attributes not yet in the SDK are defined inline.
    """

    # --- GenAI SDK attributes ---
    PROVIDER_NAME = GEN_AI_PROVIDER_NAME
    OPERATION_NAME = GEN_AI_OPERATION_NAME
    REQUEST_MODEL = GEN_AI_REQUEST_MODEL
    REQUEST_MAX_TOKENS = GEN_AI_REQUEST_MAX_TOKENS
    REQUEST_TEMPERATURE = GEN_AI_REQUEST_TEMPERATURE
    REQUEST_TOP_P = GEN_AI_REQUEST_TOP_P
    REQUEST_TOP_K = GEN_AI_REQUEST_TOP_K
    REQUEST_STOP = GEN_AI_REQUEST_STOP_SEQUENCES
    REQUEST_FREQ_PENALTY = GEN_AI_REQUEST_FREQUENCY_PENALTY
    REQUEST_PRES_PENALTY = GEN_AI_REQUEST_PRESENCE_PENALTY
    REQUEST_CHOICE_COUNT = GEN_AI_REQUEST_CHOICE_COUNT
    REQUEST_SEED = GEN_AI_REQUEST_SEED
    REQUEST_ENCODING_FORMATS = GEN_AI_REQUEST_ENCODING_FORMATS
    RESPONSE_ID = GEN_AI_RESPONSE_ID
    RESPONSE_MODEL = GEN_AI_RESPONSE_MODEL
    RESPONSE_FINISH_REASONS = GEN_AI_RESPONSE_FINISH_REASONS
    USAGE_INPUT_TOKENS = GEN_AI_USAGE_INPUT_TOKENS
    USAGE_OUTPUT_TOKENS = GEN_AI_USAGE_OUTPUT_TOKENS
    TOKEN_TYPE = GEN_AI_TOKEN_TYPE
    INPUT_MESSAGES = GEN_AI_INPUT_MESSAGES
    OUTPUT_MESSAGES = GEN_AI_OUTPUT_MESSAGES
    SYSTEM_INSTRUCTIONS = GEN_AI_SYSTEM_INSTRUCTIONS
    OUTPUT_TYPE = GEN_AI_OUTPUT_TYPE
    TOOL_NAME = GEN_AI_TOOL_NAME
    TOOL_TYPE = GEN_AI_TOOL_TYPE
    TOOL_DESCRIPTION = GEN_AI_TOOL_DESCRIPTION
    TOOL_DEFINITIONS = GEN_AI_TOOL_DEFINITIONS
    TOOL_CALL_ID = GEN_AI_TOOL_CALL_ID
    TOOL_CALL_ARGUMENTS = GEN_AI_TOOL_CALL_ARGUMENTS
    TOOL_CALL_RESULT = GEN_AI_TOOL_CALL_RESULT
    DATA_SOURCE_ID = GEN_AI_DATA_SOURCE_ID
    AGENT_ID = GEN_AI_AGENT_ID
    AGENT_NAME = GEN_AI_AGENT_NAME
    AGENT_DESCRIPTION = GEN_AI_AGENT_DESCRIPTION
    CONVERSATION_ID = GEN_AI_CONVERSATION_ID

    # --- Custom / non-GenAI semconv attributes ---
    REQUEST_MAX_INPUT_TOKENS = "gen_ai.request.max_input_tokens"
    REQUEST_MAX_OUTPUT_TOKENS = "gen_ai.request.max_output_tokens"
    USAGE_TOTAL_TOKENS = "gen_ai.usage.total_tokens"
    SERVER_ADDRESS = "server.address"
    SERVER_PORT = "server.port"
    ERROR_TYPE = "error.type"
    RETRIEVER_RESULTS = "gen_ai.retriever.results"
    RETRIEVER_QUERY = "gen_ai.retriever.query"
    # Evaluation attributes (gen_ai.evaluation.*)
    EVALUATION_NAME = "gen_ai.evaluation.name"
    EVALUATION_SCORE_VALUE = "gen_ai.evaluation.score.value"
    EVALUATION_SCORE_LABEL = "gen_ai.evaluation.score.label"
    EVALUATION_EXPLANATION = "gen_ai.evaluation.explanation"
    EVALUATION_RESULT_EVENT = "gen_ai.evaluation.result"
    AGENT_STATE = "gen_ai.agent.state"
    AZURE_MONITOR_CUSTOM_EVENT_NAME = "microsoft.custom_event.name"

    # Optional vendor-specific attributes
    OPENAI_REQUEST_SERVICE_TIER = "openai.request.service_tier"
    OPENAI_RESPONSE_SERVICE_TIER = "openai.response.service_tier"
    OPENAI_RESPONSE_SYSTEM_FINGERPRINT = "openai.response.system_fingerprint"


def _as_json_attribute(value: Any) -> str:
    """Return a JSON string suitable for OpenTelemetry string attributes."""
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except Exception:  # pragma: no cover - defensive
        return json.dumps(str(value), ensure_ascii=False)


def _serialize_state(
    state: Any,
    *,
    record_content: bool,
    max_size: int,
) -> Optional[str]:
    """Serialize a LangGraph state dict for span attributes.

    Returns ``None`` if the state is empty or not dict-like.  When
    *record_content* is ``False``, values are replaced with type
    placeholders to avoid leaking sensitive data.
    """
    mapping = _to_mapping(state)
    if not mapping:
        return None
    if not record_content:
        mapping = {
            k: f"[{type(v).__name__}]" if not isinstance(v, str) else "[redacted]"
            for k, v in mapping.items()
        }
    try:
        serialized = json.dumps(mapping, default=str, ensure_ascii=False)
    except Exception:  # pragma: no cover - defensive
        return None
    if len(serialized) > max_size:
        suffix = "...[truncated]"
        if max_size <= 0:
            return ""
        if max_size <= len(suffix):
            return suffix[:max_size]
        serialized = serialized[: max_size - len(suffix)] + suffix
    return serialized


def _redact_text_content() -> dict[str, str]:
    return {"type": "text", "content": "[redacted]"}


def _message_role(message: Any) -> str:
    if isinstance(message, BaseMessage):
        # LangChain message types map to GenAI roles
        if isinstance(message, HumanMessage):
            return "user"
        if isinstance(message, ToolMessage):
            return "tool"
        if isinstance(message, AIMessage):
            return "assistant"
        return message.type
    if not isinstance(message, Mapping):
        return "user"
    role = message.get("role") or message.get("type")
    if role in {"human", "user"}:
        return "user"
    if role in {"ai", "assistant"}:
        return "assistant"
    if role == "tool":
        return "tool"
    if role == "system":
        return "system"
    return str(role or "user")


def _message_content(message: Any) -> Any:
    if isinstance(message, BaseMessage):
        return message.text
    if not isinstance(message, Mapping):
        return getattr(message, "content", None)
    return message.get("content")


def _coerce_content_to_text(content: Any) -> Optional[str]:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return " ".join(str(part) for part in content if part is not None)
    return str(content)


def _extract_tool_calls(
    message: Union[BaseMessage, dict[str, Any]],
) -> List[dict[str, Any]]:
    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        tool_calls = getattr(message, "tool_calls") or []
        if isinstance(tool_calls, list):
            return [tc for tc in tool_calls if isinstance(tc, dict)]
    elif isinstance(message, dict):
        tool_calls = message.get("tool_calls") or []
        if isinstance(tool_calls, list):
            return [tc for tc in tool_calls if isinstance(tc, dict)]
    return []


def _tool_call_id_from_message(
    message: Union[BaseMessage, dict[str, Any]],
) -> Optional[str]:
    if isinstance(message, ToolMessage):
        if getattr(message, "tool_call_id", None):
            return str(message.tool_call_id)
    if isinstance(message, dict):
        if message.get("tool_call_id"):
            return str(message["tool_call_id"])
    return None


def _collect_trace_headers(
    mapping: Optional[Mapping[str, Any]],
) -> Optional[dict[str, str]]:
    if not mapping:
        return None
    headers: dict[str, str] = {}
    for key, value in mapping.items():
        key_lower = str(key).lower()
        if key_lower in {"traceparent", "tracestate"} and value:
            headers[key_lower] = str(value)
    return headers or None


def _extract_trace_headers(container: Any) -> Optional[dict[str, str]]:
    mapping = _to_mapping(container)
    headers = _collect_trace_headers(mapping)
    if headers:
        return headers
    if not mapping:
        return None
    _NESTED_HEADER_KEYS = (
        "headers",
        "header",
        "http_headers",
        "request_headers",
        "metadata",
        "request",
    )
    for key in _NESTED_HEADER_KEYS:
        nested = mapping.get(key)
        nested_mapping = _to_mapping(nested) if nested is not None else None
        headers = _collect_trace_headers(nested_mapping)
        if headers:
            return headers
    return None


def _prepare_messages(
    raw_messages: Any,
    *,
    record_content: bool,
    include_roles: Optional[Iterable[str]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Return (formatted_messages_json, system_instructions_json)."""
    if not raw_messages:
        return None, None

    include_role_set = set(include_roles) if include_roles is not None else None

    if isinstance(raw_messages, dict):
        iterable: Sequence[Any] = raw_messages.get("messages") or []
    elif isinstance(raw_messages, (list, tuple)):
        if raw_messages and isinstance(raw_messages[0], (list, tuple)):
            iterable = [msg for thread in raw_messages for msg in thread]
        else:
            iterable = list(raw_messages)
    else:
        iterable = [raw_messages]

    formatted: List[dict[str, Any]] = []
    system_parts: List[dict[str, str]] = []

    for item in iterable:
        role = _message_role(item)
        content = _coerce_content_to_text(_message_content(item))

        if role == "system":
            if content:
                system_parts.append(
                    {
                        "type": "text",
                        "content": content if record_content else "[redacted]",
                    }
                )
            continue

        if include_role_set is not None and role not in include_role_set:
            continue

        parts: List[dict[str, Any]] = []

        if role in {"user", "assistant"} and content:
            parts.append(
                {
                    "type": "text",
                    "content": content if record_content else "[redacted]",
                }
            )

        if role == "tool":
            tool_result = content if record_content else "[redacted]"
            parts.append(
                {
                    "type": "tool_call_response",
                    "id": _tool_call_id_from_message(item),
                    "result": tool_result,
                }
            )

        tool_calls = _extract_tool_calls(item)
        for tc in tool_calls:
            arguments = tc.get("args") or tc.get("arguments")
            if arguments is None:
                arguments = {}
            tc_entry = {
                "type": "tool_call",
                "id": tc.get("id"),
                "name": tc.get("name"),
                "arguments": arguments if record_content else "[redacted]",
            }
            parts.append(tc_entry)

        if not parts:
            parts.append(_redact_text_content())

        formatted.append({"role": role, "parts": parts})

    formatted_json = _as_json_attribute(formatted) if formatted else None
    system_json = _as_json_attribute(system_parts) if system_parts else None
    return formatted_json, system_json


def _filter_assistant_output(formatted_messages: str) -> Optional[str]:
    try:
        messages = json.loads(formatted_messages)
    except Exception:
        return formatted_messages
    cleaned: List[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        text_parts = [
            part for part in msg.get("parts", []) if part.get("type") == "text"
        ]
        if not text_parts:
            continue
        cleaned.append({"role": "assistant", "parts": text_parts})
    if not cleaned:
        return None
    return _as_json_attribute(cleaned)


def _to_mapping(value: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return asdict(value)
        except Exception:
            return None
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(exclude_none=True)
        except TypeError:
            dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    dict_method = getattr(value, "dict", None)
    if callable(dict_method):
        try:
            dumped = dict_method(exclude_none=True)
        except TypeError:
            dumped = dict_method()
        if isinstance(dumped, Mapping):
            return dumped
    return None


def _unwrap_command_like(value: Any) -> tuple[Any, Optional[str]]:
    try:
        if hasattr(value, "update") and hasattr(value, "goto"):
            update = getattr(value, "update")
            goto = getattr(value, "goto")
            return update, str(goto) if goto else None
    except Exception:
        return value, None
    return value, None


def _extract_by_dot_path(container: Any, path: str) -> Any:
    current = container
    for segment in path.split("."):
        mapping = _to_mapping(current)
        if mapping is not None and segment in mapping:
            current = mapping[segment]
            continue
        if hasattr(current, segment):
            try:
                current = getattr(current, segment)
                continue
            except Exception:
                return None
        return None
    return current


def _effective_message_keys_paths(
    metadata: Mapping[str, Any] | None,
    default_keys: Sequence[str],
    default_paths: Sequence[str],
) -> tuple[Sequence[str], Sequence[str]]:
    keys: Sequence[str] = default_keys
    paths: Sequence[str] = default_paths
    if metadata and isinstance(metadata, Mapping):
        key_override = metadata.get("otel_messages_key")
        if isinstance(key_override, str):
            keys = (key_override,)
        else:
            keys_candidate = metadata.get("otel_messages_keys")
            try:
                if keys_candidate is not None and not isinstance(keys_candidate, str):
                    keys = tuple(str(k) for k in keys_candidate)
            except TypeError:
                keys = default_keys
        path_override = metadata.get("otel_messages_path")
        if isinstance(path_override, str):
            paths = (path_override,)
    return keys, paths


def _extract_messages_payload(
    container: Any, *, message_keys: Sequence[str], message_paths: Sequence[str]
) -> tuple[Any, Optional[str]]:
    unwrapped, goto = _unwrap_command_like(container)
    fallback_mapping: Optional[Mapping[str, Any]] = None
    for path in message_paths:
        value = _extract_by_dot_path(unwrapped, path)
        if value is not None:
            return value, goto
    mapping = _to_mapping(unwrapped)
    if mapping is not None:
        fallback_mapping = mapping
        for key in message_keys:
            if key in mapping:
                return mapping[key], goto
    for key in message_keys:
        if hasattr(unwrapped, key):
            try:
                return getattr(unwrapped, key), goto
            except Exception:
                continue
    if fallback_mapping is not None:
        return fallback_mapping, goto
    return unwrapped, goto


def _scrub_value(value: Any, record_content: bool) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if not record_content:
            return "[redacted]"
        stripped = value.strip()
        if stripped and stripped[0] in "{[":
            try:
                return json.loads(stripped)
            except Exception:
                pass
        return value
    if not record_content:
        return "[redacted]"
    if isinstance(value, BaseMessage):
        return {
            "type": value.type,
            "content": _coerce_content_to_text(value.content),
        }
    if isinstance(value, dict):
        return {k: _scrub_value(v, record_content) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_scrub_value(v, record_content) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return asdict(value)
        except Exception:  # pragma: no cover
            return str(value)
    return str(value)


def _serialise_tool_result(output: Any, record_content: bool) -> str:
    if isinstance(output, ToolMessage):
        data = {
            "name": getattr(output, "name", None),
            "tool_call_id": _tool_call_id_from_message(output),
            "content": _scrub_value(output.content, record_content),
        }
        return _as_json_attribute(data)
    if isinstance(output, BaseMessage):
        data = {
            "type": output.type,
            "content": _scrub_value(output.content, record_content),
        }
        return _as_json_attribute(data)
    scrubbed = _scrub_value(output, record_content)
    return _as_json_attribute(scrubbed)


def _format_tool_definitions(definitions: Optional[Iterable[Any]]) -> Optional[str]:
    if not definitions:
        return None
    return _as_json_attribute(list(definitions))


def _collect_tool_definitions(*candidates: Any) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for candidate in candidates:
        if not candidate:
            continue
        if isinstance(candidate, dict):
            iterable: Iterable[Any] = [candidate]
        elif isinstance(candidate, (list, tuple, set)):
            iterable = candidate
        else:
            continue
        for item in iterable:
            if not item or not isinstance(item, dict):
                continue
            marker = id(item)
            if marker in seen:
                continue
            seen.add(marker)
            collected.append(item)
    return collected


def _format_documents(
    documents: Optional[Sequence[Document]],
    *,
    record_content: bool,
) -> Optional[str]:
    if not documents:
        return None
    serialised: List[Dict[str, Any]] = []
    for doc in documents:
        entry: Dict[str, Any] = {"metadata": dict(doc.metadata)}
        if record_content:
            entry["content"] = doc.page_content
        serialised.append(entry)
    return _as_json_attribute(serialised)


def _first_non_empty(*values: Any) -> Optional[Any]:
    for value in values:
        if value:
            return value
    return None


def _candidate_from_serialized_id(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        for item in reversed(value):
            if item:
                return str(item)
    if value is not None:
        return str(value)
    return None


def _resolve_agent_name(
    *,
    serialized: Optional[dict[str, Any]],
    metadata: dict[str, Any],
    callback_kwargs: dict[str, Any],
    default: str,
) -> str:
    serialized = serialized or {}
    generic_markers = {"", _LANGGRAPH_GENERIC_NAME, default}

    # callback_kwargs["name"] is set explicitly by the caller (e.g.
    # LangGraph node invocation) and is the most specific signal.
    cb_name = callback_kwargs.get("name")
    if cb_name and str(cb_name).strip() not in generic_markers:
        return str(cb_name)

    # langgraph_node is per-node metadata and more specific than the
    # per-graph agent_name which is inherited by all children.
    langgraph_node = metadata.get("langgraph_node")
    if langgraph_node and str(langgraph_node).strip() not in generic_markers:
        return str(langgraph_node)

    # Fall through to agent_name, agent_type, etc.
    candidate = _first_non_empty(
        metadata.get("agent_name"),
        metadata.get("agent_type"),
    )
    resolved = str(candidate) if candidate else None

    if resolved is None or resolved.strip() in generic_markers:
        path = metadata.get("langgraph_path")
        if isinstance(path, (list, tuple)) and path:
            resolved = str(path[-1])

    if resolved is None or resolved.strip() in generic_markers:
        candidate_from_serialized = _candidate_from_serialized_id(
            serialized.get("id")
        ) or _candidate_from_serialized_id(serialized.get("name"))
        if candidate_from_serialized:
            resolved = candidate_from_serialized

    if resolved is None or resolved.strip() == "":
        resolved = default
    return resolved


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_usage_tokens(
    token_usage: Any,
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Return (input_tokens, output_tokens, total_tokens) from usage payloads."""

    def _lookup(keys: Sequence[str]) -> Optional[int]:
        for key in keys:
            if isinstance(token_usage, dict) and key in token_usage:
                return _coerce_int(token_usage[key])
            attr = getattr(token_usage, key, None)
            if attr is not None:
                return _coerce_int(attr)
        return None

    return (
        _lookup(
            (
                "prompt_tokens",
                "input_tokens",
                "inputTokens",
                "inputTokenCount",
                "promptTokenCount",
            )
        ),
        _lookup(
            (
                "completion_tokens",
                "output_tokens",
                "outputTokens",
                "outputTokenCount",
                "completionTokenCount",
            )
        ),
        _lookup(("total_tokens", "totalTokens", "totalTokenCount")),
    )


def _coerce_token_value(value: Any) -> Optional[int]:
    if isinstance(value, (list, tuple, set)):
        total = 0
        found = False
        for item in value:
            coerced = _coerce_token_value(item)
            if coerced is not None:
                total += coerced
                found = True
        return total if found else None
    if isinstance(value, Mapping):
        for key in (
            "value",
            "values",
            "count",
            "token_count",
            "tokenCount",
            "tokens",
            "total",
        ):
            if key in value:
                coerced = _coerce_token_value(value[key])
                if coerced is not None:
                    return coerced
        return None
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
        total = 0
        found = False
        for item in value:
            coerced = _coerce_token_value(item)
            if coerced is not None:
                total += coerced
                found = True
        return total if found else None
    return _coerce_int(value)


def _normalize_bedrock_usage_dict(
    usage: Any,
) -> Optional[dict[str, int]]:
    if not isinstance(usage, Mapping):
        return None
    normalized: dict[str, int] = {}
    key_variants = {
        "prompt_tokens": (
            "prompt_tokens",
            "input_tokens",
            "inputTokens",
            "inputTokenCount",
            "promptTokenCount",
        ),
        "completion_tokens": (
            "completion_tokens",
            "output_tokens",
            "outputTokens",
            "outputTokenCount",
            "completionTokenCount",
        ),
        "total_tokens": ("total_tokens", "totalTokens", "totalTokenCount"),
    }
    for target_key, variants in key_variants.items():
        for variant in variants:
            if variant in usage:
                value = _coerce_token_value(usage[variant])
                if value is not None:
                    normalized[target_key] = value
                    break
    if not normalized:
        return None
    if "total_tokens" not in normalized:
        input_tokens = normalized.get("prompt_tokens")
        output_tokens = normalized.get("completion_tokens")
        if input_tokens is not None or output_tokens is not None:
            normalized["total_tokens"] = (input_tokens or 0) + (output_tokens or 0)
    return normalized


def _normalize_bedrock_metrics(metrics: Any) -> Optional[dict[str, int]]:
    if not isinstance(metrics, Mapping):
        return None
    normalized: dict[str, int] = {}
    input_tokens = _coerce_token_value(metrics.get("inputTokenCount"))
    output_tokens = _coerce_token_value(metrics.get("outputTokenCount"))
    total_tokens = _coerce_token_value(metrics.get("totalTokenCount"))
    if input_tokens is not None:
        normalized["prompt_tokens"] = input_tokens
    if output_tokens is not None:
        normalized["completion_tokens"] = output_tokens
    if total_tokens is not None:
        normalized["total_tokens"] = total_tokens
    elif normalized:
        normalized["total_tokens"] = (normalized.get("prompt_tokens") or 0) + (
            normalized.get("completion_tokens") or 0
        )
    return normalized or None


def _usage_metadata_to_mapping(usage_metadata: Any) -> Optional[Mapping[str, Any]]:
    if usage_metadata is None:
        return None
    if isinstance(usage_metadata, Mapping):
        return usage_metadata
    dict_method = getattr(usage_metadata, "dict", None)
    if callable(dict_method):
        try:
            return dict_method(exclude_none=True)
        except TypeError:
            return dict_method()
    extracted: Dict[str, Any] = {}
    for attr in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
    ):
        value = getattr(usage_metadata, attr, None)
        if value is not None:
            extracted[attr] = value
    return extracted or None


def _collect_usage_from_generations(
    generations: Sequence[ChatGeneration],
) -> Optional[dict[str, int]]:
    for gen in generations:
        message = getattr(gen, "message", None)
        usage_metadata = getattr(message, "usage_metadata", None)
        mapping = _usage_metadata_to_mapping(usage_metadata)
        if mapping:
            normalized = _normalize_bedrock_usage_dict(mapping)
            if normalized:
                return normalized
        generation_info = getattr(gen, "generation_info", None)
        if isinstance(generation_info, Mapping):
            normalized = _normalize_bedrock_usage_dict(generation_info.get("usage"))
            if normalized:
                return normalized
            normalized = _normalize_bedrock_metrics(
                generation_info.get("amazon-bedrock-invocationMetrics")
            )
            if normalized:
                return normalized
    return None


def _extract_bedrock_usage(
    llm_output: Mapping[str, Any],
    generations: Sequence[ChatGeneration],
) -> Optional[dict[str, int]]:
    usage_candidates: List[Mapping[str, Any]] = []
    if isinstance(llm_output.get("usage"), Mapping):
        usage_candidates.append(llm_output["usage"])
    metrics = _normalize_bedrock_metrics(
        llm_output.get("amazon-bedrock-invocationMetrics")
    )
    if metrics:
        return metrics
    for container_key in (
        "response",
        "response_metadata",
        "additional_kwargs",
        "raw_response",
        "amazon_bedrock",
        "amazon-bedrock",
        "amazonBedrock",
    ):
        container = llm_output.get(container_key)
        if not isinstance(container, Mapping):
            continue
        nested_metrics = _normalize_bedrock_metrics(
            container.get("amazon-bedrock-invocationMetrics")
        )
        if nested_metrics:
            return nested_metrics
        nested_usage = container.get("usage")
        if isinstance(nested_usage, Mapping):
            usage_candidates.append(nested_usage)
    for candidate in usage_candidates:
        normalized = _normalize_bedrock_usage_dict(candidate)
        if normalized:
            return normalized
    return _collect_usage_from_generations(generations)


def _resolve_usage_from_llm_output(
    llm_output: Mapping[str, Any],
    generations: Sequence[ChatGeneration],
) -> tuple[
    Optional[int],
    Optional[int],
    Optional[int],
    Optional[dict[str, int]],
    bool,
]:
    """Return resolved token counts and optionally a normalized payload.

    The final boolean indicates whether the caller should attach the normalized
    payload back onto ``llm_output`` under ``token_usage``.
    """
    candidates: List[tuple[str, Any]] = []
    bedrock_usage = _extract_bedrock_usage(llm_output, generations)
    if bedrock_usage:
        candidates.append(("bedrock", bedrock_usage))
    if llm_output.get("token_usage"):
        candidates.append(("token_usage", llm_output["token_usage"]))
    if isinstance(llm_output.get("usage"), Mapping):
        candidates.append(("usage", llm_output["usage"]))

    for source, payload in candidates:
        (
            input_tokens,
            output_tokens,
            total_tokens,
        ) = _extract_usage_tokens(payload)
        if input_tokens is None and output_tokens is None and total_tokens is None:
            continue
        normalized: dict[str, int] = {}
        if input_tokens is not None:
            normalized["prompt_tokens"] = input_tokens
        if output_tokens is not None:
            normalized["completion_tokens"] = output_tokens
        if total_tokens is None and normalized:
            total_tokens = (input_tokens or 0) + (output_tokens or 0)
        if total_tokens is not None:
            normalized["total_tokens"] = total_tokens
        should_attach = source != "token_usage"
        return (
            input_tokens,
            output_tokens,
            total_tokens,
            normalized or None,
            should_attach,
        )

    return None, None, None, None, False


def _normalize_provider_name_value(value: Optional[str]) -> Optional[str]:
    """Normalize user-supplied provider_name strings to OTel GenAI spec values.

    Accepts friendly aliases like "azure_openai", "azure-openai", "openai" and
    returns the canonical OTel gen_ai.provider.name value
    (e.g., "azure.ai.openai").
    """
    if value is None:
        return None
    v = str(value).strip().lower()
    if not v:
        return None
    aliases = {
        "azure_openai": "azure.ai.openai",
        "azure-openai": "azure.ai.openai",
        "azureopenai": "azure.ai.openai",
        "azure": "azure.ai.openai",
        "azure.openai": "azure.ai.openai",
        "azure_ai_openai": "azure.ai.openai",
        "azure_ai_inference": "azure.ai.inference",
        "azure-ai-inference": "azure.ai.inference",
        "aws_bedrock": "aws.bedrock",
        "amazon_bedrock": "aws.bedrock",
        "bedrock": "aws.bedrock",
        "gcp_gemini": "gcp.gemini",
        "gcp_vertex_ai": "gcp.vertex_ai",
        "gcp_gen_ai": "gcp.gen_ai",
        "ibm_watsonx_ai": "ibm.watsonx.ai",
    }
    return aliases.get(v, v)


def _infer_provider_name(
    serialized: Optional[dict[str, Any]],
    metadata: Optional[dict[str, Any]],
    invocation_params: Optional[dict[str, Any]],
) -> Optional[str]:
    def _contains_bedrock(value: Any) -> bool:
        if isinstance(value, str):
            return "bedrock" in value.lower()
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return any(_contains_bedrock(item) for item in value)
        return False

    provider = (metadata or {}).get("ls_provider")
    if provider:
        provider = provider.lower()
        if provider in {"azure", "azure_openai", "azure-openai"}:
            return "azure.ai.openai"
        if provider in {"openai"}:
            return "openai"
        if provider in {"github"}:
            return "azure.ai.openai"
        if "bedrock" in provider or provider in {"amazon_bedrock", "aws_bedrock"}:
            return "aws.bedrock"
    if invocation_params:
        base_url = invocation_params.get("base_url")
        if isinstance(base_url, str):
            lowered = base_url.lower()
            if "azure" in lowered:
                return "azure.ai.openai"
            if "openai" in lowered:
                return "openai"
            if "ollama" in lowered:
                return "ollama"
            if "bedrock" in lowered or "amazonaws.com" in lowered:
                return "aws.bedrock"
        for key in ("endpoint_url", "service_url"):
            url = invocation_params.get(key)
            if isinstance(url, str) and "bedrock" in url.lower():
                return "aws.bedrock"
        provider_hint = invocation_params.get("provider") or invocation_params.get(
            "provider_name"
        )
        if isinstance(provider_hint, str) and "bedrock" in provider_hint.lower():
            return "aws.bedrock"
    if serialized:
        kwargs = serialized.get("kwargs", {})
        if kwargs.get("azure_endpoint") or kwargs.get("openai_api_base", "").endswith(
            ".azure.com"
        ):
            return "azure.ai.openai"
        identifier_candidates = [
            serialized.get("id"),
            serialized.get("name"),
            kwargs.get("_type"),
            kwargs.get("provider"),
        ]
        if any(_contains_bedrock(candidate) for candidate in identifier_candidates):
            return "aws.bedrock"
    return None


def _infer_base_url(
    serialized: Optional[dict[str, Any]],
    invocation_params: Optional[dict[str, Any]],
    metadata: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    base_url = None
    if invocation_params:
        base_url = _first_non_empty(
            invocation_params.get("base_url"),
            invocation_params.get("openai_api_base"),
            invocation_params.get("azure_endpoint"),
            invocation_params.get("endpoint"),
            invocation_params.get("endpoint_url"),
        )
    if not base_url and serialized:
        kwargs = serialized.get("kwargs") or {}
        if not isinstance(kwargs, dict):
            kwargs = {}
        base_url = _first_non_empty(
            kwargs.get("base_url"),
            kwargs.get("openai_api_base"),
            kwargs.get("azure_endpoint"),
            kwargs.get("endpoint"),
            kwargs.get("endpoint_url"),
        )
        if not base_url:
            client_kwargs = kwargs.get("client_kwargs") or kwargs.get("client") or {}
            if isinstance(client_kwargs, dict):
                base_url = _first_non_empty(
                    client_kwargs.get("base_url"),
                    client_kwargs.get("azure_endpoint"),
                )
    if not base_url and metadata:
        base_url = _first_non_empty(
            metadata.get("ls_server_address"),
            metadata.get("azure_endpoint"),
            metadata.get("openai_api_base"),
        )
    return base_url if isinstance(base_url, str) and base_url else None


def _infer_server_address(
    serialized: Optional[dict[str, Any]],
    invocation_params: Optional[dict[str, Any]],
    metadata: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    base_url = _infer_base_url(serialized, invocation_params, metadata)
    if not base_url:
        return None
    try:
        from urllib.parse import urlparse

        parsed = urlparse(base_url)
        return parsed.hostname or None
    except Exception:  # pragma: no cover
        return None


def _infer_server_port(
    serialized: Optional[dict[str, Any]],
    invocation_params: Optional[dict[str, Any]],
    metadata: Optional[dict[str, Any]] = None,
) -> Optional[int]:
    base_url = _infer_base_url(serialized, invocation_params, metadata)
    if not base_url:
        return None
    try:
        from urllib.parse import urlparse

        parsed = urlparse(base_url)
        if parsed.port:
            return parsed.port
    except Exception:  # pragma: no cover
        return None
    return None


def _resolve_connection_from_project(
    project_endpoint: Optional[str],
    credential: Optional[Any],
) -> Optional[str]:
    """Resolve Application Insights connection string from an Azure AI project."""
    if not project_endpoint:
        return None
    try:
        from azure.identity import DefaultAzureCredential
    except ImportError:
        LOGGER.warning(
            "azure-identity is required to resolve project endpoints. "
            "Install it or provide APPLICATION_INSIGHTS_CONNECTION_STRING."
        )
        return None
    resolved_credential = credential or DefaultAzureCredential()
    try:
        connection_string, _ = get_service_endpoint_from_project(
            project_endpoint, resolved_credential, "telemetry"
        )
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning(
            "Failed to resolve Application Insights connection string from project "
            "endpoint %s: %s",
            project_endpoint,
            exc,
        )
        return None
    if not connection_string:
        LOGGER.warning(
            "Project %s does not expose a telemetry connection string. "
            "Ensure tracing is enabled for the project.",
            project_endpoint,
        )
        return None
    return connection_string


def _tool_type_from_definition(defn: dict[str, Any]) -> Optional[str]:
    if not defn:
        return None
    if defn.get("type"):
        return str(defn["type"]).lower()
    function = defn.get("function")
    if isinstance(function, dict):
        return function.get("type") or "function"
    return None


_MODEL_OPERATIONS = frozenset({"chat", "text_completion"})


def _is_model_operation(operation: str) -> bool:
    return operation in _MODEL_OPERATIONS


def _span_existing_attributes(span: Any) -> Mapping[str, Any]:
    existing = getattr(span, "attributes", None)
    return existing if isinstance(existing, Mapping) else {}


def _is_conversation_id_suppressed(metadata: Mapping[str, Any]) -> bool:
    return Attrs.CONVERSATION_ID in metadata and metadata.get(
        Attrs.CONVERSATION_ID
    ) in (None, "")


def _build_gen_ai_metric_attributes(
    attributes: Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """Build base metric attributes dict from span attributes.

    Returns only the common dimensions. Callers add token_type / error_type
    on top of a shallow copy so the base dict can be cached per span.
    """
    provider_name = attributes.get(Attrs.PROVIDER_NAME)
    operation_name = attributes.get(Attrs.OPERATION_NAME)
    if provider_name is None or operation_name is None:
        return None

    metric_attributes: dict[str, Any] = {
        Attrs.PROVIDER_NAME: provider_name,
        Attrs.OPERATION_NAME: operation_name,
    }
    for attr_name in (
        Attrs.REQUEST_MODEL,
        Attrs.RESPONSE_MODEL,
        Attrs.SERVER_ADDRESS,
        Attrs.SERVER_PORT,
    ):
        value = attributes.get(attr_name)
        if value is not None:
            metric_attributes[attr_name] = value
    return metric_attributes


@dataclass
class _SpanRecord:
    run_id: str
    span: Span
    operation: str
    parent_run_id: Optional[str]
    attributes: Dict[str, Any] = field(default_factory=dict)
    stash: Dict[str, Any] = field(default_factory=dict)


class AzureAIOpenTelemetryTracer(BaseCallbackHandler):
    """LangChain callback handler that emits OpenTelemetry GenAI spans."""

    # All callback hooks perform in-memory OTel span/metric operations without
    # blocking I/O. Running inline preserves ContextVar propagation across
    # async tasks, avoids per-token thread-pool hops, and prevents
    # AsyncCallbackManager.on_llm_start from skipping non-inline handlers when
    # another inline handler is registered.
    run_inline: bool = True

    _azure_monitor_configured: bool = False
    _configure_lock: Lock = Lock()
    _schema_url: str = Schemas.V1_38_0.value

    def __init__(
        self,
        *,
        connection_string: Optional[str] = None,
        enable_content_recording: bool = True,
        project_endpoint: Optional[str] = None,
        credential: Optional[Any] = None,
        name: str = "AzureAIOpenTelemetryTracer",
        agent_id: Optional[str] = None,
        provider_name: Optional[str] = None,
        message_keys: Optional[Sequence[str]] = None,
        message_paths: Optional[Sequence[str]] = None,
        trace_all_langgraph_nodes: bool = False,
        ignore_start_node: bool = True,
        compat_create_agent_filtering: bool = True,
        auto_configure_azure_monitor: Optional[bool] = None,
        trace_state: Optional[bool] = None,
        max_state_size: Optional[int] = None,
        _prepare_messages_fn: Optional[
            Callable[..., tuple[Optional[str], Optional[str]]]
        ] = None,
    ) -> None:
        """Initialize tracer state and configure Azure Monitor if needed.

        Set *auto_configure_azure_monitor* to ``False`` when your application
        already configures Azure Monitor (or any other ``TracerProvider``) to
        avoid duplicate telemetry export.

        The following environment variables are recognized as fallbacks when
        the corresponding constructor argument is not provided:

        * ``OTEL_MESSAGE_KEYS`` – comma-separated list of state keys that
          hold messages (default ``messages``).
        * ``OTEL_MESSAGE_PATHS`` – comma-separated dotted paths for nested
          message locations (default empty).
        * ``OTEL_AUTO_CONFIGURE_AZURE_MONITOR`` – set to ``false`` to skip
          automatic Azure Monitor configuration (default ``true``).
        * ``OTEL_TRACE_LANGGRAPH_STATE`` – set to ``true`` to capture the
          full LangGraph state on each agent node span as
          ``gen_ai.agent.state`` (default ``false``).
        * ``OTEL_MAX_STATE_SIZE`` – maximum character length for serialized
          state (default ``32768``).
        """
        super().__init__()
        if _prepare_messages_fn is not None:
            expected_params = {"raw_messages", "record_content", "include_roles"}
            actual_params = set(signature(_prepare_messages_fn).parameters.keys())
            if not expected_params.issubset(actual_params):
                missing = expected_params - actual_params
                missing_str = ", ".join(sorted(missing))
                raise TypeError(
                    f"_prepare_messages_fn is missing required parameters: "
                    f"{missing_str}. Expected signature: "
                    f"(raw_messages, *, record_content, include_roles=None) "
                    f"-> tuple[Optional[str], Optional[str]]"
                )
        self._prepare_messages_fn = _prepare_messages_fn or _prepare_messages
        self._name = name
        self._default_agent_id = agent_id
        self._default_provider_name = _normalize_provider_name_value(provider_name)
        self._content_recording = enable_content_recording

        if message_keys is None:
            env_keys = os.getenv("OTEL_MESSAGE_KEYS")
            if env_keys:
                parsed_message_keys = tuple(
                    k.strip() for k in env_keys.split(",") if k.strip()
                )
                message_keys = parsed_message_keys or ("messages",)
            else:
                message_keys = ("messages",)
        self._message_keys = tuple(message_keys)

        if message_paths is None:
            env_paths = os.getenv("OTEL_MESSAGE_PATHS")
            message_paths = (
                tuple(p.strip() for p in env_paths.split(",") if p.strip())
                if env_paths
                else ()
            )
        self._message_paths = tuple(message_paths)

        self._trace_all_langgraph_nodes = trace_all_langgraph_nodes
        self._ignore_start_node = ignore_start_node
        self._compat_create_agent_filtering = compat_create_agent_filtering

        if trace_state is None:
            env_val = os.getenv("OTEL_TRACE_LANGGRAPH_STATE", "").lower()
            trace_state = env_val in {"1", "true", "yes", "on"}
        self._trace_state = trace_state

        resolved_max_state_size = max_state_size
        if resolved_max_state_size is None:
            resolved_max_state_size = _DEFAULT_MAX_STATE_SIZE
            env_max = os.getenv("OTEL_MAX_STATE_SIZE")
            if env_max:
                try:
                    resolved_max_state_size = int(env_max)
                except ValueError:
                    LOGGER.warning(
                        "Invalid OTEL_MAX_STATE_SIZE value %r; using max_state_size=%s",
                        env_max,
                        resolved_max_state_size,
                    )
        self._max_state_size = resolved_max_state_size

        if auto_configure_azure_monitor is None:
            env_val = os.getenv("OTEL_AUTO_CONFIGURE_AZURE_MONITOR", "").lower()
            auto_configure_azure_monitor = env_val not in {"0", "false", "no", "off"}

        if auto_configure_azure_monitor:
            if connection_string is None:
                connection_string = _resolve_connection_from_project(
                    project_endpoint, credential
                )
            if connection_string is None:
                connection_string = os.getenv("APPLICATION_INSIGHTS_CONNECTION_STRING")

            if connection_string:
                self._configure_azure_monitor(connection_string)

        # Obtain tracer/meter *after* configure so they use the real provider.
        self._tracer = otel_trace.get_tracer(name, schema_url=self._schema_url)
        self._meter = otel_metrics.get_meter(name, schema_url=self._schema_url)
        self._token_usage_histogram = self._meter.create_histogram(
            "gen_ai.client.token.usage",
            unit="{token}",
            description="Number of input and output tokens used.",
        )
        self._operation_duration_histogram = self._meter.create_histogram(
            "gen_ai.client.operation.duration",
            unit="s",
            description="GenAI operation duration.",
        )
        self._time_to_first_chunk_histogram = self._meter.create_histogram(
            "gen_ai.client.operation.time_to_first_chunk",
            unit="s",
            description="Time to receive the first chunk from a streaming response.",
        )
        self._time_per_output_chunk_histogram = self._meter.create_histogram(
            "gen_ai.client.operation.time_per_output_chunk",
            unit="s",
            description="Time between streaming output chunks after the first chunk.",
        )

        self._spans: Dict[str, _SpanRecord] = {}
        self._lock = (
            Lock()
        )  # Used for selected critical sections touching tracer state.
        self._ignored_runs: set[str] = set()
        self._run_parent_override: Dict[str, Optional[str]] = {}
        self._langgraph_root_by_thread: Dict[str, str] = {}
        self._agent_stack_by_thread: Dict[str, List[str]] = {}
        self._goto_parent_by_thread: Dict[str, List[str]] = {}
        self._suppressed_conversation_runs: set[str] = set()

    @contextmanager
    def _track_conversation_suppression(
        self, run_id: UUID, metadata: Mapping[str, Any]
    ) -> Iterator[None]:
        if not _is_conversation_id_suppressed(metadata):
            yield
            return
        run_key = str(run_id)
        with self._lock:
            self._suppressed_conversation_runs.add(run_key)
        try:
            yield
        finally:
            with self._lock:
                self._suppressed_conversation_runs.discard(run_key)

    @contextmanager
    def use_propagated_context(
        self,
        *,
        headers: Mapping[str, str] | None,
    ) -> Iterator[None]:
        """Temporarily adopt an upstream trace context extracted from headers.

        This enables scenarios where an HTTP ingress or orchestrator wants to
        ensure the LangGraph spans are correlated with the inbound trace.
        """
        with self._attach_propagated_context(headers):
            yield

    @contextmanager
    def _attach_propagated_context(
        self, headers: Mapping[str, str] | None, *, run_id: UUID | None = None
    ) -> Iterator[None]:
        if not headers:
            yield
            return
        try:
            ctx = extract(headers)
        except Exception:  # pragma: no cover - defensive
            LOGGER.debug(
                "Failed to extract OpenTelemetry context from headers; "
                "continuing without propagation.",
                exc_info=True,
            )
            yield
            return
        if run_id is not None and "traceparent" in headers:
            propagated_span = get_current_span(ctx)
            if propagated_span and propagated_span.get_span_context().is_valid:
                ctx = set_value(_TRACEPARENT_RUN_KEY, run_id, ctx)
        token = attach(ctx)
        try:
            yield
        finally:
            detach(token)

    def _should_ignore_agent_span(
        self,
        agent_name: Optional[str],
        parent_run_id: Optional[UUID],
        metadata: Optional[dict[str, Any]],
        callback_kwargs: Optional[dict[str, Any]],
    ) -> bool:
        metadata = metadata or {}
        node_name = metadata.get("langgraph_node")
        otel_trace_flag = metadata.get("otel_trace")
        if otel_trace_flag is not None:
            return not bool(otel_trace_flag)
        if self._trace_all_langgraph_nodes:
            if self._ignore_start_node and node_name == _LANGGRAPH_START_NODE:
                return True
            if agent_name and _LANGGRAPH_MIDDLEWARE_PREFIX in agent_name:
                return True
            if metadata.get("otel_agent_span") is False:
                return True
            return False
        if node_name == _LANGGRAPH_START_NODE:
            return True
        otel_flag = metadata.get("otel_agent_span")
        if otel_flag is not None:
            if otel_flag:
                return False
            return True
        if agent_name and _LANGGRAPH_MIDDLEWARE_PREFIX in agent_name:
            return True
        if not self._compat_create_agent_filtering:
            return False
        if parent_run_id is None:
            return False
        if metadata.get("agent_name"):
            return False
        if metadata.get("agent_type"):
            return False
        if agent_name == _LANGGRAPH_GENERIC_NAME:
            return False
        callback_name = str((callback_kwargs or {}).get("name") or "")
        node_label = str(node_name or "")
        if callback_name and node_label and callback_name == node_label:
            return True
        if (
            callback_name == "should_continue"
            and node_label
            and node_label != "coordinator"
        ):
            return True
        if callback_name == _LANGGRAPH_GENERIC_NAME and not metadata.get(
            "otel_agent_span"
        ):
            return True
        return False

    def _resolve_parent_id(self, parent_run_id: Optional[UUID]) -> Optional[str]:
        if parent_run_id is None:
            return None
        candidate: Optional[str] = str(parent_run_id)
        visited: set[str] = set()
        while candidate is not None:
            if candidate in visited:
                return None
            visited.add(candidate)
            if candidate in self._ignored_runs:
                candidate = self._run_parent_override.get(candidate)
                continue
            # Stop at the first non-ignored span — don't walk through
            # its parent override.  Walking further would flatten the
            # tree (e.g. tool/chat spans would skip past their worker
            # and land directly under the planner).
            return candidate
        return None

    def _nearest_invoke_agent_parent(self, record: _SpanRecord) -> Optional[str]:
        if record.operation == "invoke_agent":
            return record.run_id
        parent_key = record.parent_run_id or self._run_parent_override.get(
            record.run_id
        )
        visited: set[str] = set()
        while parent_key:
            if parent_key in visited:
                break
            visited.add(parent_key)
            parent_record = self._spans.get(parent_key)
            if not parent_record:
                break
            if parent_record.operation == "invoke_agent":
                return parent_record.run_id
            parent_key = parent_record.parent_run_id or self._run_parent_override.get(
                parent_record.run_id
            )
        return record.parent_run_id or record.run_id

    def _push_goto_parent(
        self,
        thread_key: Optional[str],
        parent_run_id: Optional[str],
    ) -> None:
        if not thread_key or not parent_run_id:
            return
        stack = self._goto_parent_by_thread.setdefault(str(thread_key), [])
        stack.append(parent_run_id)

    def _pop_goto_parent(self, thread_key: Optional[str]) -> Optional[str]:
        if not thread_key:
            return None
        stack = self._goto_parent_by_thread.get(str(thread_key))
        if not stack:
            return None
        parent_run_id = stack.pop()
        if not stack:
            self._goto_parent_by_thread.pop(str(thread_key), None)
        return parent_run_id

    def _update_parent_attribute(
        self,
        parent_key: Optional[str],
        attr: str,
        value: Any,
    ) -> None:
        if not parent_key or value is None:
            return
        parent_record = self._spans.get(parent_key)
        if not parent_record:
            return
        parent_record.span.set_attribute(attr, value)
        parent_record.attributes[attr] = value

    def _accumulate_usage_to_agent_spans(
        self,
        record: _SpanRecord,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        total_tokens: Optional[int],
    ) -> None:
        if input_tokens is None and output_tokens is None and total_tokens is None:
            return

        thread_key = record.stash.get("thread_id")
        parent_key = record.parent_run_id or self._run_parent_override.get(
            record.run_id
        )
        if not parent_key and thread_key:
            potential_parent = self._langgraph_root_by_thread.get(str(thread_key))
            if potential_parent and potential_parent != record.run_id:
                parent_key = potential_parent
        visited: set[str] = set()
        while parent_key:
            if parent_key in visited:
                break
            visited.add(parent_key)
            parent_record = self._spans.get(parent_key)
            if not parent_record:
                break

            if parent_record.operation == "invoke_agent":
                existing_input = _coerce_int(
                    parent_record.attributes.get(Attrs.USAGE_INPUT_TOKENS)
                )
                existing_output = _coerce_int(
                    parent_record.attributes.get(Attrs.USAGE_OUTPUT_TOKENS)
                )
                existing_total = _coerce_int(
                    parent_record.attributes.get(Attrs.USAGE_TOTAL_TOKENS)
                )

                updated_input: Optional[int] = existing_input
                delta_input: Optional[int] = None
                if input_tokens is not None:
                    updated_input = (existing_input or 0) + input_tokens
                    parent_record.attributes[Attrs.USAGE_INPUT_TOKENS] = updated_input
                    parent_record.span.set_attribute(
                        Attrs.USAGE_INPUT_TOKENS, updated_input
                    )
                    delta_input = input_tokens

                updated_output: Optional[int] = existing_output
                delta_output: Optional[int] = None
                if output_tokens is not None:
                    updated_output = (existing_output or 0) + output_tokens
                    parent_record.attributes[Attrs.USAGE_OUTPUT_TOKENS] = updated_output
                    parent_record.span.set_attribute(
                        Attrs.USAGE_OUTPUT_TOKENS, updated_output
                    )
                    delta_output = output_tokens

                updated_total: Optional[int]
                delta_total: Optional[int] = None
                if total_tokens is not None:
                    updated_total = (existing_total or 0) + total_tokens
                    delta_total = total_tokens
                else:
                    if updated_input is None and updated_output is None:
                        updated_total = existing_total
                    else:
                        inferred_total = (updated_input or 0) + (updated_output or 0)
                        if (
                            existing_total is not None
                            and inferred_total == existing_total
                        ):
                            updated_total = existing_total
                        else:
                            updated_total = inferred_total
                            delta_total = (
                                inferred_total - (existing_total or 0)
                                if existing_total is not None
                                else inferred_total
                            )

                if updated_total is not None:
                    parent_record.attributes[Attrs.USAGE_TOTAL_TOKENS] = updated_total
                    # gen_ai.usage.total_tokens is not in the OTel GenAI spec registry;
                    # kept only in internal attributes dict for bookkeeping/propagation,
                    # not emitted to the span.

                propagated_usage = parent_record.stash.setdefault(
                    "child_usage_propagated",
                    {"input": 0, "output": 0, "total": 0},
                )
                if delta_input:
                    propagated_usage["input"] = (
                        _coerce_int(propagated_usage.get("input")) or 0
                    ) + delta_input
                if delta_output:
                    propagated_usage["output"] = (
                        _coerce_int(propagated_usage.get("output")) or 0
                    ) + delta_output
                if delta_total:
                    propagated_usage["total"] = (
                        _coerce_int(propagated_usage.get("total")) or 0
                    ) + delta_total

            parent_key = parent_record.parent_run_id or self._run_parent_override.get(
                parent_record.run_id
            )
            if not parent_key and thread_key:
                potential_parent = self._langgraph_root_by_thread.get(str(thread_key))
                if potential_parent and potential_parent not in visited:
                    parent_key = potential_parent

    def _propagate_agent_usage_totals(self, record: _SpanRecord) -> None:
        if record.operation != "invoke_agent":
            return
        parent_key = record.parent_run_id or self._run_parent_override.get(
            record.run_id
        )
        if not parent_key:
            thread_key = record.stash.get("thread_id")
            if thread_key:
                potential_parent = self._langgraph_root_by_thread.get(str(thread_key))
                if potential_parent and potential_parent != record.run_id:
                    parent_key = potential_parent
        if not parent_key:
            return
        total_input = _coerce_int(record.attributes.get(Attrs.USAGE_INPUT_TOKENS))
        total_output = _coerce_int(record.attributes.get(Attrs.USAGE_OUTPUT_TOKENS))
        total_tokens = _coerce_int(record.attributes.get(Attrs.USAGE_TOTAL_TOKENS))

        propagated = record.stash.get("child_usage_propagated") or {}
        propagated_input = _coerce_int(propagated.get("input")) or 0
        propagated_output = _coerce_int(propagated.get("output")) or 0
        propagated_total = _coerce_int(propagated.get("total")) or 0

        delta_input: Optional[int] = None
        if total_input is not None:
            remaining_input = total_input - propagated_input
            if remaining_input > 0:
                delta_input = remaining_input

        delta_output: Optional[int] = None
        if total_output is not None:
            remaining_output = total_output - propagated_output
            if remaining_output > 0:
                delta_output = remaining_output

        delta_total: Optional[int] = None
        if total_tokens is not None:
            remaining_total = total_tokens - propagated_total
            if remaining_total > 0:
                delta_total = remaining_total
        else:
            if total_input is not None or total_output is not None:
                inferred_total = (total_input or 0) + (total_output or 0)
                remaining_total = inferred_total - propagated_total
                if remaining_total > 0:
                    delta_total = remaining_total

        if delta_input is None and delta_output is None and delta_total is None:
            return

        self._accumulate_usage_to_agent_spans(
            record, delta_input, delta_output, delta_total
        )

        record.stash["child_usage_propagated"] = {
            "input": total_input if total_input is not None else propagated_input,
            "output": total_output if total_output is not None else propagated_output,
            "total": (
                total_tokens
                if total_tokens is not None
                else (
                    (total_input or 0) + (total_output or 0)
                    if total_input is not None or total_output is not None
                    else propagated_total
                )
            ),
        }

    # ---------------------------------------------------------------------
    # BaseCallbackHandler overrides
    # ---------------------------------------------------------------------
    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Handle start of a chain/agent invocation.

        Creates an ``invoke_agent`` span when the chain represents a traced
        LangGraph node or agent.  Chains that are filtered out by
        ``_should_ignore_agent_span`` (internal routing, middleware, etc.) are
        recorded in ``_ignored_runs`` so that :meth:`on_chain_end` and
        :meth:`on_chain_error` skip them as well.

        When no LangChain parent is selected, a valid ``traceparent`` takes
        precedence over a parent inferred from the thread or task.

        Args:
            serialized: Serialized chain/agent descriptor containing class
                name, module, and identifier fields.
            inputs: The input dictionary passed to the chain.  Messages are
                extracted using *message_keys* / *message_paths*.
            run_id: Unique identifier for this run.
            parent_run_id: Run ID of the parent chain, if any.
            tags: Optional tags attached to this run.
            metadata: LangGraph/LangChain metadata dict.  Key fields include
                ``langgraph_node``, ``agent_name``, ``agent_id``,
                ``thread_id``, ``gen_ai.conversation.id`` (overrides
                ``thread_id`` when non-empty; pass ``None`` or ``""`` to omit
                ``gen_ai.conversation.id`` instead of falling back to
                ``thread_id`` while preserving any value stamped by a
                ``SpanProcessor``), ``otel_trace``, and ``otel_agent_span``.
            **kwargs: Additional LangChain callback keyword arguments
                (e.g. ``name``).
        """
        metadata = metadata or {}
        agent_hint = _first_non_empty(
            kwargs.get("name"),
            metadata.get("langgraph_node"),
            metadata.get("agent_name"),
            metadata.get("agent_type"),
        )
        run_key = str(run_id)
        parent_key = str(parent_run_id) if parent_run_id else None
        if self._should_ignore_agent_span(agent_hint, parent_run_id, metadata, kwargs):
            with self._lock:
                self._ignored_runs.add(run_key)
                self._run_parent_override[run_key] = parent_key
            return
        attributes: Dict[str, Any] = {
            Attrs.OPERATION_NAME: "invoke_agent",
        }
        resolved_agent_name = _resolve_agent_name(
            serialized=serialized,
            metadata=metadata,
            callback_kwargs=kwargs,
            default=self._name,
        )
        attributes[Attrs.AGENT_NAME] = resolved_agent_name
        node_label = metadata.get("langgraph_node")
        if node_label:
            attributes["metadata.langgraph_node"] = str(node_label)
        agent_id = metadata.get("agent_id")
        if agent_id is not None:
            attributes[Attrs.AGENT_ID] = str(agent_id)
        elif self._default_agent_id:
            attributes[Attrs.AGENT_ID] = self._default_agent_id
        agent_description = metadata.get("agent_description")
        if agent_description:
            attributes[Attrs.AGENT_DESCRIPTION] = str(agent_description)
        thread_identifier = _first_non_empty(
            metadata.get("thread_id"),
            metadata.get("session_id"),
            metadata.get("conversation_id"),
        )
        thread_key = str(thread_identifier) if thread_identifier else None
        path = metadata.get("langgraph_path")
        if path:
            attributes["metadata.langgraph_path"] = _as_json_attribute(path)
        for key in (
            Attrs.PROVIDER_NAME,
            Attrs.SERVER_ADDRESS,
            Attrs.SERVER_PORT,
            "service.name",
        ):
            value = metadata.get(key)
            if value is not None:
                attributes[key] = value
        for meta_key, meta_value in metadata.items():
            if meta_key.startswith("gen_ai."):
                if meta_key == Attrs.CONVERSATION_ID and (
                    meta_value is None or meta_value == ""
                ):
                    continue
                attributes[meta_key] = meta_value
        if Attrs.PROVIDER_NAME not in attributes and self._default_provider_name:
            attributes[Attrs.PROVIDER_NAME] = self._default_provider_name

        keys, paths = _effective_message_keys_paths(
            metadata, self._message_keys, self._message_paths
        )
        messages_payload, _ = _extract_messages_payload(
            inputs, message_keys=keys, message_paths=paths
        )
        formatted_messages, system_instr = self._prepare_messages_fn(
            messages_payload,
            record_content=self._content_recording,
            include_roles={"user", "assistant", "tool"},
        )
        if formatted_messages:
            attributes[Attrs.INPUT_MESSAGES] = formatted_messages
        if system_instr:
            attributes[Attrs.SYSTEM_INSTRUCTIONS] = system_instr

        if self._trace_state:
            state_json = _serialize_state(
                inputs,
                record_content=self._content_recording,
                max_size=self._max_state_size,
            )
            if state_json:
                attributes[Attrs.AGENT_STATE] = state_json

        trace_headers = (
            _extract_trace_headers(metadata)
            or _extract_trace_headers(inputs)
            or _extract_trace_headers(kwargs)
        )
        is_explicit_agent_span = bool(metadata.get("otel_agent_span"))
        is_agent_span = is_explicit_agent_span or self._trace_all_langgraph_nodes
        resolved_parent = self._resolve_parent_id(parent_run_id)
        parent_record = self._spans.get(resolved_parent) if resolved_parent else None
        if is_agent_span and trace_headers is None:
            should_override = resolved_parent is None
            if (
                parent_record
                and parent_record.operation == "invoke_agent"
                and parent_record.parent_run_id is None
            ):
                should_override = True
            if should_override:
                goto_parent = self._pop_goto_parent(thread_key)
                if goto_parent:
                    try:
                        parent_run_id = UUID(goto_parent)
                    except (ValueError, TypeError):
                        parent_run_id = None
                    resolved_parent = self._resolve_parent_id(parent_run_id)
                    parent_record = (
                        self._spans.get(resolved_parent) if resolved_parent else None
                    )
        effective_parent_run_id = parent_run_id
        original_resolved_parent = resolved_parent
        if (
            is_explicit_agent_span
            and parent_record
            and parent_record.operation == "invoke_agent"
            and parent_record.parent_run_id is None
        ):
            parent_agent_name = parent_record.attributes.get(Attrs.AGENT_NAME)
            if parent_agent_name != attributes.get(Attrs.AGENT_NAME):
                parent_override_key = parent_record.parent_run_id
                if parent_override_key:
                    try:
                        effective_parent_run_id = UUID(parent_override_key)
                    except (ValueError, TypeError):
                        effective_parent_run_id = None
                else:
                    effective_parent_run_id = None
                resolved_parent = self._resolve_parent_id(effective_parent_run_id)
                parent_record = (
                    self._spans.get(resolved_parent) if resolved_parent else None
                )

        span_name = f"invoke_agent {attributes[Attrs.AGENT_NAME]}"
        with (
            self._attach_propagated_context(trace_headers, run_id=run_id),
            self._track_conversation_suppression(run_id, metadata),
        ):
            self._start_span(
                run_id,
                span_name,
                operation="invoke_agent",
                kind=SpanKind.CLIENT,
                parent_run_id=effective_parent_run_id,
                attributes=attributes,
                thread_key=thread_key,
            )
        new_record = self._spans.get(run_key)
        allowed_sources = metadata.get("otel_agent_span_allowed")
        if new_record and allowed_sources is not None:
            if isinstance(allowed_sources, str):
                new_record.stash["allowed_agent_sources"] = {allowed_sources}
            else:
                try:
                    new_record.stash["allowed_agent_sources"] = set(allowed_sources)
                except TypeError:
                    LOGGER.debug(
                        "Ignoring non-iterable otel_agent_span_allowed metadata: %r",
                        allowed_sources,
                    )
        if (
            new_record
            and original_resolved_parent
            and (new_record.parent_run_id != original_resolved_parent)
        ):
            self._run_parent_override[run_key] = original_resolved_parent
        if formatted_messages:
            self._update_parent_attribute(
                resolved_parent, Attrs.INPUT_MESSAGES, formatted_messages
            )
        if system_instr:
            self._update_parent_attribute(
                resolved_parent, Attrs.SYSTEM_INSTRUCTIONS, system_instr
            )

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Handle completion of a chain/agent invocation.

        Closes the ``invoke_agent`` span started by :meth:`on_chain_start`,
        records output messages and GOTO routing metadata, propagates
        accumulated token usage to parent agent spans, and emits the final
        ``StatusCode.OK``.

        Args:
            outputs: The chain/agent output dictionary.  May contain messages
                under the keys configured via *message_keys* / *message_paths*,
                or be a LangGraph ``Command``-like object with a ``goto`` field.
            run_id: Unique identifier for this run (matches ``on_chain_start``).
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        run_key = str(run_id)
        if run_key in self._ignored_runs:
            with self._lock:
                self._ignored_runs.discard(run_key)
                self._run_parent_override.pop(run_key, None)
            return
        record = self._spans.get(run_key)
        if not record:
            return
        thread_key = record.stash.get("thread_id")
        outputs_payload, goto = _unwrap_command_like(outputs)
        if goto:
            record.span.set_attribute("metadata.langgraph.goto", goto)
            record.attributes["metadata.langgraph.goto"] = goto
            parent_for_goto = self._nearest_invoke_agent_parent(record)
            self._push_goto_parent(thread_key, parent_for_goto)
        try:
            keys = self._message_keys
            paths = self._message_paths
            messages_payload, _ = _extract_messages_payload(
                outputs_payload, message_keys=keys, message_paths=paths
            )
            formatted_messages, _ = self._prepare_messages_fn(
                messages_payload,
                record_content=self._content_recording,
                include_roles={"assistant"},
            )
            if formatted_messages:
                if record.operation == "invoke_agent":
                    cleaned = _filter_assistant_output(formatted_messages)
                    if cleaned:
                        record.span.set_attribute(Attrs.OUTPUT_MESSAGES, cleaned)
                else:
                    record.span.set_attribute(Attrs.OUTPUT_MESSAGES, formatted_messages)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.debug("Failed to serialise chain outputs: %s", exc, exc_info=True)

        if self._trace_state and record.operation == "invoke_agent":
            state_json = _serialize_state(
                outputs_payload,
                record_content=self._content_recording,
                max_size=self._max_state_size,
            )
            if state_json:
                record.attributes[Attrs.AGENT_STATE] = state_json
                record.span.set_attribute(Attrs.AGENT_STATE, state_json)

        record.span.set_status(Status(status_code=StatusCode.OK))
        self._propagate_agent_usage_totals(record)
        if (
            record.operation == "invoke_agent"
            and thread_key
            and self._langgraph_root_by_thread.get(str(thread_key)) == run_key
        ):
            self._langgraph_root_by_thread.pop(str(thread_key), None)
        self._end_span(run_id)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Handle errors raised during chain execution.

        Records the error type and message on the span, sets
        ``StatusCode.ERROR``, and propagates accumulated token usage before
        closing the span.

        Args:
            error: The exception that was raised.
            run_id: Unique identifier for this run.
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        run_key = str(run_id)
        if run_key in self._ignored_runs:
            with self._lock:
                self._ignored_runs.discard(run_key)
                self._run_parent_override.pop(run_key, None)
            return
        record = self._spans.get(run_key)
        thread_key = record.stash.get("thread_id") if record else None
        if record:
            self._propagate_agent_usage_totals(record)
        self._end_span(
            run_id,
            status=Status(StatusCode.ERROR, str(error)),
            error=error,
        )
        if (
            record
            and record.operation == "invoke_agent"
            and thread_key
            and self._langgraph_root_by_thread.get(str(thread_key)) == run_key
        ):
            self._langgraph_root_by_thread.pop(str(thread_key), None)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Record chat model start and create a ``chat`` span.

        Args:
            serialized: Serialized model descriptor with class and module info.
            messages: Nested list of chat messages sent to the model.
            run_id: Unique identifier for this LLM run.
            parent_run_id: Run ID of the parent chain, if any.
            tags: Optional tags attached to this run.
            metadata: Metadata dict with model configuration, provider hints,
                and ``invocation_params``.
            **kwargs: Additional keyword arguments including
                ``invocation_params``.
        """
        self._handle_model_start(
            serialized=serialized,
            inputs=messages,
            run_id=run_id,
            parent_run_id=parent_run_id,
            metadata=metadata,
            invocation_kwargs=kwargs,
            is_chat_model=True,
        )

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: Sequence[Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Record LLM (text-completion) start and create a ``text_completion`` span.

        Args:
            serialized: Serialized model descriptor.
            prompts: Sequence of text prompts sent to the model.
            run_id: Unique identifier for this LLM run.
            parent_run_id: Run ID of the parent chain, if any.
            tags: Optional tags attached to this run.
            metadata: Metadata dict with model configuration.
            **kwargs: Additional keyword arguments including
                ``invocation_params``.
        """
        self._handle_model_start(
            serialized=serialized,
            inputs=prompts,
            run_id=run_id,
            parent_run_id=parent_run_id,
            metadata=metadata,
            invocation_kwargs=kwargs,
            is_chat_model=False,
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Record LLM response attributes and finish the span.

        Extracts token usage (input/output/total), response model name,
        finish reason, tool calls, and assistant messages from the
        ``LLMResult``.  Token counts are propagated to parent agent spans
        for aggregated usage reporting.

        Args:
            response: The ``LLMResult`` containing generations and
                ``llm_output`` with token usage and model metadata.
            run_id: Unique identifier for this LLM run.
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        record = self._spans.get(str(run_id))
        if not record:
            return

        generations = cast(
            Sequence[Sequence[ChatGeneration]], response.generations or []
        )
        chat_generations: List[ChatGeneration] = []
        if generations:
            chat_generations = [gen for thread in generations for gen in thread]

        if chat_generations:
            messages = [
                gen.message for gen in chat_generations if getattr(gen, "message", None)
            ]
            formatted, _ = _prepare_messages(
                messages,
                record_content=self._content_recording,
                include_roles={"assistant"},
            )
            if formatted:
                record.span.set_attribute(Attrs.OUTPUT_MESSAGES, formatted)
                output_type = "text"
                try:
                    parsed = json.loads(formatted)
                    if any(
                        part.get("type") == "tool_call"
                        for msg in parsed
                        for part in msg.get("parts", [])
                    ):
                        output_type = "json"
                except Exception:  # pragma: no cover
                    LOGGER.debug(
                        "Failed to inspect output message for tool calls", exc_info=True
                    )
                record.span.set_attribute(Attrs.OUTPUT_TYPE, output_type)

        finish_reasons: List[str] = []
        for gen in chat_generations:
            info = getattr(gen, "generation_info", {}) or {}
            if info.get("finish_reason"):
                finish_reasons.append(info["finish_reason"])
        if finish_reasons:
            record.span.set_attribute(
                Attrs.RESPONSE_FINISH_REASONS, _as_json_attribute(finish_reasons)
            )

        llm_output_raw = getattr(response, "llm_output", {}) or {}
        llm_output = llm_output_raw if isinstance(llm_output_raw, Mapping) else {}
        (
            input_tokens,
            output_tokens,
            total_tokens,
            normalized_usage,
            should_attach_usage,
        ) = _resolve_usage_from_llm_output(llm_output, chat_generations)
        if normalized_usage and should_attach_usage:
            try:
                if hasattr(llm_output_raw, "__setitem__"):
                    llm_output_raw["token_usage"] = dict(normalized_usage)
                elif hasattr(llm_output_raw, "__dict__"):
                    setattr(llm_output_raw, "token_usage", dict(normalized_usage))
            except Exception:  # pragma: no cover - defensive
                LOGGER.debug(
                    "Failed to attach normalized usage to llm_output", exc_info=True
                )
        if (
            input_tokens is not None
            or output_tokens is not None
            or total_tokens is not None
        ):
            if input_tokens is not None:
                record.span.set_attribute(Attrs.USAGE_INPUT_TOKENS, input_tokens)
                record.attributes[Attrs.USAGE_INPUT_TOKENS] = input_tokens
            if output_tokens is not None:
                record.span.set_attribute(Attrs.USAGE_OUTPUT_TOKENS, output_tokens)
                record.attributes[Attrs.USAGE_OUTPUT_TOKENS] = output_tokens
            if total_tokens is None and (
                input_tokens is not None or output_tokens is not None
            ):
                total_tokens = (input_tokens or 0) + (output_tokens or 0)
            # gen_ai.usage.total_tokens is NOT in the OTel GenAI spec registry —
            # only input_tokens and output_tokens are emitted as span attributes.
            # total_tokens is still computed above and used internally for
            # _accumulate_usage_to_agent_spans, but not set on the span.
            self._accumulate_usage_to_agent_spans(
                record, input_tokens, output_tokens, total_tokens
            )
        # Resolve the response id. Depending on the LangChain code path the id is
        # exposed in different places:
        #   - Chat Completions API: LLMResult.llm_output["id"]
        #   - Responses API: AIMessage.response_metadata["id"]
        # Fall back to the message metadata so the attribute is emitted in both
        # cases (see issue #655).
        response_id: Any = llm_output.get("id")
        if not response_id:
            for gen in chat_generations:
                message = getattr(gen, "message", None)
                metadata = getattr(message, "response_metadata", None)
                if isinstance(metadata, Mapping):
                    response_id = metadata.get("id")
                    if response_id:
                        break
        if response_id:
            record.span.set_attribute(Attrs.RESPONSE_ID, str(response_id))
        if "model_name" in llm_output:
            record.span.set_attribute(Attrs.RESPONSE_MODEL, llm_output["model_name"])
            record.attributes[Attrs.RESPONSE_MODEL] = llm_output["model_name"]
            # If request.model was not set at start time (some LangChain providers
            # don't expose it in serialized/invocation_params), fall back to the
            # response model so the openai-based inference spec requirement is met.
            if not record.attributes.get(Attrs.REQUEST_MODEL):
                record.span.set_attribute(Attrs.REQUEST_MODEL, llm_output["model_name"])
                record.attributes[Attrs.REQUEST_MODEL] = llm_output["model_name"]
            record.stash.pop("_metric_attrs_cache", None)
        if llm_output.get("system_fingerprint"):
            record.span.set_attribute(
                Attrs.OPENAI_RESPONSE_SYSTEM_FINGERPRINT,
                llm_output["system_fingerprint"],
            )
        if llm_output.get("service_tier"):
            record.span.set_attribute(
                Attrs.OPENAI_RESPONSE_SERVICE_TIER, llm_output["service_tier"]
            )

        self._record_token_usage_metric(record, input_tokens, token_type="input")
        self._record_token_usage_metric(record, output_tokens, token_type="output")

        model_name = llm_output.get("model_name") or record.attributes.get(
            Attrs.REQUEST_MODEL
        )
        if model_name:
            record.span.update_name(f"{record.operation} {model_name}")

        record.span.set_status(Status(StatusCode.OK))
        self._end_span(run_id)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Mark the LLM span as errored and close it.

        Args:
            error: The exception that was raised during model invocation.
            run_id: Unique identifier for this LLM run.
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        self._end_span(
            run_id,
            status=Status(StatusCode.ERROR, str(error)),
            error=error,
        )

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Record streaming chunk timing metrics without mutating span events.

        Updates the ``time_to_first_chunk`` histogram on the first token and
        ``time_per_output_chunk`` on subsequent tokens.  No span events or
        attributes are written here — the final response is recorded in
        :meth:`on_llm_end`.

        Args:
            token: The streaming token payload.
            chunk: The generation chunk, when provided by LangChain.
            run_id: Unique identifier for this LLM run.
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        record = self._spans.get(str(run_id))
        if not record or not _is_model_operation(record.operation):
            return
        started_at = cast(Optional[float], record.stash.get("started_at"))
        if started_at is None:
            return
        now = time.perf_counter()
        last_chunk_at = cast(Optional[float], record.stash.get("last_chunk_at"))
        if last_chunk_at is None:
            self._record_histogram_metric(
                self._time_to_first_chunk_histogram,
                now - started_at,
                record,
            )
        else:
            self._record_histogram_metric(
                self._time_per_output_chunk_histogram,
                now - last_chunk_at,
                record,
            )
        record.stash["last_chunk_at"] = now

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        metadata: Optional[dict[str, Any]] = None,
        inputs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Create a span representing tool execution.

        Records the tool name, description, type, and input arguments.
        When content recording is enabled, tool call arguments are included
        in the span attributes.

        Args:
            serialized: Serialized tool descriptor with ``name`` and
                ``description`` fields.
            input_str: String representation of the tool input.
            run_id: Unique identifier for this tool run.
            parent_run_id: Run ID of the parent chain/agent.
            metadata: Metadata dict with ``thread_id``, ``tool_name``, etc.
            inputs: Structured tool input dictionary (when available).
            **kwargs: Additional keyword arguments including ``name``.
        """
        metadata = metadata or {}
        resolved_parent = self._resolve_parent_id(parent_run_id)
        thread_identifier = _first_non_empty(
            metadata.get("thread_id"),
            metadata.get("session_id"),
            metadata.get("conversation_id"),
        )
        thread_key = str(thread_identifier) if thread_identifier else None
        tool_name = _first_non_empty(
            serialized.get("name"),
            metadata.get("tool_name"),
            kwargs.get("name"),
        )
        attributes = {
            Attrs.OPERATION_NAME: "execute_tool",
            Attrs.TOOL_NAME: tool_name or "tool",
        }
        if serialized.get("description"):
            attributes[Attrs.TOOL_DESCRIPTION] = serialized["description"]
        tool_type = _tool_type_from_definition(serialized)
        if tool_type:
            attributes[Attrs.TOOL_TYPE] = tool_type
        tool_id = (
            (inputs or {}).get("tool_call_id")
            or metadata.get("tool_call_id")
            or (kwargs.get("tool_call_id") if isinstance(kwargs, dict) else None)
            or str(run_id)
        )
        if tool_id:
            attributes[Attrs.TOOL_CALL_ID] = str(tool_id)
        if inputs:
            attributes[Attrs.TOOL_CALL_ARGUMENTS] = _as_json_attribute(
                _scrub_value(inputs, self._content_recording)
            )
        elif input_str:
            attributes[Attrs.TOOL_CALL_ARGUMENTS] = (
                input_str if self._content_recording else "[redacted]"
            )
        parent_provider = None
        if resolved_parent and resolved_parent in self._spans:
            parent_provider = self._spans[resolved_parent].attributes.get(
                Attrs.PROVIDER_NAME
            )
        if parent_provider:
            attributes[Attrs.PROVIDER_NAME] = parent_provider
        elif self._default_provider_name:
            attributes[Attrs.PROVIDER_NAME] = self._default_provider_name
        explicit_conv_id = metadata.get(Attrs.CONVERSATION_ID)
        if explicit_conv_id is not None and explicit_conv_id != "":
            attributes[Attrs.CONVERSATION_ID] = explicit_conv_id

        with self._track_conversation_suppression(run_id, metadata):
            self._start_span(
                run_id,
                name=f"execute_tool {tool_name}" if tool_name else "execute_tool",
                operation="execute_tool",
                kind=SpanKind.INTERNAL,
                parent_run_id=parent_run_id,
                attributes=attributes,
                thread_key=thread_key,
            )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Finalize a tool span with results and close it.

        Records the tool output.  If the output is a LangGraph
        ``Command``-like object, GOTO routing metadata is also captured.
        A ``ToolMessage`` with ``status="error"`` marks the span as failed,
        using ``error.type="_OTHER"`` because the original exception type
        is unavailable.

        Args:
            output: The tool result (string, dict, ``ToolMessage``, or
                ``Command``-like).
            run_id: Unique identifier for this tool run.
            parent_run_id: Run ID of the parent chain/agent.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        record = self._spans.get(str(run_id))
        if not record:
            return
        if output is not None:
            unwrapped, goto = _unwrap_command_like(output)
            if goto:
                record.span.set_attribute("metadata.langgraph.goto", goto)
                record.attributes["metadata.langgraph.goto"] = goto
                parent_for_goto = self._nearest_invoke_agent_parent(record)
                self._push_goto_parent(record.stash.get("thread_id"), parent_for_goto)
            record.span.set_attribute(
                Attrs.TOOL_CALL_RESULT,
                _serialise_tool_result(unwrapped, self._content_recording),
            )
        status = StatusCode.OK
        if isinstance(output, ToolMessage) and output.status == "error":
            status = StatusCode.ERROR
            record.span.set_attribute(Attrs.ERROR_TYPE, "_OTHER")
            record.attributes[Attrs.ERROR_TYPE] = "_OTHER"
        record.span.set_status(Status(status))
        self._end_span(run_id)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Mark a tool span as errored and close it.

        Args:
            error: The exception that was raised during tool execution.
            run_id: Unique identifier for this tool run.
            parent_run_id: Run ID of the parent chain/agent.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        self._end_span(
            run_id,
            status=Status(StatusCode.ERROR, str(error)),
            error=error,
        )

    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Cache tool context emitted from agent actions.

        ``AgentAction`` is emitted before tool execution.  This method stores
        the tool name, input, and log in the parent agent span's stash so that
        subsequent :meth:`on_tool_start` calls can include richer context.

        Args:
            action: The ``AgentAction`` containing tool name, input, and log.
            run_id: Unique identifier for this run.
            parent_run_id: Run ID of the parent agent.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        # AgentAction is emitted before tool execution; store arguments so that
        # subsequent tool spans can include more context.
        resolved_parent = self._resolve_parent_id(parent_run_id)
        record = self._spans.get(resolved_parent) if resolved_parent else None
        if record is not None:
            record.stash.setdefault("pending_actions", {})[str(run_id)] = {
                "tool": action.tool,
                "tool_input": action.tool_input,
                "log": action.log,
            }
            last_chat = record.stash.get("last_chat_run")
            if last_chat:
                self._run_parent_override[str(run_id)] = last_chat

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Close an agent span, record outputs, and propagate token usage.

        Args:
            finish: The ``AgentFinish`` containing return values.
            run_id: Unique identifier for this run.
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        record = self._spans.get(str(run_id))
        if not record:
            return
        if finish.return_values:
            record.span.set_attribute(
                Attrs.OUTPUT_MESSAGES,
                _as_json_attribute(
                    _scrub_value(finish.return_values, self._content_recording)
                ),
            )
        record.span.set_status(Status(StatusCode.OK))
        self._propagate_agent_usage_totals(record)
        self._end_span(run_id)

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        metadata: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Start a retriever span.

        Creates an ``execute_tool`` span with ``tool_type=retriever`` and
        records the retriever query.

        Args:
            serialized: Serialized retriever descriptor with ``name`` and
                ``description``.  ``BaseRetriever`` passes ``None``.
            query: The retriever query string.
            run_id: Unique identifier for this retriever run.
            parent_run_id: Run ID of the parent chain, if any.
            metadata: Metadata dict with ``thread_id``, etc.
            **kwargs: Additional LangChain callback keyword arguments,
                including ``name``, which ``BaseRetriever`` sets to the run
                name or the retriever's class name.
        """
        metadata = metadata or {}
        serialized = serialized or {}
        retriever_name = (
            _first_non_empty(serialized.get("name"), kwargs.get("name")) or "retriever"
        )
        resolved_parent = self._resolve_parent_id(parent_run_id)
        thread_identifier = _first_non_empty(
            metadata.get("thread_id"),
            metadata.get("session_id"),
            metadata.get("conversation_id"),
        )
        thread_key = str(thread_identifier) if thread_identifier else None
        attributes = {
            Attrs.OPERATION_NAME: "execute_tool",
            Attrs.TOOL_NAME: retriever_name,
            Attrs.TOOL_DESCRIPTION: serialized.get("description", "retriever"),
            Attrs.TOOL_TYPE: "retriever",
            Attrs.RETRIEVER_QUERY: query if self._content_recording else "[redacted]",
        }
        parent_provider = None
        if resolved_parent and resolved_parent in self._spans:
            parent_provider = self._spans[resolved_parent].attributes.get(
                Attrs.PROVIDER_NAME
            )
        if parent_provider:
            attributes[Attrs.PROVIDER_NAME] = parent_provider
        explicit_conv_id = metadata.get(Attrs.CONVERSATION_ID)
        if explicit_conv_id is not None and explicit_conv_id != "":
            attributes[Attrs.CONVERSATION_ID] = explicit_conv_id
        with self._track_conversation_suppression(run_id, metadata):
            self._start_span(
                run_id,
                name=f"execute_tool {retriever_name}",
                operation="execute_tool",
                kind=SpanKind.INTERNAL,
                parent_run_id=parent_run_id,
                attributes=attributes,
                thread_key=thread_key,
            )

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Record retriever results and close the span.

        Formats retrieved documents and stores them as the
        ``gen_ai.retriever.results`` span attribute.

        Args:
            documents: Sequence of ``Document`` objects returned by the
                retriever.
            run_id: Unique identifier for this retriever run.
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        record = self._spans.get(str(run_id))
        if not record:
            return
        formatted = _format_documents(documents, record_content=self._content_recording)
        if formatted:
            record.span.set_attribute(Attrs.RETRIEVER_RESULTS, formatted)
            record.attributes[Attrs.RETRIEVER_RESULTS] = formatted
        record.span.set_status(Status(StatusCode.OK))
        self._end_span(run_id)

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Any:
        """Mark a retriever span as errored and close it.

        Args:
            error: The exception that was raised during retrieval.
            run_id: Unique identifier for this retriever run.
            parent_run_id: Run ID of the parent chain, if any.
            **kwargs: Additional LangChain callback keyword arguments.
        """
        self._end_span(
            run_id,
            status=Status(StatusCode.ERROR, str(error)),
            error=error,
        )

    def on_interrupt(self, event: Any) -> Any:
        """Ignore LangGraph graph interrupt events.

        Auto tracing injects this tracer into LangGraph's graph lifecycle
        callback manager, which dispatches ``on_interrupt`` to every handler.

        Args:
            event: The LangGraph ``GraphInterruptEvent``.
        """

    def on_resume(self, event: Any) -> Any:
        """Ignore LangGraph graph resume events.

        Auto tracing injects this tracer into LangGraph's graph lifecycle
        callback manager, which dispatches ``on_resume`` to every handler.

        Args:
            event: The LangGraph ``GraphResumeEvent``.
        """

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _record_histogram_metric(
        self,
        histogram: Any,
        value: Optional[float],
        record: _SpanRecord,
        *,
        token_type: Optional[str] = None,
        include_error_type: bool = False,
    ) -> None:
        if value is None or not _is_model_operation(record.operation):
            return
        # Use cached base metric attributes when available to avoid
        # rebuilding the dict on every streaming token.
        cached: Optional[dict[str, Any]] = record.stash.get("_metric_attrs_cache")
        if cached is None:
            cached = _build_gen_ai_metric_attributes(record.attributes)
            if cached is None:
                return
            record.stash["_metric_attrs_cache"] = cached
        metric_attributes = dict(cached)
        if include_error_type and record.attributes.get(Attrs.ERROR_TYPE) is not None:
            metric_attributes[Attrs.ERROR_TYPE] = record.attributes[Attrs.ERROR_TYPE]
        if token_type is not None:
            metric_attributes[Attrs.TOKEN_TYPE] = token_type
        histogram.record(max(value, 0.0), attributes=metric_attributes)

    def _record_token_usage_metric(
        self,
        record: _SpanRecord,
        tokens: Optional[int],
        *,
        token_type: str,
    ) -> None:
        if tokens is None:
            return
        self._record_histogram_metric(
            self._token_usage_histogram,
            float(tokens),
            record,
            token_type=token_type,
        )

    def _handle_model_start(
        self,
        *,
        serialized: dict[str, Any],
        inputs: Any,
        run_id: UUID,
        parent_run_id: Optional[UUID],
        metadata: Optional[dict[str, Any]],
        invocation_kwargs: dict[str, Any],
        is_chat_model: bool,
    ) -> None:
        invocation_params = invocation_kwargs.get("invocation_params") or {}
        metadata = metadata or {}
        thread_identifier = _first_non_empty(
            metadata.get("thread_id"),
            metadata.get("session_id"),
            metadata.get("conversation_id"),
        )
        thread_key = str(thread_identifier) if thread_identifier else None
        model_name = _first_non_empty(
            invocation_params.get("model"),
            invocation_params.get("model_name"),
            invocation_params.get("azure_deployment"),
            invocation_params.get("deployment_name"),
            invocation_params.get("deployment"),
            (serialized.get("kwargs", {}) or {}).get("model"),
            (serialized.get("kwargs", {}) or {}).get("model_name"),
            (serialized.get("kwargs", {}) or {}).get("azure_deployment"),
            (serialized.get("kwargs", {}) or {}).get("deployment_name"),
            (serialized.get("kwargs", {}) or {}).get("deployment"),
            metadata.get("ls_model_name"),
            metadata.get("model_name"),
            metadata.get("model"),
        )
        provider = _infer_provider_name(serialized, metadata, invocation_params)
        attributes: Dict[str, Any] = {
            Attrs.OPERATION_NAME: "chat" if is_chat_model else "text_completion",
        }
        if provider:
            attributes[Attrs.PROVIDER_NAME] = provider
        elif self._default_provider_name:
            attributes[Attrs.PROVIDER_NAME] = self._default_provider_name
        if model_name:
            attributes[Attrs.REQUEST_MODEL] = model_name

        for attr_name, key in [
            (Attrs.REQUEST_MAX_TOKENS, "max_tokens"),
            (Attrs.REQUEST_MAX_INPUT_TOKENS, "max_input_tokens"),
            (Attrs.REQUEST_MAX_OUTPUT_TOKENS, "max_output_tokens"),
            (Attrs.REQUEST_TEMPERATURE, "temperature"),
            (Attrs.REQUEST_TOP_P, "top_p"),
            (Attrs.REQUEST_TOP_K, "top_k"),
            (Attrs.REQUEST_FREQ_PENALTY, "frequency_penalty"),
            (Attrs.REQUEST_PRES_PENALTY, "presence_penalty"),
            (Attrs.REQUEST_CHOICE_COUNT, "n"),
            (Attrs.REQUEST_SEED, "seed"),
        ]:
            if key in invocation_params and invocation_params[key] is not None:
                attributes[attr_name] = invocation_params[key]

        if invocation_params.get("stop"):
            attributes[Attrs.REQUEST_STOP] = _as_json_attribute(
                invocation_params["stop"]
            )
        if invocation_params.get("response_format"):
            attributes[Attrs.REQUEST_ENCODING_FORMATS] = _as_json_attribute(
                invocation_params["response_format"]
            )

        formatted_input, system_instr = self._prepare_messages_fn(
            inputs,
            record_content=self._content_recording,
            include_roles={"user", "assistant", "tool"},
        )
        if formatted_input:
            attributes[Attrs.INPUT_MESSAGES] = formatted_input
        if system_instr:
            attributes[Attrs.SYSTEM_INSTRUCTIONS] = system_instr

        serialized_kwargs = serialized.get("kwargs") or {}
        if not isinstance(serialized_kwargs, dict):
            serialized_kwargs = {}
        tool_definitions = _collect_tool_definitions(
            invocation_params.get("tools"),
            invocation_params.get("functions"),
            invocation_kwargs.get("tools"),
            invocation_kwargs.get("functions"),
            serialized_kwargs.get("tools"),
            serialized_kwargs.get("functions"),
        )
        tool_definitions_json = None
        if tool_definitions:
            tool_definitions_json = _format_tool_definitions(tool_definitions)
            attributes[Attrs.TOOL_DEFINITIONS] = tool_definitions_json

        server_address = _infer_server_address(serialized, invocation_params, metadata)
        if server_address:
            attributes[Attrs.SERVER_ADDRESS] = server_address
        server_port = _infer_server_port(serialized, invocation_params, metadata)
        if server_port:
            attributes[Attrs.SERVER_PORT] = server_port

        service_tier = invocation_params.get("service_tier")
        if service_tier:
            attributes[Attrs.OPENAI_REQUEST_SERVICE_TIER] = service_tier
        explicit_conv_id = metadata.get(Attrs.CONVERSATION_ID)
        if explicit_conv_id is not None and explicit_conv_id != "":
            attributes[Attrs.CONVERSATION_ID] = explicit_conv_id

        operation_name = attributes[Attrs.OPERATION_NAME]
        span_name = f"{operation_name} {model_name}" if model_name else operation_name
        resolved_parent = self._resolve_parent_id(parent_run_id)
        with self._track_conversation_suppression(run_id, metadata):
            self._start_span(
                run_id,
                name=span_name,
                operation=attributes[Attrs.OPERATION_NAME],
                kind=SpanKind.CLIENT,
                parent_run_id=parent_run_id,
                attributes=attributes,
                thread_key=thread_key,
            )
        span_record = self._spans.get(str(run_id))  # noqa: F841 - used for future span mutations
        if provider:
            self._update_parent_attribute(
                resolved_parent, Attrs.PROVIDER_NAME, provider
            )
        if formatted_input:
            self._update_parent_attribute(
                resolved_parent, Attrs.INPUT_MESSAGES, formatted_input
            )
        if system_instr:
            self._update_parent_attribute(
                resolved_parent, Attrs.SYSTEM_INSTRUCTIONS, system_instr
            )
        if tool_definitions_json and resolved_parent:
            self._update_parent_attribute(
                resolved_parent, Attrs.TOOL_DEFINITIONS, tool_definitions_json
            )
        chat_run_key = str(run_id)
        if resolved_parent and resolved_parent in self._spans:
            self._spans[resolved_parent].stash["last_chat_run"] = chat_run_key

    def _start_span(
        self,
        run_id: UUID,
        name: str,
        *,
        operation: str,
        kind: SpanKind,
        parent_run_id: Optional[UUID],
        attributes: Optional[Dict[str, Any]] = None,
        thread_key: Optional[str] = None,
    ) -> None:
        run_key = str(run_id)
        resolved_parent_key = self._resolve_parent_id(parent_run_id)
        parent_context = None
        parent_record = None
        thread_str = str(thread_key) if thread_key else None
        stack = self._agent_stack_by_thread.get(thread_str) if thread_str else None
        parent_source = "explicit"
        if resolved_parent_key and resolved_parent_key in self._spans:
            parent_record = self._spans[resolved_parent_key]
            actual_parent_record = parent_record
            if (
                operation == "execute_tool"
                and parent_record.operation == "invoke_agent"
            ):
                last_chat = parent_record.stash.get("last_chat_run")
                if last_chat and last_chat in self._spans:
                    actual_parent_record = self._spans[last_chat]
                    resolved_parent_key = last_chat
            parent_context = set_span_in_context(actual_parent_record.span)
        elif get_value(_TRACEPARENT_RUN_KEY) == run_id:
            parent_context = get_current()
            parent_source = "traceparent"
        if resolved_parent_key is None and parent_context is None:
            fallback_key = None
            if thread_str:
                if operation == "invoke_agent":
                    if stack:
                        fallback_key = stack[-1]
                    else:
                        fallback_key = self._langgraph_root_by_thread.get(thread_str)
                else:
                    if stack:
                        fallback_key = stack[-1]
            if fallback_key == run_key:
                fallback_key = None
            if fallback_key and fallback_key in self._spans:
                parent_record = self._spans[fallback_key]
                resolved_parent_key = fallback_key
                parent_context = set_span_in_context(parent_record.span)
                parent_source = "stack"
            else:
                # Try inherited context from asyncio.create_task() before
                # falling through to the ambient OTel span.
                inherited = (
                    _resolve_inherited_agent_context(exclude_run_key=run_key)
                    if operation == "invoke_agent"
                    else None
                )
                if inherited is not None:
                    inherited_run_key = inherited.run_key
                    inherited_span_ctx = inherited.span_context
                    # If the parent span is still alive, use it directly.
                    if inherited_run_key in self._spans:
                        parent_record = self._spans[inherited_run_key]
                        resolved_parent_key = inherited_run_key
                        parent_context = set_span_in_context(parent_record.span)
                        parent_source = "contextvar"
                    elif inherited_span_ctx is not None:
                        # Parent already ended — link via its SpanContext.
                        from opentelemetry.trace import NonRecordingSpan

                        parent_context = set_span_in_context(
                            NonRecordingSpan(inherited_span_ctx)
                        )
                        parent_source = "contextvar_detached"

                if parent_source not in ("contextvar", "contextvar_detached"):
                    current_span = get_current_span()
                    if current_span and current_span.get_span_context().is_valid:
                        parent_context = set_span_in_context(current_span)
                        parent_source = "current"
                    else:
                        parent_source = "none"
        # Use the thread's latest agent only when the parent span isn't open.
        # Agents in parallel nodes share the thread's stack.
        if (
            operation != "invoke_agent"
            and stack
            and stack[-1] != run_key
            and stack[-1] in self._spans
            and resolved_parent_key not in self._spans
        ):
            resolved_parent_key = stack[-1]
            parent_record = self._spans[resolved_parent_key]
            parent_context = set_span_in_context(parent_record.span)
            parent_source = "stack_override"

        # Pass attributes to start_span for sampler input, then re-apply
        # them via set_attribute.  Some TracerProvider samplers (e.g. the
        # Azure Monitor distro's RateLimitedSampler) do not copy
        # user-provided attributes onto the span — only
        # ``SamplingResult.attributes`` are kept (OTel SDK behaviour).
        # Explicitly setting each attribute after creation guarantees they
        # survive regardless of the sampler implementation.
        resolved_attrs = dict(attributes) if attributes else {}
        parent_span_record = (
            self._spans.get(resolved_parent_key) if resolved_parent_key else None
        )
        with self._lock:
            suppress_conversation_id = run_key in self._suppressed_conversation_runs
        if (
            not suppress_conversation_id
            and Attrs.CONVERSATION_ID not in resolved_attrs
            and parent_span_record is not None
            and parent_span_record.stash.get("suppress_conversation_id")
        ):
            suppress_conversation_id = True
        if not suppress_conversation_id and Attrs.CONVERSATION_ID not in resolved_attrs:
            parent_conv_id = (
                parent_span_record.attributes.get(Attrs.CONVERSATION_ID)
                if parent_span_record is not None
                else None
            )
            if parent_conv_id:
                resolved_attrs[Attrs.CONVERSATION_ID] = parent_conv_id
            elif operation == "invoke_agent" and thread_str:
                resolved_attrs[Attrs.CONVERSATION_ID] = thread_str
        span = self._tracer.start_span(
            name=name,
            context=parent_context,
            kind=kind,
            attributes=resolved_attrs,
        )
        existing_attrs = _span_existing_attributes(span)
        for attr_key, attr_val in resolved_attrs.items():
            if attr_key not in existing_attrs:
                span.set_attribute(attr_key, attr_val)
        recorded_attrs = {**resolved_attrs, **existing_attrs}
        span_record = _SpanRecord(
            run_id=run_key,
            span=span,
            operation=operation,
            parent_run_id=resolved_parent_key,
            attributes=recorded_attrs,
        )
        if suppress_conversation_id and not recorded_attrs.get(Attrs.CONVERSATION_ID):
            span_record.stash["suppress_conversation_id"] = True
        if _is_model_operation(operation):
            span_record.stash["started_at"] = time.perf_counter()
        self._spans[run_key] = span_record
        with self._lock:
            self._run_parent_override[run_key] = resolved_parent_key
        # Publish the agent span context so asyncio.create_task() inherits
        # it.  Workers that share this tracer instance will pick it up as a
        # last-resort parent when all other resolution strategies fail.
        if operation == "invoke_agent":
            parent_entry = _resolve_inherited_agent_context(exclude_run_key=run_key)
            entry = _InheritedAgentContext(
                run_key=run_key,
                span_context=span.get_span_context(),
                origin_task=_current_asyncio_task(),
                parent_entry=parent_entry,
            )
            entry.token = _inherited_agent_context.set(entry)
            span_record.stash["_inherited_ctx_entry"] = entry
        if thread_key:
            span_record.stash["thread_id"] = thread_key
            if (
                resolved_parent_key is None
                and str(thread_key) not in self._langgraph_root_by_thread
            ):
                self._langgraph_root_by_thread[str(thread_key)] = run_key
            if operation == "invoke_agent":
                stack = self._agent_stack_by_thread.setdefault(str(thread_key), [])
                stack.append(run_key)
        if _DEBUG_THREAD_STACK:
            LOGGER.info(
                "start span op=%s run=%s thread=%s parent=%s source=%s stack=%s",
                operation,
                run_key,
                thread_key,
                resolved_parent_key,
                parent_source,
                list(stack or []),
            )

    def _end_span(
        self,
        run_id: UUID,
        *,
        status: Optional[Status] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        record = self._spans.pop(str(run_id), None)
        if not record:
            return
        if error:
            record.span.set_attribute(Attrs.ERROR_TYPE, error.__class__.__name__)
            record.attributes[Attrs.ERROR_TYPE] = error.__class__.__name__
            if status is None:
                status = Status(StatusCode.ERROR, str(error))
        if status:
            record.span.set_status(status)
        started_at = cast(Optional[float], record.stash.get("started_at"))
        if started_at is not None and _is_model_operation(record.operation):
            self._record_histogram_metric(
                self._operation_duration_histogram,
                time.perf_counter() - started_at,
                record,
                include_error_type=error is not None,
            )
        thread_key = record.stash.get("thread_id")
        if record.operation == "invoke_agent" and thread_key:
            stack = self._agent_stack_by_thread.get(str(thread_key))
            if stack:
                # Agents in parallel nodes don't end in reverse order.
                if record.run_id in stack:
                    stack.remove(record.run_id)
                if not stack:
                    self._agent_stack_by_thread.pop(str(thread_key), None)
            if _DEBUG_THREAD_STACK:
                LOGGER.info(
                    "end span op=%s run=%s thread=%s stack_after=%s",
                    record.operation,
                    record.run_id,
                    thread_key,
                    list(self._agent_stack_by_thread.get(str(thread_key), []))
                    if thread_key
                    else [],
                )
        record.span.end()
        # Unwind ended inherited agent context entries in strict LIFO order.
        # AsyncCallbackManagerForChainRun.on_chain_end/error is @shielded and
        # executes in a copied task Context (and callbacks may also finish in
        # a worker thread).  On Python 3.12+ we unwind directly inside the
        # originating task's Context when finishing elsewhere; on Python 3.11
        # the entry stays marked ended on the ContextVar itself so any tracer
        # in the same Context unwinds it later without leaking to copied tasks.
        ctx_entry = record.stash.get("_inherited_ctx_entry")
        if ctx_entry is not None:
            ctx_entry.ended = True
            origin_task = ctx_entry.origin_task
            current_task = _current_asyncio_task()
            get_ctx = getattr(origin_task, "get_context", None)
            unwound = False
            if (
                origin_task is not None
                and current_task is not None
                and origin_task is not current_task
                and origin_task.get_loop() is current_task.get_loop()
                and callable(get_ctx)
            ):
                try:
                    unwound = bool(
                        get_ctx().run(
                            _unwind_ended_inherited_context,
                            target=ctx_entry,
                            mark_reset_in_origin=True,
                        )
                    )
                except (ValueError, RuntimeError):
                    pass
            else:
                unwound = _unwind_ended_inherited_context(
                    target=ctx_entry, mark_reset_in_origin=True
                )
            if not unwound:
                ctx_entry.deferred_reset = True
                LOGGER.debug(
                    "Deferred ContextVar reset for inherited agent "
                    "context in different execution context: %s",
                    run_id,
                )
            ctx_entry.origin_task = None
        with self._lock:
            self._run_parent_override.pop(str(run_id), None)

    def emit_evaluation_event(
        self,
        *,
        evaluation_name: str,
        score_value: Optional[float] = None,
        score_label: Optional[str] = None,
        explanation: Optional[str] = None,
        response_id: Optional[str] = None,
        error_type: Optional[str] = None,
        run_id: Optional[Union[str, UUID]] = None,
    ) -> None:
        """Emit a ``gen_ai.evaluation.result`` event for an agent span.

        Per the `OpenTelemetry semantic conventions for GenAI events
        <https://github.com/open-telemetry/semantic-conventions/blob/main/model/gen-ai/events.yaml>`_,
        the event SHOULD be parented to the GenAI operation span being
        evaluated.  This method activates the target span's context
        before emitting, so the event is correctly correlated.

        The event is emitted via the **OTel Logs/Events API** (not the
        deprecated ``span.add_event()``), following the `OTel deprecation
        of Span Events <https://opentelemetry.io/blog/2026/deprecating-span-events/>`_.
        This ensures the event lands in the ``customEvents`` table in
        Azure Monitor / Application Insights (via
        ``AzureMonitorLogExporter``), where it is independently
        queryable.

        When the OTel Logs API is not available, falls back to the
        legacy ``span.add_event()`` path.

        Args:
            evaluation_name: Name of the evaluation metric (e.g.
                ``"task_completion"``).
            score_value: Numeric score returned by the evaluator.
            score_label: Human-readable label such as ``"pass"`` or
                ``"fail"``.
            explanation: Free-form explanation of the score.
            response_id: The ``gen_ai.response.id`` of the completion
                being evaluated, when available.
            error_type: Set when the evaluation itself errored.
            run_id: Explicit run ID whose span should receive the event.
                When omitted, the tracer auto-selects the most recent
                ``invoke_agent`` span.
        """
        span: Optional[Span] = None

        with self._lock:
            if run_id is not None:
                record = self._spans.get(str(run_id))
                if record is not None:
                    span = record.span
            else:
                # Walk spans in reverse to find the latest invoke_agent
                for record in reversed(list(self._spans.values())):
                    if record.operation == "invoke_agent":
                        span = record.span
                        break

        if span is None:
            LOGGER.warning(
                "emit_evaluation_event: no suitable span found for "
                "evaluation %r (run_id=%s); event dropped.",
                evaluation_name,
                run_id,
            )
            return

        attributes: Dict[str, Any] = {
            Attrs.EVALUATION_NAME: evaluation_name,
        }
        if score_value is not None:
            attributes[Attrs.EVALUATION_SCORE_VALUE] = score_value
        if score_label is not None:
            attributes[Attrs.EVALUATION_SCORE_LABEL] = score_label
        if explanation is not None:
            attributes[Attrs.EVALUATION_EXPLANATION] = explanation
        if response_id is not None:
            attributes[Attrs.RESPONSE_ID] = response_id
        if error_type is not None:
            attributes[Attrs.ERROR_TYPE] = error_type

        # Preferred path: emit via OTel Logs/Events API so the event
        # lands in the customEvents table in Azure Monitor when an SDK
        # LoggerProvider/exporter is configured. The span's context is
        # activated so the log record is correlated to the correct
        # trace/span.
        emitted_via_logs = False
        try:
            import opentelemetry.trace as _otrace
            from opentelemetry import context as _otel_ctx
            from opentelemetry._logs import get_logger_provider

            logger_provider = get_logger_provider()
            # Only use Logs API if a real SDK LoggerProvider is configured
            # (not the default no-op proxy)
            try:
                from opentelemetry.sdk._logs import LoggerProvider as _SdkLP

                _is_real_provider = isinstance(logger_provider, _SdkLP)
            except ImportError:
                _is_real_provider = False

            if _is_real_provider:
                otel_logger = logger_provider.get_logger(
                    "gen_ai.evaluation",
                    version=_PACKAGE_VERSION,
                )
                log_attributes = dict(attributes)
                log_attributes[Attrs.AZURE_MONITOR_CUSTOM_EVENT_NAME] = (
                    Attrs.EVALUATION_RESULT_EVENT
                )
                # Activate the target span's context for correct parenting
                ctx = _otrace.set_span_in_context(span)
                token = _otel_ctx.attach(ctx)
                try:
                    otel_logger.emit(
                        body=Attrs.EVALUATION_RESULT_EVENT,
                        attributes=log_attributes,
                        event_name=Attrs.EVALUATION_RESULT_EVENT,
                    )
                    emitted_via_logs = True
                finally:
                    _otel_ctx.detach(token)
        except Exception:  # noqa: BLE001
            LOGGER.debug(
                "OTel Logs API unavailable, falling back to span.add_event()",
                exc_info=True,
            )

        # Fallback: use legacy span.add_event() — the event is embedded
        # in the span's data but may not be independently queryable in
        # Azure Monitor.
        if not emitted_via_logs:
            span.add_event(Attrs.EVALUATION_RESULT_EVENT, attributes=attributes)

        LOGGER.debug(
            "Emitted %s event (via=%s): name=%s label=%s score=%s",
            Attrs.EVALUATION_RESULT_EVENT,
            "logs_api" if emitted_via_logs else "span_event",
            evaluation_name,
            score_label,
            score_value,
        )

    @classmethod
    def _configure_azure_monitor(cls, connection_string: str) -> None:
        with cls._configure_lock:
            if cls._azure_monitor_configured:
                return

            # If a real TracerProvider is already set (e.g. by the user or
            # by an auto-instrumentation agent), calling
            # configure_azure_monitor() would create an orphaned provider
            # whose side-effects (instrumentors, live-metrics callbacks)
            # can cause duplicate span exports.  Skip in that case.
            current_provider = otel_trace.get_tracer_provider()
            if not isinstance(current_provider, otel_trace.ProxyTracerProvider):
                LOGGER.info(
                    "A TracerProvider is already configured (%s). "
                    "Skipping configure_azure_monitor() to avoid duplicate "
                    "telemetry export. The AzureAIOpenTelemetryTracer will "
                    "emit spans via the existing provider.",
                    type(current_provider).__name__,
                )
                cls._azure_monitor_configured = True
                return

            # Set OTEL_TRACES_SAMPLER before configure_azure_monitor() so
            # the distro does not install its default RateLimitedSampler,
            # which silently drops user-provided span attributes when
            # sampling_percentage == 100%.  ``always_on`` delegates to the
            # standard ALWAYS_ON sampler that preserves attributes.
            os.environ.setdefault("OTEL_TRACES_SAMPLER", "always_on")

            # Disable HTTP auto-instrumentors that would create redundant
            # spans alongside the tracer's own GenAI spans.
            configure_azure_monitor(
                connection_string=connection_string,
                sampling_ratio=1.0,
                instrumentation_options={
                    "requests": {"enabled": False},
                    "urllib": {"enabled": False},
                    "urllib3": {"enabled": False},
                },
            )
            cls._azure_monitor_configured = True
