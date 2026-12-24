# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Host a LangGraph ``CompiledStateGraph`` as the Azure AI Responses API.

Quick start::

    import os

    from langchain.agents import create_agent
    from langchain_openai import ChatOpenAI

    from langchain_azure_ai.agents.hosting import ResponsesHostServer

    model = ChatOpenAI(
        model=os.environ.get("AZURE_AI_MODEL_DEPLOYMENT_NAME", "gpt-4o"),
    )
    graph = create_agent(model, tools=[])

    if __name__ == "__main__":
        ResponsesHostServer(graph).run(port=int(os.environ.get("PORT", "8088")))

Then call the local server::

    curl -N -X POST http://127.0.0.1:8088/responses \
        -H 'Content-Type: application/json' \
        -d '{"input":"Hello!","stream":true}'
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager, closing
from functools import partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, cast

try:
    from azure.ai.agentserver.core import resolve_state_subdir
    from azure.ai.agentserver.core.streaming import EventStream, streams
    from azure.ai.agentserver.responses import (
        ResponseContext,
        ResponseEventStream,
        ResponseProviderProtocol,
        ResponsesAgentServerHost,
        ResponsesServerOptions,
    )
    from azure.ai.agentserver.responses.models._helpers import (
        get_conversation_id,
        to_item,
    )
except ImportError as exc:
    raise ImportError(
        "The azure-ai-agentserver-responses package is required to use "
        "ResponsesHostServer. Please install it via "
        "`pip install azure-ai-agentserver-responses` or "
        "`pip install langchain-azure-ai[hosting]`."
    ) from exc

from azure.core.exceptions import HttpResponseError
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    MessageLikeRepresentation,
    RemoveMessage,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import patch_config
from langgraph.checkpoint.base import BaseCheckpointSaver, get_checkpoint_id
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages

from langchain_azure_ai.agents.hosting import (
    HostingFeature,
    _add_process_hosting_features,
    _add_request_hosting_features,
    _hosting_feature_scope,
    _request_hosting_features,
)

from ._checkpoint._checkpoint_reuse import (
    _checkpoint_reads,
    _RequestCheckpointSaver,
)
from ._converters import (
    HITL_FUNCTION_NAME,
    UsageAccumulator,
    build_messages_input,
    emit_interrupts,
    is_messages_state_schema,
    parse_resume_command,
    stream_graph_to_events,
    track_pending_interrupts,
    validate_approval_responses,
)
from ._converters._hitl import _get_state_snapshot, _pending_interrupts
from ._converters._request import _filter_incomplete_tool_calls
from ._error_codes import loaded_exception_type
from ._responses import (
    CONVERSATION_CHECKPOINT_KEY,
    METADATA_LANGGRAPH_ROOT_RESPONSE_ID,
    CheckpointRef,
    ConversationChainStoreProtocol,
    FoundryConversationChainStore,
    HostingRunnableConfig,
    TaskStorageManager,
)
from ._responses.request_preparation import (
    _load_parent_response,
    _request_selection,
    _scope_thread_id,
    _validate_branch_parent,
    _validate_branch_state,
    install_request_validation,
)
from ._responses.request_preparation import (
    _thread_namespace as _thread_namespace,
)
from ._storage import state_store_client_scope
from ._storage.state_store_factory import (
    _CleanupTimeoutError,
    _close_resource,
    _finish_cleanup,
)

if TYPE_CHECKING:
    from azure.ai.agentserver.responses.models import CreateResponse
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.types import Command, Interrupt, StateSnapshot


@asynccontextmanager
async def _closing_stream(
    stream: AsyncIterator[Any],
) -> AsyncIterator[AsyncIterator[Any]]:
    """Close before final writes; active errors and control signals take priority."""
    close = getattr(stream, "aclose", None)
    if close is None:
        yield stream
    else:
        async with _finish_cleanup(_close_resource(close, "graph_iterator")):
            yield stream


logger = logging.getLogger(__name__)

_METADATA_GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"

StreamMode = Literal[
    "values",
    "updates",
    "checkpoints",
    "tasks",
    "debug",
    "messages",
    "custom",
]

ResolvedConversationManagementMode = Literal[
    "responses_history",
    "langgraph_checkpoint",
]

METADATA_STEERABLE_CONVERSATION = "foundry.agent.steerable_conversation"
_RECOVERY_STREAM_LOCK_WORKAROUND = "_langchain_azure_recovery_stream_lock"
_TERMINAL_RESPONSE_EVENT_TYPES = frozenset(
    {"response.completed", "response.failed", "response.incomplete"}
)
_SERVER_ERROR_MESSAGE = "An internal error occurred."
_CONTEXT_OVERFLOW_MESSAGE = "The request exceeds the model's context limit."
_CONTENT_FILTER_MESSAGE = (
    "The model provider blocked the request under its content policy."
)
_RATE_LIMIT_MESSAGE = "An upstream service rate limit was exceeded."


def _map_responses_error(exc: Exception) -> tuple[str, str]:
    """Return a schema-valid Responses ``(code, message)`` pair for *exc*."""
    if isinstance(exc, ContextOverflowError):
        return "invalid_prompt", _CONTEXT_OVERFLOW_MESSAGE

    openai_bad_request = loaded_exception_type("openai", "BadRequestError")
    if openai_bad_request is not None and isinstance(exc, openai_bad_request):
        code = getattr(exc, "code", None)
        if isinstance(code, str):
            if code == "context_length_exceeded":
                return "invalid_prompt", _CONTEXT_OVERFLOW_MESSAGE
            if code == "content_filter":
                return "invalid_prompt", _CONTENT_FILTER_MESSAGE

    for module_name in ("openai", "anthropic"):
        rate_limit = loaded_exception_type(module_name, "RateLimitError")
        if rate_limit is not None and isinstance(exc, rate_limit):
            return "rate_limit_exceeded", _RATE_LIMIT_MESSAGE

    if isinstance(exc, HttpResponseError) and exc.status_code == 429:
        return "rate_limit_exceeded", _RATE_LIMIT_MESSAGE
    return "server_error", _SERVER_ERROR_MESSAGE


def _is_terminal_response_event(event: Any) -> bool:
    event_type = (
        event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
    )
    return isinstance(event_type, str) and event_type in _TERMINAL_RESPONSE_EVENT_TYPES


def _stale_recovery_stream_lock_path(exc: RuntimeError) -> Optional[Path]:
    """Return an SDK lock file that a recovered task owns and can reclaim."""
    cause = exc.__cause__
    if not isinstance(cause, FileExistsError) or not isinstance(cause.filename, str):
        return None

    lock_path = Path(cause.filename)
    stream_path = lock_path.with_suffix("")
    if lock_path.suffix != ".lock" or stream_path.suffix != ".jsonl":
        return None
    try:
        stream_dir = Path(resolve_state_subdir("streams")).resolve()
        if lock_path.parent.resolve() != stream_dir or not stream_path.is_file():
            return None
    except OSError:
        return None
    return lock_path


async def _get_or_create_response_event_stream(
    response_id: str,
    *,
    reclaim_stale_lock: bool = False,
) -> EventStream:
    try:
        return await streams.get_or_create(response_id)
    except RuntimeError as exc:
        lock_path = (
            _stale_recovery_stream_lock_path(exc) if reclaim_stale_lock else None
        )
        if lock_path is None:
            raise
        # Recovery begins only after the durable task manager has reclaimed
        # ownership. Fresh responses must never remove another writer's lock.
        try:
            lock_path.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            raise exc from cleanup_exc
        logger.warning(
            "Recovered response %s reclaimed stale replay-stream lock %s",
            response_id,
            lock_path,
        )
        return await streams.get_or_create(response_id)


def _install_recovery_stream_lock_workaround(
    app: ResponsesAgentServerHost,
) -> None:
    """Retry a recovered SDK stream body after reclaiming its stale lock."""
    orchestrator = getattr(app, "_orchestrator", None)
    run_stream_body = getattr(orchestrator, "_run_resilient_stream_body", None)
    if not callable(run_stream_body) or getattr(
        run_stream_body,
        _RECOVERY_STREAM_LOCK_WORKAROUND,
        False,
    ):
        return

    @wraps(run_stream_body)
    async def run_with_recovery_lock_retry(*args: Any, **kwargs: Any) -> Any:
        context = kwargs.get("context")
        response_id = kwargs.get("response_id")
        if bool(getattr(context, "is_recovery", False)) and isinstance(
            response_id,
            str,
        ):
            await _get_or_create_response_event_stream(
                response_id,
                reclaim_stale_lock=True,
            )
        return await run_stream_body(*args, **kwargs)

    setattr(
        run_with_recovery_lock_retry,
        _RECOVERY_STREAM_LOCK_WORKAROUND,
        True,
    )
    setattr(orchestrator, "_run_resilient_stream_body", run_with_recovery_lock_retry)


def _validate_response_branching_checkpointer(checkpointer: object) -> None:
    """Reject missing async implementations on the original checkpoint saver."""
    while isinstance(checkpointer, _RequestCheckpointSaver):
        checkpointer = checkpointer.__wrapped__
    unsupported = []
    for name in ("aget_tuple", "aput", "aput_writes"):
        method = getattr(checkpointer, name, None)
        if not callable(method) or getattr(method, "__func__", method) is getattr(
            BaseCheckpointSaver, name
        ):
            unsupported.append(name)
    if unsupported:
        raise ValueError(
            "Response branching requires a checkpointer with asynchronous "
            f"implementations of {', '.join(unsupported)}."
        )


def _uses_langgraph_checkpointer(graph: "CompiledStateGraph") -> bool:
    checkpointer = getattr(graph, "checkpointer", None)
    return checkpointer is not None and checkpointer is not False


def _is_in_memory_checkpointer(checkpointer: Any) -> bool:
    if checkpointer is None:
        return False
    # Proxies expose the wrapped saver's class through __class__.
    cls = checkpointer.__class__
    return cls.__name__ in {"MemorySaver", "InMemorySaver"} or "memory" in (
        cls.__module__.lower()
    )


def _message_count(
    items: Sequence[Any],
    *,
    skip_call_ids: frozenset[str] = frozenset(),
) -> int:
    return len(build_messages_input(items, skip_call_ids=skip_call_ids)["messages"])


_ADD_MESSAGES_PARTIAL_FUNC = getattr(cast(Any, add_messages)(), "func", None)
_MessagesReducer = Callable[
    [list[MessageLikeRepresentation], list[MessageLikeRepresentation]], list[AnyMessage]
]


def _get_messages_reducer(graph: CompiledStateGraph) -> _MessagesReducer | None:
    """Return the supported reducer with its options intact."""
    channels = getattr(graph, "channels", None)
    if not isinstance(channels, dict):
        return None
    channel = channels.get("messages")
    operator = getattr(channel, "operator", None)
    implementation = operator.func if isinstance(operator, partial) else operator
    if implementation is add_messages or (
        _ADD_MESSAGES_PARTIAL_FUNC is not None
        and implementation is _ADD_MESSAGES_PARTIAL_FUNC
    ):
        return cast(_MessagesReducer, operator)
    return None


async def _get_committed_state_snapshot(
    graph: CompiledStateGraph,
    config: RunnableConfig,
    snapshot: StateSnapshot | None,
) -> StateSnapshot | None:
    if (
        snapshot is None
        or get_checkpoint_id(config)
        or not any(task.result is not None for task in snapshot.tasks)
    ):
        return snapshot

    # Latest-state reads include completed tasks' pending writes. A fresh
    # dictionary input discards those writes, so clean the committed messages.
    checkpoint_id = get_checkpoint_id(snapshot.config)
    if not checkpoint_id:
        return None
    return await _get_state_snapshot(
        graph, patch_config(config, configurable={"checkpoint_id": checkpoint_id})
    )


def _sanitize_checkpointed_graph_input(
    snapshot: StateSnapshot | None, graph_input: Any, reducer: _MessagesReducer
) -> None:
    if snapshot is None or not isinstance(graph_input, dict):
        return
    state = getattr(snapshot, "values", None)
    if not isinstance(state, dict):
        return
    checkpoint_messages = state.get("messages")
    current_messages = graph_input.get("messages")
    if not isinstance(checkpoint_messages, Sequence) or not isinstance(
        current_messages, list
    ):
        return

    saved_messages = convert_to_messages(checkpoint_messages)
    if not any(
        isinstance(message, ToolMessage)
        or (isinstance(message, AIMessage) and message.tool_calls)
        for message in saved_messages
    ):
        return

    # Preview the reducer's updates by ID. It assigns IDs to messages that
    # lack them, so copy those messages before using them in the preview.
    saved_preview: list[MessageLikeRepresentation] = [
        message.model_copy() if message.id is None else message
        for message in saved_messages
    ]
    input_preview: list[MessageLikeRepresentation] = [
        message.model_copy() if message.id is None else message
        for message in convert_to_messages(current_messages)
    ]
    merged = reducer(saved_preview, input_preview)
    filtered = _filter_incomplete_tool_calls(merged)
    if len(filtered) == len(merged):
        return

    if reducer is add_messages:
        saved_ids = {
            id(message): message.id for message in saved_messages if message.id
        }
        retained = {id(message) for message in filtered}
        removed = [id(message) for message in merged if id(message) not in retained]
        if all(message in saved_ids for message in removed):
            graph_input["messages"] = [
                *(RemoveMessage(id=saved_ids[message]) for message in removed),
                *current_messages,
            ]
            return

    # REMOVE_ALL_MESSAGES skips reducer formatting, so use the filtered output
    # of the preview, including any tool results converted by the reducer.
    graph_input["messages"] = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *filtered]


def _response_field(response: Any, name: str) -> str | None:
    value = getattr(response, name, None)
    if value is None and hasattr(response, "get"):
        value = response.get(name)
    return value if isinstance(value, str) and value else None


def _response_conversation_id(response: Any) -> str | None:
    conversation = getattr(response, "conversation", None)
    if conversation is None and hasattr(response, "get"):
        conversation = response.get("conversation")
    if isinstance(conversation, dict):
        value = conversation.get("id")
    else:
        value = getattr(conversation, "id", None)
    return value if isinstance(value, str) and value else None


def _response_internal_metadata(response: Any) -> dict[str, Any] | None:
    """Read JSON or legacy dictionary metadata without copying the response."""
    metadata = getattr(response, "metadata", None)
    if metadata is None and hasattr(response, "get"):
        metadata = response.get("metadata")
    if not isinstance(metadata, dict):
        return None
    internal = metadata.get("_internal_metadata")
    if isinstance(internal, str):
        try:
            internal = json.loads(internal)
        except ValueError:
            return None
    return internal if isinstance(internal, dict) else None


def _response_root_id(response: Any) -> str | None:
    """Read a cached root from the response's internal metadata."""
    internal = _response_internal_metadata(response) or {}
    value = internal.get(METADATA_LANGGRAPH_ROOT_RESPONSE_ID)
    return value if isinstance(value, str) and value else None


def _response_is_paused(response: Any) -> bool:
    """Return whether the response ended by emitting a graph interrupt."""
    output = getattr(response, "output", None)
    if output is None and hasattr(response, "get"):
        output = response.get("output")
    return any(
        _response_field(item, "type") == "function_call"
        and _response_field(item, "name") == HITL_FUNCTION_NAME
        for item in output or ()
    )


class ResponsesHostServer:
    """Host a LangGraph ``CompiledStateGraph`` as the Azure AI Responses API.

    Example:
        Create a LangChain agent graph and host it on ``POST /responses``::

            import os

            from langchain.agents import create_agent
            from langchain_openai import ChatOpenAI

            from langchain_azure_ai.agents.hosting import ResponsesHostServer

            model = ChatOpenAI(
                model=os.environ.get("AZURE_AI_MODEL_DEPLOYMENT_NAME", "gpt-4o"),
            )
            graph = create_agent(model, tools=[])

            ResponsesHostServer(graph).run(port=8088)

        A minimal non-streaming request is ``{"input": "Hello!"}``.
        Streaming requests use ``{"input": "Hello!", "stream": true}``.
        Foreground requests may set ``store=False`` when the graph has no
        checkpointer. With a checkpointer, the host returns HTTP 400 before
        streaming or graph execution.

    The host creates or attaches to a :class:`ResponsesAgentServerHost` and
    registers a default request → graph → events conversion pipeline
    against it. For advanced scenarios (custom routes, multi-protocol
    composition, custom converter), users may either:

    - subclass and override :meth:`handle_create`, or
    - drop down to :class:`ResponsesAgentServerHost` directly and write
      their own ``@response_handler``.

    Args:
        graph: The compiled LangGraph state graph to host. By default the
            state schema must declare a ``messages`` field. Non-
            ``MessagesState`` graphs require subclassing and overriding
            :meth:`build_input` / :meth:`handle_create` (typically by
            reusing this class as a starting point).

    Keyword Args:
        app: Optional existing :class:`ResponsesAgentServerHost` to attach
            to (e.g. a multi-protocol mixin). When ``app=None``, pass ``store``,
            ``prefix``, ``applicationinsights_connection_string``, and
            ``graceful_shutdown_timeout`` to ``ResponsesHostServer``. When
            supplying an existing ``app``, configure these settings when
            creating :class:`ResponsesAgentServerHost`. Passing them to
            ``ResponsesHostServer`` does not change the supplied app.

            Response branching requires ``app=None``.
        options: Optional :class:`ResponsesServerOptions`. When ``app=None``,
            pass these options to ``ResponsesHostServer`` to configure the app
            it creates.

            When supplying an existing ``app``, ``resilient_background`` and
            ``steerable_conversations`` in these options must match the values
            used to create ``app``. Passing the same options instance to both
            constructors is the simplest way to keep them aligned. These values
            are not automatically inferred from ``app`` or checked for
            consistency.

            ``steerable_conversations`` also determines whether response
            metadata reports ``foundry.agent.steerable_conversation`` support.

            ``resilient_background=True`` requires a LangGraph checkpointer,
            including when an existing ``app`` is supplied.
            Both ``resilient_background`` and ``steerable_conversations`` are
            experimental and emit a feature-level ``ExperimentalWarning`` when
            enabled.
        store: Optional :class:`ResponseProviderProtocol`. This provider
            owns Responses protocol data, including response objects, input and
            output items, status, and history used by ``previous_response_id``.
            Used only when ``app=None``. If omitted in that case, the app uses
            :class:`FileResponseStore` locally and :class:`FoundryStorageProvider`
            when hosted on Foundry. When supplying an existing ``app``, configure
            ``store`` when creating it; passing ``store`` here has no effect.
        conversation_chain_store: Optional :class:`ConversationChainStoreProtocol`
            for dictionaries shared across turns. Implementations choose their
            serialization and durability model and must support concurrent calls,
            atomic replacement, and explicit failures. Defaults to
            :class:`FoundryConversationChainStore`, which uses one
            :class:`FoundryStateStore` namespace per conversation chain.
        enable_response_branching: Require ``previous_response_id`` requests to
            start from the specified response's checkpoint. Without branching,
            requests without ``conversation`` or steering already start from a
            completed parent's checkpoint, but use the thread's latest
            checkpoint when the parent is paused, did not complete, or has no
            saved checkpoint. With branching, those parents are rejected with
            HTTP 400 or 404 instead. Defaults to ``False``. Requires a
            history-preserving checkpointer with asynchronous ``aget_tuple``,
            ``aput``, and ``aput_writes`` implementations, steering disabled,
            and ``app=None``.
            Experimental; enabling it emits an ``ExperimentalWarning``.
        prefix: URL prefix for response routes (e.g. ``"/v1"``).
            Used only when ``app=None``. Otherwise, configure this setting when
            creating ``app``; passing it here has no effect.
        applicationinsights_connection_string: Application Insights connection
            string. Used only when ``app=None``. Otherwise, configure this setting
            when creating ``app``; passing it here has no effect.
        graceful_shutdown_timeout: Graceful shutdown timeout. Used only when
            ``app=None``. Otherwise, configure this setting when creating ``app``;
            passing it here has no effect.

    Raises:
        ValueError: If any of the following conditions holds:

            1. The graph's state schema does not declare a ``messages`` field.
            2. ``resilient_background=True`` is configured without a LangGraph
               checkpointer.
            3. Response branching is enabled without the required async
               checkpoint implementations, with steering enabled, or with
               an external ``app``.
    """

    def __init__(
        self,
        graph: "CompiledStateGraph",
        *,
        app: Optional[ResponsesAgentServerHost] = None,
        options: Optional[ResponsesServerOptions] = None,
        store: Optional[ResponseProviderProtocol] = None,
        conversation_chain_store: Optional[ConversationChainStoreProtocol] = None,
        enable_response_branching: bool = False,
        prefix: str = "",
        applicationinsights_connection_string: Optional[str] = None,
        graceful_shutdown_timeout: Optional[int] = None,
    ) -> None:
        self._validate_graph_schema(graph)
        saver = getattr(graph, "checkpointer", None)
        if enable_response_branching:
            _validate_response_branching_checkpointer(saver)
        if isinstance(saver, BaseCheckpointSaver) and not isinstance(
            saver, _RequestCheckpointSaver
        ):
            graph = graph.copy({"checkpointer": _RequestCheckpointSaver(saver)})
        self._graph = graph
        self._graph_has_checkpointer = _uses_langgraph_checkpointer(graph)
        self._messages_reducer = _get_messages_reducer(graph)
        self._enable_response_branching = enable_response_branching
        if enable_response_branching and (
            not self._graph_has_checkpointer
            or app is not None
            or (options is not None and options.steerable_conversations)
        ):
            raise ValueError(
                "Response branching requires a history-preserving checkpointer, "
                "steerable_conversations=False, and app=None."
            )
        self._conversation_chain_store = (
            conversation_chain_store
            if conversation_chain_store is not None
            else FoundryConversationChainStore()
        )
        if (
            options is not None
            and options.resilient_background
            and not self._graph_has_checkpointer
        ):
            raise ValueError(
                "ResponsesHostServer requires a LangGraph checkpointer when "
                "resilient_background=True."
            )
        self._stream_modes: list[StreamMode] = ["updates", "messages"]
        self._durability: Literal["sync"] | None = None
        if self._graph_has_checkpointer:
            self._stream_modes.append("checkpoints")
            self._durability = "sync"
        else:
            self._stream_modes.append("values")
        self._steerable_conversations = bool(
            options is not None and options.steerable_conversations
        )
        self._resilient_background = bool(
            options is not None and options.resilient_background
        )
        self._hosting_features = HostingFeature.RESPONSES
        if options is not None and options.resilient_background:
            from langchain_azure_ai._api.base import warn_experimental

            warn_experimental("ResponsesHostServer.resilient_background", stacklevel=3)
            self._hosting_features |= HostingFeature.RESILIENT_BACKGROUND

        if self._steerable_conversations:
            from langchain_azure_ai._api.base import warn_experimental

            warn_experimental(
                "ResponsesHostServer.steerable_conversations", stacklevel=3
            )

            self._hosting_features |= HostingFeature.STEERABLE_CONVERSATIONS
        if enable_response_branching:
            from langchain_azure_ai._api.base import warn_experimental

            warn_experimental(
                "ResponsesHostServer.enable_response_branching", stacklevel=3
            )

            self._hosting_features |= HostingFeature.RESPONSE_BRANCHING
        _add_process_hosting_features(self._hosting_features)

        if app is not None:
            # Attach to an existing host (e.g. a multi-protocol mixin).
            # In this mode the host-level kwargs are ignored — the caller
            # is expected to have configured them on ``app`` itself.
            self._app = app
        else:
            host_kwargs: dict[str, Any] = {}
            if applicationinsights_connection_string is not None:
                host_kwargs["applicationinsights_connection_string"] = (
                    applicationinsights_connection_string
                )
            if graceful_shutdown_timeout is not None:
                host_kwargs["graceful_shutdown_timeout"] = graceful_shutdown_timeout

            self._app = ResponsesAgentServerHost(
                prefix=prefix,
                options=options,
                store=store,
                **host_kwargs,
            )

        self._log_conversation_management_selection()
        _install_recovery_stream_lock_workaround(self._app)

        install_request_validation(self)

        # Wire the create handler.
        self._app.response_handler(self._handle_create_async_gen)

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def app(self) -> ResponsesAgentServerHost:
        """The supplied or internally created :class:`ResponsesAgentServerHost`."""
        return self._app

    @property
    def graph(self) -> "CompiledStateGraph":
        """The hosted graph, copied to decorate a configured checkpoint saver."""
        return self._graph

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def run(self, host: str = "0.0.0.0", port: Optional[int] = None) -> None:
        """Start the server synchronously.

        Once running, the host exposes ``POST /responses`` using the OpenAI
        Responses API create contract. See the `OpenAI Responses API create
        docs <https://platform.openai.com/docs/api-reference/responses/create>`_
        for the full request and response schema. A minimal request is:

        .. code-block:: json

            {"input": "Hello!", "stream": false}

        Common request fields include ``input``, ``instructions``,
        ``previous_response_id``, ``conversation``, and ``stream``.
        Non-streaming requests return a Responses API response object whose
        ``output`` array contains items such as ``message``, ``function_call``,
        ``function_call_output``, and ``mcp_approval_request``. Streaming
        requests return ``text/event-stream`` with lifecycle events such as
        ``response.created``, ``response.output_text.delta``, and
        ``response.completed``. Continue a conversation with
        ``previous_response_id`` or ``conversation.id``.

        Args:
            host: Network interface to bind. Defaults to ``"0.0.0.0"``.
            port: Port to bind. Defaults to ``PORT`` env var or 8088.
        """
        self._app.run(host=host, port=port)

    async def run_async(
        self, host: str = "0.0.0.0", port: Optional[int] = None
    ) -> None:
        """Start the server asynchronously.

        Exposes the same ``POST /responses`` contract as :meth:`run`, using
        the OpenAI Responses API create request and response schema. See the
        `OpenAI Responses API create docs
        <https://platform.openai.com/docs/api-reference/responses/create>`_
        for the complete contract. A minimal request is:

        .. code-block:: json

            {"input": "Hello!", "stream": false}

        Non-streaming requests return a Responses API response object whose
        ``output`` array contains items such as ``message``, ``function_call``,
        ``function_call_output``, and ``mcp_approval_request``. Streaming
        requests return ``text/event-stream`` with events such as
        ``response.created``, ``response.output_text.delta``, and
        ``response.completed``. Continue a conversation with
        ``previous_response_id`` or ``conversation.id``.

        Args:
            host: Network interface to bind.
            port: Port to bind.
        """
        await self._app.run_async(host=host, port=port)

    # ------------------------------------------------------------------
    # Override hooks
    # ------------------------------------------------------------------

    async def build_input(
        self,
        request: CreateResponse,
        context: ResponseContext,
        *,
        skip_call_ids: Optional[frozenset[str]] = None,
    ) -> dict[str, Any]:
        """Translate the request into LangGraph input.

                Default implementation builds a ``{"messages": [...]}`` payload from
                exactly one conversation-state source:

                - ``responses_history`` mode prepends conversation history resolved
                    from ``previous_response_id`` / ``conversation`` via the configured
                    :class:`ResponseProviderProtocol`.
                - ``langgraph_checkpoint`` mode passes only the current request input;
                    prior state is restored by LangGraph through ``thread_id``.

                Override in a subclass to support custom-state graphs.

        Args:
            request: The parsed create-response request.
            context: The response context for the request.
            skip_call_ids: ``function_call_output`` items whose
                ``call_id`` is in this set are excluded from the messages
                payload. Populated by the HITL resume path so the resume
                item isn't double-fed to the graph.

        Returns:
            A LangGraph input value (typically a state dict).
        """
        mode = self._resolve_conversation_management()
        current_items = list(await context.get_input_items())
        instructions = request.get("instructions")

        if mode == "langgraph_checkpoint":
            graph_input = build_messages_input(
                current_items,
                instructions=instructions if isinstance(instructions, str) else None,
                skip_call_ids=skip_call_ids or frozenset(),
            )
            self._log_conversation_input_built(
                mode=mode,
                request=request,
                context=context,
                history_item_count=0,
                history_message_count=0,
                current_item_count=len(current_items),
                current_message_count=_message_count(
                    current_items,
                    skip_call_ids=skip_call_ids or frozenset(),
                ),
            )
            return graph_input

        history_output_items = await context.get_history()
        history_items = [
            it
            for output_item in history_output_items
            if (it := to_item(output_item)) is not None
        ]
        graph_input = build_messages_input(
            history_items + current_items,
            instructions=instructions if isinstance(instructions, str) else None,
            skip_call_ids=skip_call_ids or frozenset(),
        )
        self._log_conversation_input_built(
            mode=mode,
            request=request,
            context=context,
            history_item_count=len(history_items),
            history_message_count=_message_count(history_items),
            current_item_count=len(current_items),
            current_message_count=_message_count(
                current_items,
                skip_call_ids=skip_call_ids or frozenset(),
            ),
        )
        return graph_input

    async def build_resume_command(
        self,
        request: CreateResponse,
        context: ResponseContext,
        pending: Sequence["Interrupt"],
    ) -> tuple[Optional["Command"], frozenset[str]]:
        """Build a resume :class:`Command` from the request's input items.

        Default implementation scans the current request for either a
        ``function_call_output`` whose ``call_id`` matches one of the
        pending interrupts, or an ``mcp_approval_response`` whose
        ``approval_request_id`` matches. The former decodes its
        ``output`` JSON into a :class:`Command`; the latter maps recognized
        LangChain ``HumanInTheLoopMiddleware`` requests to ordered
        approve/reject decisions.
        Other approvals echo the interrupt's value. Override to plug in
        custom resume protocols.

        Args:
            request: The parsed create-response request.
            context: The response context for the request.
            pending: Interrupts currently pending on the checkpointed
                thread.

        Returns:
            A ``(command, consumed_call_ids)`` pair. ``command`` is
            ``None`` when no matching resume item was found.
        """
        del request  # unused in the default implementation
        items = await context.get_input_items()
        return parse_resume_command(items, pending)

    async def detect_rejection(
        self,
        request: CreateResponse,
        context: ResponseContext,
        pending: Sequence["Interrupt"],
    ) -> Optional[str]:
        """Detect a client-issued rejection of a pending interrupt.

        Default implementation scans the request for an
        ``mcp_approval_response`` item whose decision cannot be translated.
        This includes custom interrupt rejections and
        ``HumanInTheLoopMiddleware`` decisions not allowed for every action.
        When found, :meth:`handle_create` short-circuits the turn into
        ``response.failed(code="interrupt_rejected", …)``.

        Override to plug in custom rejection protocols (e.g. recognising
        a sentinel ``function_call_output`` payload as a rejection).

        Args:
            request: The parsed create-response request.
            context: The response context for the request.
            pending: Interrupts currently pending on the checkpointed
                thread.

        Returns:
            A human-readable rejection message, or ``None`` when no
            rejection was found.
        """
        del request  # unused in the default implementation
        items = await context.get_input_items()
        return validate_approval_responses(items, pending)

    async def build_runnable_config(
        self,
        request: CreateResponse,
        context: ResponseContext,
    ) -> RunnableConfig:
        """Build a LangGraph ``RunnableConfig`` for the request.

        The logical thread is namespaced by the platform-provided user key.
        For ``previous_response_id`` chains, a cached root response ID is reused
        when available; otherwise the root response is resolved through the
        Responses provider when possible. Checkpointed graphs
        additionally restore the exact ``(thread_id, checkpoint_id)`` saved
        for this user and conversation chain. Without ``conversation`` or
        steering, ``previous_response_id`` requests restore the reference saved
        with the completed parent response instead. They use the thread's latest
        checkpoint when the parent is paused on an interrupt, did not complete, or
        has no reference. With any checkpoint saver,
        that reference fixes the request's input. Latest-checkpoint queries
        still reach storage to preserve historical-branch protection.
        When response branching is enabled, ``previous_response_id`` requests
        select that completed response's saved checkpoint. A recovered response's
        own persisted checkpoint takes precedence over its parent.
        The full :class:`ResponseContext`
        is exposed under ``configurable.response_context`` for transient
        execution facts such as recovery state.

        ``metadata["gen_ai.conversation.id"]`` is set to the unscoped
        conversation ID from the current request or context when present, and
        to ``None`` otherwise so tracing aligns with
        ``azure-ai-agentserver-responses`` and omits ``gen_ai.conversation.id``
        rather than falling back to the internal ``thread_id``.

        To emit ``gen_ai.conversation.id`` when the request does not include
        ``conversation``, use one of the following:

        - Pass ``conversation`` on the Responses API request for multi-turn
          conversations.
        - Stamp ``gen_ai.conversation.id`` in an OpenTelemetry
          ``SpanProcessor.on_start()`` (for example, from W3C baggage).
        - Override this method, call
          ``config = await super().build_runnable_config(request, context)``,
          and set ``config["metadata"]["gen_ai.conversation.id"]`` to your
          desired value (for example, ``context.response_id`` or a custom ID).

        Configurable keys prefixed with ``__langchain_azure_`` are reserved for
        host implementation details. Subclasses can preserve root caching by
        calling ``await super().build_runnable_config(request, context)`` and
        retaining the returned hosting-owned entries.

        Args:
            request: The parsed create-response request.
            context: The response context for the request.

        Returns:
            A ``RunnableConfig`` dict.
        """
        conversation_id = get_conversation_id(request) or context.conversation_id
        tracing_conversation_id = (
            conversation_id
            if isinstance(conversation_id, str) and conversation_id
            else None
        )
        config: RunnableConfig
        if self._is_response_branch(request, context):
            checkpoint_ref = None
            if context.is_recovery and context.persisted_response is not None:
                checkpoint_ref = TaskStorageManager.from_stream(
                    ResponseEventStream(
                        response_id=context.response_id,
                        response=context.persisted_response,
                    )
                ).recovery_checkpoint_ref
            if checkpoint_ref is not None:
                config = HostingRunnableConfig.create_from_checkpoint(
                    checkpoint_ref, context
                ).runnable_config
            else:
                config = await self._response_branch_config(request, context)
        else:
            hosting_config = await self._resolve_thread_config(request, context)
            previous_response_id = request.get("previous_response_id")
            if self._graph_has_checkpointer and (
                context.is_recovery
                or (isinstance(previous_response_id, str) and previous_response_id)
                or tracing_conversation_id is not None
            ):
                if self._uses_parent_checkpoint(request, context):
                    checkpoint_ref = self._parent_checkpoint_ref(request, context)
                    # The resolved thread is caller-scoped; never restore another.
                    thread_id = hosting_config.runnable_config["configurable"][
                        "thread_id"
                    ]
                    if (
                        checkpoint_ref is not None
                        and checkpoint_ref.thread_id != thread_id
                    ):
                        checkpoint_ref = None
                else:
                    checkpoint_ref = CheckpointRef.from_dict(
                        await self._conversation_chain_store.get(
                            _scope_thread_id(context.conversation_chain_id, context),
                            CONVERSATION_CHECKPOINT_KEY,
                        )
                    )
                if checkpoint_ref is not None:
                    hosting_config = hosting_config.with_checkpoint_ref(checkpoint_ref)
            config = hosting_config.runnable_config
        config["metadata"] = {_METADATA_GEN_AI_CONVERSATION_ID: tracing_conversation_id}
        return config

    def _uses_parent_checkpoint(
        self, request: CreateResponse, context: ResponseContext
    ) -> bool:
        """Return whether the parent response, not the chain store, selects state."""
        # TODO: Include steerable conversations; see "Follow-up" in
        # docs/hosting/response_branching.md.
        return (
            not self._steerable_conversations
            and bool(request.get("previous_response_id"))
            and not (get_conversation_id(request) or context.conversation_id)
        )

    def _is_one_shot(self, request: CreateResponse, context: ResponseContext) -> bool:
        """Return whether no later turn or recovery reads this chain's checkpoint."""
        return not (
            self._steerable_conversations
            or self._resilient_background
            or request.get("previous_response_id")
            or get_conversation_id(request)
            or context.conversation_id
        )

    def _parent_checkpoint_ref(
        self, request: CreateResponse, context: ResponseContext
    ) -> CheckpointRef | None:
        """Read a completed parent's checkpoint from the request's loaded parents."""
        key = (
            id(getattr(context, "_provider", None)),
            _scope_thread_id("", context),
            cast(str, request["previous_response_id"]),
        )
        parent = _request_selection(context).parents.get(key)
        if (
            parent is None
            or _response_field(parent, "status") != "completed"
            # Restoring a paused checkpoint again would let a repeated answer rerun
            # an already approved action, so those turns use the thread's latest.
            or _response_is_paused(parent)
        ):
            return None
        return TaskStorageManager(_response_internal_metadata(parent)).checkpoint_ref

    def _is_response_branch(
        self, request: CreateResponse, context: ResponseContext
    ) -> bool:
        # shortcut: `conversation` is not checked here. A request that sets both
        # previous_response_id and conversation branches from the parent and ignores
        # the conversation, instead of returning the HTTP 400 required by the design.
        return self._enable_response_branching and bool(
            request.get("previous_response_id")
        )

    async def _response_branch_config(
        self, request: CreateResponse, context: ResponseContext
    ) -> RunnableConfig:
        # _is_response_branch guarantees a non-empty previous_response_id here.
        # Conversation-only requests use _resolve_thread_config instead.
        parent_id = cast(str, request["previous_response_id"])
        parent = await _load_parent_response(parent_id, context)
        if context.is_recovery:
            reference = _validate_branch_parent(parent_id, parent, context)
        else:
            reference = cast(
                CheckpointRef,
                TaskStorageManager.from_stream(
                    ResponseEventStream(response_id=parent_id, response=parent)
                ).checkpoint_ref,
            )
        return HostingRunnableConfig.create_from_checkpoint(
            reference, context
        ).runnable_config

    async def _resolve_thread_config(
        self,
        request: CreateResponse,
        context: ResponseContext,
    ) -> HostingRunnableConfig:
        previous_response_id = request.get("previous_response_id")
        conversation_id = get_conversation_id(request) or context.conversation_id
        thread_id: str
        if isinstance(conversation_id, str) and conversation_id:
            thread_id = conversation_id
        elif isinstance(previous_response_id, str) and previous_response_id:
            resolved_config = await self._thread_config_from_response_chain(
                previous_response_id,
                context,
            )
            if resolved_config is not None:
                return resolved_config
            thread_id = previous_response_id
        else:
            return HostingRunnableConfig.create(
                _scope_thread_id(context.response_id, context), context
            ).with_root_response_id(context.response_id)
        return HostingRunnableConfig.create(
            _scope_thread_id(thread_id, context), context
        )

    async def _thread_config_from_response_chain(
        self,
        previous_response_id: str,
        context: ResponseContext,
    ) -> HostingRunnableConfig | None:
        """Resolve a user-scoped thread and cache only a verified chain root."""
        provider = getattr(context, "_provider", None)
        if provider is None:
            return None

        response_id: str | None = previous_response_id
        seen: set[str] = set()
        last_response_id = previous_response_id
        root_response_id: str | None = None
        while response_id and response_id not in seen:
            seen.add(response_id)
            try:
                key = (id(provider), _scope_thread_id("", context), response_id)
                parents = _request_selection(context).parents
                response = parents.get(key)
                if response is None:
                    response = await provider.get_response(
                        response_id, context=context.platform_context
                    )
                    if response_id == previous_response_id:
                        parents[key] = response
            except Exception:
                logger.debug(
                    "Failed to resolve response chain for thread mapping",
                    exc_info=True,
                )
                return None

            conversation_id = _response_conversation_id(response)
            if conversation_id:
                return HostingRunnableConfig.create(
                    _scope_thread_id(conversation_id, context), context
                )

            cached_root_id = _response_root_id(response)
            if cached_root_id is not None:
                root_response_id = cached_root_id
                break

            last_response_id = response_id
            response_id = _response_field(response, "previous_response_id")
            if response_id is None:
                root_response_id = last_response_id
                break

        hosting_config = HostingRunnableConfig.create(
            _scope_thread_id(root_response_id or last_response_id, context), context
        )
        if root_response_id is not None:
            hosting_config = hosting_config.with_root_response_id(root_response_id)
        return hosting_config

    def _resolve_conversation_management(self) -> ResolvedConversationManagementMode:
        return (
            "langgraph_checkpoint"
            if self._graph_has_checkpointer
            else "responses_history"
        )

    def _log_conversation_management_selection(self) -> None:
        mode = self._resolve_conversation_management()
        logger.debug(
            "Responses conversation management selected: mode=%s "
            "graph_has_checkpointer=%s",
            mode,
            self._graph_has_checkpointer,
        )

        if mode == "langgraph_checkpoint" and _is_in_memory_checkpointer(
            getattr(self._graph, "checkpointer", None)
        ):
            config = getattr(self._app, "config", None)
            if bool(getattr(config, "is_hosted", False)):
                logger.warning(
                    "ResponsesHostServer selected LangGraph checkpoint "
                    "conversation mode with an in-memory checkpointer in "
                    "hosted mode; conversation state may be lost between "
                    "restarts. Use a Foundry-backed checkpointer."
                )

    def _log_conversation_input_built(
        self,
        *,
        mode: ResolvedConversationManagementMode,
        request: CreateResponse,
        context: ResponseContext,
        history_item_count: int,
        history_message_count: int,
        current_item_count: int,
        current_message_count: int,
    ) -> None:
        logger.debug(
            "Responses conversation input built: mode=%s response_id=%s "
            "conversation_id=%s previous_response_id=%s history_items=%d "
            "history_messages=%d current_items=%d current_messages=%d",
            mode,
            context.response_id,
            context.conversation_id,
            request.get("previous_response_id"),
            history_item_count,
            history_message_count,
            current_item_count,
            current_message_count,
        )

    async def handle_create(
        self,
        request: CreateResponse,
        context: ResponseContext,
        cancellation_signal: asyncio.Event,
    ) -> AsyncIterator[Any]:
        """Drive the graph and yield Responses API events.

        Override this when wholesale customisation is needed. By default
        the method:

             1. emits ``response.created`` / ``response.in_progress`` and durably
                 checkpoints handler admission,
                    2. resolves the LangGraph thread and checks for pending
                     ``interrupt()`` pauses on the checkpointed
           thread and:

           - if an ``mcp_approval_response`` cannot be mapped to the pending
             interrupt, emits ``response.failed(code="interrupt_rejected",
             …)`` and stops;
           - otherwise tries to resume from a matching
             ``function_call_output`` (rich) or
             ``mcp_approval_response`` (``HumanInTheLoopMiddleware`` decision
             conversion or the existing custom-interrupt approval behavior),
          3. drives the graph via :meth:`CompiledStateGraph.astream` or
           :meth:`CompiledStateGraph.ainvoke` depending on
           ``request.stream``,
          4. emits the resulting output items, surfacing any new pending
           interrupts as a pair of ``function_call`` +
           ``mcp_approval_request`` items both keyed by the LangGraph
           interrupt id, and
          5. emits ``response.completed`` (or ``response.failed`` /
           ``response.cancelled`` on error).

        Args:
            request: The parsed create-response request.
            context: The response context for the request.
            cancellation_signal: Set when the request is cancelled.

        Yields:
            Responses API event payload dicts.
        """
        recovering = bool(context.is_recovery)
        stream = self._new_stream(request, context)
        task_storage = TaskStorageManager.from_stream(stream)
        conversation_chain_id = _scope_thread_id(
            context.conversation_chain_id,
            context,
        )
        updates_conversation_chain = not (
            self._is_response_branch(request, context)
            or self._uses_parent_checkpoint(request, context)
            or self._is_one_shot(request, context)
        )
        yield stream.emit_created()

        usage = UsageAccumulator()
        terminal_attempted = False
        failed_error: tuple[str, str] | None = None
        try:
            # Shutdown and request cancellation are independent. Check shutdown
            # first so resilient background work is deferred to the next lifetime.
            if context.shutdown.is_set():
                await context.exit_for_recovery()

            if cancellation_signal.is_set():
                yield stream.emit_in_progress()
                if context.client_cancelled:
                    terminal_attempted = True
                    yield stream.emit_failed(
                        code="cancelled",
                        message="Request was cancelled.",
                    )
                else:
                    completed_event = stream.emit_completed()
                    terminal_attempted = True
                    yield completed_event
                return

            yield stream.emit_in_progress()

            if not recovering:
                # Persist handler admission before any provider or graph I/O.
                yield stream.checkpoint()

            checkpoint_ref = (
                task_storage.recovery_checkpoint_ref if recovering else None
            )
            config = await self.build_runnable_config(request, context)
            root_response_id = HostingRunnableConfig(config).root_response_id
            if root_response_id is not None:
                stream.internal_metadata[METADATA_LANGGRAPH_ROOT_RESPONSE_ID] = (
                    root_response_id
                )
            # Attach transient execution state after the overridable config
            # hook. The public Responses handler contract supplies this exact
            # Event as its third argument; keeping it out of build_runnable_config's
            # signature also preserves existing subclass overrides.
            config = (
                HostingRunnableConfig(config)
                .with_cancellation_signal(cancellation_signal)
                .runnable_config
            )

            resume_command: Optional["Command"] = None
            consumed_call_ids: frozenset[str] = frozenset()
            graph_input: dict[str, Any] | Command | None
            if checkpoint_ref is not None:
                config = (
                    HostingRunnableConfig(config)
                    .with_checkpoint_ref(checkpoint_ref)
                    .runnable_config
                )
            checkpoint_reads = _checkpoint_reads.get()
            if checkpoint_reads is not None:
                if (
                    getattr(self.build_runnable_config, "__func__", None)
                    is not ResponsesHostServer.build_runnable_config
                ):
                    checkpoint_reads.cache = None
                checkpoint_reads.pin(getattr(self._graph, "checkpointer", None), config)

            if self._is_response_branch(request, context) and checkpoint_ref is None:
                # shortcut: Assume no unanswered tool calls; validate parent outputs
                # in follow-up.
                _validate_branch_state(await self._graph.aget_state(config), config)

            if checkpoint_ref is not None:
                # Crash-recovered re-entry. The graph's own persistent
                # checkpointer holds the mid-turn state, so resume it (input
                # ``None``) rather than re-injecting the original input. If the
                # response has no checkpoint yet, replay the request through
                # the normal input / HITL parsing path below.
                logger.debug("Recovery: resuming graph from persisted checkpoint")
                graph_input = None

            else:
                if recovering:
                    logger.debug("Recovery: replaying request input")
                # Detect a pause from a previous turn and try to resume it.
                checkpoint_snapshot = await _get_state_snapshot(self._graph, config)
                pending = _pending_interrupts(checkpoint_snapshot)
                if pending:
                    _add_request_hosting_features(HostingFeature.HITL)
                    # HITL:
                    # Rejection short-circuits the turn into ``response.failed``
                    # so a client-issued ``mcp_approval_response{approve:false}``
                    # is not silently dropped.
                    approval_error = await self.detect_rejection(
                        request, context, pending
                    )
                    if approval_error is not None:
                        terminal_attempted = True
                        yield stream.emit_failed(
                            code="interrupt_rejected",
                            message=approval_error,
                        )
                        return
                    resume_command, consumed_call_ids = await self.build_resume_command(
                        request, context, pending
                    )

                if pending and resume_command is None:
                    # Graph is paused but the client did not supply a matching
                    # ``function_call_output``. Re-emitting the pending
                    # interrupts (instead of driving the graph with fresh
                    # input) keeps the conversation in a recoverable state and
                    # avoids sending an unbalanced message list — with a
                    # dangling ``AskHuman``-style tool_call — to the model.
                    async for event in emit_interrupts(pending, stream):
                        yield event
                    ref = HostingRunnableConfig(config).checkpoint_ref
                    if ref is not None:
                        task_storage.store_checkpoint_ref(ref)
                        if updates_conversation_chain:
                            await self._conversation_chain_store.set(
                                conversation_chain_id,
                                CONVERSATION_CHECKPOINT_KEY,
                                ref.to_dict(),
                            )
                    completed_event = stream.emit_completed()
                    terminal_attempted = True
                    yield completed_event
                    return

                if resume_command is not None:
                    graph_input = resume_command
                else:
                    graph_input = await self.build_input(
                        request, context, skip_call_ids=consumed_call_ids
                    )
                    if (
                        self._graph_has_checkpointer
                        and self._messages_reducer is not None
                    ):
                        committed_snapshot = await _get_committed_state_snapshot(
                            self._graph, config, checkpoint_snapshot
                        )
                        _sanitize_checkpointed_graph_input(
                            committed_snapshot, graph_input, self._messages_reducer
                        )

            active_interrupts: list["Interrupt"] = []
            async with _closing_stream(
                self._graph.astream(
                    graph_input,
                    config=config,
                    stream_mode=self._stream_modes,
                    durability=self._durability,
                )
            ) as graph_stream:
                graph_stream = track_pending_interrupts(graph_stream, active_interrupts)
                async for event in stream_graph_to_events(
                    graph_stream,
                    stream,
                    cancellation_signal=cancellation_signal,
                    shutdown_signal=context.shutdown,
                    usage=usage,
                ):
                    yield event
            checkpoint_ref = task_storage.checkpoint_ref
            if checkpoint_ref is not None and updates_conversation_chain:
                await self._conversation_chain_store.set(
                    conversation_chain_id,
                    CONVERSATION_CHECKPOINT_KEY,
                    checkpoint_ref.to_dict(),
                )
            if context.shutdown.is_set():
                await context.exit_for_recovery()
            if cancellation_signal.is_set():
                if context.client_cancelled:
                    terminal_attempted = True
                    yield stream.emit_failed(
                        code="cancelled",
                        message="Request was cancelled.",
                        usage=usage.response_usage,
                    )
                else:
                    # Steering supersedes this turn without cancelling it.
                    # Preserve its checkpointed partial output and let the
                    # queued turn begin from this response as its parent.
                    completed_event = stream.emit_completed(usage=usage.response_usage)
                    terminal_attempted = True
                    yield completed_event
                return

            # The updates stream carries the exact active set for this run;
            # checkpoint task history may retain answered parallel siblings.
            new_pending = (
                tuple(active_interrupts) if self._graph_has_checkpointer else ()
            )
            if new_pending:
                _add_request_hosting_features(HostingFeature.HITL)
                async for event in emit_interrupts(new_pending, stream):
                    yield event

            completed_event = stream.emit_completed(usage=usage.response_usage)
            terminal_attempted = True
            yield completed_event
        except Exception as exc:  # noqa: BLE001
            if terminal_attempted:
                raise
            logger.exception("LangGraph response handler failed")
            code, message = _map_responses_error(exc)
            if (
                isinstance(exc, _CleanupTimeoutError)
                and exc.resource == "graph_iterator"
            ):
                # Unsettled writes cannot advance the chain or complete steering.
                if context.shutdown.is_set():
                    await context.exit_for_recovery()
                if cancellation_signal.is_set() and context.client_cancelled:
                    code, message = "cancelled", "Request was cancelled."
            failed_error = (code, message)

        if failed_error is not None:
            yield stream.emit_failed(
                code=failed_error[0],
                message=failed_error[1],
                usage=usage.response_usage,
            )

    # ------------------------------------------------------------------
    # Recovery helpers (resilient background responses)
    # ------------------------------------------------------------------

    def _new_stream(
        self, request: CreateResponse, context: ResponseContext
    ) -> ResponseEventStream:
        """Create the event stream, seeding it on a recovered entry.

        On a crash-recovered entry the framework hands us the last
        resiliently-persisted snapshot as ``context.persisted_response``. We
        seed the stream from it so the phases already checkpointed before the
        crash are present in ``stream.response.output`` (and the output-index
        allocator continues past them). The subsequent ``response.in_progress``
        then carries those items as the client-visible reset point, and the
        graph — resumed from its own checkpoint — only appends the remaining
        phases. On a fresh entry we build an empty envelope from the request.
        """
        if context.is_recovery and context.persisted_response is not None:
            stream = ResponseEventStream(
                response_id=context.response_id,
                response=context.persisted_response,
            )
        else:
            stream = ResponseEventStream(
                response_id=context.response_id,
                request=request,
            )

        metadata = dict(stream.response.get("metadata") or {})
        metadata[METADATA_STEERABLE_CONVERSATION] = str(
            self._steerable_conversations
        ).lower()
        stream.response["metadata"] = metadata
        return stream

    # ------------------------------------------------------------------
    # Internal — registered as the @response_handler. Wraps handle_create
    # so subclasses only need to override the async method.
    # ------------------------------------------------------------------

    async def _handle_create_async_gen(
        self,
        request: CreateResponse,
        context: ResponseContext,
        cancellation_signal: asyncio.Event,
    ) -> AsyncIterator[Any]:
        features = self._hosting_features
        terminal_emitted = False
        handler_exhausted = False
        with closing(_request_selection(context).checkpoint_reads) as checkpoint_reads:
            try:
                async with state_store_client_scope(bind=False) as factory:
                    events = self.handle_create(request, context, cancellation_signal)

                    async def close() -> None:
                        close = getattr(events, "aclose", None)
                        if close is not None:
                            with (
                                factory.bind(),
                                checkpoint_reads.bind(),
                                _hosting_feature_scope(features),
                            ):
                                await _close_resource(
                                    close, "handler_iterator", factory
                                )

                    async with _finish_cleanup(close()):
                        while True:
                            # AgentServer can resume this iterator in a different Task.
                            with (
                                factory.bind(),
                                checkpoint_reads.bind(),
                                _hosting_feature_scope(features),
                            ):
                                try:
                                    event = await anext(events)
                                except StopAsyncIteration:
                                    handler_exhausted = True
                                    return
                                finally:
                                    features = _request_hosting_features.get()
                            if _is_terminal_response_event(event):
                                terminal_emitted = True
                            yield event
            except Exception as exc:  # noqa: BLE001
                if not (terminal_emitted and handler_exhausted):
                    raise
                if isinstance(exc, _CleanupTimeoutError):
                    logger.error(
                        "Hosting cleanup failed after terminal response event: "
                        "resource=%s error_type=%s",
                        exc.resource,
                        type(exc).__name__,
                    )
                else:
                    logger.error(
                        "Hosting cleanup failed after terminal response event: "
                        "error_type=%s",
                        type(exc).__name__,
                    )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_graph_schema(graph: "CompiledStateGraph") -> None:
        builder = getattr(graph, "builder", None)
        state_schema = (
            getattr(builder, "state_schema", None) if builder is not None else None
        )
        if state_schema is None:
            # Older graphs may not expose a builder; trust the user.
            return
        if is_messages_state_schema(state_schema):
            return
        raise ValueError(
            "ResponsesHostServer's default request converter only "
            "supports graphs whose state schema declares a 'messages' field. "
            "Subclass ResponsesHostServer and override `build_input` "
            "(and optionally `handle_create`) to host custom-state graphs."
        )
