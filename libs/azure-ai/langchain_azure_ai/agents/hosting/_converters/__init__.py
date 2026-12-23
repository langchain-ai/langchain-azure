# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Internal converter package.

Provides request/stream/final translation between LangGraph and the Azure
AI Responses / Invocations APIs.
"""

import importlib
from typing import TYPE_CHECKING, Any

from ._hitl import (
    HITL_FUNCTION_NAME,
    HITL_MCP_SERVER_LABEL,
    detect_pending_interrupts,
    emit_interrupts,
    hitl_call_ids,
    interrupt_arguments_json,
    interrupt_output_items,
    parse_resume_command,
    track_pending_interrupts,
    validate_approval_responses,
)
from ._request import (
    build_messages_input,
    build_messages_input_from_text,
    items_to_messages,
)
from ._utils import (
    extract_reasoning_summary_fragments,
    extract_text,
    is_messages_state_schema,
    last_ai_message_text,
)

if TYPE_CHECKING:
    from ._final import state_to_events
    from ._stream import UsageAccumulator, stream_graph_to_events

__all__ = [
    "HITL_FUNCTION_NAME",
    "HITL_MCP_SERVER_LABEL",
    "build_messages_input",
    "build_messages_input_from_text",
    "detect_pending_interrupts",
    "emit_interrupts",
    "extract_reasoning_summary_fragments",
    "extract_text",
    "hitl_call_ids",
    "interrupt_arguments_json",
    "interrupt_output_items",
    "is_messages_state_schema",
    "items_to_messages",
    "last_ai_message_text",
    "parse_resume_command",
    "state_to_events",
    "stream_graph_to_events",
    "track_pending_interrupts",
    "validate_approval_responses",
    "UsageAccumulator",
]

_module_lookup = {
    "UsageAccumulator": "langchain_azure_ai.agents.hosting._converters._stream",
    "state_to_events": "langchain_azure_ai.agents.hosting._converters._final",
    "stream_graph_to_events": "langchain_azure_ai.agents.hosting._converters._stream",
}


def __getattr__(name: str) -> Any:
    if name in _module_lookup:
        module = importlib.import_module(_module_lookup[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
