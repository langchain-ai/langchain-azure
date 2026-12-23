# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Convert Responses API requests into LangGraph ``MessagesState`` input."""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import re
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Iterable, Sequence, TypeGuard
from urllib.parse import unquote, unquote_to_bytes

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.tool import ToolCall

from ._hitl import hitl_call_ids
from ._openai import HOSTED_FILE_REFERENCE

if TYPE_CHECKING:
    from azure.ai.agentserver.responses.models import (
        FunctionCallOutputItemParam,
        ItemFunctionToolCall,
        ItemMessage,
        MessageContentInputTextContent,
        MessageContentOutputTextContent,
    )

logger = logging.getLogger(__name__)

_DATA_URL_RE = re.compile(r"^data:([^,]*),(.*)$", re.IGNORECASE | re.DOTALL)

_ROLE_TO_MESSAGE_CLS: dict[
    str, type[HumanMessage] | type[SystemMessage] | type[AIMessage]
] = {
    "user": HumanMessage,
    "system": SystemMessage,
    "developer": SystemMessage,
    "assistant": AIMessage,
}


def _is_function_call(item: Any) -> TypeGuard[ItemFunctionToolCall]:
    return isinstance(item, dict) and item.get("type") == "function_call"


def _is_function_call_output(item: Any) -> TypeGuard[FunctionCallOutputItemParam]:
    return isinstance(item, dict) and item.get("type") == "function_call_output"


def _is_message(item: Any) -> TypeGuard[ItemMessage]:
    return isinstance(item, dict) and item.get("type") == "message"


def _is_text_content(
    part: Any,
) -> TypeGuard[MessageContentInputTextContent | MessageContentOutputTextContent]:
    return isinstance(part, dict) and part.get("type") in {
        "input_text",
        "output_text",
    }


def items_to_messages(
    items: Sequence[Any],
    *,
    skip_call_ids: Iterable[str] = (),
) -> list[AnyMessage]:
    """Translate resolved Responses API items into LangChain messages.

    Accepts the typed ``Item`` subtypes returned by
    :meth:`ResponseContext.get_input_items`. Items that do not map cleanly
    to a LangChain message type are skipped.

    HITL wire-protocol items are *always* dropped, whether or not the
    caller lists them in *skip_call_ids*: the ``function_call`` sentinel
    this host emits for a pending interrupt and the
    ``function_call_output`` answering it are transport plumbing, and
    replaying them as a tool-call round trip would put a reserved internal
    function name into the model's context. See :func:`.hitl_call_ids`.

    Args:
        items: Resolved input items from the request.
        skip_call_ids: ``function_call`` / ``function_call_output`` items
            whose ``call_id`` is in this set are skipped. Used by the
            HITL resume path to keep the resume ``function_call_output``
            out of the regular message channel.

    Returns:
        A list of LangChain messages suitable for a ``MessagesState`` graph.
    """
    reserved = hitl_call_ids(items)
    if reserved:
        logger.debug(
            "Dropping %d HITL sentinel call id(s) from graph input.", len(reserved)
        )
    skip = frozenset(skip_call_ids) | reserved
    messages: list[AnyMessage] = []
    index = 0
    while index < len(items):
        item = items[index]
        if _is_function_call(item):
            tool_calls: list[ToolCall] = []
            while index < len(items):
                function_call = items[index]
                if not _is_function_call(function_call):
                    break
                if not skip or function_call["call_id"] not in skip:
                    tool_calls.append(_function_call_to_tool_call(function_call))
                index += 1
            if tool_calls:
                messages.append(AIMessage(content="", tool_calls=tool_calls))
            continue

        if skip and _item_call_id(item) in skip:
            index += 1
            continue
        message = _item_to_message(item)
        if message is not None:
            messages.append(message)
        index += 1
    return messages


def _item_call_id(item: Any) -> str | None:
    if _is_function_call(item):
        return item["call_id"]
    if _is_function_call_output(item):
        return item["call_id"]
    return None


def _item_to_message(item: Any) -> AnyMessage | None:
    if _is_message(item):
        content = _content_to_message_content(item["content"])
        role = item["role"]
        role_value = getattr(role, "value", role)
        cls = _ROLE_TO_MESSAGE_CLS.get(str(role_value))
        if cls is None:
            return None
        return cls(content=content)

    if _is_function_call(item):
        return AIMessage(
            content="",
            tool_calls=[_function_call_to_tool_call(item)],
        )

    if _is_function_call_output(item):
        output = _content_to_message_content(item["output"])
        return ToolMessage(content=output or "", tool_call_id=item["call_id"])

    return None


def _function_call_to_tool_call(item: ItemFunctionToolCall) -> ToolCall:
    arguments = item["arguments"]
    try:
        args = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        args = {}
    return ToolCall(id=item["call_id"], name=item["name"], args=args)


def _content_to_message_content(content: Any) -> str | list[str | dict[str, Any]]:
    if isinstance(content, list) and any(
        isinstance(part, dict)
        and (
            part.get("type") in {"input_image", "input_file"} or part.get("annotations")
        )
        for part in content
    ):
        rich_parts = [
            {**deepcopy(part), "type": "text"}
            if _is_text_content(part)
            else _attachment_to_content_block(part)
            for part in content
        ]
        return rich_parts
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if _is_text_content(part):
                text = part["text"]
                if text:
                    parts.append(text)
            elif isinstance(part, dict):
                dict_text = part.get("text")
                if isinstance(dict_text, str):
                    parts.append(dict_text)
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content) if content is not None else ""


def _parse_data_url(value: str) -> tuple[str, str] | None:
    """Return the media type and base64 payload of a data URL."""
    match = _DATA_URL_RE.match(value)
    if match is None:
        return None
    meta, payload = match.groups()
    tokens = [token.strip() for token in meta.split(";")]
    is_base64 = len(tokens) >= 2 and tokens[-1].lower() == "base64"
    data = (
        unquote(payload)
        if is_base64
        else base64.b64encode(unquote_to_bytes(payload)).decode("ascii")
    )
    return tokens[0].lower(), data


def _normalize_image_data_url(url: Any) -> Any:
    if not isinstance(url, str):
        return url
    parsed = _parse_data_url(url)
    if parsed is None:
        return url
    mime_type, payload = parsed
    if not mime_type:
        return url
    return f"data:{mime_type};base64,{payload}"


def _attachment_to_content_block(part: Any) -> Any:
    part = deepcopy(part)
    if not isinstance(part, dict):
        return part
    if part.get("type") == "input_image":
        if not part.get("image_url"):
            # LangChain's OpenAI adapter cannot serialize standard image file IDs.
            part["detail"] = part.get("detail") or "auto"
            return part
        image_block: dict[str, Any] = {
            "type": "image_url",
            "image_url": {
                "url": _normalize_image_data_url(part["image_url"]),
                "detail": part.get("detail") or "auto",
            },
        }
        if part.get("prompt_cache_breakpoint") is not None:
            image_block["prompt_cache_breakpoint"] = part["prompt_cache_breakpoint"]
        return image_block
    if part.get("type") == "input_file":
        if part.get("detail") is not None:
            # The OpenAI adapter drops explicit file rendering detail when
            # converting standard file blocks to Responses inputs.
            return part
        block: dict[str, Any] = {"type": "file"}
        extras: dict[str, Any] = {}
        if filename := part.get("filename"):
            extras["filename"] = filename
            if part.get("file_id") or part.get("file_url"):
                extras[HOSTED_FILE_REFERENCE] = True
        if part.get("prompt_cache_breakpoint") is not None:
            extras["prompt_cache_breakpoint"] = part["prompt_cache_breakpoint"]
        if extras:
            block["extras"] = extras
        if part.get("file_id"):
            block["file_id"] = part["file_id"]
        elif part.get("file_url"):
            block["url"] = part["file_url"]
        elif file_data := part.get("file_data"):
            parsed = _parse_data_url(file_data) if isinstance(file_data, str) else None
            if parsed is not None:
                mime_type, data = parsed
            else:
                mime_type = ""
                data = file_data
            filename_str = filename if isinstance(filename, str) else ""
            resolved_mime = (
                mime_type
                or mimetypes.guess_type(filename_str)[0]
                or "application/octet-stream"
            )
            block.update(mime_type=resolved_mime, base64=data)
        else:
            return part
        return block
    return part


def build_messages_input(
    items: Sequence[Any],
    *,
    instructions: str | None = None,
    skip_call_ids: Iterable[str] = (),
) -> dict[str, list[AnyMessage]]:
    """Build a ``{"messages": [...]}`` LangGraph input from resolved items.

    Prepends a ``SystemMessage`` when *instructions* is non-empty. Empty
    item lists yield an empty messages list — callers should typically have
    at least one user message before invoking the graph.

    Incomplete tool-call sequences are filtered out: any ``AIMessage`` whose
    ``tool_calls`` are not answered by contiguous ``ToolMessage`` responses,
    and any orphan or out-of-order ``ToolMessage``, are dropped. This prevents
    poisoned conversation history — e.g. one containing a
    ``function_call_output`` from a prior failed request — from producing a
    message list the chat model would reject ("messages with role 'tool' must
    be a response to a preceding message with 'tool_calls'").

    Args:
        items: Resolved input items from the request.
        instructions: Optional system instructions from the request.
        skip_call_ids: Forwarded to :func:`items_to_messages`. Used by the
            HITL resume path to filter out the resume ``function_call_output``.

    Returns:
        The ``{"messages": [...]}`` payload accepted by ``MessagesState`` graphs.
    """
    messages: list[AnyMessage] = []
    if instructions:
        messages.append(SystemMessage(content=instructions))
    messages.extend(
        _filter_incomplete_tool_calls(
            items_to_messages(items, skip_call_ids=skip_call_ids)
        )
    )
    return {"messages": messages}


def _filter_incomplete_tool_calls(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Drop incomplete tool-call sequences from a message list.

    Keeps only contiguous, matched ``AIMessage.tool_calls`` and
    ``ToolMessage`` groups (or messages that aren't tool-call related).
    Specifically:

    - An ``AIMessage`` is kept only when each distinct call ID has exactly
      one response in the immediately following ``ToolMessage`` group.
    - Any orphan, out-of-order, or duplicate ``ToolMessage`` is dropped.

    This mirrors the defensive filter used by
    ``azure-ai-agentserver-langgraph``.
    """
    result: list[AnyMessage] = []
    index = 0
    while index < len(messages):
        msg = messages[index]
        if not isinstance(msg, AIMessage) or not getattr(msg, "tool_calls", None):
            if not isinstance(msg, ToolMessage):
                result.append(msg)
            index += 1
            continue

        call_ids = [_tool_call_id(call) for call in msg.tool_calls]
        valid_call_ids = [
            call_id for call_id in call_ids if isinstance(call_id, str) and call_id
        ]
        response_end = index + 1
        while response_end < len(messages) and isinstance(
            messages[response_end], ToolMessage
        ):
            response_end += 1
        responses = messages[index + 1 : response_end]
        response_counts: dict[str, int] = {}
        for response in responses:
            call_id = getattr(response, "tool_call_id", None)
            if isinstance(call_id, str) and call_id:
                response_counts[call_id] = response_counts.get(call_id, 0) + 1

        if (
            len(valid_call_ids) == len(call_ids)
            and len(set(valid_call_ids)) == len(valid_call_ids)
            and all(response_counts.get(call_id) == 1 for call_id in valid_call_ids)
        ):
            result.append(msg)
            result.extend(
                response
                for response in responses
                if getattr(response, "tool_call_id", None) in valid_call_ids
            )
        index = response_end
    return result


def _tool_call_id(tc: Any) -> str | None:
    if isinstance(tc, dict):
        value = tc.get("id")
    else:
        value = getattr(tc, "id", None)
    return value if isinstance(value, str) and value else None


def build_messages_input_from_text(
    text: str,
    *,
    instructions: str | None = None,
) -> dict[str, list[AnyMessage]]:
    """Build a ``{"messages": [...]}`` payload from a single user text string.

    Convenience wrapper used by the Invocations converter when the body is
    already a plain string.

    Args:
        text: The user's message text.
        instructions: Optional system instructions.

    Returns:
        The ``{"messages": [...]}`` payload.
    """
    messages: list[AnyMessage] = []
    if instructions:
        messages.append(SystemMessage(content=instructions))
    if text:
        messages.append(HumanMessage(content=text))
    return {"messages": messages}
