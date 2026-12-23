# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Classify hosting exceptions without importing optional model SDKs."""

from __future__ import annotations

import inspect
import sys

from azure.core.exceptions import (
    HttpResponseError,
    ServiceRequestTimeoutError,
    ServiceResponseTimeoutError,
)
from httpx import HTTPStatusError, TimeoutException
from langchain_core.exceptions import ContextOverflowError
from langgraph.errors import NodeTimeoutError
from pydantic import ValidationError

_INPUT_ERROR_CODES = {"context_length_exceeded", "content_filter"}
_UPSTREAM_ERROR_CODES = {
    400: "upstream_bad_request",
    401: "upstream_authentication_failed",
    403: "upstream_permission_denied",
    429: "rate_limit_exceeded",
}


def loaded_exception_type(
    module_name: str, attr_name: str
) -> type[BaseException] | None:
    """Return an exception class from an already-initialized module, if present."""
    module = sys.modules.get(module_name)
    if module is None:
        return None
    candidate = inspect.getattr_static(module, attr_name, None)
    if isinstance(candidate, type) and issubclass(candidate, BaseException):
        return candidate
    return None


def _is_model_sdk_error(exc: Exception, attr_name: str) -> bool:
    for module_name in ("openai", "anthropic"):
        exc_type = loaded_exception_type(module_name, attr_name)
        if exc_type is not None and isinstance(exc, exc_type):
            return True
    return False


def _upstream_http_status(exc: Exception) -> int | None:
    status: int | None
    if isinstance(exc, HTTPStatusError):
        status = exc.response.status_code
    elif isinstance(exc, HttpResponseError) or _is_model_sdk_error(
        exc, "APIStatusError"
    ):
        status = getattr(exc, "status_code", None)
    else:
        return None
    return status if isinstance(status, int) and 400 <= status <= 599 else None


def invocation_error_attributes(exc: Exception) -> dict[str, str | int]:
    """Return a bounded error code and any HTTP status recorded by a dependency."""
    status = _upstream_http_status(exc)
    provider_code = getattr(exc, "code", None) if status == 400 else None
    if isinstance(exc, ContextOverflowError):
        code = "context_length_exceeded"
    elif isinstance(exc, ValidationError):
        code = "validation_error"
    elif isinstance(
        exc,
        (
            TimeoutError,
            TimeoutException,
            NodeTimeoutError,
            ServiceRequestTimeoutError,
            ServiceResponseTimeoutError,
        ),
    ) or _is_model_sdk_error(exc, "APITimeoutError"):
        code = "timeout"
    elif status is None:
        code = "internal_error"
    elif (
        status == 400
        and isinstance(provider_code, str)
        and provider_code in _INPUT_ERROR_CODES
    ):
        code = provider_code
    elif status >= 500:
        code = "upstream_server_error"
    else:
        code = _UPSTREAM_ERROR_CODES.get(status, "upstream_client_error")

    attributes: dict[str, str | int] = {"error.code": code}
    if status is not None:
        attributes["error.upstream_http_status_code"] = status
    return attributes
