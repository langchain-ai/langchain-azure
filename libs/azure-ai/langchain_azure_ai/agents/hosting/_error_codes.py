# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Classify hosting exceptions without importing optional model SDKs."""

from __future__ import annotations

import inspect
import sys

from azure.core.exceptions import HttpResponseError
from httpx import HTTPStatusError, TimeoutException
from langchain_core.exceptions import ContextOverflowError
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


def invocation_error_attributes(exc: Exception) -> dict[str, str | int]:
    """Return a bounded error code and any HTTP status recorded by a dependency."""
    if isinstance(exc, ContextOverflowError):
        return {"error.code": "context_length_exceeded"}
    if isinstance(exc, ValidationError):
        return {"error.code": "validation_error"}
    if isinstance(exc, (TimeoutError, TimeoutException)):
        return {"error.code": "timeout"}

    status: int | None
    if isinstance(exc, HTTPStatusError):
        status = exc.response.status_code
    elif isinstance(exc, HttpResponseError) or any(
        cls is not None and isinstance(exc, cls)
        for cls in (
            loaded_exception_type("openai", "APIStatusError"),
            loaded_exception_type("anthropic", "APIStatusError"),
        )
    ):
        status = getattr(exc, "status_code", None)
    else:
        status = None

    if not isinstance(status, int) or not 400 <= status <= 599:
        return {"error.code": "internal_error"}

    provider_code = getattr(exc, "code", None)
    if (
        status == 400
        and isinstance(provider_code, str)
        and provider_code in _INPUT_ERROR_CODES
    ):
        code = provider_code
    elif status >= 500:
        code = "upstream_server_error"
    else:
        code = _UPSTREAM_ERROR_CODES.get(status, "upstream_client_error")
    return {"error.code": code, "error.upstream_http_status_code": status}
