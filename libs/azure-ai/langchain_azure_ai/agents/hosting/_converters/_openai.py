# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Preserve hosted Responses file metadata across the OpenAI adapter."""

from __future__ import annotations

from functools import wraps
from types import ModuleType
from typing import Any, Literal

from wrapt import register_post_import_hook

HOSTED_FILE_REFERENCE = "azure_ai_hosted_file_reference"


def _preserve_file_reference_filename(module: ModuleType) -> None:
    # ChatOpenAI translates standard URL and ID blocks without their filename.
    # Restore it only on Responses file references normalized by this host.
    convert = getattr(module, "convert_to_openai_data_block", None)
    if convert is None:
        return

    @wraps(convert)
    def convert_with_filename(
        block: dict[str, Any],
        api: Literal["chat/completions", "responses"] = "chat/completions",
    ) -> dict[str, Any]:
        converted: dict[str, Any] = convert(block, api=api)
        if converted.get("type") != "input_file" or "filename" in converted:
            return converted
        extras = block.get("extras")
        if isinstance(extras, dict) and extras.get(HOSTED_FILE_REFERENCE):
            if filename := extras.get("filename"):
                return {**converted, "filename": filename}
        return converted

    module.__dict__["convert_to_openai_data_block"] = convert_with_filename


register_post_import_hook(
    _preserve_file_reference_filename, "langchain_openai.chat_models.base"
)
