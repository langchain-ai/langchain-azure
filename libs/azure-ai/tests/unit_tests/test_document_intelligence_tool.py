"""Unit tests for AzureAIDocumentIntelligenceTool."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from azure.ai.documentintelligence.models import AnalyzeResult

from langchain_azure_ai.tools.services.document_intelligence import (
    AzureAIDocumentIntelligenceTool,
)

_DOCUMENT_URL = "https://example.com/document.pdf"
_DOCUMENT_BYTES = b"document-bytes"
_DOCUMENT_BASE64 = base64.b64encode(_DOCUMENT_BYTES).decode()


def _make_tool(**extra: Any) -> tuple[AzureAIDocumentIntelligenceTool, MagicMock]:
    """Create an AzureAIDocumentIntelligenceTool whose service client is mocked."""
    tool = AzureAIDocumentIntelligenceTool(
        endpoint="https://test.cognitiveservices.azure.com",
        credential="test-key",
        **extra,
    )
    client = MagicMock()
    client.begin_analyze_document.return_value.result.return_value = AnalyzeResult(
        {
            "apiVersion": "2024-11-30",
            "modelId": "prebuilt-layout",
            "content": "hello",
            "pages": [],
        }
    )
    tool._client = client
    return tool, client


def _sent_body(client: MagicMock) -> dict[str, str]:
    client.begin_analyze_document.assert_called_once()
    return client.begin_analyze_document.call_args.kwargs["body"].as_dict()


class TestRun:
    def test_url_source(self) -> None:
        tool, client = _make_tool()

        output = tool.invoke({"source": _DOCUMENT_URL, "source_type": "url"})

        assert output == "Content: hello"
        assert _sent_body(client) == {"urlSource": _DOCUMENT_URL}

    def test_path_source(self, tmp_path: Path) -> None:
        tool, client = _make_tool(root_dir=str(tmp_path))
        document = tmp_path / "document.pdf"
        document.write_bytes(_DOCUMENT_BYTES)

        output = tool.invoke({"source": str(document), "source_type": "path"})

        assert output == "Content: hello"
        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    async def test_path_source_async(self, tmp_path: Path) -> None:
        tool, client = _make_tool(root_dir=str(tmp_path))
        document = tmp_path / "document.pdf"
        document.write_bytes(_DOCUMENT_BYTES)

        output = await tool.ainvoke({"source": str(document), "source_type": "path"})

        assert output == "Content: hello"
        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    def test_base64_source(self) -> None:
        tool, client = _make_tool()

        tool.invoke({"source": _DOCUMENT_BASE64, "source_type": "base64"})

        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    def test_data_url_source(self) -> None:
        tool, client = _make_tool()
        source = f"data:application/pdf;base64,{_DOCUMENT_BASE64}"

        tool.invoke({"source": source, "source_type": "url"})

        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}


class TestLocalPathRestrictions:
    @pytest.fixture
    def root(self, tmp_path: Path) -> Path:
        root = tmp_path / "documents"
        root.mkdir()
        (root / "document.pdf").write_bytes(_DOCUMENT_BYTES)
        (tmp_path / "outside.pdf").write_bytes(_DOCUMENT_BYTES)
        return root

    def test_path_is_disabled_without_root_dir(self, root: Path) -> None:
        tool, client = _make_tool()

        with pytest.raises(ValueError, match="root_dir"):
            tool.invoke({"source": str(root / "document.pdf"), "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    def test_relative_path_inside_root_dir(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        tool.invoke({"source": "document.pdf", "source_type": "path"})

        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    def test_rejects_path_outside_root_dir(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        for source in ("../outside.pdf", str(root.parent / "outside.pdf")):
            with pytest.raises(ValueError, match="inside 'root_dir'"):
                tool.invoke({"source": source, "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    def test_rejects_symlink_outside_root_dir(self, root: Path) -> None:
        link = root / "link.pdf"
        try:
            link.symlink_to(root.parent / "outside.pdf")
        except OSError:
            pytest.skip("Symlinks are not supported here.")
        tool, client = _make_tool(root_dir=str(root))

        with pytest.raises(ValueError, match="inside 'root_dir'"):
            tool.invoke({"source": "link.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    def test_rejects_directory(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        with pytest.raises(ValueError, match="regular file"):
            tool.invoke({"source": ".", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    def test_rejects_oversized_file(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root), max_file_size=4)

        with pytest.raises(ValueError, match="maximum size"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()
