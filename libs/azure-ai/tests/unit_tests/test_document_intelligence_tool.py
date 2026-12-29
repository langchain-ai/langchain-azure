"""Unit tests for AzureAIDocumentIntelligenceTool."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from azure.ai.documentintelligence.models import AnalyzeResult

from langchain_azure_ai.tools.services import document_intelligence
from langchain_azure_ai.tools.services.document_intelligence import (
    AzureAIDocumentIntelligenceTool,
)

_SUPPORTS_ANCHORED_OPEN = document_intelligence._SUPPORTS_ANCHORED_OPEN
_SKIP_WITHOUT_ANCHORED_OPEN = pytest.mark.skipif(
    not _SUPPORTS_ANCHORED_OPEN,
    reason=(
        "Requires anchored directory opens "
        "(dir_fd, O_DIRECTORY, O_NOFOLLOW, and O_NONBLOCK)."
    ),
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

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_path_source(self, tmp_path: Path) -> None:
        tool, client = _make_tool(root_dir=str(tmp_path))
        document = tmp_path / "document.pdf"
        document.write_bytes(_DOCUMENT_BYTES)

        output = tool.invoke({"source": str(document), "source_type": "path"})

        assert output == "Content: hello"
        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    @_SKIP_WITHOUT_ANCHORED_OPEN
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

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_relative_path_inside_root_dir(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        tool.invoke({"source": "document.pdf", "source_type": "path"})

        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_path_outside_root_dir(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        for source in ("../outside.pdf", str(root.parent / "outside.pdf")):
            with pytest.raises(ValueError, match="inside 'root_dir'"):
                tool.invoke({"source": source, "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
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

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_directory(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        with pytest.raises(ValueError, match="regular file"):
            tool.invoke({"source": ".", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_real_subdirectory_and_closes_descriptor(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (root / "subdir").mkdir()
        tool, client = _make_tool(root_dir=str(root))
        real_open = os.open
        real_close = os.close
        open_fds: set[int] = set()

        def tracking_open(*args: Any, **kwargs: Any) -> int:
            fd = real_open(*args, **kwargs)
            open_fds.add(fd)
            return fd

        def tracking_close(fd: int) -> None:
            open_fds.discard(fd)
            real_close(fd)

        monkeypatch.setattr(os, "open", tracking_open)
        monkeypatch.setattr(os, "close", tracking_close)

        with pytest.raises(ValueError, match="regular file"):
            tool.invoke({"source": "subdir", "source_type": "path"})

        assert not open_fds
        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_oversized_file(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root), max_file_size=4)

        with pytest.raises(ValueError, match="maximum size"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_oversized_file_before_reading(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool, client = _make_tool(root_dir=str(root), max_file_size=4)

        def fail_read(fd: int, size: int) -> bytes:
            pytest.fail(f"os.read should not be called (fd={fd}, size={size})")

        monkeypatch.setattr(os, "read", fail_read)

        with pytest.raises(ValueError, match="maximum size"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_reads_local_document_in_bounded_chunks(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(document_intelligence, "_READ_CHUNK_SIZE", 4)
        tool, client = _make_tool(root_dir=str(root))
        real_read = os.read
        read_sizes: list[int] = []

        def recording_read(fd: int, size: int) -> bytes:
            read_sizes.append(size)
            return real_read(fd, size)

        monkeypatch.setattr(os, "read", recording_read)

        tool.invoke({"source": "document.pdf", "source_type": "path"})

        assert read_sizes
        assert all(size <= 4 for size in read_sizes)
        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_relative_root_dir_is_anchored_at_construction(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(root.parent)
        tool, client = _make_tool(root_dir="documents")
        other = root.parent / "other"
        (other / "documents").mkdir(parents=True)
        (other / "documents" / "document.pdf").write_bytes(b"other-bytes")
        monkeypatch.chdir(other)

        tool.invoke({"source": "document.pdf", "source_type": "path"})

        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_replaced_root_dir(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))
        backup = root.parent / "backup"
        replacement = root.parent / "replacement"
        replacement.mkdir()
        (replacement / "document.pdf").write_bytes(b"other-bytes")
        root.rename(backup)
        replacement.rename(root)

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_root_dir_replaced_with_symlink(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))
        backup = root.parent / "backup"
        other = root.parent / "other"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"other-bytes")
        root.rename(backup)
        try:
            root.symlink_to(other)
        except OSError:
            pytest.skip("Symlinks are not supported here.")

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_retargeted_symlink_root_dir(self, root: Path) -> None:
        link = root.parent / "documents-link"
        other = root.parent / "other"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"other-bytes")
        try:
            link.symlink_to(root)
        except OSError:
            pytest.skip("Symlinks are not supported here.")

        tool, client = _make_tool(root_dir=str(link))
        tool.invoke({"source": "document.pdf", "source_type": "path"})
        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}
        client.begin_analyze_document.reset_mock()

        link.unlink()
        link.symlink_to(other)

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_mutated_root_dir(self, root: Path) -> None:
        other = root.parent / "other"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"other-bytes")
        tool, client = _make_tool(root_dir=str(root))
        tool.root_dir = str(other)

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    def test_rejects_local_path_without_anchored_open(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool, client = _make_tool(root_dir=str(root))
        monkeypatch.setattr(document_intelligence, "_SUPPORTS_ANCHORED_OPEN", False)

        def fail_open(*args: Any, **kwargs: Any) -> int:
            pytest.fail(f"os.open should not be called ({args}, {kwargs})")

        monkeypatch.setattr(os, "open", fail_open)

        with pytest.raises(NotImplementedError, match="anchored directory opens"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_file_swapped_for_symlink_before_open(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool, client = _make_tool(root_dir=str(root))
        real_open = os.open

        def swapping_open(path: Any, flags: int, **kwargs: Any) -> int:
            if path == "document.pdf" and "dir_fd" in kwargs:
                (root / "document.pdf").unlink()
                (root / "document.pdf").symlink_to(root.parent / "outside.pdf")
            return real_open(path, flags, **kwargs)

        monkeypatch.setattr(os, "open", swapping_open)

        with pytest.raises(ValueError, match="inside 'root_dir'"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_file_that_grows_while_reading(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool, client = _make_tool(
            root_dir=str(root), max_file_size=len(_DOCUMENT_BYTES)
        )
        real_read = os.read
        grew = False

        def growing_read(fd: int, size: int) -> bytes:
            nonlocal grew
            if not grew:
                grew = True
                with open(root / "document.pdf", "ab") as growing:
                    growing.write(b"more")
            return real_read(fd, size)

        monkeypatch.setattr(os, "read", growing_read)

        with pytest.raises(ValueError, match="maximum size"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_preserves_missing_subdir_and_file_errors(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        for source in ("missing_dir/document.pdf", "missing.pdf"):
            with pytest.raises(FileNotFoundError):
                tool.invoke({"source": source, "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_preserves_permission_errors(self, root: Path) -> None:
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("Root ignores file permission checks.")

        restricted_dir = root / "restricted_dir"
        restricted_dir.mkdir()
        (restricted_dir / "document.pdf").write_bytes(_DOCUMENT_BYTES)
        restricted_file = root / "restricted.pdf"
        restricted_file.write_bytes(_DOCUMENT_BYTES)
        tool, client = _make_tool(root_dir=str(root))

        restricted_dir.chmod(0)
        restricted_file.chmod(0)
        try:
            for source in ("restricted_dir/document.pdf", "restricted.pdf"):
                with pytest.raises(PermissionError):
                    tool.invoke({"source": source, "source_type": "path"})
        finally:
            restricted_dir.chmod(0o700)
            restricted_file.chmod(0o600)

        client.begin_analyze_document.assert_not_called()

    def test_description_explains_root_dir(self) -> None:
        tool, _ = _make_tool()

        assert "root_dir" in tool.description
