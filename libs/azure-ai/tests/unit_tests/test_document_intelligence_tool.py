"""Unit tests for AzureAIDocumentIntelligenceTool."""

from __future__ import annotations

import base64
import copy
import os
import subprocess
import sys
import threading
import tracemalloc
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from azure.ai.documentintelligence.models import AnalyzeResult
from pydantic import ValidationError

from langchain_azure_ai.tools.services import document_intelligence
from langchain_azure_ai.tools.services.document_intelligence import (
    AzureAIDocumentIntelligenceTool,
)

_SUPPORTS_ANCHORED_OPEN = document_intelligence._supports_anchored_open()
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
        real_dup = os.dup
        real_close = os.close
        real_beneath = document_intelligence._open_beneath_root
        open_fds: set[int] = set()

        def tracking_open(*args: Any, **kwargs: Any) -> int:
            fd = real_open(*args, **kwargs)
            open_fds.add(fd)
            return fd

        def tracking_dup(fd: int) -> int:
            dup_fd = real_dup(fd)
            open_fds.add(dup_fd)
            return dup_fd

        def tracking_beneath(root_fd: int, rel_path: str) -> int:
            fd = real_beneath(root_fd, rel_path)
            open_fds.add(fd)
            return fd

        def tracking_close(fd: int) -> None:
            open_fds.discard(fd)
            real_close(fd)

        monkeypatch.setattr(os, "open", tracking_open)
        monkeypatch.setattr(os, "dup", tracking_dup)
        monkeypatch.setattr(os, "close", tracking_close)
        monkeypatch.setattr(
            document_intelligence, "_open_beneath_root", tracking_beneath
        )

        with pytest.raises(ValueError, match="regular file"):
            tool.invoke({"source": "subdir", "source_type": "path"})

        assert not open_fds
        client.begin_analyze_document.assert_not_called()
        tool.close()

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
    def test_reads_local_document_without_double_buffering(self, root: Path) -> None:
        file_size = 2 * 1024 * 1024
        large = root / "large.pdf"
        large.write_bytes(b"a" * file_size)
        tool, _ = _make_tool(root_dir=str(root))

        tracemalloc.start()
        try:
            data = tool._read_local_document("large.pdf")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert len(data) == file_size
        assert peak < int(file_size * 1.5)

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_reads_local_document_that_shrinks_while_reading(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool, client = _make_tool(root_dir=str(root))
        real_read = os.read
        shrank = False

        def shrinking_read(fd: int, size: int) -> bytes:
            nonlocal shrank
            if not shrank:
                shrank = True
                (root / "document.pdf").write_bytes(_DOCUMENT_BYTES[:6])
            return real_read(fd, size)

        monkeypatch.setattr(os, "read", shrinking_read)

        tool.invoke({"source": "document.pdf", "source_type": "path"})

        expected = base64.b64encode(_DOCUMENT_BYTES[:6]).decode()
        assert _sent_body(client) == {"base64Source": expected}

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_reads_local_document_that_grows_within_limit(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        document = root / "growing.pdf"
        document.write_bytes(_DOCUMENT_BYTES[:6])
        tool, client = _make_tool(
            root_dir=str(root), max_file_size=len(_DOCUMENT_BYTES)
        )
        real_read = os.read
        grew = False

        def growing_read(fd: int, size: int) -> bytes:
            nonlocal grew
            if not grew:
                grew = True
                document.write_bytes(_DOCUMENT_BYTES)
            return real_read(fd, size)

        monkeypatch.setattr(os, "read", growing_read)

        tool.invoke({"source": "growing.pdf", "source_type": "path"})

        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_reads_empty_local_document(self, root: Path) -> None:
        (root / "empty.pdf").write_bytes(b"")
        tool, client = _make_tool(root_dir=str(root))

        tool.invoke({"source": "empty.pdf", "source_type": "path"})

        assert _sent_body(client) == {"base64Source": ""}

    def test_default_max_file_size(self) -> None:
        tool, _ = _make_tool()

        assert tool.max_file_size == 50 * 1024 * 1024
        assert tool.max_concurrent_local_reads == 2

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
        monkeypatch.setattr(
            document_intelligence, "_supports_anchored_open", lambda: False
        )

        def fail_open(*args: Any, **kwargs: Any) -> int:
            pytest.fail(f"os.open should not be called ({args}, {kwargs})")

        monkeypatch.setattr(os, "open", fail_open)

        with pytest.raises(NotImplementedError, match="whole-path confinement"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    def test_import_and_url_tool_do_not_probe_backend(self) -> None:
        script = (
            "from langchain_azure_ai.tools.services import document_intelligence as di;"
            "assert di._CONFINED_OPEN_BACKEND_CHECKED is False;"
            "di.AzureAIDocumentIntelligenceTool("
            "endpoint='https://test.cognitiveservices.azure.com',"
            "credential='test-key');"
            "assert di._CONFINED_OPEN_BACKEND_CHECKED is False"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_parent_component_in_root_dir(self, root: Path) -> None:
        link = root.parent / "documents-link"
        sibling = root / "sub"
        sibling.mkdir()
        try:
            link.symlink_to(sibling)
        except OSError:
            pytest.skip("Symlinks are not supported here.")

        with pytest.raises(ValidationError, match=r"\.\."):
            _make_tool(root_dir=str(link / ".."))

        tool, client = _make_tool(root_dir=str(root))
        tool.root_dir = str(link / "..")
        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})
        client.begin_analyze_document.assert_not_called()
        tool.close()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_retargeted_root_during_initialization(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        link = root.parent / "documents-link"
        other = root.parent / "other"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"other-bytes")
        try:
            link.symlink_to(root)
        except OSError:
            pytest.skip("Symlinks are not supported here.")

        real_open = os.open
        real_close = os.close
        open_fds: set[int] = set()
        retargeted = False

        def retargeting_open(path: Any, flags: int, **kwargs: Any) -> int:
            nonlocal retargeted
            fd = real_open(path, flags, **kwargs)
            open_fds.add(fd)
            if not retargeted and str(path) == str(link):
                retargeted = True
                link.unlink()
                link.symlink_to(other)
            return fd

        def tracking_close(fd: int) -> None:
            open_fds.discard(fd)
            real_close(fd)

        monkeypatch.setattr(os, "open", retargeting_open)
        monkeypatch.setattr(os, "close", tracking_close)

        with pytest.raises(ValidationError, match="originally configured directory"):
            AzureAIDocumentIntelligenceTool(
                endpoint="https://test.cognitiveservices.azure.com",
                credential="test-key",
                root_dir=str(link),
            )

        assert retargeted
        assert not open_fds

    def test_redacts_credential_from_root_validation_errors(
        self, tmp_path: Path
    ) -> None:
        sentinel = "SENTINEL-API-KEY-12345"
        invalid_roots = [
            str(tmp_path / "link" / ".."),
            str(tmp_path / "bad\x00dir"),
            "",
        ]
        if _SUPPORTS_ANCHORED_OPEN:
            invalid_roots.append(str(tmp_path / "does-not-exist"))

        for root_dir in invalid_roots:
            for factory in (
                lambda r=root_dir: AzureAIDocumentIntelligenceTool(
                    endpoint="https://test.cognitiveservices.azure.com",
                    credential=sentinel,
                    root_dir=r,
                ),
                lambda r=root_dir: AzureAIDocumentIntelligenceTool.model_validate(
                    {
                        "endpoint": "https://test.cognitiveservices.azure.com",
                        "credential": sentinel,
                        "root_dir": r,
                    }
                ),
            ):
                with pytest.raises(ValidationError) as exc_info:
                    factory()
                err = exc_info.value
                assert sentinel not in str(err)
                assert sentinel not in repr(err)
                assert sentinel not in str(err.errors())
                assert sentinel not in err.json()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_deleted_and_recreated_root_dir(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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

        tool, client = _make_tool(root_dir=str(root))
        assert len(open_fds) == 1
        pinned_fd = next(iter(open_fds))
        original_stat = os.fstat(pinned_fd)

        (root / "document.pdf").unlink()
        root.rmdir()
        root.mkdir()
        (root / "document.pdf").write_bytes(b"replacement-bytes")
        assert not os.path.samestat(original_stat, root.stat())

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()
        tool.close()
        tool.close()
        assert not open_fds

        with pytest.raises(ValueError, match="closed"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_context_manager_and_copy_close_pinned_root_once(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_open = os.open
        real_close = os.close
        closed_fds: list[int] = []
        opened_fds: list[int] = []

        def tracking_open(*args: Any, **kwargs: Any) -> int:
            fd = real_open(*args, **kwargs)
            opened_fds.append(fd)
            return fd

        def tracking_close(fd: int) -> None:
            closed_fds.append(fd)
            real_close(fd)

        monkeypatch.setattr(os, "open", tracking_open)
        monkeypatch.setattr(os, "close", tracking_close)

        with AzureAIDocumentIntelligenceTool(
            endpoint="https://test.cognitiveservices.azure.com",
            credential="test-key",
            root_dir=str(root),
        ) as tool:
            shallow = tool.model_copy()
            deep = tool.model_copy(deep=True)
            std_shallow = copy.copy(tool)
            std_deep = copy.deepcopy(tool)
            assert len(opened_fds) == 2
            for replica in (shallow, deep, std_shallow, std_deep):
                assert replica._root_dir_handle is tool._root_dir_handle
            deep.close()
            std_deep.close()

        assert closed_fds == opened_fds

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_close_during_in_flight_read_preserves_pinned_root(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other = root.parent / "other"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"outside-bytes")
        tool, client = _make_tool(root_dir=str(root))
        real_beneath = document_intelligence._open_beneath_root
        real_dup = os.dup
        real_close = os.close
        dup_fds: set[int] = set()
        reused_fd: int | None = None
        observed_root_match = False

        def tracking_dup(fd: int) -> int:
            dup_fd = real_dup(fd)
            dup_fds.add(dup_fd)
            return dup_fd

        def tracking_close(fd: int) -> None:
            dup_fds.discard(fd)
            real_close(fd)

        def closing_beneath(root_fd: int, rel_path: str) -> int:
            nonlocal reused_fd, observed_root_match
            tool.close()
            reused_fd = os.open(
                other,
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
            )
            observed_root_match = os.path.samestat(os.fstat(root_fd), root.stat())
            return real_beneath(root_fd, rel_path)

        monkeypatch.setattr(os, "dup", tracking_dup)
        monkeypatch.setattr(os, "close", tracking_close)
        monkeypatch.setattr(
            document_intelligence, "_open_beneath_root", closing_beneath
        )
        try:
            tool.invoke({"source": "document.pdf", "source_type": "path"})
        finally:
            if reused_fd is not None:
                real_close(reused_fd)

        assert observed_root_match
        assert not dup_fds
        assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

        with pytest.raises(ValueError, match="closed"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

    @_SKIP_WITHOUT_ANCHORED_OPEN
    @pytest.mark.skipif(os.name == "nt", reason="Colons are reserved on Windows.")
    def test_allows_colon_in_posix_filenames(self, root: Path) -> None:
        (root / "a:invoice.pdf").write_bytes(_DOCUMENT_BYTES)
        subdir = root / "dir"
        subdir.mkdir()
        (subdir / "a:invoice.pdf").write_bytes(_DOCUMENT_BYTES)
        tool, client = _make_tool(root_dir=str(root))

        for source in ("a:invoice.pdf", "dir/a:invoice.pdf"):
            client.begin_analyze_document.reset_mock()
            tool.invoke({"source": source, "source_type": "path"})
            assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

        tool.close()

    @pytest.mark.skipif(
        os.open not in os.supports_dir_fd
        or not (
            hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_NONBLOCK")
        ),
        reason="Requires POSIX directory open flags.",
    )
    @pytest.mark.parametrize(
        "exc",
        [
            ImportError("No module named '_ctypes'"),
            AttributeError("undefined symbol: syscall"),
        ],
    )
    def test_detect_confined_open_backend_handles_optional_linux_errors(
        self, monkeypatch: pytest.MonkeyPatch, exc: Exception
    ) -> None:
        monkeypatch.setattr(document_intelligence.sys, "platform", "linux")
        monkeypatch.setattr(document_intelligence.os.path, "isdir", lambda _: True)
        monkeypatch.setattr(document_intelligence.platform, "machine", lambda: "x86_64")

        def failing_openat2(dir_fd: int, rel_path: str) -> int:
            raise exc

        monkeypatch.setattr(document_intelligence, "_openat2_beneath", failing_openat2)

        assert document_intelligence._detect_confined_open_backend() is None

    @pytest.mark.skipif(
        os.open not in os.supports_dir_fd
        or not (
            hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_NONBLOCK")
        ),
        reason="Requires POSIX directory open flags.",
    )
    def test_detect_confined_open_backend_handles_missing_fcntl(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def failing_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "fcntl":
                raise ImportError("No module named 'fcntl'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(document_intelligence.sys, "platform", "darwin")
        monkeypatch.setattr(
            document_intelligence.os, "O_NOFOLLOW_ANY", 0x20000000, raising=False
        )
        monkeypatch.setattr(builtins, "__import__", failing_import)

        assert document_intelligence._detect_confined_open_backend() is None

    @pytest.mark.skipif(
        os.open not in os.supports_dir_fd
        or not (
            hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NOFOLLOW")
            and hasattr(os, "O_NONBLOCK")
        ),
        reason="Requires POSIX directory open flags.",
    )
    def test_detect_confined_open_backend_rejects_ignored_darwin_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_open = os.open

        def ignoring_open(path: Any, flags: int, **kwargs: Any) -> int:
            # Simulate a kernel that accepts the flag bit but still allows "..".
            return real_open(path, flags & ~0x00001000, **kwargs)

        monkeypatch.setattr(document_intelligence.sys, "platform", "darwin")
        monkeypatch.setattr(
            document_intelligence.os, "O_NOFOLLOW_ANY", 0x20000000, raising=False
        )
        monkeypatch.setattr(document_intelligence.os, "open", ignoring_open)

        assert document_intelligence._probe_darwin_resolve_beneath() is False
        assert document_intelligence._detect_confined_open_backend() is None

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_root_replaced_between_resolution_and_open(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other = root.parent / "other-root"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"other-bytes")
        real_open_root = AzureAIDocumentIntelligenceTool._open_root_dir
        opens = 0

        def replacing_open(
            self: AzureAIDocumentIntelligenceTool,
            *,
            expected_identity: Any = None,
        ) -> int:
            nonlocal opens
            opens += 1
            if opens == 2:
                root.rename(root.parent / "original-root")
                other.rename(root)
            return real_open_root(self, expected_identity=expected_identity)

        monkeypatch.setattr(
            AzureAIDocumentIntelligenceTool, "_open_root_dir", replacing_open
        )

        with pytest.raises(ValidationError, match="originally configured directory"):
            AzureAIDocumentIntelligenceTool(
                endpoint="https://test.cognitiveservices.azure.com",
                credential="test-key",
                root_dir=str(root),
            )

        assert opens >= 2

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_root_replaced_before_first_open(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other = root.parent / "other-root"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"other-bytes")
        real_realpath = os.path.realpath
        replaced = False

        def replacing_realpath(path: Any, *args: Any, **kwargs: Any) -> str:
            nonlocal replaced
            if not replaced and os.path.abspath(path) == os.path.abspath(root):
                replaced = True
                root.rename(root.parent / "original-root")
                other.rename(root)
            return real_realpath(path, *args, **kwargs)

        monkeypatch.setattr(os.path, "realpath", replacing_realpath)

        with pytest.raises(ValidationError, match="originally configured directory"):
            AzureAIDocumentIntelligenceTool(
                endpoint="https://test.cognitiveservices.azure.com",
                credential="test-key",
                root_dir=str(root),
            )

        assert replaced

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_revalidation_preserves_pinned_root_and_closed_state(
        self, root: Path
    ) -> None:
        tool, client = _make_tool(root_dir=str(root))
        pinned = tool._root_dir_handle
        replacement = root.parent / "replacement-root"
        replacement.mkdir()
        (replacement / "document.pdf").write_bytes(b"replacement-bytes")
        root.rename(root.parent / "original-root")
        replacement.rename(root)

        validated = AzureAIDocumentIntelligenceTool.model_validate(tool)
        assert validated._root_dir_handle is pinned
        assert validated._root_identity == tool._root_identity

        tool.close()
        revalidated = AzureAIDocumentIntelligenceTool.model_validate(tool)
        assert revalidated._root_dir_handle is None
        with pytest.raises(ValueError, match="closed"):
            revalidated.invoke({"source": "document.pdf", "source_type": "path"})
        client.begin_analyze_document.assert_not_called()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_deleted_or_relocated_root_before_containment(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (root / "subdir").mkdir()
        (root / "subdir" / "document.pdf").write_bytes(_DOCUMENT_BYTES)
        tool, client = _make_tool(root_dir=str(root))
        relocated = root.parent / f"{root.name} (deleted)"
        real_beneath = document_intelligence._open_beneath_root

        def relocating_open(root_fd: int, rel_path: str) -> int:
            # Rename after the pathname check so containment alone would see
            # the root and the file move together.
            fd = real_beneath(root_fd, rel_path)
            root.rename(relocated)
            return fd

        monkeypatch.setattr(
            document_intelligence, "_open_beneath_root", relocating_open
        )

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "subdir/document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()
        tool.close()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_deleted_root_with_relocated_subdirectory(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        subdir = root / "subdir"
        subdir.mkdir()
        (subdir / "document.pdf").write_bytes(_DOCUMENT_BYTES)
        tool, client = _make_tool(root_dir=str(root))
        deleted_sibling = root.parent / f"{root.name} (deleted)"
        real_beneath = document_intelligence._open_beneath_root

        def relocating_open(root_fd: int, rel_path: str) -> int:
            fd = real_beneath(root_fd, rel_path)
            # Linux reports a deleted directory as "<path> (deleted)".
            # Moving the opened subdirectory there can make containment pass.
            deleted_sibling.mkdir()
            subdir.rename(deleted_sibling / "subdir")
            (root / "document.pdf").unlink()
            root.rmdir()
            return fd

        monkeypatch.setattr(
            document_intelligence, "_open_beneath_root", relocating_open
        )

        with pytest.raises(
            ValueError,
            match="originally configured directory|inside 'root_dir'",
        ):
            tool.invoke({"source": "subdir/document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()
        tool.close()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_relocated_subdirectory_before_open(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        subdir = root / "subdir"
        subdir.mkdir()
        (subdir / "document.pdf").write_bytes(_DOCUMENT_BYTES)
        outside_subdir = root.parent / "outside_subdir"
        tool, client = _make_tool(root_dir=str(root))
        real_beneath = document_intelligence._open_beneath_root

        def relocating_open(root_fd: int, rel_path: str) -> int:
            subdir.rename(outside_subdir)
            (outside_subdir / "document.pdf").write_bytes(b"outside-bytes")
            return real_beneath(root_fd, rel_path)

        monkeypatch.setattr(
            document_intelligence, "_open_beneath_root", relocating_open
        )

        with pytest.raises(FileNotFoundError):
            tool.invoke({"source": "subdir/document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()
        tool.close()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_relocated_subdirectory_after_open(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        subdir = root / "subdir"
        subdir.mkdir()
        (subdir / "document.pdf").write_bytes(_DOCUMENT_BYTES)
        outside_subdir = root.parent / "outside_subdir"
        tool, client = _make_tool(root_dir=str(root))
        real_beneath = document_intelligence._open_beneath_root
        real_close = os.close
        opened_file_fds: set[int] = set()

        def relocating_open(root_fd: int, rel_path: str) -> int:
            fd = real_beneath(root_fd, rel_path)
            opened_file_fds.add(fd)
            subdir.rename(outside_subdir)
            return fd

        def tracking_close(fd: int) -> None:
            opened_file_fds.discard(fd)
            real_close(fd)

        monkeypatch.setattr(
            document_intelligence, "_open_beneath_root", relocating_open
        )
        monkeypatch.setattr(os, "close", tracking_close)

        with pytest.raises(ValueError, match="inside 'root_dir'"):
            tool.invoke({"source": "subdir/document.pdf", "source_type": "path"})

        assert not opened_file_fds
        client.begin_analyze_document.assert_not_called()
        tool.close()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_file_swapped_for_symlink_before_open(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool, client = _make_tool(root_dir=str(root))
        real_beneath = document_intelligence._open_beneath_root

        def swapping_open(root_fd: int, rel_path: str) -> int:
            if rel_path == "document.pdf":
                (root / "document.pdf").unlink()
                (root / "document.pdf").symlink_to(root.parent / "outside.pdf")
            return real_beneath(root_fd, rel_path)

        monkeypatch.setattr(document_intelligence, "_open_beneath_root", swapping_open)

        with pytest.raises(ValueError, match="inside 'root_dir'"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()
        tool.close()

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

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_rejects_excess_concurrent_local_reads(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root), max_concurrent_local_reads=1)
        started = threading.Event()
        release = threading.Event()
        analyze_result = client.begin_analyze_document.return_value.result.return_value

        def blocking_result() -> Any:
            started.set()
            assert release.wait(timeout=5)
            return analyze_result

        client.begin_analyze_document.return_value.result.side_effect = blocking_result
        errors: list[BaseException] = []

        def first_read() -> None:
            try:
                tool.invoke({"source": "document.pdf", "source_type": "path"})
            except Exception as ex:
                errors.append(ex)

        worker = threading.Thread(target=first_read)
        worker.start()
        assert started.wait(timeout=5)
        try:
            with pytest.raises(ValueError, match="concurrent local document reads"):
                tool.invoke({"source": "document.pdf", "source_type": "path"})
        finally:
            release.set()
            worker.join(timeout=5)

        assert not errors
        assert not worker.is_alive()
        tool.invoke({"source": "document.pdf", "source_type": "path"})
        tool.close()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_holds_read_slot_until_result_conversion_finishes(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tool, _ = _make_tool(root_dir=str(root), max_concurrent_local_reads=1)
        started = threading.Event()
        release = threading.Event()
        real_convert = tool._analysis_result_dict

        def blocking_convert(result: Any) -> dict[str, Any]:
            started.set()
            assert release.wait(timeout=5)
            return real_convert(result)

        monkeypatch.setattr(tool, "_analysis_result_dict", blocking_convert)
        errors: list[BaseException] = []

        def first_read() -> None:
            try:
                tool.invoke({"source": "document.pdf", "source_type": "path"})
            except Exception as ex:
                errors.append(ex)

        worker = threading.Thread(target=first_read)
        worker.start()
        assert started.wait(timeout=5)
        try:
            with pytest.raises(ValueError, match="concurrent local document reads"):
                tool.invoke({"source": "document.pdf", "source_type": "path"})
        finally:
            release.set()
            worker.join(timeout=5)

        assert not errors
        assert not worker.is_alive()
        tool.close()

    @_SKIP_WITHOUT_ANCHORED_OPEN
    def test_max_concurrent_local_reads_updates_and_model_copy(
        self, root: Path
    ) -> None:
        tool, client = _make_tool(root_dir=str(root), max_concurrent_local_reads=2)
        started = threading.Event()
        release = threading.Event()
        analyze_result = client.begin_analyze_document.return_value.result.return_value

        def blocking_result() -> Any:
            started.set()
            assert release.wait(timeout=5)
            return analyze_result

        client.begin_analyze_document.return_value.result.side_effect = blocking_result
        errors: list[BaseException] = []

        def run_read(target: AzureAIDocumentIntelligenceTool) -> None:
            try:
                target.invoke({"source": "document.pdf", "source_type": "path"})
            except Exception as ex:
                errors.append(ex)

        # Lowering from 2 to 1 rejects a second concurrent read.
        tool.max_concurrent_local_reads = 1
        worker = threading.Thread(target=run_read, args=(tool,))
        worker.start()
        assert started.wait(timeout=5)
        try:
            with pytest.raises(ValueError, match="concurrent local document reads"):
                tool.invoke({"source": "document.pdf", "source_type": "path"})
        finally:
            release.set()
            worker.join(timeout=5)
        assert not errors

        # Raising from 1 to 2 permits a second concurrent read.
        tool.max_concurrent_local_reads = 2
        started.clear()
        release.clear()
        worker = threading.Thread(target=run_read, args=(tool,))
        worker.start()
        assert started.wait(timeout=5)
        try:
            # A copy lowered to 1 shares the active count and is rejected.
            restricted = tool.model_copy(update={"max_concurrent_local_reads": 1})
            with pytest.raises(ValueError, match="concurrent local document reads"):
                restricted.invoke({"source": "document.pdf", "source_type": "path"})

            client.begin_analyze_document.return_value.result.side_effect = None
            tool.invoke({"source": "document.pdf", "source_type": "path"})
        finally:
            release.set()
            worker.join(timeout=5)
        assert not errors

        tool.max_concurrent_local_reads = 0
        with pytest.raises(ValueError, match="positive integer"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})
        tool.close()
