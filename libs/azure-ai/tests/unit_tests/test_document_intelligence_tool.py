"""Unit tests for AzureAIDocumentIntelligenceTool."""

from __future__ import annotations

import base64
import os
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

    def test_absolute_paths_through_directory_symlinks(self, root: Path) -> None:
        link = root.parent / "documents-link"
        try:
            link.symlink_to(root, target_is_directory=True)
        except OSError:
            pytest.skip("Symlinks are not supported here.")

        for root_dir, directory in ((link, link), (link, root), (root, link)):
            tool, client = _make_tool(root_dir=str(root_dir))
            source = str(directory / "document.pdf")
            tool.invoke({"source": source, "source_type": "path"})
            assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}

    def test_path_casing_follows_the_filesystem(self, root: Path) -> None:
        alternate = root.with_name(root.name.upper())
        alternate.mkdir(exist_ok=True)
        document = alternate / "document.pdf"
        tool, client = _make_tool(root_dir=str(root))

        if alternate.samefile(root):
            tool.invoke({"source": str(document), "source_type": "path"})
            assert _sent_body(client) == {"base64Source": _DOCUMENT_BASE64}
        else:
            document.write_bytes(b"outside")
            with pytest.raises(ValueError, match="inside 'root_dir'"):
                tool.invoke({"source": str(document), "source_type": "path"})
            client.begin_analyze_document.assert_not_called()

    def test_rejects_path_outside_root_dir(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        for source in (
            "../outside.pdf",
            str(root.parent / "outside.pdf"),
            str(root.parent / "missing" / "document.pdf"),
        ):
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

    @pytest.mark.parametrize("before_stat", [False, True])
    @pytest.mark.parametrize("without_nofollow", [False, True])
    def test_rejects_leaf_swapped_for_outside_symlink(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        before_stat: bool,
        without_nofollow: bool,
    ) -> None:
        document = root / "document.pdf"
        replacement = root / "replacement.pdf"
        try:
            replacement.symlink_to(root.parent / "outside.pdf")
        except OSError:
            pytest.skip("Symlinks are not supported here.")
        tool, client = _make_tool(root_dir=str(root))
        real_open = os.open
        real_close = os.close
        real_resolve = AzureAIDocumentIntelligenceTool._resolve_local_path
        open_fds: set[int] = set()
        swapped = False

        def swap_leaf() -> None:
            nonlocal swapped
            document.rename(root / "original.pdf")
            replacement.rename(document)
            swapped = True

        def resolving_then_swapping(
            instance: AzureAIDocumentIntelligenceTool, source: str
        ) -> Path:
            path = real_resolve(instance, source)
            if before_stat:
                swap_leaf()
            return path

        def swapping_open(path: Any, flags: int, **kwargs: Any) -> int:
            if not before_stat:
                swap_leaf()
            fd = real_open(path, flags, **kwargs)
            open_fds.add(fd)
            return fd

        def tracking_close(fd: int) -> None:
            open_fds.discard(fd)
            real_close(fd)

        if without_nofollow:
            monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
        monkeypatch.setattr(
            AzureAIDocumentIntelligenceTool,
            "_resolve_local_path",
            resolving_then_swapping,
        )
        monkeypatch.setattr(os, "open", swapping_open)
        monkeypatch.setattr(os, "close", tracking_close)
        read = MagicMock(wraps=os.read)
        monkeypatch.setattr(os, "read", read)

        try:
            with pytest.raises((ValueError, OSError)):
                tool.invoke({"source": "document.pdf", "source_type": "path"})
            assert swapped
            read.assert_not_called()
            client.begin_analyze_document.assert_not_called()
        finally:
            assert not open_fds

    def test_rejects_trailing_directory_separator(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        for separator in (os.sep, os.altsep):
            if separator is None:
                continue
            with pytest.raises(ValueError, match="regular file"):
                tool.invoke(
                    {"source": f"document.pdf{separator}", "source_type": "path"}
                )

        client.begin_analyze_document.assert_not_called()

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

        with pytest.raises((ValueError, PermissionError, IsADirectoryError)):
            tool.invoke({"source": "subdir", "source_type": "path"})

        assert not open_fds
        client.begin_analyze_document.assert_not_called()

    def test_propagates_directory_open_error(
        self, root: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (root / "subdir").mkdir()
        tool, client = _make_tool(root_dir=str(root))
        denied = PermissionError("Access denied")
        monkeypatch.setattr(os, "open", MagicMock(side_effect=denied))

        with pytest.raises(PermissionError) as exc_info:
            tool.invoke({"source": "subdir", "source_type": "path"})

        assert exc_info.value is denied
        client.begin_analyze_document.assert_not_called()

    def test_rejects_oversized_file(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root), max_file_size=4)

        with pytest.raises(ValueError, match="maximum size"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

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

    def test_reads_empty_local_document(self, root: Path) -> None:
        (root / "empty.pdf").write_bytes(b"")
        tool, client = _make_tool(root_dir=str(root))

        tool.invoke({"source": "empty.pdf", "source_type": "path"})

        assert _sent_body(client) == {"base64Source": ""}

    def test_default_max_file_size(self) -> None:
        tool, _ = _make_tool()

        assert tool.max_file_size == 50 * 1024 * 1024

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

    def test_rejects_mutated_root_dir(self, root: Path) -> None:
        other = root.parent / "other"
        other.mkdir()
        (other / "document.pdf").write_bytes(b"other-bytes")
        tool, client = _make_tool(root_dir=str(root))
        tool.root_dir = str(other)

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    def test_rejects_root_replaced_by_symlink(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))
        other = root.with_name("other")
        other.mkdir()
        (other / "document.pdf").write_bytes(b"outside")
        root.rename(root.with_name("original"))
        try:
            root.symlink_to(other, target_is_directory=True)
        except OSError:
            pytest.skip("Symlinks are not supported here.")

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @pytest.mark.parametrize("move_original", [False, True])
    def test_rejects_retargeted_root_symlink(
        self, root: Path, move_original: bool
    ) -> None:
        link = root.with_name("current")
        try:
            link.symlink_to(root, target_is_directory=True)
        except OSError:
            pytest.skip("Symlinks are not supported here.")
        tool, client = _make_tool(root_dir=str(link))

        other = root.with_name("other")
        if move_original:
            # The link still reaches the original directory, but its old path does not.
            root.rename(other)
            root.mkdir()
            (root / "document.pdf").write_bytes(b"outside")
        else:
            other.mkdir()
        link.unlink()
        link.symlink_to(other, target_is_directory=True)

        with pytest.raises(ValueError, match="originally configured directory"):
            tool.invoke({"source": "document.pdf", "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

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

    def test_redacts_credential_from_root_validation_errors(
        self, tmp_path: Path
    ) -> None:
        sentinel = "SENTINEL-API-KEY-12345"
        invalid_roots = [
            "",
            "   ",
            str(tmp_path / "link" / ".."),
            str(tmp_path / "bad\x00dir"),
            str(tmp_path / "does-not-exist"),
        ]
        not_a_dir = tmp_path / "file.txt"
        not_a_dir.write_bytes(b"hi")
        invalid_roots.append(str(not_a_dir))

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

    def test_revalidation_preserves_original_root(self, root: Path) -> None:
        tool, _ = _make_tool(root_dir=str(root))
        original_resolved = tool._root_resolved

        validated = AzureAIDocumentIntelligenceTool.model_validate(tool)
        assert validated._root_path == tool._root_path
        assert validated._root_resolved == original_resolved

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

    def test_preserves_missing_subdir_and_file_errors(self, root: Path) -> None:
        tool, client = _make_tool(root_dir=str(root))

        for source in ("missing_dir/document.pdf", "missing.pdf"):
            with pytest.raises(FileNotFoundError):
                tool.invoke({"source": source, "source_type": "path"})

        client.begin_analyze_document.assert_not_called()

    @pytest.mark.skipif(
        os.name == "nt", reason="chmod cannot remove read access on Windows."
    )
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
