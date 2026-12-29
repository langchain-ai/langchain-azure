"""Tool that queries the Azure AI Document Intelligence API."""

from __future__ import annotations

import base64
import errno
import logging
import os
import stat
from pathlib import Path, PureWindowsPath
from typing import Annotated, Any, Dict, List, Literal, Optional

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import ArgsSchema, BaseTool
from pydantic import BaseModel, Field, PrivateAttr, SkipValidation, model_validator

from langchain_azure_ai._resources import AIServicesService

try:
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
    from azure.core.credentials import AzureKeyCredential
except ImportError as ex:
    raise ImportError(
        "To use Azure AI Document Intelligence tool, please install the"
        "'azure-ai-documentintelligence' package: "
        "`pip install azure-ai-documentintelligence` or install the 'tools' "
        "extra: `pip install langchain-azure-ai[tools]`"
    ) from ex

logger = logging.getLogger(__name__)

_SUPPORTS_ANCHORED_OPEN = (
    os.open in os.supports_dir_fd
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_NONBLOCK")
)
"""Whether files can be opened safely relative to a directory descriptor."""

_READ_CHUNK_SIZE = 64 * 1024
"""Chunk size in bytes used when reading local documents."""


class DocumentInput(BaseModel):
    """The input document for the Azure AI Document Intelligence tool."""

    source_type: Literal["url", "path", "base64"] = "url"
    """The type of the document source, either 'url', 'path', or 'base64'."""

    source: str
    """The document source, either a URL, a local file path, or a base64 string.
    Local paths must be inside the tool's ``root_dir``."""


class AzureAIDocumentIntelligenceTool(BaseTool, AIServicesService):
    """Tool that queries the Azure AI Document Intelligence API."""

    _client: DocumentIntelligenceClient = PrivateAttr()  # pyright: ignore[reportUndefinedVariable]
    _root_path: Optional[str] = PrivateAttr(default=None)
    _root_resolved: Optional[str] = PrivateAttr(default=None)
    _root_identity: Optional[tuple[int, int]] = PrivateAttr(default=None)
    _root_is_symlink: bool = PrivateAttr(default=False)

    name: str = "azure_ai_document_intelligence"
    """The name of the tool."""

    description: str = (
        "Extracts structured content from documents using Azure AI Document "
        "Intelligence. Analyzes PDFs, images, and Office files to extract text, "
        "tables, key-value pairs, and form fields with high-accuracy OCR. Ideal for "
        "parsing invoices, receipts, forms, contracts, and documents requiring "
        "structured data extraction. Accepts URLs or base64 strings. Local file "
        "paths are accepted only when the tool is configured with a root_dir, "
        "and relative paths are resolved against that directory."
        "Returns text content, tables with preserved formatting, and document "
        "metadata."
    )
    """The description of the tool."""

    args_schema: Annotated[Optional[ArgsSchema], SkipValidation()] = DocumentInput
    """The input args schema for the tool."""

    model_id: str = "prebuilt-layout"
    """The model ID to use for document analysis. If not specified, the 
    prebuilt-document model will be used."""

    root_dir: Optional[str] = None
    """Directory that local documents may be read from when ``source_type`` is
    ``"path"``. A relative directory is resolved against the working directory
    when the tool is created. On platforms supporting anchored directory opens
    (``dir_fd``, ``O_DIRECTORY``, ``O_NOFOLLOW``, and ``O_NONBLOCK``), the
    directory must exist at initialization and retain the same identity on
    later reads. Relative paths are resolved against this directory, and paths
    outside it are rejected. On platforms without anchored directory opens,
    local paths are rejected with ``NotImplementedError``. If not set, local
    paths are disabled."""

    max_file_size: int = Field(default=500 * 1024 * 1024, gt=0)
    """Maximum size in bytes of a local document read with ``source_type``
    ``"path"``. Defaults to 500 MiB."""

    @model_validator(mode="after")
    def initialize_client(self) -> AzureAIDocumentIntelligenceTool:
        """Initialize the Azure AI Document Intelligence client."""
        if self.root_dir is not None:
            # Anchor a relative root and bind its identity now so a later chdir,
            # replacement, or symlink retarget cannot redirect reads.
            root_path = os.path.abspath(self.root_dir)
            self.root_dir = root_path
            self._root_path = root_path
            self._root_resolved = os.path.realpath(root_path)
            if _SUPPORTS_ANCHORED_OPEN:
                self._root_is_symlink = os.path.islink(root_path)
                root_fd = self._open_root_dir()
                try:
                    root_stat = os.fstat(root_fd)
                    self._root_identity = (root_stat.st_dev, root_stat.st_ino)
                finally:
                    os.close(root_fd)

        credential = (
            AzureKeyCredential(self.credential)
            if isinstance(self.credential, str)
            else self.credential
        )

        self._client = DocumentIntelligenceClient(
            endpoint=self.endpoint,  # type: ignore[arg-type]
            credential=credential,  # type: ignore[arg-type]
            **self.client_kwargs,  # type: ignore[arg-type]
        )
        return self

    def _parse_tables(self, tables: List[Any]) -> List[Any]:
        """Parse tables from the document analysis result."""
        result = []
        for table in tables:
            rc, cc = table.row_count, table.column_count
            _table = [["" for _ in range(cc)] for _ in range(rc)]
            for cell in table.cells:
                _table[cell.row_index][cell.column_index] = cell.content
            result.append(_table)
        return result

    def _parse_kv_pairs(self, kv_pairs: List[Any]) -> List[Any]:
        """Parse key-value pairs from the document analysis result."""
        result = []
        for kv_pair in kv_pairs:
            key = kv_pair.key.content if kv_pair.key else ""
            value = kv_pair.value.content if kv_pair.value else ""
            result.append((key, value))
        return result

    def _relative_parts(self, source: str) -> tuple[str, ...]:
        """Return the path components of ``source`` relative to ``root_dir``."""
        outside = ValueError("Document path must be inside 'root_dir'.")
        root = Path(self._root_path or "")
        resolved_root = Path(self._root_resolved or "")
        path = Path(source)
        if path.is_absolute() or PureWindowsPath(source).drive:
            # Compare against the configured and resolved roots captured at
            # initialization so symlink roots keep working without following
            # a later retarget.
            for base in (root, resolved_root):
                try:
                    path = path.relative_to(base)
                    break
                except ValueError:
                    continue
            else:
                raise outside

        parts = tuple(part for part in path.parts if part != ".")
        escapes = ("..", "") + tuple(
            part for part in parts if PureWindowsPath(part).drive
        )
        if any(part in escapes for part in parts):
            raise outside
        return parts

    def _open_root_dir(
        self, *, expected_identity: Optional[tuple[int, int]] = None
    ) -> int:
        """Open ``_root_path`` as a directory and optionally check its identity."""
        changed = ValueError(
            "'root_dir' no longer refers to the originally configured directory."
        )
        missing = ValueError("'root_dir' must be an existing directory.")
        if self._root_path is None:
            raise missing

        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK
        if not self._root_is_symlink:
            flags |= os.O_NOFOLLOW
        try:
            dir_fd = os.open(self._root_path, flags)
        except OSError as ex:
            # BSD/macOS may report ENOTDIR instead of ELOOP with
            # O_DIRECTORY | O_NOFOLLOW.
            if ex.errno == errno.ELOOP or (
                not self._root_is_symlink
                and ex.errno == errno.ENOTDIR
                and os.path.islink(self._root_path)
            ):
                raise changed from ex
            raise missing from ex

        if expected_identity is not None:
            try:
                root_stat = os.fstat(dir_fd)
            except OSError as ex:
                os.close(dir_fd)
                raise missing from ex
            if (root_stat.st_dev, root_stat.st_ino) != expected_identity:
                os.close(dir_fd)
                raise changed
        return dir_fd

    def _open_local_document(self, parts: tuple[str, ...]) -> int:
        """Open a file below ``root_dir`` without following symlinks."""
        outside = ValueError("Document path must be inside 'root_dir'.")
        not_regular = ValueError("Document path must point to a regular file.")
        if not parts:
            raise not_regular

        # Walk one component at a time from the verified root descriptor so a
        # directory swapped for a symlink cannot redirect the open.
        dir_fd = self._open_root_dir(expected_identity=self._root_identity)
        try:
            for part in parts[:-1]:
                try:
                    next_fd = os.open(
                        part,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK,
                        dir_fd=dir_fd,
                    )
                except (FileNotFoundError, PermissionError):
                    raise
                except OSError as ex:
                    raise outside from ex
                os.close(dir_fd)
                dir_fd = next_fd
            try:
                return os.open(
                    parts[-1],
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=dir_fd,
                )
            except (FileNotFoundError, PermissionError):
                raise
            except OSError as ex:
                raise outside from ex
        finally:
            os.close(dir_fd)

    def _read_local_document(self, source: str) -> bytes:
        """Read a local document that is confined to ``root_dir``."""
        if self.root_dir is None:
            raise ValueError(
                "Local document paths are disabled. Set 'root_dir' on the tool "
                "to allow reading files from that directory."
            )
        if not _SUPPORTS_ANCHORED_OPEN:
            raise NotImplementedError(
                "Local document paths are not supported on this platform because "
                "race-safe anchored directory opens are unavailable."
            )
        if (
            self._root_path is None
            or self._root_resolved is None
            or self._root_identity is None
            or os.path.abspath(self.root_dir) != self._root_path
        ):
            raise ValueError(
                "'root_dir' no longer refers to the originally configured directory."
            )

        fd = self._open_local_document(self._relative_parts(source))
        try:
            # Validate the raw descriptor before reading so directories and
            # already-oversized files are rejected without wrapping or large
            # buffer allocations.
            file_stat = os.fstat(fd)
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError("Document path must point to a regular file.")
            if file_stat.st_size > self.max_file_size:
                raise ValueError(
                    f"Document exceeds the maximum size of {self.max_file_size} bytes."
                )

            chunks: list[bytes] = []
            total_size = 0
            read_limit = self.max_file_size + 1
            while total_size < read_limit:
                chunk = os.read(fd, min(_READ_CHUNK_SIZE, read_limit - total_size))
                if not chunk:
                    break
                chunks.append(chunk)
                total_size += len(chunk)
        finally:
            os.close(fd)

        if total_size > self.max_file_size:
            raise ValueError(
                f"Document exceeds the maximum size of {self.max_file_size} bytes."
            )
        return b"".join(chunks)

    def _document_analysis(self, source: str, source_type: str) -> Dict:
        """Analyze a document using the Document Intelligence client."""
        if source_type == "base64" or (
            source_type == "url" and source.startswith("data:")
        ):
            if source.startswith("data:"):
                base64_content = source.split(",", 1)[1]
            else:
                base64_content = source

            document_bytes = base64.b64decode(base64_content)
            poller = self._client.begin_analyze_document(
                model_id=self.model_id,
                body=AnalyzeDocumentRequest(bytes_source=document_bytes),  # type: ignore[call-overload]
            )
        elif source_type == "path":
            document_bytes = self._read_local_document(source)
            poller = self._client.begin_analyze_document(
                model_id=self.model_id,
                body=AnalyzeDocumentRequest(bytes_source=document_bytes),  # type: ignore[call-overload]
            )
        elif source_type == "url":
            poller = self._client.begin_analyze_document(
                model_id=self.model_id, body=AnalyzeDocumentRequest(url_source=source)
            )
        else:
            raise ValueError(f"Invalid document source type: {source_type}")

        result = poller.result()
        res_dict = {}

        if result.content is not None:
            res_dict["content"] = result.content

        if result.tables is not None:
            res_dict["tables"] = self._parse_tables(result.tables)  # type: ignore[assignment]

        if result.key_value_pairs is not None:
            res_dict["key_value_pairs"] = self._parse_kv_pairs(result.key_value_pairs)  # type: ignore[assignment]

        return res_dict

    def _format_document_analysis_result(self, document_analysis_result: Dict) -> str:
        """Format the document analysis result into a readable string."""
        formatted_result = []
        if "content" in document_analysis_result:
            formatted_result.append(
                f"Content: {document_analysis_result['content']}".replace("\n", " ")
            )

        if "tables" in document_analysis_result:
            for i, table in enumerate(document_analysis_result["tables"]):
                formatted_result.append(f"Table {i}: {table}".replace("\n", " "))

        if "key_value_pairs" in document_analysis_result:
            for kv_pair in document_analysis_result["key_value_pairs"]:
                formatted_result.append(
                    f"{kv_pair[0]}: {kv_pair[1]}".replace("\n", " ")
                )

        return "\n".join(formatted_result)

    def _run(
        self,
        source: str,
        source_type: str = "url",
        *,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Use the tool."""
        # try:
        document_analysis_result = self._document_analysis(
            source, source_type=source_type
        )
        if not document_analysis_result:
            return "No good document analysis result was found"

        return self._format_document_analysis_result(document_analysis_result)
        # except Exception as ex:
        #    raise RuntimeError(f"Error while running {self.name}: {ex}") from ex
