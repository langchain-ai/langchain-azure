"""Tool that queries the Azure AI Document Intelligence API."""

from __future__ import annotations

import base64
import logging
import os
import stat
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import ArgsSchema, BaseTool
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SkipValidation,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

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

_READ_CHUNK_SIZE = 64 * 1024
"""Chunk size in bytes used when reading local documents."""


class DocumentInput(BaseModel):
    """The input document for the Azure AI Document Intelligence tool."""

    source_type: Literal["url", "path", "base64"] = "url"
    """The type of the document source, either 'url', 'path', or 'base64'."""

    source: str
    """The document source, either a URL, a local file path, or a base64 string.
    Local paths must be inside the tool's ``root_dir`` and must not end in a
    directory separator."""


class AzureAIDocumentIntelligenceTool(BaseTool, AIServicesService):
    """Tool that queries the Azure AI Document Intelligence API."""

    _client: DocumentIntelligenceClient = PrivateAttr()  # pyright: ignore[reportUndefinedVariable]
    _root_path: Optional[str] = PrivateAttr(default=None)
    _root_resolved: Optional[str] = PrivateAttr(default=None)
    _root_stat: Optional[os.stat_result] = PrivateAttr(default=None)
    _root_initialized: bool = PrivateAttr(default=False)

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
    ``"path"``. Set ``root_dir`` when creating the tool. It must be an existing
    directory and must not be empty, contain NUL bytes, or contain ``".."`` path
    components. A relative directory is resolved against the working directory
    when the tool is created. Relative paths are resolved against this
    directory, and paths that resolve outside it are rejected. Both the
    configured and resolved root paths must keep pointing to the original
    directory. A symlink substituted for a validated file is rejected before any
    bytes are read. The application controls which files are available there,
    keeps the root directory and its parent paths in place for the lifetime of
    the tool instance, and manages concurrency across workers. If the
    application replaces the root directory, create a new tool instance. If not
    set, local paths are disabled."""

    max_file_size: int = Field(default=50 * 1024 * 1024, gt=0)
    """Maximum size in bytes of a local document read with ``source_type``
    ``"path"``. Defaults to 50 MiB. Local reads allocate a single buffer of the
    file size, and the Azure SDK's base64/JSON serialization creates additional
    temporary copies (roughly 4–5x the file size in peak memory per concurrent
    request); applications should manage concurrency accordingly."""

    def _root_validation_error(self, message: str) -> ValidationError:
        """Return a ``ValidationError`` scoped to ``root_dir`` without credentials."""
        return ValidationError.from_exception_data(
            self.__class__.__name__,
            [
                {
                    "type": PydanticCustomError("value_error", message),
                    "loc": ("root_dir",),
                    "input": self.root_dir,
                }
            ],
            hide_input=True,
        )

    @model_validator(mode="after")
    def initialize_client(self) -> AzureAIDocumentIntelligenceTool:
        """Initialize the Azure AI Document Intelligence client."""
        if not self._root_initialized:
            if self.root_dir is not None:
                # Reject empty values, NUL bytes, and parent components before
                # normalization so errors stay redacted and symlink parents are
                # never collapsed.
                if not self.root_dir.strip():
                    raise self._root_validation_error(
                        "'root_dir' must not be empty. Leave it unset to disable "
                        "local paths, or pass '.' to use the working directory."
                    )
                if "\x00" in self.root_dir:
                    raise self._root_validation_error(
                        "'root_dir' must not contain NUL bytes."
                    )
                if ".." in Path(self.root_dir).parts:
                    raise self._root_validation_error(
                        "'root_dir' must not contain '..' path components."
                    )

                try:
                    root_path = os.path.abspath(self.root_dir)
                    root_stat = os.stat(root_path)
                    root_resolved = os.path.realpath(root_path, strict=True)
                    if not stat.S_ISDIR(root_stat.st_mode) or not os.path.samestat(
                        root_stat, os.stat(root_resolved)
                    ):
                        raise self._root_validation_error(
                            "'root_dir' must be an existing directory."
                        )
                except ValidationError:
                    raise
                except (OSError, ValueError) as ex:
                    raise self._root_validation_error(
                        "'root_dir' must be an existing directory."
                    ) from ex

                self.root_dir = root_path
                self._root_path = root_path
                self._root_resolved = root_resolved
                self._root_stat = root_stat
            self._root_initialized = True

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

    def _is_original_root(self, path: str | Path) -> bool:
        """Compare directory identity with the root captured at initialization."""
        try:
            return self._root_stat is not None and os.path.samestat(
                self._root_stat, os.stat(path)
            )
        except (FileNotFoundError, NotADirectoryError):
            return False

    def _resolve_local_path(self, source: str) -> Path:
        """Resolve ``source`` against ``root_dir`` and ensure it stays inside."""
        outside = ValueError("Document path must be inside 'root_dir'.")
        if "\x00" in source:
            raise outside
        if source.endswith(os.sep) or (os.altsep and source.endswith(os.altsep)):
            raise ValueError("Document path must point to a regular file.")
        if (
            self.root_dir is None
            or self._root_path is None
            or self._root_resolved is None
            or "\x00" in self.root_dir
            or ".." in Path(self.root_dir).parts
            or os.path.abspath(self.root_dir) != self._root_path
            or not all(
                self._is_original_root(root)
                for root in {self._root_path, self._root_resolved}
            )
        ):
            raise ValueError(
                "'root_dir' no longer refers to the originally configured directory."
            )

        root_resolved = Path(self._root_resolved)
        path = Path(source)
        if os.name == "nt":
            # Reject drive-relative paths and unrelated drives or shares before
            # resolving, without replacing any part of the supplied path.
            if path.drive and not (
                path.is_relative_to(root_resolved.anchor)
                or path.is_relative_to(Path(self._root_path).anchor)
            ):
                raise outside
            parts = path.parts[1:] if path.anchor else path.parts
            if any(Path(part).drive for part in parts):
                raise outside

        resolved = (root_resolved / path).resolve(strict=False)
        # Let the filesystem decide whether the directory at the root boundary
        # is the configured one, including when the casing differs.
        depth = len(root_resolved.parts)
        boundary = Path(*resolved.parts[:depth])
        if not self._is_original_root(boundary):
            raise outside
        if len(resolved.parts) == depth:
            raise ValueError("Document path must point to a regular file.")
        return resolved

    def _read_local_document(self, source: str) -> bytearray:
        """Read a regular local document inside an application-managed ``root_dir``."""
        if self.root_dir is None:
            raise ValueError(
                "Local document paths are disabled. Set 'root_dir' on the tool "
                "to allow reading files from that directory."
            )

        oversized = ValueError(
            f"Document exceeds the maximum size of {self.max_file_size} bytes."
        )
        not_regular = ValueError("Document path must point to a regular file.")
        path = self._resolve_local_path(source)
        changed = ValueError("Document path changed while opening the file.")
        path_stat = os.stat(path, follow_symlinks=False)
        if stat.S_ISLNK(path_stat.st_mode):
            raise changed
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.open(path, flags)
        try:
            # Validate the opened descriptor before allocating or reading so
            # directories, special files, and oversized files fail immediately.
            file_stat = os.fstat(fd)
            # Compare identities before reading, including on platforms where
            # O_NOFOLLOW is unavailable, so a substituted symlink cannot leak data.
            if not os.path.samestat(path_stat, file_stat):
                raise changed
            if not stat.S_ISREG(file_stat.st_mode):
                raise not_regular
            expected_size = file_stat.st_size
            if expected_size > self.max_file_size:
                raise oversized

            # Pre-allocate one buffer to avoid doubling memory via list + join.
            buffer = bytearray(expected_size)
            view = memoryview(buffer)
            total_size = 0
            try:
                while total_size < expected_size:
                    chunk = os.read(
                        fd, min(_READ_CHUNK_SIZE, expected_size - total_size)
                    )
                    if not chunk:
                        break
                    end = total_size + len(chunk)
                    view[total_size:end] = chunk
                    total_size = end
            finally:
                view.release()

            if total_size < expected_size:
                del buffer[total_size:]
            else:
                # Re-read past st_size in case the file grew after fstat.
                read_limit = self.max_file_size + 1
                while len(buffer) < read_limit:
                    chunk = os.read(fd, min(_READ_CHUNK_SIZE, read_limit - len(buffer)))
                    if not chunk:
                        break
                    if len(buffer) + len(chunk) > self.max_file_size:
                        raise oversized
                    buffer.extend(chunk)
        finally:
            os.close(fd)

        return buffer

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
            document_buffer = self._read_local_document(source)
            poller = self._client.begin_analyze_document(
                model_id=self.model_id,
                body=AnalyzeDocumentRequest(bytes_source=document_buffer),  # type: ignore[call-overload]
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
