"""Tool that queries the Azure AI Document Intelligence API."""

from __future__ import annotations

import base64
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

_SUPPORTS_ANCHORED_OPEN = os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW")
"""Whether files can be opened relative to a directory descriptor."""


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
    when the tool is created. Relative paths are resolved against this
    directory, and paths outside it are rejected. If not set, local paths are
    disabled."""

    max_file_size: int = Field(default=500 * 1024 * 1024, gt=0)
    """Maximum size in bytes of a local document read with ``source_type``
    ``"path"``. Defaults to 500 MiB."""

    @model_validator(mode="after")
    def initialize_client(self) -> AzureAIDocumentIntelligenceTool:
        """Initialize the Azure AI Document Intelligence client."""
        if self.root_dir is not None:
            # Anchor a relative root now so a later chdir cannot redirect reads.
            self.root_dir = os.path.abspath(self.root_dir)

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
        root = Path(self.root_dir or "")
        path = Path(source)
        if path.is_absolute() or PureWindowsPath(source).drive:
            # Compare against both the configured and resolved root so that a
            # root reached through a symlink still accepts absolute paths.
            for base in (root, root.resolve()):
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

    def _open_local_document(self, parts: tuple[str, ...]) -> int:
        """Open a file below ``root_dir`` without following symlinks."""
        outside = ValueError("Document path must be inside 'root_dir'.")
        not_regular = ValueError("Document path must point to a regular file.")
        if not parts:
            raise not_regular

        if _SUPPORTS_ANCHORED_OPEN:
            # Walk one component at a time from the root descriptor so a
            # directory swapped for a symlink cannot redirect the open.
            try:
                dir_fd = os.open(str(self.root_dir), os.O_RDONLY | os.O_DIRECTORY)
            except OSError as ex:
                raise ValueError("'root_dir' must be an existing directory.") from ex
            try:
                for part in parts[:-1]:
                    try:
                        next_fd = os.open(
                            part,
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=dir_fd,
                        )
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
                except OSError as ex:
                    if isinstance(ex, FileNotFoundError):
                        raise
                    raise outside from ex
            finally:
                os.close(dir_fd)

        # Platforms without anchored opens: reject symlinks, then confirm the
        # resolved file is still inside the root before opening it.
        root = Path(self.root_dir or "").resolve()
        path = root
        for part in parts:
            path = path / part
            if path.is_symlink():
                raise outside
        if not path.resolve().is_relative_to(root):
            raise outside
        return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

    def _read_local_document(self, source: str) -> bytes:
        """Read a local document that is confined to ``root_dir``."""
        if self.root_dir is None:
            raise ValueError(
                "Local document paths are disabled. Set 'root_dir' on the tool "
                "to allow reading files from that directory."
            )

        fd = self._open_local_document(self._relative_parts(source))
        with os.fdopen(fd, "rb") as document:
            # Check and read through the same descriptor, and bound the read
            # itself in case the file grows after the size check.
            if not stat.S_ISREG(os.fstat(document.fileno()).st_mode):
                raise ValueError("Document path must point to a regular file.")
            document_bytes = document.read(self.max_file_size + 1)

        if len(document_bytes) > self.max_file_size:
            raise ValueError(
                f"Document exceeds the maximum size of {self.max_file_size} bytes."
            )
        return document_bytes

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
