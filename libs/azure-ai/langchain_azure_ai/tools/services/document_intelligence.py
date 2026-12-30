"""Tool that queries the Azure AI Document Intelligence API."""

from __future__ import annotations

import base64
import errno
import logging
import os
import platform
import stat
import sys
import threading
from pathlib import Path, PureWindowsPath
from types import TracebackType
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

_OPENAT2_SYSCALL_NR = 437
_OPENAT2_ARCHES = frozenset(
    {
        "x86_64",
        "AMD64",
        "aarch64",
        "arm64",
        "armv7l",
        "armv8l",
        "riscv64",
        "ppc64le",
        "s390x",
    }
)
_RESOLVE_NO_MAGICLINKS = 0x02
_RESOLVE_NO_SYMLINKS = 0x04
_RESOLVE_BENEATH = 0x08
# Darwin <sys/fcntl.h> value; Python's ``os`` module does not export it.
_DARWIN_O_RESOLVE_BENEATH = 0x00001000

_READ_CHUNK_SIZE = 64 * 1024
"""Chunk size in bytes used when reading local documents."""

_LINUX_LIBC: Any = None


def _openat2_beneath(dir_fd: int, rel_path: str) -> int:
    """Open ``rel_path`` strictly beneath ``dir_fd`` using Linux ``openat2``."""
    import ctypes

    global _LINUX_LIBC
    if _LINUX_LIBC is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        _LINUX_LIBC = libc

    class _OpenHow(ctypes.Structure):
        _fields_ = [
            ("flags", ctypes.c_uint64),
            ("mode", ctypes.c_uint64),
            ("resolve", ctypes.c_uint64),
        ]

    how = _OpenHow(
        flags=(
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        ),
        mode=0,
        resolve=_RESOLVE_BENEATH | _RESOLVE_NO_SYMLINKS | _RESOLVE_NO_MAGICLINKS,
    )
    fd = int(
        _LINUX_LIBC.syscall(
            ctypes.c_long(_OPENAT2_SYSCALL_NR),
            ctypes.c_int(dir_fd),
            ctypes.c_char_p(os.fsencode(rel_path)),
            ctypes.byref(how),
            ctypes.c_size_t(ctypes.sizeof(how)),
        )
    )
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), rel_path)
    return fd


def _detect_confined_open_backend() -> Optional[str]:
    """Return the platform-native whole-path confined open backend, if any."""
    if os.open not in os.supports_dir_fd or not (
        hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_NONBLOCK")
    ):
        return None
    if sys.platform == "linux":
        if not os.path.isdir("/proc/self/fd") or (
            platform.machine() not in _OPENAT2_ARCHES
        ):
            return None
        try:
            fd = _openat2_beneath(-1, ".")
        except OSError as ex:
            return "openat2" if ex.errno == errno.EBADF else None
        except (ImportError, AttributeError):
            return None
        os.close(fd)
        return None
    if sys.platform == "darwin" and hasattr(os, "O_NOFOLLOW_ANY"):
        try:
            import fcntl
        except ImportError:
            return None

        if hasattr(fcntl, "F_GETPATH") and _probe_darwin_resolve_beneath():
            return "darwin_nofollow_any"
    return None


def _probe_darwin_resolve_beneath() -> bool:
    """Return whether ``O_RESOLVE_BENEATH`` blocks parent lookups on this macOS."""
    import tempfile

    # errno 107 is Darwin's confinement failure ("Capabilities insufficient").
    confinement_errno = 107
    try:
        with tempfile.TemporaryDirectory() as probe_dir:
            child = os.path.join(probe_dir, "child")
            os.mkdir(child)
            dir_fd = os.open(child, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fd = os.open(
                    ".",
                    os.O_RDONLY | os.O_DIRECTORY | _DARWIN_O_RESOLVE_BENEATH,
                    dir_fd=dir_fd,
                )
                os.close(fd)
                try:
                    escaped = os.open(
                        "..",
                        os.O_RDONLY | os.O_DIRECTORY | _DARWIN_O_RESOLVE_BENEATH,
                        dir_fd=dir_fd,
                    )
                except OSError as ex:
                    return ex.errno == confinement_errno
                os.close(escaped)
                return False
            finally:
                os.close(dir_fd)
    except OSError:
        return False


_CONFINED_OPEN_BACKEND: Optional[str] = None
_CONFINED_OPEN_BACKEND_CHECKED = False
_CONFINED_OPEN_BACKEND_LOCK = threading.Lock()


def _get_confined_open_backend() -> Optional[str]:
    """Detect and cache the confined-open backend on first local-path use."""
    global _CONFINED_OPEN_BACKEND, _CONFINED_OPEN_BACKEND_CHECKED
    if not _CONFINED_OPEN_BACKEND_CHECKED:
        with _CONFINED_OPEN_BACKEND_LOCK:
            if not _CONFINED_OPEN_BACKEND_CHECKED:
                _CONFINED_OPEN_BACKEND = _detect_confined_open_backend()
                _CONFINED_OPEN_BACKEND_CHECKED = True
    return _CONFINED_OPEN_BACKEND


def _supports_anchored_open() -> bool:
    """Return whether kernel-enforced whole-path confinement is available."""
    return _get_confined_open_backend() is not None


def _open_beneath_root(root_fd: int, rel_path: str) -> int:
    """Open ``rel_path`` beneath ``root_fd`` using one confined kernel lookup."""
    backend = _get_confined_open_backend()
    if backend == "openat2":
        return _openat2_beneath(root_fd, rel_path)
    if backend == "darwin_nofollow_any":
        # O_NOFOLLOW_ANY cannot be combined with O_NOFOLLOW on macOS and
        # rejects symlinks in every path component in a single openat syscall.
        # O_RESOLVE_BENEATH makes the kernel refuse any lookup that would leave
        # the root directory, including through a directory moved out mid-lookup.
        nofollow_any = getattr(os, "O_NOFOLLOW_ANY", None)
        if nofollow_any is not None:
            return os.open(
                rel_path,
                os.O_RDONLY | os.O_NONBLOCK | nofollow_any | _DARWIN_O_RESOLVE_BENEATH,
                dir_fd=root_fd,
            )
    raise NotImplementedError(
        "Local document paths are not supported on this platform because "
        "kernel-enforced whole-path confinement is unavailable."
    )


def _fd_path(fd: int) -> Optional[str]:
    """Return the kernel's current canonical path for an open descriptor."""
    if sys.platform == "linux":
        try:
            return os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            return None
    if sys.platform == "darwin":
        import fcntl

        if hasattr(fcntl, "F_GETPATH"):
            try:
                raw = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
            except OSError:
                return None
            return os.fsdecode(raw.split(b"\x00", 1)[0])
    return None


class _PinnedRootDir:
    """Owns a pinned root directory descriptor and closes it at most once."""

    def __init__(self, fd: int) -> None:
        self._lock = threading.Lock()
        self._fd: Optional[int] = fd

    @property
    def fd(self) -> Optional[int]:
        """Return the open directory descriptor, or ``None`` if closed."""
        with self._lock:
            return self._fd

    def dup(self) -> Optional[int]:
        """Return a caller-owned duplicate descriptor, or ``None`` if closed."""
        with self._lock:
            if self._fd is None:
                return None
            return os.dup(self._fd)

    def close(self) -> None:
        """Close the underlying directory descriptor if it is still open."""
        with self._lock:
            fd = self._fd
            self._fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def __copy__(self) -> _PinnedRootDir:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _PinnedRootDir:
        return self

    def __del__(self) -> None:
        self.close()


class _LocalReadSlots:
    """Limits concurrent local document reads that retain large buffers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._in_flight = 0

    def acquire(self, limit: int) -> bool:
        """Acquire a read slot if fewer than ``limit`` reads are active."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("'max_concurrent_local_reads' must be a positive integer.")
        with self._lock:
            if self._in_flight >= limit:
                return False
            self._in_flight += 1
            return True

    def release(self) -> None:
        """Release a previously acquired read slot."""
        with self._lock:
            if self._in_flight <= 0:
                raise RuntimeError("Released more local read slots than acquired.")
            self._in_flight -= 1

    def __copy__(self) -> _LocalReadSlots:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _LocalReadSlots:
        return self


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
    _root_dir_handle: Optional[_PinnedRootDir] = PrivateAttr(default=None)
    _root_initialized: bool = PrivateAttr(default=False)
    _local_read_slots: Optional[_LocalReadSlots] = PrivateAttr(default=None)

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
    ``"path"``. Must not contain NUL bytes or ``".."`` path components. A
    relative directory is resolved against the working directory when the tool
    is created. On platforms supporting kernel-enforced whole-path confinement
    (Linux ``openat2`` with ``RESOLVE_BENEATH`` and ``RESOLVE_NO_SYMLINKS``, or
    macOS ``O_NOFOLLOW_ANY`` and ``O_RESOLVE_BENEATH`` with ``F_GETPATH``), the
    directory must exist at
    initialization and its descriptor stays pinned until :meth:`close` is
    called (or the tool exits a context manager / is garbage collected).
    Relative paths are resolved against this directory, and paths outside it
    are rejected. On platforms without whole-path confinement, local paths are
    rejected with ``NotImplementedError``. If not set, local paths are
    disabled."""

    max_file_size: int = Field(default=50 * 1024 * 1024, gt=0)
    """Maximum size in bytes of a local document read with ``source_type``
    ``"path"``. Defaults to 50 MiB. Callers can raise this limit (for example,
    up to the Azure Document Intelligence service limit), but note that local
    reads allocate a single buffer of the file size and the Azure SDK's
    base64/JSON serialization creates additional temporary copies (roughly
    4–5x the file size in peak memory per concurrent request). Concurrent
    local reads are capped by ``max_concurrent_local_reads``."""

    max_concurrent_local_reads: int = Field(default=2, gt=0)
    """Maximum number of ``source_type`` ``"path"`` reads that may hold a
    document buffer at the same time on this tool. Defaults to 2. Extra
    concurrent local reads fail immediately with ``ValueError`` instead of
    allocating another buffer. Copies share the active in-flight count, and
    each call enforces its current ``max_concurrent_local_reads`` value."""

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
        if self._root_initialized:
            # Revalidation (for example ``model_validate(tool)``) keeps the
            # original pin and closed state instead of reopening the pathname.
            return self._initialize_document_client()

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

            # Defer backend probing until local paths are enabled so
            # URL/base64-only callers never invoke openat2 under strict seccomp.
            supports_anchored_open = _supports_anchored_open()
            try:
                root_path = os.path.abspath(self.root_dir)
                self.root_dir = root_path
                self._root_path = root_path
                if supports_anchored_open:
                    self._root_is_symlink = os.path.islink(root_path)
                else:
                    self._root_resolved = os.path.realpath(root_path)
            except (OSError, ValueError) as ex:
                raise self._root_validation_error(
                    "'root_dir' must be a valid directory path."
                ) from ex

            if supports_anchored_open:
                # Pin the directory before resolving its pathname so a
                # replacement between resolution and the first open cannot
                # make both path strings describe the replacement.
                try:
                    held_fd = self._open_root_dir()
                except ValueError as ex:
                    raise self._root_validation_error(str(ex)) from ex
                try:
                    try:
                        pre_resolved = os.path.realpath(root_path)
                        held_path = _fd_path(held_fd)
                    except (OSError, ValueError) as ex:
                        raise self._root_validation_error(
                            "'root_dir' must be a valid directory path."
                        ) from ex
                    try:
                        root_fd = self._open_root_dir()
                    except ValueError as ex:
                        raise self._root_validation_error(str(ex)) from ex
                    try:
                        root_stat = os.fstat(root_fd)
                        resolved_from_fd = _fd_path(root_fd)
                        same_directory = os.path.samestat(os.fstat(held_fd), root_stat)
                    except (OSError, ValueError) as ex:
                        os.close(root_fd)
                        raise self._root_validation_error(
                            "'root_dir' must be an existing directory."
                        ) from ex
                finally:
                    os.close(held_fd)
                if (
                    not same_directory
                    or held_path is None
                    or resolved_from_fd is None
                    or held_path != pre_resolved
                    or resolved_from_fd != pre_resolved
                ):
                    os.close(root_fd)
                    raise self._root_validation_error(
                        "'root_dir' no longer refers to the originally configured "
                        "directory."
                    )
                self._root_resolved = resolved_from_fd
                self._root_identity = (root_stat.st_dev, root_stat.st_ino)
                self._root_dir_handle = _PinnedRootDir(root_fd)

        self._root_initialized = True
        if self._local_read_slots is None:
            self._local_read_slots = _LocalReadSlots()
        return self._initialize_document_client()

    def _initialize_document_client(self) -> AzureAIDocumentIntelligenceTool:
        """Create the Document Intelligence client."""
        credential = (
            AzureKeyCredential(self.credential)
            if isinstance(self.credential, str)
            else self.credential
        )

        try:
            self._client = DocumentIntelligenceClient(
                endpoint=self.endpoint,  # type: ignore[arg-type]
                credential=credential,  # type: ignore[arg-type]
                **self.client_kwargs,  # type: ignore[arg-type]
            )
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        """Close the pinned ``root_dir`` descriptor, if open.

        Safe to call multiple times or concurrently. After closing, local path
        reads raise ``ValueError``.
        """
        handle = self._root_dir_handle
        self._root_dir_handle = None
        if handle is not None:
            handle.close()

    def __enter__(self) -> AzureAIDocumentIntelligenceTool:
        """Enter the tool context."""
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Close the pinned ``root_dir`` descriptor when exiting the context."""
        self.close()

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
        if "\x00" in source:
            raise outside
        root = Path(self._root_path or "")
        resolved_root = Path(self._root_resolved or "")
        path = Path(source)
        is_windows = os.name == "nt"
        if path.is_absolute() or (is_windows and PureWindowsPath(source).drive):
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
        escapes = ("..", "") + (
            tuple(part for part in parts if PureWindowsPath(part).drive)
            if is_windows
            else ()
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
        """Open a file strictly below the pinned ``root_dir`` without symlinks."""
        outside = ValueError("Document path must be inside 'root_dir'.")
        not_regular = ValueError("Document path must point to a regular file.")
        changed = ValueError(
            "'root_dir' no longer refers to the originally configured directory."
        )
        if not parts:
            raise not_regular

        handle = self._root_dir_handle
        if handle is None:
            raise ValueError("'root_dir' descriptor has been closed.")
        # Duplicate under the handle lock so a concurrent close() cannot free
        # and allow reuse of the descriptor during this open and path check.
        root_fd = handle.dup()
        if root_fd is None:
            raise ValueError("'root_dir' descriptor has been closed.")
        try:
            root_stat = os.fstat(root_fd)
            if (root_stat.st_dev, root_stat.st_ino) != self._root_identity:
                raise changed

            # Re-verify the configured pathname still points to the pinned
            # inode; while the root descriptor stays open, deleting root_dir
            # cannot reuse its inode.
            check_fd = self._open_root_dir(expected_identity=self._root_identity)
            try:
                if not os.path.samestat(root_stat, os.fstat(check_fd)):
                    raise changed
            finally:
                os.close(check_fd)

            rel_path = "/".join(parts)
            try:
                file_fd = _open_beneath_root(root_fd, rel_path)
            except (FileNotFoundError, PermissionError):
                raise
            except OSError as ex:
                raise outside from ex

            # Guard against a subdirectory relocated outside root_dir.
            root_current = _fd_path(root_fd)
            file_current = _fd_path(file_fd)
            # The pinned root must still live at its original path; a deleted
            # or renamed root would otherwise let relocated paths line up.
            if root_current is None or root_current != self._root_resolved:
                os.close(file_fd)
                raise changed
            if file_current is None or not Path(file_current).is_relative_to(
                Path(root_current)
            ):
                os.close(file_fd)
                raise outside
            return file_fd
        finally:
            os.close(root_fd)

    def _read_local_document(self, source: str) -> bytearray:
        """Read a local document that is confined to ``root_dir``."""
        if self.root_dir is None:
            raise ValueError(
                "Local document paths are disabled. Set 'root_dir' on the tool "
                "to allow reading files from that directory."
            )
        if not _supports_anchored_open():
            raise NotImplementedError(
                "Local document paths are not supported on this platform because "
                "kernel-enforced whole-path confinement is unavailable."
            )
        if self._root_dir_handle is None:
            raise ValueError("'root_dir' descriptor has been closed.")
        if (
            self._root_path is None
            or self._root_resolved is None
            or self._root_identity is None
            or "\x00" in self.root_dir
            or ".." in Path(self.root_dir).parts
            or os.path.abspath(self.root_dir) != self._root_path
        ):
            raise ValueError(
                "'root_dir' no longer refers to the originally configured directory."
            )

        oversized = ValueError(
            f"Document exceeds the maximum size of {self.max_file_size} bytes."
        )
        fd = self._open_local_document(self._relative_parts(source))
        try:
            # Validate the raw descriptor before allocating or reading so
            # directories and already-oversized files are rejected immediately.
            file_stat = os.fstat(fd)
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError("Document path must point to a regular file.")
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
            slots = self._local_read_slots
            if slots is None or not slots.acquire(self.max_concurrent_local_reads):
                raise ValueError(
                    "Too many concurrent local document reads. Retry after an "
                    "in-flight path request finishes, or raise "
                    "'max_concurrent_local_reads'."
                )
            try:
                document_buffer = self._read_local_document(source)
                poller = self._client.begin_analyze_document(
                    model_id=self.model_id,
                    body=AnalyzeDocumentRequest(bytes_source=document_buffer),  # type: ignore[call-overload]
                )
                return self._analysis_result_dict(poller.result())
            finally:
                slots.release()
        elif source_type == "url":
            poller = self._client.begin_analyze_document(
                model_id=self.model_id, body=AnalyzeDocumentRequest(url_source=source)
            )
        else:
            raise ValueError(f"Invalid document source type: {source_type}")

        return self._analysis_result_dict(poller.result())

    def _analysis_result_dict(self, result: Any) -> Dict:
        """Convert a Document Intelligence result into the tool's result dict."""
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
