import asyncio
import base64
import json
import uuid
import warnings
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List, Optional
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pytest_socket import SocketBlockedError

from langchain_azure_ai.vectorstores.azuresearch import AzureSearch
from tests.integration_tests.vectorstores.fake_embeddings import FakeEmbeddings

DEFAULT_VECTOR_DIMENSION = 4

if TYPE_CHECKING:
    from azure.search.documents.indexes.models import SearchIndex


class FakeEmbeddingsWithDimension(FakeEmbeddings):
    """Fake embeddings functionality for testing."""

    def __init__(self, dimension: int = DEFAULT_VECTOR_DIMENSION):
        super().__init__()
        self.dimension = dimension

    def embed_documents(self, embedding_texts: List[str]) -> List[List[float]]:
        """Return simple embeddings."""
        return [
            [float(1.0)] * (self.dimension - 1) + [float(i)]
            for i in range(len(embedding_texts))
        ]

    def embed_query(self, text: str) -> List[float]:
        """Return simple embeddings."""
        return [float(1.0)] * (self.dimension - 1) + [float(0.0)]


DEFAULT_INDEX_NAME = "langchain-index"
DEFAULT_ENDPOINT = "https://my-search-service.search.windows.net"
DEFAULT_KEY = "mykey"
DEFAULT_ACCESS_TOKEN = "myaccesstoken1"
DEFAULT_EMBEDDING_MODEL = FakeEmbeddingsWithDimension()


def mock_default_index(*args: Any, **kwargs: Any) -> "SearchIndex":
    from azure.search.documents.indexes.models import (
        ExhaustiveKnnAlgorithmConfiguration,
        ExhaustiveKnnParameters,
        HnswAlgorithmConfiguration,
        HnswParameters,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        VectorSearch,
        VectorSearchAlgorithmMetric,
        VectorSearchProfile,
    )

    return SearchIndex(
        name=DEFAULT_INDEX_NAME,
        fields=[
            SearchField(
                name="id",
                type=SearchFieldDataType.String,
                key=True,
                hidden=False,
                searchable=False,
                filterable=True,
                sortable=False,
                facetable=False,
            ),
            SearchField(
                name="content",
                type=SearchFieldDataType.String,
                key=False,
                hidden=False,
                searchable=True,
                filterable=False,
                sortable=False,
                facetable=False,
            ),
            SearchField(
                name="content_vector",
                type="Collection(Edm.Single)",
                searchable=True,
                vector_search_dimensions=4,
                vector_search_profile_name="myHnswProfile",
            ),
            SearchField(
                name="metadata",
                type="Edm.String",
                key=False,
                hidden=False,
                searchable=True,
                filterable=False,
                sortable=False,
                facetable=False,
            ),
        ],
        vector_search=VectorSearch(
            profiles=[
                VectorSearchProfile(
                    name="myHnswProfile", algorithm_configuration_name="default"
                ),
                VectorSearchProfile(
                    name="myExhaustiveKnnProfile",
                    algorithm_configuration_name="default_exhaustive_knn",
                ),
            ],
            algorithms=[
                HnswAlgorithmConfiguration(
                    name="default",
                    parameters=HnswParameters(
                        m=4,
                        ef_construction=400,
                        ef_search=500,
                        metric=VectorSearchAlgorithmMetric.COSINE,
                    ),
                ),
                ExhaustiveKnnAlgorithmConfiguration(
                    name="default_exhaustive_knn",
                    parameters=ExhaustiveKnnParameters(
                        metric=VectorSearchAlgorithmMetric.COSINE
                    ),
                ),
            ],
        ),
    )


def create_vector_store(
    additional_search_client_options: Optional[Dict[str, Any]] = None,
) -> AzureSearch:
    return AzureSearch(
        azure_search_endpoint=DEFAULT_ENDPOINT,
        azure_search_key=DEFAULT_KEY,
        azure_ad_access_token=DEFAULT_ACCESS_TOKEN,
        index_name=DEFAULT_INDEX_NAME,
        embedding_function=DEFAULT_EMBEDDING_MODEL,
        additional_search_client_options=additional_search_client_options,
    )


class EmptySearchResults:
    """Minimal sync search results stand-in for mocked semantic hybrid searches."""

    def get_answers(self) -> None:
        """Return no semantic answers."""
        return None

    def __iter__(self) -> "EmptySearchResults":
        return self

    def __next__(self) -> Any:
        raise StopIteration


class EmptyAsyncSearchResults:
    """Minimal async search results stand-in used by mocked async searches."""

    def get_answers(self) -> Any:
        """Return an awaitable resolving to no semantic answers."""

        async def _get_answers() -> None:
            return None

        return _get_answers()

    def __aiter__(self) -> "EmptyAsyncSearchResults":
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration


@pytest.mark.requires("azure.search.documents")
def test_default_index_field_types() -> None:
    from azure.search.documents.indexes import SearchIndexClient

    with patch.object(SearchIndexClient, "get_index"):
        store = AzureSearch(
            azure_search_endpoint=DEFAULT_ENDPOINT,
            azure_search_key=DEFAULT_KEY,
            index_name=DEFAULT_INDEX_NAME,
            embedding_function=DEFAULT_EMBEDDING_MODEL,
            vector_search_dimensions=DEFAULT_VECTOR_DIMENSION,
        )

    fields = {field.name: field for field in store.fields}
    assert {name: field.as_dict()["type"] for name, field in fields.items()} == {
        "id": "Edm.String",
        "content": "Edm.String",
        "metadata": "Edm.String",
        "content_vector": "Collection(Edm.Single)",
    }
    assert fields["id"].key is True
    assert fields["content_vector"].vector_search_dimensions == DEFAULT_VECTOR_DIMENSION


@pytest.mark.requires("azure.search.documents")
def test_init_existing_index() -> None:
    from azure.search.documents.indexes import SearchIndexClient

    def mock_create_index() -> None:
        pytest.fail("Should not create index in this test")

    with patch.multiple(
        SearchIndexClient, get_index=mock_default_index, create_index=mock_create_index
    ):
        vector_store = create_vector_store()
        assert vector_store.client is not None


@pytest.mark.requires("azure.search.documents")
def test_init_new_index() -> None:
    from azure.core.exceptions import ResourceNotFoundError
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.indexes.models import SearchIndex

    def no_index(self: SearchIndexClient, name: str) -> SearchIndex:
        raise ResourceNotFoundError

    created_index: Optional[SearchIndex] = None

    def mock_create_index(self: SearchIndexClient, index: SearchIndex) -> None:
        nonlocal created_index
        created_index = index

    with patch.multiple(
        SearchIndexClient, get_index=no_index, create_index=mock_create_index
    ):
        vector_store = create_vector_store()
        assert vector_store.client is not None
        assert created_index is not None
        assert created_index.as_dict() == mock_default_index().as_dict()


@pytest.mark.requires("azure.search.documents")
def test_additional_search_options() -> None:
    from azure.search.documents.indexes import SearchIndexClient

    def mock_create_index() -> None:
        pytest.fail("Should not create index in this test")

    with patch.multiple(
        SearchIndexClient, get_index=mock_default_index, create_index=mock_create_index
    ):
        vector_store = create_vector_store(
            additional_search_client_options={"api_version": "test"}
        )
        assert vector_store.client is not None
        assert vector_store.client._config.api_version == "test"


@pytest.mark.requires("azure.search.documents")
def test_additional_search_options_retry_policy() -> None:
    """
    Reproduces bug captured in:
    https://github.com/langchain-ai/langchain-community/issues/76
    """
    from azure.core.exceptions import HttpResponseError, ServiceRequestError
    from azure.core.pipeline.policies import RetryPolicy
    from azure.search.documents.indexes import SearchIndexClient

    def mock_create_index() -> None:
        pytest.fail("Should not create index in this test")

    with patch.multiple(
        SearchIndexClient, get_index=mock_default_index, create_index=mock_create_index
    ):
        vector_store = create_vector_store(
            additional_search_client_options={
                "retry_policy": RetryPolicy(
                    total_retries=3,
                    backoff_factor=0.5,
                    timeout=5,
                ),
            }
        )
        assert vector_store.client is not None

        # Bug previously raised an:
        #  AttributeError: 'coroutine' object has no attribute 'http_response'.
        # Expect a network connection to be made (and blocked or refused).
        # ServiceRequestError covers DNS/connection failures in environments
        # where sockets are not blocked by pytest-socket.
        with pytest.raises(
            (HttpResponseError, ServiceRequestError, SocketBlockedError)
        ):
            list(vector_store.client.search())


@pytest.mark.requires("azure.search.documents")
def test_vector_query_uses_builtin_float_elements() -> None:
    """Reproduces bug where query vectors contained numpy.float32 elements.

    numpy.float32 values are not JSON-serializable, which raised a
    TypeError when the SDK attempted to serialize the search request.
    """
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.models import VectorizedQuery

    captured_vector_queries: List[List[VectorizedQuery]] = []

    def mock_search(self: SearchClient, *args: Any, **kwargs: Any) -> List[Any]:
        captured_vector_queries.append(kwargs["vector_queries"])
        return []

    with (
        patch.object(SearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        vector_store.vector_search_with_score("hello world")

    assert len(captured_vector_queries) == 1
    vector_query = captured_vector_queries[0][0]

    raw_vector = dict(vector_query)["vector"]
    assert all(type(element) is float for element in raw_vector)
    assert json.dumps(raw_vector) is not None


@pytest.mark.requires("azure.search.documents")
async def test_async_vector_query_uses_builtin_float_elements() -> None:
    """Reproduces bug where async query vectors contained numpy.float32 elements.

    numpy.float32 values are not JSON-serializable, which raised a
    TypeError when the SDK attempted to serialize the search request.
    """
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.models import VectorizedQuery

    captured_vector_queries: List[List[VectorizedQuery]] = []

    async def mock_search(
        self: AsyncSearchClient, *args: Any, **kwargs: Any
    ) -> EmptyAsyncSearchResults:
        captured_vector_queries.append(kwargs["vector_queries"])
        return EmptyAsyncSearchResults()

    with (
        patch.object(AsyncSearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        await vector_store.avector_search_with_score("hello world")

    assert len(captured_vector_queries) == 1
    vector_query = captured_vector_queries[0][0]

    raw_vector = dict(vector_query)["vector"]
    assert all(type(element) is float for element in raw_vector)
    assert json.dumps(raw_vector) is not None


@pytest.mark.requires("azure.search.documents")
def test_semantic_hybrid_search_vector_query_uses_builtin_float_elements() -> None:
    """Reproduces bug where semantic hybrid query vectors contained np.float32.

    numpy.float32 values are not JSON-serializable, which raised a
    TypeError when the SDK attempted to serialize the search request.
    """
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.models import VectorizedQuery

    captured_vector_queries: List[List[VectorizedQuery]] = []

    def mock_search(
        self: SearchClient, *args: Any, **kwargs: Any
    ) -> EmptySearchResults:
        captured_vector_queries.append(kwargs["vector_queries"])
        return EmptySearchResults()

    with (
        patch.object(SearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        vector_store.semantic_hybrid_search_with_score_and_rerank("hello world")

    assert len(captured_vector_queries) == 1
    vector_query = captured_vector_queries[0][0]

    raw_vector = dict(vector_query)["vector"]
    assert all(type(element) is float for element in raw_vector)
    assert json.dumps(raw_vector) is not None


@pytest.mark.requires("azure.search.documents")
async def test_async_semantic_hybrid_search_vector_query_uses_builtin_float() -> None:
    """Reproduces bug where async semantic hybrid query vectors used np.float32.

    numpy.float32 values are not JSON-serializable, which raised a
    TypeError when the SDK attempted to serialize the search request.
    """
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.models import VectorizedQuery

    captured_vector_queries: List[List[VectorizedQuery]] = []

    async def mock_search(
        self: AsyncSearchClient, *args: Any, **kwargs: Any
    ) -> EmptyAsyncSearchResults:
        captured_vector_queries.append(kwargs["vector_queries"])
        return EmptyAsyncSearchResults()

    with (
        patch.object(AsyncSearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        await vector_store.asemantic_hybrid_search_with_score_and_rerank("hello world")

    assert len(captured_vector_queries) == 1
    vector_query = captured_vector_queries[0][0]

    raw_vector = dict(vector_query)["vector"]
    assert all(type(element) is float for element in raw_vector)
    assert json.dumps(raw_vector) is not None


@pytest.mark.requires("azure.search.documents")
def test_ids_used_correctly() -> None:
    """Check whether vector store uses the document ids when provided with them."""
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from langchain_core.documents import Document

    class Response:
        def __init__(self) -> None:
            self.succeeded: bool = True

    def mock_upload_documents(
        self: SearchClient, documents: List[object]
    ) -> List[Response]:
        # assume all documents uploaded successfully
        response = [Response() for _ in documents]
        return response

    documents = [
        Document(
            page_content="page zero Lorem Ipsum",
            metadata={"source": "document.pdf", "page": 0, "id": "ID-document-1"},
        ),
        Document(
            page_content="page one Lorem Ipsum",
            metadata={"source": "document.pdf", "page": 1, "id": "ID-document-2"},
        ),
    ]
    ids_provided = [i.metadata.get("id") for i in documents]

    with (
        patch.object(SearchClient, "upload_documents", mock_upload_documents),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        ids_used_at_upload = vector_store.add_documents(documents, ids=ids_provided)
        assert len(ids_provided) == len(ids_used_at_upload)
        assert ids_provided == ids_used_at_upload


@pytest.mark.requires("azure.search.documents")
async def test_async_ids_used_correctly() -> None:
    """Check the async path uses the document ids when provided with them.

    Regression test for https://github.com/langchain-ai/langchain-azure/issues/1318:
    ``aadd_embeddings`` used to base64-encode a caller-supplied key while the sync
    ``add_embeddings`` only encoded a uuid it generated itself, so the same document
    written through ``add_documents`` and ``aadd_documents`` landed under two keys.
    """
    from azure.search.documents import SearchClient
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from langchain_core.documents import Document

    class Response:
        def __init__(self) -> None:
            self.succeeded: bool = True

    uploaded: Dict[str, List[List[Dict[str, Any]]]] = {"sync": [], "async": []}

    def mock_upload_documents(
        self: SearchClient, documents: List[Dict[str, Any]]
    ) -> List[Response]:
        # assume all documents uploaded successfully
        uploaded["sync"].append(documents)
        return [Response() for _ in documents]

    async def mock_aio_upload_documents(
        self: AsyncSearchClient, documents: List[Dict[str, Any]]
    ) -> List[Response]:
        # assume all documents uploaded successfully
        uploaded["async"].append(documents)
        return [Response() for _ in documents]

    documents = [
        Document(
            page_content="page zero Lorem Ipsum",
            metadata={"source": "document.pdf", "page": 0, "id": "ID-document-1"},
        ),
        Document(
            page_content="page one Lorem Ipsum",
            metadata={"source": "document.pdf", "page": 1, "id": "ID-document-2"},
        ),
    ]
    ids_provided = [i.metadata.get("id") for i in documents]

    with (
        patch.object(SearchClient, "upload_documents", mock_upload_documents),
        patch.object(AsyncSearchClient, "upload_documents", mock_aio_upload_documents),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        sync_ids = vector_store.add_documents(
            documents, ids=ids_provided, key_encoding="preserve"
        )
        async_ids = await vector_store.aadd_documents(
            documents, ids=ids_provided, key_encoding="preserve"
        )

    assert sync_ids == async_ids == ids_provided
    assert [doc["id"] for doc in uploaded["sync"][0]] == ids_provided
    assert [doc["id"] for doc in uploaded["async"][0]] == ids_provided


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("key_encoding", ["legacy", "preserve", "base64"])
async def test_async_generated_ids_are_encoded(key_encoding: Any) -> None:
    """Check the async path still encodes the id it generates for a new document."""
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient

    class Response:
        def __init__(self) -> None:
            self.succeeded: bool = True

    uploaded: List[List[Dict[str, Any]]] = []

    async def mock_upload_documents(
        self: AsyncSearchClient, documents: List[Dict[str, Any]]
    ) -> List[Response]:
        # assume all documents uploaded successfully
        uploaded.append(documents)
        return [Response() for _ in documents]

    with (
        patch.object(AsyncSearchClient, "upload_documents", mock_upload_documents),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        ids_used_at_upload = await vector_store.aadd_texts(
            ["page zero Lorem Ipsum"], key_encoding=key_encoding
        )

    assert len(ids_used_at_upload) == 1
    decoded = base64.urlsafe_b64decode(ids_used_at_upload[0]).decode("ascii")
    # a generated key is a base64-url-encoded uuid, and it is what gets uploaded
    assert str(uuid.UUID(decoded)) == decoded
    assert [doc["id"] for doc in uploaded[0]] == ids_used_at_upload


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("method", ["embeddings", "texts", "documents"])
@pytest.mark.parametrize(
    "key_encoding", [None, "legacy", "preserve", "base64", "invalid"]
)
@pytest.mark.parametrize("data_case", ["provided", "generated", "empty", "short"])
async def test_key_encoding(
    is_async: bool, method: str, key_encoding: Optional[str], data_case: str
) -> None:
    """Key modes work through every add entry point, including document kwargs."""
    from azure.search.documents.indexes import SearchIndexClient
    from langchain_core.documents import Document

    with patch.object(SearchIndexClient, "get_index", mock_default_index):
        vector_store = create_vector_store()
    upload = (
        AsyncMock(return_value=[Mock(succeeded=True)])
        if is_async
        else Mock(return_value=[Mock(succeeded=True)])
    )
    client = vector_store.async_client if is_async else vector_store.client
    kwargs: Dict[str, Any] = {}
    if key_encoding is not None:
        kwargs["key_encoding"] = key_encoding
    if data_case in ("provided", "short"):
        kwargs["keys" if method == "embeddings" else "ids"] = ["caller/key"]
    payloads: Dict[str, List[Any]] = {
        "embeddings": [("text", [1.0] * DEFAULT_VECTOR_DIMENSION)],
        "texts": ["text"],
        "documents": [Document(page_content="text")],
    }
    payload = payloads[method] if data_case != "empty" else []
    if data_case == "short":
        kwargs["keys"] = ["caller/key"]
        payload *= 2
    add = getattr(vector_store, f"{'a' if is_async else ''}add_{method}")

    async def invoke() -> List[str]:
        if is_async:
            return await add(payload, **kwargs)  # type: ignore[no-any-return]
        return add(payload, **kwargs)  # type: ignore[no-any-return]

    with (
        patch.object(client, "upload_documents", upload),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", DeprecationWarning)
        if key_encoding == "invalid" and (
            data_case != "empty" or method == "embeddings"
        ):
            with pytest.raises(ValueError, match="Unknown key_encoding"):
                await invoke()
            upload.assert_not_called()
            return
        if data_case == "short":
            with pytest.raises(IndexError):
                await invoke()
            upload.assert_not_called()
            return
        ids = await invoke()

    should_warn = (
        is_async and data_case == "provided" and key_encoding in (None, "legacy")
    )
    assert len(caught) == int(should_warn)
    if should_warn:
        assert caught[0].category is DeprecationWarning
        message = str(caught[0].message)
        assert message == (
            'key_encoding="legacy" is deprecated as of langchain-azure-ai==1.5.0 '
            "and will be removed in 2.0.0. "
            'Pass key_encoding="preserve" to keep keys as given, or '
            'key_encoding="base64" to keep encoded keys.'
        )
    if data_case == "empty":
        assert ids == []
        upload.assert_not_called()
    else:
        assert [doc["id"] for doc in upload.call_args.kwargs["documents"]] == ids
        if data_case == "generated":
            decoded = base64.urlsafe_b64decode(ids[0]).decode("ascii")
            assert str(uuid.UUID(decoded)) == decoded
        else:
            encoded = key_encoding == "base64" or should_warn
            expected = base64.urlsafe_b64encode(b"caller/key").decode("ascii")
            assert ids == [expected if encoded else "caller/key"]


@pytest.mark.requires("azure.search.documents")
def test_custom_field_names_set_after_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AZURESEARCH_FIELDS_* env vars must be honored even when set after the
    `azuresearch` module has already been imported.

    Regression test for https://github.com/langchain-ai/langchain-azure/issues/207:
    field names used to be resolved once into module-level globals at import
    time, so setting the env vars afterwards (the normal order of operations
    for any application) silently had no effect.
    """
    from azure.core.exceptions import ResourceNotFoundError
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.indexes.models import SearchIndex

    monkeypatch.setenv("AZURESEARCH_FIELDS_ID", "chunk_id")
    monkeypatch.setenv("AZURESEARCH_FIELDS_CONTENT", "chunk")
    monkeypatch.setenv("AZURESEARCH_FIELDS_CONTENT_VECTOR", "vector")
    monkeypatch.setenv("AZURESEARCH_FIELDS_TAG", "meta")

    def no_index(self: SearchIndexClient, name: str) -> SearchIndex:
        raise ResourceNotFoundError

    created_index: Optional[SearchIndex] = None

    def mock_create_index(self: SearchIndexClient, index: SearchIndex) -> None:
        nonlocal created_index
        created_index = index

    with patch.multiple(
        SearchIndexClient, get_index=no_index, create_index=mock_create_index
    ):
        vector_store = create_vector_store()

    assert vector_store._field_names.id == "chunk_id"
    assert vector_store._field_names.content == "chunk"
    assert vector_store._field_names.content_vector == "vector"
    assert vector_store._field_names.metadata == "meta"

    assert created_index is not None
    assert {f.name for f in created_index.fields} == {
        "chunk_id",
        "chunk",
        "vector",
        "meta",
    }


@pytest.mark.requires("azure.search.documents")
def test_add_texts_uses_custom_field_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """`add_texts` must upload documents keyed by the resolved field names,
    not by the hardcoded defaults.
    """
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    monkeypatch.setenv("AZURESEARCH_FIELDS_ID", "chunk_id")
    monkeypatch.setenv("AZURESEARCH_FIELDS_CONTENT", "chunk")
    monkeypatch.setenv("AZURESEARCH_FIELDS_CONTENT_VECTOR", "vector")
    monkeypatch.setenv("AZURESEARCH_FIELDS_TAG", "meta")

    class Response:
        def __init__(self) -> None:
            self.succeeded: bool = True

    uploaded: List[Dict[str, Any]] = []

    def mock_upload_documents(
        self: SearchClient, documents: List[Dict[str, Any]]
    ) -> List[Response]:
        uploaded.extend(documents)
        return [Response() for _ in documents]

    with (
        patch.object(SearchClient, "upload_documents", mock_upload_documents),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        vector_store.add_texts(["hello world"])

    assert len(uploaded) == 1
    assert {"chunk_id", "chunk", "vector", "meta"}.issubset(uploaded[0].keys())
    assert "content_vector" not in uploaded[0]


@pytest.mark.requires("azure.search.documents")
def test_field_names_are_isolated_per_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two `AzureSearch` instances configured with different field names must
    not clobber each other.

    Previously the field names were resolved once into shared module-level
    globals, so the most-recently-constructed instance would silently win for
    every instance in the process.
    """
    from azure.search.documents.indexes import SearchIndexClient

    with patch.object(SearchIndexClient, "get_index", mock_default_index):
        monkeypatch.setenv("AZURESEARCH_FIELDS_CONTENT_VECTOR", "vector_a")
        store_a = create_vector_store()

        monkeypatch.setenv("AZURESEARCH_FIELDS_CONTENT_VECTOR", "vector_b")
        store_b = create_vector_store()

        assert store_a._field_names.content_vector == "vector_a"
        assert store_b._field_names.content_vector == "vector_b"


@pytest.mark.requires("azure.search.documents")
def test_semantic_hybrid_search_returns_matching_answer() -> None:
    """`semantic_hybrid_search_with_score_and_rerank` must attach the semantic
    answer for a document's own id.

    Regression test: the id was previously popped off the raw result before
    being looked up in the semantic-answers map, so `answers` always came
    back empty regardless of whether the service returned one.
    """
    import json

    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    class FakeAnswer:
        def __init__(self, key: str, text: str, highlights: str) -> None:
            self.key = key
            self.text = text
            self.highlights = highlights

    class FakeSearchResults:
        def __init__(
            self, items: List[Dict[str, Any]], answers: List[FakeAnswer]
        ) -> None:
            self._items = items
            self._answers = answers

        def __iter__(self) -> Any:
            return iter(self._items)

        def get_answers(self) -> List[FakeAnswer]:
            return self._answers

    result_item = {
        "id": "doc-1",
        "content": "hello world",
        "content_vector": [1.0, 1.0, 1.0, 0.0],
        "metadata": json.dumps({"source": "x"}),
        "@search.score": 0.9,
        "@search.reranker_score": 2.5,
    }
    answer = FakeAnswer(key="doc-1", text="the answer", highlights="the answer")

    def mock_search(self: SearchClient, **kwargs: Any) -> FakeSearchResults:
        return FakeSearchResults([dict(result_item)], [answer])

    with (
        patch.object(SearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        docs = vector_store.semantic_hybrid_search_with_score_and_rerank("query")

    assert len(docs) == 1
    doc, _score, _reranker_score = docs[0]
    assert doc.metadata["id"] == "doc-1"
    assert doc.metadata["answers"] == {"text": "the answer", "highlights": "the answer"}


@pytest.mark.requires("azure.search.documents")
def test_reorder_mmr_returns_empty_for_no_results() -> None:
    """The sync MMR reorder helper returns an empty list when the search
    yielded no candidates."""
    import numpy as np

    from langchain_azure_ai.vectorstores.azuresearch import (
        _reorder_results_with_maximal_marginal_relevance,
        _resolve_field_names,
    )

    result = _reorder_results_with_maximal_marginal_relevance(
        iter([]),  # type: ignore[arg-type]
        query_embedding=np.array([1.0, 0.0, 0.0, 0.0]),
        field_names=_resolve_field_names(),
    )
    assert result == []


@pytest.mark.requires("azure.search.documents")
def test_areorder_mmr_returns_empty_for_no_results() -> None:
    """The async MMR reorder helper must also return an empty list, mirroring
    the sync path, instead of raising a ValueError when unpacking an empty
    ``zip`` of results."""
    import numpy as np

    from langchain_azure_ai.vectorstores.azuresearch import (
        _areorder_results_with_maximal_marginal_relevance,
        _resolve_field_names,
    )

    async def _empty_results() -> AsyncIterator[Dict[Any, Any]]:
        return
        yield  # pragma: no cover  -- makes this an (empty) async generator

    async def _run() -> List[Any]:
        return await _areorder_results_with_maximal_marginal_relevance(
            _empty_results(),  # type: ignore[arg-type]
            query_embedding=np.array([1.0, 0.0, 0.0, 0.0]),
            field_names=_resolve_field_names(),
        )

    assert asyncio.run(_run()) == []


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("search_type", ["similarity", "hybrid"])
async def test_asimilarity_search_with_score_consumes_search_type(
    search_type: str,
) -> None:
    """`search_type` selects the mode and must not reach the client.

    The async method read it with `kwargs.get`, so it stayed in `kwargs` and
    the async search helpers forwarded it to `async_client.search()`, which
    handed the unknown key to aiohttp:

        TypeError: ClientSession._request() got an unexpected keyword argument
        'search_type'

    The sync twin pops it, which is why only the async path failed.
    """
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient

    captured_kwargs: List[Dict[str, Any]] = []

    async def mock_search(
        self: AsyncSearchClient, *args: Any, **kwargs: Any
    ) -> EmptyAsyncSearchResults:
        captured_kwargs.append(kwargs)
        return EmptyAsyncSearchResults()

    with (
        patch.object(AsyncSearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        await vector_store.asimilarity_search_with_score(
            "hello world", k=1, search_type=search_type
        )

    assert len(captured_kwargs) == 1
    assert "search_type" not in captured_kwargs[0]


_RETRIEVER_SEARCH_TYPES = [
    "similarity",
    "similarity_score_threshold",
    "hybrid",
    "hybrid_score_threshold",
    "semantic_hybrid",
    "semantic_hybrid_score_threshold",
]


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("search_type", _RETRIEVER_SEARCH_TYPES)
@pytest.mark.parametrize("filter_param", ["filter", "filters"])
def test_retriever_applies_filter(search_type: str, filter_param: str) -> None:
    """The documented `filter` search kwarg must reach the search request.

    The store methods only know `filters`, so `filter` was silently dropped by
    the similarity searches, which returned unfiltered results, and raised
    `TypeError` on the others.
    """
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    captured_kwargs: List[Dict[str, Any]] = []

    def mock_search(
        self: SearchClient, *args: Any, **kwargs: Any
    ) -> EmptySearchResults:
        captured_kwargs.append(kwargs)
        return EmptySearchResults()

    with (
        patch.object(SearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        retriever = create_vector_store().as_retriever(
            search_type=search_type,
            search_kwargs={filter_param: "tenant eq 'a'"},
        )
        retriever.invoke("hello world")

    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["filter"] == "tenant eq 'a'"


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("search_type", _RETRIEVER_SEARCH_TYPES)
@pytest.mark.parametrize("filter_param", ["filter", "filters"])
async def test_retriever_applies_filter_async(
    search_type: str, filter_param: str
) -> None:
    """The async twin of `test_retriever_applies_filter`."""
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient

    captured_kwargs: List[Dict[str, Any]] = []

    async def mock_search(
        self: AsyncSearchClient, *args: Any, **kwargs: Any
    ) -> EmptyAsyncSearchResults:
        captured_kwargs.append(kwargs)
        return EmptyAsyncSearchResults()

    with (
        patch.object(AsyncSearchClient, "search", mock_search),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        retriever = create_vector_store().as_retriever(
            search_type=search_type,
            search_kwargs={filter_param: "tenant eq 'a'"},
        )
        await retriever.ainvoke("hello world")

    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["filter"] == "tenant eq 'a'"


@pytest.mark.requires("azure.search.documents")
def test_retriever_rejects_filter_and_filters_together() -> None:
    """Conflicting filters must fail rather than search with only one of them."""
    from azure.search.documents.indexes import SearchIndexClient

    with patch.object(SearchIndexClient, "get_index", mock_default_index):
        retriever = create_vector_store().as_retriever(
            search_type="similarity",
            search_kwargs={"filter": "tenant eq 'a'", "filters": "tenant eq 'b'"},
        )

        with pytest.raises(ValueError, match="`filter` or `filters`"):
            retriever.invoke("hello world")


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("use_async", [False, True])
async def test_from_texts_without_key_uses_azure_credential(use_async: bool) -> None:
    """`from_texts` defaults `azure_search_key` to "", which is not an API key."""
    from azure.search.documents import SearchClient
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient

    class Response:
        succeeded = True

    def mock_upload_documents(
        self: SearchClient, documents: List[object]
    ) -> List[Response]:
        return [Response() for _ in documents]

    async def mock_async_upload_documents(
        self: AsyncSearchClient, documents: List[object]
    ) -> List[Response]:
        return [Response() for _ in documents]

    credential = Mock(spec=["get_token"])
    async_credential = Mock(spec=["get_token"])
    kwargs: Dict[str, Any] = {
        "azure_search_endpoint": DEFAULT_ENDPOINT,
        "index_name": DEFAULT_INDEX_NAME,
        "azure_credential": credential,
        "azure_async_credential": async_credential,
    }

    with (
        patch.object(
            SearchClient,
            "__init__",
            autospec=True,
            side_effect=SearchClient.__init__,
        ) as sync_init,
        patch.object(
            AsyncSearchClient,
            "__init__",
            autospec=True,
            side_effect=AsyncSearchClient.__init__,
        ) as async_init,
        patch.object(SearchClient, "upload_documents", mock_upload_documents),
        patch.object(
            AsyncSearchClient, "upload_documents", mock_async_upload_documents
        ),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        if use_async:
            await AzureSearch.afrom_texts(
                ["hello world"], DEFAULT_EMBEDDING_MODEL, **kwargs
            )
        else:
            AzureSearch.from_texts(["hello world"], DEFAULT_EMBEDDING_MODEL, **kwargs)

    assert sync_init.call_args.kwargs["credential"] is credential
    assert async_init.call_args.kwargs["credential"] is async_credential


@pytest.mark.requires("azure.search.documents")
def test_azure_search_key_takes_precedence_over_azure_credential() -> None:
    """A non-empty key keeps winning over a credential passed alongside it."""
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    with (
        patch.object(
            SearchClient,
            "__init__",
            autospec=True,
            side_effect=SearchClient.__init__,
        ) as sync_init,
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        AzureSearch(
            azure_search_endpoint=DEFAULT_ENDPOINT,
            azure_search_key=DEFAULT_KEY,
            index_name=DEFAULT_INDEX_NAME,
            embedding_function=DEFAULT_EMBEDDING_MODEL,
            azure_credential=Mock(spec=["get_token"]),
        )

    credential = sync_init.call_args.kwargs["credential"]
    assert isinstance(credential, AzureKeyCredential)
    assert credential.key == DEFAULT_KEY


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("use_async", [False, True])
async def test_from_embeddings_accepts_constructor_kwargs(use_async: bool) -> None:
    """Constructor options must not be forwarded to `add_embeddings`."""
    from azure.search.documents import SearchClient
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient

    class Response:
        succeeded = True

    def mock_upload_documents(
        self: SearchClient, documents: List[object]
    ) -> List[Response]:
        return [Response() for _ in documents]

    async def mock_async_upload_documents(
        self: AsyncSearchClient, documents: List[object]
    ) -> List[Response]:
        return [Response() for _ in documents]

    add_method = "aadd_embeddings" if use_async else "add_embeddings"
    text_embeddings = [("hello world", DEFAULT_EMBEDDING_MODEL.embed_query("hello"))]
    kwargs: Dict[str, Any] = {
        "azure_search_endpoint": DEFAULT_ENDPOINT,
        "azure_search_key": DEFAULT_KEY,
        "index_name": DEFAULT_INDEX_NAME,
        "search_type": "similarity",
        "keys": ["doc-1"],
    }

    with (
        patch.object(
            AzureSearch,
            add_method,
            autospec=True,
            side_effect=getattr(AzureSearch, add_method),
        ) as add_embeddings,
        patch.object(SearchClient, "upload_documents", mock_upload_documents),
        patch.object(
            AsyncSearchClient, "upload_documents", mock_async_upload_documents
        ),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        if use_async:
            vector_store = await AzureSearch.afrom_embeddings(
                text_embeddings, DEFAULT_EMBEDDING_MODEL, **kwargs
            )
        else:
            vector_store = AzureSearch.from_embeddings(
                text_embeddings, DEFAULT_EMBEDDING_MODEL, **kwargs
            )

    assert vector_store.search_type == "similarity"
    assert add_embeddings.call_args.kwargs == {"keys": ["doc-1"]}


@pytest.mark.requires("azure.search.documents")
@pytest.mark.parametrize("use_async", [False, True])
async def test_add_texts_accepts_one_shot_iterable(use_async: bool) -> None:
    """Texts from a generator must not be lost after they are embedded."""
    from azure.search.documents import SearchClient
    from azure.search.documents.aio import SearchClient as AsyncSearchClient
    from azure.search.documents.indexes import SearchIndexClient

    class Response:
        succeeded = True

    uploaded: List[Dict[str, Any]] = []

    def mock_upload_documents(
        self: SearchClient, documents: List[Dict[str, Any]]
    ) -> List[Response]:
        uploaded.extend(documents)
        return [Response() for _ in documents]

    async def mock_async_upload_documents(
        self: AsyncSearchClient, documents: List[Dict[str, Any]]
    ) -> List[Response]:
        uploaded.extend(documents)
        return [Response() for _ in documents]

    texts = ["page zero", "page one"]

    with (
        patch.object(SearchClient, "upload_documents", mock_upload_documents),
        patch.object(
            AsyncSearchClient, "upload_documents", mock_async_upload_documents
        ),
        patch.object(SearchIndexClient, "get_index", mock_default_index),
    ):
        vector_store = create_vector_store()
        if use_async:
            ids = await vector_store.aadd_texts(text for text in texts)
        else:
            ids = vector_store.add_texts(text for text in texts)

    assert [doc["content"] for doc in uploaded] == texts
    assert len(ids) == len(texts)
