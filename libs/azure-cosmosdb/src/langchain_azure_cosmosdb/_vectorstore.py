"""Vector Store for CosmosDB NoSql."""

from __future__ import annotations

import asyncio
import re
import uuid
import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Collection,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
)

import numpy as np
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever
from pydantic import ConfigDict, model_validator

from langchain_azure_cosmosdb._request_charge import (
    CosmosDBRequestChargeCallback,
    RequestChargeAccumulator,
)
from langchain_azure_cosmosdb._utils import (
    extract_partition_key_paths,
    extract_partition_key_value,
    maximal_marginal_relevance,
)

if TYPE_CHECKING:
    from azure.cosmos import ContainerProxy, CosmosClient
    from azure.identity import DefaultAzureCredential

USER_AGENT = "langchain-azure-cosmosdb-vectorstore"

# ruff: noqa: E501

# CosmosDB NoSQL SQL reserved keywords that cannot be used as unquoted identifiers.
_COSMOS_SQL_RESERVED_KEYWORDS = frozenset(
    {
        "AND",
        "ANY",
        "ARRAY",
        "AS",
        "ASC",
        "BETWEEN",
        "BY",
        "CASE",
        "CAST",
        "COALESCE",
        "CROSS",
        "DESC",
        "DISTINCT",
        "ELSE",
        "END",
        "EXISTS",
        "FALSE",
        "FROM",
        "GROUP",
        "HAVING",
        "IN",
        "INTO",
        "IS",
        "JOIN",
        "LEFT",
        "LIKE",
        "LIMIT",
        "NOT",
        "NULL",
        "OFFSET",
        "ON",
        "OR",
        "ORDER",
        "RIGHT",
        "SELECT",
        "SET",
        "THEN",
        "TOP",
        "TRUE",
        "UNDEF",
        "UNION",
        "UPDATE",
        "VALUE",
        "VALUES",
        "WHEN",
        "WHERE",
        "WITH",
    }
)

_VALID_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_sql_identifier(name: str, field_label: str) -> None:
    """Raise ValueError if *name* is not a valid CosmosDB NoSQL identifier.

    Args:
        name: The identifier string to validate.
        field_label: Human-readable label used in the error message.

    Raises:
        ValueError: If *name* is not a valid identifier.
    """
    if not _VALID_IDENTIFIER_RE.match(name):
        raise ValueError(
            f"'{name}' is not a valid CosmosDB NoSQL identifier for '{field_label}'. "
            "Identifiers must start with a letter or underscore and contain only "
            "letters, digits, and underscores."
        )
    if name.upper() in _COSMOS_SQL_RESERVED_KEYWORDS:
        raise ValueError(
            f"'{name}' is a reserved CosmosDB NoSQL keyword and cannot be used "
            f"as '{field_label}'."
        )


def _merge_where_parameters(
    parameters: List[Dict[str, Any]],
    where_parameters: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Append ``where_parameters`` to the query parameters.

    Args:
        parameters: Parameters generated for the search query.
        where_parameters: Parameters referenced by the ``where`` clause.

    Returns:
        The combined parameter list.

    Raises:
        ValueError: If a ``where`` parameter name collides with another one.
    """
    if not where_parameters:
        return parameters
    names = {p["name"] for p in parameters}
    for param in where_parameters:
        if param["name"] in names:
            raise ValueError(
                f"where_parameters name '{param['name']}' conflicts with "
                "another query parameter."
            )
        names.add(param["name"])
    return [*parameters, *where_parameters]


class AzureCosmosDBNoSqlVectorSearch(VectorStore):
    """`Azure Cosmos DB for NoSQL` vector store.

    To use, you should have both:
        - the ``azure-cosmos`` python package installed

    You can read more about vector search, full text search
    and hybrid search using AzureCosmosDBNoSQL here:
    https://learn.microsoft.com/en-us/azure/cosmos-db/nosql/vector-search
    https://learn.microsoft.com/en-us/azure/cosmos-db/gen-ai/full-text-search
    https://learn.microsoft.com/en-us/azure/cosmos-db/gen-ai/hybrid-search
    """

    VALID_SEARCH_TYPES = {
        "vector",
        "vector_score_threshold",
        "full_text_search",
        "full_text_ranking",
        "hybrid",
        "hybrid_score_threshold",
    }

    def __init__(
        self,
        *,
        cosmos_client: CosmosClient,
        embedding: Embeddings,
        vector_embedding_policy: Dict[str, Any],
        indexing_policy: Dict[str, Any],
        cosmos_container_properties: Dict[str, Any],
        cosmos_database_properties: Dict[str, Any],
        full_text_policy: Optional[Dict[str, Any]] = None,
        vector_search_fields: Dict[str, Any],
        database_name: str = "vectorSearchDB",
        container_name: str = "vectorSearchContainer",
        search_type: str = "vector",
        metadata_key: str = "metadata",
        create_container: bool = True,
        full_text_search_enabled: bool = False,
        table_alias: str = "c",
        request_charge_callback: Optional[CosmosDBRequestChargeCallback] = None,
    ) -> None:
        """Constructor for AzureCosmosDBNoSqlVectorSearch.

        Args:
            cosmos_client: Client used to connect to azure cosmosdb no sql account.
            database_name: Name of the database to be created.
            container_name: Name of the container to be created.
            embedding: Text embedding model to use.
            vector_embedding_policy: Vector Embedding Policy for the container.
            full_text_policy: Full Text Policy for the container.
            indexing_policy: Indexing Policy for the container.
            cosmos_container_properties: Container Properties for the container.
            cosmos_database_properties: Database Properties for the container.
            vector_search_fields: Vector Search and Text
                                  Search Fields for the container.
            search_type: CosmosDB Search Type to be performed.
            metadata_key: Metadata key to use for data schema.
            create_container: Set to true if the container does not exist.
            full_text_search_enabled: Set to true if the full text search is enabled.
            table_alias: Alias for the table to use in the WHERE clause.
            request_charge_callback: Optional callback invoked with the request charge
                aggregated across all requests in a logical operation.
        """
        self._cosmos_client = cosmos_client
        self._database_name = database_name
        self._container_name = container_name
        self._embedding = embedding
        self._vector_embedding_policy = vector_embedding_policy
        self._full_text_policy = full_text_policy
        self._indexing_policy = indexing_policy
        self._cosmos_container_properties = cosmos_container_properties
        self._cosmos_database_properties = cosmos_database_properties
        self._vector_search_fields = vector_search_fields
        self._metadata_key = metadata_key
        self._create_container = create_container
        self._full_text_search_enabled = full_text_search_enabled
        self._search_type = search_type
        self._table_alias = table_alias
        self._request_charge_callback = request_charge_callback

        if self._create_container:
            if (
                self._indexing_policy["vectorIndexes"] is None
                or len(self._indexing_policy["vectorIndexes"]) == 0
            ):
                raise ValueError(
                    "vectorIndexes cannot be null or empty in the indexing_policy."
                )
            if (
                self._vector_embedding_policy is None
                or len(vector_embedding_policy["vectorEmbeddings"]) == 0
            ):
                raise ValueError(
                    "vectorEmbeddings cannot be null "
                    "or empty in the vector_embedding_policy."
                )
            if self._cosmos_container_properties["partition_key"] is None:
                raise ValueError(
                    "partition_key cannot be null or empty for a container."
                )
            if self._full_text_search_enabled:
                if (
                    self._indexing_policy["fullTextIndexes"] is None
                    or len(self._indexing_policy["fullTextIndexes"]) == 0
                ):
                    raise ValueError(
                        "fullTextIndexes cannot be null or empty in the "
                        "indexing_policy if full text search is enabled."
                    )
                if (
                    self._full_text_policy is None
                    or len(self._full_text_policy["fullTextPaths"]) == 0
                ):
                    raise ValueError(
                        "fullTextPaths cannot be null or empty in the "
                        "full_text_policy if full text search is enabled."
                    )
        if self._vector_search_fields is None:
            raise ValueError(
                "vectorSearchFields cannot be null or empty in the vector_search_fields."  # noqa:E501
            )

        # Validate that field names are valid CosmosDB NoSQL identifiers to prevent
        # generating malformed SQL queries at runtime.
        _validate_sql_identifier(self._metadata_key, "metadata_key")
        _validate_sql_identifier(self._table_alias, "table_alias")
        _validate_sql_identifier(
            self._vector_search_fields["text_field"],
            "vector_search_fields['text_field']",
        )
        _validate_sql_identifier(
            self._vector_search_fields["embedding_field"],
            "vector_search_fields['embedding_field']",
        )

        # Create the database if it already doesn't exist
        self._database = self._cosmos_client.create_database_if_not_exists(
            id=self._database_name,
            offer_throughput=self._cosmos_database_properties.get("offer_throughput"),
            session_token=self._cosmos_database_properties.get("session_token"),
            initial_headers=self._cosmos_database_properties.get("initial_headers"),
            etag=self._cosmos_database_properties.get("etag"),
            match_condition=self._cosmos_database_properties.get("match_condition"),
        )

        # Create the collection if it already doesn't exist
        self._container = self._database.create_container_if_not_exists(
            id=self._container_name,
            partition_key=self._cosmos_container_properties["partition_key"],
            indexing_policy=self._indexing_policy,
            default_ttl=self._cosmos_container_properties.get("default_ttl"),
            offer_throughput=self._cosmos_container_properties.get("offer_throughput"),
            unique_key_policy=self._cosmos_container_properties.get(
                "unique_key_policy"
            ),
            conflict_resolution_policy=self._cosmos_container_properties.get(
                "conflict_resolution_policy"
            ),
            analytical_storage_ttl=self._cosmos_container_properties.get(
                "analytical_storage_ttl"
            ),
            computed_properties=self._cosmos_container_properties.get(
                "computed_properties"
            ),
            etag=self._cosmos_container_properties.get("etag"),
            match_condition=self._cosmos_container_properties.get("match_condition"),
            session_token=self._cosmos_container_properties.get("session_token"),
            initial_headers=self._cosmos_container_properties.get("initial_headers"),
            vector_embedding_policy=self._vector_embedding_policy,
            full_text_policy=self._full_text_policy,
        )

    @property
    def embeddings(self) -> Embeddings:
        """Access the query embedding object."""
        return self._embedding

    def close(self) -> None:
        """Close the underlying CosmosDB client if owned by this instance.

        Call this when the vectorstore was created via
        ``from_connection_string_and_aad`` or
        ``from_connection_string_and_key`` to release the connection.
        Alternatively, use the instance as a context manager.
        """
        if getattr(self, "_owns_client", False) and self._cosmos_client is not None:
            self._cosmos_client.close()

    def __enter__(self) -> AzureCosmosDBNoSqlVectorSearch:
        """Enter context manager."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Exit context manager and close client."""
        self.close()

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Run more texts through the embeddings and add to the vectorstore.

        Args:
            texts: Iterable of strings to add to the vectorstore.
            metadatas: Optional list of metadatas associated with the texts.
            ids: Optional list of ids associated with the texts.
            **kwargs: Additional keyword arguments to pass to the embedding method.

        Returns:
            List of ids from adding the texts into the vectorstore.
        """
        _texts = list(texts)
        _metadatas = list(metadatas if metadatas is not None else ({} for _ in _texts))
        _ids = list(ids if ids is not None else (str(uuid.uuid4()) for _ in _texts))

        return self._insert_texts(_texts, _metadatas, _ids)

    def _insert_texts(
        self, texts: List[str], metadatas: List[Dict[str, Any]], ids: List[str]
    ) -> List[str]:
        """Used to Load Documents into the collection.

        Args:
            texts: The list of documents strings to load
            metadatas: The list of metadata objects associated with each document
            ids: The list of id objects associated with each document

        Returns:
            List of ids from adding the texts into the vectorstore.
        """
        if not texts:
            raise ValueError("Texts can not be null or empty")

        embeddings = self._embedding.embed_documents(texts)
        text_key = self._vector_search_fields["text_field"]
        embedding_key = self._vector_search_fields["embedding_field"]

        to_insert = [
            {
                "id": i,
                text_key: t,
                embedding_key: embedding,
                self._metadata_key: m,
            }
            for i, t, m, embedding in zip(ids, texts, metadatas, embeddings)
        ]

        pk_def = self._cosmos_container_properties["partition_key"]
        pk_paths = extract_partition_key_paths(pk_def)
        self._batch_insert(to_insert, pk_paths)
        # Return IDs in original input order (batch grouping may reorder).
        return ids

    def _batch_insert(self, items: List[Dict[str, Any]], pk_paths: List[str]) -> None:
        """Insert items using transactional batch grouped by partition key.

        Args:
            items: Documents to insert.
            pk_paths: Partition key paths from
                :func:`extract_partition_key_paths` (e.g. ``["/id"]``).
        """
        _BATCH_LIMIT = 100

        # Group items by partition key value
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for item in items:
            pk_val = extract_partition_key_value(item, pk_paths)
            groups.setdefault(pk_val, []).append(item)

        for pk_val, group in groups.items():
            for i in range(0, len(group), _BATCH_LIMIT):
                batch = [
                    ("create", (item,), {}) for item in group[i : i + _BATCH_LIMIT]
                ]
                self._container.execute_item_batch(batch, partition_key=pk_val)

    @classmethod
    def _from_kwargs(
        cls,
        embedding: Embeddings,
        *,
        cosmos_client: CosmosClient,
        vector_embedding_policy: Dict[str, Any],
        indexing_policy: Dict[str, Any],
        cosmos_container_properties: Dict[str, Any],
        cosmos_database_properties: Dict[str, Any],
        vector_search_fields: Dict[str, Any],
        full_text_policy: Optional[Dict[str, Any]] = None,
        database_name: str = "vectorSearchDB",
        container_name: str = "vectorSearchContainer",
        metadata_key: str = "metadata",
        create_container: bool = True,
        full_text_search_enabled: bool = False,
        search_type: str = "vector",
        request_charge_callback: Optional[CosmosDBRequestChargeCallback] = None,
        **kwargs: Any,
    ) -> AzureCosmosDBNoSqlVectorSearch:
        if kwargs:
            warnings.warn(
                "Method 'from_texts' of AzureCosmosDBNoSql vector "
                "store invoked with "
                f"unsupported arguments "
                f"({', '.join(sorted(kwargs))}), "
                "which will be ignored."
            )

        return cls(
            embedding=embedding,
            cosmos_client=cosmos_client,
            vector_embedding_policy=vector_embedding_policy,
            full_text_policy=full_text_policy,
            indexing_policy=indexing_policy,
            cosmos_container_properties=cosmos_container_properties,
            cosmos_database_properties=cosmos_database_properties,
            database_name=database_name,
            container_name=container_name,
            vector_search_fields=vector_search_fields,
            metadata_key=metadata_key,
            create_container=create_container,
            full_text_search_enabled=full_text_search_enabled,
            search_type=search_type,
            request_charge_callback=request_charge_callback,
        )

    @classmethod
    def from_texts(
        cls,
        texts: List[str],
        embedding: Embeddings,
        metadatas: Optional[List[dict]] = None,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> AzureCosmosDBNoSqlVectorSearch:
        """Create an AzureCosmosDBNoSqlVectorSearch vectorstore from raw texts.

        Args:
            texts: the texts to insert.
            embedding: the embedding function to use in the store.
            metadatas: metadata dicts for the texts.
            ids: id dicts for the texts.
            **kwargs: Additional keyword arguments passed to the
                ``AzureCosmosDBNoSqlVectorSearch`` constructor.

        Returns:
            an ``AzureCosmosDBNoSqlVectorSearch`` vectorstore.
        """
        vectorstore = AzureCosmosDBNoSqlVectorSearch._from_kwargs(embedding, **kwargs)
        vectorstore.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids,
        )
        return vectorstore

    @classmethod
    def from_connection_string_and_aad(
        cls,
        connection_string: str,
        defaultAzureCredential: DefaultAzureCredential,
        texts: List[str],
        embedding: Embeddings,
        metadatas: Optional[List[dict]] = None,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> AzureCosmosDBNoSqlVectorSearch:
        """Initialize an AzureCosmosDBNoSqlVectorSearch vectorstore."""
        cosmos_client = CosmosClient(
            connection_string, defaultAzureCredential, user_agent=USER_AGENT
        )
        try:
            kwargs["cosmos_client"] = cosmos_client
            vectorstore = cls._from_kwargs(embedding, **kwargs)
            vectorstore.add_texts(
                texts=texts,
                metadatas=metadatas,
                ids=ids,
            )
            vectorstore._owns_client = True
            return vectorstore
        except Exception:
            cosmos_client.close()
            raise

    @classmethod
    def from_connection_string_and_key(
        cls,
        connection_string: str,
        key: str,
        texts: List[str],
        embedding: Embeddings,
        metadatas: Optional[List[dict]] = None,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> AzureCosmosDBNoSqlVectorSearch:
        """Initialize an AzureCosmosDBNoSqlVectorSearch vectorstore."""
        cosmos_client = CosmosClient(connection_string, key, user_agent=USER_AGENT)
        try:
            kwargs["cosmos_client"] = cosmos_client
            vectorstore = cls._from_kwargs(embedding, **kwargs)
            vectorstore.add_texts(
                texts=texts,
                metadatas=metadatas,
                ids=ids,
            )
            vectorstore._owns_client = True
            return vectorstore
        except Exception:
            cosmos_client.close()
            raise

    def delete(
        self,
        ids: Optional[List[str]] = None,
        partition_key_values: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Optional[bool]:
        """Remove documents by their IDs.

        Args:
            ids: List of document IDs to delete.
            partition_key_values: Partition key values corresponding
                to each document ID. Required when the container's
                partition key path is not ``/id``. Defaults to using
                the document IDs as partition key values.
            **kwargs: Additional keyword arguments.

        Returns:
            True if all documents were deleted successfully.

        Raises:
            ValueError: If ``ids`` is not provided, or if
                ``partition_key_values`` length doesn't match ``ids``.
        """
        if ids is None:
            raise ValueError("No document ids provided to delete.")
        if partition_key_values is not None and len(ids) != len(partition_key_values):
            raise ValueError(
                f"Length of ids ({len(ids)}) must match length of "
                f"partition_key_values ({len(partition_key_values)})."
            )
        for i, document_id in enumerate(ids):
            pk = (
                partition_key_values[i]
                if partition_key_values is not None
                else document_id
            )
            self._container.delete_item(document_id, partition_key=pk)
        return True

    def delete_document_by_id(
        self,
        document_id: Optional[str] = None,
        partition_key_value: Optional[str] = None,
    ) -> None:
        """Remove a specific document by ID.

        Args:
            document_id: The document identifier.
            partition_key_value: The partition key value for the
                document. Defaults to the document ID (assumes
                partition key path is ``/id``).
        """
        if document_id is None:
            raise ValueError("No document ids provided to delete.")
        pk = partition_key_value if partition_key_value is not None else document_id
        self._container.delete_item(document_id, partition_key=pk)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        with_embedding: bool = False,
        search_type: Optional[str] = "vector",
        offset_limit: Optional[str] = None,
        projection_mapping: Optional[Dict[str, Any]] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
        threshold: Optional[float] = 0.5,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs most similar to query."""
        search_type = search_type or self._search_type

        if search_type not in self.VALID_SEARCH_TYPES:
            raise ValueError(
                f"Invalid search_type '{search_type}'. "
                f"Valid options are: {self.VALID_SEARCH_TYPES}"
            )

        docs_and_scores = self.similarity_search_with_score(
            query,
            k=k,
            with_embedding=with_embedding,
            search_type=search_type,
            offset_limit=offset_limit,
            projection_mapping=projection_mapping,
            full_text_rank_filter=full_text_rank_filter,
            where=where,
            where_parameters=where_parameters,
            weights=weights,
            threshold=threshold,
            **kwargs,
        )

        return [doc for doc, _ in docs_and_scores]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        with_embedding: bool = False,
        search_type: Optional[str] = "vector",
        offset_limit: Optional[str] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        projection_mapping: Optional[Dict[str, Any]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
        threshold: Optional[float] = 0.5,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Run similarity search with distance."""
        docs_and_scores = []
        search_type = search_type or self._search_type

        if search_type not in self.VALID_SEARCH_TYPES:
            raise ValueError(
                f"Invalid search_type '{search_type}'. "
                f"Valid options are: {self.VALID_SEARCH_TYPES}"
            )

        if search_type == "vector":
            embeddings = self._embedding.embed_query(query)
            docs_and_scores = self.vector_search_with_score(
                search_type=search_type,
                embeddings=embeddings,
                k=k,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
            )
        elif search_type == "vector_score_threshold":
            embeddings = self._embedding.embed_query(query)
            docs_and_scores = self.vector_search_with_threshold(
                search_type=search_type,
                embeddings=embeddings,
                k=k,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
                threshold=threshold or 0.5,
            )
        elif search_type == "full_text_search":
            docs_and_scores = self.full_text_search(
                k=k,
                search_type=search_type,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
            )

        elif search_type == "full_text_ranking":
            docs_and_scores = self.full_text_ranking(
                k=k,
                search_type=search_type,
                offset_limit=offset_limit,
                full_text_rank_filter=full_text_rank_filter,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
            )
        elif search_type == "hybrid":
            embeddings = self._embedding.embed_query(query)
            docs_and_scores = self.hybrid_search_with_score(
                search_type=search_type,
                embeddings=embeddings,
                k=k,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                full_text_rank_filter=full_text_rank_filter,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
                weights=weights,
            )
        elif search_type == "hybrid_score_threshold":
            embeddings = self._embedding.embed_query(query)
            docs_and_scores = self.hybrid_search_with_threshold(
                search_type=search_type,
                embeddings=embeddings,
                k=k,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                full_text_rank_filter=full_text_rank_filter,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
                weights=weights,
                threshold=threshold or 0.5,
            )
        return docs_and_scores

    def similarity_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs most similar to the given embedding vector.

        Args:
            embedding: Embedding to look up documents similar to.
            k: Number of Documents to return.
            **kwargs: Additional keyword arguments passed to
                ``vector_search_with_score``.

        Returns:
            List of Documents most similar to the embedding.
        """
        docs_and_scores = self.vector_search_with_score(
            search_type="vector",
            embeddings=embedding,
            k=k,
            **kwargs,
        )
        return [doc for doc, _ in docs_and_scores]

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        search_type: str = "vector",
        with_embedding: bool = False,
        offset_limit: Optional[str] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        projection_mapping: Optional[Dict[str, Any]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs selected using the maximal marginal relevance."""  # noqa:E501
        docs = self.vector_search_with_score(
            search_type=search_type,
            embeddings=embedding,
            k=fetch_k,
            with_embedding=True,
            offset_limit=offset_limit,
            full_text_rank_filter=full_text_rank_filter,
            projection_mapping=projection_mapping,
            where=where,
            where_parameters=where_parameters,
            weights=weights,
        )

        # Re-ranks the docs using MMR
        mmr_doc_indexes = maximal_marginal_relevance(
            np.array(embedding),
            [
                doc.metadata[self._vector_search_fields["embedding_field"]]
                for doc, _ in docs
            ],
            k=k,
            lambda_mult=lambda_mult,
        )

        mmr_docs = [docs[i][0] for i in mmr_doc_indexes]
        return mmr_docs

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        search_type: str = "vector",
        with_embedding: bool = False,
        offset_limit: Optional[str] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        projection_mapping: Optional[Dict[str, Any]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Return docs selected using the maximal marginal relevance."""  # noqa:E501
        embeddings = self._embedding.embed_query(query)

        docs = self.max_marginal_relevance_search_by_vector(
            embeddings,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            search_type=search_type,
            with_embedding=with_embedding,
            offset_limit=offset_limit,
            full_text_rank_filter=full_text_rank_filter,
            projection_mapping=projection_mapping,
            where=where,
            where_parameters=where_parameters,
            weights=weights,
        )
        return docs

    def vector_search_with_score(
        self,
        search_type: str,
        embeddings: List[float],
        k: int = 4,
        with_embedding: bool = False,
        offset_limit: Optional[str] = None,
        *,
        projection_mapping: Optional[Dict[str, Any]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Returns the most similar indexed documents to the embeddings."""  # noqa:E501
        query, parameters = self._construct_query(
            k=k,
            search_type=search_type,
            embeddings=embeddings,
            offset_limit=offset_limit,
            projection_mapping=projection_mapping,
            with_embedding=with_embedding,
            where=where,
            where_parameters=where_parameters,
        )

        return self._execute_query(
            query=query,
            search_type=search_type,
            parameters=parameters,
            with_embedding=with_embedding,
            projection_mapping=projection_mapping,
        )

    def vector_search_with_threshold(
        self,
        search_type: str,
        embeddings: List[float],
        threshold: float = 0.5,
        k: int = 4,
        with_embedding: bool = False,
        offset_limit: Optional[str] = None,
        *,
        projection_mapping: Optional[Dict[str, Any]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Returns the most similar indexed documents to the embeddings."""  # noqa:E501
        query, parameters = self._construct_query(
            k=k,
            search_type=search_type,
            embeddings=embeddings,
            offset_limit=offset_limit,
            projection_mapping=projection_mapping,
            with_embedding=with_embedding,
            where=where,
            where_parameters=where_parameters,
        )

        return self._execute_query(
            query=query,
            search_type=search_type,
            parameters=parameters,
            with_embedding=with_embedding,
            projection_mapping=projection_mapping,
            threshold=threshold,
        )

    def full_text_search(
        self,
        search_type: str,
        k: int = 4,
        offset_limit: Optional[str] = None,
        *,
        projection_mapping: Optional[Dict[str, Any]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[Document, float]]:
        """Returns the documents based on the search text provided in the filters."""  # noqa:E501
        query, parameters = self._construct_query(
            k=k,
            search_type=search_type,
            offset_limit=offset_limit,
            projection_mapping=projection_mapping,
            where=where,
            where_parameters=where_parameters,
        )

        return self._execute_query(
            query=query,
            search_type=search_type,
            parameters=parameters,
            with_embedding=False,
            projection_mapping=projection_mapping,
        )

    def full_text_ranking(
        self,
        search_type: str,
        k: int = 4,
        offset_limit: Optional[str] = None,
        *,
        projection_mapping: Optional[Dict[str, Any]] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Tuple[Document, float]]:
        """Returns the documents based on the search text provided full text rank filters."""  # noqa:E501
        query, parameters = self._construct_query(
            k=k,
            search_type=search_type,
            offset_limit=offset_limit,
            projection_mapping=projection_mapping,
            full_text_rank_filter=full_text_rank_filter,
            where=where,
            where_parameters=where_parameters,
        )

        return self._execute_query(
            query=query,
            search_type=search_type,
            parameters=parameters,
            with_embedding=False,
            projection_mapping=projection_mapping,
        )

    def hybrid_search_with_score(
        self,
        search_type: str,
        embeddings: List[float],
        k: int = 4,
        with_embedding: bool = False,
        offset_limit: Optional[str] = None,
        *,
        projection_mapping: Optional[Dict[str, Any]] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
    ) -> List[Tuple[Document, float]]:
        """Returns the documents based on the embeddings and text provided full text rank filters."""  # noqa:E501
        query, parameters = self._construct_query(
            k=k,
            search_type=search_type,
            embeddings=embeddings,
            offset_limit=offset_limit,
            projection_mapping=projection_mapping,
            full_text_rank_filter=full_text_rank_filter,
            where=where,
            where_parameters=where_parameters,
            weights=weights,
        )
        return self._execute_query(
            query=query,
            search_type=search_type,
            parameters=parameters,
            with_embedding=with_embedding,
            projection_mapping=projection_mapping,
        )

    def hybrid_search_with_threshold(
        self,
        search_type: str,
        embeddings: List[float],
        threshold: float = 0.5,
        k: int = 4,
        with_embedding: bool = False,
        offset_limit: Optional[str] = None,
        *,
        projection_mapping: Optional[Dict[str, Any]] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
    ) -> List[Tuple[Document, float]]:
        """Returns the documents based on the embeddings and text provided full text rank filters."""  # noqa:E501
        query, parameters = self._construct_query(
            k=k,
            search_type=search_type,
            embeddings=embeddings,
            offset_limit=offset_limit,
            projection_mapping=projection_mapping,
            full_text_rank_filter=full_text_rank_filter,
            where=where,
            where_parameters=where_parameters,
            weights=weights,
        )
        return self._execute_query(
            query=query,
            search_type=search_type,
            parameters=parameters,
            with_embedding=with_embedding,
            projection_mapping=projection_mapping,
            threshold=threshold,
        )

    def _construct_query(
        self,
        k: int,
        search_type: str,
        embeddings: Optional[List[float]] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        offset_limit: Optional[str] = None,
        projection_mapping: Optional[Dict[str, Any]] = None,
        with_embedding: bool = False,
        where: Optional[str] = None,
        where_parameters: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        # Validate identifiers that will be interpolated into SQL
        if projection_mapping:
            for key, alias in projection_mapping.items():
                _validate_sql_identifier(key, "projection_mapping key")
                _validate_sql_identifier(str(alias), "projection_mapping alias")
        if full_text_rank_filter:
            for item in full_text_rank_filter:
                _validate_sql_identifier(
                    item["search_field"], "full_text_rank_filter search_field"
                )

        query = f"""SELECT {"TOP @limit " if not offset_limit else ""}"""
        query += self._generate_projection_fields(
            projection_mapping,
            search_type,
            full_text_rank_filter,
            with_embedding,
        )
        table = self._table_alias
        query += f" FROM {table}"

        if where:
            query += f" WHERE {where}"

        # Corrected full_text_ranking logic
        if search_type == "full_text_ranking":
            if not full_text_rank_filter:
                raise ValueError(
                    "full_text_rank_filter required for full_text_ranking."
                )
            if len(full_text_rank_filter) == 1:
                item = full_text_rank_filter[0]
                terms = ", ".join(
                    [
                        f"@{item['search_field']}_term_{i}"
                        for i, _ in enumerate(item["search_text"].split())
                    ]
                )
                query += f" ORDER BY RANK FullTextScore({table}[@{item['search_field']}], {terms})"
            else:
                rank_components = []
                for item in full_text_rank_filter:
                    terms = ", ".join(
                        [
                            f"@{item['search_field']}_term_{i}"
                            for i, _ in enumerate(item["search_text"].split())
                        ]
                    )
                    component = (
                        f"FullTextScore({table}[@{item['search_field']}], {terms})"
                    )
                    rank_components.append(component)
                query += f" ORDER BY RANK RRF({', '.join(rank_components)})"
        elif search_type in ("vector", "vector_score_threshold"):
            query += f" ORDER BY VectorDistance({table}[@embeddingKey], @embeddings)"
        elif search_type in ("hybrid", "hybrid_score_threshold"):
            if not full_text_rank_filter:
                raise ValueError("full_text_rank_filter required for hybrid search.")
            rank_components = []
            for item in full_text_rank_filter:
                terms = ", ".join(
                    [
                        f"@{item['search_field']}_term_{i}"
                        for i, _ in enumerate(item["search_text"].split())
                    ]
                )
                component = f"FullTextScore({table}[@{item['search_field']}], {terms})"
                rank_components.append(component)
            # Number of RRF components = full text scores + VectorDistance
            num_components = len(rank_components) + 1
            if weights and len(weights) != num_components:
                raise ValueError(
                    f"weights must have {num_components} elements "
                    f"(one per RRF component: {len(rank_components)} "
                    f"FullTextScore + 1 VectorDistance), "
                    f"got {len(weights)}."
                )
            query += f" ORDER BY RANK RRF({', '.join(rank_components)}, VectorDistance({table}[@embeddingKey], @embeddings)"
            if weights:
                query += ", @weights)"
            else:
                query += ")"

        if offset_limit:
            query += f" {offset_limit}"

        parameters = self._build_parameters(
            k=k,
            search_type=search_type,
            embeddings=embeddings,
            projection_mapping=projection_mapping,
            full_text_rank_filter=full_text_rank_filter,
            weights=weights,
        )
        return query, _merge_where_parameters(parameters, where_parameters)

    def _generate_projection_fields(
        self,
        projection_mapping: Optional[Dict[str, Any]],
        search_type: str,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        with_embedding: bool = False,
    ) -> str:
        # TODO: Remove the if check, once parametrized queries
        #  are supported for these query functions.
        table = self._table_alias

        if projection_mapping:
            projection = ", ".join(
                f"{table}.{key} as {alias}" for key, alias in projection_mapping.items()
            )
        elif full_text_rank_filter:
            projection = f"{table}.id, " + ", ".join(
                f"{table}[@{search_item['search_field']}] as {search_item['search_field']}"
                for search_item in full_text_rank_filter
            )
        else:
            projection = f"{table}.id, {table}[@textKey] as {self._vector_search_fields['text_field']}, {table}[@metadataKey] as {self._metadata_key}"

        if search_type in ("vector", "vector_score_threshold"):
            if with_embedding:
                projection += f", {table}[@embeddingKey] as {self._vector_search_fields['embedding_field']}"
            projection += (
                f", VectorDistance({table}[@embeddingKey], @embeddings) as VectorScore"
            )
        elif search_type in ("hybrid", "hybrid_score_threshold"):
            if with_embedding:
                projection += f", {table}[@embeddingKey] as {self._vector_search_fields['embedding_field']}"
            projection += (
                f", VectorDistance({table}[@embeddingKey], @embeddings) as VectorScore"
            )
        return projection

    def _build_parameters(
        self,
        k: int,
        search_type: str,
        embeddings: Optional[List[float]],
        projection_mapping: Optional[Dict[str, Any]] = None,
        full_text_rank_filter: Optional[List[Dict[str, str]]] = None,
        weights: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        parameters: List[Dict[str, Any]] = [
            {"name": "@limit", "value": k},
        ]

        if projection_mapping:
            for key in projection_mapping.keys():
                parameters.append({"name": f"@{key}", "value": key})
        else:
            parameters.append(
                {"name": "@textKey", "value": self._vector_search_fields["text_field"]}
            )
            parameters.append({"name": "@metadataKey", "value": self._metadata_key})

        if search_type in (
            "vector",
            "vector_score_threshold",
            "hybrid",
            "hybrid_score_threshold",
        ):
            parameters.append(
                {
                    "name": "@embeddingKey",
                    "value": self._vector_search_fields["embedding_field"],
                }
            )
            parameters.append({"name": "@embeddings", "value": embeddings})
            if weights:
                parameters.append({"name": "@weights", "value": weights})

        if full_text_rank_filter:
            for item in full_text_rank_filter:
                parameters.append(
                    {"name": f"@{item['search_field']}", "value": item["search_field"]}
                )
                for i, term in enumerate(item["search_text"].split()):
                    parameters.append(
                        {"name": f"@{item['search_field']}_term_{i}", "value": term}
                    )

        return parameters

    def _execute_query(
        self,
        query: str,
        search_type: str,
        parameters: List[Dict[str, Any]],
        with_embedding: bool,
        projection_mapping: Optional[Dict[str, Any]],
        threshold: Optional[float] = 0.0,
    ) -> List[Tuple[Document, float]]:
        docs_and_scores = []
        request_charge = RequestChargeAccumulator()
        # Eager consumption ensures the response hook observes every query page.
        items = list(
            self._container.query_items(
                query=query,
                parameters=parameters,
                enable_cross_partition_query=True,
                response_hook=request_charge.response_hook,
            )
        )
        threshold = threshold or 0.0
        has_score = search_type in (
            "vector",
            "hybrid",
            "vector_score_threshold",
            "hybrid_score_threshold",
        )

        for item in items:
            metadata = item.pop(self._metadata_key, {})
            score = item.get("VectorScore", 0.0) if has_score else 0.0

            if with_embedding and has_score:
                metadata[self._vector_search_fields["embedding_field"]] = item[
                    self._vector_search_fields["embedding_field"]
                ]

            if search_type in ("vector_score_threshold", "hybrid_score_threshold"):
                dist_fn = (
                    self._vector_embedding_policy["vectorEmbeddings"][0]
                    .get("distanceFunction", "cosine")
                    .lower()
                )
                # Euclidean: lower = more similar, skip above threshold.
                # Cosine/DotProduct: higher = more similar, skip below.
                if dist_fn == "euclidean":
                    if score >= threshold:
                        continue
                elif score <= threshold:
                    continue

            if (
                projection_mapping
                and self._vector_search_fields["text_field"] in projection_mapping
            ):
                text_key = projection_mapping[self._vector_search_fields["text_field"]]
            else:
                text_key = self._vector_search_fields["text_field"]
            text = item[text_key]

            if projection_mapping:
                for key, alias in projection_mapping.items():
                    if key == self._vector_search_fields["text_field"]:
                        continue
                    metadata[alias] = item[alias]
            else:
                metadata["id"] = item["id"]

            docs_and_scores.append(
                (Document(page_content=text, metadata=metadata), score)
            )
        request_charge.emit(self._request_charge_callback, operation="query")
        return docs_and_scores

    def get_container(self) -> ContainerProxy:
        """Gets the container for the vector store."""
        return self._container

    def as_retriever(self, **kwargs: Any) -> AzureCosmosDBNoSqlVectorStoreRetriever:
        """Return AzureCosmosDBNoSqlVectorStoreRetriever initialized from this VectorStore.

        Args:
            **kwargs: Keyword arguments including (but not limited to):

                - search_type (Optional[str]): Overrides the type of search that
                    the Retriever should perform.

                    Defaults to `self._search_type`.

                    Can be "vector", "hybrid", "full_text_ranking", "full_text_search".

                - search_kwargs (Optional[Dict]): Keyword arguments to pass to the
                    search function.

                    Can include things like:

                    - score_threshold: Minimum relevance threshold for
                        `similarity_score_threshold`
                    - fetch_k: Amount of documents to pass to MMR algorithm
                        (Default: `20`)
                    - lambda_mult: Diversity of results returned by MMR;

                        1 for minimum diversity and 0 for maximum. (Default: `0.5`)

                    - filter: Filter by document metadata

        Returns:
            AzureCosmosDBNoSqlVectorStoreRetriever: Retriever class for VectorStore.
        """  # noqa:E501
        search_type = kwargs.get("search_type", "vector")
        k = kwargs.get("k", 5)
        with_embedding = kwargs.get("with_embedding", False)
        offset_limit = kwargs.get("offset_limit", None)
        projection_mapping = kwargs.get("projection_mapping", None)
        full_text_rank_filter = kwargs.get("full_text_rank_filter", None)
        where = kwargs.get("where", None)
        where_parameters = kwargs.get("where_parameters", None)
        weights = kwargs.get("weights", None)
        score_threshold = kwargs.get("score_threshold", 0.5)

        search_kwargs = {
            "with_embedding": with_embedding,
            "offset_limit": offset_limit,
            "projection_mapping": projection_mapping,
            "full_text_rank_filter": full_text_rank_filter,
            "where": where,
            "where_parameters": where_parameters,
            "weights": weights,
            "score_threshold": score_threshold,
        }

        tags = kwargs.pop("tags", None) or []
        tags.extend(self._get_retriever_tags())
        return AzureCosmosDBNoSqlVectorStoreRetriever(
            vectorstore=self, search_type=search_type, k=k, search_kwargs=search_kwargs
        )


class AzureCosmosDBNoSqlVectorStoreRetriever(VectorStoreRetriever):
    """Retriever that uses `Azure CosmosDB No Sql Search`."""

    vectorstore: AzureCosmosDBNoSqlVectorSearch
    """Azure Search instance used to find similar documents."""
    search_type: str = "vector"
    """Type of search to perform. Options are "vector", 
    "hybrid", "full_text_ranking", "full_text_search"."""
    k: int = 5
    """Number of documents to return."""
    search_kwargs: dict = {}
    """Search params.
        with_embedding:
        offset_limit:
        projection_mapping:
        full_text_rank_filter:
        where:
        where_parameters:
        weights:
        score_threshold: Minimum relevance threshold
            for vector_score_threshold and hybrid_score_threshold
        fetch_k: Amount of documents to pass to MMR algorithm (Default: 20)
        lambda_mult: Diversity of results returned by MMR;
            1 for minimum diversity and 0 for maximum. (Default: 0.5)
        filter: Filter by document metadata
    """

    allowed_search_types: ClassVar[Collection[str]] = (
        "vector",
        "vector_score_threshold",
        "full_text_search",
        "full_text_ranking",
        "hybrid",
        "hybrid_score_threshold",
    )

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @model_validator(mode="before")
    @classmethod
    def validate_search_type(cls, values: Dict) -> Any:
        """Validate search type."""
        if "search_type" in values:
            search_type = values["search_type"]
            if search_type not in cls.allowed_search_types:
                raise ValueError(
                    f"search_type of {search_type} not allowed. Valid values are: "
                    f"{cls.allowed_search_types}"
                )
        return values

    def _get_relevant_documents(
        self,
        query: str,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> List[Document]:
        with_embedding = self.search_kwargs.get("with_embedding", False)
        offset_limit = self.search_kwargs.get("offset_limit", None)
        projection_mapping = self.search_kwargs.get("projection_mapping", None)
        full_text_rank_filter = self.search_kwargs.get("full_text_rank_filter", None)
        where = self.search_kwargs.get("where", None)
        where_parameters = self.search_kwargs.get("where_parameters", None)
        weights = self.search_kwargs.get("weights", None)
        score_threshold = self.search_kwargs.get("score_threshold", 0.0)

        if self.search_type == "vector":
            docs = self.vectorstore.similarity_search(
                query,
                k=self.k,
                search_type=self.search_type,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
            )
        elif self.search_type == "vector_score_threshold":
            docs = self.vectorstore.similarity_search(
                query,
                k=self.k,
                search_type=self.search_type,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
                threshold=score_threshold,
            )
        elif self.search_type == "hybrid":
            docs = self.vectorstore.similarity_search(
                query,
                k=self.k,
                search_type=self.search_type,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                full_text_rank_filter=full_text_rank_filter,
                where=where,
                where_parameters=where_parameters,
                weights=weights,
            )
        elif self.search_type == "hybrid_score_threshold":
            docs = self.vectorstore.similarity_search(
                query,
                k=self.k,
                search_type=self.search_type,
                with_embedding=with_embedding,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                full_text_rank_filter=full_text_rank_filter,
                where=where,
                where_parameters=where_parameters,
                weights=weights,
                threshold=score_threshold,
            )
        elif self.search_type == "full_text_ranking":
            docs = self.vectorstore.similarity_search(
                query,
                k=self.k,
                search_type=self.search_type,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                full_text_rank_filter=full_text_rank_filter,
                where=where,
                where_parameters=where_parameters,
            )
        elif self.search_type == "full_text_search":
            docs = self.vectorstore.similarity_search(
                query,
                k=self.k,
                search_type=self.search_type,
                offset_limit=offset_limit,
                projection_mapping=projection_mapping,
                where=where,
                where_parameters=where_parameters,
            )
        else:
            raise ValueError(f"Query type of {self.search_type} is not allowed.")
        return docs

    async def _aget_relevant_documents(
        self,
        query: str,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> List[Document]:
        return await asyncio.to_thread(
            self._get_relevant_documents,
            query,
            run_manager,  # type: ignore[arg-type]
            **kwargs,
        )
