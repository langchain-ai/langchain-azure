"""Azure CosmosDB implementation of LangGraph checkpointer (async)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

from azure.cosmos import PartitionKey
from azure.cosmos.aio import CosmosClient as AsyncCosmosClient
from azure.cosmos.exceptions import CosmosHttpResponseError
from azure.identity.aio import DefaultAzureCredential as AsyncDefaultAzureCredential
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
    get_checkpoint_id,
)
from langgraph.checkpoint.serde.base import SerializerProtocol

from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
    _build_ancestor_writes_query,
    _CosmosSerializer,
    _extract_checkpoint_id,
    _group_pending_writes,
    _latest_checkpoint_queries,
    _list_checkpoint_queries,
    _load_sorted_writes,
    _make_checkpoint_key,
    _make_checkpoint_writes_key,
    _order_on_path_ancestors,
    _parse_checkpoint_data,
    _pick_latest_checkpoint_key,
    _reconstruct_delta_channel_history,
    _resolve_target_checkpoint_id,
    _validate_key_part,
)

USER_AGENT = "langchain-azure-cosmosdb-checkpoint"

logger = logging.getLogger(__name__)


class CosmosDBSaver(BaseCheckpointSaver):
    """Asynchronous CosmosDB implementation of BaseCheckpointSaver.

    Uses the native ``azure.cosmos.aio`` async client for non-blocking I/O.
    Sync methods (``get_tuple``, ``list``, ``put``, ``put_writes``)
    are provided for compatibility and delegate to the async implementations
    via ``asyncio.run_coroutine_threadsafe``.

    Args:
        container: An already-created async ``ContainerProxy`` instance.
        serde: Optional custom serializer.

    Use ``from_conn_info`` to create an instance:

    Example:
        >>> async with CosmosDBSaver.from_conn_info(
        ...     endpoint="https://your-account.documents.azure.com:443/",
        ...     key="your_key",
        ...     database_name="langgraph_db",
        ...     container_name="checkpoints",
        ... ) as saver:
        ...     config = {"configurable": {"thread_id": "thread-1"}}
        ...     checkpoint_tuple = await saver.aget_tuple(config)
    """

    def __init__(
        self,
        container: Any,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        """Initialize the CosmosDB async checkpoint saver.

        Args:
            container: An already-created async ``ContainerProxy`` instance.
            serde: Optional custom serializer.
        """
        super().__init__(serde=serde)
        self.container = container
        self.cosmos_serde = _CosmosSerializer(self.serde)
        self._loop: asyncio.AbstractEventLoop | None
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

    @classmethod
    @asynccontextmanager
    async def from_conn_info(
        cls,
        *,
        endpoint: str,
        key: str | None = None,
        database_name: str,
        container_name: str,
        serde: SerializerProtocol | None = None,
        cosmos_client_kwargs: dict[str, Any] | None = None,
    ) -> AsyncIterator[CosmosDBSaver]:
        """Create a CosmosDBSaver from explicit connection info.

        Args:
            endpoint: The CosmosDB endpoint URL.
            key: The CosmosDB access key. If omitted, uses
                AsyncDefaultAzureCredential.
            database_name: Name of the CosmosDB database.
            container_name: Name of the CosmosDB container.
            serde: Optional custom serializer.
            cosmos_client_kwargs: Additional keyword arguments passed to
                the ``CosmosClient`` constructor (e.g. ``retry_options``).

        Yields:
            A configured async saver instance.
        """
        credential = key if key else AsyncDefaultAzureCredential()
        extra_kwargs = cosmos_client_kwargs or {}
        try:
            async with AsyncCosmosClient(
                endpoint, credential, user_agent=USER_AGENT, **extra_kwargs
            ) as client:
                database = await client.create_database_if_not_exists(database_name)
                container = await database.create_container_if_not_exists(
                    id=container_name,
                    partition_key=PartitionKey(path="/partition_key"),
                )
                yield cls(container, serde=serde)
        finally:
            if not key and hasattr(credential, "close"):
                await credential.close()

    # ------------------------------------------------------------------ #
    # Async methods (primary implementation)                               #
    # ------------------------------------------------------------------ #

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Fetch a checkpoint tuple from CosmosDB asynchronously.

        Args:
            config: Configuration specifying which checkpoint to retrieve.

        Returns:
            The requested checkpoint tuple, or None if not found.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = get_checkpoint_id(config)
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        _validate_key_part(thread_id, "thread_id")
        _validate_key_part(checkpoint_ns, "checkpoint_ns")

        checkpoint_key = await self._get_checkpoint_key(
            thread_id, checkpoint_ns, checkpoint_id
        )
        if not checkpoint_key:
            return None

        partition_key = _make_checkpoint_key(thread_id, checkpoint_ns, "")

        query = (
            "SELECT * FROM c "
            "WHERE c.partition_key=@partition_key AND c.id=@checkpoint_key"
        )
        parameters = [
            {"name": "@partition_key", "value": partition_key},
            {"name": "@checkpoint_key", "value": checkpoint_key},
        ]
        items = await self._query_items(query, parameters, partition_key)
        checkpoint_data = items[0] if items else {}
        if not checkpoint_data:
            return None

        resolved_checkpoint_id = (
            checkpoint_id
            if checkpoint_id is not None
            else _extract_checkpoint_id(checkpoint_data, checkpoint_key)
        )

        pending_writes = await self._load_pending_writes(
            thread_id, checkpoint_ns, resolved_checkpoint_id
        )

        return _parse_checkpoint_data(
            self.cosmos_serde,
            checkpoint_key,
            checkpoint_data,
            pending_writes=pending_writes,
        )

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """List checkpoints from CosmosDB asynchronously.

        Args:
            config: Base configuration for filtering checkpoints.
            filter: Additional filtering criteria.
            before: List checkpoints created before this configuration.
            limit: Maximum number of checkpoints to return.

        Yields:
            Matching checkpoint tuples.
        """
        if not config:
            return

        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        _validate_key_part(thread_id, "thread_id")
        _validate_key_part(checkpoint_ns, "checkpoint_ns")

        before_id: str | None = None
        if before:
            before_id = get_checkpoint_id(before)

        partition_key = _make_checkpoint_key(thread_id, checkpoint_ns, "")

        if limit is not None and limit < 1:
            raise ValueError("limit must be a positive integer")

        candidates: list[tuple[str, dict[str, Any]]] = []
        for query, parameters in _list_checkpoint_queries(
            thread_id,
            checkpoint_ns,
            partition_key,
            before_id,
            limit,
            apply_top=not filter,
        ):
            async for data in self.container.query_items(
                query=query,
                parameters=parameters,
                partition_key=partition_key,
            ):
                if not (data and "checkpoint" in data and "metadata" in data):
                    continue
                cp_id = _extract_checkpoint_id(data)
                if before_id is not None and not (cp_id < before_id):
                    continue
                candidates.append((cp_id, data))

        candidates.sort(key=lambda pair: pair[0], reverse=True)

        count = 0
        for cp_id, data in candidates:
            key = data["id"]
            checkpoint_tuple = _parse_checkpoint_data(self.cosmos_serde, key, data)
            if checkpoint_tuple is None:
                continue

            if filter:
                metadata = checkpoint_tuple.metadata or {}
                if not all(metadata.get(k) == v for k, v in filter.items()):
                    continue

            pending_writes = await self._load_pending_writes(
                thread_id, checkpoint_ns, cp_id
            )
            yield CheckpointTuple(
                config=checkpoint_tuple.config,
                checkpoint=checkpoint_tuple.checkpoint,
                metadata=checkpoint_tuple.metadata,
                parent_config=checkpoint_tuple.parent_config,
                pending_writes=pending_writes,
            )
            count += 1
            if limit is not None and count >= limit:
                return

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        """Fast-path override of ``BaseCheckpointSaver.aget_delta_channel_history``.

        Replaces the base per-ancestor ``aget_tuple`` walk (O(N) serial round
        trips) with two bulk queries: one partition-scoped query for all
        checkpoint documents of the ``(thread_id, checkpoint_ns)`` partition and
        one cross-partition query for the on-path ancestors' writes. The parent
        chain is then walked in memory, preserving the base return contract
        exactly.

        Args:
            config: Configuration identifying the target checkpoint.
            channels: Channel names to walk for. Empty -> empty mapping.

        Returns:
            Per-channel ``DeltaChannelHistory`` for every name in ``channels``.
        """
        if not channels:
            return {}

        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        _validate_key_part(thread_id, "thread_id")
        _validate_key_part(checkpoint_ns, "checkpoint_ns")

        partition_key = _make_checkpoint_key(thread_id, checkpoint_ns, "")
        checkpoint_docs = await self._query_items(
            "SELECT * FROM c WHERE c.partition_key=@partition_key",
            [{"name": "@partition_key", "value": partition_key}],
            partition_key,
        )
        docs_by_checkpoint = {
            _extract_checkpoint_id(doc): doc
            for doc in checkpoint_docs
            if doc and "checkpoint" in doc
        }

        target_checkpoint_id = _resolve_target_checkpoint_id(config, docs_by_checkpoint)
        if target_checkpoint_id is None:
            return _reconstruct_delta_channel_history(
                self.cosmos_serde, channels, [], {}
            )

        ancestors = _order_on_path_ancestors(docs_by_checkpoint, target_checkpoint_id)
        if not ancestors:
            return _reconstruct_delta_channel_history(
                self.cosmos_serde, channels, [], {}
            )

        writes_query, writes_parameters = _build_ancestor_writes_query(
            thread_id, checkpoint_ns, ancestors
        )
        write_docs = await self._query_items(
            writes_query,
            writes_parameters,
        )
        writes_by_checkpoint = _group_pending_writes(self.cosmos_serde, write_docs)

        return _reconstruct_delta_channel_history(
            self.cosmos_serde, channels, ancestors, writes_by_checkpoint
        )

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save a checkpoint to CosmosDB asynchronously.

        Args:
            config: Configuration for the checkpoint.
            checkpoint: The checkpoint to store.
            metadata: Additional metadata for the checkpoint.
            new_versions: New channel versions as of this write.

        Returns:
            Updated configuration after storing the checkpoint.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"]["checkpoint_ns"]
        _validate_key_part(thread_id, "thread_id")
        _validate_key_part(checkpoint_ns, "checkpoint_ns")
        checkpoint_id = checkpoint["id"]
        _validate_key_part(checkpoint_id, "checkpoint_id")
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")

        key = _make_checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
        partition_key = _make_checkpoint_key(thread_id, checkpoint_ns, "")

        type_, serialized_checkpoint = self.cosmos_serde.dumps_typed(checkpoint)
        serialized_metadata = self.cosmos_serde.dumps_typed(metadata)

        data = {
            "partition_key": partition_key,
            "id": key,
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "checkpoint": serialized_checkpoint,
            "type": type_,
            "metadata": serialized_metadata,
            "parent_checkpoint_id": parent_checkpoint_id
            if parent_checkpoint_id
            else "",
        }

        await self.container.upsert_item(data)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes linked to a checkpoint asynchronously.

        Args:
            config: Configuration of the related checkpoint.
            writes: List of writes to store.
            task_id: Identifier for the task creating the writes.
            task_path: Path of the task creating the writes.
        """
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"]["checkpoint_ns"]
        _validate_key_part(thread_id, "thread_id")
        _validate_key_part(checkpoint_ns, "checkpoint_ns")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        _validate_key_part(checkpoint_id, "checkpoint_id")
        _validate_key_part(task_id, "task_id")

        is_upsert = all(w[0] in WRITES_IDX_MAP for w in writes)

        for idx, (channel, value) in enumerate(writes):
            write_idx = WRITES_IDX_MAP.get(channel, idx)
            key = _make_checkpoint_writes_key(
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                task_id,
                write_idx,
            )
            partition_key = _make_checkpoint_writes_key(
                thread_id, checkpoint_ns, checkpoint_id, "", None
            )

            type_, serialized_value = self.cosmos_serde.dumps_typed(value)

            data = {
                "partition_key": partition_key,
                "id": key,
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
                "task_id": task_id,
                "idx": write_idx,
                "channel": channel,
                "type": type_,
                "value": serialized_value,
            }

            if is_upsert:
                await self.container.upsert_item(data)
            else:
                try:
                    await self.container.create_item(data)
                except CosmosHttpResponseError as e:
                    if e.status_code != 409:
                        logger.error(
                            "Unexpected error (%s): %s",
                            e.status_code,
                            e.message,
                        )
                        raise

    # ------------------------------------------------------------------ #
    # Sync bridge methods (delegate to async via run_coroutine_threadsafe) #
    # ------------------------------------------------------------------ #

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Fetch a checkpoint tuple synchronously.

        Note:
            Synchronous calls are only supported from a background thread.
            From the main async thread use ``aget_tuple``.

        Args:
            config: Configuration specifying which checkpoint to retrieve.

        Returns:
            The requested checkpoint tuple, or None if not found.
        """
        if self._loop is None:
            raise RuntimeError(
                "No event loop was captured. CosmosDBSaver must be "
                "created within an async context (e.g., via "
                "from_conn_info) to use sync bridge methods."
            )
        try:
            if asyncio.get_running_loop() is self._loop:
                raise asyncio.InvalidStateError(
                    "Synchronous calls to CosmosDBSaver are only allowed from a "
                    "different thread. From the main thread, use the async "
                    "interface. For example, use "
                    "`await checkpointer.aget_tuple(...)` or "
                    "`await graph.ainvoke(...)`."
                )
        except RuntimeError:
            pass
        return asyncio.run_coroutine_threadsafe(
            self.aget_tuple(config), self._loop
        ).result()

    def get_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        """Fetch per-channel delta history synchronously.

        Note:
            Synchronous calls are only supported from a background thread.
            From the main async thread use ``aget_delta_channel_history``.

        Args:
            config: Configuration identifying the target checkpoint.
            channels: Channel names to walk for.

        Returns:
            Per-channel ``DeltaChannelHistory`` for every name in ``channels``.
        """
        if self._loop is None:
            raise RuntimeError(
                "No event loop was captured. CosmosDBSaver must be "
                "created within an async context (e.g., via "
                "from_conn_info) to use sync bridge methods."
            )
        try:
            if asyncio.get_running_loop() is self._loop:
                raise asyncio.InvalidStateError(
                    "Synchronous calls to CosmosDBSaver are only allowed from a "
                    "different thread. From the main thread, use the async "
                    "interface. For example, use "
                    "`await checkpointer.aget_delta_channel_history(...)`."
                )
        except RuntimeError:
            pass
        return asyncio.run_coroutine_threadsafe(
            self.aget_delta_channel_history(config=config, channels=channels),
            self._loop,
        ).result()

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints synchronously.

        Note:
            Synchronous calls are only supported from a background thread.
            From the main async thread use ``alist``.

        Args:
            config: Base configuration for filtering checkpoints.
            filter: Additional filtering criteria.
            before: List checkpoints created before this configuration.
            limit: Maximum number of checkpoints to return.

        Yields:
            Matching checkpoint tuples.
        """
        if self._loop is None:
            raise RuntimeError(
                "No event loop was captured. CosmosDBSaver must be "
                "created within an async context (e.g., via "
                "from_conn_info) to use sync bridge methods."
            )
        try:
            if asyncio.get_running_loop() is self._loop:
                raise asyncio.InvalidStateError(
                    "Synchronous calls to CosmosDBSaver are only allowed from a "
                    "different thread. From the main thread, use the async "
                    "interface. For example, use `checkpointer.alist(...)` or "
                    "`await graph.ainvoke(...)`."
                )
        except RuntimeError:
            pass
        aiter_ = self.alist(config, filter=filter, before=before, limit=limit)
        while True:
            try:
                yield asyncio.run_coroutine_threadsafe(
                    anext(aiter_),  # type: ignore[arg-type]
                    self._loop,
                ).result()
            except StopAsyncIteration:
                break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save a checkpoint synchronously.

        Note:
            Synchronous calls are only supported from a background thread.
            From the main async thread use ``aput``.

        Args:
            config: Configuration for the checkpoint.
            checkpoint: The checkpoint to store.
            metadata: Additional metadata for the checkpoint.
            new_versions: New channel versions as of this write.

        Returns:
            Updated configuration after storing the checkpoint.
        """
        if self._loop is None:
            raise RuntimeError(
                "No event loop was captured. CosmosDBSaver must be "
                "created within an async context (e.g., via "
                "from_conn_info) to use sync bridge methods."
            )
        try:
            if asyncio.get_running_loop() is self._loop:
                raise asyncio.InvalidStateError(
                    "Synchronous calls to CosmosDBSaver are only "
                    "allowed from a different thread. Use ``aput``."
                )
        except RuntimeError:
            pass
        return asyncio.run_coroutine_threadsafe(
            self.aput(config, checkpoint, metadata, new_versions), self._loop
        ).result()

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store intermediate writes synchronously.

        Note:
            Synchronous calls are only supported from a background thread.
            From the main async thread use ``aput_writes``.

        Args:
            config: Configuration of the related checkpoint.
            writes: List of writes to store.
            task_id: Identifier for the task creating the writes.
            task_path: Path of the task creating the writes.
        """
        if self._loop is None:
            raise RuntimeError(
                "No event loop was captured. CosmosDBSaver must be "
                "created within an async context (e.g., via "
                "from_conn_info) to use sync bridge methods."
            )
        try:
            if asyncio.get_running_loop() is self._loop:
                raise asyncio.InvalidStateError(
                    "Synchronous calls to CosmosDBSaver are only "
                    "allowed from a different thread. "
                    "Use ``aput_writes``."
                )
        except RuntimeError:
            pass
        return asyncio.run_coroutine_threadsafe(
            self.aput_writes(config, writes, task_id, task_path), self._loop
        ).result()

    # ------------------------------------------------------------------ #
    # Internal helpers                                                      #
    # ------------------------------------------------------------------ #

    async def _query_items(
        self,
        query: str,
        parameters: list[dict[str, Any]],
        partition_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a CosmosDB query and return all results as a list."""
        kwargs: dict[str, Any] = {
            "query": query,
            "parameters": parameters,
        }
        if partition_key is not None:
            kwargs["partition_key"] = partition_key
        results: list[dict[str, Any]] = []
        async for item in self.container.query_items(**kwargs):
            results.append(item)
        return results

    async def _load_pending_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, Any]]:
        """Load pending writes for a checkpoint asynchronously."""
        partition_key = _make_checkpoint_writes_key(
            thread_id, checkpoint_ns, checkpoint_id, "", None
        )
        query = "SELECT * FROM c WHERE c.partition_key=@partition_key"
        parameters = [{"name": "@partition_key", "value": partition_key}]
        writes = await self._query_items(query, parameters, partition_key)

        return _load_sorted_writes(self.cosmos_serde, writes)

    async def _get_checkpoint_key(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str | None,
    ) -> str | None:
        """Get the checkpoint key, finding the latest if no ID given."""
        if checkpoint_id:
            return _make_checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)

        partition_key = _make_checkpoint_key(thread_id, checkpoint_ns, "")
        (stored_query, stored_params), (legacy_query, legacy_params) = (
            _latest_checkpoint_queries(partition_key)
        )
        stored_items = await self._query_items(
            stored_query, stored_params, partition_key
        )
        legacy_items = await self._query_items(
            legacy_query, legacy_params, partition_key
        )
        return _pick_latest_checkpoint_key(stored_items, legacy_items)


__all__ = ["CosmosDBSaver"]
