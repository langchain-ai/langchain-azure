"""Shared helpers for delta-channel-history parity unit tests.

Provides an in-memory fake CosmosDB container (sync and async variants) plus
utilities for seeding synthetic parent chains, so the Cosmos saver overrides of
``get_delta_channel_history`` / ``aget_delta_channel_history`` can be compared
against the ``BaseCheckpointSaver`` default implementation.
"""

from __future__ import annotations

import re
from typing import Any

from langgraph.checkpoint.base import Checkpoint
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from langchain_azure_cosmosdb._langgraph_checkpoint_store import _CosmosSerializer

# Channel seeded at the chain root -> its history should carry a ``seed``.
DELTA_A = "delta_a"
# Channel never seeded -> the walk reaches the root, so ``seed`` is omitted.
DELTA_B = "delta_b"
CHANNELS = [DELTA_A, DELTA_B]

# Ancestor-chain depths exercised by the parity tests.
DEPTHS = [1, 10, 30, 60, 100]


def make_serde() -> _CosmosSerializer:
    """Return the same serializer the savers use by default."""
    return _CosmosSerializer(JsonPlusSerializer())


def make_checkpoint(checkpoint_id: str, channel_values: dict[str, Any]) -> Checkpoint:
    """Build a minimal valid ``Checkpoint`` with the given channel values."""
    return Checkpoint(
        v=1,
        id=checkpoint_id,
        ts="2024-01-01T00:00:00.000000+00:00",
        channel_values=channel_values,
        channel_versions={},
        versions_seen={},
        updated_channels=None,
    )


def run_query(
    store: dict[str, dict[str, Any]],
    query: str,
    parameters: list[dict[str, Any]] | None,
    partition_key: str | None,
) -> list[dict[str, Any]]:
    """Emulate ``container.query_items`` against an in-memory doc store.

    Recognizes the specific query shapes issued by the savers:

    * ``STARTSWITH(c.partition_key, @prefix)`` -> cross-partition writes scan.
    * ``c.partition_key IN (...)`` -> selected writes partitions.
    * ``... AND c.id=@checkpoint_key`` -> single checkpoint lookup.
    * ``SELECT TOP 1 ... ORDER BY c.id DESC`` -> latest legacy checkpoint id.
    * ``... IS_STRING(c.checkpoint_id) ... ORDER BY c.checkpoint_id DESC`` ->
      checkpoints that store the raw ``checkpoint_id`` field.
    * ``... NOT IS_STRING(c.checkpoint_id) ...`` -> legacy checkpoints.
    * ``c.checkpoint_id < @before_id`` / ``c.id < @before_key`` -> ``before``.
    * ``SELECT TOP n`` -> row cap.
    * Explicit projections (no ``*``) return only the selected fields.
    * ``c.partition_key=@partition_key`` -> partition scan.
    """
    params = {p["name"]: p["value"] for p in (parameters or [])}

    if "STARTSWITH" in query:
        prefix = params["@prefix"]
        return [
            doc
            for doc in store.values()
            if doc.get("partition_key", "").startswith(prefix)
        ]

    if "c.partition_key IN" in query:
        partition_keys = {
            value for name, value in params.items() if name.startswith("@partition_key")
        }
        return [
            doc for doc in store.values() if doc.get("partition_key") in partition_keys
        ]

    pk = params.get("@partition_key")
    results = [doc for doc in store.values() if doc.get("partition_key") == pk]

    if "@checkpoint_key" in params:
        results = [doc for doc in results if doc.get("id") == params["@checkpoint_key"]]

    # Split checkpoint queries: documents storing the raw checkpoint_id versus
    # legacy documents without it.
    if "NOT IS_STRING(c.checkpoint_id)" in query:
        results = [
            doc for doc in results if not isinstance(doc.get("checkpoint_id"), str)
        ]
    elif "IS_STRING(c.checkpoint_id)" in query:
        results = [doc for doc in results if isinstance(doc.get("checkpoint_id"), str)]

    if "@before_id" in params:
        results = [
            doc for doc in results if doc["checkpoint_id"] < params["@before_id"]
        ]
    if "@before_key" in params:
        results = [doc for doc in results if doc["id"] < params["@before_key"]]

    if "ORDER BY c.checkpoint_id DESC" in query:
        results = sorted(results, key=lambda doc: doc["checkpoint_id"], reverse=True)
    elif "ORDER BY c.id DESC" in query:
        results = sorted(results, key=lambda doc: doc["id"], reverse=True)

    top_match = re.search(r"SELECT TOP (\d+) ", query)
    if top_match:
        results = results[: int(top_match.group(1))]

    projection = query.split(" FROM ", 1)[0]
    if "*" not in projection:
        fields = [
            f.split()[-1].removeprefix("c.")
            for f in projection.split("SELECT", 1)[1].split(",")
            if f.strip()
        ]
        return [{f: doc[f] for f in fields if f in doc} for doc in results]

    return results


class FakeSyncContainer:
    """In-memory synchronous stand-in for a CosmosDB container proxy."""

    def __init__(self) -> None:
        self.store: dict[str, dict[str, Any]] = {}
        self.queries: list[dict[str, Any]] = []

    def upsert_item(self, data: dict[str, Any]) -> dict[str, Any]:
        self.store[data["id"]] = dict(data)
        return data

    def create_item(self, data: dict[str, Any]) -> dict[str, Any]:
        self.store[data["id"]] = dict(data)
        return data

    def query_items(
        self,
        *,
        query: str,
        parameters: list[dict[str, Any]] | None = None,
        partition_key: str | None = None,
        enable_cross_partition_query: bool | None = None,
    ) -> list[dict[str, Any]]:
        self.queries.append(
            {
                "query": query,
                "parameters": parameters,
                "partition_key": partition_key,
                "enable_cross_partition_query": enable_cross_partition_query,
            }
        )
        return run_query(self.store, query, parameters, partition_key)


class _AsyncResults:
    """Async-iterable wrapper over a list of query results."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = items

    def __aiter__(self) -> "_AsyncResults":
        self._iter = iter(self._items)
        return self

    async def __anext__(self) -> dict[str, Any]:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration from None


class FakeAsyncContainer:
    """In-memory asynchronous stand-in for a CosmosDB container proxy."""

    def __init__(self) -> None:
        self.store: dict[str, dict[str, Any]] = {}
        self.queries: list[dict[str, Any]] = []

    async def upsert_item(self, data: dict[str, Any]) -> dict[str, Any]:
        self.store[data["id"]] = dict(data)
        return data

    async def create_item(self, data: dict[str, Any]) -> dict[str, Any]:
        self.store[data["id"]] = dict(data)
        return data

    def query_items(
        self,
        *,
        query: str,
        parameters: list[dict[str, Any]] | None = None,
        partition_key: str | None = None,
    ) -> _AsyncResults:
        self.queries.append(
            {
                "query": query,
                "parameters": parameters,
                "partition_key": partition_key,
            }
        )
        return _AsyncResults(run_query(self.store, query, parameters, partition_key))
