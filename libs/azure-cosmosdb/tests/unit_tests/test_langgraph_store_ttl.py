"""Unit tests for TTL handling in the LangGraph Cosmos DB stores."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from azure.cosmos.exceptions import CosmosResourceNotFoundError

from langchain_azure_cosmosdb import CosmosDBStore
from langchain_azure_cosmosdb.aio import AsyncCosmosDBStore

TTL_CONFIG: Any = {"default_ttl": 5}


def _sync_store() -> tuple[CosmosDBStore, MagicMock]:
    container = MagicMock()
    container.read_item.side_effect = CosmosResourceNotFoundError()
    store = CosmosDBStore(MagicMock(), ttl=TTL_CONFIG)
    store._container = container
    return store, container


def _async_store() -> tuple[AsyncCosmosDBStore, MagicMock]:
    container = MagicMock()
    container.read_item = AsyncMock(side_effect=CosmosResourceNotFoundError())
    container.upsert_item = AsyncMock()
    store = AsyncCosmosDBStore(MagicMock(), ttl=TTL_CONFIG)
    store._container = container
    return store, container


def test_put_ttl_none_has_no_expiry() -> None:
    store, container = _sync_store()
    store.put(("a",), "k", {"v": 1}, ttl=None)
    doc = container.upsert_item.call_args.kwargs["body"]
    assert "ttl" not in doc
    assert "ttl_minutes" not in doc


def test_put_without_ttl_uses_default() -> None:
    store, container = _sync_store()
    store.put(("a",), "k", {"v": 1})
    doc = container.upsert_item.call_args.kwargs["body"]
    assert doc["ttl"] == 300
    assert doc["ttl_minutes"] == 5.0


def test_put_explicit_ttl_overrides_default() -> None:
    store, container = _sync_store()
    store.put(("a",), "k", {"v": 1}, ttl=2)
    doc = container.upsert_item.call_args.kwargs["body"]
    assert doc["ttl"] == 120
    assert doc["ttl_minutes"] == 2.0


async def test_aput_ttl_none_has_no_expiry() -> None:
    store, container = _async_store()
    await store.aput(("a",), "k", {"v": 1}, ttl=None)
    doc = container.upsert_item.call_args.kwargs["body"]
    assert "ttl" not in doc
    assert "ttl_minutes" not in doc


async def test_aput_without_ttl_uses_default() -> None:
    store, container = _async_store()
    await store.aput(("a",), "k", {"v": 1})
    doc = container.upsert_item.call_args.kwargs["body"]
    assert doc["ttl"] == 300
    assert doc["ttl_minutes"] == 5.0


async def test_aput_explicit_ttl_overrides_default() -> None:
    store, container = _async_store()
    await store.aput(("a",), "k", {"v": 1}, ttl=2)
    doc = container.upsert_item.call_args.kwargs["body"]
    assert doc["ttl"] == 120
    assert doc["ttl_minutes"] == 2.0
