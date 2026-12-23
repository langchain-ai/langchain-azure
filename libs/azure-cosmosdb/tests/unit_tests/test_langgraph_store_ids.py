from typing import Any

import pytest
from azure.cosmos._base import _validate_resource
from langgraph.store.base import PutOp

from langchain_azure_cosmosdb._langgraph_store import CosmosDBStore
from langchain_azure_cosmosdb.aio._langgraph_store import AsyncCosmosDBStore


def _make_sync_store() -> CosmosDBStore:
    store = CosmosDBStore.__new__(CosmosDBStore)
    store.index_config = None
    store._deserializer = None
    store._ttl_config = None
    return store


class TestCosmosDBStoreDocIds:
    def test_safe_id_unchanged_for_backward_compatibility(self) -> None:
        store = _make_sync_store()
        doc_id = store._make_doc_id(("agent-1", "filesystem"), "notes.md")
        assert doc_id == "agent-1|filesystem:notes.md"
        _validate_resource({"id": doc_id})

    @pytest.mark.parametrize(
        "namespace,key",
        [
            (("agent-1", "filesystem"), "/memories/notes.md"),
            (("agent-1", "dir/sub"), "notes.md"),
            (("agent-1", "filesystem"), "path\\to\\file.txt"),
            (("agent-1", "filesystem"), "query?a=1&b=2"),
            (("agent-1", "filesystem"), "doc#section-1"),
            (("agent-1", "ns?1#2"), "a/b\\c\td\ne\rf"),
            (("agent-1", "filesystem"), "trailing space "),
        ],
    )
    def test_illegal_chars_encoded_and_pass_sdk_validation(
        self, namespace: tuple[str, ...], key: str
    ) -> None:
        store = _make_sync_store()
        doc_id = store._make_doc_id(namespace, key)
        assert doc_id.startswith("b64~")
        assert ":" not in doc_id
        _validate_resource({"id": doc_id})

    def test_encoded_id_deterministic_and_distinct(self) -> None:
        store = _make_sync_store()
        id1 = store._make_doc_id(("agent-1", "fs"), "/a/b")
        id2 = store._make_doc_id(("agent-1", "fs"), "/a/b")
        id3 = store._make_doc_id(("agent-1", "fs"), "/a/c")
        assert id1 == id2
        assert id1 != id3

    def test_async_store_uses_same_safe_doc_id(self) -> None:
        sync_store = _make_sync_store()
        async_store = AsyncCosmosDBStore.__new__(AsyncCosmosDBStore)
        async_store._task = None
        ns = ("agent-1", "filesystem")
        key = "/memories/notes.md"
        assert async_store._make_doc_id(ns, key) == sync_store._make_doc_id(ns, key)

    def test_prepare_put_document_uses_safe_id_and_preserves_raw_key_and_prefix(
        self,
    ) -> None:
        store = _make_sync_store()
        op = PutOp(
            namespace=("agent-1", "filesystem"),
            key="/memories/notes.md",
            value={"content": ["hello"]},
        )
        doc: dict[str, Any] = store._prepare_put_document(op)
        _validate_resource(doc)
        assert doc["prefix"] == "agent-1|filesystem"
        assert doc["key"] == "/memories/notes.md"

    def test_oversized_encoded_id_falls_back_to_bounded_sha256(self) -> None:
        sync_store = _make_sync_store()
        async_store = AsyncCosmosDBStore.__new__(AsyncCosmosDBStore)
        async_store._task = None

        ns = ("n",)
        key = ("/" + "a" * 63) * 12  # 770-byte raw ID -> 1,032-byte base64 ID
        doc_id = sync_store._make_doc_id(ns, key)
        assert doc_id.startswith("sha256~")
        assert len(doc_id.encode("utf-8")) <= 1023
        assert ":" not in doc_id
        _validate_resource({"id": doc_id})
        assert async_store._make_doc_id(ns, key) == doc_id

        # Deterministic and distinct from a slightly different oversized key
        other_id = sync_store._make_doc_id(ns, key[:-1] + "b")
        assert doc_id == sync_store._make_doc_id(ns, key)
        assert doc_id != other_id

    def test_oversized_safe_raw_id_also_bounded(self) -> None:
        store = _make_sync_store()
        doc_id = store._make_doc_id(("n",), "a" * 1100)
        assert doc_id.startswith("sha256~")
        assert len(doc_id.encode("utf-8")) <= 1023
        _validate_resource({"id": doc_id})
