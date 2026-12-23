from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig

from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
    _make_checkpoint_key,
    _make_checkpoint_writes_key,
    _parse_checkpoint_key,
    _parse_checkpoint_writes_key,
)


class TestMakeCheckpointKey:
    def test_basic_key(self) -> None:
        key = _make_checkpoint_key("thread1", "ns1", "cp1")
        assert key == "checkpoint$thread1$ns1$cp1"

    def test_empty_namespace(self) -> None:
        key = _make_checkpoint_key("thread1", "", "cp1")
        assert key == "checkpoint$thread1$$cp1"

    def test_empty_checkpoint_id(self) -> None:
        key = _make_checkpoint_key("thread1", "ns1", "")
        assert key == "checkpoint$thread1$ns1$"


class TestMakeCheckpointWritesKey:
    def test_with_idx(self) -> None:
        key = _make_checkpoint_writes_key("thread1", "ns1", "cp1", "task1", 0)
        assert key == "writes$thread1$ns1$cp1$task1$0"

    def test_without_idx(self) -> None:
        key = _make_checkpoint_writes_key("thread1", "ns1", "cp1", "task1", None)
        assert key == "writes$thread1$ns1$cp1$task1"


class TestParseCheckpointKey:
    def test_valid_key(self) -> None:
        result = _parse_checkpoint_key("checkpoint$thread1$ns1$cp1")
        assert result == {
            "thread_id": "thread1",
            "checkpoint_ns": "ns1",
            "checkpoint_id": "cp1",
        }

    def test_invalid_format(self) -> None:
        with pytest.raises(ValueError, match="Invalid checkpoint key format"):
            _parse_checkpoint_key("bad$key")

    def test_wrong_namespace(self) -> None:
        with pytest.raises(
            ValueError, match="Expected checkpoint key to start with 'checkpoint'"
        ):
            _parse_checkpoint_key("writes$thread1$ns1$cp1")


class TestParseCheckpointWritesKey:
    def test_valid_key(self) -> None:
        result = _parse_checkpoint_writes_key("writes$thread1$ns1$cp1$task1$0")
        assert result == {
            "thread_id": "thread1",
            "checkpoint_ns": "ns1",
            "checkpoint_id": "cp1",
            "task_id": "task1",
            "idx": "0",
        }

    def test_invalid_format(self) -> None:
        with pytest.raises(ValueError, match="Invalid writes key format"):
            _parse_checkpoint_writes_key("bad$key")

    def test_wrong_namespace(self) -> None:
        with pytest.raises(
            ValueError, match="Expected writes key to start with 'writes'"
        ):
            _parse_checkpoint_writes_key("checkpoint$thread1$ns1$cp1$task1$0")


# ---------------------------------------------------------------------------
# Checkpoint optimistic concurrency
# ---------------------------------------------------------------------------


class TestCheckpointPut:
    def _make_saver(self) -> Any:
        from unittest.mock import MagicMock

        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )

        saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        saver.serde = JsonPlusSerializer()
        saver.cosmos_serde = _CosmosSerializer(saver.serde)
        saver.client = MagicMock()
        saver.container = MagicMock()
        return saver

    def test_put_does_not_read_before_upsert(self) -> None:
        saver = self._make_saver()
        config = {
            "configurable": {
                "thread_id": "t1",
                "checkpoint_ns": "ns",
                "checkpoint_id": None,
            }
        }
        saver.put(config, {"id": "cp1"}, {"step": 1}, {})
        saver.container.read_item.assert_not_called()
        saver.container.upsert_item.assert_called_once()
        # No optimistic-concurrency kwargs leak into the upsert call.
        upsert_args, upsert_kwargs = saver.container.upsert_item.call_args
        assert "etag" not in upsert_kwargs
        assert "match_condition" not in upsert_kwargs

    def test_put_returns_checkpoint_id(self) -> None:
        saver = self._make_saver()
        config = {
            "configurable": {
                "thread_id": "t1",
                "checkpoint_ns": "",
                "checkpoint_id": None,
            }
        }
        result = saver.put(config, {"id": "cp-new"}, {"step": 0}, {})
        assert result["configurable"]["checkpoint_id"] == "cp-new"


class TestSyncCheckpointContextManager:
    def _make_saver(self) -> Any:
        from unittest.mock import MagicMock

        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )

        saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        saver.serde = JsonPlusSerializer()
        saver.cosmos_serde = _CosmosSerializer(saver.serde)
        saver.client = MagicMock()
        saver.container = MagicMock()
        return saver

    def test_close(self) -> None:
        saver = self._make_saver()
        saver.close()
        saver.client.close.assert_called_once()

    def test_context_manager(self) -> None:
        saver = self._make_saver()
        with saver as s:
            assert s is saver
        saver.client.close.assert_called_once()


class TestCheckpointQueryOptimization:
    def _make_saver(self) -> Any:
        from unittest.mock import MagicMock

        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )

        saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        saver.serde = JsonPlusSerializer()
        saver.cosmos_serde = _CosmosSerializer(saver.serde)
        saver.client = MagicMock()
        saver.container = MagicMock()
        return saver

    def test_get_checkpoint_key_selects_latest_by_raw_checkpoint_id(self) -> None:
        saver = self._make_saver()

        def _query_items(*, query: str, **kwargs: Any) -> Any:
            # The latest checkpoint is resolved server-side with SELECT TOP 1:
            # one query over documents storing the raw checkpoint_id and one
            # over legacy documents ordered by c.id.
            assert "SELECT TOP 1" in query
            if "NOT IS_STRING(c.checkpoint_id)" in query:
                assert "ORDER BY c.id DESC" in query
                return iter([{"id": "checkpoint$t1$$cp2"}])
            assert "ORDER BY c.checkpoint_id DESC" in query
            return iter([])

        saver.container.query_items.side_effect = _query_items
        key = saver._get_checkpoint_key(saver.container, "t1", "", None)
        assert key == "checkpoint$t1$$cp2"
        assert saver.container.query_items.call_count == 2

    def test_get_checkpoint_key_no_cross_partition(self) -> None:
        saver = self._make_saver()
        saver.container.query_items.return_value = iter([])
        saver._get_checkpoint_key(saver.container, "t1", "", None)
        call_kwargs = saver.container.query_items.call_args[1]
        assert "enable_cross_partition_query" not in call_kwargs

    def test_get_checkpoint_key_passes_partition_key(self) -> None:
        saver = self._make_saver()
        saver.container.query_items.return_value = iter([])
        saver._get_checkpoint_key(saver.container, "t1", "ns1", None)
        call_kwargs = saver.container.query_items.call_args[1]
        assert call_kwargs["partition_key"] == "checkpoint$t1$ns1$"

    def test_get_tuple_passes_partition_key(self) -> None:
        saver = self._make_saver()
        saver.container.query_items.return_value = iter([])
        config: dict = {
            "configurable": {
                "thread_id": "t1",
                "checkpoint_ns": "",
            }
        }
        saver.get_tuple(config)
        # _get_checkpoint_key is the first query call
        call_kwargs = saver.container.query_items.call_args[1]
        assert "partition_key" in call_kwargs

    def test_list_passes_partition_key(self) -> None:
        saver = self._make_saver()
        saver.container.query_items.return_value = iter([])
        config: dict = {
            "configurable": {
                "thread_id": "t1",
                "checkpoint_ns": "",
            }
        }
        list(saver.list(config))
        call_kwargs = saver.container.query_items.call_args[1]
        assert call_kwargs["partition_key"] == "checkpoint$t1$$"

    def test_get_checkpoint_key_known_id_skips_query(self) -> None:
        saver = self._make_saver()
        key = saver._get_checkpoint_key(saver.container, "t1", "", "cp-known")
        assert key == "checkpoint$t1$$cp-known"
        saver.container.query_items.assert_not_called()

    def test_list_queries_single_partition(self) -> None:
        saver = self._make_saver()
        saver.container.query_items.return_value = iter([])
        config: dict = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
        list(saver.list(config))
        call_kwargs = saver.container.query_items.call_args[1]
        assert call_kwargs["partition_key"] == "checkpoint$t1$$"
        assert "enable_cross_partition_query" not in call_kwargs

    def test_list_negative_limit_raises(self) -> None:
        saver = self._make_saver()
        config: dict = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
        with pytest.raises(ValueError, match="positive"):
            list(saver.list(config, limit=-1))

    def test_list_zero_limit_raises(self) -> None:
        saver = self._make_saver()
        config: dict = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
        with pytest.raises(ValueError, match="positive"):
            list(saver.list(config, limit=0))

    def test_load_pending_writes_sorts_by_idx(self) -> None:
        """Pending writes must be sorted by numeric idx in Python."""
        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            _make_checkpoint_writes_key,
        )

        saver = self._make_saver()
        serde = saver.cosmos_serde

        # Create writes with idx 0, 1, 2 but return in arbitrary order
        def _make_write(idx: int) -> dict:
            key = _make_checkpoint_writes_key("t1", "", "cp-001", "task1", idx)
            pk = _make_checkpoint_writes_key("t1", "", "cp-001", "", None)
            type_, value = serde.dumps_typed(f"val-{idx}")
            return {
                "id": key,
                "partition_key": pk,
                "thread_id": "t1",
                "channel": f"ch{idx}",
                "type": type_,
                "value": value,
            }

        # Return out of numeric order (2, 0, 1)
        saver.container.query_items.return_value = iter(
            [_make_write(2), _make_write(0), _make_write(1)]
        )
        result = saver._load_pending_writes("t1", "", "cp-001")
        channels = [r[1] for r in result]
        assert channels == ["ch0", "ch1", "ch2"]


# ---------------------------------------------------------------------------
# cosmos_client_kwargs propagation
# ---------------------------------------------------------------------------


def test_cosmos_client_kwargs_forwarded() -> None:
    """CosmosDBSaverSync forwards cosmos_client_kwargs to CosmosClient."""
    from unittest.mock import MagicMock, patch

    with patch(
        "langchain_azure_cosmosdb._langgraph_checkpoint_store.CosmosClient",
    ) as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        mock_db = MagicMock()
        mock_client.create_database_if_not_exists.return_value = mock_db
        mock_db.create_container_if_not_exists.return_value = MagicMock()

        from langchain_azure_cosmosdb import CosmosDBSaverSync

        CosmosDBSaverSync(
            database_name="db",
            container_name="ctr",
            endpoint="https://fake.documents.azure.com:443/",
            key="fakekey",
            cosmos_client_kwargs={"retry_total": 5},
        )
        _, kwargs = mock_cls.call_args
        assert kwargs.get("retry_total") == 5


class TestCosmosSafeCheckpointKeys:
    @pytest.mark.parametrize(
        "thread_id,checkpoint_ns,checkpoint_id",
        [
            ("user/123", "", "cp1"),
            ("user\\123", "ns/sub", "cp1"),
            ("user?a=1", "ns#frag", "cp1"),
            ("user\t1", "ns\n2", "cp\r3"),
            ("user ", "ns ", "cp1 "),
            ("b64~literal", "b64~ns", "cp1"),
            ("user/123", "a/b?c#d\\e", "1ef663ba-28fe-6528-8002-5a559208592c"),
        ],
    )
    def test_checkpoint_key_safe_and_roundtrips(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> None:
        from azure.cosmos._base import _validate_resource

        key = _make_checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
        _validate_resource({"id": key})
        assert _parse_checkpoint_key(key) == {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
        }

    @pytest.mark.parametrize(
        "thread_id,checkpoint_ns,checkpoint_id,task_id,idx",
        [
            ("user/123", "", "cp1", "task/1", 0),
            ("user?q=1", "ns#1", "cp\\1", "task?2", 3),
            ("b64~t", "ns ", "cp1", "task ", 1),
        ],
    )
    def test_writes_key_safe_and_roundtrips(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        idx: int,
    ) -> None:
        from azure.cosmos._base import _validate_resource

        key = _make_checkpoint_writes_key(
            thread_id, checkpoint_ns, checkpoint_id, task_id, idx
        )
        _validate_resource({"id": key})
        assert _parse_checkpoint_writes_key(key) == {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "task_id": task_id,
            "idx": str(idx),
        }

    def test_checkpoint_id_ordering_preserved_with_encoded_thread_id(self) -> None:
        ids = [
            "1ef663ba-28fe-6528-8000-5a559208592c",
            "1ef663ba-28fe-6528-8001-5a559208592c",
            "1ef663ba-28fe-6528-8002-5a559208592c",
            "1ef663ba-28fe-6528-8009-5a559208592c",
            "1ef663ba-28fe-6528-800a-5a559208592c",
        ]
        keys = [_make_checkpoint_key("user/123", "sub/ns", cid) for cid in ids]
        assert keys == sorted(keys)

    def test_put_with_illegal_thread_id_passes_sdk_validation(self) -> None:
        from unittest.mock import MagicMock

        from azure.cosmos._base import _validate_resource
        from langchain_core.runnables import RunnableConfig
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )

        saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        saver.serde = JsonPlusSerializer()
        saver.cosmos_serde = _CosmosSerializer(saver.serde)
        saver.client = MagicMock()
        saver.container = MagicMock()

        config: RunnableConfig = {
            "configurable": {
                "thread_id": "user/123?role=admin#1",
                "checkpoint_ns": "sub\\ns",
                "checkpoint_id": None,
            }
        }
        saver.put(config, {"id": "cp-1"}, {"step": 1}, {})
        upserted_doc = saver.container.upsert_item.call_args[0][0]
        _validate_resource(upserted_doc)
        assert _parse_checkpoint_key(upserted_doc["id"]) == {
            "thread_id": "user/123?role=admin#1",
            "checkpoint_ns": "sub\\ns",
            "checkpoint_id": "cp-1",
        }

    def test_encoded_thread_does_not_collide_with_legacy_b64_literal_thread(
        self,
    ) -> None:
        encoded_key = _make_checkpoint_key("user/123", "", "cp1")
        encoded_pk = _make_checkpoint_key("user/123", "", "")
        literal_key = _make_checkpoint_key("b64~dXNlci8xMjM=", "", "cp1")
        literal_pk = _make_checkpoint_key("b64~dXNlci8xMjM=", "", "")

        assert literal_key == "checkpoint$b64~dXNlci8xMjM=$$cp1"
        assert literal_pk == "checkpoint$b64~dXNlci8xMjM=$$"
        assert encoded_key.startswith("checkpoint_v2$")
        assert encoded_pk.startswith("checkpoint_v2$")
        assert encoded_key != literal_key
        assert encoded_pk != literal_pk
        assert _parse_checkpoint_key(encoded_key)["thread_id"] == "user/123"
        assert _parse_checkpoint_key(literal_key)["thread_id"] == "b64~dXNlci8xMjM="

    def test_legacy_writes_with_b64_prefix_task_id_parse_verbatim(self) -> None:
        for task_id in ("b64~not-valid-base64!", "b64~dXNlci8xMjM="):
            legacy_key = f"writes$t1$$cp1${task_id}$0"
            assert (
                _make_checkpoint_writes_key("t1", "", "cp1", task_id, 0) == legacy_key
            )
            assert _parse_checkpoint_writes_key(legacy_key) == {
                "thread_id": "t1",
                "checkpoint_ns": "",
                "checkpoint_id": "cp1",
                "task_id": task_id,
                "idx": "0",
            }

    def test_mixed_b64_literal_and_illegal_char_roundtrips_in_v2(self) -> None:
        from azure.cosmos._base import _validate_resource

        ck = _make_checkpoint_key("b64~literal", "ns/sub", "cp1")
        assert ck.startswith("checkpoint_v2$")
        _validate_resource({"id": ck})
        assert _parse_checkpoint_key(ck) == {
            "thread_id": "b64~literal",
            "checkpoint_ns": "ns/sub",
            "checkpoint_id": "cp1",
        }

        wk = _make_checkpoint_writes_key("user/123", "", "cp1", "b64~task", 0)
        assert wk.startswith("writes_v2$")
        _validate_resource({"id": wk})
        assert _parse_checkpoint_writes_key(wk) == {
            "thread_id": "user/123",
            "checkpoint_ns": "",
            "checkpoint_id": "cp1",
            "task_id": "b64~task",
            "idx": "0",
        }

    def test_non_final_trailing_spaces_preserve_legacy_keys(self) -> None:
        from azure.cosmos._base import _validate_resource

        assert _make_checkpoint_key("user ", "", "cp1") == "checkpoint$user $$cp1"
        assert _make_checkpoint_key("user ", "", "") == "checkpoint$user $$"
        assert _make_checkpoint_key("user ", "ns ", "cp1") == "checkpoint$user $ns $cp1"
        assert (
            _make_checkpoint_writes_key("user ", "ns ", "cp1 ", "task ", 0)
            == "writes$user $ns $cp1 $task $0"
        )
        # Final trailing space must still be encoded to satisfy Cosmos DB validation.
        cp_trailing = _make_checkpoint_key("user ", "", "cp1 ")
        assert cp_trailing.startswith("checkpoint_v2$")
        _validate_resource({"id": cp_trailing})
        assert _parse_checkpoint_key(cp_trailing)["checkpoint_id"] == "cp1 "

        writes_pk_trailing = _make_checkpoint_writes_key(
            "user ", "", "cp1", "task ", None
        )
        assert writes_pk_trailing.startswith("writes_v2$")
        _validate_resource({"id": writes_pk_trailing})

    def test_pre_upgrade_trailing_space_checkpoint_readable_sync_and_async(
        self,
    ) -> None:
        import asyncio
        from unittest.mock import AsyncMock, MagicMock, patch

        from langchain_core.runnables import RunnableConfig
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )
        from langchain_azure_cosmosdb.aio._langgraph_checkpoint_store import (
            CosmosDBSaver,
        )

        serde = JsonPlusSerializer()
        cosmos_serde = _CosmosSerializer(serde)
        cp_type, cp_val = cosmos_serde.dumps_typed({"id": "cp1", "v": 1})
        meta = cosmos_serde.dumps_typed({"step": 1})
        legacy_doc = {
            "id": "checkpoint$user $$cp1",
            "partition_key": "checkpoint$user $$",
            "type": cp_type,
            "checkpoint": cp_val,
            "metadata": meta,
            "parent_checkpoint_id": "",
        }
        config: RunnableConfig = {
            "configurable": {
                "thread_id": "user ",
                "checkpoint_ns": "",
                "checkpoint_id": "cp1",
            }
        }

        # Sync get_tuple & list
        sync_saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        sync_saver.serde = serde
        sync_saver.cosmos_serde = cosmos_serde
        sync_saver.client = MagicMock()
        sync_saver.container = MagicMock()

        def _sync_query(*args: Any, **kwargs: Any) -> Any:
            # Legacy documents have no stored checkpoint_id, so they only match
            # the legacy half of the split checkpoint queries.
            if "IS_STRING(c.checkpoint_id)" in kwargs.get(
                "query", ""
            ) and "NOT IS_STRING" not in kwargs.get("query", ""):
                return iter([])
            if kwargs.get("partition_key") == "checkpoint$user $$":
                return iter([legacy_doc])
            return iter([])

        sync_saver.container.query_items.side_effect = _sync_query
        got = sync_saver.get_tuple(config)
        assert got is not None
        assert got.config["configurable"]["thread_id"] == "user "
        assert got.config["configurable"]["checkpoint_id"] == "cp1"

        listed = list(
            sync_saver.list(
                {"configurable": {"thread_id": "user ", "checkpoint_ns": ""}}
            )
        )
        assert len(listed) == 1
        assert listed[0].config["configurable"]["thread_id"] == "user "

        # Async aget_tuple & alist
        async def _run_async() -> None:
            async_saver = CosmosDBSaver.__new__(CosmosDBSaver)
            async_saver.serde = serde
            async_saver.cosmos_serde = cosmos_serde
            async_saver.container = MagicMock()

            def _is_stored_only(query: str) -> bool:
                return (
                    "IS_STRING(c.checkpoint_id)" in query
                    and "NOT IS_STRING" not in query
                )

            async def _fake_query(
                query: str,
                parameters: list[dict[str, Any]],
                partition_key: str,
            ) -> list[dict[str, Any]]:
                if _is_stored_only(query):
                    return []
                if partition_key == "checkpoint$user $$":
                    return [legacy_doc]
                return []

            async def _fake_async_iter(*args: Any, **kwargs: Any) -> Any:
                if _is_stored_only(kwargs.get("query", "")):
                    return
                if kwargs.get("partition_key") == "checkpoint$user $$":
                    yield legacy_doc

            async_saver.container.query_items.side_effect = _fake_async_iter
            with patch.object(
                async_saver, "_query_items", AsyncMock(side_effect=_fake_query)
            ):
                agot = await async_saver.aget_tuple(config)
                assert agot is not None
                assert agot.config["configurable"]["thread_id"] == "user "
                assert agot.config["configurable"]["checkpoint_id"] == "cp1"

                alisted = [
                    item
                    async for item in async_saver.alist(
                        {"configurable": {"thread_id": "user ", "checkpoint_ns": ""}}
                    )
                ]
            assert len(alisted) == 1
            assert alisted[0].config["configurable"]["thread_id"] == "user "

        asyncio.run(_run_async())


class TestBoundedAndOrderedCheckpointKeys:
    def test_oversized_checkpoint_and_writes_keys_are_bounded_and_roundtrip(
        self,
    ) -> None:
        import asyncio

        from azure.cosmos._base import _validate_resource
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )
        from langchain_azure_cosmosdb.aio._langgraph_checkpoint_store import (
            CosmosDBSaver,
        )
        from tests.unit_tests._delta_common import (
            FakeAsyncContainer,
            FakeSyncContainer,
        )

        thread_id = "/" + "a" * 760
        checkpoint_ns = ""
        checkpoint_id = "cp1"
        task_id = "task/1"

        cp_key = _make_checkpoint_key(thread_id, checkpoint_ns, checkpoint_id)
        cp_pk = _make_checkpoint_key(thread_id, checkpoint_ns, "")
        wr_key = _make_checkpoint_writes_key(
            thread_id, checkpoint_ns, checkpoint_id, task_id, 0
        )
        wr_pk = _make_checkpoint_writes_key(
            thread_id, checkpoint_ns, checkpoint_id, "", None
        )

        for value in (cp_key, cp_pk, wr_key, wr_pk):
            assert len(value.encode("utf-8")) <= 1023
            _validate_resource({"id": value})

        serde = JsonPlusSerializer()
        cosmos_serde = _CosmosSerializer(serde)
        cfg: RunnableConfig = {
            "configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns}
        }
        checkpoint: dict[str, Any] = {
            "v": 1,
            "id": checkpoint_id,
            "ts": "2026-01-01T00:00:00Z",
            "channel_values": {"x": 1},
            "channel_versions": {},
            "versions_seen": {},
        }

        # Sync round-trip
        sync_container = FakeSyncContainer()
        sync_saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        sync_saver.serde = serde
        sync_saver.cosmos_serde = cosmos_serde
        sync_saver.container = sync_container  # type: ignore[assignment]

        saved_cfg = sync_saver.put(cfg, checkpoint, {"step": 1}, {})  # type: ignore[arg-type]
        sync_saver.put_writes(saved_cfg, [("ch", "val")], task_id=task_id)

        got = sync_saver.get_tuple(cfg)
        assert got is not None
        assert got.config["configurable"]["thread_id"] == thread_id
        assert got.config["configurable"]["checkpoint_id"] == checkpoint_id
        assert got.pending_writes == [(task_id, "ch", "val")]

        listed = list(sync_saver.list(cfg))
        assert [item.config["configurable"]["checkpoint_id"] for item in listed] == [
            checkpoint_id
        ]
        assert listed[0].pending_writes == [(task_id, "ch", "val")]

        # Async round-trip
        async def _run_async() -> None:
            async_container = FakeAsyncContainer()
            async_saver = CosmosDBSaver.__new__(CosmosDBSaver)
            async_saver.serde = serde
            async_saver.cosmos_serde = cosmos_serde
            async_saver.container = async_container  # type: ignore[assignment]

            asaved_cfg = await async_saver.aput(cfg, checkpoint, {"step": 1}, {})  # type: ignore[arg-type]
            await async_saver.aput_writes(asaved_cfg, [("ch", "val")], task_id=task_id)

            agot = await async_saver.aget_tuple(cfg)
            assert agot is not None
            assert agot.config["configurable"]["thread_id"] == thread_id
            assert agot.config["configurable"]["checkpoint_id"] == checkpoint_id
            assert agot.pending_writes == [(task_id, "ch", "val")]

            alisted = [item async for item in async_saver.alist(cfg)]
            assert [
                item.config["configurable"]["checkpoint_id"] for item in alisted
            ] == [checkpoint_id]
            assert alisted[0].pending_writes == [(task_id, "ch", "val")]

        asyncio.run(_run_async())

    def test_raw_checkpoint_id_ordering_and_before_sync_and_async(self) -> None:
        import asyncio

        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )
        from langchain_azure_cosmosdb.aio._langgraph_checkpoint_store import (
            CosmosDBSaver,
        )
        from tests.unit_tests._delta_common import (
            FakeAsyncContainer,
            FakeSyncContainer,
        )

        serde = JsonPlusSerializer()
        cosmos_serde = _CosmosSerializer(serde)
        cfg: RunnableConfig = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}

        def _make_cp(cp_id: str) -> dict[str, Any]:
            return {
                "v": 1,
                "id": cp_id,
                "ts": "2026-01-01T00:00:00Z",
                "channel_values": {},
                "channel_versions": {},
                "versions_seen": {},
            }

        # Mix of:
        # - legacy doc without checkpoint_id field ("cp0")
        # - v2 key with trailing space ("cp1 ") whose id starts with "checkpoint_v2$"
        # - v2 keys whose base64 order reverses raw order
        #   ("cp1/" -> Y3AxLw== > "cp9/" -> Y3A5Lw==)
        # - plain legacy-format key ("cp2")
        # Raw lexicographical order: "cp0" < "cp1 " < "cp1/" < "cp2" < "cp9/"
        legacy_type, legacy_cp = cosmos_serde.dumps_typed(_make_cp("cp0"))
        legacy_doc = {
            "partition_key": "checkpoint$t1$$",
            "id": "checkpoint$t1$$cp0",
            "thread_id": "t1",
            "checkpoint": legacy_cp,
            "type": legacy_type,
            "metadata": cosmos_serde.dumps_typed({"step": 0}),
            "parent_checkpoint_id": "",
        }
        expected_desc = ["cp9/", "cp2", "cp1/", "cp1 ", "cp0"]

        # Sync checks
        sync_container = FakeSyncContainer()
        sync_container.upsert_item(legacy_doc)
        sync_saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        sync_saver.serde = serde
        sync_saver.cosmos_serde = cosmos_serde
        sync_saver.container = sync_container  # type: ignore[assignment]

        for step, cp_id in enumerate(("cp1 ", "cp1/", "cp2", "cp9/"), start=1):
            sync_saver.put(cfg, _make_cp(cp_id), {"step": step}, {})  # type: ignore[arg-type]

        latest = sync_saver.get_tuple(cfg)
        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == "cp9/"

        all_ids = [
            item.config["configurable"]["checkpoint_id"]
            for item in sync_saver.list(cfg)
        ]
        assert all_ids == expected_desc

        limited = [
            item.config["configurable"]["checkpoint_id"]
            for item in sync_saver.list(cfg, limit=2)
        ]
        assert limited == ["cp9/", "cp2"]

        before_cp2 = [
            item.config["configurable"]["checkpoint_id"]
            for item in sync_saver.list(
                cfg,
                before={
                    "configurable": {
                        "thread_id": "t1",
                        "checkpoint_ns": "",
                        "checkpoint_id": "cp2",
                    }
                },
            )
        ]
        assert before_cp2 == ["cp1/", "cp1 ", "cp0"]

        # Async checks
        async def _run_async() -> None:
            async_container = FakeAsyncContainer()
            await async_container.upsert_item(legacy_doc)
            async_saver = CosmosDBSaver.__new__(CosmosDBSaver)
            async_saver.serde = serde
            async_saver.cosmos_serde = cosmos_serde
            async_saver.container = async_container  # type: ignore[assignment]

            for step, cp_id in enumerate(("cp1 ", "cp1/", "cp2", "cp9/"), start=1):
                await async_saver.aput(cfg, _make_cp(cp_id), {"step": step}, {})  # type: ignore[arg-type]

            alatest = await async_saver.aget_tuple(cfg)
            assert alatest is not None
            assert alatest.config["configurable"]["checkpoint_id"] == "cp9/"

            aall_ids = [
                item.config["configurable"]["checkpoint_id"]
                async for item in async_saver.alist(cfg)
            ]
            assert aall_ids == expected_desc

            alimited = [
                item.config["configurable"]["checkpoint_id"]
                async for item in async_saver.alist(cfg, limit=2)
            ]
            assert alimited == ["cp9/", "cp2"]

            abefore_cp2 = [
                item.config["configurable"]["checkpoint_id"]
                async for item in async_saver.alist(
                    cfg,
                    before={
                        "configurable": {
                            "thread_id": "t1",
                            "checkpoint_ns": "",
                            "checkpoint_id": "cp2",
                        }
                    },
                )
            ]
            assert abefore_cp2 == ["cp1/", "cp1 ", "cp0"]

        asyncio.run(_run_async())

    def test_latest_and_list_queries_are_bounded_sync_and_async(self) -> None:
        import asyncio

        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from langchain_azure_cosmosdb._langgraph_checkpoint_store import (
            CosmosDBSaverSync,
            _CosmosSerializer,
        )
        from langchain_azure_cosmosdb.aio._langgraph_checkpoint_store import (
            CosmosDBSaver,
        )
        from tests.unit_tests._delta_common import (
            FakeAsyncContainer,
            FakeSyncContainer,
        )

        serde = JsonPlusSerializer()
        cosmos_serde = _CosmosSerializer(serde)
        cfg: RunnableConfig = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}

        def _make_cp(cp_id: str) -> dict[str, Any]:
            return {
                "v": 1,
                "id": cp_id,
                "ts": "2026-01-01T00:00:00Z",
                "channel_values": {},
                "channel_versions": {},
                "versions_seen": {},
            }

        def _legacy_doc(cp_id: str) -> dict[str, Any]:
            cp_type, cp_val = cosmos_serde.dumps_typed(_make_cp(cp_id))
            return {
                "partition_key": "checkpoint$t1$$",
                "id": f"checkpoint$t1$${cp_id}",
                "thread_id": "t1",
                "checkpoint": cp_val,
                "type": cp_type,
                "metadata": cosmos_serde.dumps_typed({"step": 0}),
                "parent_checkpoint_id": "",
            }

        def _assert_bounded(queries: list[dict[str, Any]]) -> None:
            # Pending-writes lookups are scoped to a single checkpoint's writes
            # partition and are not part of the checkpoint scan.
            checkpoint_queries = [
                q["query"]
                for q in queries
                if str(q["partition_key"]).startswith("checkpoint")
                and "@checkpoint_key" not in q["query"]
            ]
            assert checkpoint_queries
            for query in checkpoint_queries:
                assert "SELECT TOP " in query, query
                assert "ORDER BY" in query, query

        # The newest checkpoint is a legacy document without checkpoint_id.
        legacy_newest = _legacy_doc("cp9")
        legacy_oldest = _legacy_doc("cp0")

        sync_container = FakeSyncContainer()
        sync_container.upsert_item(legacy_newest)
        sync_container.upsert_item(legacy_oldest)
        sync_saver = CosmosDBSaverSync.__new__(CosmosDBSaverSync)
        sync_saver.serde = serde
        sync_saver.cosmos_serde = cosmos_serde
        sync_saver.container = sync_container  # type: ignore[assignment]
        for step, cp_id in enumerate(("cp1 ", "cp1/", "cp2"), start=1):
            sync_saver.put(cfg, _make_cp(cp_id), {"step": step}, {})  # type: ignore[arg-type]

        sync_container.queries.clear()
        latest = sync_saver.get_tuple(cfg)
        assert latest is not None
        assert latest.config["configurable"]["checkpoint_id"] == "cp9"
        _assert_bounded(sync_container.queries)

        sync_container.queries.clear()
        limited = [
            item.config["configurable"]["checkpoint_id"]
            for item in sync_saver.list(cfg, limit=2)
        ]
        assert limited == ["cp9", "cp2"]
        _assert_bounded(sync_container.queries)
        assert all(
            len(sync_container.store) > 2 for _ in sync_container.queries
        )  # sanity: more checkpoints exist than the limit

        before_cp2 = [
            item.config["configurable"]["checkpoint_id"]
            for item in sync_saver.list(
                cfg,
                before={
                    "configurable": {
                        "thread_id": "t1",
                        "checkpoint_ns": "",
                        "checkpoint_id": "cp2",
                    }
                },
                limit=2,
            )
        ]
        assert before_cp2 == ["cp1/", "cp1 "]

        # A metadata filter is applied client-side, so no TOP cap is used,
        # matching the pre-change behaviour, but results stay ordered.
        filtered = [
            item.config["configurable"]["checkpoint_id"]
            for item in sync_saver.list(cfg, filter={"step": 0}, limit=1)
        ]
        assert filtered == ["cp9"]

        async def _run_async() -> None:
            async_container = FakeAsyncContainer()
            await async_container.upsert_item(legacy_newest)
            await async_container.upsert_item(legacy_oldest)
            async_saver = CosmosDBSaver.__new__(CosmosDBSaver)
            async_saver.serde = serde
            async_saver.cosmos_serde = cosmos_serde
            async_saver.container = async_container  # type: ignore[assignment]
            for step, cp_id in enumerate(("cp1 ", "cp1/", "cp2"), start=1):
                await async_saver.aput(cfg, _make_cp(cp_id), {"step": step}, {})  # type: ignore[arg-type]

            async_container.queries.clear()
            alatest = await async_saver.aget_tuple(cfg)
            assert alatest is not None
            assert alatest.config["configurable"]["checkpoint_id"] == "cp9"
            _assert_bounded(async_container.queries)

            async_container.queries.clear()
            alimited = [
                item.config["configurable"]["checkpoint_id"]
                async for item in async_saver.alist(cfg, limit=2)
            ]
            assert alimited == ["cp9", "cp2"]
            _assert_bounded(async_container.queries)

            abefore_cp2 = [
                item.config["configurable"]["checkpoint_id"]
                async for item in async_saver.alist(
                    cfg,
                    before={
                        "configurable": {
                            "thread_id": "t1",
                            "checkpoint_ns": "",
                            "checkpoint_id": "cp2",
                        }
                    },
                    limit=2,
                )
            ]
            assert abefore_cp2 == ["cp1/", "cp1 "]

            afiltered = [
                item.config["configurable"]["checkpoint_id"]
                async for item in async_saver.alist(cfg, filter={"step": 0}, limit=1)
            ]
            assert afiltered == ["cp9"]

        asyncio.run(_run_async())
