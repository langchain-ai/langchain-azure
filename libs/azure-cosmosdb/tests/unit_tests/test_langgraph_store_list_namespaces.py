"""Unit tests for wildcard and suffix handling in list_namespaces."""

import re
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from langchain_azure_cosmosdb._langgraph_store import CosmosDBStore
from langchain_azure_cosmosdb.aio._langgraph_store import AsyncCosmosDBStore

NAMESPACES = [
    ("users", "alice", "prefs"),
    ("users", "bob", "prefs"),
    ("users", "malice"),
    ("docs", "alice", "notes"),
    ("alice",),
]

CASES: list[dict[str, Any]] = [
    {"prefix": ("users",)},
    {"prefix": ("users", "*", "prefs")},
    {"prefix": ("*", "alice")},
    {"suffix": ("*", "prefs")},
    {"suffix": ("alice",)},
    {"prefix": ("users",), "suffix": ("prefs",)},
    {"prefix": ("*",), "max_depth": 2},
    {"prefix": ("users",), "max_depth": 2},
]


class FakeContainer:
    """Evaluates the generated WHERE clause with literal Cosmos DB semantics."""

    def __init__(self, prefixes: list[str]) -> None:
        self.prefixes = prefixes

    def _run(self, query: str, parameters: list[dict[str, Any]]) -> list[dict]:
        p = {x["name"]: x["value"] for x in parameters}
        where = query.split("WHERE", 1)[1]

        def ok(prefix: str) -> bool:
            for m in re.finditer(
                r"\(c\.prefix = (@\w+) OR STARTSWITH\(c\.prefix, (@\w+)\)\)", where
            ):
                if not (prefix == p[m.group(1)] or prefix.startswith(p[m.group(2)])):
                    return False
            for m in re.finditer(
                r"\(c\.prefix = (@\w+) OR ENDSWITH\(c\.prefix, (@\w+)\)\)", where
            ):
                if not (prefix == p[m.group(1)] or prefix.endswith(p[m.group(2)])):
                    return False
            # Any other ENDSWITH/STARTSWITH is evaluated literally too.
            for m in re.finditer(r"(?<!OR )ENDSWITH\(c\.prefix, (@\w+)\)", where):
                if not prefix.endswith(p[m.group(1)]):
                    return False
            return True

        return [{"prefix": pr} for pr in self.prefixes if ok(pr)]

    def query_items(self, query: str, parameters: list[dict[str, Any]], **kw: Any):  # type: ignore[no-untyped-def]
        return self._run(query, parameters)


class AsyncFakeContainer(FakeContainer):
    def query_items(self, query: str, parameters: list[dict[str, Any]], **kw: Any):  # type: ignore[no-untyped-def,override]
        rows = self._run(query, parameters)

        async def gen():  # type: ignore[no-untyped-def]
            for r in rows:
                yield r

        return gen()


def _memory() -> InMemoryStore:
    mem = InMemoryStore()
    for ns in NAMESPACES:
        mem.put(ns, "k", {"v": 1})
    return mem


def _sync_store() -> CosmosDBStore:
    store = CosmosDBStore(conn=None)  # type: ignore[arg-type]
    store._container = FakeContainer(["|".join(ns) for ns in NAMESPACES])  # type: ignore[assignment]
    return store


@pytest.mark.parametrize("kwargs", CASES)
def test_sync_list_namespaces_matches_in_memory(kwargs: dict[str, Any]) -> None:
    expected = sorted(_memory().list_namespaces(**kwargs))
    assert sorted(_sync_store().list_namespaces(**kwargs)) == expected


@pytest.mark.parametrize("kwargs", CASES)
async def test_async_list_namespaces_matches_in_memory(kwargs: dict[str, Any]) -> None:
    expected = sorted(_memory().list_namespaces(**kwargs))
    store = AsyncCosmosDBStore(conn=None)  # type: ignore[arg-type]
    store._container = AsyncFakeContainer(["|".join(ns) for ns in NAMESPACES])  # type: ignore[assignment]
    assert sorted(await store.alist_namespaces(**kwargs)) == expected


def test_suffix_requires_separator_boundary() -> None:
    result = _sync_store().list_namespaces(suffix=("alice",))
    assert ("users", "malice") not in result
    assert sorted(result) == [("alice",)]


def test_wildcard_is_not_sent_to_sql() -> None:
    store = _sync_store()
    query, params = store._build_list_namespaces_query(
        store_op(prefix=("users", "*", "prefs"), suffix=("*", "prefs"))
    )
    assert all(
        "*" not in str(x["value"]) and "%" not in str(x["value"]) for x in params
    )
    assert "ENDSWITH" not in query


def test_limit_and_offset_apply_after_filtering() -> None:
    store = _sync_store()
    all_ns = store.list_namespaces(prefix=("*", "alice"))
    assert len(all_ns) == 2
    assert len(store.list_namespaces(prefix=("*", "alice"), limit=1)) == 1
    assert store.list_namespaces(prefix=("*", "alice"), limit=1, offset=1) == [
        n for n in all_ns[1:]
    ]


def store_op(**kwargs: Any) -> Any:
    from langgraph.store.base import ListNamespacesOp, MatchCondition

    conds = []
    if "prefix" in kwargs:
        conds.append(MatchCondition("prefix", kwargs["prefix"]))
    if "suffix" in kwargs:
        conds.append(MatchCondition("suffix", kwargs["suffix"]))
    return ListNamespacesOp(
        match_conditions=tuple(conds), max_depth=None, limit=100, offset=0
    )
