"""親の断片 ID の取得が、本文を開かずに、本文から読んだときと同じ集合を返すことを実 ES で確かめる。
ES に到達できなければ SKIP。作った索引は終わりに消す。名前は架空。
"""
from __future__ import annotations

import json

import pytest

from sherpa.es import base, indices, search

WORLD = "parent-ids-check"


@pytest.fixture(params=["default", "best_compression"])
def index(request):
    if not base.available():
        pytest.skip("ES 未起動")
    from _world_registry import register_test_world
    register_test_world(WORLD)
    alias = base._index(WORLD)
    name = f"{alias}-g{1:013d}"
    body = indices._mapping(None, "kuromoji")
    body["settings"]["index"]["codec"] = request.param
    base._req("PUT", f"/{name}", body)
    try:
        base._req("POST", "/_aliases", {"actions": [{"add": {"index": name, "alias": alias}}]})
        yield alias
    finally:
        base._req("DELETE", f"/{name}")


def _put(alias: str, docs: list) -> None:
    lines = [line for i, d in enumerate(docs) for line in ({"index": {"_id": f"{d['doc_id']}-{i}"}}, d)]
    res = base._req("POST", f"/{alias}/_bulk?refresh=true",
                    "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), ndjson=True)
    assert not res["errors"]


def test_ids_match_the_stored_text_and_missing_ids_are_not_zero_hits(index):
    docs = [{"doc_id": doc, "line": n, "text": "架空の本文 " * 20, "chunk_id": f"{doc}:{n}", "parent_id": f"p{n % 3}"}
            for doc in ("a.xlsx", "b.xlsx") for n in range(60)]
    _put(index, docs)
    want = {d["chunk_id"] for d in docs if d["doc_id"] == "a.xlsx" and d["parent_id"] in ("p0", "p1")}
    got = search.chunk_ids_for_parent(WORLD, "a.xlsx", ["p0", "p1"])
    assert len(got) == len(want) and set(got) == want
    assert len(search.chunk_ids_for_parent(WORLD, "a.xlsx", ["p0"], limit=5)) == 5
    assert search.chunk_ids_for_parent(WORLD, "a.xlsx", ["無い親"]) == []
    _put(index, [{"doc_id": "c.xlsx", "line": 1, "text": "番号の無い断片", "parent_id": "p0"}])
    assert search.chunk_ids_for_parent(WORLD, "c.xlsx", ["p0"]) is None
