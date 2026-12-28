"""取り込み中に開いた公開の詳細。検査結果を未確認と示し、操作の拒否と概要は変えない。"""
from __future__ import annotations

import pytest
from test_ext_api import _as_admin, _db, client  # noqa: F401
from test_publication_management import _post, registered  # noqa: F401

from sherpa import store
from sherpa.publication import runtime, state

ISSUE = "取り込みの記録と原本の印が一致しません。"


def _mark(world, status):
    with store._connect() as c:
        c.execute("UPDATE ingest_runs SET status=%s WHERE version=%s", (status, world))


@pytest.fixture
def ingest(registered, monkeypatch):  # noqa: F811
    """検査の途中で `during` を呼べる登録フォルダ。検査結果には一時的な食い違いを含める。"""
    world, _, writes, _ = registered
    hooks = []

    def inspect(w, slot):
        while hooks:
            hooks.pop()()
        return {**slot["settings"], "documents": 1, "errors": 0, "missing": 0,
                "blocked": [ISSUE], "graph_format_mismatch": False}

    monkeypatch.setattr(runtime, "inspect_slot", inspect)
    state.ensure(world)
    try:
        yield world, writes, hooks.append
    finally:
        _mark(world, "failed")


def _start(world, status="extracting"):
    store.start_ingest_run(world)
    _mark(world, status)


def _live(world, **params):
    response = client.get("/admin/publication/" + world, params=params)
    assert response.status_code == 200, response.text
    return response.json()["live"]


@pytest.mark.parametrize("status", ["queued", "extracting"])
def test_active_ingest_is_unverified_and_operations_stay_refused(ingest, status):
    world, writes, _ = ingest
    with _as_admin():
        _start(world, status)
        # 実際の取り込みと同じく公開操作の排他を保持したまま、busy=False の詳細を開く。
        with state.locked(world) as (_, data):
            assert not data["busy"]
            live = _live(world)
        assert live["ingesting"] is True
        assert live["graph_format_mismatch"] is None
        assert live["blocked"] == [ISSUE]
        assert "ingesting" not in _live(world, view="summary")
        refused = _post(world, "update", 409, approved=True)
        assert "取り込みが完了してから" in refused["detail"]
        assert not writes

        _mark(world, "failed")
        live = _live(world)
        assert "ingesting" not in live
        assert live["graph_format_mismatch"] is False and live["blocked"] == [ISSUE]


@pytest.mark.parametrize("change", ["starts", "finishes"])
def test_ingest_changing_during_inspection_is_unverified(ingest, change):
    world, _, during = ingest
    with _as_admin():
        if change == "starts":
            during(lambda: _start(world))
        else:
            _start(world)
            during(lambda: _mark(world, "failed"))
        assert _live(world)["ingesting"] is True
