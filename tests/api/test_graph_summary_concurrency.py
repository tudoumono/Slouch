"""登録フォルダの概要の照会が、検索データの排他と競合しないことを実 PostgreSQL で確かめる。"""
from __future__ import annotations

import logging
from contextvars import Context

import pytest
from test_ext_api import _as_admin, _db, client  # noqa: F401
from test_publication_management import registered  # noqa: F401

from sherpa.publication import binding, models, state


def _summary(world):
    # 排他の保持は ContextVar にも記録される。引き継ぐと再入扱いで競合しないため、空の文脈で照会する。
    return Context().run(client.get, f"/admin/publication/{world}?view=summary")


def _ready(world):
    data = state.ensure(world)
    assert data["live"]["slot"] == "A" and data["live"]["status"] == "ready"
    assert data["busy"] is False
    return data["live"]


def _read_lock(world, live):
    with binding.bind(world, live):
        pass


def test_summary_does_not_contend_with_exclusive_holder(registered, monkeypatch, capfd):  # noqa: F811
    world = registered[0]
    live = _ready(world)
    messages, reads = [], []
    real_handle, real_lock = logging.Logger.handle, binding._lock

    def handle(self, record):
        messages.append(record.getMessage())
        return real_handle(self, record)

    def lock(name, slot, *, write, wait_ms=0):
        if name == world and not write:
            reads.append(slot)
        return real_lock(name, slot, write=write, wait_ms=wait_ms)

    with _as_admin(), binding.exclusive(world, "A"):
        # 前提: 別の文脈からの読取ロックは、実際に競合する。
        with pytest.raises(binding.PublicationBusy):
            Context().run(_read_lock, world, live)
        # 伝播を止めたロガーも拾えるよう、caplog ではなく記録の入口で集める。
        monkeypatch.setattr(logging.Logger, "handle", handle)
        monkeypatch.setattr(binding, "_lock", lock)
        capfd.readouterr()
        response = _summary(world)
        captured = capfd.readouterr()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["busy"] is False
    assert (body["live"]["id"], body["live"]["status"]) == (live["id"], "ready")
    output = "\n".join([*messages, captured.out, captured.err])
    assert "Graph overview" not in output
    assert "PublicationBusy" not in output
    # 例外が握りつぶされ、ログの出し方が変わっても、読取ロックの試行自体で検出する。
    assert reads == []


def test_exclusive_is_available_while_summary_is_running(registered, monkeypatch):  # noqa: F811
    world = registered[0]
    _ready(world)
    acquired = []
    real_endpoint = models.display_endpoint

    def take():
        with binding.exclusive(world, "A"):
            acquired.append(True)

    def endpoint(saved):
        Context().run(take)
        return real_endpoint(saved)

    monkeypatch.setattr(models, "display_endpoint", endpoint)
    with _as_admin():
        response = _summary(world)
    assert response.status_code == 200, response.text
    assert acquired
