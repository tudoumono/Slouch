"""概要は保存済みの公開記録を読むだけで、取り込みの排他やグラフに触れない。"""
from contextlib import contextmanager
from copy import deepcopy

import neo4j
import psycopg
import pytest

from sherpa.publication import binding, models, overview, state
from sherpa.store import db

URL = "http://search.example:8111"


class _Connection:
    def __init__(self, saved, statements):
        self.saved, self.statements = saved, statements

    def execute(self, sql, params=()):
        self.statements.append(sql)
        return self

    def fetchone(self):
        return {"state": self.saved} if self.saved else None


@pytest.fixture
def forbidden(monkeypatch):
    """例外が途中で握りつぶされても検出できるよう、呼び出しを記録する。"""
    calls = []

    def refuse(name):
        def call(*args, **kwargs):
            calls.append(name)
            raise RuntimeError(name)
        return call

    monkeypatch.setattr(binding, "bind", refuse("bind"))
    monkeypatch.setattr(binding, "_lock", refuse("lock"))
    monkeypatch.setattr(db, "_connect", refuse("lock connection"))
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", refuse("neo4j"))
    monkeypatch.setattr(models.store, "get_system_settings", lambda: {})
    yield calls
    assert calls == []


@pytest.fixture
def database(monkeypatch, forbidden):
    def use(saved):
        statements = []

        @contextmanager
        def connect(*args, **kwargs):
            yield _Connection(saved, statements)

        monkeypatch.setattr(state, "_connect", connect)
        return statements
    return use


def _saved(slot="A", *, busy=False, status="ready", **live):
    settings = {"provider": "infinity", "model": "example", "dimensions": 1024,
                "url": URL, "target": models._target({}, URL)}
    other = {"slot": "B" if slot == "A" else "A", "id": "standby", "status": "ready",
             "settings": {**settings, "model": "other"}, "graph_pending": True}
    return {"world": "sample", "mode": "manual", "busy": busy, "revision": 3, "standby": other,
            "live": {"slot": slot, "id": "live", "status": status, "settings": settings, **live}}


@pytest.mark.parametrize("slot", ["A", "B"])
def test_repeated_summary_only_reads_saved_state(database, slot):
    saved = _saved(slot)
    before = deepcopy(saved)
    statements = database(saved)
    for _ in range(3):
        assert overview.summary("sample") == {
            "world": "sample", "mode": "manual", "busy": False,
            "live": {"slot": slot, "id": "live", "status": "ready", "endpoint": "search.example:8111",
                     "provider": "infinity", "model": "example", "dimensions": 1024,
                     "graph_format_mismatch": None}}
    assert saved == before
    assert len(statements) == 3 and all(sql.startswith("SELECT ") for sql in statements)


@pytest.mark.parametrize("slot", ["A", "B"])
def test_saved_graph_pending_is_kept(database, slot):
    database(_saved(slot, graph_pending=True))
    live = overview.summary("sample")["live"]
    assert live["graph_pending"] is True
    assert live["graph_format_mismatch"] is None


@pytest.mark.parametrize("updates", [{"busy": True}, {"status": "building"}, {"status": "failed"}])
def test_unfinished_state_is_reported_without_graph_result(database, updates):
    database(_saved(graph_pending=True, **updates))
    result = overview.summary("sample")
    assert result["busy"] is updates.get("busy", False)
    assert result["live"]["status"] == updates.get("status", "ready")
    assert "graph_pending" not in result["live"]
    assert result["live"].get("graph_format_mismatch") is None


def test_unregistered_state_is_not_created(database, monkeypatch):
    statements = database(None)
    monkeypatch.setattr(models, "existing", lambda world, preview: {})
    assert overview.summary("sample") == {
        "world": "sample", "mode": "important", "busy": False, "live": None, "embedding": None}
    assert len(statements) == 1 and statements[0].startswith("SELECT ")


def test_database_failure_is_not_reported_as_unregistered(monkeypatch, forbidden):
    def unavailable(*args, **kwargs):
        raise psycopg.OperationalError("unavailable")

    monkeypatch.setattr(state, "_connect", unavailable)
    with pytest.raises(psycopg.OperationalError):
        overview.summary("sample")


def test_unregistered_lookup_failure_is_not_hidden(database, monkeypatch):
    def unavailable(world, preview):
        raise RuntimeError("unavailable")

    database(None)
    monkeypatch.setattr(models, "existing", unavailable)
    with pytest.raises(RuntimeError, match="unavailable"):
        overview.summary("sample")
