import contextlib
import io
import json
import shutil
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from sherpa import (disk_estimate, embedding_choice, embeddings, es_publish, infinity_recovery, llm, metering, recovery_store,
                    store)
from sherpa.es import base, embed_cache, embed_keep
from sherpa.ingest import background
from sherpa.ingest.runs import es_step
from sherpa.publication import binding, state


@pytest.fixture
def recovery_states(monkeypatch):
    """復旧の状態を試験ごとに手元へ置く。架空の `ingest:1` が、実際の PostgreSQL にある同じ番号のジョブの宛先と照合されたり、上書きしたりしないようにする。"""
    saved, lock = {}, threading.Lock()

    @contextlib.contextmanager
    def locked(job):
        with lock:
            yield

    # `infinity_recovery` は関数を名前で取り込んでいるので、保存先のモジュールと両方を差し替える。
    for module in (recovery_store, infinity_recovery):
        monkeypatch.setattr(module, "locked", locked)
        monkeypatch.setattr(module, "load", lambda job: dict(saved.get(job, {})))
        monkeypatch.setattr(module, "save", lambda job, data: saved.update({job: dict(data)}))
    # 一時的な障害は起こさないので、復旧待ちに入ったら失敗にする。
    monkeypatch.setattr(infinity_recovery, "_pause", lambda seconds: pytest.fail(f"復旧待ちに入りました: {saved}"))
    return saved


def _fake_cache(stage, disk, low, dim, copies):
    class Cache:
        def __init__(self, path, **kw):
            self.remote = kw.get("uri", False)
            if not self.remote and disk.free == low:
                pytest.fail("cache opened after free space dropped")

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self):
            return SimpleNamespace(row_factory=None, execute=self.execute, close=lambda: None)

        def execute(self, sql, args=()):
            pragmas = {"PRAGMA page_count": 1, "PRAGMA main.page_size": embed_cache.I8_PAGE_SIZE,
                       "PRAGMA wal_autocheckpoint": 1000, "PRAGMA wal_autocheckpoint=125": 125}
            if sql in pragmas:
                return SimpleNamespace(fetchone=lambda: (pragmas[sql],))
            if stage in ("kept", "kept_next"):
                if sql.startswith("SELECT 1 FROM kept"):
                    return SimpleNamespace(fetchone=lambda: (1,) if stage == "kept" else None)
                if sql.startswith("SELECT target FROM switch_to"):
                    return SimpleNamespace(fetchone=lambda: ("next",) if stage == "kept_next" else None)
                if sql == "BEGIN IMMEDIATE":
                    return None
                if sql.startswith("SELECT key, vec"):
                    if stage == "kept":
                        disk.free = low
                    return SimpleNamespace(fetchall=lambda: [(args[0], bytes([1]) * dim)])
                if sql.startswith("DELETE FROM kept WHERE") and stage == "kept_next":
                    disk.free = low
                    return None
                if sql.startswith("DELETE FROM"):
                    pytest.fail("kept deletion after free space dropped")
            if sql.startswith("SELECT sig, refs"):
                return SimpleNamespace(fetchone=lambda: ("sig", bytes([1]) * dim * len(embed_keep.REF_TEXTS)))
            if sql.startswith("SELECT key, vec"):
                if self.remote and stage == "copy":
                    copies.append(args[0])
                    disk.free = low
                    return SimpleNamespace(fetchall=lambda: [(args[0], bytes([1]) * dim)])
                return SimpleNamespace(fetchall=list)
            if sql.startswith("SELECT "):
                return SimpleNamespace(fetchone=lambda: None)
            if sql.startswith("PRAGMA table_info"):
                return [(2, "refs")]
            if sql.startswith(("PRAGMA journal_mode", "CREATE TABLE", "INSERT OR REPLACE INTO target")):
                return None
            pytest.fail(sql)

        def executemany(self, sql, rows):
            pytest.fail("unexpected vector write")

    return Cache


def _fake_req(stage, disk, low, meta, calls):
    # 欠けた応答は「確かめられない」と扱われ、書き込みの手前まで進まない。
    shards = {"_shards": {"total": 1, "successful": 1, "skipped": 0, "failed": 0}}

    def req(method, path, *args, **kw):
        calls.append((method, path))
        if path == "/":
            return {}
        if path.endswith("/_count"):
            return {"count": 1, **shards}
        if path.endswith("/_mapping"):
            return {"current": {"mappings": {"_meta": meta}}}
        if path.endswith("/_stats/docs,store"):
            return {"_all": {"primaries": {"docs": {"count": 1}, "store": {"size_in_bytes": 1024}}}, **shards}
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": 30 << 30}}}}}
        if path.endswith("/_settings"):
            return {"acknowledged": True}
        if "scroll=" in path:
            if stage == "page":
                disk.free = low
            return {"_scroll_id": "scroll", "timed_out": False, **shards,
                    "hits": {"hits": [{"_id": "1", "_source": {"text": "sample"}}]}}
        if path == "/_search/scroll":
            return {"timed_out": False, **shards, "hits": {"hits": []}}
        pytest.fail(path)

    return req


def _fake_send(stage, disk, low, dim, sent):
    def send(request, timeout):
        texts = json.loads(request.data)["input"]
        sent.append("reply" if "sample" in texts else "refs")
        if sent[-1] == stage:
            disk.free = low
        rows = [{"index": i, "embedding": [1.0] * dim} for i in range(len(texts))]
        return io.BytesIO(json.dumps({"model": "demo", "data": rows}).encode())

    return send


@pytest.mark.parametrize("mode", ["normal", "fill"])
@pytest.mark.parametrize("parallel", [1, 2])
@pytest.mark.parametrize("stage", ["page", "copy", "refs", "reply", "kept", "kept_next"])
def test_fill_stops_before_cache_write(tmp_path, monkeypatch, recovery_states, stage, parallel, mode):
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path))
    world = "sample"
    url = "https://gpu.invalid:7997"
    dim = 64
    saved = {"provider": "infinity", "url": url, "model": "demo", "dimensions": dim, "target": binding.fingerprint(url)}
    live = dict(state.new_slot("A", saved), status="ready")
    other = dict(state.new_slot("B", saved), status="ready")
    system = {"embed_parallel": parallel, "ollama_allowlist": ["gpu.invalid:7997"],
              "ai_registry": {url: {"kind": "infinity", "models": [{"name": "demo", "embed": True}]}}}
    meta = {"embed_provider": "infinity", "embed_model": "demo", "embed_url": url, "dim": dim,
            "embed_algo": embeddings.EMBEDDING_INPUT_ALGORITHM_ID, "quant": embeddings.ES_VECTOR_QUANT,
            "ingest_no": 5, "embed_refs": "sample"}
    disk = SimpleNamespace(free=30 << 30)
    low = es_publish.MIN_FREE_BYTES - 1
    calls, sent, copies = [], [], []
    for slot in (live, other):
        with binding.select(world, slot):
            path = embed_cache._embed_cache_db_path(world)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    monkeypatch.setattr(shutil, "disk_usage", lambda path: disk)
    monkeypatch.setattr(disk_estimate, "fs_of", lambda path: disk_estimate.Fs(("dev", 1), disk.free))
    monkeypatch.setattr(sqlite3, "connect", _fake_cache(stage, disk, low, dim, copies))
    monkeypatch.setattr(base, "_req", _fake_req(stage, disk, low, meta, calls))
    monkeypatch.setattr(state, "read", lambda w: {"live": live, "standby": other if stage == "copy" else None})
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    monkeypatch.setattr(store, "get_system_settings", lambda: system)
    monkeypatch.setattr(store, "_read_system_settings_fresh", lambda **kw: system)
    # `bind_run(1)` に対応する取り込みの記録。回復待ちの識別子は、製品の `recovery_context.job_of` がこの行から決める。
    runs = [{"id": 1, "status": "extracting", "extraction_snapshot": {"op": "refresh"}}]
    monkeypatch.setattr(store, "list_ingest_runs", lambda w, limit=50: runs[:limit] if w == world else [])
    monkeypatch.setattr(llm, "urlopen_no_redirect", _fake_send(stage, disk, low, dim, sent))
    monkeypatch.setattr(metering._ue, "add_usage_event", lambda **kw: None)
    background.bind_run(1)
    try:
        with binding.select(world, live), embedding_choice.selected(mode), pytest.raises(background.LowDiskStop) as stop:
            es_step._fill_missing_vectors_step(world, 5)
    finally:
        background.unbind_run()
    assert stop.value.free_bytes == low
    assert set(recovery_states) == {"ingest:1"}
    assert bool(copies) == (stage == "copy")
    assert sent == {"refs": ["refs"], "reply": ["refs", "reply"]}.get(stage, [])
    assert ("DELETE", "/_search/scroll") in calls and not any(path.endswith("/_bulk") for _, path in calls)
