import shutil
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate, embed_config, embeddings, store
from sherpa.es import base, embed_cache, embed_fill, freshness
from sherpa.ingest import background
from sherpa.ingest.runs import unchanged_sync
from sherpa.publication import binding

G = 1 << 30
N = 100_000
TOTAL = 10*G + (G//2 + N*3584)*5//2 + N*disk_estimate._cache_row_bytes(1024)


@pytest.mark.parametrize(("free", "drop"), [(TOTAL - 1, False), (TOTAL, False), (TOTAL, True)])
def test_normal_unchanged_worker(monkeypatch, free, drop):
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(embed_fill, "_embed_failed_at", {})
    monkeypatch.setattr(store, "get_system_settings", lambda **kw: {})
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    monkeypatch.setattr(store, "get_world_root", lambda w: None)
    monkeypatch.setattr(store, "get_latest_es_success", lambda w: {"available": True})
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=G if drop else free))
    monkeypatch.setattr(embed_cache, "_embed_cache_connect", lambda *a, **kw: pytest.fail("unexpected cache access"))
    fs = disk_estimate.Fs(("dev", 1), free)
    monkeypatch.setattr(disk_estimate, "fs_of", lambda path: fs)
    monkeypatch.setattr(disk_estimate, "local_es_filesystem", lambda: fs)
    url = "http://127.0.0.1:11434"
    embed_config.remember_ollama_dim(url, "synthetic", 1024)
    saved = {"provider": "ollama", "url": url, "model": "synthetic", "dimensions": 1024,
             "target": binding.fingerprint(url)}
    live = {"id": "sample", "slot": "A", "settings": saved, "status": "ready"}
    calls = []
    with binding.select("w", live):
        meta = {"content_sig": "same", "source_excluded": True, "doc_count": 2*N,
                "mapping_version": freshness.ES_MAPPING_VERSION, "arms_sig": freshness._arms_config_sig(),
                "human_md_sig": freshness._human_md_config_sig("w"),
                "analyzer_config_sig": freshness._analyzer_config_sig(),
                "embed_provider": "ollama", "embed_model": "synthetic", "dim": 1024, "ingest_no": 5,
                "embed_algo": embeddings.EMBEDDING_INPUT_ALGORITHM_ID, "quant": embeddings.ES_VECTOR_QUANT}
        assert meta["arms_sig"] and meta["human_md_sig"]

        def req(method, path, *args, **kwargs):
            calls.append((method, path))
            if path == "/":
                return {}
            if path.startswith("/_alias/"):
                return {"current": {"aliases": {path.split("/")[-1]: {}}}}
            if path.endswith("/_count"):
                return {"count": 2*N if method == "GET" else N}
            if path.endswith("/_mapping"):
                return {"current": {"mappings": {"_meta": meta}}}
            if path.endswith("/_stats/docs,store"):
                return {"_all": {"primaries": {"docs": {"count": 2*N}, "store": {"size_in_bytes": G}}}}
            if path == "/_nodes/stats/fs":
                return {"nodes": {"one": {"fs": {"total": {"available_in_bytes": free}}}}}
            if path.endswith("/_settings"):
                assert args[0] == {"index.blocks.write": None}
                return {"acknowledged": True}
            if "_search?" in path:
                hits = [{"_id": "1", "_source": {"text": "架空の本文"}}] if drop else []
                return {"hits": {"hits": hits}}
            pytest.fail(path)

        monkeypatch.setattr(base, "_req", req)
        sr = SimpleNamespace(world="w", run_id=7, stage_writer=None, stage_timings={})
        background.bind_run(7)
        try:
            assert freshness.needs_reindex("w", "same") is False
            stopped = False
            try:
                result = unchanged_sync._repair_es(sr, "same", None, None, None, None)
                assert result[0]["vectors_missing"] == N and result[1] is None
            except background.LowDiskStop:
                stopped = True
        finally:
            background.unbind_run()
    unlock = any(method == "PUT" for method, _ in calls)
    estimated = any("_stats/docs,store" in path for _, path in calls)
    assert stopped == (free < TOTAL or drop)
    assert unlock == (free >= TOTAL)
    assert not any("_bulk" in path for _, path in calls)
    assert estimated
