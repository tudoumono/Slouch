import pytest

from sherpa import disk_estimate as de
from sherpa import embedding_choice, embeddings, es_publish, store
from sherpa.es import base, embed_fill
from sherpa.ingest import background
from sherpa.ingest.runs import es_step
from sherpa.publication import binding


@pytest.mark.parametrize("case", ["same_short", "unknown_short", "cache_short", "es_short", "unknown_cache",
                                  "unknown_es", "partial", "inconsistent", "down", "exact", "separate",
                                  "unknown_safe", "empty", "normal"])
def test_explicit_fill_before_unlock(monkeypatch, case):
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setattr(embed_fill, "_embed_failed_at", {})
    url = "https://gpu.invalid:7997"
    system = {"ollama_allowlist": ["gpu.invalid:7997"],
              "ai_registry": {url: {"kind": "infinity", "models": [{"name": "demo", "embed": True}]}}}
    live = {"id": "sample", "slot": "B", "status": "ready",
            "settings": {"provider": "infinity", "url": url, "model": "demo", "dimensions": 1024,
                         "target": binding.fingerprint(url)}}
    meta = {"ingest_no": 7, "embed_provider": "infinity", "embed_model": "demo", "dim": 1024,
            "embed_algo": embeddings.EMBEDDING_INPUT_ALGORITHM_ID, "quant": embeddings.ES_VECTOR_QUANT,
            "embed_url": url, "embed_refs": "sample"}
    missing = 100_000
    cache_need = missing * de._cache_row_bytes(1024)
    es_need = int((de.GIB // 2 + missing * 1024 * 3.5) * 2.5) + es_publish.MIN_FREE_BYTES
    total = es_need + cache_need
    cache_free = total - int(case in ("same_short", "unknown_short", "separate"))
    if case == "cache_short":
        cache_free = cache_need + es_publish.MIN_FREE_BYTES - 1
    cache = de.Fs(None if case == "unknown_cache" else ("dev", 1), cache_free)
    es = None if case.startswith("unknown_") else de.Fs(("dev", 2 if case == "separate" else 1), total)
    calls = []

    def request(method, path, body=None, **kwargs):
        calls.append((method, path))
        if path == "/":
            return {}
        if path.endswith("/_count"):
            return {"count": 0 if case == "empty" else missing}
        if path.endswith("/_mapping"):
            return {"current": {"mappings": {"_meta": meta}}}
        if path.endswith("/_stats/docs,store"):
            if case == "down":
                raise OSError("offline")
            return {"_shards": {"failed": int(case == "partial")},
                    "_all": {"primaries": {"docs": {"count": 1 if case == "inconsistent" else 200_000},
                                           "store": {"size_in_bytes": de.GIB}}}}
        if path == "/_nodes/stats/fs":
            free = es_need - 1 if case == "es_short" else total
            return {} if case == "unknown_es" else {"nodes": {"n": {"fs": {"total": {"available_in_bytes": free}}}}}
        if path.endswith("/_settings"):
            assert body == {"index.blocks.write": None}
            return {"acknowledged": True}
        if "/_search?" in path:
            return {"hits": {"hits": []}}
        pytest.fail(path)

    monkeypatch.setattr(base, "_req", request)
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    monkeypatch.setattr(store, "get_system_settings", lambda: system)
    monkeypatch.setattr(de, "fs_of", lambda path: cache)
    monkeypatch.setattr(de, "local_es_filesystem", lambda: es)
    with binding.select("w", live), embedding_choice.selected("normal" if case == "normal" else "fill"):
        if case in ("exact", "separate", "unknown_safe", "empty", "normal"):
            result = es_step._fill_missing_vectors_step("w", 7)
            assert not result.get("error") and not result.get("skipped")
            assert any(m == "PUT" for m, _ in calls) == (case != "empty")
        else:
            with pytest.raises(background.LowDiskStop):
                es_step._fill_missing_vectors_step("w", 7)
            assert not any(m == "PUT" or "_search" in p or "_bulk" in p for m, p in calls)
    assert sum(p.endswith("/_stats/docs,store") for _, p in calls) == int(case not in ("empty", "normal"))
