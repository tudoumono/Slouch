import shutil
from types import SimpleNamespace

import pytest
from _es_index_meta import missing_alias

from sherpa import disk_estimate, embed_request, es_publish, store
from sherpa.es import base
from sherpa.ingest import background
from sherpa.ingest.runs import full_run
from tests._replace_row import offline_row

GIB = 1 << 30


def test_first_index_reserves_peak_before_embedding(monkeypatch, tmp_path):
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path))
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    items = {"a.pdf": [1, 1, GIB]}
    calls = []
    free = 15 * GIB

    def es(method, path, *args, **kwargs):
        calls.append((method, path))
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": free}}}}}
        if path.startswith("/_alias/"):
            raise missing_alias(path)
        if method == "PUT":
            raise TimeoutError("unexpected write")
        if path.startswith("/_cat/indices/"):
            return []
        return {}

    monkeypatch.setattr(base, "_req", es)
    monkeypatch.setattr(store, "get_system_settings", lambda: {"embed_provider": "ollama"})
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    monkeypatch.setattr(embed_request, "reach_with_failure", lambda *a, **kw: ([[0.1] * 1024], None))
    rs = SimpleNamespace(world="w", sig="synthetic", manifest=items, replace_row=offline_row("w"), early_embed=None,
                         progress=lambda *a, **kw: None, es_progress=None, drep={}, esr=None,
                         record=lambda status, **kw: kw["stop"])
    background.bind_run(1)
    try:
        result = full_run._stage_es_build(rs)
    finally:
        background.unbind_run()
    assert result and result["stop_reason"] == "low_disk", (rs.esr, calls)
    assert not any(method in {"PUT", "DELETE", "POST"} for method, _ in calls)
    need = es_publish.space_need(0, disk_estimate.manifest_needs(items, 1024)["es"])
    assert need > 15 * GIB
    print(f"SMOKE PDF=1GiB dim=1024 estimated ES peak + reserve={need} bytes free=15GiB stopped")
    free = need
    monkeypatch.setattr(shutil, "disk_usage", lambda path: pytest.fail("no eligible chunks"))
    background.bind_run(1)
    try:
        full_run._stage_es_build(rs)
    finally:
        background.unbind_run()
    assert any(method == "PUT" for method, _ in calls), (rs.esr, calls)


def test_early_infinity_defers_until_space_returns(tmp_path, monkeypatch):
    from _es_doc_fake import index_not_found

    from sherpa.es import embed_early
    from sherpa.publication import binding, models

    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path))
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    address = "http://gpu.internal:7997"
    system = {"ollama_allowlist": ["gpu.internal:7997"], "embed_parallel": 2,
              "ai_registry": {address: {"kind": "infinity", "models": [{"name": "sample", "embed": True}]}},
              "ai_assignments": {"embed": {"connection": address, "model": "sample"}}}
    slot = {"slot": "A", "settings": {**models.assigned_infinity(system), "dimensions": 1024}}
    items = {"a.pdf": [1, 1, GIB]}

    def es(method, path, **kw):
        if path.endswith("/_mapping"):
            raise index_not_found(path)
        if path.startswith("/_cat/indices/"):
            return []
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": free}}}}}
        return {}

    monkeypatch.setattr(base, "_req", es)
    monkeypatch.setattr(store, "get_system_settings", lambda: system)
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    with binding.select("w", slot):
        monkeypatch.setenv("ES_URL", "http://synthetic.invalid:9200")
        monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free, total=100 * GIB))
        for free, started in [(15 * GIB, False), (24 * GIB, True), (40 * GIB, True)]:
            early = embed_early.EarlyEmbed("w", items)
            try:
                early._open()
                assert (early.run is not None) == started
                if started:
                    assert early._low_space() == (free == 24 * GIB)
            finally:
                early.close()


@pytest.mark.parametrize("placement,occupied", [
    ("same", 0), ("same", 8192), ("unknown", 0), ("separate", 0), ("existing", 0), ("orphan", 0), ("alias", 0),
])
def test_first_embedding_reserves_cache_and_index_together(tmp_path, monkeypatch, placement, occupied):
    # 接続先の指定が残っていると ES の置き場を確かめる前に未確認となり、同じ・別ディスクの判定を通らない。
    for name in ("SHERPA_DISABLE_EMBED", "ES_URL", "SHERPA_ES_PORT", "DOCKER_HOST", "DOCKER_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    import os
    import subprocess

    from _es_doc_fake import chunk, index_not_found

    from sherpa import corpus_docs
    from sherpa.es import doc_chunks, embed_cache

    items = {"a.pdf": [1, 1, GIB]}
    needs = disk_estimate.manifest_needs(items, 1024)
    es_only = es_publish.space_need(0, needs["es"])
    combined = es_only + needs["embed"]
    free = combined - 1
    lookups = []
    methods = []
    alias = base._index("w")
    physical = alias + "-g1"

    def es(method, path, **kw):
        methods.append(method)
        if path == f"/{alias}/_mapping":
            if placement in {"alias", "existing"}:
                return {physical if placement == "alias" else alias: {"mappings": {}}}
            raise index_not_found(path)
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": free}}}}}
        if path.startswith("/_alias/"):
            if placement == "alias":
                return {physical: {"aliases": {alias: {}}}}
            raise missing_alias(path)
        if path.startswith("/_cat/indices/"):
            if placement in {"alias", "orphan"}:
                return [{"index": physical}]
            return [{"index": alias}] if placement == "existing" else []
        return {}

    def lookup(*a, **kw):
        lookups.append(free)
        raise OSError("synthetic cache boundary")

    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path))
    monkeypatch.setattr(base, "_req", es)
    monkeypatch.setattr(store, "get_system_settings", lambda: {"embed_provider": "ollama"})
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    monkeypatch.setattr(embed_request, "reach_with_failure", lambda *a, **kw: ([[0.1] * 1024], None))
    monkeypatch.setattr(corpus_docs, "iter_world_documents", lambda *a, **kw: [{"name": "a.pdf"}])
    monkeypatch.setattr(doc_chunks, "_iter_doc_chunk_records", lambda *a, **kw: (iter([chunk("a.pdf", 1)]), None))
    monkeypatch.setattr(embed_cache, "_embed_cache_lookup_batch", lookup)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free, total=100 * GIB))
    cache = embed_cache._embed_cache_db_path("w")
    mount = str(tmp_path / "es")
    stat = os.stat

    def file_stat(path, *args, **kw):
        if path == mount:
            return SimpleNamespace(st_dev=stat(tmp_path).st_dev + int(placement == "separate"))
        if occupied and path in (cache, cache.with_name(cache.name + "-wal")):
            return SimpleNamespace(st_size=occupied // 2, st_mode=0o100600)
        return stat(path, *args, **kw)

    monkeypatch.setattr(os, "stat", file_stat)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        returncode=int(placement == "unknown"), stdout="127.0.0.1:9200->9200/tcp" if "ps" in cmd else f"{cmd[-1]}\t{mount}"))
    rs = SimpleNamespace(world="w", sig="synthetic", manifest=items, replace_row=offline_row("w"), early_embed=None,
                         progress=lambda *a, **kw: None, es_progress=None, drep={}, esr=None,
                         record=lambda status, **kw: kw["stop"])
    background.bind_run(1)
    try:
        result = full_run._stage_es_build(rs)
        print(f"SMOKE ES={es_only} cache={needs['embed']} combined={combined} free={free} lookups={lookups}")
        if placement in {"separate", "existing", "alias"}:
            assert lookups == [free], rs.esr
            return
        assert result and result["stop_reason"] == "low_disk" and not lookups, rs.esr
        free = combined
        full_run._stage_es_build(rs)
        assert lookups == [combined], rs.esr
    finally:
        background.unbind_run()
        assert set(methods) == {"GET"}


def test_initial_registration_waits_for_capacity_check(monkeypatch, tmp_path):
    from sherpa.es import embed_early

    early = embed_early.EarlyEmbed("w", {"table.xlsx": (1, 1, 1)}, initial=True)
    monkeypatch.setattr(early, "_open", lambda: pytest.fail("変換中に埋め込みを開始"))
    early.add(tmp_path / "table.xlsx", "table.xlsx")
    assert early.finish() is None
    assert early.run is None
    assert early.estimate.initial
