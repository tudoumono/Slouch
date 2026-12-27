from types import SimpleNamespace

import pytest

from sherpa import disk_estimate as de
from sherpa import embed_config, es_publish, store, worlds
from sherpa.es import base, build, checkpoints, freshness, partial
from sherpa.ingest import background
from sherpa.ingest.runs import unchanged_sync
from sherpa.publication import binding, state


def _make_manifest(root, deleting, unconfirmed):
    if deleting:
        return {"deleted.pdf": [0, 0, 10]}
    manifest = {}
    for i in range(20):
        doc = root / f"{i}.pdf"
        doc.write_bytes(b"synthetic")
        st = doc.stat()
        manifest[doc.name] = [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
    if not unconfirmed:
        manifest["0.pdf"][0] -= 1
    return manifest


def _fake_req(case, alias, meta, free):
    name = alias + "-g1"

    def req(method, path, *args, **kw):
        if method != "GET":
            pytest.fail(path)
        if path == "/":
            return {}
        if path == f"/_alias/{alias}":
            return {name: {"aliases": {alias: {}}}}
        if path == f"/{alias}/_mapping":
            return {name: {"mappings": {"_meta": meta}}}
        if path == f"/{alias}/_count":
            if case == "count_unconfirmed":
                raise TimeoutError
            return {"count": 20}
        if path == f"/_cat/indices/{alias}*?format=json&h=index&expand_wildcards=all":
            return [] if case == "delete_empty" else [{"index": name}]
        if path == f"/_cat/indices/{name}?format=json&h=index,store.size&bytes=b&expand_wildcards=all":
            if case == "delete_unknown":
                raise TimeoutError
            return [{"index": name, "store.size": str(de.GIB)}]
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": free}}}}}
        pytest.fail(path)

    return req


def _check_deleted(case, world, res, free):
    assert not res["unchanged"] and not res["files"]
    with pytest.raises(background.LowDiskStop) as stop:
        checkpoints._write_space_point(world, embedding=False)
    assert stop.value.free_bytes == free
    line = next((ln for ln in res["lines"] if "es" in ln["places"]), None)
    assert line and line["need_bytes"] >= es_publish.MIN_FREE_BYTES
    assert line["status"] == ("unknown" if case == "delete_unknown" else "short")


def _check_unconfirmed(case, world, res, meta):
    if case == "arms_unconfirmed":
        assert partial._version_reason(world, meta, None) == "version:unconfirmed"
    assert freshness.needs_reindex(world, "abc") is None
    sr = SimpleNamespace(world=world, run_id=1, stage_writer=None, stage_timings={})
    summary, failure, _, _ = unchanged_sync._repair_es(sr, "abc", None, None, None, None)
    assert sr.es_unreachable and summary["available"] is False and failure is None
    assert res["status"] == "unknown" and not res["unchanged"]


def _check_changed(case, world, res, meta, root, manifest):
    assert res["changed_files"] == 1
    total, delta = de.count_sources(str(root), manifest=manifest)
    ref = de.compute_needs(total, total if case == "arms" else delta, mode="update", dim=16,
                           linked=case not in ("arms", "human"), rebuild_es=case != "stable")
    if case != "stable":
        expected = {"model": "embed", "chunk": "chunk_lines", "arms": "arms_sig", "human": "human_md_sig"}
        assert partial._version_reason(world, meta, None) == "version:" + expected[case]
    assert res["needs"]["embed"] == ref["embed"]
    if case in ("human", "arms", "stable"):
        assert res["needs"]["derived"] == ref["derived"]


@pytest.mark.parametrize("case", [
    "model", "arms", "chunk", "human", "stable", "delete_old", "delete_empty", "delete_unknown",
    "count_unconfirmed", "arms_unconfirmed",
])
def test_change(tmp_path, monkeypatch, case):
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    world = "w"
    monkeypatch.setenv("SHERPA_MCP_WORLD_ROOT", str(tmp_path))
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path.parent / ("change-" + case)))
    url = "http://127.0.0.1:11434"
    model = "demo-" + case
    embed_config.remember_ollama_dim(url, model, 16)
    ec = {"provider": "ollama", "model": model, "dim": 16, "url": url}
    saved = {"provider": "ollama", "model": model, "dimensions": 16, "url": url, "target": binding.fingerprint(url)}
    live = {"slot": "B", "status": "ready", "settings": saved}
    system = {}
    monkeypatch.setattr(store, "get_system_settings", lambda **kw: system)
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    monkeypatch.setattr(state, "read", lambda w: {"live": live})
    deleting = case.startswith("delete")
    unconfirmed = case.endswith("unconfirmed")
    manifest = _make_manifest(tmp_path, deleting, unconfirmed)
    monkeypatch.setattr(store, "get_world", lambda w: {"last_manifest": manifest, "last_sig": "abc"})
    with binding.select(world, live):
        rag = worlds.derived_rag_dir(world)
        rag.mkdir(parents=True)
        (rag / "one").touch()
        (rag / "two").hardlink_to(rag / "one")
        assert de.conv_cache_linked(world)
        meta = dict(build._index_meta_for(world, ec, True), content_sig="abc", doc_count=20)
    if case == "model":
        meta["embed_model"] = "old"
    if case == "arms":
        meta["arms_sig"] = "old"
    if case == "chunk":
        meta["chunk_lines"] = 123
    if case == "human":
        meta["human_md_sig"] = "old"
    if case == "arms_unconfirmed":
        from sherpa.ingest.arms.legacy_convert import convert

        system["legacy_backend"] = "office_com"

        def offline():
            raise TimeoutError

        monkeypatch.setattr(convert.office_probe, "_office_com_available_apps", offline)
    alias = base.physical_index("publication:B:" + world)
    free = es_publish.MIN_FREE_BYTES - 1 if deleting else 100 * de.GIB
    monkeypatch.setattr(base, "_req", _fake_req(case, alias, meta, free))
    monkeypatch.setattr(de, "place_filesystems", lambda w: {
        p: de.Fs((p, "test"), free if p == "es" else 100 * de.GIB, 400 * de.GIB) for p in de.PLACES})
    res = de.estimate_now(str(tmp_path), world)
    print("SMOKE", case, res["status"], res["needs"], res["changed_files"])
    with binding.select(world, live), background.followup_scope():
        if deleting:
            _check_deleted(case, world, res, free)
        elif unconfirmed:
            _check_unconfirmed(case, world, res, meta)
        else:
            _check_changed(case, world, res, meta, tmp_path, manifest)


def test_empty_index_write_floor():
    needs = dict.fromkeys(de.PLACES, 0)
    needs["logs"] = 16
    floor = es_publish.MIN_FREE_BYTES + needs["logs"]
    for free in (floor - 1, floor):
        places = dict.fromkeys(de.PLACES, de.Fs(("dev", 1), free, 100 * de.GIB))
        res = de.assess(needs, places, es_write=True)
        assert len(res["lines"]) == 1 and res["lines"][0]["need_bytes"] == floor
        assert res["status"] == ("short" if free < floor else "tight")
        assert de.assess(needs, places)["lines"][0]["need_bytes"] == needs["logs"]
