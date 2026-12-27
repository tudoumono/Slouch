import pytest

from sherpa import disk_estimate as de
from sherpa import embed_config, store
from sherpa.es import base, build, partial
from sherpa.publication import binding, state
from sherpa.store import es_marks, replace_rows
from tests._replace_row import offline_row


@pytest.mark.parametrize("case", ["all_model", "all_offline", "zero", "nonzero", "unstamped", "timeout"])
def test_count_fallback(case, tmp_path, monkeypatch):
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    world = "w"
    monkeypatch.setenv("SHERPA_MCP_WORLD_ROOT", str(tmp_path))
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path.parent / ("count-" + case)))
    url = "http://127.0.0.1:11434"
    model = "count-" + case
    embed_config.remember_ollama_dim(url, model, 16)
    ec = {"provider": "ollama", "model": model, "dim": 16, "url": url}
    saved = {"provider": "ollama", "model": model, "dimensions": 16, "url": url, "target": binding.fingerprint(url)}
    live = {"slot": "B", "status": "ready", "settings": saved}
    system = {}
    monkeypatch.setattr(store, "get_system_settings", lambda **kw: system)
    monkeypatch.setattr(store, "get_system_run_settings", dict)
    monkeypatch.setattr(state, "read", lambda w: {"live": live})
    manifest = {}
    files = 1 if case.startswith("all") else 20
    for i in range(files):
        doc = tmp_path / f"{i}.pdf"
        doc.write_bytes(b"synthetic")
        st = doc.stat()
        manifest[doc.name] = [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
    manifest["0.pdf"][0] -= 1
    monkeypatch.setattr(store, "get_world", lambda w: {"last_manifest": manifest, "last_sig": "abc"})
    row = offline_row(world)
    alias = base.physical_index("publication:B:" + world)
    name = alias + "-g1"
    marks = es_marks.MarkSet(name, 0, {rel: es_marks.DocMark("old", True, None) for rel in manifest})
    monkeypatch.setattr(es_marks, "read", lambda w, *, row: marks)
    with binding.select(world, live):
        meta = dict(build._index_meta_for(world, ec, True), content_sig="abc", doc_count=files,
                    settings_sig=replace_rows.settings_sig(row, "es"))
    if case == "all_model":
        meta["embed_model"] = "other"
    if case == "unstamped":
        meta.pop("doc_count")
    if case == "all_offline":
        from sherpa.ingest.arms.legacy_convert import convert

        def offline():
            raise TimeoutError

        system["legacy_backend"] = "office_com"
        monkeypatch.setattr(convert.office_probe, "_office_com_available_apps", offline)
    count = 0 if case == "zero" else 19 if case == "nonzero" else files
    calls = []

    def req(method, path, *args, **kw):
        calls.append(path)
        if method != "GET":
            pytest.fail(path)
        if path == "/":
            return {}
        if path == f"/_alias/{alias}":
            return {name: {"aliases": {alias: {}}}}
        if path in (f"/{alias}/_mapping", f"/{name}/_mapping"):
            return {name: {"mappings": {"_meta": meta}}}
        if path in (f"/{alias}/_count", f"/{name}/_count"):
            if case == "timeout":
                raise TimeoutError
            return {"count": count}
        if path == f"/{name}/_stats/docs":
            return {"indices": {name: {"primaries": {"docs": {"count": count, "deleted": 0}}}}}
        if path == f"/_cat/indices/{alias}*?format=json&h=index&expand_wildcards=all":
            return [{"index": name}]
        if path == f"/_cat/indices/{name}?format=json&h=index,store.size&bytes=b&expand_wildcards=all":
            return [{"index": name, "store.size": str(de.GIB)}]
        pytest.fail(path)

    monkeypatch.setattr(base, "_req", req)
    monkeypatch.setattr(de, "place_filesystems", lambda w: {
        p: de.Fs((p, "test"), 100 * de.GIB, 400 * de.GIB) for p in de.PLACES})
    res = de.estimate_now(str(tmp_path), world)
    preview_calls = list(calls)
    with binding.select(world, live):
        decision = partial._decide(world, "new", row)
    total, delta = de.count_sources(str(tmp_path), manifest=manifest)
    ref = de.compute_needs(total, total, mode="update", dim=16, linked=False, es_actual=de.GIB, rebuild_es=True)
    print("SMOKE", case, decision.info(), res["status"], "cache", res["needs"]["embed"], "full", ref["embed"])
    assert res["changed_files"] == 1 and not res["unchanged"]
    if files == 1:
        assert not any(p.endswith(("/_mapping", "/_count")) for p in preview_calls)
        assert de.compute_needs(total, delta, mode="update", dim=16, linked=False, es_actual=de.GIB) == ref == res["needs"]
        assert decision.reason == ("version:embed" if case == "all_model" else "version:unconfirmed")
    elif case == "timeout":
        assert decision.mode == "deferred" and decision.reason == "count_unreadable"
        assert res["status"] == "unknown"
    else:
        assert decision.mode == "full" and decision.reason == "count_mismatch"
        assert res["needs"]["embed"] == ref["embed"] and res["needs"]["logs"] == ref["logs"]
