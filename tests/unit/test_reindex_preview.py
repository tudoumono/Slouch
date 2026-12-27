import pytest

from sherpa import disk_estimate as de
from sherpa import es_publish, store
from sherpa.es import base, build
from sherpa.publication import binding, state


def _read_only(method, path, alias, *, fs=False):
    paths = {f"/{alias}/_count", f"/{alias}/_mapping",
             f"/_cat/indices/{alias}*?format=json&h=index&expand_wildcards=all",
             f"/_cat/indices/{alias}-g1?format=json&h=index,store.size&bytes=b&expand_wildcards=all"}
    if fs:
        paths.add("/_nodes/stats/fs")
    if method != "GET" or path not in paths:
        # 通常の例外だと取得不能として処理され、誤った照会先を見逃す。
        pytest.fail(f"unexpected ES request {method} {path} for {alias}")



@pytest.mark.parametrize(
    "case", ["version", "same", "failed", "no_size", "missing", "changed", "content", "arms", "count", "absent"]
)
def test_rebuild_preview(case, tmp_path, monkeypatch):
    monkeypatch.setenv("SHERPA_DISABLE_EMBED", "1")
    monkeypatch.setenv("SHERPA_MCP_WORLD", "w")
    monkeypatch.setenv("SHERPA_MCP_WORLD_ROOT", str(tmp_path))
    for attr in ("get_system_settings", "get_system_run_settings"):
        monkeypatch.setattr(store, attr, lambda *a, **kw: {})
    monkeypatch.setattr(state, "read", lambda w: None)
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"synthetic")
    st = doc.stat()
    entry = [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
    manifest = {} if case == "changed" else {doc.name: entry}
    monkeypatch.setattr(store, "get_world", lambda w: {"last_manifest": manifest, "last_sig": "abc"})
    old = 40 * de.GIB
    free = es_publish.space_need(old) - 1
    meta = dict(build._index_meta_for("w", None, False), content_sig="abc", doc_count=1)
    if case in ("version", "no_size"):
        meta["mapping_version"] = "14"
    if case == "content":
        meta["content_sig"] = "previous"
    if case == "arms":
        meta["arms_sig"] = "previous"
    alias = base.physical_index("w")
    name = alias + "-g1"
    calls = []

    def req(method, path, *args, **kw):
        _read_only(method, path, alias)
        calls.append(path)
        if path.endswith("/_count"):
            return {"count": 2 if case == "count" else 1}
        if path.startswith("/_cat/indices/"):
            if case == "absent":
                return []
            if case == "no_size" and "store.size" in path:
                raise TimeoutError
            return [{"index": name, "store.size": str(old), "pri.store.size": str(old)}]
        if path.endswith("/_mapping"):
            if case in ("failed", "absent"):
                raise TimeoutError
            return {name: {"mappings": {"_meta": meta if case != "missing" else {}}}}
        pytest.fail(path)

    monkeypatch.setattr(base, "_req", req)
    monkeypatch.setattr(
        de, "place_filesystems", lambda w: {p: de.Fs((p, "test"), free, 400 * de.GIB) for p in de.PLACES}
    )
    result = de.estimate_now(str(tmp_path), "w")
    print("SMOKE", case, result["unchanged"], result["needs"]["es"], result["status"], len(calls))
    assert result["changed_files"] == int(case == "changed")
    assert result["unchanged"] == (case == "same")
    if case == "same":
        assert result["needs"]["es"] == 0 and len(calls) <= 2
        return
    if case == "changed":
        assert not any(p.endswith("/_mapping") for p in calls)
    line = next(l for l in result["lines"] if "es" in l["places"])
    if case == "absent":
        assert line["need_bytes"] > 10 * de.GIB and result["es_settled_bytes"] > 0
    elif case == "no_size":
        assert line["status"] == "unknown"
    else:
        assert line["status"] == "short" and line["need_bytes"] == free + 1
        assert result["es_settled_bytes"] == old


@pytest.mark.parametrize("case", ["legacy", "legacy_empty", "model", "human", "arms", "combined", "changed_size", "f32", "json"])
def test_preview_extra(case, tmp_path, monkeypatch):
    from sherpa import llm, worlds
    from sherpa.ingest import background
    from sherpa.ingest.derived import sigs

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_MCP_WORLD_ROOT", str(tmp_path))
    for attr in ("get_system_settings", "get_system_run_settings"):
        monkeypatch.setattr(store, attr, lambda *a, **kw: {})
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path.parent / (case + "-derived")))
    rag = worlds.derived_rag_dir("w")
    rag.mkdir(parents=True, exist_ok=True)
    (rag / "one").touch()
    (rag / "two").hardlink_to(rag / "one")
    assert de.conv_cache_linked("w")
    doc = tmp_path / "sample.pdf"
    doc.write_bytes(b"sample")
    st = doc.stat()
    manifest = {} if case == "changed_size" else {doc.name: [st.st_mtime_ns, st.st_ctime_ns, st.st_size]}
    monkeypatch.setattr(store, "get_world", lambda w: {"last_manifest": manifest, "last_sig": "abc"})
    url = "http://127.0.0.1:11434"
    model = "test-" + case
    saved = {"provider": "ollama", "url": url, "model": model, "dimensions": 16, "target": binding.fingerprint(url)}
    live = {"slot": "A", "status": "ready", "settings": saved}
    monkeypatch.setattr(state, "read", lambda w: {"live": live})
    ec = {"provider": "ollama", "url": url, "model": model, "dim": 16}
    meta = dict(build._index_meta_for("w", ec, True), content_sig="abc", doc_count=1)
    assert meta["human_md_sig"] == sigs._current_human_md_sig()
    if case.startswith("legacy"):
        meta.pop("doc_count")
    if case in ("model", "f32", "json"):
        meta["embed_model"] = "other"
    if case in ("human", "combined"):
        meta["human_md_sig"] = "older"
    if case in ("arms", "combined"):
        meta["arms_sig"] = "older"
    if case == "combined":
        meta["mapping_version"] = "old"
    calls = []

    if case in ("f32", "json"):
        from sherpa.es import embed_cache
        db = (embed_cache._embed_cache_f32_path if case == "f32" else embed_cache._embed_cache_legacy_path)("w")
        db.parent.mkdir(parents=True, exist_ok=True)
        db.touch()

    def send(url, headers, body, timeout):
        calls.append(body["input"])
        return {"data": [{"embedding": [1.] * 16, "index": 0}]}

    def req(method, path, *args, **kwargs):
        alias = base.physical_index("w")
        _read_only(method, path, alias, fs=case == "changed_size")
        name = alias + "-g1"
        if path.endswith("/_count"):
            return {"count": 0 if case == "legacy_empty" else 1}
        if path.endswith("/_mapping"):
            return {name: {"mappings": {"_meta": meta}}}
        if path.startswith("/_cat/indices/"):
            if case == "changed_size" and "store.size" in path:
                raise TimeoutError
            return [{"index": name, "store.size": str(de.GIB), "pri.store.size": str(de.GIB)}]
        if path == "/_nodes/stats/fs":
            return {"nodes": {"n": {"fs": {"total": {"available_in_bytes": 100 * de.GIB}}}}}
        pytest.fail((method, path))

    monkeypatch.setattr(llm, "post_json", send)
    monkeypatch.setattr(base, "_req", req)
    monkeypatch.setattr(de, "place_filesystems", lambda w: {
        p: de.Fs((p, "test"), 100 * de.GIB, 200 * de.GIB) for p in de.PLACES})
    result = de.estimate_now(str(tmp_path), "w")
    needs = result["needs"]
    print("SMOKE", case, result["status"], needs, calls)
    if case == "changed_size":
        with background.followup_scope(), pytest.raises(background.LowDiskStop) as stopped:
            es_publish.rebuild_space_shortfall("w")
        assert stopped.value.free_bytes is None
        assert result["status"] == "unknown"
    elif case == "legacy":
        assert result["unchanged"] and not needs["es"]
    else:
        assert needs["es"] and needs["embed"] and needs["logs"]
        assert bool(needs["derived"]) == (case in ("arms", "human", "combined"))
        assert bool(needs["neo4j"]) == (case in ("arms", "combined"))
    if case == "f32":
        assert needs["embed"] >= 2 * (16 * 4 + 700)
    if case == "json":
        assert result["status"] == "unknown"
    assert not calls


@pytest.mark.parametrize("slot", ["A", "B"])
def test_reindex_preview_uses_live_world_and_generation(slot, tmp_path, monkeypatch):
    world = "Example-42"
    other = "B" if slot == "A" else "A"
    aliases = {"A": base.physical_index(world), "B": base.physical_index("publication:B:" + world)}
    assert aliases["A"] != aliases["B"]
    alias = aliases[slot]
    name = alias + "-g1"
    monkeypatch.setenv("SHERPA_DISABLE_EMBED", "1")
    monkeypatch.setenv("SHERPA_MCP_WORLD", "Env-Decoy-7")
    monkeypatch.setenv("SHERPA_MCP_WORLD_ROOT", str(tmp_path))
    for attr in ("get_system_settings", "get_system_run_settings"):
        monkeypatch.setattr(store, attr, lambda *a, **kw: {})
    doc = tmp_path / "a.pdf"
    doc.write_bytes(b"synthetic")
    st = doc.stat()
    row = {"last_manifest": {doc.name: [st.st_mtime_ns, st.st_ctime_ns, st.st_size]}, "last_sig": "abc"}
    live = {"slot": slot, "status": "ready", "settings": {}}
    standby = dict(live, slot=other)

    def expect(w, reply):
        if w != world:
            pytest.fail(f"unexpected world {w}")
        return reply

    monkeypatch.setattr(store, "get_world", lambda w: expect(w, row))
    monkeypatch.setattr(store, "get_world_root", lambda w: expect(w, {"root_path": str(tmp_path)}))
    monkeypatch.setattr(state, "read", lambda w: expect(w, {"live": live, "standby": standby}))
    meta = dict(build._index_meta_for(world, None, False), content_sig="abc", doc_count=2)
    calls = []

    def req(method, path, *args, **kw):
        _read_only(method, path, alias)
        calls.append(path.split("?")[0])
        if path.endswith("/_mapping"):
            return {name: {"mappings": {"_meta": meta}}}
        if path.endswith("/_count"):
            return {"count": 1}
        if "store.size" in path:
            return [{"index": name, "store.size": str(40 * de.GIB)}]
        return [{"index": name}, {"index": alias + "-extra-g1"}]

    def filesystems(w):
        assert binding.current(w) == live
        return expect(w, {p: de.Fs((p, "test"), 30 * de.GIB, 400 * de.GIB) for p in de.PLACES})

    monkeypatch.setattr(base, "_req", req)
    monkeypatch.setattr(de, "place_filesystems", filesystems)
    with binding.select(world, standby):
        result = de.estimate_now(str(tmp_path), world)
        assert binding.current(world) == standby
    assert calls == [f"/{alias}/_mapping", f"/{alias}/_count", f"/_cat/indices/{alias}*", f"/_cat/indices/{name}"]
    assert result["status"] == "short" and result["es_settled_bytes"] == 40 * de.GIB
    print("SMOKE live", slot, "restored", other, "GET", calls)
