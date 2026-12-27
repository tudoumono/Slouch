"""初回の書庫展開前に、同じ置き場の必要量を合算する。"""
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate as de
from sherpa.ingest import background, initial_space
from sherpa.ingest.runs import full_run


def shared(free):
    return {p: de.Fs(("dev", 1), free, 500 * de.GIB) for p in de.PLACES}


def test_shared_boundary(caplog):
    needs = {p: (i + 1) * de.GIB for i, p in enumerate(de.PLACES)}
    free = sum(needs.values()) + 50 * de.GIB + 1
    fss = shared(free)
    initial_space.check_capacity(needs, fss)
    fss["neo4j"] = de.Fs(("dev", 1), free - 1)
    with pytest.raises(background.LowDiskStop):
        initial_space.check_capacity(needs, fss)
    fss = shared(free - 1)
    fss["neo4j"] = de.Fs(("dev", 2), needs["neo4j"])
    initial_space.check_capacity(needs, fss)
    fss["neo4j"] = de.Fs(None)
    assert de.assess(needs, fss, registration=True)["status"] == "tight"
    initial_space.check_capacity(needs, fss)
    assert "保存先の一部を確認できません" in caplog.text


def test_first_scan_stops_before_archive_or_conversion(monkeypatch):
    manifest = {"a.pdf": [1, 1, de.GIB], "b.zip": [2, 1, 1000]}
    rs = SimpleNamespace(manifest=manifest, record=lambda status, **kw: (status, kw))
    monkeypatch.setattr(full_run.run_state, "_RunState", lambda *args: rs)
    monkeypatch.setattr(full_run, "_stage_scan", lambda *args: None)
    monkeypatch.setattr(full_run, "_stage_archives", lambda *_: pytest.fail("unexpected archive"))
    monkeypatch.setattr(de.disk_estimate_dim, "embed_dim", lambda world, *, probe: (1024, True) if not probe else pytest.fail("unexpected probe"))
    monkeypatch.setattr(de, "initial_cache_linked", lambda: False)
    monkeypatch.setattr(de, "place_filesystems", lambda world: shared(15 * de.GIB))
    status, info = full_run._run_locked_body_impl("w", reflect=True, replace_row=None,
                                                  created_by="admin", initial_registration=True)
    assert status == "failed" and info["interrupted"]
    assert info["stop"]["stop_reason"] == "low_disk"


@pytest.mark.parametrize(("used", "key", "expected"), [
    (890, ("es",), "tight"),
    (880, ("es",), "ok"),
    (890, ("dev", 1), "ok"),
])
def test_possible_es_colocation(used, key, expected):
    unit = 100 * de.GIB
    needs = {"es": 5 * unit, "derived": 8 * unit, "embed": 8 * unit}
    keys = {"es": key, "derived": ("dev", 2), "embed": ("dev", 3)}
    fss = {p: de.Fs(k, (1000 - used) * unit, 1000 * unit) for p, k in keys.items()}
    assert de.assess(needs, fss)["status"] == expected


@pytest.mark.parametrize("known", [True, False])
def test_initial_shortfall_is_visible_after_stop(known):
    from sherpa.routers.ingest_messages import last_failure_message

    needs = {p: de.GIB for p in de.PLACES}
    free = sum(needs.values()) + 50 * de.GIB
    with pytest.raises(background.LowDiskStop) as caught:
        initial_space.check_capacity(needs, shared(free), dim_known=known)
    flags = background.stop_record(caught.value)["flags"]
    reasons = [flag["reason"] for flag in flags]
    text = last_failure_message("failed", reasons, [])
    assert "必要な空き" in text and "不足 0.01 GiB 未満" in text
    assert ("次元が不明" in text) == (not known)
    old = last_failure_message("failed", reasons[:1], [])
    assert last_failure_message("failed", ["initial_space:bad", reasons[0]], []) == old


def test_all_short_volumes_and_conservative_rounding():
    from sherpa.routers.ingest_messages import last_failure_message

    needs = {"derived": 10 * de.GIB + 1, "neo4j": 3 * de.GIB}
    fss = {k: de.Fs(("dev", i), de.GIB) for i, k in enumerate(de.PLACES)}
    with pytest.raises(background.LowDiskStop) as caught:
        initial_space.check_capacity(needs, fss)
    reasons = [f["reason"] for f in background.stop_record(caught.value)["flags"]]
    text = last_failure_message("failed", reasons, [])
    assert "10.01 GiB" in text and "9.01 GiB" in text
    assert all(de.PLACE_LABELS[k] in text for k in needs)


def test_shared_docker_watermark_includes_graph():
    unit = 100 * de.GIB
    docker = de.Fs(("es",), 110 * unit, 1000 * unit)
    fss = {"es": docker, "neo4j": docker, "derived": de.Fs(("dev", 1), 110 * unit, 1000 * unit)}
    assert de.assess({key: 4 * unit for key in fss}, fss)["status"] == "tight"


@pytest.mark.parametrize("synced", [False, True])
def test_manual_refresh_after_initial_stop(monkeypatch, synced):
    from contextlib import nullcontext

    from sherpa.ingest.runs import change_sync as sync

    sr = SimpleNamespace(stage_writer=SimpleNamespace(start=lambda *_: None), progress=lambda *_: None, sync_state={})
    monkeypatch.setattr(sync.unchanged_sync, "_SyncRun", lambda *_: sr)
    monkeypatch.setattr(full_run, "world_state", lambda *a, **kw: ("sig", {"a.pdf": [1, 1, 1]}))
    row = {"last_sig": "", "last_synced_at": "past" if synced else None, "last_manifest": None}
    monkeypatch.setattr(sync.store, "get_world", lambda *_: row)
    monkeypatch.setattr(sync.store, "world_lock", lambda *_: nullcontext())
    monkeypatch.setattr(sync.replace_guard, "row_for_run", lambda *_: None)
    monkeypatch.setattr(sync.embedding_choice, "fill_only", lambda: False)
    monkeypatch.setattr(sync.binding, "current", lambda *_: None)
    calls = []

    def capture(world, **kwargs):
        calls.append(kwargs["initial_registration"])
        return {"status": "failed", "ledger": 0}

    monkeypatch.setattr(full_run, "_run_locked", capture)
    sync._sync_impl("w", run_id=11)
    assert calls == [not synced]
