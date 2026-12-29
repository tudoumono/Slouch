"""止まった初回の取り込みを再開するときの容量の見積もり。変換結果と埋め込みのキャッシュは実物を作り、DB・空き・通信だけを模擬する。"""
import json
import socket
import sqlite3
import threading
from array import array
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from sherpa import auth, embed_config, store, worlds
from sherpa import disk_estimate as de
from sherpa.es import doc_chunks, embed_cache, initial_volume, rag_chunks, saved_vectors
from sherpa.ingest import (background, initial_space, jobs, replace_guard, resolve_settings, resume, resume_control,
                           resume_estimate, saved_work, source_scan)
from sherpa.ingest.derived import conv_cache
from sherpa.ingest.runs import change_sync
from sherpa.publication import binding, state
from sherpa.store import ingest_history

WORLD = "w1"
REL = "book.xlsx"
TABLE_ROWS = 100
RECORD = {"slot": "A", "id": "r1", "settings": {
    "provider": "ollama", "model": "m", "dimensions": 1024, "target": "t", "embed_table_max_rows": 20}}
COUNTS = ("inputs", "reused", "recompute")
SPACE = ("peak_bytes", "final_bytes", "free_bytes", "margin_bytes")


def _shared(free, total=2000 * de.GIB):
    return {place: de.Fs(("dev", 1), free, total) for place in de.PLACES}


@pytest.fixture
def world(monkeypatch, tmp_path):
    """原本 1 件と、その変換結果の枠を持つ、初回が未公開の資料フォルダ。"""
    root = tmp_path / "source"
    root.mkdir()
    (root / REL).write_bytes(b"synthetic" * 100)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setenv("SHERPA_OBSERVATION_DIR", str(tmp_path / "observations"))
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)

    def refuse(*_args, **_kwargs):
        raise AssertionError("試験中の通信は禁止")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(de.ocr_routes, "ocr_enabled", lambda: False)
    monkeypatch.setattr(de, "place_filesystems", lambda _world: _shared(1000 * de.GIB))
    monkeypatch.setattr(conv_cache, "_current_conv_cache_pipeline_sig", lambda: "sig")

    def world_state(_world, progress=None):
        scan = source_scan._scan_walk(root, progress)
        state = source_scan._WorldState(("sig", source_scan._manifest(scan.parts)))
        state.scan = scan
        return state

    monkeypatch.setattr(source_scan, "world_state", world_state)
    _save_conversion(root)
    with worlds.pin_world_root(WORLD, root), binding.select(WORLD, RECORD):
        yield root


def _slot():
    return conv_cache._conv_cache_slot(conv_cache._conv_cache_root_for(worlds.derived_dir(WORLD) / "md"), REL)


def _save_conversion(root):
    meta_path, content = _slot()
    for layer in ("md", "rag"):
        (content / layer).mkdir(parents=True)
    (content / "md" / f"{REL}.md").write_text("表", encoding="utf-8")
    anchors = "".join(f"<!-- chunk:c{i} -->\n品目: 部品{i}\n\n" for i in range(TABLE_ROWS))
    (content / "rag" / f"{REL}.rag.md").write_text(anchors, encoding="utf-8")
    rows = (json.dumps({"chunk_id": f"c{i}", "source_rel_path": REL, "content_type": "table_record",
                        "parent_id": "t1", "body": f"品目: 部品{i}"}, ensure_ascii=False) for i in range(TABLE_ROWS))
    (content / "rag" / f"{REL}.rag_chunks.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps({
        "key": conv_cache._conv_cache_source_key(root / REL, "sig"), "rep_delta": {},
        "files": [f"md/{REL}.md", f"rag/{REL}.rag.md", f"rag/{REL}.rag_chunks.jsonl"]}), encoding="utf-8")


def _texts(rows):
    settings = {**RECORD["settings"], "embed_table_max_rows": rows}
    with binding.select(WORLD, {**RECORD, "settings": settings}):
        records, degraded = doc_chunks._iter_doc_chunk_records(
            WORLD, {"name": REL, "state": "ok"}, _slot()[1] / "rag", rag_chunks._rag_chunk_source_exts())
    assert degraded is None
    return [text for _id, _body, text, skip in records if not skip]


def _keys(texts, dim):
    return [embed_cache._chunk_key({"provider": "ollama", "model": "m", "dim": dim}, text) for text in texts]


def _save_vectors(texts, dim):
    embed_cache._embed_cache_write_batch(WORLD, {key: array("f", [1.0] * dim) for key in _keys(texts, dim)})


def _options(**kwargs):
    found = resume_estimate.options(WORLD, rows=20, dim=1024, **kwargs)
    return {(item["rows"], item["dim"]): item for item in found}


def _counts(item):
    return tuple(item[key] for key in COUNTS)


def test_counts_each_grouping_and_dimension(world):
    _save_vectors(_texts(20)[:2], 256)
    found = _options(requested_rows=10, requested_dim=64)
    assert list(found) == [(20, 1024), (20, 256), (20, 128), (50, 256), (50, 128), (10, 64)]
    assert _counts(found[20, 1024]) == (5, 0, 5)
    assert _counts(found[20, 256]) == (5, 2, 3)
    assert _counts(found[50, 256]) == (2, 0, 2)
    assert _counts(found[10, 64]) == (10, 0, 10)
    assert all(item["allowed"] for item in found.values())
    assert found[20, 128]["peak_bytes"] < found[20, 1024]["peak_bytes"]


def test_omitted_request_uses_current_value(world):
    assert list(_options(requested_dim=512))[-1] == (20, 512)
    assert len(_options(requested_rows=50, requested_dim=128)) == 5


def test_estimate_does_not_change_saved_work(world):
    _save_vectors(_texts(20), 1024)

    def files():
        return {path: path.read_bytes() for path in worlds.derived_dir(WORLD).rglob("*")
                if path.is_file() and not path.name.endswith(("-wal", "-shm"))}

    before = files()
    assert _counts(_options()[20, 1024]) == (5, 5, 0)
    assert files() == before


def _change_source(root):
    (root / REL).write_bytes(b"changed" * 200)


def _break_chunks(_root):
    (_slot()[1] / "rag" / f"{REL}.rag_chunks.jsonl").write_text("{broken\n", encoding="utf-8")


def _drop_conversion(_root):
    _slot()[0].unlink()


@pytest.mark.parametrize("damage", [_change_source, _break_chunks, _drop_conversion])
def test_unconfirmed_source_is_unknown_not_zero(world, damage):
    _save_vectors(_texts(20), 1024)
    damage(world)
    item = _options()[20, 1024]
    assert _counts(item) == (None, None, None)
    assert item["allowed"] and item["peak_bytes"] > 0
    assert any("1件の資料は埋め込む文の数を確認できません" in text for text in item["warnings"])


def test_unreadable_vectors_are_not_reported_as_unused(world):
    _save_vectors(_texts(20), 1024)
    embed_cache._embed_cache_db_path(WORLD).write_bytes(b"not a database" * 100)
    item = _options()[20, 1024]
    assert _counts(item) == (5, None, None)
    assert any("照合できない" in text for text in item["warnings"])


def test_shared_disk_is_counted_once_with_reserve(world):
    item = _options()[20, 1024]
    assert item["free_bytes"] == 1000 * de.GIB
    assert item["margin_bytes"] == item["free_bytes"] - item["peak_bytes"] - 150 * de.GIB
    assert item["final_bytes"] < item["peak_bytes"]


def test_shortage_is_not_allowed(world, monkeypatch):
    monkeypatch.setattr(de, "place_filesystems", lambda _world: _shared(de.GIB))
    item = _options()[20, 128]
    assert not item["allowed"] and item["margin_bytes"] < 0
    assert any("不足する見込み" in text for text in item["warnings"])


@pytest.mark.parametrize("es", [
    de.Fs(None, reason="合成: 確認できない"),
    de.Fs(("es",), 11 * de.GIB, 20 * de.GIB),   # 単独なら足りるが、ほかの保存先と同じディスクなら足りない
])
def test_undecidable_space_is_unknown(world, monkeypatch, es):
    disks = {**_shared(15 * de.GIB, 20 * de.GIB), "es": es}
    monkeypatch.setattr(de, "place_filesystems", lambda _world: disks)
    item = _options()[20, 128]
    assert not item["allowed"]
    assert all(item[key] is None for key in SPACE)
    assert _counts(item) == (5, 0, 5)


def test_unknown_graph_disk_is_checked_as_shared(world, monkeypatch):
    known = _options()[20, 128]
    disks = {**_shared(1000 * de.GIB), "neo4j": de.Fs(None, reason="合成: 確認できない")}
    monkeypatch.setattr(de, "place_filesystems", lambda _world: disks)
    item = _options()[20, 128]
    assert item["allowed"] and item["margin_bytes"] == known["margin_bytes"]
    assert any(de.PLACE_LABELS["neo4j"] in text for text in item["warnings"])


def test_missing_settings_are_unknown(world, monkeypatch):
    monkeypatch.setattr(resume_estimate.state, "read", lambda _world: None)
    with binding.select(WORLD, None):
        found = _options()
    assert len(found) == 5
    assert all(not item["allowed"] and item["inputs"] is None and item["warnings"] for item in found.values())


def test_disabled_embedding_has_no_inputs(world, monkeypatch):
    monkeypatch.setenv("SHERPA_DISABLE_EMBED", "1")
    found = resume_estimate.options(WORLD, rows=20, dim=0)
    assert found[0]["dim"] == 0
    assert all(item["allowed"] and _counts(item) == (0, 0, 0) for item in found)
    assert len({item["peak_bytes"] for item in found}) == 1


@pytest.fixture
def stop_arrivals(monkeypatch):
    """要素を入れると、次の見積もりの途中で停止要求が届く。"""
    arrivals, measure = [], saved_work.SavedWork.measure

    def interrupted_measure(work, *args):
        if arrivals:
            arrivals.pop()
            background.request_stop()
        return measure(work, *args)

    monkeypatch.setattr(background, "_stop_event", threading.Event())
    monkeypatch.setattr(saved_work.SavedWork, "measure", interrupted_measure)
    background.bind_run(11)
    yield arrivals
    background.unbind_run()


def test_stop_request_is_not_replaced_by_unknown_space(world, stop_arrivals):
    stop_arrivals.append(True)
    with pytest.raises(background.StopRequested):
        _options()
    background._stop_event.clear()
    assert _options()[20, 1024]["allowed"]


@pytest.fixture
def control(world, monkeypatch):
    """容量不足で止まった初回を持つ記録。DB と、適用した後の取り込みの本体だけを模擬する。"""
    live = {**state.new_slot("A", RECORD["settings"]), "status": "ready"}
    publication = {"world": WORLD, "mode": "important", "live": live, "standby": None, "busy": False, "revision": 1}
    row = {"world_id": WORLD, "root_path": str(world), "created_at": datetime(2026, 12, 1, tzinfo=timezone.utc)}
    runs = [{"id": 10, "status": "failed", "op": "register", "payload": {},
             "extraction_snapshot": {"op": "register", "interrupted": True, "stop_reason": "low_disk"}}]
    env = SimpleNamespace(runs=runs, publication=publication, queued=[], synced=[], progress=[])

    def history(_world, limit, *, before=None):
        return deepcopy([run for run in reversed(runs) if before is None or run["id"] < before][:limit])

    def finish(run_id, *, status, extraction_snapshot, **_kw):
        next(run for run in runs if run["id"] == run_id).update(status=status, extraction_snapshot=extraction_snapshot)

    def save_resumed(_conn, _world, data, changed, _actor):
        publication["live"] = changed
        return {**data, "live": changed}

    def ingest(name, **_kw):
        env.synced.append(binding.current(name)["settings"]["embed_table_max_rows"])
        return {"changed": True, "status": "auto_published"}

    def start(payload, run_id):
        runs.append({"id": run_id, "status": "extracting", "op": "refresh", "payload": payload, "extraction_snapshot": {}})
        jobs.run_job("refresh", WORLD, payload, run_id)

    env.start = start
    for target, name, value in (
            (store, "get_world", lambda _world: dict(row)), (store, "world_lock", lambda *_a, **_kw: nullcontext()),
            (store, "_read_system_settings_fresh", dict), (store, "finish_ingest_run", finish),
            (store, "update_ingest_run_progress", lambda run_id, payload: env.progress.append((run_id, payload))),
            (ingest_history, "list_recent_run_requests", history),
            (replace_guard, "finish_run", lambda _world, run_id, **kw: finish(run_id, **kw)),
            (replace_guard, "settings_pinned", nullcontext), (resolve_settings, "pinned", lambda _world: nullcontext()),
            (state, "read", lambda _world: deepcopy(publication)), (state, "save_resumed", save_resumed),
            (state, "locked", lambda _world, **_kw: nullcontext((None, deepcopy(publication)))),
            (state, "requires_confirmation", lambda _world: False), (state, "record_update", lambda *_a, **_kw: None),
            (binding, "exclusive", lambda *_a, **_kw: nullcontext()), (auth, "auth_disabled", lambda: True),
            (embed_config, "cfg", lambda **_kw: {"provider": "ollama"}), (change_sync, "_sync_impl", ingest),
            (background, "submit", lambda _world, _op, _key, payload, **_kw: env.queued.append(payload) or (12, False))):
        monkeypatch.setattr(target, name, value)
    monkeypatch.setenv("SHERPA_TEST_DB_ISOLATED", "1")   # 取り込み後の AI 整形を登録しない
    monkeypatch.delenv("SHERPA_RESUME_INTERRUPTED", raising=False)
    return env


def test_stop_while_applying_is_resumed_at_startup(control, stop_arrivals, monkeypatch):
    token = resume_control.plan(WORLD, rows=50)["token"]
    payload = {"resume": {"rows": 50, "dim": 1024, "token": token}, "confirm_cost": True, "uid": "admin"}
    before = deepcopy(control.publication)
    stop_arrivals.append(True)
    control.start(payload, 11)
    stopped = control.runs[-1]
    snapshot = stopped["extraction_snapshot"]
    assert stopped["status"] == "failed" and snapshot["interrupted"] is True
    assert "stop_reason" not in snapshot and "flags" not in snapshot   # 空き不足で断った記録にしない
    assert control.publication == before and control.synced == []

    background._stop_event.clear()
    monkeypatch.setattr(store, "list_worlds_with_interrupted_latest_run", lambda: [
        {"world_id": WORLD, "run_id": 11, "op": snapshot["op"], "stop_reason": snapshot.get("stop_reason"),
         "payload": stopped["payload"], "delete_pending": False}])
    assert resume.resume_interrupted() == [WORLD] and control.queued == [payload]
    control.start(control.queued[0], 12)
    assert control.publication["live"]["settings"]["embed_table_max_rows"] == 50 and control.synced == [50]


@pytest.fixture
def walks(world, monkeypatch):
    """原本を歩くたびに 1 件増える。"""
    seen, walk = [], source_scan.world_state

    def world_state(name, progress=None):
        seen.append(name)
        return walk(name, progress)

    monkeypatch.setattr(source_scan, "world_state", world_state)
    return seen


def test_given_scan_gives_the_same_estimate_without_walking(world, walks):
    _save_vectors(_texts(20)[:2], 256)
    source = resume_estimate.Source.of(source_scan.world_state(WORLD))
    walks.clear()
    given = _options(requested_rows=10, requested_dim=64, source=source)
    assert walks == []
    assert given == _options(requested_rows=10, requested_dim=64) and given[20, 1024]["allowed"]
    assert walks == [WORLD]


def test_each_confirmation_walks_exactly_once(world, control, walks):
    def asked():
        return {"rows": 50, "dim": 1024, "token": resume_control.plan(WORLD, rows=50)["token"]}

    change = asked()
    assert len(walks) == 1
    assert asked() == change and len(walks) == 2             # 前の要求の結果を使わない
    assert resume_control.accept(WORLD, **change) == change and len(walks) == 3
    control.start({"resume": change, "confirm_cost": True, "uid": "admin"}, 11)
    assert len(walks) == 4 and control.synced == [50]        # 受付の結果を実行に使わない


def test_source_changed_after_the_scan_is_refused_at_accept(world, control, walks, monkeypatch):
    walk = source_scan.world_state

    def signed(name, progress=None):
        found = walk(name, progress)
        result = source_scan._WorldState((source_scan._sig(found.scan.parts), found[1]))
        result.scan = found.scan
        return result

    monkeypatch.setattr(source_scan, "world_state", signed)
    token = resume_control.plan(WORLD, rows=50)["token"]
    _change_source(world)
    with pytest.raises(resume_control.Refused) as caught:
        resume_control.accept(WORLD, 50, 1024, token)
    assert caught.value.code == "stale" and len(walks) == 2


def _move_root(root, _source):
    root.rename(root.with_name("moved"))


def _link_root(root, _source):
    moved = root.with_name("moved")
    root.rename(moved)
    root.symlink_to(moved, target_is_directory=True)


def _incomplete(_root, source):
    source.scan.walk = replace(source.scan.walk, complete=False)


def _not_walked(_root, source):
    source.scan.walk = replace(source.scan.walk, walked=False)


def _no_scan(_root, source):
    source.scan = None


def _unreadable_file(_root, source):
    source[1][REL] = [None, None, None]


@pytest.mark.parametrize("damage", [_move_root, _link_root, _incomplete, _not_walked, _no_scan, _unreadable_file])
def test_unusable_given_scan_allows_nothing(world, walks, damage):
    source = source_scan.world_state(WORLD)
    damage(world, source)
    found = _options(source=resume_estimate.Source.of(source))
    assert len(walks) == 1 and len(found) == 5
    assert all(not item["allowed"] and item["peak_bytes"] is None and item["warnings"] for item in found.values())


def test_given_scan_of_another_root_allows_nothing(world, walks):
    source = resume_estimate.Source.of(source_scan.world_state(WORLD))
    other = world.with_name("other")
    other.mkdir()
    with worlds.pin_world_root(WORLD, other):
        assert not any(item["allowed"] for item in _options(source=source).values())
    assert len(walks) == 1 and _options(source=source)[20, 1024]["allowed"]


@pytest.fixture
def work_done(monkeypatch):
    """変換結果を読んだ回数・埋め込みを照合した次元・空きと比べた回数。処理は実物を通す。"""
    done = SimpleNamespace(reads=0, dims=[], spaces=0)
    read, count, assess = doc_chunks._iter_doc_chunk_records, saved_vectors.SavedVectors.count, de.assess

    def counted_read(*args, **kwargs):
        done.reads += 1
        return read(*args, **kwargs)

    def counted_count(saved, texts, dim):
        done.dims.append(dim)
        return count(saved, texts, dim)

    def counted_assess(*args, **kwargs):
        done.spaces += 1
        return assess(*args, **kwargs)

    monkeypatch.setattr(doc_chunks, "_iter_doc_chunk_records", counted_read)
    monkeypatch.setattr(saved_vectors.SavedVectors, "count", counted_count)
    monkeypatch.setattr(de, "assess", counted_assess)
    return done


@pytest.mark.parametrize("choice", [(20, 1024), (50, 256), (10, 64)])
def test_selected_condition_matches_the_full_estimate_with_less_work(world, work_done, choice):
    _save_vectors(_texts(20)[:2], 1024)
    _save_vectors(_texts(50)[:1], 256)
    work_done.reads = 0
    everything = _options(requested_rows=10, requested_dim=64)
    assert (work_done.reads, set(work_done.dims), work_done.spaces) == (3, {1024, 256, 128, 64}, 6)

    work_done.reads, work_done.dims, work_done.spaces = 0, [], 0
    assert _options(requested_rows=10, requested_dim=64, selected=choice) == {choice: everything[choice]}
    assert (work_done.reads, set(work_done.dims), work_done.spaces) == (1, {choice[1]}, 1)


def test_condition_that_was_not_shown_is_not_estimated(world, walks, work_done):
    assert _options(selected=(10, 64)) == {}
    assert walks == [] and (work_done.reads, work_done.spaces) == (0, 0)


def test_source_facts_do_not_keep_the_file_listing(world):
    state = source_scan.world_state(WORLD)
    assert state.scan.walk.files and state.scan.parts
    source = resume_estimate.Source.of(state)
    assert vars(source) == {"sig": "sig", "manifest": state[1], "complete": True, "root": world.resolve()}


def test_accept_and_worker_compare_space_only_for_the_chosen_condition(world, control, work_done):
    change = {"rows": 50, "dim": 1024, "token": resume_control.plan(WORLD, rows=50)["token"]}
    assert work_done.spaces == 6
    assert resume_control.accept(WORLD, **change) == change and work_done.spaces == 7
    control.start({"resume": change, "confirm_cost": True, "uid": "admin"}, 11)
    assert work_done.spaces == 8 and control.synced == [50]


def test_accept_uses_the_current_space_of_the_chosen_condition(world, control, monkeypatch):
    view = resume_control.plan(WORLD, rows=50)
    chosen = next(item for item in view["options"] if (item["rows"], item["dim"]) == (50, 1024))
    enough = chosen["free_bytes"] - chosen["margin_bytes"]
    monkeypatch.setattr(de, "place_filesystems", lambda _world: _shared(enough))
    assert resume_control.accept(WORLD, 50, 1024, view["token"])["rows"] == 50
    monkeypatch.setattr(de, "place_filesystems", lambda _world: _shared(enough - 1))
    with pytest.raises(resume_control.Refused) as caught:
        resume_control.accept(WORLD, 50, 1024, view["token"])
    assert caught.value.code == "no_space"


def _checked_needs(monkeypatch, root):
    seen = []
    monkeypatch.setattr(initial_space, "check_capacity", lambda needs, *_args, **_kwargs: seen.append(needs))
    initial_space.check_registration(WORLD, source_scan.world_state(WORLD)[1], root)
    return seen[0]


def test_registration_check_excludes_saved_work(world, monkeypatch):
    first = _checked_needs(monkeypatch, world)
    _save_vectors(_texts(20), 1024)
    resumed = _checked_needs(monkeypatch, world)
    assert resumed["embed"] < first["embed"]
    _drop_conversion(world)
    converted_again = _checked_needs(monkeypatch, world)
    assert resumed["embed"] < converted_again["embed"]
    assert resumed["es"] == first["es"] >= converted_again["es"]   # 索引は毎回作り直すので、保存済みの分を引かない


def test_registration_check_and_options_agree(world, monkeypatch):
    _save_vectors(_texts(20)[:3], 1024)
    item = _options()[20, 1024]
    assert item["peak_bytes"] == sum(_checked_needs(monkeypatch, world).values())


def _adjust(dim=256):
    manifest = {REL: (0, 0, 1000)}
    needs = de.manifest_needs(manifest, dim)
    return initial_volume.adjust(WORLD, [{"name": REL, "state": "ok"}], None, frozenset(), manifest, dim, needs)


@pytest.fixture
def fixed_records(world, monkeypatch):
    texts = [f"text {i}" for i in range(200)]
    records = [(str(i), {"text": text}, text, False) for i, text in enumerate(texts)]
    monkeypatch.setattr(doc_chunks, "_iter_doc_chunk_records", lambda *_args, **_kwargs: (iter(records), None))
    return texts


def test_staged_check_keeps_room_for_missing_vectors(fixed_records):
    row = de._cache_row_bytes(256)
    everything = _adjust()
    _save_vectors(fixed_records[:150], 256)
    resumed = _adjust()
    assert resumed["embed"] == everything["embed"] - 150 * row + 150 * saved_vectors.KEY_COPY_BYTES
    assert resumed["embed"] >= 50 * row
    assert resumed["es"] == everything["es"]


def test_repeated_text_is_deducted_once(fixed_records, monkeypatch):
    same = [(str(i), {"text": "same"}, "same", False) for i in range(200)]
    monkeypatch.setattr(doc_chunks, "_iter_doc_chunk_records", lambda *_args, **_kwargs: (iter(same), None))
    everything = _adjust()
    _save_vectors(["same"], 256)
    resumed = _adjust()
    assert everything["embed"] - resumed["embed"] == de._cache_row_bytes(256) - saved_vectors.KEY_COPY_BYTES


def test_old_float_cache_is_estimated_at_its_own_row_size(fixed_records):
    path = embed_cache._embed_cache_f32_path(WORLD)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("CREATE TABLE kv2 (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        conn.executemany("INSERT INTO kv2 VALUES (?, ?)",
                         [(key, array("f", [1.0] * 256).tobytes()) for key in _keys(fixed_records[:50], 256)])
    conn.close()
    resumed = _adjust()
    assert resumed["embed"] >= 150 * de._append_row_bytes(WORLD, 256)
    assert not embed_cache._embed_cache_i8_path(WORLD).exists()
