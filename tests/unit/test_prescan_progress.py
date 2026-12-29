"""本走査の前と初回の容量の確認で、原本を読む前に作業名が出て、読み取りが止まれば更新時刻も止まることを確かめる。
原本の走査・見積もり・依頼の実行は実物を通し、DB・空き・通信と、取り込みの後段だけを模擬する。"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from test_resume_estimate import REL, WORLD, control, world  # noqa: F401  (control・world は fixture)

from sherpa import scope_infer, store
from sherpa.ingest import background, initial_space, jobs, prescan, resolve_settings, resource_meter, resume_control, source_scan, substage
from sherpa.ingest.runs import full_run, reconvert_one, run_state, stage_progress
from sherpa.publication import manifest, state
from sherpa.routers.world_admin import base

LIST = "原本の一覧を確認しています"
EXCEL = "Excel の行数を確認しています"
FOUND = "前回の読み取り結果を確認しています"
COUNTED = "前回の結果から使える分を数えています"


@pytest.fixture(autouse=True)
def _clean_substage():
    substage.unbind()
    yield
    substage.unbind()


def _shape(payload):
    return payload["stage"], payload["done"], payload["total"], payload.get("step_label")


def _resume_payload():
    token = resume_control.plan(WORLD, rows=50)["token"]
    return {"resume": {"rows": 50, "dim": 1024, "token": token}, "confirm_cost": True, "uid": "admin"}


# ---- 書く間隔 ----

def test_counts_are_thinned_and_new_work_is_written_at_once(monkeypatch):
    clock, written = [100.0], []
    monkeypatch.setattr(prescan, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    with prescan.reporting(lambda label, done: written.append((label, done))):
        for _ in prescan.counted("甲", range(1000)):
            clock[0] += 0.01                         # 全部で 10 秒
        assert written[0] == ("甲", 0) and len(written) <= 3
        clock[0] += prescan.WRITE_MIN_SEC
        size = len(written)
        prescan.report("甲", 1000)
        prescan.report("甲", 1000)
        assert len(written) <= size + 1              # 件数が同じなら、時間が過ぎても書かない
        prescan.report("甲")                         # 同じ作業名の 2 回目
        prescan.report("乙")
        assert written[-2:] == [("甲", 0), ("乙", 0)]


def test_nothing_is_reported_without_a_writer_items_or_after_close():
    assert prescan.counter("甲") is None
    assert list(prescan.counted("甲", "ab")) == ["a", "b"]
    written = []
    with prescan.reporting(lambda *item: written.append(item)):
        assert list(prescan.counted("甲", [])) == []
        prescan.close()
        prescan.report("甲", 1)
        assert prescan.counter("甲") is None
    assert written == []


# ---- 条件を変えた再開 ----

def test_resume_names_the_work_before_reading_sources(control, monkeypatch):  # noqa: F811
    payload = _resume_payload()
    assert control.progress == []                    # 見積もりの API は、取り込みの回に書かない
    before_walk, walk = [], source_scan.world_state

    def world_state(name, progress=None):
        before_walk.append([_shape(item) for _run, item in control.progress])
        return walk(name, progress)

    monkeypatch.setattr(source_scan, "world_state", world_state)
    control.start(payload, 11)

    assert before_walk[0] == [("scanning", 0, None, LIST)]
    assert {run_id for run_id, _item in control.progress} == {11}
    written = [_shape(item) for _run, item in control.progress]
    assert written == [("scanning", 0, None, label) for label in (LIST, EXCEL, FOUND, COUNTED)]
    assert control.synced == [50]
    shown = base._plain_progress(control.progress[0][1])
    assert (shown["stage_label"], shown["step_label"]) == ("フォルダを確認中", LIST)


def test_failed_progress_write_does_not_stop_the_resume(control, monkeypatch):  # noqa: F811
    def refuse(*_args):
        raise RuntimeError("合成: 書けない")

    payload = _resume_payload()
    monkeypatch.setattr(store, "update_ingest_run_progress", refuse)
    control.start(payload, 11)
    assert control.synced == [50]


# ---- 公開済みの原本との照合 ----

def test_recheck_before_reconvert_is_shown_until_the_run_starts(control, monkeypatch):  # noqa: F811
    control.publication["live"]["sig"] = "sig"
    for target, name, value in (
            (state, "files", lambda *_args: {}), (manifest, "reading_conditions", lambda *_args: "access"),
            (store, "audit", lambda *_args, **_kw: None)):
        monkeypatch.setattr(target, name, value)

    def reconvert(name, rel, *, run_id):
        stage_progress.StageClock(name, run_id, what="再変換", extra={"rel": rel}).enter("office_md")
        manifest.scan(name)                          # 取り込みが始まった後の照合は、段の表示を上書きしない
        return {"status": "failed"}

    monkeypatch.setattr(reconvert_one, "reconvert", reconvert)
    jobs.run_job("reconvert", WORLD, {"rel": REL, "uid": "admin"}, 12)

    written = [item for _run, item in control.progress]
    assert [_shape(item) for item in written] == [
        ("scanning", 0, None, "原本の一覧を確認中"), ("scanning", 0, None, "原本を確認中"), ("office_md", None, None, None)]
    assert all(item["rel"] == REL for item in written)


# ---- 初回の容量の確認 ----

@pytest.fixture
def registration(world, monkeypatch):  # noqa: F811
    """初回の取り込みを、書庫の展開の直前で止める。"""
    written = []
    for target, name, value in (
            (store, "update_ingest_run_progress", lambda _run, item: written.append(dict(item))),
            (store, "update_ingest_run_snapshot", lambda *_args: None),
            (resolve_settings, "signature_of", lambda _world: ""),
            (initial_space, "check_capacity", lambda *_args, **_kw: None),
            (run_state._RunState, "record", lambda _self, status, **_kw: {"status": status})):
        monkeypatch.setattr(target, name, value)

    def stop(_rs):
        raise background.LowDiskStop(1)

    monkeypatch.setattr(full_run, "_stage_archives", stop)

    def start():
        mark = stage_progress._stage_writer_mark()
        try:
            with scope_infer.walk_reuse_scope():
                return full_run._run_locked_body_impl(
                    WORLD, replace_row=None, reflect=True, created_by="test", run_id=7, initial_registration=True)
        finally:
            resource_meter.end()
            stage_progress._close_stage_writers(mark)

    return SimpleNamespace(start=start, written=written)


def test_first_space_check_is_named_and_scan_count_returns(registration):
    assert registration.start() == {"status": "failed"}
    assert [_shape(item) for item in registration.written] == [
        ("scanning", None, None, None), ("scanning", 1, None, None),
        ("scanning", 0, None, EXCEL), ("scanning", 0, None, FOUND), ("scanning", 0, None, COUNTED),
        ("scanning", 1, None, None)]


def test_update_time_stops_while_the_source_does_not_answer(registration, monkeypatch):
    """共有フォルダの応答が無い間は、小さな段の見張りが動いていても書かない。応答が戻れば続きを書く。"""
    monkeypatch.setattr(substage, "HEARTBEAT_SEC", 0.05)
    waited = []

    def no_answer(*_args):
        before = [dict(item) for item in registration.written]
        time.sleep(0.3)
        waited.append((before, [dict(item) for item in registration.written]))

    monkeypatch.setattr(initial_space, "_read_checked", no_answer)
    registration.start()

    (before, after), = waited
    assert _shape(before[-1]) == ("scanning", 0, None, EXCEL)
    assert after == before
    assert _shape(registration.written[-1]) == ("scanning", 1, None, None)
