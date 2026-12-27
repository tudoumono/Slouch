"""OCR の後追い: 1 区切りの進め方・送る前の確認・管理用の入口（DB と通信は偽物に替える）。"""
from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from psycopg.errors import LockNotAvailable

from sherpa import infinity_recovery, store
from sherpa.es import ocr_index, ocr_index_guard
from sherpa.ingest import ingest_worker, ocr_followup, ocr_followup_summary
from sherpa.ingest import ocr_followup_outcome as outcome
from sherpa.ingest import ocr_followup_target as target
from sherpa.store import ocr_followup as stored

WORLD = "w1"
HASH = "sha256:" + "a" * 64
PUBLISHED = "sha256:" + "b" * 64


class _Stop(Exception):
    pass


class _LowDisk(_Stop):
    pass


def _row(rel="a.pdf", attempts=1, world=WORLD, published=PUBLISHED, saved_only=False):
    return {"world": world, "generation": "g1", "source_rel_path": rel, "source_content_hash": HASH,
            "publication_hash": published, "job": target.job_id("g1", rel, published), "attempts": attempts,
            "saved_only": saved_only}


def _left(status, *, stops=False, attempts=1):
    return {**_row("left.pdf", attempts=attempts), "status": status, "stops": stops}


class _Rows:
    """`published` は公開の記録にある文書の名前。`unrecorded` が引いた位置を `scans` に残す。"""

    def __init__(self, queue=(), left=(), held=True, published=()):
        self.queue, self.left, self.held, self.published = list(queue), list(left), held, sorted(published)
        self.finished, self.scans, self.recorded, self.pruned, self.forgotten = [], [], [], [], []
        self.forget_calls = 0

    def forget_unregistered(self):
        self.forget_calls += 1
        return 0

    @contextmanager
    def exclusive(self, _world):
        yield self.held

    def unrecorded(self, _world, _generation, *, after, limit):
        self.scans.append(after)
        return [{"source_rel_path": rel, "source_content_hash": HASH, "published_hash": PUBLISHED}
                for rel in self.published if rel > after and rel not in self.recorded][:limit]

    def record(self, world, _generation, documents):
        for doc in documents:
            self.recorded.append(doc["source_rel_path"])
            self.queue.append(_row(doc["source_rel_path"], world=world, published=doc["published_hash"]))

    def prune(self, world, generation, *, keep=()):
        self.pruned.append((world, generation, list(keep)))

    def forget(self, row):
        self.forgotten.append(row["source_rel_path"])

    def unsettled(self, _world, _generation):
        return self.left

    def has_due(self, world, _generation):
        return any(row["world"] == world for row in self.queue)

    def claim(self, world, _generation):
        for index, row in enumerate(self.queue):
            if row["world"] == world:
                return self.queue.pop(index)
        return None

    def finish(self, row, **values):
        self.finished.append((row["source_rel_path"], values))
        return True

    def held_streak(self, _world, _generation, *, ignore):
        count = 0
        for _rel, values in self.finished:
            if values["status"] == "done":
                count = 0
            elif values["status"] == "held" and values["reason"] not in ignore:
                count += 1
        return count


def _published(_world, generation, rel, *, published=PUBLISHED):
    return {"source_rel_path": rel, "source_content_hash": HASH, "published_hash": published,
            "job": target.job_id(generation, rel, published)}


@pytest.fixture
def run(monkeypatch):
    """`run(rows, sync)` で 1 区切りを進める。返り値は (次までの秒数, これまでに送った文書)。続けて呼ぶと、返した秒数だけ時計が進む。"""
    sent = []
    clock = [0.0]
    monkeypatch.setattr(ocr_followup, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    monkeypatch.setattr(ocr_followup, "_rounds", ocr_followup._Rounds(last=""))
    monkeypatch.setattr(target.text_kind, "is_sensitive_doc_id", lambda rel: rel.startswith("secret"))
    monkeypatch.setattr(infinity_recovery, "request_manual_retry",
                        lambda _job: pytest.fail("自動の巡回が手動待ちを解いた"))

    def _run(rows, sync=None, *, recovery=None, refusal=None, check=None, should_stop=lambda: False,
             worlds=(WORLD,), opening=lambda _world: None, current=_published):
        def _sync(world, rel, job, saved_only):
            sent.append((world, rel, job, saved_only))
            return sync(rel) if callable(sync) else sync

        @contextmanager
        def _opened(world):
            opening(world)
            yield {"id": "g1", "settings": {}}, ["g0"]

        monkeypatch.setattr(ocr_followup, "rows", rows)
        monkeypatch.setattr(ocr_followup, "background", SimpleNamespace(
            followup_scope=nullcontext, raise_if_stop_requested=lambda: None, LowDiskStop=_LowDisk, StopRequested=_Stop))
        monkeypatch.setattr(ocr_followup, "_sync_document", _sync)
        monkeypatch.setattr(ocr_followup, "_recovery_status", lambda _job: recovery or {})
        monkeypatch.setattr(target, "registered_worlds", lambda: list(worlds))
        monkeypatch.setattr(target, "opened", _opened)
        monkeypatch.setattr(target, "published_document", current)
        monkeypatch.setattr(target, "check_sending", check or (lambda _world, _live: None))
        monkeypatch.setattr(target, "document_refusal",
                            lambda _world, row: refusal(row) if callable(refusal) else refusal)
        seconds = ocr_followup.run_pass(should_stop=should_stop, on_start=lambda _world: None)
        clock[0] += seconds
        return seconds, sent

    return _run


def _done(_rel=None):
    return {"state": "done", "reason": "", "indexed": 2, "bytes_added": 30}


def test_reflects_documents(run):
    rows = _Rows([_row("a.pdf"), _row("b.pdf")])
    seconds, sent = run(rows, _done)
    assert [item[1] for item in sent] == ["a.pdf", "b.pdf"]
    assert sent[0][2] == target.job_id("g1", "a.pdf", PUBLISHED)
    assert [(rel, values["status"], values["bytes_added"]) for rel, values in rows.finished] == [
        ("a.pdf", "done", 30), ("b.pdf", "done", 30)]
    assert seconds == ocr_followup.IDLE_SEC


def test_published_documents_are_added_only_when_the_queue_is_empty(run, monkeypatch):
    monkeypatch.setattr(ocr_followup, "PAGE", 10)
    names = [f"{n:02}.pdf" for n in range(12)]
    rows = _Rows(published=names)
    assert run(rows, _done)[0] == ocr_followup.NEXT_SEC
    assert run(rows, _done)[0] == ocr_followup.NEXT_SEC
    assert rows.scans == [""] and rows.pruned == []
    seconds, sent = run(rows, _done)
    assert rows.scans == ["", "09.pdf"]
    assert [item[1] for item in sent] == names
    assert rows.pruned == [(WORLD, "g1", ["g0"])]
    assert seconds == ocr_followup.IDLE_SEC
    # 最後まで見たら最初へ戻り、前に見た位置より前の新しい公開も拾う
    rows.published.insert(0, "00-new.pdf")
    _seconds, sent = run(rows, _done)
    assert rows.scans[2] == "" and sent[-1][1] == "00-new.pdf"


def test_queue_drained_before_the_last_page_continues_soon(run, monkeypatch):
    monkeypatch.setattr(ocr_followup, "PAGE", 2)
    rows = _Rows(published=["a.pdf", "b.pdf", "c.pdf"])
    assert run(rows, _done)[0] == ocr_followup.NEXT_SEC
    seconds, sent = run(rows, _done)
    assert [item[1] for item in sent] == ["a.pdf", "b.pdf", "c.pdf"]
    assert seconds == ocr_followup.IDLE_SEC


def test_page_of_sensitive_documents_does_not_hide_the_rest(run, monkeypatch):
    monkeypatch.setattr(ocr_followup, "PAGE", 2)
    rows = _Rows(published=["secret1.pdf", "secret2.pdf", "z.pdf"])
    _seconds, sent = run(rows, _done)
    assert rows.scans == ["", "secret2.pdf"]
    assert [item[1] for item in sent] == ["z.pdf"]


def test_worlds_take_turns(run):
    worlds = ("w1", "w2")
    rows = _Rows([_row(f"{n}.pdf", world=world) for world in worlds for n in range(ocr_followup.BATCH + 2)])
    _seconds, sent = run(rows, _done, worlds=worlds)
    assert {item[0] for item in sent} == {"w1"}
    run(rows, _done, worlds=worlds)
    assert [item[0] for item in sent] == ["w1"] * ocr_followup.BATCH + ["w2"] * ocr_followup.BATCH
    seconds, sent = run(rows, _done, worlds=worlds)
    assert [item[0] for item in sent[-4:]] == ["w1", "w1", "w2", "w2"]
    assert seconds == ocr_followup.IDLE_SEC
    assert rows.forget_calls == 1


@pytest.mark.parametrize("error", [target.NotReady("publication_busy"), RuntimeError("db")])
def test_blocked_world_rests_without_stopping_the_others(run, error):
    opened = []

    def _opening(world):
        opened.append(world)
        if world == "w1":
            raise error

    rows = _Rows([_row(f"{n}.pdf", world="w2") for n in range(ocr_followup.BATCH + 1)])
    seconds, sent = run(rows, _done, worlds=("w1", "w2"), opening=_opening)
    assert {item[0] for item in sent} == {"w2"} and seconds == ocr_followup.NEXT_SEC
    seconds, sent = run(rows, _done, worlds=("w1", "w2"), opening=_opening)
    assert opened == ["w1", "w2", "w2"] and len(sent) == ocr_followup.BATCH + 1
    assert seconds == ocr_followup.IDLE_SEC


def test_permission_is_checked_for_each_world(run):
    def _check(world, _live):
        if world == "w1":
            raise target.NotReady("embedding_not_allowed")

    rows = _Rows([_row(world="w1"), _row(world="w2")])
    _seconds, sent = run(rows, _done, worlds=("w1", "w2"), check=_check)
    assert [item[0] for item in sent] == ["w2"]
    assert [row["world"] for row in rows.queue] == ["w1"]


def test_changed_publication_is_renewed_without_a_full_scan(run):
    rows = _Rows([_row()])
    _seconds, sent = run(
        rows, _done, refusal=lambda row: "publication_changed" if row["publication_hash"] == PUBLISHED else None,
        current=lambda *args: _published(*args, published=HASH))
    assert [item[2] for item in sent] == [target.job_id("g1", "a.pdf", HASH)]
    assert rows.recorded == ["a.pdf"] and rows.scans == []


def test_withdrawn_publication_is_forgotten(run):
    rows = _Rows([_row()])
    _seconds, sent = run(rows, _done, refusal="publication_changed", current=lambda *_args: None)
    assert sent == [] and rows.forgotten == ["a.pdf"]


@pytest.mark.parametrize("status", ["manual", "waiting"])
def test_stopped_row_holds_other_documents_until_its_publication_moves(run, status):
    rows = _Rows([_row()], left=[_left(status, stops=True)])
    seconds, sent = run(rows, _done)
    assert sent == [] and seconds == ocr_followup.IDLE_SEC
    _seconds, sent = run(rows, _done, current=lambda *_args: None)
    assert rows.forgotten == ["left.pdf"] and len(sent) == 1


def test_infinity_wait_stops_the_batch(run):
    rows = _Rows([_row("a.pdf"), _row("b.pdf")])
    seconds, sent = run(rows, {"state": "held", "reason": "infinity_waiting", "indexed": 0, "bytes_added": 0},
                        recovery={"state": "waiting", "reason": "unreachable", "next_at": 4_000_000_000.0})
    assert [item[1] for item in sent] == ["a.pdf"] and len(rows.queue) == 1
    assert seconds == ocr_followup.IDLE_SEC


def _held(reason, **marks):
    return {"state": "held", "reason": reason, "indexed": 0, "bytes_added": 0, **marks}


@pytest.mark.parametrize("attempts, status", [(1, "waiting"), (outcome.MAX_WAITS, "manual")])
def test_transient_failure_stops_before_the_next_document(run, attempts, status):
    rows = _Rows([_row("a.pdf", attempts=attempts), _row("b.pdf")])
    seconds, sent = run(rows, _held("es_unavailable", recheck=True))
    assert [item[1] for item in sent] == ["a.pdf"] and seconds == ocr_followup.IDLE_SEC
    assert [(rel, values["status"]) for rel, values in rows.finished] == [("a.pdf", status)]


def test_environment_trouble_does_not_hold_every_document(run):
    rows = _Rows([_row(f"{n}.pdf") for n in range(ocr_followup.BATCH)])
    run(rows, _held("insufficient_space"))
    seconds, sent = run(rows, _done)
    assert [values["status"] for _rel, values in rows.finished] == ["held"] * outcome.HELD_STREAK
    assert len(sent) == outcome.HELD_STREAK and seconds == ocr_followup.IDLE_SEC


def test_holds_of_single_documents_do_not_stop_the_others(run):
    rows = _Rows([_row(f"{n}.pdf") for n in range(4)])
    _seconds, sent = run(rows, _held("ocr_marker_conflict"))
    assert len(sent) == 4
    rows = _Rows([_row(f"{n}.pdf") for n in range(4)])
    run(rows, lambda rel: _done() if rel == "1.pdf" else _held("embedding_incomplete"))
    assert [values["status"] for _rel, values in rows.finished] == ["held", "done", "held", "held"]


def test_possible_paid_send_is_remembered_until_the_document_ends(run):
    rows = _Rows([_row()])
    run(rows, _held("world_busy", recheck=True, sent=True))
    assert rows.finished[0][1]["saved_only"] is True
    # 送る前に止まった回を挟んでも、目印を落とさない
    rows = _Rows([_row(saved_only=True)])
    _seconds, sent = run(rows, _held("es_unavailable", recheck=True))
    assert sent[-1][3] is True and rows.finished[0][1]["saved_only"] is True
    rows = _Rows([_row(saved_only=True)])
    run(rows, _done)
    assert rows.finished[0][1]["saved_only"] is False


def test_interrupted_row_is_not_sent_again(run):
    rows = _Rows(left=[_left("running")])
    run(rows, _done)
    assert (rows.finished[0][1]["status"], rows.finished[0][1]["saved_only"]) == ("pending", True)


def test_one_pass_is_bounded(run):
    rows = _Rows([_row(f"{n}.pdf") for n in range(ocr_followup.BATCH + 2)])
    seconds, sent = run(rows, _done)
    assert len(sent) == ocr_followup.BATCH
    assert seconds == ocr_followup.NEXT_SEC


def test_ordinary_ingest_goes_first(run):
    rows = _Rows([_row()])
    _seconds, sent = run(rows, _done, should_stop=lambda: True)
    assert sent == [] and len(rows.queue) == 1


def test_another_process_is_running(run):
    rows = _Rows([_row()], held=False)
    _seconds, sent = run(rows, _done)
    assert sent == [] and rows.scans == []


def test_nothing_is_sent_without_permission(run):
    def _deny(_world, _live):
        raise target.NotReady("embedding_not_allowed")

    rows = _Rows([_row()])
    seconds, sent = run(rows, _done, check=_deny)
    assert sent == [] and rows.finished == []
    assert seconds == ocr_followup.BLOCKED_SEC


def test_changed_source_is_held_without_sending(run):
    rows = _Rows([_row()])
    _seconds, sent = run(rows, _done, refusal="source_changed")
    assert sent == []
    assert rows.finished[0][1]["status"] == "held" and rows.finished[0][1]["refund"]


def test_infinity_wait_keeps_its_next_time(run):
    later = 4_000_000_000.0
    rows = _Rows([_row()])
    run(rows, {"state": "failed", "reason": "timeout", "indexed": 0, "bytes_added": 0},
        recovery={"state": "waiting", "reason": "unreachable", "next_at": later})
    assert (rows.finished[0][1]["status"], rows.finished[0][1]["next_at"]) == ("waiting", later)


@pytest.mark.parametrize("error, status, refund", [
    (_LowDisk(), "held", False), (_Stop(), "pending", True), (ValueError("本文を含む文"), "pending", False)])
def test_exceptions_do_not_leave_the_row_running(run, error, status, refund):
    def _raise(_rel):
        raise error

    rows = _Rows([_row()])
    run(rows, _raise)
    values = rows.finished[0][1]
    assert (values["status"], values["refund"]) == (status, refund)
    assert "本文" not in values["reason"]


def test_missing_module_is_not_a_document_failure(run):
    def _raise(_rel):
        raise ImportError("sherpa.es.ocr_index")

    rows = _Rows([_row()])
    with pytest.raises(ImportError):
        run(rows, _raise)
    assert rows.finished[0][1]["refund"]


def test_interrupted_row_is_settled_before_new_work(run):
    rows = _Rows(left=[_left("running", attempts=3)])
    _seconds, sent = run(rows, _done)
    assert sent == []
    assert (rows.finished[0][1]["status"], rows.finished[0][1]["reason"]) == ("failed", "interrupted")


def test_job_depends_on_generation_document_and_publication():
    base = target.job_id("g1", "a.pdf", PUBLISHED)
    assert base.startswith("ocr:") and len(base) == 4 + 64
    assert len({base, target.job_id("g2", "a.pdf", PUBLISHED), target.job_id("g1", "b.pdf", PUBLISHED),
                target.job_id("g1", "a.pdf", HASH)}) == 4


def _patch_document(monkeypatch, *, available=True, current=None, evidence=HASH):
    state = {"published_seq": 3, "change_seq": 3, "published_hash": PUBLISHED, "source_content_hash": HASH}
    monkeypatch.setattr(target.text_kind, "is_sensitive_doc_id", lambda rel: rel.startswith("secret"))
    monkeypatch.setattr(target.sources, "document_available", lambda _world, _rel: available)
    monkeypatch.setattr(target.ocr_documents, "publication_state", lambda _world, _rel: {**state, **(current or {})})
    monkeypatch.setattr(target.ocr_text_sync, "current_content_hash", lambda _world, _rel: evidence)


@pytest.mark.parametrize("rel, options, expected", [
    ("a.pdf", {}, None),
    ("secret.pdf", {}, "sensitive_source"),
    ("a.pdf", {"available": False}, "source_changed"),
    ("a.pdf", {"current": {"change_seq": 4}}, "publication_changed"),
    ("a.pdf", {"current": {"published_hash": HASH}}, "publication_changed"),
    ("a.pdf", {"evidence": None}, "derived_mismatch"),
])
def test_document_is_checked_against_publication_and_source(monkeypatch, rel, options, expected):
    _patch_document(monkeypatch, **options)
    assert target.document_refusal(WORLD, _row(rel)) == expected


def test_sensitive_documents_are_not_listed(monkeypatch):
    _patch_document(monkeypatch)
    listed = target.with_jobs("g1", [
        {"source_rel_path": rel, "source_content_hash": HASH, "published_hash": PUBLISHED}
        for rel in ("a.pdf", "secret.pdf")])
    assert [(doc["source_rel_path"], doc["job"]) for doc in listed] == [
        ("a.pdf", target.job_id("g1", "a.pdf", PUBLISHED))]


@pytest.mark.parametrize("rel, current, listed", [
    ("a.pdf", {}, True), ("secret.pdf", {}, False), ("a.pdf", {"change_seq": 4}, False),
    ("a.pdf", {"published_hash": None}, False), ("a.pdf", {"source_content_hash": None}, False)])
def test_only_finished_publication_is_a_target(monkeypatch, rel, current, listed):
    _patch_document(monkeypatch, current={"source_rel_path": rel, **current})
    assert (target.published_document(WORLD, "g1", rel) is not None) is listed


def test_every_registered_world_is_a_target(monkeypatch):
    monkeypatch.setattr(target.store, "list_worlds_db", lambda: [{"world_id": "w1"}, {"world_id": "w2"}])
    assert target.registered_worlds() == ["w1", "w2"]


@pytest.mark.parametrize("data, reason", [
    (None, "publication_missing"),
    ({"busy": True, "live": {"id": "g1", "status": "ready"}}, "publication_busy"),
    ({"busy": False, "live": {"id": "g1", "status": "failed"}}, "publication_busy"),
])
def test_unpublished_data_is_not_opened(monkeypatch, data, reason):
    monkeypatch.setattr(target.state, "read", lambda _world: data)
    with pytest.raises(target.NotReady) as caught, target.opened(WORLD):
        pass
    assert caught.value.reason == reason


def test_switch_during_open_is_refused(monkeypatch):
    answers = [{"busy": False, "live": {"id": name, "status": "ready"}} for name in ("g1", "g2")]
    monkeypatch.setattr(target.state, "read", lambda _world: answers.pop(0))
    monkeypatch.setattr(target.binding, "bind", lambda _world, _live: nullcontext())
    with pytest.raises(target.NotReady) as caught, target.opened(WORLD):
        pass
    assert caught.value.reason == "publication_changed"


def test_admin_entrances_without_publication(monkeypatch):
    monkeypatch.setattr(ocr_followup.state, "read", lambda _world: None)
    assert ocr_followup.summary(WORLD) == {"state": "none", "reason": "publication_missing", "pending": 0, "failed": 0,
                                           "done": 0, "bytes_added": 0}
    assert ocr_followup.retry(WORLD) == 0


def _group(status, documents, reason=None):
    return {"status": status, "reason": reason, "documents": documents}


def test_summary_counts_groups_and_reports_the_common_reason():
    groups = [_group("done", 7, ""), _group("failed", 1, "timeout"), _group("failed", 3, "invalid_result")]
    options = {"excluded": 0, "bytes_added": 90, "blocked": None}
    assert ocr_followup_summary.summarize(groups, **options) == {
        "state": "failed", "reason": "invalid_result", "pending": 0, "failed": 4, "done": 7, "bytes_added": 90}
    waiting = ocr_followup_summary.summarize([*groups, _group(None, 2)], **{**options, "blocked": "publication_busy"})
    assert (waiting["state"], waiting["reason"], waiting["pending"]) == ("held", "publication_busy", 2)


def _summary(monkeypatch, groups, names):
    monkeypatch.setattr(ocr_followup.state, "read", lambda _world: {
        "busy": False, "live": {"id": "g1", "status": "ready", "slot": "A", "settings": {}}})
    monkeypatch.setattr(target, "sending_refusal", lambda _world, _live: None)
    monkeypatch.setattr(target.text_kind, "is_sensitive_doc_id", lambda rel: rel.startswith("secret"))
    rows = _Rows(published=names)
    rows.tally = lambda _world, _generation: groups
    rows.bytes_added = lambda _world, _generation: 5
    monkeypatch.setattr(ocr_followup, "rows", rows)
    return ocr_followup.summary(WORLD), rows


def test_summary_does_not_wait_for_sensitive_documents(monkeypatch):
    found, _rows = _summary(monkeypatch, [_group("done", 3, ""), _group(None, 1)], ["secret.pdf"])
    assert (found["state"], found["pending"], found["done"], found["bytes_added"]) == ("done", 0, 3, 5)
    assert _summary(monkeypatch, [_group(None, 1)], ["secret.pdf"])[0]["state"] == "none"


def test_summary_reads_no_document_when_all_are_recorded(monkeypatch):
    found, rows = _summary(monkeypatch, [_group("done", 100_000, "")], [])
    assert found["done"] == 100_000 and rows.scans == []


def _patch_retry(monkeypatch, left, answer):
    """管理者の再開で呼ばれたものを、順に残す。"""
    calls = []

    def _request(job):
        calls.append(("allow", job))
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _unsettled(world, generation):
        calls.append(("unsettled", world, generation))
        return left

    def _retry(world, generation):
        calls.append(("retry", world, generation))
        return 7

    monkeypatch.setattr(ocr_followup.state, "read", lambda _world: {"live": {"id": "g1"}, "standby": {"id": "g0"}})
    monkeypatch.setattr(infinity_recovery, "request_manual_retry", _request)
    monkeypatch.setattr(ocr_followup, "rows", SimpleNamespace(unsettled=_unsettled, retry=_retry))
    return calls


@pytest.mark.parametrize("accepted", [True, False])
def test_retry_allows_one_check_for_manual_rows_of_the_live_generation(monkeypatch, accepted):
    left = [{**_row(f"{status}.pdf"), "status": status, "stops": status != "running"}
            for status in ("manual", "running", "waiting")]
    calls = _patch_retry(monkeypatch, left, accepted)
    assert ocr_followup.retry(WORLD) == 7
    assert calls == [("unsettled", WORLD, "g1"), ("allow", target.job_id("g1", "manual.pdf", PUBLISHED)),
                     ("retry", WORLD, "g1")]


def test_retry_leaves_rows_stopped_when_the_permission_is_not_saved(monkeypatch):
    calls = _patch_retry(monkeypatch, [_left("manual", stops=True)], RuntimeError("db"))
    with pytest.raises(RuntimeError):
        ocr_followup.retry(WORLD)
    assert [call[0] for call in calls] == ["unsettled", "allow"]


@pytest.mark.parametrize("queued, claimants", [((1, 0), []), ((0, 1), []), ((0, 0), ["ingest:other"])])
def test_worker_yields_to_ordinary_ingest(monkeypatch, queued, claimants):
    called = []
    monkeypatch.setattr(ingest_worker.store, "count_queued_runs", lambda _version: queued)
    monkeypatch.setattr(ingest_worker.store, "list_claimants_of_extracting_runs", lambda: claimants)
    monkeypatch.setattr(ocr_followup, "run_pass", lambda **_options: called.append(1))
    assert ingest_worker._ocr_followup_pass("v", SimpleNamespace()) == ocr_followup.IDLE_SEC
    assert called == []


@pytest.mark.parametrize("saved_only", [True, False])
def test_saved_only_mark_is_kept_in_the_row_but_not_in_the_reason(monkeypatch, saved_only):
    saved = {}

    class _Connection:
        def execute(self, sql, params):
            if "SET status=%s" in sql:
                saved["reason"] = params[1]
            return SimpleNamespace(fetchone=lambda: {**_row(), "reason": saved["reason"]})

    monkeypatch.setattr(stored, "_ensure", lambda: None)
    monkeypatch.setattr(stored, "_connect", lambda: nullcontext(_Connection()))
    assert stored.finish(_row(), status="waiting", reason="world_busy", saved_only=saved_only)
    claimed = stored.claim(WORLD, "g1")
    assert (claimed["reason"], claimed["saved_only"]) == ("world_busy", saved_only)


@pytest.fixture
def sync(monkeypatch):
    """`sync(...)` で文書 1 件を反映する。`halts` は止める段階とその理由。`modes` に、埋め込みを呼んだときの送信の扱いを残す。"""
    modes = []

    def _sync(*, provider="openai", saved_only=False, busy=False, missing=False, **halts):
        mode = ["send"]

        def _step(name, value=None):
            def _call(*_args, **_options):
                if name in halts:
                    raise ocr_index_guard.Halt(ocr_index_guard.HELD, halts[name])
                return value
            return _call

        @contextmanager
        def _selected(choice):
            mode[0] = choice
            yield
            mode[0] = "send"

        def _embed(_world, texts, _ec, *, job, recheck):
            recheck()
            modes.append(mode[0])
            if missing:
                raise ocr_index_guard.Halt(
                    ocr_index_guard.HELD, "embedding_deferred" if mode[0] == "defer" else "embedding_incomplete")
            return [[0.1]] * len(texts)

        @contextmanager
        def _lock(_world, *, timeout_ms):
            if busy:
                raise LockNotAvailable()
            yield

        found = SimpleNamespace(name="idx", meta={"ingest_no": 1})
        snapshot = SimpleNamespace(content_sig="sig", published_hash="b")
        monkeypatch.setattr(ocr_index.base, "available", lambda: True)
        monkeypatch.setattr(ocr_index.ocr_index_guard, "check", lambda *_args, **_options: snapshot)
        monkeypatch.setattr(ocr_index.ocr_index_guard, "require_space", _step("space"))
        monkeypatch.setattr(ocr_index.ocr_index_store, "locate", _step("locate", found))
        monkeypatch.setattr(ocr_index.ocr_index_store, "body_texts", lambda *_args: [])
        monkeypatch.setattr(ocr_index.ocr_index_store, "existing",
                            lambda *_args, **_options: SimpleNamespace(complete=frozenset()))
        monkeypatch.setattr(ocr_index.ocr_index_store, "apply", _step("write", 30))
        monkeypatch.setattr(ocr_index.ocr_index_chunks, "build_ocr_chunks",
                            lambda *_args, **_options: [SimpleNamespace(id="ocrchunk:1", text="x", body={})])
        monkeypatch.setattr(ocr_index.ocr_index_vectors, "destination", lambda _meta: {"provider": provider, "dim": 1})
        monkeypatch.setattr(ocr_index.ocr_index_vectors, "embed", _embed)
        monkeypatch.setattr(ocr_index, "embedding_choice", SimpleNamespace(selected=_selected))
        monkeypatch.setattr(store, "world_lock", _lock)
        result = ocr_index.sync_document(WORLD, "a.pdf", job="ocr:1", saved_only=saved_only)
        return result, modes

    return _sync


@pytest.mark.parametrize("options, reason, recheck, sent", [
    ({"locate": "es_unreachable"}, "es_unreachable", True, False),
    ({"space": "space_unknown"}, "space_unknown", True, False),
    ({"space": "insufficient_space"}, "insufficient_space", False, False),
    ({"locate": "index_stale"}, "index_stale", False, False),
    ({"busy": True}, "world_busy", True, True),
    ({"busy": True, "provider": "infinity"}, "world_busy", True, False),
    ({"missing": True}, "embedding_incomplete", False, True),
    ({"write": "search_failed"}, "search_failed", False, True),
])
def test_only_failures_before_writing_may_be_rechecked(sync, options, reason, recheck, sent):
    result, _modes = sync(**options)
    assert (result["state"], result["reason"]) == ("held", reason)
    assert (result.get("recheck", False), result.get("sent", False)) == (recheck, sent)


def test_saved_only_run_never_sends(sync):
    assert sync(saved_only=True) == ({"state": "done", "reason": "", "indexed": 1, "bytes_added": 30}, ["defer"])
    result, modes = sync(saved_only=True, missing=True)
    assert (result["state"], result["reason"]) == ("held", "embedding_result_unknown")
    assert "recheck" not in result and modes == ["defer", "defer"]


def test_saved_only_does_not_limit_the_self_hosted_provider(sync):
    assert sync(saved_only=True, provider="infinity")[1] == ["send"]


def test_worker_survives_a_failed_pass(monkeypatch):
    def _raise(**_options):
        raise RuntimeError("db")

    monkeypatch.setattr(ingest_worker.store, "count_queued_runs", lambda _version: (0, 0))
    monkeypatch.setattr(ingest_worker.store, "list_claimants_of_extracting_runs", list)
    monkeypatch.setattr(ocr_followup, "run_pass", _raise)
    assert ingest_worker._ocr_followup_pass("v", SimpleNamespace()) == ocr_followup.BLOCKED_SEC
