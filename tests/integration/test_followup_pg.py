"""OCR の後追いの行（`ocr_followups`）を実 PostgreSQL で確かめる。一時的に作った DB 専用。

守ること: 資料フォルダの登録か後追いの行が既にある DB では、スキーマにも触らずに skip する
（`forget_unregistered` は資料フォルダを絞らずに消すため）。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from sherpa import embedding_choice, infinity_recovery
from sherpa.es import ocr_index
from sherpa.ingest import ocr_followup
from sherpa.ingest import ocr_followup_target as target
from sherpa.store import ocr_followup as rows
from sherpa.store.ocr_documents import _lock_connection, record_publication
from tests.integration._followup_pg_support import (
    _CONTENT,
    _CONTENT_NEW,
    _PUBLISHED,
    _PUBLISHED_NEW,
    GEN1,
    GEN2,
    GEN3,
    _all,
    _change_jobs,
    _doc,
    _docs,
    _held,
    _isolate_sending,
    _make_due,
    _publish,
    _refill,
    _statuses,
    _Stop,
    _stub_index,
    _unpublish,
    temporary_worlds,
)

pytestmark = pytest.mark.slow


@pytest.fixture
def make_world():
    with temporary_worlds() as make:
        yield make


@pytest.fixture
def world(make_world) -> str:
    return make_world()


@pytest.fixture(autouse=True)
def _fresh_rounds(monkeypatch):
    monkeypatch.setattr(ocr_followup, "_rounds", ocr_followup._Rounds(last=""))


@pytest.fixture
def advance(monkeypatch):
    """`advance(world)` で 1 区切りを進め、(次までの秒数, 反映を呼んだ文書) を返す。
    行と公開の記録は実 DB を使い、送信・原本・送信の許可・接続先の復旧の状態だけを差し替える。
    `saved_only` は、新しい送信を許さずに呼ばれるはずの文書。ほかの文書は、送信を許して呼ばれたことを毎回確かめる。
    `results` は文書ごとの戻り値か、送出する例外か、`(job, saved_only)` で呼ぶ関数（無い文書は反映できたことにする）。
    """
    _isolate_sending(monkeypatch)

    def _advance(world: str, generation: str = GEN1, *, standby=(), saved_only=(),
                 results=None) -> tuple[float, list[str]]:
        calls: list[tuple[str, bool]] = []
        stop = threading.Event()

        def _sync(_world, rel, job, only_saved):
            calls.append((rel, only_saved))
            result = (results or {}).get(rel, {"state": "done", "reason": "", "indexed": 1, "bytes_added": 1})
            if isinstance(result, Exception):
                if isinstance(result, _Stop):
                    stop.set()                                             # 停止要求の後は、実際の巡回と同じく次へ進まない
                raise result
            return result(job, only_saved) if callable(result) else result

        monkeypatch.setattr(ocr_followup, "_sync_document", _sync)
        seconds = ocr_followup._advance(world, {"id": generation, "settings": {}}, list(standby),
                                        stop.is_set, lambda _world: None)
        assert calls == [(rel, rel in saved_only) for rel, _ in calls]
        assert set(saved_only) <= {rel for rel, _ in calls}
        return seconds, [rel for rel, _ in calls]

    return _advance


def _claim(world: str, rel: str, generation: str = GEN1) -> dict:
    row = rows.claim(world, generation)
    assert row is not None and row["source_rel_path"] == rel
    return row


# ---- 行の追加・照合 ----

def test_record_creates_pending_rows_and_leaves_unchanged_rows_alone(world):
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    assert {(row["status"], row["attempts"], row["reason"]) for row in _all(world).values()} == {("pending", 0, "")}
    assert {rel: row["job"] for rel, row in _all(world).items()} == {
        doc["source_rel_path"]: doc["job"] for doc in _docs("a.xlsx", "b.xlsx")}

    assert rows.finish(_claim(world, "a.xlsx"), status="done", reason="", indexed=3, bytes_added=10)
    _claim(world, "b.xlsx")
    before = _all(world)
    assert rows.unrecorded(world, GEN1, after="", limit=10) == []
    _refill(world)
    rows.record(world, GEN1, _docs("a.xlsx", "b.xlsx"))

    assert _all(world) == before
    assert _statuses(world) == {"a.xlsx": "done", "b.xlsx": "running"}


@pytest.mark.parametrize("changed", [
    pytest.param({"published": _PUBLISHED_NEW}, id="publication"),
    pytest.param({"content": _CONTENT_NEW}, id="content"),
])
def test_refill_restarts_only_the_changed_document(world, changed):
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    for rel in ("a.xlsx", "b.xlsx"):
        assert rows.finish(_claim(world, rel), status="done", reason="", indexed=3, bytes_added=10)
    before = _all(world)

    _publish(world, "a.xlsx", **changed)
    assert [doc["source_rel_path"] for doc in rows.unrecorded(world, GEN1, after="", limit=10)] == ["a.xlsx"]
    _refill(world)

    renewed = _doc("a.xlsx", **changed)
    after = _all(world)
    row = after["a.xlsx"]
    assert (row["status"], row["reason"], row["attempts"], row["indexed"]) == ("pending", "", 0, 0)
    assert (row["job"], row["source_content_hash"], row["publication_hash"]) == (
        renewed["job"], renewed["source_content_hash"], renewed["published_hash"])
    assert row["bytes_added"] == 10                                       # 増えた量の累計は引き継ぐ
    assert after["b.xlsx"] == before["b.xlsx"]


def test_refill_removes_documents_that_are_no_longer_published(make_world):
    world, other = make_world(), make_world()
    for name in (world, other):
        _publish(name, "a.xlsx", "b.xlsx")
        _refill(name)

    _unpublish(world, "a.xlsx")
    _refill(world)
    assert set(_all(world)) == {"b.xlsx"}
    _unpublish(world, "b.xlsx")
    _refill(world)
    assert _all(world) == {}
    assert set(_all(other)) == {"a.xlsx", "b.xlsx"}


def test_refill_continues_from_the_last_page_and_prunes_at_the_end(world, monkeypatch):
    monkeypatch.setattr(ocr_followup, "PAGE", 2)
    rows.record(world, GEN1, _docs("gone.xlsx"))
    _publish(world, "a.xlsx", "b.xlsx", "c.xlsx")

    _refill(world)
    assert set(_all(world)) == {"a.xlsx", "b.xlsx", "gone.xlsx"}
    _refill(world)
    assert set(_all(world)) == {"a.xlsx", "b.xlsx", "c.xlsx"}


# ---- 世代変更 ----

def test_generation_change_starts_over_and_keeps_only_the_standby_generation(world):
    _publish(world, "a.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="done", reason="")
    first = _all(world, GEN1)

    _refill(world, GEN2, standby=[GEN1])
    assert _all(world, GEN1) == first
    assert _statuses(world, GEN2) == {"a.xlsx": "pending"}
    assert _all(world, GEN2)["a.xlsx"]["job"] != first["a.xlsx"]["job"]

    _refill(world, GEN1, standby=[GEN2])                                   # 切り戻しても、済んだ文書を送り直さない
    assert _all(world, GEN1) == first and not rows.has_due(world, GEN1)

    _refill(world, GEN3, standby=[GEN1])
    assert _all(world, GEN2) == {}
    assert _all(world, GEN1) == first and _statuses(world, GEN3) == {"a.xlsx": "pending"}


def test_finish_after_the_generation_was_removed_writes_nothing(world):
    _publish(world, "a.xlsx")
    _refill(world)
    old = _claim(world, "a.xlsx")
    _refill(world, GEN2)

    assert rows.finish(old, status="done", reason="") is False
    assert _all(world, GEN1) == {}
    assert _statuses(world, GEN2) == {"a.xlsx": "pending"}


def test_stopped_generation_does_not_stop_another_generation(world, advance):
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="manual", reason="manual_required")
    _refill(world, GEN2, standby=[GEN1])

    assert advance(world, GEN1, standby=[GEN2]) == (ocr_followup.IDLE_SEC, [])
    assert _statuses(world, GEN1) == {"a.xlsx": "manual", "b.xlsx": "pending"}
    assert advance(world, GEN2, standby=[GEN1])[1] == ["a.xlsx", "b.xlsx"]


# ---- claim / finish ----

def test_claim_takes_one_document_at_a_time_until_none_is_left(world):
    rels = [f"{index:02d}.xlsx" for index in range(5)]
    rows.record(world, GEN1, _docs(*rels))
    for count, rel in enumerate(rels, start=1):
        row = _claim(world, rel)
        assert (row["status"], row["attempts"]) == ("running", 1)
        assert list(_statuses(world).values()).count("running") == count   # 返した 1 件のほかを実行中にしない
    assert not rows.has_due(world, GEN1)
    assert rows.claim(world, GEN1) is None


def test_finish_records_the_result_once(world):
    _publish(world, "a.xlsx", "b.xlsx")
    rows.record(world, GEN1, _docs("a.xlsx"))
    row = _claim(world, "a.xlsx")
    assert rows.finish(row, status="done", reason="", indexed=4, bytes_added=120) is True
    assert rows.finish(row, status="failed", reason="late", bytes_added=999) is False

    saved = _all(world)["a.xlsx"]
    assert (saved["status"], saved["reason"], saved["indexed"], saved["bytes_added"]) == ("done", "", 4, 120)
    assert (saved["job"], saved["source_content_hash"]) == (row["job"], _CONTENT)
    assert {(group["status"], group["reason"], group["documents"]) for group in rows.tally(world, GEN1)} == {
        ("done", "", 1), (None, None, 1)}                                  # 行の無い公開済みの文書も数える
    assert rows.bytes_added(world, GEN1) == 120
    assert not rows.has_due(world, GEN1)


def test_tally_counts_documents_with_and_without_the_saved_only_mark_together(world):
    _publish(world, "a.xlsx", "b.xlsx", "c.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="pending", reason="retry", saved_only=True)
    assert rows.finish(_claim(world, "b.xlsx"), status="pending", reason="retry")
    assert rows.finish(_claim(world, "c.xlsx"), status="waiting", reason="recovering", saved_only=True)

    assert {rel: row["reason"] for rel, row in _all(world).items()} == {
        "a.xlsx": "saved_only:retry", "b.xlsx": "retry", "c.xlsx": "saved_only:recovering"}
    groups = [(group["status"], group["reason"], group["documents"]) for group in rows.tally(world, GEN1)]
    assert sorted(groups) == [("pending", "retry", 2), ("waiting", "recovering", 1)]
    assert [(row["reason"], row["saved_only"]) for row in rows.unsettled(world, GEN1)] == [("recovering", True)]


def test_held_streak_counts_only_environment_holds_after_the_last_success(world):
    rows.record(world, GEN1, _docs(*(f"{index}.xlsx" for index in range(6))))
    seen = []
    for index, (status, reason) in enumerate([
            ("held", "low_disk"), ("done", ""), ("held", "source_changed"), ("held", "low_disk"),
            ("held", "embedding_result_unknown"), ("held", "embedding_failed")]):
        assert rows.finish(_claim(world, f"{index}.xlsx"), status=status, reason=reason)
        seen.append(rows.held_streak(world, GEN1, ignore=ocr_followup.outcome.DOCUMENT_REASONS))
    assert seen == [1, 0, 0, 1, 1, 2]
    assert rows.held_streak(world, GEN2, ignore=()) == 0


def test_finish_refund_returns_the_attempt_and_bytes_accumulate(world):
    rows.record(world, GEN1, _docs("a.xlsx"))
    assert rows.finish(_claim(world, "a.xlsx"), status="pending", reason="stop_requested", bytes_added=5, refund=True)
    assert _all(world)["a.xlsx"]["attempts"] == 0

    again = _claim(world, "a.xlsx")
    assert again["attempts"] == 1
    assert rows.finish(again, status="pending", reason="retry", bytes_added=7)
    saved = _all(world)["a.xlsx"]
    assert (saved["attempts"], saved["bytes_added"]) == (1, 12)


# ---- 復帰 ----

def test_interrupted_document_is_settled_and_resumed_with_its_attempt_counted(world, advance):
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    _claim(world, "a.xlsx")                                                # 結果を書かずにプロセスが終わった
    _refill(world)

    left = rows.unsettled(world, GEN1)
    assert [(row["source_rel_path"], row["status"], row["attempts"], row["stops"]) for row in left] == [
        ("a.xlsx", "running", 1, False)]
    assert advance(world)[1] == ["b.xlsx"]                                 # 間隔を空けるので、同じ回では送り直さない
    saved = _all(world)["a.xlsx"]
    assert (saved["status"], saved["reason"], saved["attempts"]) == ("pending", "saved_only:interrupted", 1)
    assert rows.unsettled(world, GEN1) == []

    _make_due(world, "a.xlsx")
    assert advance(world, saved_only=["a.xlsx"])[1] == ["a.xlsx"]          # 送ったかもしれないので、保存済みの分だけで進める
    saved = _all(world)["a.xlsx"]
    assert (saved["status"], saved["reason"], saved["attempts"]) == ("done", "", 2)


def test_repeated_interruptions_never_allow_sending_until_an_administrator_retries(world, advance):
    _publish(world, "a.xlsx")
    _refill(world)
    for attempt, status in enumerate(("pending", "pending", "failed"), start=1):
        row = _claim(world, "a.xlsx")                                      # 結果を書かずにプロセスが終わった
        assert (row["attempts"], row["saved_only"]) == (attempt, attempt > 1)
        assert advance(world) == (ocr_followup.IDLE_SEC, [])
        assert _statuses(world) == {"a.xlsx": status}
        _make_due(world, "a.xlsx")
    assert _all(world)["a.xlsx"]["reason"] == "interrupted"
    assert advance(world) == (ocr_followup.IDLE_SEC, [])

    assert rows.retry(world, GEN1) == 1
    assert advance(world)[1] == ["a.xlsx"]
    assert _statuses(world) == {"a.xlsx": "done"}


def test_unknown_result_stays_saved_only_through_later_unsent_attempts(world, advance):
    _publish(world, "a.xlsx")
    _refill(world)
    assert advance(world, results={"a.xlsx": RuntimeError("connection")})[1] == ["a.xlsx"]
    row = _all(world)["a.xlsx"]
    assert (row["status"], row["reason"], row["attempts"]) == ("pending", "saved_only:error:RuntimeError", 1)

    _make_due(world, "a.xlsx")
    busy = {"a.xlsx": _held("es_busy", recheck=True, sent=False)}
    assert advance(world, saved_only=["a.xlsx"], results=busy)[1] == ["a.xlsx"]
    row = _all(world)["a.xlsx"]
    assert (row["status"], row["reason"], row["attempts"]) == ("waiting", "saved_only:es_busy", 2)

    _make_due(world, "a.xlsx")
    assert advance(world, saved_only=["a.xlsx"], results={"a.xlsx": _Stop()})[1] == ["a.xlsx"]
    row = _all(world)["a.xlsx"]
    assert (row["status"], row["reason"], row["attempts"]) == ("pending", "saved_only:stop_requested", 2)

    assert advance(world, saved_only=["a.xlsx"])[1] == ["a.xlsx"]
    row = _all(world)["a.xlsx"]
    assert (row["status"], row["reason"], row["attempts"]) == ("done", "", 3)


def test_new_publication_allows_sending_again(world, advance):
    _publish(world, "a.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="pending", reason="interrupted", saved_only=True)
    _publish(world, "a.xlsx", published=_PUBLISHED_NEW)
    _refill(world)
    assert _all(world)["a.xlsx"]["reason"] == ""
    assert advance(world)[1] == ["a.xlsx"]


def test_waiting_document_stops_the_others_and_goes_first_when_due(world, advance):
    _publish(world, "a.xlsx", "b.xlsx", "c.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="done", reason="")
    assert rows.finish(_claim(world, "b.xlsx"), status="pending", reason="")
    assert rows.finish(_claim(world, "c.xlsx"), status="waiting", reason="recovering", next_at=time.time() + 3600)

    before = _all(world)
    assert [(row["source_rel_path"], row["stops"]) for row in rows.unsettled(world, GEN1)] == [("c.xlsx", True)]
    assert advance(world) == (ocr_followup.IDLE_SEC, [])
    assert _all(world) == before

    _make_due(world, "b.xlsx", hours=2)                                    # 時刻の順だけなら b が先になる並びにする
    _make_due(world, "c.xlsx")
    assert [(row["source_rel_path"], row["stops"]) for row in rows.unsettled(world, GEN1)] == [("c.xlsx", False)]
    assert advance(world)[1] == ["c.xlsx", "b.xlsx"]
    assert _all(world)["c.xlsx"]["attempts"] == 2


# ---- 競合 ----

def test_exclusive_is_held_by_one_connection_per_world(make_world):
    world, other = make_world(), make_world()
    with rows.exclusive(world) as first:
        assert first is True
        with rows.exclusive(world) as second:
            assert second is False
        with rows.exclusive(other) as unrelated:
            assert unrelated is True

    deadline = time.monotonic() + 5                                        # 切断した接続の lock は、サーバー側で少し遅れて外れる
    while True:
        with rows.exclusive(world) as again:
            if again:
                break
        assert time.monotonic() < deadline, "lock が外れない"
        time.sleep(0.05)


def test_claim_skips_a_row_locked_by_another_connection(world):
    rows.record(world, GEN1, _docs("a.xlsx", "b.xlsx"))
    with _lock_connection() as connection, connection.transaction():
        connection.execute("SELECT 1 FROM public.ocr_followups WHERE world=%s AND generation=%s "
                           "AND source_rel_path='a.xlsx' FOR UPDATE", (world, GEN1))
        _claim(world, "b.xlsx")
        assert rows.claim(world, GEN1) is None
    _claim(world, "a.xlsx")


def test_concurrent_claims_never_return_the_same_document(world):
    workers = 4
    rows.record(world, GEN1, _docs(*(f"{index:02d}.xlsx" for index in range(12))))
    barrier = threading.Barrier(workers, timeout=30)

    def take(_index: int) -> dict | None:
        barrier.wait()
        return rows.claim(world, GEN1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        taken = list(pool.map(take, range(workers)))

    assert all(row is not None for row in taken)
    names = {row["source_rel_path"] for row in taken}
    assert len(names) == workers
    assert {rel for rel, status in _statuses(world).items() if status == "running"} == names


def test_late_finish_of_an_earlier_attempt_does_not_touch_the_current_one(world):
    rows.record(world, GEN1, _docs("a.xlsx"))
    first = _claim(world, "a.xlsx")
    assert rows.finish(first, status="waiting", reason="interrupted")
    second = _claim(world, "a.xlsx")

    assert rows.finish(first, status="done", reason="", bytes_added=50) is False
    saved = _all(world)["a.xlsx"]
    assert (saved["status"], saved["attempts"], saved["bytes_added"]) == ("running", 2, 0)
    assert rows.finish(second, status="done", reason="") is True


def test_late_finish_of_an_old_publication_does_not_touch_the_new_one(world):
    rows.record(world, GEN1, _docs("a.xlsx"))
    old = _claim(world, "a.xlsx")
    renewed = _doc("a.xlsx", published=_PUBLISHED_NEW)
    rows.record(world, GEN1, [renewed])
    current = _claim(world, "a.xlsx")                                      # 試行回数は同じ 1 で、job だけが違う
    assert (current["attempts"], current["job"]) == (old["attempts"], renewed["job"])

    assert rows.finish(old, status="done", reason="") is False
    assert _statuses(world) == {"a.xlsx": "running"}
    assert rows.finish(current, status="done", reason="") is True


# ---- 削除 ----

def test_forget_unregistered_removes_only_rows_without_a_registered_world(make_world, tmp_path):
    registered, removed = make_world(), make_world()
    with rows._connect() as connection:
        connection.execute("INSERT INTO public.worlds (world_id, root_path) VALUES (%s,%s)",
                           (registered, str(tmp_path / "source")))
    for name in (registered, removed):
        rows.record(name, GEN1, _docs("a.xlsx"))
    before = _all(registered)

    assert rows.forget_unregistered() == 1
    assert _all(removed) == {} and _all(registered) == before

    with rows._connect() as connection:
        connection.execute("DELETE FROM public.worlds WHERE world_id=%s", (registered,))
    assert rows.forget_unregistered() == 1
    assert _all(registered) == {}


def test_only_currently_published_documents_become_rows(world):
    _publish(world, "docs/a.xlsx", "docs/b.xlsx")
    _change_jobs(world, "docs/b.xlsx")
    _refill(world)
    assert set(_all(world)) == {"docs/a.xlsx"}

    _unpublish(world, "docs/a.xlsx")
    _publish(world, "docs/b.xlsx", published=_PUBLISHED_NEW)
    _refill(world)
    assert {rel: row["publication_hash"] for rel, row in _all(world).items()} == {"docs/b.xlsx": _PUBLISHED_NEW}


def test_claimed_document_is_refused_when_its_source_or_publication_changed(world, monkeypatch):
    """原本の有無と派生の中身は差し替え、公開の記録との突き合わせだけを実 DB で確かめる。"""
    source = {"available": True}
    monkeypatch.setattr(target, "sources", SimpleNamespace(document_available=lambda _world, _rel: source["available"]))
    monkeypatch.setattr(target, "ocr_text_sync", SimpleNamespace(current_content_hash=lambda _world, _rel: _CONTENT))
    rel = "docs/a.xlsx"
    _publish(world, rel)
    _refill(world)
    row = _claim(world, rel)
    assert target.document_refusal(world, row) is None

    source["available"] = False
    assert target.document_refusal(world, row) == "source_changed"
    source["available"] = True
    _change_jobs(world, rel)
    assert target.document_refusal(world, row) == "publication_changed"
    _publish(world, rel, published=_PUBLISHED_NEW)
    assert target.document_refusal(world, row) == "publication_changed"
    _unpublish(world, rel)
    assert target.document_refusal(world, row) == "publication_changed"


@pytest.mark.parametrize("sent", [False, True], ids=["before-send", "after-send"])
def test_document_unpublished_during_sync_resumes_after_the_same_publication(world, advance, monkeypatch, sent):
    """公開の確かめと `sync_document` の流れは実物を使い、原本・ES・埋め込みの送信だけを差し替える。"""
    rel = "a.xlsx"
    sends, applied = [], []
    _stub_index(monkeypatch, rel, applied)

    def _embed(_world, texts, _ec, *, job, recheck):
        recheck()
        if not embedding_choice.deferred():
            sends.append(job)
            if sent:
                _change_jobs(world, rel)                                   # 送った後、索引へ書く前に公開待ちへ変わる
        return [[1.0]] * len(texts)

    monkeypatch.setattr(ocr_index.ocr_index_vectors, "embed", _embed)

    def _sync(job, only_saved):
        return ocr_index.sync_document(world, rel, job=job, saved_only=only_saved)

    def _interrupted(job, only_saved):
        if not sent:
            _change_jobs(world, rel)                                       # claim の後、最初の確かめの前に公開待ちへ変わる
        return _sync(job, only_saved)

    _publish(world, rel)
    _refill(world)
    assert advance(world, results={rel: _interrupted})[1] == [rel]
    row = _all(world)[rel]
    assert (row["status"], row["reason"], row["attempts"]) == (
        "pending", "saved_only:ocr_not_published" if sent else "ocr_not_published", 1)
    assert (len(sends), applied) == (int(sent), [])

    _make_due(world, rel)
    assert advance(world) == (ocr_followup.IDLE_SEC, [])                   # 公開が済むまでは、時刻が来ても取らない
    assert _all(world)[rel]["attempts"] == 1

    assert record_publication(world, rel, change_seq=2, published_hash=_PUBLISHED, failed_inputs=0)
    assert advance(world, saved_only=[rel] if sent else [], results={rel: _sync})[1] == [rel]
    row = _all(world)[rel]
    assert (row["status"], row["reason"], row["attempts"]) == ("done", "", 2)
    assert (len(sends), applied) == (1, [rel])                             # 送った後に止まった文書を、もう一度送らない


def test_unpublished_during_sync_is_held_at_the_limit_without_stopping_the_others(world, advance):
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    limit = ocr_followup.outcome.MAX_WAITS
    with rows._connect() as connection:
        connection.execute("UPDATE public.ocr_followups SET attempts=%s WHERE world=%s AND source_rel_path='a.xlsx'",
                           (limit - 1, world))
    assert sorted(advance(world, results={"a.xlsx": _held("ocr_not_published")})[1]) == ["a.xlsx", "b.xlsx"]
    row = _all(world)["a.xlsx"]
    assert (row["status"], row["reason"], row["attempts"]) == ("held", "ocr_not_published", limit)
    assert _statuses(world)["b.xlsx"] == "done"
    assert advance(world) == (ocr_followup.IDLE_SEC, [])


# ---- 権限による保留・再開 ----

def test_held_document_waits_for_retry_without_stopping_the_others(world, advance):
    documents = _docs("a.xlsx", "b.xlsx")
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="held", reason="embedding_not_allowed")
    assert advance(world)[1] == ["b.xlsx"]

    assert advance(world) == (ocr_followup.IDLE_SEC, [])                   # 同じ公開のままなら、保留は自動で解けない
    assert not rows.has_due(world, GEN1) and rows.claim(world, GEN1) is None
    assert {row["job"]: (row["status"], row["reason"]) for row in _all(world).values()} == {
        documents[0]["job"]: ("held", "embedding_not_allowed"), documents[1]["job"]: ("done", "")}

    assert rows.retry(world, GEN1) == 1
    saved = _all(world)["a.xlsx"]
    assert (saved["status"], saved["reason"], saved["attempts"]) == ("pending", "", 0)
    assert _claim(world, "a.xlsx")["attempts"] == 1


def test_consecutive_holds_stop_the_generation_until_an_administrator_retries(world, advance, monkeypatch):
    rels = ["a.xlsx", "b.xlsx", "c.xlsx", "d.xlsx"]
    low_disk = {rel: _held("low_disk") for rel in rels}
    _publish(world, *rels)
    _refill(world)
    assert advance(world, results=low_disk) == (ocr_followup.IDLE_SEC, ["a.xlsx", "b.xlsx"])
    stopped = _all(world)
    assert _statuses(world) == {"a.xlsx": "held", "b.xlsx": "held", "c.xlsx": "pending", "d.xlsx": "pending"}
    for _ in range(2):
        assert advance(world) == (ocr_followup.IDLE_SEC, [])               # 環境が戻っても、自動では再開しない
    assert _all(world) == stopped

    monkeypatch.setattr(ocr_followup.state, "read", lambda _world: {"live": {"id": GEN1}})
    assert ocr_followup.retry(world) == 2
    seconds, called = advance(world, results=low_disk)                     # 直っていなければ、また 2 件で止まる
    assert (seconds, len(called)) == (ocr_followup.IDLE_SEC, 2)
    assert sorted(_statuses(world).values()) == ["held", "held", "pending", "pending"]

    assert ocr_followup.retry(world) == 2
    assert sorted(advance(world)[1]) == rels
    assert set(_statuses(world).values()) == {"done"}


@pytest.mark.parametrize("results", [
    pytest.param({"a.xlsx": _held("low_disk"), "c.xlsx": _held("low_disk")}, id="success-between"),
    pytest.param({"a.xlsx": _held("source_changed"), "b.xlsx": _held("embedding_result_unknown"),
                  "c.xlsx": _held("low_disk")}, id="document-reasons"),
])
def test_holds_that_are_not_consecutive_environment_failures_do_not_stop_the_others(world, advance, results):
    rels = ["a.xlsx", "b.xlsx", "c.xlsx", "d.xlsx"]
    _publish(world, *rels)
    _refill(world)
    assert advance(world, results=results)[1] == rels
    assert _statuses(world) == {rel: "held" if rel in results else "done" for rel in rels}


def test_manual_document_stops_the_generation_until_an_administrator_retries(world, advance, monkeypatch):
    _publish(world, "a.xlsx", "b.xlsx", "c.xlsx")
    _refill(world)
    manual = _claim(world, "a.xlsx")
    assert rows.finish(manual, status="manual", reason="manual_required")
    assert rows.finish(_claim(world, "b.xlsx"), status="held", reason="low_disk")
    stopped = _all(world)
    for _ in range(2):
        assert advance(world) == (ocr_followup.IDLE_SEC, [])
    assert _all(world) == stopped

    monkeypatch.setattr(ocr_followup.state, "read", lambda _world: {"live": {"id": GEN1}})

    def _unsaved(_job):
        raise RuntimeError("db")

    monkeypatch.setattr(infinity_recovery, "request_manual_retry", _unsaved)
    with pytest.raises(RuntimeError):
        ocr_followup.retry(world)
    assert _all(world) == stopped                                          # 許可を残せなければ、止まったまま

    allowed = []

    def _allow(job):
        allowed.append((job, _statuses(world)["a.xlsx"]))
        return True

    monkeypatch.setattr(infinity_recovery, "request_manual_retry", _allow)
    assert ocr_followup.retry(world) == 2
    assert allowed == [(manual["job"], "manual")]                          # 手動待ちの文書だけを、行を戻す前に許す
    assert sorted(advance(world)[1]) == ["a.xlsx", "b.xlsx", "c.xlsx"]
    assert len(allowed) == 1


def test_manual_document_stops_the_others_only_while_its_publication_stands(world, advance):
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="manual", reason="manual_required")
    assert advance(world)[1] == []

    _publish(world, "a.xlsx", published=_PUBLISHED_NEW)
    assert sorted(advance(world)[1]) == ["a.xlsx", "b.xlsx"]
    assert _all(world)["a.xlsx"]["job"] == _doc("a.xlsx", published=_PUBLISHED_NEW)["job"]


def test_retry_restarts_every_stopped_status_and_nothing_else(make_world):
    world, other = make_world(), make_world()
    stopped = ("failed", "held", "manual", "waiting")
    untouched = ("done", "pending", "running")
    for name in (world, other):
        rows.record(name, GEN1, _docs(*stopped, *untouched))
        with rows._connect() as connection:
            connection.execute(
                "UPDATE public.ocr_followups SET status=source_rel_path, reason='before', attempts=3, "
                "next_at=now()+interval '1 hour' WHERE world=%s", (name,))
    before, other_before = _all(world), _all(other)

    assert rows.retry(world, GEN1) == len(stopped)
    after = _all(world)
    for rel in stopped:
        assert (after[rel]["status"], after[rel]["reason"], after[rel]["attempts"]) == ("pending", "", 0), rel
        assert after[rel]["next_at"] < before[rel]["next_at"], rel
    assert {rel: after[rel] for rel in untouched} == {rel: before[rel] for rel in untouched}
    assert _all(other) == other_before
    assert rows.retry(world, GEN2) == 0
