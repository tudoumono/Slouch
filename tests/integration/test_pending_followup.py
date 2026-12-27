"""公開待ち（`change_seq` だけが進んだ状態）の間の後追いの行を実 PostgreSQL で確かめる。一時的に作った DB 専用。

守ること: 資料フォルダの登録か後追いの行が既にある DB では、スキーマにも触らずに skip する。
"""
from __future__ import annotations

import time
import uuid
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from sherpa import infinity_recovery, store
from sherpa.ingest import ocr_followup
from sherpa.ingest import ocr_followup_outcome as outcome
from sherpa.ingest import ocr_followup_target as target
from sherpa.store import ocr_followup as rows

pytestmark = pytest.mark.slow

GEN = "gen-1"
_CONTENT = "sha256:" + "a" * 64
_CONTENT_NEW = "sha256:" + "b" * 64
_PUBLISHED = "sha256:" + "c" * 64
_PUBLISHED_NEW = "sha256:" + "d" * 64
_PROFILE = "sha256:" + "e" * 64


class _Stop(Exception):
    pass


class _LowDisk(_Stop):
    pass


def _execute(sql: str, params: tuple) -> None:
    with rows._connect() as connection:
        connection.execute(sql, params)


@pytest.fixture
def world():
    with rows._connect() as connection:
        occupied = None
        for table in ("public.worlds", "public.ocr_followups"):
            exists = connection.execute("SELECT to_regclass(%s) AS found", (table,)).fetchone()["found"]
            if exists is not None and connection.execute(f"SELECT 1 AS hit FROM {table} LIMIT 1").fetchone():
                occupied = table
                break
    if occupied:
        pytest.skip(f"一時 DB ではありません（{occupied} に既存の行があります）")
    store.init_schema()
    name = "test-pending-followup-" + uuid.uuid4().hex
    yield name
    for table in ("public.ocr_followups", "public.ocr_documents"):
        _execute(f"DELETE FROM {table} WHERE world=%s", (name,))


@pytest.fixture
def advance(monkeypatch):
    """`advance(world)` で 1 区切りを進め、送った文書を (名前, saved_only) で返す。
    行と公開の記録は実 DB を使い、送信・原本・送信の許可・接続先の復旧の状態だけを差し替える。
    """
    monkeypatch.setattr(ocr_followup, "_rounds", ocr_followup._Rounds(last=""))
    monkeypatch.setattr(ocr_followup, "background", SimpleNamespace(
        followup_scope=nullcontext, raise_if_stop_requested=lambda: None, LowDiskStop=_LowDisk, StopRequested=_Stop))
    monkeypatch.setattr(ocr_followup, "_recovery_status", lambda _job: {})
    monkeypatch.setattr(target, "check_sending", lambda _world, _live: None)
    monkeypatch.setattr(target, "document_refusal", lambda _world, _row: None)
    monkeypatch.setattr(infinity_recovery, "request_manual_retry",
                        lambda _job: pytest.fail("自動の巡回が手動待ちを解いた"))

    def _advance(world: str) -> list[tuple[str, bool]]:
        sent: list[tuple[str, bool]] = []

        def _sync(_world, rel, _job, saved_only):
            sent.append((rel, saved_only))
            return {"state": "done", "reason": "", "indexed": 1, "bytes_added": 1}

        monkeypatch.setattr(ocr_followup, "_sync_document", _sync)
        ocr_followup._advance(world, {"id": GEN, "settings": {}}, [], lambda: False, lambda _world: None)
        return sent

    return _advance


def _publish(world: str, *rels: str, content: str = _CONTENT, published: str = _PUBLISHED) -> None:
    """今の `change_seq` まで公開が済んだことにする。"""
    for rel in rels:
        _execute(
            "INSERT INTO public.ocr_documents AS doc (world, source_rel_path, source_content_hash, engine_profile_hash, "
            "change_seq, published_seq, published_hash) VALUES (%s,%s,%s,%s,1,1,%s) "
            "ON CONFLICT (world, source_rel_path) DO UPDATE SET source_content_hash=EXCLUDED.source_content_hash, "
            "published_hash=EXCLUDED.published_hash, published_seq=doc.change_seq",
            (world, rel, content, _PROFILE, published))


def _await_publication(world: str, *rels: str, content: str = _CONTENT) -> None:
    for rel in rels:
        _execute("UPDATE public.ocr_documents SET change_seq=change_seq+1, source_content_hash=%s "
                 "WHERE world=%s AND source_rel_path=%s", (content, world, rel))


def _unpublish(world: str, rel: str) -> None:
    _execute("DELETE FROM public.ocr_documents WHERE world=%s AND source_rel_path=%s", (world, rel))


def _refill(world: str) -> None:
    ocr_followup._refill(world, GEN, [])


def _all(world: str) -> dict[str, dict]:
    with rows._connect() as connection:
        found = connection.execute("SELECT * FROM public.ocr_followups WHERE world=%s", (world,)).fetchall()
    return {row["source_rel_path"]: row for row in found}


def _claim(world: str, rel: str) -> dict:
    row = rows.claim(world, GEN)
    assert row is not None and row["source_rel_path"] == rel
    return row


def _reach_manual_limit(world: str, rel: str) -> None:
    assert rows.finish(_claim(world, rel), status="manual", reason="wait_limit")
    _execute("UPDATE public.ocr_followups SET attempts=%s WHERE world=%s AND source_rel_path=%s",
             (outcome.MAX_WAITS, world, rel))


@pytest.mark.parametrize("status", ["pending", "waiting"])
def test_unknown_result_is_not_sent_again_after_the_same_content_is_republished(world, advance, status):
    _publish(world, "a.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status=status, reason="world_busy", next_at=time.time() - 60,
                       saved_only=True)
    before = _all(world)

    _await_publication(world, "a.xlsx")
    for _ in range(2):
        assert advance(world) == []
    assert _all(world) == before

    _publish(world, "a.xlsx")
    assert advance(world) == [("a.xlsx", True)]
    assert _all(world)["a.xlsx"]["attempts"] == 2


def test_manual_limit_survives_and_stops_the_others_only_while_published(world, advance):
    _publish(world, "a.xlsx", "b.xlsx")
    _refill(world)
    _reach_manual_limit(world, "a.xlsx")
    before = _all(world)["a.xlsx"]
    assert advance(world) == []

    _await_publication(world, "a.xlsx")
    assert advance(world) == [("b.xlsx", False)]
    assert advance(world) == []                                            # 待ちが尽きた後の照合でも消さない
    assert _all(world)["a.xlsx"] == before

    _publish(world, "a.xlsx")
    _publish(world, "c.xlsx")
    assert advance(world) == []
    assert _all(world)["a.xlsx"] == before


def test_interrupted_document_is_settled_after_the_same_content_is_republished(world, advance):
    _publish(world, "a.xlsx")
    _refill(world)
    _claim(world, "a.xlsx")                                                # 結果を書かずにプロセスが終わった
    _await_publication(world, "a.xlsx")
    assert advance(world) == []
    assert (_all(world)["a.xlsx"]["status"], _all(world)["a.xlsx"]["attempts"]) == ("running", 1)

    _publish(world, "a.xlsx")
    assert advance(world) == []
    assert (_all(world)["a.xlsx"]["status"], _all(world)["a.xlsx"]["attempts"]) == ("pending", 1)
    _execute("UPDATE public.ocr_followups SET next_at=now() WHERE world=%s", (world,))
    assert advance(world) == [("a.xlsx", True)]


@pytest.mark.parametrize("status", ["done", "failed", "held"])
def test_finished_document_is_not_restarted_by_the_same_content(world, advance, status):
    _publish(world, "a.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status=status, reason="", bytes_added=10)
    before = _all(world)
    _await_publication(world, "a.xlsx")
    assert advance(world) == []
    _publish(world, "a.xlsx")
    assert advance(world) == []
    assert _all(world) == before


def test_publication_that_starts_waiting_after_the_claim_keeps_the_history(world, advance, monkeypatch):
    _publish(world, "a.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status="waiting", reason="world_busy", next_at=time.time() - 60,
                       saved_only=True)

    def _refuse(_world, row):
        _await_publication(world, row["source_rel_path"])
        return "publication_changed"

    with monkeypatch.context() as patch:
        patch.setattr(target, "document_refusal", _refuse)
        assert advance(world) == []
    assert _all(world)["a.xlsx"]["attempts"] == 1

    _publish(world, "a.xlsx")
    _execute("UPDATE public.ocr_followups SET next_at=now() WHERE world=%s", (world,))
    assert advance(world) == [("a.xlsx", True)]


def test_publication_finished_during_the_check_keeps_the_history(world, advance, monkeypatch):
    _publish(world, "a.xlsx")
    _refill(world)
    _reach_manual_limit(world, "a.xlsx")
    before = _all(world)
    _await_publication(world, "a.xlsx")
    read = target.published_document

    def _read_then_publish(*args):
        found = read(*args)
        _publish(world, "a.xlsx")
        return found

    monkeypatch.setattr(target, "published_document", _read_then_publish)
    assert advance(world) == []
    assert _all(world) == before


def test_many_waiting_publications_do_not_hide_new_documents(world, advance):
    waiting = [f"a{index}.xlsx" for index in range(ocr_followup.BATCH + 1)]
    _publish(world, *waiting)
    _refill(world)
    _await_publication(world, *waiting)
    _publish(world, "z.xlsx")
    assert not rows.has_due(world, GEN) and rows.claim(world, GEN) is None
    assert advance(world) == [("z.xlsx", False)]
    assert set(_all(world)) == {*waiting, "z.xlsx"}


def test_held_documents_waiting_for_publication_do_not_stop_the_others(world, advance):
    _publish(world, "a.xlsx", "b.xlsx", "c.xlsx")
    _refill(world)
    for rel in ("a.xlsx", "b.xlsx"):
        assert rows.finish(_claim(world, rel), status="held", reason="insufficient_space")
    assert advance(world) == []
    _await_publication(world, "a.xlsx", "b.xlsx")
    assert advance(world) == [("c.xlsx", False)]


@pytest.mark.parametrize("changed", [
    pytest.param({"published": _PUBLISHED_NEW}, id="publication"),
    pytest.param({"content": _CONTENT_NEW}, id="content"),
])
def test_different_content_starts_over(world, advance, changed):
    _publish(world, "a.xlsx")
    _refill(world)
    _reach_manual_limit(world, "a.xlsx")
    _await_publication(world, "a.xlsx", content=changed.get("content", _CONTENT))
    assert advance(world) == []
    assert set(_all(world)) == (set() if "content" in changed else {"a.xlsx"})

    _publish(world, "a.xlsx", **changed)
    assert advance(world) == [("a.xlsx", False)]
    assert _all(world)["a.xlsx"]["attempts"] == 1


@pytest.mark.parametrize("status", ["manual", "done"])
def test_deleted_document_is_forgotten(world, advance, status):
    _publish(world, "a.xlsx")
    _refill(world)
    assert rows.finish(_claim(world, "a.xlsx"), status=status, reason="")
    _await_publication(world, "a.xlsx")
    assert advance(world) == []
    assert set(_all(world)) == {"a.xlsx"}
    _unpublish(world, "a.xlsx")
    assert advance(world) == []
    assert _all(world) == {}


def test_document_that_became_sensitive_is_forgotten_even_while_published(world, advance, monkeypatch):
    _publish(world, "a.xlsx")
    _refill(world)
    _reach_manual_limit(world, "a.xlsx")
    monkeypatch.setattr(target.text_kind, "is_sensitive_doc_id", lambda _rel: True)
    assert advance(world) == []
    assert _all(world) == {}
