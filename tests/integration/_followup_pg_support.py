"""`test_followup_pg.py` の補助。一時 DB の用意、行と公開の記録の読み書き、外部境界の差し替え。

assert を含む補助は、失敗時に pytest が値を表示できるよう、試験のファイルに置く。
"""
from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from sherpa import infinity_recovery, store
from sherpa.es import ocr_index, ocr_index_guard
from sherpa.ingest import ocr_followup
from sherpa.ingest import ocr_followup_target as target
from sherpa.store import ocr_followup as rows

GEN1, GEN2, GEN3 = "gen-1", "gen-2", "gen-3"
_CONTENT = "sha256:" + "a" * 64
_CONTENT_NEW = "sha256:" + "b" * 64
_PUBLISHED = "sha256:" + "c" * 64
_PUBLISHED_NEW = "sha256:" + "d" * 64
_PROFILE = "sha256:" + "e" * 64


class _Stop(Exception):
    pass


class _LowDisk(_Stop):
    pass


# ---- 一時 DB ----

def _existing_table(connection) -> str | None:
    """既に行がある表の名前。"""
    for table in ("public.worlds", "public.ocr_followups"):
        if connection.execute("SELECT to_regclass(%s) AS found", (table,)).fetchone()["found"] is None:
            continue
        if connection.execute(f"SELECT 1 AS hit FROM {table} LIMIT 1").fetchone():
            return table
    return None


@contextmanager
def temporary_worlds() -> Iterator[Callable[[], str]]:
    """資料フォルダの名前を作る関数を渡し、終わったらその行だけを消す。既存の行がある DB では skip する。"""
    with rows._connect() as connection:
        occupied = _existing_table(connection)
    if occupied:
        pytest.skip(f"一時 DB ではありません（{occupied} に既存の行があります）")
    store.init_schema()
    created: list[str] = []

    def make() -> str:
        created.append("test-followup-" + uuid.uuid4().hex)
        return created[-1]

    yield make
    with rows._connect() as connection:
        for table in ("public.ocr_followups", "public.ocr_documents"):
            connection.execute(f"DELETE FROM {table} WHERE world = ANY(%s::text[])", (created,))
        connection.execute("DELETE FROM public.worlds WHERE world_id = ANY(%s::text[])", (created,))


# ---- 外部境界の差し替え ----

def _isolate_sending(monkeypatch) -> None:
    """巡回のうち、停止要求・送信の許可・原本・接続先の復旧の状態を差し替える。"""
    monkeypatch.setattr(ocr_followup, "background", SimpleNamespace(
        followup_scope=nullcontext, raise_if_stop_requested=lambda: None, LowDiskStop=_LowDisk, StopRequested=_Stop))
    monkeypatch.setattr(ocr_followup, "_recovery_status", lambda _job: {})
    monkeypatch.setattr(target, "check_sending", lambda _world, _live: None)
    monkeypatch.setattr(target, "document_refusal", lambda _world, _row: None)
    monkeypatch.setattr(infinity_recovery, "request_manual_retry",
                        lambda _job: pytest.fail("自動の巡回が手動待ちを解いた"))


def _stub_index(monkeypatch, rel: str, applied: list[str]) -> None:
    """`sync_document` が使う原本と ES を差し替え、索引へ書いた文書を `applied` に残す。"""
    for name, value in (("_check_name", None), ("_live_record", {"id": GEN1, "sig": "sig"}), ("_generation", "derived"),
                        ("_check_evidence", None), ("_check_source", ()), ("require_space", None)):
        monkeypatch.setattr(ocr_index_guard, name, lambda *_args, _value=value, **_kwargs: _value)
    monkeypatch.setattr(store, "world_lock", lambda _world, *, timeout_ms: nullcontext())
    monkeypatch.setattr(ocr_index.base, "available", lambda: True)
    index = ocr_index.ocr_index_store
    monkeypatch.setattr(index, "locate", lambda *_args: SimpleNamespace(name="index", meta={"ingest_no": 1}))
    monkeypatch.setattr(index, "body_texts", lambda *_args: [])
    monkeypatch.setattr(index, "existing", lambda *_args, **_kwargs: SimpleNamespace(complete=frozenset()))
    monkeypatch.setattr(index, "apply", lambda *_args, **_kwargs: applied.append(rel) or 5)
    monkeypatch.setattr(ocr_index.ocr_index_chunks, "build_ocr_chunks",
                        lambda *_args, **_kwargs: [SimpleNamespace(id="chunk", text="text")])
    monkeypatch.setattr(ocr_index.ocr_index_vectors, "destination",
                        lambda _meta: {"provider": "openai", "url": "", "model": "model", "dim": 1})


# ---- 行と公開の記録 ----

def _held(reason: str, **extra) -> dict:
    return {"state": "held", "reason": reason, "indexed": 0, "bytes_added": 0, **extra}


def _doc(rel: str, *, generation: str = GEN1, content: str = _CONTENT, published: str = _PUBLISHED) -> dict:
    return {"source_rel_path": rel, "source_content_hash": content, "published_hash": published,
            "job": target.job_id(generation, rel, published)}


def _docs(*rels: str, generation: str = GEN1) -> list[dict]:
    return [_doc(rel, generation=generation) for rel in rels]


def _all(world: str, generation: str = GEN1) -> dict[str, dict]:
    with rows._connect() as connection:
        found = connection.execute("SELECT * FROM public.ocr_followups WHERE world=%s AND generation=%s",
                                   (world, generation)).fetchall()
    return {row["source_rel_path"]: row for row in found}


def _statuses(world: str, generation: str = GEN1) -> dict[str, str]:
    return {rel: row["status"] for rel, row in _all(world, generation).items()}


def _make_due(world: str, rel: str, *, hours: int = 1) -> None:
    """次に進める時刻が過ぎたことにする。"""
    with rows._connect() as connection:
        connection.execute("UPDATE public.ocr_followups SET next_at=now()-make_interval(hours => %s) "
                           "WHERE world=%s AND source_rel_path=%s", (hours, world, rel))


def _publish(world: str, *rels: str, content: str = _CONTENT, published: str = _PUBLISHED) -> None:
    with rows._connect() as connection:
        for rel in rels:
            connection.execute(
                "INSERT INTO public.ocr_documents (world, source_rel_path, source_content_hash, engine_profile_hash, "
                "change_seq, published_seq, published_hash) VALUES (%s,%s,%s,%s,1,1,%s) "
                "ON CONFLICT (world, source_rel_path) DO UPDATE SET source_content_hash=EXCLUDED.source_content_hash, "
                "published_hash=EXCLUDED.published_hash, change_seq=1, published_seq=1",
                (world, rel, content, _PROFILE, published))


def _unpublish(world: str, rel: str) -> None:
    with rows._connect() as connection:
        connection.execute("DELETE FROM public.ocr_documents WHERE world=%s AND source_rel_path=%s", (world, rel))


def _change_jobs(world: str, rel: str) -> None:
    """公開の後に仕事の行が変わった状態にする。"""
    with rows._connect() as connection:
        connection.execute("UPDATE public.ocr_documents SET change_seq=change_seq+1 "
                           "WHERE world=%s AND source_rel_path=%s", (world, rel))


def _refill(world: str, generation: str = GEN1, *, standby=()) -> None:
    """公開の記録から行を足し、要らない行を消す（巡回と同じ経路）。"""
    ocr_followup._refill(world, generation, list(standby))
