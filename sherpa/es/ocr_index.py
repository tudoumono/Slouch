"""公開済みの OCR の文字を、公開中の ES 索引へ文書単位の差分で入れる（`sync_document`）。
通常の断片と同じ欄・同じ埋め込みで入れるので、本文検索・意味検索・範囲の絞り込みは既存の経路がそのまま使う。
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass

from psycopg.errors import LockNotAvailable

from .. import embedding_choice
from . import base, ocr_index_chunks, ocr_index_guard, ocr_index_store, ocr_index_vectors

DONE = "done"
_LOCK_WAIT_MS = 10_000
_TRACE_FRAMES = 12      # 深い再帰でもログ 1 行が膨らまないための上限
_STOPPED = "stopped"
# 時間がたてば直りうる、読み取りと lock の失敗。空きの不足・許可や設定の不一致は、待っても直らないので入れない
_TRANSIENT = frozenset({"es_unavailable", "es_unreachable", "index_unreadable", "count_failed", "search_failed",
                        "space_unknown", "publication_busy", "world_busy"})


@dataclass
class _Progress:
    """この回がどこまで進んだか。止まったときに、自動でやり直してよいかを決める。"""
    sent: bool = False      # 有料の接続先へ送ったかもしれない
    writing: bool = False   # 索引へ書き始めた


def sync_document(world: str, source_rel_path: str, *, job: str, saved_only: bool = False) -> dict:
    """文書 1 件の OCR の断片を、公開中の索引と一致させる。返値 `{state, reason, indexed, bytes_added}`。
    `state` は done（一致した）／held（条件がそろえば同じ呼び出しで再開できる）／failed（確認が要る）／stale（この版の結果は使わない）。
    `indexed` は索引にあるこの文書の OCR の断片の数、`bytes_added` はこの回に ES へ送ったバイト数。
    done 以外では、当てはまるときだけ次の欄を足す。`recheck` は索引へ書く前の一時的な障害で、自動で確かめ直してよい。
    `sent` は有料の接続先へ送ったかもしれず、自動でやり直すなら `saved_only=True` で呼ぶ（保存済みのベクトルだけを使い、送らない）。
    守ること: 公開版の `binding.bind` の中で、OCR の公開（`ocr_publish.publish_document`）の後に呼ぶ。`store.world_lock` を持ったまま呼ばない。
    """
    from ..ingest import background

    progress = _Progress()
    try:
        return _sync(world, source_rel_path, job, progress, saved_only=saved_only)
    except ocr_index_guard.Halt as halt:
        base._log.info("ocr index: 反映を止めました: world=%s state=%s reason=%s", world, halt.state, halt.reason)
        result = _ocr_sync_result(halt.state, halt.reason, halt.indexed, halt.bytes_added)
    except background.StopRequested:
        result = _ocr_sync_result(ocr_index_guard.HELD, _STOPPED)
    except Exception as exc:  # noqa: BLE001 - 文書 1 件の境界。想定外の異常も failed として返す
        # 例外の文には本文や接続先が入りうるので、型の名前とコード上の位置だけを残す
        base._log.warning("ocr index: 反映に失敗しました: world=%s error=%s at=%s", world, type(exc).__name__, _where(exc))
        result = _ocr_sync_result(ocr_index_guard.FAILED, "unexpected_error")
    return {**result, **_retry_marks(result, progress)}


def _retry_marks(result: dict, progress: _Progress) -> dict:
    marks = {}
    if result["state"] == ocr_index_guard.HELD and result["reason"] in _TRANSIENT and not progress.writing:
        marks["recheck"] = True
    if progress.sent and result["reason"] != _STOPPED:  # 停止要求は次のまとまりを送る前に効くので、結果の分からない送信を残さない
        marks["sent"] = True
    return marks


def _where(exc: BaseException) -> str:
    """例外が通った `モジュール:関数:行` を外側から順に並べる（最後が発生箇所）。例外の文・ファイルのパス・変数の値は入れない。"""
    frames = [f"{frame.f_globals.get('__name__', '?')}:{frame.f_code.co_name}:{line}"
              for frame, line in traceback.walk_tb(exc.__traceback__)]
    return " > ".join(frames[-_TRACE_FRAMES:])


def _ocr_sync_result(state: str, reason: str = "", indexed: int = 0, bytes_added: int = 0) -> dict:
    return {"state": state, "reason": reason, "indexed": indexed, "bytes_added": bytes_added}


def _sync(world: str, rel: str, job: str, progress: _Progress, *, saved_only: bool) -> dict:
    # ① 状態を確かめて控える ② 断片を作り、索引に無い分を出す ③ 空きを確かめ、lock の外で埋め込む
    # ④ lock の中で ① を取り直し、同じなら差分を書く
    if not isinstance(job, str) or not job.removeprefix("ocr:").strip() or not job.startswith("ocr:"):
        raise ocr_index_guard.Halt(ocr_index_guard.FAILED, "invalid_job")
    snapshot = ocr_index_guard.check(world, rel)
    if not base.available():
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "es_unavailable")
    target = ocr_index_store.locate(world, snapshot.content_sig)
    ec = ocr_index_vectors.destination(target.meta)
    chunks = ocr_index_chunks.build_ocr_chunks(
        world, rel, body_texts=ocr_index_store.body_texts(target.name, rel),
        published_hash=snapshot.published_hash, content_sig=snapshot.content_sig)
    found = ocr_index_store.existing(target.name, rel, vectors=ec is not None)
    add = [chunk for chunk in chunks if chunk.id not in found.complete]
    dim = ec["dim"] if ec is not None else None

    def recheck() -> None:
        ocr_index_guard.check(world, rel, known=snapshot)
        if ocr_index_vectors.identity(ocr_index_vectors.destination(target.meta)) != ocr_index_vectors.identity(ec):
            raise ocr_index_guard.Halt(ocr_index_guard.HELD, "embed_config_changed")
        ocr_index_guard.require_space(world, add, dim, with_vectors=ec is not None)

    vectors = _embed_ocr_texts(world, [chunk.text for chunk in add], ec, job, recheck, progress, saved_only=saved_only)
    by_id = {chunk.id: vector for chunk, vector in zip(add, vectors) if vector is not None}
    sent = _commit(world, rel, snapshot, target, chunks, by_id, recheck, progress, with_vectors=ec is not None)
    return _ocr_sync_result(DONE, indexed=len(chunks), bytes_added=sent)


def _embed_ocr_texts(world: str, texts: list, ec: dict | None, job: str, recheck, progress: _Progress, *,
                     saved_only: bool) -> list:
    # Infinity は自前の接続先で、送り直しは `infinity_recovery` が決める
    paid = ec is not None and ec["provider"] != "infinity"
    if saved_only and paid:
        try:
            with embedding_choice.selected("defer"):
                return ocr_index_vectors.embed(world, texts, ec, job=job, recheck=recheck)
        except ocr_index_guard.Halt as halt:
            if halt.reason != "embedding_deferred":
                raise
            raise ocr_index_guard.Halt(ocr_index_guard.HELD, "embedding_result_unknown") from None

    def before_send() -> None:
        recheck()
        progress.sent = paid

    return ocr_index_vectors.embed(world, texts, ec, job=job, recheck=before_send)


def _commit(world: str, rel: str, snapshot, target, chunks: list, vectors: dict, recheck, progress: _Progress, *,
            with_vectors: bool) -> int:
    """埋め込みの間に取り込み・公開・原本の変更が入っていないと確かめてから書く。"""
    from .. import store

    try:
        with store.world_lock(world, timeout_ms=_LOCK_WAIT_MS):
            recheck()
            current = ocr_index_store.locate(world, snapshot.content_sig)
            if current.name != target.name or current.meta.get("ingest_no") != target.meta.get("ingest_no"):
                raise ocr_index_guard.Halt(ocr_index_guard.HELD, "index_changed")
            progress.writing = True
            return ocr_index_store.apply(world, rel, current, chunks, vectors, with_vectors=with_vectors)
    except LockNotAvailable:
        raise ocr_index_guard.Halt(ocr_index_guard.HELD, "world_busy") from None
