"""空きの不足で止まるときに、先に送って受け取り済みのベクトルを、捨てる前にキャッシュへ残す。

守ること: ここからは何も送らない。キャッシュの置き場の空きを確かめられない・下限を割り込むなら書かない。
守ること: 呼び出し元が投げ直す元の停止（ES かグラフの `LowDiskStop`）を、ここでの失敗で置き換えない。書込の失敗はログと元の停止の `other_reasons` に残す。
"""
from __future__ import annotations

from .. import embed_request, embeddings, es_publish
from ..ingest import background
from . import base, bulk, checkpoints, embed_fill, embed_keep


class Sending(embed_fill._Sending):
    """先に送ったまとまり。応答を待つ間にグラフの書き込みが空きの不足で止まったら、受け取った分を `save_received` が保存するまで持つ。"""
    _held: tuple | None = None

    @property
    def unsaved(self) -> bool:
        return not self._received or self._held is not None

    def collect(self, metrics: dict) -> tuple:
        if self._held is None:
            with checkpoints.saving_received():   # 応答は 1 回しか受け取れない。ここで止めると、取れた分ごと失う
                self._held = super().collect(metrics)
        checkpoints._check_graph()
        held, self._held = self._held, None
        return held


def save_received(world: str, sendings: list, guard: embed_fill._EmbedGuard, measure: dict, stop: background.LowDiskStop) -> None:
    """送信を終えた `sendings` を先頭から順に、取れた分だけ保存する。続けられなければそこでやめる（残りは呼び出し元が捨てる）。"""
    if stop.failure_reason == background.DISK_SPACE_EXHAUSTED or guard.gave_up:   # 前者は、キャッシュへの書込そのものが空きの不足で失敗した回
        return
    saved = 0
    try:
        with checkpoints.saving_received():
            for sending in sendings:
                checkpoints._stop_point()
                if sending.raised():   # 受け取ると送信のスレッドの例外が伝わり、元の停止を置き換える
                    base._embed_log.warning("es_index: 想定外の例外で終わった送信の分は保存しません（world=%s）", world)
                    continue
                if not has_room(world, len(sending.keys), sending.ec["dim"]):
                    base._embed_log.warning("es_index: キャッシュの置き場の空きが足りないか確かめられないため、受け取り済みの埋め込みの残りを保存せずに止めます（world=%s）", world)
                    break
                saved += _save(world, sending, guard, measure)
    except background.LowDiskStop as exc:
        _note_write_failure(world, stop, exc, exc.failure_reason or "embed_cache_write_failed")
    except (embed_fill.EmbedCacheWriteFailed, OSError) as exc:
        _note_write_failure(world, stop, exc, "embed_cache_write_failed")
    except (background.StopRequested, embed_request.SendCancelled, embed_keep.EmbedModelMismatch):
        pass   # 停止要求では待たせずに止まる。違うモデルは `embed_keep.mismatch` がログに残している
    if saved:
        base._embed_log.info("es_index: 空きの不足で止まる前に、受け取り済みの埋め込み %d 件を保存しました（world=%s）", saved, world)


def has_room(world: str, chunks: int, dim: int, *, es_writing: bool = False) -> bool:
    """`chunks` 件を書き込む間の最大の増分を足しても、キャッシュの置き場に止める下限の空きが残るか。空きを確かめられなければ False。
    `es_writing` なら、保存までに ES が同じディスクへ書きうる分（飛行中の上限と持ち越しの 1 本の bulk・`chunks` 件のベクトル）も足す。別のディスクかは確かめず、いつも足す。"""
    from .. import disk_estimate

    free = checkpoints._cache_free_bytes(world)
    needs = disk_estimate.append_needs(world, (bulk._ES_BULK_PARALLEL + 1) * bulk._ES_BULK_BATCH_MAX_BYTES, chunks, dim)
    need = needs["embed"] + (needs["es"] if es_writing else 0)
    return free is not None and free >= need + es_publish.MIN_FREE_BYTES


def _save(world: str, sending: embed_fill._Sending, guard: embed_fill._EmbedGuard, measure: dict) -> int:
    """1 まとまりを受け取って保存し、件数を返す。取り消した送信の欠けは接続先の失敗ではないので、`guard` の失敗には数えない。"""
    new, _fault = sending.collect(measure)
    vectors = {k: embeddings.to_vector(v) for k, v in zip(sending.keys, new or ()) if not isinstance(v, embed_request.Unfilled)}
    quantized = {k: q for k, v in vectors.items() if (q := embeddings.quantize_vector(v)) is not None}
    saved = embed_fill._save_group(world, sending.ec, {k: vectors[k] for k in quantized}, quantized, True)
    if saved and not guard.checked:   # 印が無いと、次の回がどのモデルの分かを決まった文で確かめられない
        embed_keep.write_target(world, sending.ec, guard.olds)
        guard.checked = True
    return len(saved)


def _note_write_failure(world: str, stop: background.LowDiskStop, exc: Exception, reason: str) -> None:
    stop.other_reasons = [*stop.other_reasons, reason]
    base._embed_log.warning("es_index: 受け取り済みの埋め込みをキャッシュへ書けませんでした（world=%s・%s・原因=%s）",
                            world, reason, type(exc.__cause__ or exc).__name__)
