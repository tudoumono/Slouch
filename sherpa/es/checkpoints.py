"""区切りごとの確かめ（止める要求・ES の空き）。"""
from __future__ import annotations

import shutil
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

from .. import embed_request, es_publish, worlds
from ..ingest import recovery_context, substage
from . import base, indices


_LOW_FREE_WARN_BYTES = 5 * 1024 ** 3  # 作り直しの途中で ES の空きがこれを切ったら WARNING を 1 回だけ出す


def _free_space_note(world: str):
    """作り直しの途中のログに添える ES の空き（`substage.begin` の `note`）。空きが `_LOW_FREE_WARN_BYTES` を切ったら WARNING を 1 回だけ出す（止めない）。"""
    warned = False

    def note() -> str:
        nonlocal warned
        free = indices._es_free_bytes(recheck=False)
        if free is None:
            return ""
        if free < _LOW_FREE_WARN_BYTES and not warned:
            warned = True
            base._log.warning("es_index: 作り直しの途中で ES の空きが 5GB を切りました（取り込みは続けます）: world=%s・空き %.1f GB",
                         world, free / 1024 ** 3)
        return f"ES の空き {free / 1024 ** 3:.1f} GB"

    return note


class GraphWriteFailed(embed_request.SendCancelled):
    """並行するグラフ書き込みが失敗し、索引を公開できない。"""


_graph_job: ContextVar[Future[Exception | None] | None] = ContextVar("es_graph_job", default=None)


@contextmanager
def watch_graph(job: Future[Exception | None]):
    """同じ取り込みの非公開索引だけをグラフ書き込みの失敗で止める。"""
    token = _graph_job.set(job)
    send_token = embed_request._send_check.set(_check_graph)
    try:
        yield
    finally:
        embed_request._send_check.reset(send_token)
        _graph_job.reset(token)


def _stop_point() -> None:
    """区切りで停止要求と並行するグラフ書き込みの失敗を確かめる。"""
    from ..ingest import background
    background.raise_if_stop_requested()
    _check_graph()


@contextmanager
def watch_stop():
    """この中の埋め込みの送信（モデルの照合を含む）では、送る直前にこの run の停止要求も確かめる。取り込みのスレッドで入り、contextvars で送信のスレッドへ渡る。
    停止要求のとき、送る直前ではどのスレッドでも `SendCancelled`（送信の失敗として再送・計量されない）。取り込みのスレッドがここを出るときに `StopRequested` へ替える。"""
    from ..ingest import background
    before, stop = embed_request._send_check.get(), background.stop_signal()
    if stop is None:
        yield
        return

    def check() -> None:
        if stop.is_set():
            raise embed_request.SendCancelled
        if before is not None:
            before()

    token = embed_request._send_check.set(check)
    try:
        yield
    except embed_request.SendCancelled:
        background.raise_if_stop_requested()
        raise
    finally:
        embed_request._send_check.reset(token)


def watch_recovery(ec: dict | None):
    """接続先の回復を待つ設定のときだけ `watch_stop`（待ちは長く、先読みしない送信でも停止要求で抜ける必要がある）。"""
    return watch_stop() if recovery_context.active(ec) else nullcontext()


_saving_received: ContextVar[bool] = ContextVar("es_saving_received", default=False)


@contextmanager
def saving_received():
    """先に送った分を受け取って保存する間だけ、グラフの空きの不足では止めない。停止要求とグラフのほかの失敗では、今までどおり止まる。
    守ること: この中で新しく送らない。送信のスレッドは送り始めたときのコンテキストで動くので、グラフの失敗を見て止まり続ける。"""
    token = _saving_received.set(True)
    try:
        yield
    finally:
        _saving_received.reset(token)


def _graph_failure() -> BaseException | None:
    job = _graph_job.get()
    if job is None or not job.done():
        return None
    return job.exception() or job.result()


def graph_low_disk():
    """並行するグラフ書き込みが空きの不足で止まっていれば、その停止（`background.LowDiskStop`）。"""
    from ..ingest import background
    failure = _graph_failure()
    return failure if isinstance(failure, background.LowDiskStop) else None


def _check_graph() -> None:
    if _graph_failure() is None or (_saving_received.get() and graph_low_disk() is not None):
        return
    raise GraphWriteFailed


def _cache_free_bytes(world: str) -> int | None:
    """埋め込みキャッシュの置き場（まだ無ければ最も近い親）の空き。取れなければ None。"""
    try:
        d = worlds.semantic_dir(world)
        while not d.exists() and d != d.parent:
            d = d.parent
        return shutil.disk_usage(d).free
    except OSError:
        return None


def _stop_low(world: str, free: int | None) -> None:
    """空きの不足で止める（`background.LowDiskStop`）。取り込みの「いまの作業」とログに出す。"""
    from ..ingest import background
    msg = background.low_disk_message(free)
    substage.begin("low_disk", msg, logger=base._embed_log)
    base._log.warning("es_index: %s: world=%s", msg, world)
    raise background.LowDiskStop(free)


def _write_space_point(world: str, *, embedding: bool) -> None:
    if embedding:
        _space_point(world)
    else:
        _check_space(world, embedding=False)


def _space_point(world: str) -> None:
    _check_space(world, embedding=True)


def _check_space(world: str, *, embedding: bool) -> None:
    """作り直し・入れ替えの区切りで、ES のデータ置き場と埋め込みキャッシュの置き場の空きを確かめる（背景実行のスレッド以外では何もしない）。
    どちらかが `es_publish.MIN_FREE_BYTES` を切っていれば `background.LowDiskStop`（停止要求と同じ止め方）。使用する保存先の容量を確認できない場合も止める。
    """
    from ..ingest import background
    if not (background.in_run() or background.in_followup()):
        return
    frees = [indices._es_free_bytes()]
    if embedding:
        frees.append(_cache_free_bytes(world))
    if None in frees:
        _stop_low(world, None)
    low = min((f for f in frees if isinstance(f, int)), default=None)
    if low is not None and low < es_publish.MIN_FREE_BYTES:
        _stop_low(world, low)


def _replace_space_point(world: str, size: int | None, *, embedding: bool, extra: int = 0) -> str | None:
    """文書の入れ替えで、公開中の索引（大きさ `size`）を複製する前の確かめ。前の回の残りを片付けた後に呼ぶ。背景実行では確認できない場合も止める。
    取り込みの run の中は、ES の空きが複製と差分に要る量（`es_publish.space_need` の 1 倍に入れ替える分の見込み `extra` を足したもの）に、
    埋め込みを使うときは埋め込みキャッシュの置き場の空きが `es_publish.MIN_FREE_BYTES` に満たなければ `background.LowDiskStop`。
    run の外は ES の空きが `size` に満たないときだけ `"insufficient_space"`。
    """
    from ..ingest import background
    es_free = indices._es_free_bytes()
    if not (background.in_run() or background.in_followup()):
        return "insufficient_space" if es_free is not None and size is not None and es_free < size else None
    if es_free is None or size is None:
        _stop_low(world, None)
    elif es_free < es_publish.space_need(size, size + extra, copies=1):
        _stop_low(world, es_free)
    cache_free = _cache_free_bytes(world) if embedding else None
    if embedding and cache_free is None:
        _stop_low(world, None)
    if cache_free is not None and cache_free < es_publish.MIN_FREE_BYTES:
        _stop_low(world, cache_free)
    return None
