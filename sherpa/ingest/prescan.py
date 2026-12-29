"""本走査の前と初回の容量の確認で、原本を読む処理の作業名と済んだ件数を知らせる。

作業が変わったときはすぐ書き、件数だけが進んだときは `WRITE_MIN_SEC` 以上あけて書く。書き手が無ければ（見積もりの API など）何もしない。
守ること: 原本を読む処理が進んだときだけ書く。見張りのスレッドで更新時刻を進めない（共有フォルダの応答が止まったことを隠す）。
設計: docs/design/operations.md「取り込みワーカーと版の照合」
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

WRITE_MIN_SEC = 5.0

_T = TypeVar("_T")


class _Reporter:
    def __init__(self, write: Callable[[str, int], None]):
        self._write = write
        self._label: str | None = None
        self._done = 0
        self._written = 0
        self._at = 0.0
        self.wrote = False
        self.closed = False

    def report(self, label: str, done: int) -> None:
        if self.closed:
            return
        started = label != self._label or done < self._done   # 同じ作業名の 2 回目も、始まりとして書く
        self._label, self._done = label, done
        if not started and (done == self._written or time.monotonic() - self._at < WRITE_MIN_SEC):
            return
        self._write(label, done)
        self._written, self._at, self.wrote = done, time.monotonic(), True


_current: ContextVar[_Reporter | None] = ContextVar("ingest_prescan", default=None)


@contextmanager
def reporting(write: Callable[[str, int], None]) -> Iterator[_Reporter]:
    """この間の `report` を `write(作業名, 済んだ件数)` へ渡す。"""
    reporter = _Reporter(write)
    token = _current.set(reporter)
    try:
        yield reporter
    finally:
        _current.reset(token)


def close() -> None:
    """本処理の段が始まったので、以後は書かない（後の段の進み具合を上書きしない）。"""
    reporter = _current.get()
    if reporter is not None:
        reporter.closed = True


def active() -> bool:
    """知らせる先があるか。"""
    reporter = _current.get()
    return reporter is not None and not reporter.closed


def report(label: str, done: int = 0) -> None:
    """作業名と済んだ件数を知らせる。原本を読む前に呼ぶ。"""
    reporter = _current.get()
    if reporter is not None:
        reporter.report(label, done)


def counter(label: str) -> Callable[[int], None] | None:
    """`source_scan.world_state` の `progress` に渡す関数。作業の始まりもここで知らせる。書き手が無ければ None。"""
    if not active():
        return None
    report(label)
    return lambda done: report(label, done)


def counted(label: str, items: Iterable[_T]) -> Iterator[_T]:
    """`items` を順に渡し、処理が済んだ件数を知らせる。空なら何も知らせない。"""
    done = 0
    for item in items:
        report(label, done)
        yield item
        done += 1
    if done:
        report(label, done)
