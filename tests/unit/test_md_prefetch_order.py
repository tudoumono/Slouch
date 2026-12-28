"""MD化の先読みの提出順: 大きいものの枠を補充し続け、未取得の件数の上限は守る。"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from sherpa.ingest import md_prefetch, mem_guard

WORKERS = 2


@pytest.fixture
def pooled() -> list[str]:
    """担当スレッドからプロセスプールへ渡った順。"""
    return []


@pytest.fixture
def submitted(monkeypatch, pooled):
    """プロセスを起こさず、親が担当スレッドの列へ提出した順を記録する。プールへ渡るのは別スレッドなので、途中の順は `pooled` では見ない。"""
    order: list[str] = []

    class RecordingDispatch(ThreadPoolExecutor):
        def submit(self, fn, pool, job):
            order.append(job.rel)
            return super().submit(fn, pool, job)

    class FakePool:
        def __init__(self, *a, **kw):
            pass

        def submit(self, _fn, path, arm, _ext, rel, *_a):
            pooled.append(rel)
            f = Future()
            f.set_result(md_prefetch.Prefetched(arm, None, False, [], None, md_prefetch.source_stat(path)))
            return f

        def shutdown(self, **kw):
            pass

    monkeypatch.setattr(md_prefetch, "ThreadPoolExecutor", RecordingDispatch)
    monkeypatch.setattr(md_prefetch, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(mem_guard, "memory_ok", lambda: True)
    return order


def _jobs(sizes: list[int]) -> list[md_prefetch.Job]:
    return [md_prefetch.Job(f"{i:03}.docx", __file__, "ooxml", ".docx", size=s) for i, s in enumerate(sizes)]


def test_next_large_file_starts_when_a_large_one_is_taken(submitted):
    sizes = [900, 800] + [1] * 18
    sizes[12] = 700                                  # 名前順の窓（4 件）よりずっと先にある重いもの
    with md_prefetch.Prefetcher(_jobs(sizes), WORKERS) as pf:
        assert "012.docx" not in submitted
        assert pf.take("000.docx", __file__) is not None
        assert submitted[-1] == "012.docx"


def test_dispatch_threads_keep_the_submitted_order(submitted, pooled):
    """担当スレッドを挟んでも、プロセスプールへ渡る順は提出順のまま（1 本なら順が一意に決まる）。"""
    jobs = _jobs([9, 1, 1, 1, 8, 1])
    with md_prefetch.Prefetcher(jobs, 1) as pf:
        for job in jobs:
            assert pf.take(job.rel, __file__) is not None
    assert pooled == submitted == ["000.docx", "001.docx", "002.docx", "004.docx", "003.docx", "005.docx"]


@pytest.mark.parametrize("sizes", [
    [5] * 60, list(range(60)), list(range(60, 0, -1)), [9 if i % 7 == 0 else 1 for i in range(60)]])
def test_every_file_is_prefetched_once_within_the_limit(submitted, pooled, monkeypatch, sizes):
    ok = iter([True] * 10 + [False, True, True] * 200)      # 途中で空きメモリが足りない回があっても同じ
    monkeypatch.setattr(mem_guard, "memory_ok", lambda: next(ok))
    jobs = _jobs(sizes)
    with md_prefetch.Prefetcher(jobs, WORKERS) as pf:
        for job in jobs:
            assert len(pf._inflight) <= WORKERS * 3
            assert pf.take(job.rel, __file__) is not None
    assert sorted(submitted) == sorted(pooled) == [j.rel for j in jobs]


def test_skipped_files_do_not_block_later_ones(submitted):
    jobs = _jobs([9 if i % 5 == 0 else 1 for i in range(60)])
    with md_prefetch.Prefetcher(jobs, WORKERS) as pf:
        for job in jobs[::4]:
            assert pf.take(job.rel, __file__) is not None
            assert len(pf._inflight) <= WORKERS * 3
