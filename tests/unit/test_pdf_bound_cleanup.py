"""PDF の先読みの停止と回収: プール障害後の時間切れの扱い・構築中の中断。"""
from __future__ import annotations

import threading
from concurrent.futures import wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext

import pytest

from sherpa.ingest import md_prefetch, pdf_bound


class _BrokenPool:
    """子が異常終了した後のプロセスプール。"""

    def __init__(self, *args, **kwargs):
        pass

    def submit(self, *args, **kwargs):
        raise BrokenProcessPool("broken")

    def shutdown(self, *args, **kwargs):
        pass


def _job(tmp_path, rel: str, arm_name: str) -> md_prefetch.Job:
    path = tmp_path / rel
    path.write_bytes(b"x")
    return md_prefetch.Job(rel, str(path), arm_name, path.suffix)


@pytest.fixture(autouse=True)
def _boundaries(monkeypatch):
    monkeypatch.setattr(md_prefetch, "ProcessPoolExecutor", _BrokenPool)
    monkeypatch.setattr(md_prefetch.mem_guard, "memory_ok", lambda: True)
    monkeypatch.setattr(md_prefetch.resource_meter, "waiting", lambda *a, **k: nullcontext())


def test_known_timeout_survives_broken_pool(tmp_path, monkeypatch):
    def extract(self, path, rel, assets_dir, **kwargs):
        if rel == "b.pdf":
            raise pdf_bound.PdfTimeout
        self._cancelled.wait(5)
        raise pdf_bound.PdfCancelled

    monkeypatch.setattr(pdf_bound.PdfChild, "extract", extract)
    jobs = [_job(tmp_path, "a.xlsx", "ooxml"), _job(tmp_path, "b.pdf", "pdf_text"),
            _job(tmp_path, "c.pdf", "pdf_text")]
    with md_prefetch.Prefetcher(jobs, 3) as prefetcher:
        done = wait([prefetcher._inflight["b.pdf"][1]], timeout=5).done
        assert done

        assert prefetcher.take("a.xlsx", jobs[0].path) is None
        got = prefetcher.take("b.pdf", jobs[1].path)
        assert got is not None and got.timed_out
        # 結果が出る前に止めた PDF は、親が計算し直す
        assert prefetcher.take("c.pdf", jobs[2].path) is None


def test_interrupt_during_construction_stops_running_pdf(tmp_path, monkeypatch):
    started = threading.Event()
    stopped: list[bool] = []
    memory = iter([True])

    def extract(self, path, rel, assets_dir, **kwargs):
        started.set()
        stopped.append(self._cancelled.wait(5))
        raise pdf_bound.PdfCancelled

    def interrupted(*args, **kwargs):
        assert started.wait(5)
        raise KeyboardInterrupt

    monkeypatch.setattr(pdf_bound.PdfChild, "extract", extract)
    monkeypatch.setattr(md_prefetch.mem_guard, "memory_ok", lambda: next(memory, False))
    monkeypatch.setattr(md_prefetch.mem_guard, "wait_for_free_memory", interrupted)
    jobs = [_job(tmp_path, "a.pdf", "pdf_text"), _job(tmp_path, "b.pdf", "pdf_text")]

    with pytest.raises(KeyboardInterrupt):
        md_prefetch.Prefetcher(jobs, 2)

    assert stopped == [True]
