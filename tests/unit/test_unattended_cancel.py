"""後追いの停止要求と、並列の埋め込み送信の内部の中止。"""
from __future__ import annotations

import concurrent.futures
import io
import threading
import time
import urllib.error
from types import SimpleNamespace

import pytest

from sherpa import embed_request, embeddings, metering
from sherpa.es import embed_ahead, embed_fill
from sherpa.ingest import background

_LIMIT = 5.0   # 中止が効かないときに、試験を止めずに失敗させるための上限


@pytest.fixture(autouse=True)
def _clear_stop():
    background.start_accepting()
    yield
    background.start_accepting()


def _config(**extra) -> dict:
    return {"provider": "openai", "model": "m", "key": "k", "dim": 2, "batch": 1, "parallel": 2, **extra}


class _Remote:
    """`_send_batch` の代わり。`bad` は `wait` が始まってから恒久失敗し、`wait` で始まる文は中止されるまで復旧を待つ。"""

    def __init__(self):
        self.waiting = threading.Semaphore(0)
        self.release = threading.Event()
        self.sent: list = []
        self.cancelled: list = []

    def __call__(self, batch, c, deadline=None):
        text = batch[0]
        if text == "bad":
            assert self.waiting.acquire(timeout=_LIMIT)
            return None
        if text.startswith("wait"):
            self.waiting.release()
            until = time.monotonic() + _LIMIT
            while time.monotonic() < until and not self.release.is_set():
                try:
                    embed_request.check_send()
                except embed_request.SendCancelled:
                    self.cancelled.append(text)
                    raise
                time.sleep(0.005)
        self.sent.append(text)
        return [[1.0, 0.0] for _ in batch]


@pytest.fixture
def remote(monkeypatch):
    fake = _Remote()
    monkeypatch.setattr(embed_request, "_send_batch", fake)
    yield fake
    fake.release.set()


@pytest.fixture
def pool():
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        yield executor


def _in_thread(fn):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(fn).result(timeout=_LIMIT)


def test_stop_request_reaches_followup_only():
    background.request_stop()
    assert not background.stop_requested()
    assert background.stop_signal() is None
    with background.followup_scope():
        assert background.stop_requested()
        assert background.stop_signal().is_set()
        assert not background.in_run()
        with pytest.raises(background.StopRequested):
            background.raise_if_stop_requested()
        assert _in_thread(background.stop_requested) is False
        assert _in_thread(background.stop_signal) is None
    assert not background.stop_requested()


def test_nested_followup_scope_keeps_outer():
    with background.followup_scope():
        with background.followup_scope():
            pass
        assert background.in_followup()
    assert not background.in_followup()


def test_permanent_failure_stops_sibling_without_raising(remote):
    assert embeddings.embed(["bad", "wait"], _config()) is None
    assert remote.cancelled == ["wait"]
    assert remote.sent == []


def test_ahead_failure_stops_sibling_before_collect(remote, pool):
    futures = embeddings.send_ahead(["bad", "wait"], _config(), pool)
    _done, pending = concurrent.futures.wait(futures, timeout=_LIMIT)
    assert not pending
    assert remote.cancelled == ["wait"]
    assert remote.sent == []
    assert embeddings.embed(["bad", "wait"], _config(), futures=futures) is None


def test_discard_stops_own_group_only(remote, pool):
    dropped = embed_fill._Sending(["wait-a", "wait-b"], _config(), "w", pool=pool)
    kept = embed_fill._Sending(["wait-c"], _config(), "w", pool=pool)
    for _ in range(3):
        assert remote.waiting.acquire(timeout=_LIMIT)
    dropped.discard({})
    assert sorted(remote.cancelled) == ["wait-a", "wait-b"]
    assert not kept.done()
    remote.release.set()
    assert kept.collect({}) == ([[1.0, 0.0]], False)
    assert remote.sent == ["wait-c"]


def test_ahead_close_stops_running_sends(remote):
    run = SimpleNamespace(ec=_config(provider="infinity"), measure={}, elapsed_ms=0.0)
    ahead = embed_ahead.Ahead("w", run, embed_fill._EmbedGuard("w"), None)
    sending = ahead._send({"a": "wait-a", "b": "wait-b"}, [])
    ahead._waiting.append(([], None, frozenset(), sending, None))
    for _ in range(2):
        assert remote.waiting.acquire(timeout=_LIMIT)
    ahead.close()
    assert sorted(remote.cancelled) == ["wait-a", "wait-b"]
    assert remote.sent == []


def test_user_stop_is_raised_to_caller(remote):
    stop = threading.Event()

    def check():
        if stop.is_set():
            raise embed_request.SendCancelled

    def stop_when_running():
        for _ in range(2):
            remote.waiting.acquire(timeout=_LIMIT)
        stop.set()

    stopper = threading.Thread(target=stop_when_running)
    token = embed_request._send_check.set(check)
    try:
        stopper.start()
        with pytest.raises(embed_request.SendCancelled):
            embeddings.embed(["wait-a", "wait-b"], _config())
    finally:
        embed_request._send_check.reset(token)
        stopper.join(timeout=_LIMIT)
    assert remote.sent == []


@pytest.fixture
def throttled(monkeypatch):
    """1 回目は `Retry-After: 60` の 429、2 回目は成功する送信。"""
    calls: list = []

    def once(texts, c, timeout):
        calls.append(texts)
        if len(calls) == 1:
            raise urllib.error.HTTPError("http://embed.invalid", 429, "busy", {"Retry-After": "60"}, io.BytesIO(b"{}"))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embed_request, "_embed_batch_once", once)
    metering.acc_begin()
    yield calls
    metering.acc_end()


def test_abort_during_retry_wait_prevents_resend(throttled, monkeypatch):
    group = embed_request.SendGroup()
    slept: list = []

    def sleep(seconds):
        slept.append(seconds)
        group.abort()

    monkeypatch.setattr(embed_request, "_sleep", sleep)
    with group.bound(), pytest.raises(embed_request.SendCancelled):
        embed_request._embed_batch(["x"], _config())
    assert len(throttled) == 1
    assert slept == [embed_request._CANCEL_CHECK_SECONDS]


def test_send_without_check_waits_as_before(throttled, monkeypatch):
    slept: list = []
    monkeypatch.setattr(embed_request, "_sleep", slept.append)
    assert embed_request._embed_batch(["x"], _config()) == [[1.0, 0.0]]
    assert len(throttled) == 2
    assert slept == [60]
