"""並列送信の早期打ち切り後に見つかった例外を、黙って捨てないこと（送信は全部差し替え・外部へは送らない）。"""
import concurrent.futures
import errno
import threading

import pytest

from sherpa import embed_request, embeddings, metering
from sherpa.embed_request import MISSED, EmbedFailure
from sherpa.ingest import background

VEC = [1.0, 0.5, 0.25, 0.125]
SECRET = "dummy-secret-in-message"
TEXTS = ["first", "ok", "broken"]


@pytest.fixture
def run(monkeypatch):
    """3 バッチを同時に走らせ、必ず `first` の結果から受け取らせる。`run(first, error, isolation)` の `first` は先頭バッチの振る舞い。"""
    logs: list = []
    sink: list = []
    metrics: dict = {}
    monkeypatch.setattr(concurrent.futures, "as_completed", lambda futures: iter(list(futures)))
    monkeypatch.setattr(embed_request._log, "warning", lambda message, *args: logs.append(message % args))
    monkeypatch.setattr(metering, "record", lambda *a, **k: None)
    monkeypatch.setattr(background, "active_run_id", lambda: None)

    def call(first, error, isolation=None):
        started = threading.Barrier(len(TEXTS))   # 未着手のまま取り消されるバッチを作らない

        def send(batch, c, deadline):
            started.wait(5)
            if batch == ["broken"]:
                raise error
            metering.acc_add(None)
            return first() if batch == ["first"] else [list(VEC)]

        monkeypatch.setattr(embed_request, "_send_batch", send)
        c = {"provider": "ollama", "url": "http://embed.invalid", "model": "m", "dim": 4, "batch": 1, "parallel": 3}
        sink_token = embed_request._failure_sink.set(sink)
        token = embed_request._isolation.set(isolation)
        try:
            return embeddings.embed(TEXTS, c, metrics=metrics)
        finally:
            embed_request._isolation.reset(token)
            embed_request._failure_sink.reset(sink_token)

    call.logs, call.sink, call.metrics = logs, sink, metrics
    return call


def _unavailable():
    embed_request._note_failure(EmbedFailure("http", status=503))


def _halted():
    raise embed_request.SendCancelled


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, SECRET), RuntimeError(SECRET), MemoryError(SECRET)])
def test_cleanup_error_stops_the_run_and_keeps_finished_vectors(run, error):
    isolation = embed_request.Isolation()

    assert run(_unavailable, error, isolation) == [MISSED, VEC, MISSED]

    assert isolation.stopped
    assert [failure.status for failure in run.sink] == [503]   # 元の失敗のまま
    assert run.metrics["api_calls"] == 2
    assert len(run.logs) == 1 and type(error).__name__ in run.logs[0] and SECRET not in run.logs[0]


def test_cleanup_error_is_the_reason_when_the_first_batch_was_only_halted(run):
    """例外を出したバッチのせいで止められたバッチを先に受け取っても、理由の無い失敗にしない。"""
    assert run(_halted, RuntimeError(SECRET)) is None

    assert run.sink == [EmbedFailure("error", error_type="RuntimeError")]
    assert len(run.logs) == 1


def test_cleanup_error_does_not_replace_the_raised_error(run):
    original = ValueError("original")

    def fail():
        raise original

    with pytest.raises(ValueError) as caught:
        run(fail, OSError(SECRET))

    assert caught.value is original
    assert run.sink == []
    assert len(run.logs) == 1 and "count=1 error_types=OSError" in run.logs[0]
