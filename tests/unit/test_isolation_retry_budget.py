"""課金先の再送停止・切り分けの再送の予算・元の障害と直近の失敗の区別（送信は全部差し替え・外部へは送らない）。"""
import io
import json
import urllib.error
from contextlib import contextmanager

import pytest

from sherpa import embed_infinity, embed_request, infinity_recovery
from sherpa import infinity_recovery_policy as policy
from sherpa import infinity_recovery_probe as probe
from sherpa.embed_request import ISOLATED, EmbedFailure, Isolation

JOB = "ingest:1"
CONTROL = [embed_request._CONTROL_TEXT]
VEC = [1.0, 0.0]


def _http(code):
    return urllib.error.HTTPError("", code, "", None, io.BytesIO())


def _config(provider, **extra):
    return {"provider": provider, "url": "http://embed.invalid", "model": "m", "key": "dummy", "dim": 2, "batch": 8, **extra}


def _infinity():
    return _config("infinity", _recovery_job=JOB)


def _then(*results, rest=lambda texts: None):
    """順に返し、尽きたら `rest(文)`。"""
    left = list(results)
    return lambda texts: left.pop(0) if left else rest(texts)


def _refuse_bad(texts):
    return _http(400) if "bad" in texts else None


@pytest.fixture
def failures():
    sink = []
    token = embed_request._failure_sink.set(sink)
    yield sink
    embed_request._failure_sink.reset(token)


def _send(texts, c, isolation):
    """取り込みと同じ印を立てて 1 バッチ送る。"""
    token = embed_request._isolation.set(isolation)
    wrap_token = embed_request._send_wrap.set(lambda part, send: send(part))
    try:
        return embed_request._send_batch(texts, c, None)
    finally:
        embed_request._send_wrap.reset(wrap_token)
        embed_request._isolation.reset(token)


class Wire:
    """`rule(文)` が例外を返せば失敗、None なら成功。`probe_rule` は復旧の確認の振る舞い。"""

    def __init__(self):
        self.now, self.row = 1_000_000, "{}"
        self.calls, self.probes = [], 0
        self.rule = self.probe_rule = lambda texts: None

    def send(self, texts, c, timeout=60):
        if texts == [probe.PROBE_TEXT]:
            self.probes += 1
            exc = self.probe_rule(texts)
        else:
            self.calls.append(list(texts))
            exc = self.rule(texts)
        if exc is not None:
            raise exc
        return [list(VEC) for _ in texts]

    def sleep(self, seconds):
        self.now += seconds

    @contextmanager
    def locked(self, job):
        yield

    def load(self, job):
        return json.loads(self.row)

    def save(self, job, data):
        self.row = json.dumps(data)


@pytest.fixture
def wire(monkeypatch):
    w = Wire()
    monkeypatch.setattr(embed_request, "_embed_batch_once", w.send)
    monkeypatch.setattr(embed_request, "_sleep", lambda seconds: None)
    return w


@pytest.fixture
def infinity(monkeypatch):
    w = Wire()
    for name, value in (("_now", lambda: w.now), ("_monotonic", lambda: w.now), ("_sleep", w.sleep),
                        ("locked", w.locked), ("load", w.load), ("save", w.save)):
        monkeypatch.setattr(infinity_recovery, name, value)
    monkeypatch.setattr(embed_infinity, "send", w.send)
    monkeypatch.setattr(probe, "_target_fault", lambda c: None)
    return w


@pytest.mark.parametrize("exc", [_http(500), _http(502), _http(503), _http(504), _http(524), TimeoutError(),
                                 ConnectionResetError()])
def test_billed_send_with_unknown_result_is_sent_once(wire, failures, exc):
    wire.rule = lambda texts: exc
    isolation = Isolation()

    assert _send(["a", "b"], _config("openai"), isolation) is None
    assert _send(["c"], _config("openai"), isolation) is None

    assert wire.calls == [["a", "b"]]
    assert isolation.stopped and failures


def test_billed_rate_limit_is_still_retried(wire):
    wire.rule = _then(_http(429))
    isolation = Isolation(max_sends=0)

    assert _send(["a"], _config("openai"), isolation) == [VEC]
    assert len(wire.calls) == 2 and not isolation.stopped


def test_unbilled_server_error_is_still_retried(wire):
    wire.rule = _then(_http(503))
    assert _send(["a"], _config("ollama"), Isolation()) == [VEC]
    assert len(wire.calls) == 2


def test_billed_unknown_result_while_isolating_keeps_the_refusal_as_the_origin(wire, failures):
    wire.rule = lambda texts: _refuse_bad(texts) or _http(500)
    isolation = Isolation()

    assert _send(["bad"], _config("openai"), isolation) is None

    assert wire.calls == [["bad"], CONTROL] and isolation.stopped
    assert (failures[0].status, failures[0].last.status) == (400, 500)


def test_infinity_normal_resend_does_not_use_the_budget(infinity):
    infinity.rule = _then(_http(503))
    assert _send(["a"], _infinity(), Isolation(max_sends=0)) == [VEC]
    assert infinity.calls == [["a"], ["a"]] and infinity.probes == 1


def test_infinity_resend_while_isolating_uses_the_budget(infinity, failures):
    infinity.rule = _then(_http(400), _http(503), rest=_refuse_bad)
    isolation = Isolation(max_sends=2)

    assert _send(["bad"], _infinity(), isolation) == [ISOLATED]

    assert infinity.calls == [["bad"], CONTROL, CONTROL]
    assert isolation.exhausted and not failures


def test_infinity_does_not_wait_for_a_resend_it_cannot_afford(infinity, failures):
    infinity.rule = _then(_http(400), rest=lambda texts: _http(503))
    isolation = Isolation(max_sends=1)
    started = infinity.now

    assert _send(["bad"], _infinity(), isolation) is None

    assert infinity.calls == [["bad"], CONTROL]
    assert infinity.probes == 0 and infinity.now == started
    assert (failures[0].status, failures[0].last.status) == (400, 503)
    assert infinity_recovery.status(JOB)["state"] == "waiting"


def test_infinity_refusal_after_recovery_is_isolated_by_the_latest_failure(infinity):
    infinity.rule = _then(_http(503), rest=_refuse_bad)
    isolation = Isolation(max_sends=4)   # 決まった文 2 回と、半分ずつの 2 回だけ

    assert _send(["a", "bad"], _infinity(), isolation) == [VEC, ISOLATED]

    assert infinity.calls == [["a", "bad"], ["a", "bad"], CONTROL, ["a"], ["bad"], CONTROL]
    assert isolation.exhausted and not isolation.stopped


def test_infinity_reports_the_original_and_the_latest_failure(infinity, failures):
    infinity.rule = _then(_http(503), ConnectionError())
    infinity.probe_rule = _then(None, rest=lambda texts: ConnectionError())

    assert embed_request._embed_batch(["a"], _infinity()) is None

    assert len(infinity.calls) == 2 and len(failures) == 1
    assert policy.reason_of(failures[0]) == "http_503"
    assert policy.reason_of(failures[0].last) == "transport"


def test_store_failure_after_an_incident_stops_the_run_and_keeps_the_incident(infinity, failures, monkeypatch):
    def broken(job, data):
        raise OSError("db")
    monkeypatch.setattr(infinity_recovery, "save", broken)
    infinity.rule = lambda texts: _http(503)
    isolation = Isolation()

    assert _send(["a"], _infinity(), isolation) is None

    assert infinity.calls == [["a"]] and isolation.stopped
    assert (failures[0].status, failures[0].last.error_type) == (503, "OSError")


def test_the_same_failure_again_is_not_a_separate_latest_failure():
    down, refused = EmbedFailure("http", status=503), EmbedFailure("http", status=401)
    assert down.then(EmbedFailure("http", status=503)) == down and down.latest == down
    assert down.then(refused).latest == refused
    assert down.then(refused).then(down) == down
