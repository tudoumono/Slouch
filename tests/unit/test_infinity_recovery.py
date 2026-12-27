"""Infinity の復旧の調停（仮想の時計・メモリの保存先・架空の接続先）。"""
import io
import json
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import psycopg
import pytest

from sherpa import embed_infinity, embed_request, infinity_recovery, llm_hosts
from sherpa import infinity_recovery_policy as policy
from sherpa import infinity_recovery_probe as probe

JOB = "ingest:1"
START = 1_000_000


def http_error(status):
    return urllib.error.HTTPError("", status, "", None, io.BytesIO())


def config(**extra):
    return {"provider": "infinity", "url": "http://infinity.test:7997", "model": "m", "dim": 2, "_recovery_job": JOB, **extra}


class World:
    """時計・保存先・接続先。`answer(文)` は本文の送信、`probe_answer()` は確認の送信の振る舞い（例外を返せば送出する）。"""

    def __init__(self):
        self.now = START
        self.rows = {}
        self.sent, self.probes = [], []
        self.answer = lambda texts: None
        self.probe_answer = lambda: None
        self._mutex, self._job_lock, self._held = threading.Lock(), threading.Lock(), threading.local()

    def clock(self):
        with self._mutex:
            return self.now

    def sleep(self, seconds):
        assert not self.holding(), "錠を持ったまま待っている"
        with self._mutex:
            self.now += seconds

    def holding(self):
        return getattr(self._held, "on", False)

    @contextmanager
    def locked(self, job):
        with self._job_lock:
            self._held.on = True
            try:
                yield
            finally:
                self._held.on = False

    def load(self, job):
        assert self.holding()
        return json.loads(self.rows.get(job, "{}"))

    def save(self, job, data):
        assert self.holding()
        self.rows[job] = json.dumps(data)

    def put(self, data):
        self.rows[JOB] = json.dumps(data)

    def send(self, texts, c, timeout):
        assert not self.holding(), "錠を持ったまま送っている"
        is_probe = texts == [probe.PROBE_TEXT]
        with self._mutex:
            (self.probes if is_probe else self.sent).append(self.now if is_probe else list(texts))
        result = self.probe_answer() if is_probe else self.answer(texts)
        if isinstance(result, Exception):
            raise result
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def world(monkeypatch):
    w = World()
    for name, value in (("_now", w.clock), ("_monotonic", w.clock), ("_sleep", w.sleep),
                        ("locked", w.locked), ("load", w.load), ("save", w.save)):
        monkeypatch.setattr(infinity_recovery, name, value)
    monkeypatch.setattr(embed_infinity, "send", w.send)
    monkeypatch.setattr(probe, "_target_fault", lambda c: None)

    def no_legacy_sleep(_seconds):
        raise AssertionError("従来の再送が動いている")
    monkeypatch.setattr(embed_request, "_sleep", no_legacy_sleep)
    return w


@pytest.fixture
def failures():
    sink = []
    token = embed_request._failure_sink.set(sink)
    yield sink
    embed_request._failure_sink.reset(token)


def once(*results):
    """順に返し、尽きたら成功。"""
    rest = list(results)
    return lambda *_args: rest.pop(0) if rest else None


def test_success_leaves_no_record(world):
    assert embed_request._embed_batch(["a"], config()) == [[1.0, 0.0]]
    assert infinity_recovery.status(JOB) == {} and world.rows == {}


@pytest.mark.parametrize(("error", "reason"), [
    (http_error(429), "http_429"), (http_error(503), "http_503"), (TimeoutError(), "timeout"),
    (ConnectionError(), "transport")])
def test_transient_failure_waits_probes_once_and_resends(world, error, reason):
    world.answer = once(error)
    assert embed_request._embed_batch(["a"], config()) == [[1.0, 0.0]]
    assert world.sent == [["a"], ["a"]] and world.probes == [START + 30]
    assert infinity_recovery.status(JOB) == {
        "state": "recovered", "reason": reason, "first_reason": reason, "last_reason": reason, "limit": None,
        "consecutive": 1, "total_checks": 1, "wait_seconds": 30, "resumes": 1, "next_at": None}


def test_a_server_that_stays_down_stops_after_12_checks_with_the_original_failure(world, failures):
    world.answer, world.probe_answer = once(http_error(503)), lambda: ConnectionError()
    assert embed_request._embed_batch(["a"], config()) is None
    assert len(world.sent) == 1
    gaps = [b - a for a, b in zip([START, *world.probes], world.probes)]
    assert gaps == [30, 60, 120, 240, 480, 900, 900, 900, 900, 900, 900, 900]
    status = infinity_recovery.status(JOB)
    assert (status["state"], status["reason"], status["consecutive"], status["wait_seconds"]) == ("manual", "http_503", 12, 7230)
    assert [(f.kind, f.status) for f in failures] == [("http", 503)]

    failures.clear()
    assert embed_request._embed_batch(["b"], config()) is None   # 手動待ちの間は、次のまとまりも送らない
    assert len(world.sent) == 1 and len(world.probes) == 12
    assert [(f.kind, f.status) for f in failures] == [("http", 503)]


def test_a_batch_that_keeps_failing_after_recovery_resumes_at_most_6_times(world):
    world.answer = lambda texts: http_error(503)
    assert embed_request._embed_batch(["a"], config()) is None
    assert (len(world.sent), len(world.probes)) == (7, 6)
    status = infinity_recovery.status(JOB)
    assert (status["state"], status["resumes"]) == ("manual", 6)


def test_total_wait_never_exceeds_6_hours(world):
    world.answer = lambda texts: http_error(503)
    world.probe_answer = once(*([ConnectionError()] * 11 + [None]) * 3)
    assert embed_request._embed_batch(["a"], config()) is None
    status = infinity_recovery.status(JOB)
    assert status["state"] == "manual" and status["wait_seconds"] <= 6 * 3600 and status["total_checks"] <= 36
    assert world.now - START <= 6 * 3600


@pytest.mark.parametrize("error", [http_error(400), http_error(401), http_error(404), llm_hosts.PreflightRejected("x"),
                                   embed_infinity.UnrecoverableTransport(), RuntimeError("x")])
def test_other_failures_are_not_resent(world, failures, error):
    world.answer = once(error)
    assert embed_request._embed_batch(["a"], config()) is None
    assert len(world.sent) == 1 and world.probes == [] and world.rows == {} and len(failures) == 1


@pytest.mark.parametrize(("error", "reason"), [
    (http_error(401), "http_401"), (llm_hosts.PreflightRejected("x"), "preflight_rejected"),
    (embed_infinity.UnrecoverableTransport(), "transport_unrecoverable"), (RuntimeError("x"), "unknown")])
def test_a_non_transient_check_fails_the_job_and_keeps_the_original_failure(world, failures, error, reason):
    world.answer, world.probe_answer = once(http_error(503)), lambda: error
    assert embed_request._embed_batch(["a"], config()) is None
    assert len(world.sent) == 1 and len(world.probes) == 1
    status = infinity_recovery.status(JOB)
    assert (status["state"], status["reason"], status["next_at"]) == ("failed", reason, None)
    assert [(f.kind, f.status) for f in failures] == [("http", 503)]


def test_changed_settings_stop_the_job_without_sending(world, monkeypatch):
    world.answer = once(http_error(503))
    monkeypatch.setattr(probe, "_target_fault", lambda c: "target_changed")
    assert embed_request._embed_batch(["a"], config()) is None
    assert len(world.sent) == 1 and world.probes == []
    assert infinity_recovery.status(JOB)["reason"] == "target_changed"


def test_parallel_sends_share_one_incident_and_one_check(world, monkeypatch):
    # 待つスレッドが仮想の時計を進めるので、確認中に受け持ちの期限が切れないようにする
    monkeypatch.setattr(policy, "LEASE_SECONDS", 10 ** 9)
    barrier, seen, mutex = threading.Barrier(4), set(), threading.Lock()

    def answer(texts):
        with mutex:
            first = texts[0] not in seen
            seen.add(texts[0])
        if first:
            barrier.wait(timeout=10)
            return http_error(503)
        return None
    world.answer = answer
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda t: embed_request._embed_batch([t], config()), "abcd"))
    assert results == [[[1.0, 0.0]]] * 4
    assert len(world.sent) == 8 and len(world.probes) == 1
    assert infinity_recovery.status(JOB)["resumes"] == 1


def test_a_late_failure_from_before_the_recovery_is_not_a_new_incident(world):
    failure = embed_request.EmbedFailure("http", status=503, error_type="HTTPError")
    recovered = policy.settle(policy.begin({}, failure, START), "ok", None, START)
    world.put(recovered)
    infinity_recovery._report(JOB, 0, failure)
    assert json.loads(world.rows[JOB]) == recovered


def test_restart_continues_the_reserved_wait_without_extra_checks(world):
    failure = embed_request.EmbedFailure("http", status=503, error_type="HTTPError")
    world.put(policy.reserve(policy.begin({}, failure, START), START))
    assert embed_request._embed_batch(["a"], config()) == [[1.0, 0.0]]
    assert world.probes == [START + 60] and world.sent == [["a"]]
    assert infinity_recovery.status(JOB)["total_checks"] == 2


def test_restart_during_a_check_counts_it_as_used(world):
    failure = embed_request.EmbedFailure("http", status=503, error_type="HTTPError")
    world.put(policy.claim(policy.begin({}, failure, START - 30), "gone", START))
    assert embed_request._embed_batch(["a"], config()) == [[1.0, 0.0]]
    assert len(world.probes) == 1 and world.probes[0] >= START + policy.LEASE_SECONDS + 60
    assert infinity_recovery.status(JOB)["total_checks"] == 2


def test_an_expired_check_does_not_overwrite_the_state(world):
    failure = embed_request.EmbedFailure("http", status=503, error_type="HTTPError")
    current = policy.claim(policy.begin({}, failure, START), "other", START)
    world.put(current)
    infinity_recovery._probe(JOB, config(), "mine")
    assert json.loads(world.rows[JOB]) == current


def test_stop_request_ends_the_wait(world):
    world.answer = once(http_error(503))

    def check():
        if world.now >= START + 5:
            raise embed_request.SendCancelled
    token = embed_request._send_check.set(check)
    try:
        with pytest.raises(embed_request.SendCancelled):
            embed_request._embed_batch(["a"], config())
    finally:
        embed_request._send_check.reset(token)
    assert world.now == START + 5 and world.probes == []
    assert infinity_recovery.status(JOB)["state"] == "waiting"


def test_timeout_is_halved_only_after_recovery(world):
    world.answer = lambda texts: TimeoutError() if len(texts) > 2 else None
    token = embed_request._send_wrap.set(lambda part, send: send(part))
    try:
        got = embed_request._send_batch(list("abcd"), config(batch=4), None)
    finally:
        embed_request._send_wrap.reset(token)
    assert len(got) == 4 and world.sent == [list("abcd"), ["a", "b"], ["c", "d"]] and len(world.probes) == 1


def test_an_unusable_store_stops_the_send(world, failures, monkeypatch):
    def broken(job):
        raise OSError("db")
    monkeypatch.setattr(infinity_recovery, "load", broken)
    assert embed_request._embed_batch(["a"], config()) is None
    assert world.sent == [] and failures[0].error_type == "OSError"


OCR_JOB = "ocr:1"
DOWN = embed_request.EmbedFailure("http", status=503, error_type="HTTPError")


@pytest.fixture
def ocr(world, monkeypatch):
    """待てば失敗する世界。時計は試験だけが進める。"""
    def no_sleep(_seconds):
        raise AssertionError("OCR のジョブが待っている")
    monkeypatch.setattr(infinity_recovery, "_sleep", no_sleep)
    return world


def ocr_send(texts=("a",)):
    return embed_request._embed_batch(list(texts), config(_recovery_job=OCR_JOB))


def ocr_put(world, data):
    world.rows[OCR_JOB] = json.dumps(data)


def manual_state(**counts):
    return policy.reserve({**policy.begin({}, DOWN, START), "consecutive": policy.MAX_CONSECUTIVE, **counts}, START)


def test_ocr_returns_at_once_and_checks_only_when_called_after_the_reserved_time(ocr, failures):
    ocr.answer = once(http_error(503))
    assert ocr_send() is None
    assert infinity_recovery.status(OCR_JOB)["next_at"] == START + 30
    ocr.now += 29
    assert ocr_send() is None
    assert ocr.sent == [["a"]] and ocr.probes == []
    assert [(f.kind, f.status) for f in failures] == [("http", 503)]
    ocr.now += 1
    assert ocr_send() == [[1.0, 0.0]]
    assert ocr.sent == [["a"], ["a"]] and ocr.probes == [START + 30]
    assert infinity_recovery.status(OCR_JOB)["state"] == "recovered"


def test_ocr_failed_check_reserves_the_next_one_and_keeps_the_original_failure(ocr, failures):
    ocr_put(ocr, policy.begin({}, DOWN, START - 30))
    ocr.probe_answer = lambda: ConnectionError()
    assert ocr_send() is None
    assert ocr.sent == [] and ocr.probes == [START]
    status = infinity_recovery.status(OCR_JOB)
    assert (status["state"], status["next_at"], status["total_checks"], status["wait_seconds"]) == ("waiting", START + 60, 2, 90)
    assert [(f.kind, f.status) for f in failures] == [("http", 503)]


def test_ocr_budget_accumulates_across_calls_until_manual(ocr):
    ocr_put(ocr, policy.begin({}, DOWN, START))
    ocr.probe_answer = lambda: ConnectionError()
    for _ in range(policy.MAX_CONSECUTIVE):
        ocr.now = infinity_recovery.status(OCR_JOB)["next_at"]
        assert ocr_send() is None
    status = infinity_recovery.status(OCR_JOB)
    assert (status["state"], status["wait_seconds"], len(ocr.probes)) == ("manual", 7230, 12)
    assert ocr_send() is None
    assert ocr.sent == [] and len(ocr.probes) == 12


def test_ocr_does_not_wait_for_a_check_held_by_another(ocr):
    ocr_put(ocr, policy.claim(policy.begin({}, DOWN, START - 30), "other", START))
    assert ocr_send() is None   # ほかが確認中
    assert infinity_recovery.status(OCR_JOB)["total_checks"] == 1
    ocr.now += policy.LEASE_SECONDS
    assert ocr_send() is None   # 確認が途中で消えた。次の 1 回を予約するだけ
    assert infinity_recovery.status(OCR_JOB)["total_checks"] == 2
    assert ocr.sent == [] and ocr.probes == []


def test_ocr_timeout_is_sent_smaller_in_the_next_call(ocr):
    ocr.answer = once(TimeoutError())
    sink = []
    token = embed_request._timeout_sink.set(sink)
    try:
        assert ocr_send("abcd") is None
        assert sink == []   # 復旧を確かめるまで、件数を減らした送り直しもさせない
        ocr.now += 30
        assert ocr_send("abcd") is None
        assert sink == [True] and len(ocr.probes) == 1 and len(ocr.sent) == 1
        assert ocr_send("ab") == [[1.0, 0.0]] * 2
    finally:
        embed_request._timeout_sink.reset(token)


def test_manual_retry_checks_once_and_returns_to_manual(ocr, failures):
    ocr_put(ocr, manual_state())
    before = infinity_recovery.status(OCR_JOB)
    ocr.probe_answer = lambda: ConnectionError()
    assert infinity_recovery.request_manual_retry(OCR_JOB) is True
    assert infinity_recovery.request_manual_retry(OCR_JOB) is False
    assert ocr.probes == [] and ocr.sent == []
    assert ocr_send() is None and ocr_send() is None
    status = infinity_recovery.status(OCR_JOB)
    assert len(ocr.probes) == 1 and ocr.sent == []
    assert (status["state"], status["total_checks"]) == ("manual", before["total_checks"] + 1)
    assert (status["wait_seconds"], status["resumes"]) == (before["wait_seconds"], before["resumes"])
    assert [(f.kind, f.status) for f in failures] == [("http", 503)]
    assert infinity_recovery.request_manual_retry(OCR_JOB) is False
    ocr.now += policy.MANUAL_INTERVAL
    assert infinity_recovery.request_manual_retry(OCR_JOB) is True


def test_manual_retry_sends_after_a_good_check_without_a_new_budget(ocr):
    ocr_put(ocr, manual_state(total_checks=policy.MAX_CHECKS))
    assert infinity_recovery.request_manual_retry(OCR_JOB) is True
    ocr.answer = lambda texts: http_error(503)
    assert ocr_send() is None
    assert ocr.sent == [["a"]] and len(ocr.probes) == 1
    assert infinity_recovery.status(OCR_JOB)["state"] == "manual"   # 次の障害では、自動の確認を始めない


def test_manual_retry_of_an_ingest_job_does_not_restart_the_automatic_checks(world):
    world.put(manual_state())
    world.probe_answer = lambda: ConnectionError()
    assert infinity_recovery.request_manual_retry(JOB) is True
    assert embed_request._embed_batch(["a"], config()) is None
    assert len(world.probes) == 1 and world.sent == [] and world.now == START


def test_an_authentication_failure_is_not_retried_by_the_manual_retry(ocr):
    ocr_put(ocr, manual_state())
    ocr.probe_answer = lambda: http_error(401)
    assert infinity_recovery.request_manual_retry(OCR_JOB) is True
    assert ocr_send() is None
    status = infinity_recovery.status(OCR_JOB)
    assert (status["state"], status["reason"]) == ("failed", "http_401")
    ocr.now += 86400
    assert infinity_recovery.request_manual_retry(OCR_JOB) is False
    assert ocr_send() is None
    assert ocr.sent == [] and len(ocr.probes) == 1


def test_a_manual_retry_without_a_record_changes_nothing(ocr):
    assert infinity_recovery.request_manual_retry(OCR_JOB) is False
    assert ocr.rows == {}


def test_a_stop_before_the_check_is_sent_keeps_the_manual_retry(ocr):
    ocr_put(ocr, manual_state())
    assert infinity_recovery.request_manual_retry(OCR_JOB) is True
    allowed = infinity_recovery.status(OCR_JOB)
    ocr.probe_answer = lambda: embed_request.SendCancelled()
    with pytest.raises(embed_request.SendCancelled):
        ocr_send()
    assert infinity_recovery.status(OCR_JOB) == allowed and ocr.sent == []
    ocr.probe_answer = lambda: None
    assert ocr_send() == [[1.0, 0.0]]


def test_a_stop_during_a_check_is_reported_even_if_the_store_fails(ocr, monkeypatch):
    ocr_put(ocr, policy.begin({}, DOWN, START - 30))

    def stop():
        monkeypatch.setattr(infinity_recovery, "load", broken)
        return embed_request.SendCancelled()

    def broken(_job):
        raise psycopg.OperationalError("db")
    ocr.probe_answer = stop
    with pytest.raises(embed_request.SendCancelled):
        ocr_send()
    assert ocr.sent == []


def test_a_recovery_that_cannot_be_saved_is_not_followed_by_a_send(ocr, monkeypatch):
    ocr_put(ocr, policy.begin({}, DOWN, START - 30))

    def save(job, data):
        if data["state"] == "recovered":
            raise psycopg.OperationalError("db")
        ocr.save(job, data)
    monkeypatch.setattr(infinity_recovery, "save", save)
    assert ocr_send() is None
    assert len(ocr.probes) == 1 and ocr.sent == []


LATE = START + policy.MAX_ELAPSED_SECONDS + 1


def saved(world, job):
    data = json.loads(world.rows[job])
    return data["state"], data.get("limit")


@pytest.mark.parametrize("job", [JOB, OCR_JOB])
@pytest.mark.parametrize("claimed", [False, True])
def test_a_restart_after_the_elapsed_limit_neither_checks_nor_sends(world, failures, job, claimed):
    data = policy.begin({}, DOWN, START)
    world.rows[job] = json.dumps(policy.claim(data, "gone", START + 30) if claimed else data)
    world.now = LATE
    assert infinity_recovery.status(job)["state"] == "manual"
    assert embed_request._embed_batch(["a"], config(_recovery_job=job)) is None
    assert world.sent == [] and world.probes == [] and world.now == LATE
    assert saved(world, job) == ("manual", "elapsed_seconds")
    assert [(f.kind, f.status) for f in failures] == [("http", 503)]


def test_a_recovered_job_sends_after_the_elapsed_limit_until_the_next_failure(world):
    world.put(policy.settle(policy.begin({}, DOWN, START), "ok", None, START + 30))
    world.now = LATE
    assert embed_request._embed_batch(["a"], config()) == [[1.0, 0.0]]
    assert infinity_recovery.status(JOB)["state"] == "recovered"
    world.answer = once(http_error(503))
    assert embed_request._embed_batch(["b"], config()) is None
    assert world.sent == [["a"], ["b"]] and world.probes == []
    assert saved(world, JOB) == ("manual", "elapsed_seconds")


def test_a_clock_set_back_between_sends_does_not_return_the_elapsed_time(world):
    world.put(policy.settle(policy.begin({}, DOWN, START), "ok", None, START + 30))
    for world.now in (LATE - 101, START - 86400):
        assert embed_request._embed_batch(["a"], config()) == [[1.0, 0.0]]
    world.now += 101
    world.answer = once(http_error(503))
    assert embed_request._embed_batch(["a"], config()) is None
    assert world.probes == [] and saved(world, JOB) == ("manual", "elapsed_seconds")


def test_a_check_that_ends_after_the_elapsed_limit_is_not_followed_by_a_send(ocr):
    ocr_put(ocr, policy.begin({}, DOWN, START))
    ocr.now = LATE - 11

    def slow():
        ocr.now += 20
    ocr.probe_answer = slow
    assert ocr_send() is None
    assert len(ocr.probes) == 1 and ocr.sent == []
    assert saved(ocr, OCR_JOB) == ("manual", "elapsed_seconds")


def test_manual_retry_is_accepted_for_a_wait_that_passed_the_elapsed_limit(ocr):
    ocr_put(ocr, policy.begin({}, DOWN, START))
    ocr.now = LATE
    assert infinity_recovery.request_manual_retry(OCR_JOB) is True
    assert ocr_send() == [[1.0, 0.0]]
    assert len(ocr.probes) == 1 and infinity_recovery.status(OCR_JOB)["state"] == "recovered"
    ocr.answer = once(http_error(503))
    assert ocr_send() is None
    assert len(ocr.probes) == 1 and saved(ocr, OCR_JOB) == ("manual", "elapsed_seconds")


def test_without_a_job_the_existing_retry_is_unchanged(world, monkeypatch):
    waits = []
    monkeypatch.setattr(embed_request, "_sleep", waits.append)
    world.answer = once(http_error(503))
    c = config()
    del c["_recovery_job"]
    assert embed_request._embed_batch(["a"], c) == [[1.0, 0.0]]
    assert waits == [1] and world.rows == {} and world.probes == []
