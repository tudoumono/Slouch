"""取り込みの run から Infinity へ、回復待ちの永続ジョブの識別子が渡ることを確かめる。"""
import contextlib
import threading
import time
from types import SimpleNamespace

import pytest

from sherpa import embed_request, embedding_choice, es_publish, infinity_recovery, recovery_store, store
from sherpa.es import base, checkpoints, embed_ahead, embed_fill, embed_keep, indices, missing_vectors
from sherpa.ingest import background, recovery_context

WORLD = "w"
EC = {"provider": "infinity", "url": "https://gpu.internal:7997", "model": "sample", "dim": 4, "parallel": 2}
JOB_EC = {**EC, "_recovery_job": "ingest:7"}


def _run(run_id, status="failed", op="refresh", **snapshot):
    return {"id": run_id, "status": status, "extraction_snapshot": {"op": op, **snapshot}}


@pytest.fixture(autouse=True)
def recovery_states(monkeypatch):
    """復旧の状態を試験ごとに手元へ置く。架空の `ingest:7` が、実際の PostgreSQL にある同じ番号のジョブの宛先と照合されたり、上書きしたりしないようにする。"""
    saved, lock = {}, threading.Lock()

    @contextlib.contextmanager
    def locked(job):
        with lock:
            yield

    # `infinity_recovery` は関数を名前で取り込んでいるので、保存先のモジュールと両方を差し替える。
    for module in (recovery_store, infinity_recovery):
        monkeypatch.setattr(module, "locked", locked)
        monkeypatch.setattr(module, "load", lambda job: dict(saved.get(job, {})))
        monkeypatch.setattr(module, "save", lambda job, data: saved.update({job: dict(data)}))
    return saved


@pytest.fixture
def runs(monkeypatch):
    """`store.list_ingest_runs` が返す run（新しい順）。"""
    rows = []
    monkeypatch.setattr(store, "list_ingest_runs", lambda world, limit=50: rows[:limit])
    return rows


@pytest.fixture
def in_run():
    background.bind_run(7)
    try:
        yield
    finally:
        background._stop_event.clear()
        background.unbind_run()


def test_resumed_run_keeps_first_interrupted_id(runs):
    runs += [_run(9, "extracting"), _run(8, interrupted=True), _run(7, op="register", interrupted=True),
             _run(6, "auto_published"), _run(5, interrupted=True)]
    assert recovery_context.job_of(WORLD, 9) == "ingest:7"


@pytest.mark.parametrize("previous", [_run(8), _run(8, "auto_published"), _run(8, op="delete", interrupted=True),
                                      _run(8, op="reconvert", interrupted=True)])
def test_run_after_finished_one_gets_own_id(runs, previous):
    runs += [_run(9, "extracting"), previous]
    assert recovery_context.job_of(WORLD, 9) == "ingest:9"


def test_unrelated_operation_does_not_inherit(runs):
    runs += [_run(9, "extracting", op="reconvert"), _run(8, interrupted=True)]
    assert recovery_context.job_of(WORLD, 9) == "ingest:9"


def test_long_interrupted_chain_is_followed_to_the_start(runs):
    runs += [_run(100, "extracting"), *(_run(i, interrupted=True) for i in range(99, 60, -1)), _run(60, "auto_published")]
    assert recovery_context.job_of(WORLD, 100) == "ingest:61"


def test_unknown_run_is_an_error(runs):
    runs += [_run(8, interrupted=True)]
    with pytest.raises(LookupError):
        recovery_context.job_of(WORLD, 9)


def test_attach_only_for_infinity_in_ingest_run(runs, in_run, recovery_states):
    runs += [_run(7, "extracting")]
    others = [{**EC, "provider": "ollama"}, {**EC, "provider": "openai"}]
    # Infinity の宛先を控えた後は別の提供元が拒まれるので、控えの無いうちに確かめる。
    for other in (None, *others):
        assert recovery_context.attach(WORLD, other) is other
    with embedding_choice.selected("defer"):
        assert recovery_context.attach(WORLD, EC) is EC
    assert recovery_states == {}
    assert recovery_context.attach(WORLD, EC)["_recovery_job"] == "ingest:7"
    assert "_recovery_job" not in EC
    assert set(recovery_states) == {"ingest:7"}
    for other in others:
        with pytest.raises(recovery_context.RecoveryTargetChanged):
            recovery_context.attach(WORLD, other)


def test_attach_does_nothing_outside_ingest_run(monkeypatch):
    monkeypatch.setattr(store, "list_ingest_runs", lambda *a, **k: pytest.fail("run の外で記録を読んだ"))
    assert recovery_context.attach(WORLD, EC) is EC


def test_stop_request_ends_recovery_wait_without_parallel(in_run):
    background.request_stop()
    with pytest.raises(background.StopRequested):
        with checkpoints.watch_recovery(JOB_EC):
            embed_request.check_send()
    with checkpoints.watch_recovery(EC):
        embed_request.check_send()


@pytest.mark.parametrize("wait_check", [True, False])
def test_early_target_check_does_not_wait_for_recovery(monkeypatch, wait_check):
    checked, processed = [], []

    def check(world, ec, *args):
        checked.append(ec)
        return embed_keep.UNCHECKED, None

    monkeypatch.setattr(embed_fill, "_check_target", check)
    monkeypatch.setattr(embed_ahead.Ahead, "_look", lambda self, buf, only_async=False: (["k"], frozenset(), {"k": buf[0]}))
    guard = embed_fill._EmbedGuard(WORLD)
    run = SimpleNamespace(ec=JOB_EC, measure={}, elapsed_ms=0.0)
    ahead = embed_ahead.Ahead(WORLD, run, guard, lambda buf, **kw: processed.append(buf) or True,
                              check_space=False, wait_check=wait_check)
    try:
        assert ahead.put(["text"], only_async=True) is wait_check
    finally:
        ahead.close()
    assert [recovery_context.active(ec) for ec in checked] == [wait_check]
    assert processed == ([["text"]] if wait_check else [])
    assert not guard.gave_up


def test_close_cancels_sends_waiting_for_recovery(monkeypatch):
    started = threading.Event()
    seen = []

    def wait_for_recovery(batch, ec, deadline=None):
        seen.append(ec["_recovery_job"])
        started.set()
        until = time.monotonic() + 10
        while time.monotonic() < until:
            embed_request.check_send()
            time.sleep(0.01)
        pytest.fail("close しても回復待ちが続いた")

    monkeypatch.setattr(embed_request, "_send_batch", wait_for_recovery)
    monkeypatch.setattr(embed_fill, "_check_target", lambda *a: (None, [[1, 0, 0, 0]] * 3))
    monkeypatch.setattr(embed_ahead.Ahead, "_look", lambda self, buf, only_async=False: (["k"], frozenset(), {"k": buf[0]}))
    run = SimpleNamespace(ec=JOB_EC, measure={}, elapsed_ms=0.0)
    ahead = embed_ahead.Ahead(WORLD, run, embed_fill._EmbedGuard(WORLD), lambda buf, **kw: True, check_space=False)
    assert ahead.put(["text"], only_async=True)
    assert started.wait(5)
    began = time.monotonic()
    ahead.close()
    assert time.monotonic() - began < 5
    assert seen == ["ingest:7"]
    assert embed_request._send_check.get() is None


@pytest.fixture
def fillable(monkeypatch, runs, in_run):
    """ベクトルの無い断片が 1 件ある、補充できる索引。"""
    runs += [_run(7, "extracting")]
    monkeypatch.setattr(base, "available", lambda: True)
    monkeypatch.setattr(base, "_settings", lambda settings: {})
    monkeypatch.setattr(base, "_embed_system_settings_snapshot", lambda: {})
    monkeypatch.setattr(base, "_index", lambda world: "idx")
    monkeypatch.setattr(missing_vectors, "embeddings", SimpleNamespace(cfg=lambda *a, **k: {**EC, "parallel": 1}))
    monkeypatch.setattr(indices, "_index_meta", lambda world: {"ingest_no": 1, "dim": 4})
    monkeypatch.setattr(es_publish, "embed_feature_matches", lambda ec, meta: True)
    monkeypatch.setattr(es_publish, "set_write_block", lambda idx, on: True)
    monkeypatch.setattr(missing_vectors, "count_missing_vectors", lambda world: 1)
    monkeypatch.setattr(missing_vectors, "_check_fill_space", lambda *a: None)
    monkeypatch.setattr(checkpoints, "_space_point", lambda world: None)
    monkeypatch.setattr(embed_fill, "_embed_failed_at", {})
    monkeypatch.setattr(embed_fill, "_destination_failed_at", {})


@pytest.mark.parametrize("destination, error", [(True, "fill_incomplete"), (False, None)])
def test_fill_after_exhausted_recovery_is_not_success(fillable, destination, error):
    embed_fill._EmbedGuard(WORLD).failed(destination=destination)
    result = missing_vectors.fill_missing_vectors(WORLD, ingest_no=1)
    assert result["skipped"] == "embed_recently_failed"
    assert result.get("error") == error


@pytest.mark.parametrize("lost, error", [(1, "fill_incomplete"), (0, None)])
def test_fill_reports_vectors_lost_to_destination(monkeypatch, fillable, lost, error):
    pages, configs = [], []

    def missing_pages(idx, keep=None):
        pages.append(keep)
        yield [("id", "text")]

    def fill(world, texts, ec, guard, *, metrics, **kwargs):
        configs.append(ec)
        metrics["destination_failed"] = lost
        return [None], 0, 0

    monkeypatch.setattr(missing_vectors, "_missing_pages", missing_pages)
    monkeypatch.setattr(embed_fill, "_embed_fill", fill)
    result = missing_vectors.fill_missing_vectors(WORLD, ingest_no=1)
    assert result["missing"] == 1
    assert result.get("error") == error
    assert pages == [missing_vectors._RECOVERY_SCROLL]
    assert [ec["_recovery_job"] for ec in configs] == ["ingest:7"]
