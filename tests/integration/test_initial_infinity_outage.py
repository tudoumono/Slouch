"""初回登録の前から Infinity が 503 で、次元の実測から失敗するときの登録を、実アプリの経路で確かめる。

- 短時間で直れば、人の操作なしで待ってから、全部のベクトルが付いた索引を公開する。
- 直らなければ、本文検索だけの索引を正常な公開として出さない。
- 実測の途中で中断したら、続きの登録は上限を引き継ぎ、割り当てを外した後でも別の接続先へ確認文を送らない。

相手は test_unattended_infinity.py と同じ loopback の互換サーバー（合成ベクトル）。PG・ES・Neo4j は実物を使う。
速めるのは復旧の時計と待ち、通常の再送の間隔だけで、送信・確認・保存・公開は実装のまま動かす。
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import test_unattended_infinity as unattended
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, embedding_choice, infinity_recovery, keys, store
from sherpa import infinity_recovery_policy as policy
from sherpa.es import indices
from sherpa.ingest import background, ingest_worker, recovery_context, resume
from sherpa.publication import binding, state
from sherpa.store import db

pytestmark = pytest.mark.slow

# 確認の上限まで（合計 7230 秒）を約 1 分にする。速めすぎると、確認中の受け持ちが実際の通信の間に期限切れになる
SPEED = 120

base_world = unattended.world
foreign = unattended.foreign


@pytest.fixture
def world(base_world):
    """途中で失敗した試験の依頼を順番待ちのまま残さない。残すと、次の試験の登録が 409 になるか、次の試験がその依頼を実行する。"""
    try:
        yield base_world
    finally:
        db._ensure()
        with db._connect() as c:
            c.execute("UPDATE ingest_runs SET status='failed' WHERE kb_id=%s AND version=%s AND status='queued'",
                      (db._KB_ID, base_world))


class DownFromStart(unattended.InfinityServer):
    """最初の要求から `recover` を呼ぶまで 503 を返す。資料を含まない要求（次元の実測など）の拒否は、空の並びで `refused` に控える。"""

    def __init__(self):
        super().__init__()
        self._down = True

    def _post(self, path, body):
        status, payload = super()._post(path, body)
        if status == 503 and not any(unattended.MARKER.search(text) for text in body["input"]):
            with self._lock:
                self.refused.append([])
        return status, payload


@pytest.fixture
def server():
    running = DownFromStart()
    try:
        yield running
    finally:
        running.close()


@pytest.fixture
def fast_wait(monkeypatch):
    """復旧の時計と待ちを同じ倍率で速める。待つたびに時計を飛ばすと、並行する待ちの分だけ余計に進む。"""
    wall, start = time.time(), time.monotonic()

    def elapsed():
        return (time.monotonic() - start) * SPEED

    monkeypatch.setattr(infinity_recovery, "_now", lambda: wall + elapsed())
    monkeypatch.setattr(infinity_recovery, "_monotonic", elapsed)
    monkeypatch.setattr(infinity_recovery, "_sleep", lambda seconds: time.sleep(seconds / SPEED))


@pytest.fixture
def deferrals(monkeypatch):
    """取り込みの run の中で「埋め込みを後回しにする指定」を判定した結果の控え。判定そのものは変えない。"""
    seen, deferred = [], embedding_choice.deferred

    def observe(*args, **kwargs):
        value = deferred(*args, **kwargs)
        if background.active_run_id() is not None:
            seen.append(bool(value))
        return value

    monkeypatch.setattr(embedding_choice, "deferred", observe)
    return seen


@pytest.fixture
def recovery_jobs(monkeypatch):
    """取り込みの run の中で決まった復旧のジョブの控え（run の番号 → 識別子の集合）。判定そのものは変えない。
    操作名は run が拾われたときに記録されるので、受付直後に試験から `job_of` を呼んでも、続きかどうかは分からない。
    """
    seen, job_of = {}, recovery_context.job_of

    def observe(world, run_id):
        job = job_of(world, run_id)
        if background.active_run_id() == run_id:
            seen.setdefault(run_id, set()).add(job)
        return job

    monkeypatch.setattr(recovery_context, "job_of", observe)
    return seen


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    return root, unattended.write_books(root)


def register(world, root):
    """後回しを指定せずに登録し、run の番号を返す。"""
    response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
    assert response.status_code in (200, 202), response.text
    run_id = response.json()["run_id"]
    assert infinity_recovery.status(f"ingest:{run_id}") == {}
    return run_id


def check_failed_before_documents(server, deferrals):
    """後回しの指定ではなく、資料を 1 件も送らないうちの 503 で止まったことを確かめる。"""
    assert server.refused, "次元の実測が互換サーバーに届いていません"
    assert not any(server.refused), "次元が決まる前に資料を送っています"
    assert deferrals and not any(deferrals), "後回しの指定として扱われています"


def test_initial_registration_waits_and_publishes_vectors(server, foreign, world, fast_wait, deferrals, docs):
    root, sources = docs
    started_at = time.time()
    run_id = register(world, root)

    drained, waiting = unattended.drain_through_outage(server, world, run_id)

    assert drained == 1
    check_failed_before_documents(server, deferrals)
    unattended.check_status(waiting, infinity_recovery.status(f"ingest:{run_id}"), started_at)
    # 質問の送信も控えに入るので、検索より先に確かめる
    assert sorted(group for request in server.accepted for group in request) == unattended.expected_groups()
    unattended.check_published(world, run_id)
    with binding.bind(world, state.read(world)["live"]):
        unattended.check_search(world)
    assert foreign == []
    assert server.unexpected == []
    assert unattended.source_digests(root) == sources


def test_initial_registration_is_not_published_while_down(server, foreign, world, fast_wait, deferrals, docs):
    root, sources = docs
    run_id = register(world, root)

    watchdog = threading.Timer(unattended.TIMEOUT, background.request_stop)
    watchdog.start()
    try:
        drained = drain_ingest_queue()
    finally:
        watchdog.cancel()

    assert drained == 1
    check_failed_before_documents(server, deferrals)
    assert server.accepted == []
    # 時間切れの停止要求で終わった回は `waiting` のままなので、ここで区別できる
    stopped = infinity_recovery.status(f"ingest:{run_id}")
    assert stopped.get("state") == "manual", stopped
    status = unattended.run_record(world, run_id)["status"]
    assert status != "extracting" and not status.startswith("auto_published"), status
    assert not (store.get_world(world) or {}).get("last_sig")
    assert indices._alias_targets(world) == [], "本文検索だけの索引が公開されています"
    assert foreign == []
    assert server.unexpected == []
    assert unattended.source_digests(root) == sources


def drain_until(reached):
    """取り込みを実行し、`reached()` が真になるか時間切れになったら停止要求を出す。"""
    finished = threading.Event()

    def watch():
        deadline = time.monotonic() + unattended.TIMEOUT
        try:
            while not finished.wait(0.05) and time.monotonic() < deadline:
                if reached():
                    return
        finally:
            background.request_stop()

    with ThreadPoolExecutor(max_workers=1) as pool:
        watcher = pool.submit(watch)
        try:
            drain_ingest_queue()
        finally:
            finished.set()
        watcher.result()
    background.start_accepting()   # 停止要求を取り消し、起動し直した後と同じ状態にする


def interrupt_measurement(server, world, run_id):
    """次元の実測が復旧を待っている間に中断し、そのときの復旧の状態を返す。"""
    job = f"ingest:{run_id}"
    drain_until(lambda: infinity_recovery.status(job).get("consecutive", 0) >= 2)
    record = unattended.run_record(world, run_id)
    assert record["status"] == "failed", record["status"]
    assert record["extraction_snapshot"].get("interrupted") is True
    assert record["extraction_snapshot"].get("op") in resume.RESUMABLE_OPS, "中断の記録に操作名が残っていません"
    assert server.refused and not any(server.refused), "次元の実測より後で止まっています"
    assert not store.get_world(world)
    interrupted = infinity_recovery.status(job)
    assert interrupted["state"] == "waiting", interrupted
    return interrupted


def test_interrupted_measurement_keeps_limits(server, foreign, world, fast_wait, recovery_jobs, docs):
    root, _sources = docs
    first = register(world, root)
    interrupted = interrupt_measurement(server, world, first)

    second = register(world, root)
    drain_until(lambda: False)

    assert recovery_jobs.get(second) == {f"ingest:{first}"}
    assert infinity_recovery.status(f"ingest:{second}") == {}, "続きの run で上限を数え直しています"
    stopped = infinity_recovery.status(f"ingest:{first}")
    assert (stopped["state"], stopped["limit"]) == ("manual", "consecutive"), stopped
    assert interrupted["total_checks"] < stopped["total_checks"] == policy.MAX_CONSECUTIVE
    assert server.accepted == []
    assert not store.get_world(world)

    # 上限で終わった回は中断ではないので、次の登録は新しい上限で動く
    server.recover()
    third = register(world, root)
    drain_until(lambda: False)
    assert recovery_jobs.get(third) == {f"ingest:{third}"}
    unattended.check_published(world, third)
    assert infinity_recovery.status(f"ingest:{first}")["total_checks"] == stopped["total_checks"]
    assert foreign == []
    assert server.unexpected == []


@pytest.mark.parametrize("ollama_dim", [unattended.DIM, None])
def test_unassigned_after_interruption_sends_nothing_to_ollama(server, foreign, world, fast_wait, recovery_jobs, docs, monkeypatch, ollama_dim):
    """中断の後で Infinity の割り当てを外しても、続きの run は Ollama へ次元の確認文を送らない。"""
    root, _sources = docs
    first = register(world, root)
    interrupted = interrupt_measurement(server, world, first)

    system = store.get_system_settings()
    del system["ai_assignments"]
    if ollama_dim is not None:
        system["ollama_embed_dim"] = ollama_dim
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))
    # Ollama への送信も互換サーバーに届かせ、`unexpected` に残す
    monkeypatch.setattr(keys, "resolve_ollama_url", lambda *args, **kwargs: server.url)
    refused = len(server.refused)

    second = register(world, root)
    drain_until(lambda: False)

    assert server.unexpected == [], "続きの run が Ollama へ送っています"
    assert len(server.refused) == refused
    assert server.accepted == []
    assert recovery_jobs.get(second) == {f"ingest:{first}"}
    assert infinity_recovery.status(f"ingest:{second}") == {}
    assert foreign == []
    record = unattended.run_record(world, second)
    assert record["status"] == "failed", record["status"]
    assert not (record["extraction_snapshot"] or {}).get("interrupted")
    assert infinity_recovery.status(f"ingest:{first}")["total_checks"] == interrupted["total_checks"]
    assert not store.get_world(world)

    if ollama_dim is not None:
        # 断った回の次は独立の登録なので、今の設定の Ollama で測ってよい
        third = register(world, root)
        drain_until(lambda: False)
        assert recovery_jobs.get(third) == {f"ingest:{third}"}
        assert "POST /v1/embeddings" in server.unexpected


def run_rows(world):
    with db._connect() as c:
        return c.execute("SELECT id, op, status FROM ingest_runs WHERE kb_id=%s AND version=%s ORDER BY id",
                         (db._KB_ID, world)).fetchall()


def restart_worker(monkeypatch, world):
    """ワーカーの起動時の自動再開を行い、`(この資料フォルダの再開の候補, 増えた依頼の (操作名, 状態))` を返す。
    候補はこの資料フォルダに絞る。絞らないと、ほかの試験が残した中断まで再開の依頼になる。
    """
    before = {row["id"] for row in run_rows(world)}
    # 再開の中では検索の失敗が「候補なし」になるので、先にここで検索する
    candidates = [c for c in store.list_worlds_with_interrupted_latest_run() if c["world_id"] == world]
    with monkeypatch.context() as patch:
        patch.setenv("SHERPA_RESUME_INTERRUPTED", "1")
        patch.setattr(store, "list_worlds_with_interrupted_latest_run", lambda: candidates)
        ingest_worker._resume()
    return candidates, [(row["op"], row["status"]) for row in run_rows(world) if row["id"] not in before]


def test_restart_after_interrupted_measurement_queues_nothing(server, foreign, world, fast_wait, docs, monkeypatch):
    """初回の次元の実測で中断した資料フォルダは未登録なので、ワーカーが起動し直しても refresh を積まない。"""
    root, _sources = docs
    first = register(world, root)
    interrupt_measurement(server, world, first)

    assert restart_worker(monkeypatch, world) == ([], [])
    assert [row["id"] for row in run_rows(world)] == [first]
    assert not store.get_world(world)
    assert foreign == []


@pytest.mark.parametrize("error, interrupted", [("StopRequested", True), ("LowDiskStop", False)])
def test_low_disk_stop_is_not_resumed_as_interruption(server, foreign, world, docs, monkeypatch, error, interrupted):
    """操作の外まで届いた空きの不足は、中断と記録せず、自動でも再開しない。
    未登録ならどちらも再開されず区別できないので、登録を終えた資料フォルダで停止要求と比べる。
    """
    root, _sources = docs
    server.recover()
    first = register(world, root)
    assert drain_ingest_queue() == 1
    assert unattended.run_record(world, first)["status"].startswith("auto_published")

    # 例外の作り方（引数）に依存しないよう、種類だけを引き継ぐ
    stop = type(error, (getattr(background, error),), {"__init__": lambda self: None, "free_bytes": 0})

    def stopped(*_args, **_kwargs):
        raise stop()

    monkeypatch.setattr(ingest_worker.jobs, "run_job", stopped)
    assert resume._start_sync(world)
    assert drain_ingest_queue() == 1

    second = run_rows(world)[-1]["id"]
    assert second != first
    record = unattended.run_record(world, second)
    assert record["status"] == "failed", record["status"]
    assert ((record["extraction_snapshot"] or {}).get("interrupted") is True) == interrupted

    candidates, queued = restart_worker(monkeypatch, world)
    assert [c["run_id"] for c in candidates] == ([second] if interrupted else [])
    assert queued == ([("refresh", "queued")] if interrupted else [])
    assert foreign == []
