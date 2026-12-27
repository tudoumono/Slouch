"""止まった Infinity への送信が、アプリのプロセスを何度起動し直しても保存済みの上限で止まり、二重に届かないことを確かめる。

実施条件:
- PG・ES・Neo4j の実物が要る。PG の接続先が環境変数で明示されていなければ skip する。
  ES・Neo4j は、アプリが実際に組み立てる接続設定を小さな取り込み 1 件で採取するためだけに使う。
- 試験用 Infinity は 127.0.0.1 の別プロセスの互換サーバー（合成ベクトル）。実際に SIGKILL で止め、同じポートで起動し直す。
  実物の Infinity の停止と再起動は test_infinity_real_outage.py が受け持つ。
- 送信は 1 回ごとに新しいプロセスで行い、Python からの接続は試験用 Infinity だけに限る。

合成するのは時間だけ（復旧の時計と待ち、通常の再送の間隔）。接続の失敗・確認・保存・プロセスの異常終了は実際に起こす。
"""
from __future__ import annotations

import contextlib
import json
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import openpyxl
import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, infinity_recovery, infinity_recovery_probe, recovery_store, store, worlds
from sherpa import infinity_recovery_policy as policy
from sherpa.ingest import recovery_context
from sherpa.publication import binding, runtime, state
from sherpa.store import _db_connections

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
MODEL = "sample"
DIM = 256
HOUR = 60 * 60
CHILD_LIMIT = 120   # 子プロセス 1 つの実時間の上限

# 届いた文のうち試験の印（DOC-n）だけを、応答する前に控える。拒否した要求も「届いた」に数える。
SERVER = """
import json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, log, model = int(sys.argv[1]), sys.argv[2], sys.argv[3]

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"unix": 0})
        elif self.path == "/models":
            self.reply(200, {"object": "list", "data": [{"id": model, "object": "model"}]})
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        texts = body.get("input", [])
        with open(log, "a", encoding="utf-8") as out:
            for text in texts:
                for found in re.findall(r"DOC-[0-9]+", text):
                    out.write(found + "\\n")
        if self.path != "/embeddings" or body.get("model") != model:
            return self.reply(400, {"error": "rejected"})
        vector = [1.0] + [0.0] * (body["dimensions"] - 1)
        self.reply(200, {"object": "list", "model": model,
                         "data": [{"index": i, "embedding": vector} for i in range(len(texts))]})

    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass

server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
"""

CHILD = """
import json, os, pickle, signal, sys
order = pickle.load(open(sys.argv[1], "rb"))
connects, blocked = [], []

def die():
    os.kill(os.getpid(), signal.SIGKILL)

def on_event(event, args):
    if event != "socket.connect":
        return
    if args[1] != ("127.0.0.1", order["port"]):
        blocked.append(repr(args[1]))
        raise RuntimeError("試験用 Infinity 以外への接続を止めました")
    connects.append(1)
    if order["die_connecting"]:
        die()

sys.addaudithook(on_event)
from sherpa import embed_request, infinity_recovery, store
from sherpa.publication import binding

for getter in ("get_system_settings", "_read_system_settings_fresh"):
    setattr(store, getter, lambda **kw: dict(order["system"]))
embed_request._RETRY_BACKOFF_SCHEDULE = (0,)
elapsed = 0.0
hold = order["hold"]

def sleep(seconds):
    global elapsed, hold
    if hold:
        hold = False
        print("waiting", flush=True)
        sys.stdin.readline()
    elapsed += seconds
    if order["die_waiting"] is not None and elapsed >= order["die_waiting"]:
        die()

infinity_recovery._now = lambda: order["at"] + elapsed
infinity_recovery._monotonic = lambda: elapsed
infinity_recovery._sleep = sleep

if order["text"] is None:
    value = infinity_recovery.request_manual_retry(order["c"]["_recovery_job"])
else:
    # 版を選ばないと、版に保存された Infinity でなく現在の設定（Ollama）と照合され、復旧の確認が必ず target_changed になる
    with binding.select(*order["version"]):
        vectors = infinity_recovery.send([order["text"]], order["c"])
    value = None if vectors is None else len(vectors)
print(json.dumps({"value": value, "connects": len(connects), "blocked": blocked}))
"""


def system_settings(port):
    url = f"http://127.0.0.1:{port}"
    return {"ollama_allowlist": [f"127.0.0.1:{port}"], "embed_provider": "ollama",
            "ai_registry": {url: {"name": "検索用", "kind": "infinity",
                                   "models": [{"name": MODEL, "embed": True, "rerank": False}]}},
            "ai_assignments": {"embed": {"connection": url, "model": MODEL}},
            "infinity_embed_dim": DIM}


class Infinity:
    """試験用 Infinity のプロセス。止めて起動し直しても、ポートと届いた文の控えは変わらない。"""

    def __init__(self, log):
        self._log = log
        self._proc = None
        self.port = 0
        log.touch()

    def start(self, model=MODEL):
        self._proc = subprocess.Popen([sys.executable, "-c", SERVER, str(self.port), str(self._log), model],
                                      stdout=subprocess.PIPE, text=True)
        line = self._proc.stdout.readline()
        assert line, "試験用 Infinity が起動しませんでした"
        self.port = int(line)

    def kill(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait(timeout=30)
            self._proc.stdout.close()
            self._proc = None

    def stop(self):
        self.kill()
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", self.port), timeout=5).close()

    def received(self):
        return self._log.read_text(encoding="utf-8").split()


class App:
    """1 回の呼び出しごとに新しいプロセスを起動して、同じ復旧ジョブを操作する。"""

    def __init__(self, infinity, config, version, job, directory):
        self._infinity = infinity
        self._config = {**config, recovery_context.KEY: job}
        self._version = version
        self._directory = directory
        self.job = job

    def send(self, text, at, **options):
        return self._finish(*self._run(text, at, **options))

    def retry(self, at):
        return self._finish(*self._run(None, at))["value"]

    def crash(self, text, at, **options):
        code, out, err = self._run(text, at, **options)
        assert code == -signal.SIGKILL, (code, out, err)

    def saved(self):
        return recovery_store.load(self.job)

    def view(self):
        # `status` は実際の時計を反映するので、合成した時計で保存した状態には使わない
        return policy.view(self.saved())

    def _finish(self, code, out, err):
        assert code == 0, err
        result = json.loads(out.splitlines()[-1])
        assert result["blocked"] == []
        return result

    def _run(self, text, at, *, system=None, while_waiting=None, die_waiting=None, die_connecting=False):
        order = self._directory / f"{uuid4().hex}.pickle"
        order.write_bytes(pickle.dumps({
            "c": self._config, "version": self._version,
            "system": system or system_settings(self._infinity.port), "port": self._infinity.port,
            "text": text, "at": at, "hold": while_waiting is not None,
            "die_waiting": die_waiting, "die_connecting": die_connecting}))
        env = {**os.environ, "SHERPA_PG_DSN": _db_connections._dsn()}
        env.pop("SHERPA_DISABLE_EMBED", None)
        proc = subprocess.Popen([sys.executable, "-c", CHILD, str(order)], cwd=ROOT, env=env, text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        watchdog = threading.Timer(CHILD_LIMIT, proc.kill)
        watchdog.start()
        try:
            if while_waiting is not None:
                line = proc.stdout.readline()
                assert line.strip() == "waiting", (line, proc.communicate())
                while_waiting()
                proc.stdin.write("go\n")
                proc.stdin.flush()
            out, err = proc.communicate()
        finally:
            watchdog.cancel()
            proc.kill()
        return proc.returncode, out, err


@contextlib.contextmanager
def temporary_world():
    name = "test_restart_limits_" + uuid4().hex[:12]
    try:
        yield name
    finally:
        data = state.read(name)
        if data:
            for slot in (data["live"], data["standby"]):
                if slot and slot["slot"] == "B":
                    runtime.delete(name, slot)
        if store.get_world(name):
            worlds.delete(name)
        state.clear(name, unregistered=True)


def capture_config(infinity, monkeypatch, tmp_path):
    """取り込みを 1 件通し、アプリが復旧つきの送信へ渡した接続設定と、その設定が保存された版 `(world, slot)` を返す。"""
    system, captured = system_settings(infinity.port), []
    enter = infinity_recovery._enter

    def keep(job, c):
        captured.append(dict(c))
        return enter(job, c)

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setattr(infinity_recovery, "_enter", keep)
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))

    root = tmp_path / "docs"
    root.mkdir()
    book = openpyxl.Workbook()
    book.active.append(["商品ID", "品名"])
    book.active.append(["A1", "植木鉢"])
    book.save(root / "parts.xlsx")
    book.close()
    with temporary_world() as world:
        response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
        assert response.status_code in (200, 202), response.text
        assert drain_ingest_queue() == 1
        assert captured, "取り込みが復旧つきの送信を通りませんでした"
        version = world, (state.read(world) or {}).get("live")
        assert version[1], "取り込みが公開まで進みませんでした"
        # ここで食い違うと、後の試験は上限でなく設定の不一致で止まる
        with binding.select(*version):
            assert infinity_recovery_probe._target_fault(captured[0]) is None
    return captured[0], version


@pytest.fixture
def infinity(tmp_path):
    # 既定の接続先（開発用 DB）へ誤って書き込まないため、明示されたときだけ動かす。
    if not any(os.environ.get(name) for name in ("SHERPA_PG_DSN", "DATABASE_URL", "PGHOST", "PGPORT")):
        pytest.skip("PostgreSQL の接続先が環境変数で指定されていません")
    running = Infinity(tmp_path / "received.log")
    try:
        running.start()
        yield running
    finally:
        running.kill()


@pytest.fixture
def app(infinity, auth_disabled, monkeypatch, tmp_path):
    """試験用 Infinity が止まっていて、障害の記録がまだ無い状態から始める。"""
    config, version = capture_config(infinity, monkeypatch, tmp_path)
    infinity.stop()
    job = f"test:{uuid4().hex}"
    try:
        yield App(infinity, config, version, job, tmp_path)
    finally:
        with recovery_store._connect() as conn:
            conn.execute("DELETE FROM recovery_jobs WHERE job=%s", (job,))


def test_restarts_do_not_extend_check_limit(app, infinity):
    start = int(time.time())

    # 0・30・90 秒に実際に接続して失敗し、次の確認（210 秒）を待つ間に落ちる
    app.crash("DOC-1", start, die_waiting=100)
    saved = app.saved()
    assert (saved["state"], saved["total_checks"], saved["next_at"]) == ("waiting", 3, start + 210)

    # 3 回目の確認で接続する瞬間に落ちる。使った 1 回は戻らない
    app.crash("DOC-1", start + 210, die_connecting=True)
    saved = app.saved()
    assert saved["claim"]
    assert (saved["state"], saved["total_checks"]) == ("waiting", 3)

    result = app.send("DOC-1", start + 210)
    assert result["value"] is None
    assert result["connects"] >= 9   # 4〜12 回目の確認
    stopped = app.view()
    assert (stopped["state"], stopped["limit"], stopped["reason"]) == ("manual", "consecutive", "transport")
    assert (stopped["consecutive"], stopped["total_checks"], stopped["resumes"]) == (12, 12, 0)
    assert stopped["wait_seconds"] == 30 + 60 + 120 + 240 + 480 + 900 * 7
    assert stopped["next_at"] is None

    # Infinity が直っていても、起動し直しただけでは確認も送信もしない
    infinity.start()
    result = app.send("DOC-1", start + 8 * HOUR)
    assert (result["value"], result["connects"]) == (None, 0)
    assert app.view() == stopped
    assert infinity.received() == []


def test_intermittent_outages_deliver_once_until_resume_limit(app, infinity):
    start = int(time.time())
    for number in range(6):
        result = app.send(f"DOC-{number}", start + number * 600, while_waiting=infinity.start)
        assert result["value"] == 1
        view = app.view()
        assert (view["state"], view["resumes"], view["total_checks"]) == ("recovered", number + 1, number + 1)
        infinity.stop()

    result = app.send("DOC-6", start + HOUR)
    assert result["value"] is None
    assert result["connects"] >= 1
    stopped = app.view()
    assert (stopped["state"], stopped["limit"]) == ("manual", "resumes")
    assert (stopped["resumes"], stopped["total_checks"]) == (6, 6)

    infinity.start()
    result = app.send("DOC-6", start + 2 * HOUR)
    assert (result["value"], result["connects"]) == (None, 0)
    assert infinity.received() == [f"DOC-{number}" for number in range(6)]


def test_deadline_stops_and_manual_retry_allows_one_check(app, infinity):
    start = int(time.time())
    app.crash("DOC-1", start, die_waiting=10)

    # Infinity は直っているので、止めたのは障害でなく期限
    infinity.start()
    late = start + 24 * HOUR + 1
    result = app.send("DOC-1", late)
    assert (result["value"], result["connects"]) == (None, 0)
    view = app.view()
    assert (view["state"], view["limit"], view["total_checks"]) == ("manual", "elapsed_seconds", 1)
    infinity.stop()

    # 許した 1 回が失敗したら、次の自動の確認を予約せずに手動待ちへ戻る
    assert app.retry(late) is True
    result = app.send("DOC-1", late)
    assert result["value"] is None
    assert result["connects"] >= 1
    view = app.view()
    assert (view["state"], view["limit"], view["total_checks"]) == ("manual", "elapsed_seconds", 2)
    assert view["next_at"] is None

    assert app.retry(late + 30) is False
    assert app.retry(late + 60) is True
    infinity.start()
    assert app.send("DOC-1", late + 60)["value"] == 1
    view = app.view()
    assert (view["state"], view["resumes"], view["total_checks"]) == ("recovered", 1, 3)
    assert app.retry(late + HOUR) is False
    assert infinity.received() == ["DOC-1"]


@pytest.mark.parametrize("changed", ["model", "address"])
def test_mismatch_after_restart_is_refused(app, infinity, changed):
    """待っている間に、起動し直した Infinity のモデルか、許可した接続先が変わったら、資料を送らずに止める。"""
    start = int(time.time())
    app.crash("DOC-1", start, die_waiting=10)

    infinity.start("other" if changed == "model" else MODEL)
    system = system_settings(1) if changed == "address" else None
    result = app.send("DOC-1", start + 30, system=system)

    assert result["value"] is None
    if changed == "address":
        assert result["connects"] == 0
    else:
        assert result["connects"] >= 1   # 手元の設定の照合でなく、起動し直した Infinity の応答で止まった
    view = app.view()
    assert (view["state"], view["resumes"], view["total_checks"]) == ("failed", 0, 1)
    assert app.retry(start + HOUR) is False
    assert infinity.received() == []
