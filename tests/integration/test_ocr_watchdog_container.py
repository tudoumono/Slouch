"""実コンテナの OCR ワーカーが固まったとき、監視役が起動し直して生存の記録が再開することの試験。

`SYNTH_OCR_MODELS`（直下に official_models/）を指定したときだけ動く。実行: `python -m pytest --noconftest <このファイル>`
設計: docs/design/rag.md「OCR（非同期・隔離ワーカー）」
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

MODELS_ENV = "SYNTH_OCR_MODELS"
OCR_IMAGE = "sherpa/ocr-worker:paddleocr-3.7.0-cpu"
PG_IMAGE = "postgres:16"
PRODUCT = Path(__file__).resolve().parents[2] / "sherpa"

# 守ること: 生存の記録の間隔（既定 15 秒）より十分長くする
_STALL_SECONDS = 45.0
# 見本専用の巡回（既定 2 秒ごとに記録）が止まったと言える長さ
_SILENCE_SECONDS = 6.0
_WAIT_SECONDS = 300.0

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not os.environ.get(MODELS_ENV), reason=f"{MODELS_ENV} 未指定（実コンテナの試験は明示的に有効にする）"),
]

# 途絶の期限だけを短くし、標準の入口をそのまま動かす。監視役が起動する子は製品のコマンドのまま
_LAUNCH = f"""
import dataclasses, runpy
from sherpa.ingest import ocr_watchdog
original = ocr_watchdog.limits_for
ocr_watchdog.limits_for = lambda args: dataclasses.replace(original(args), stall={_STALL_SECONDS})
runpy.run_module("sherpa.ingest.ocr_worker", run_name="__main__", alter_sys=True)
"""

# 監視下のワーカーを [pid, 状態] で列挙する。引数に stop があれば、ただ 1 つのときだけ SIGSTOP を送る
_WORKERS = """
import json, os, signal, sys
from pathlib import Path
found = []
for entry in Path("/proc").iterdir():
    if entry.name.isdigit():
        try:
            args = (entry / "cmdline").read_bytes().decode(errors="replace").split("\\0")
            state = (entry / "stat").read_text().rpartition(")")[2].split()[0]
        except OSError:
            continue
        if "sherpa.ingest.ocr_worker" in args and f"--worker-id={sys.argv[1]}" in args:
            found.append([int(entry.name), state])
if sys.argv[2:] == ["stop"]:
    (pid, _state), = found
    os.kill(pid, signal.SIGSTOP)
print(json.dumps(found))
"""

_HEARTBEATS = (
    "SELECT coalesce(json_agg(h), '[]') FROM (SELECT worker_id, status, available, "
    "extract(epoch FROM last_seen_at) AS seen FROM ocr_worker_heartbeats) h"
)


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    done = subprocess.run(["docker", *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=120, check=False)
    if check and done.returncode != 0:
        raise AssertionError(f"docker {args[0]} が失敗しました（終了コード {done.returncode}）: {done.stderr[-2000:]}")
    return done


def _wait(condition: Callable[[], Any], what: str, seconds: float = _WAIT_SECONDS) -> Any:
    deadline = time.monotonic() + seconds
    while not (value := condition()):
        assert time.monotonic() < deadline, f"{seconds:.0f} 秒待っても確認できません: {what}"
        time.sleep(1.0)
    return value


def _reclaim(label: str) -> None:
    """この試験の印が付いたコンテナとネットワークだけを消し、残っていないことを確かめる。"""
    deadline = time.monotonic() + 180
    while True:
        with contextlib.suppress(subprocess.TimeoutExpired):
            containers = _docker("ps", "--all", "--quiet", "--filter", f"label={label}").stdout.split()
            networks = _docker("network", "ls", "--quiet", "--filter", f"label={label}").stdout.split()
            if not containers and not networks:
                return
            if containers:
                _docker("rm", "--force", "--volumes", *containers, check=False)
            if networks:
                _docker("network", "rm", *networks, check=False)
        assert time.monotonic() < deadline, f"試験用のコンテナかネットワークが残っています: label={label}"
        time.sleep(0.5)


class Stack:
    """外へ出られない専用ネットワークの PostgreSQL と、見本専用の OCR ワーカー。"""

    def __init__(self, token: str, label: str):
        self._label = label
        self._name = f"ocr-watchdog-test-{token}"
        self.pg, self.ocr = f"{self._name}-pg", f"{self._name}-ocr"
        self.worker_id = f"synthetic-{token}"

    def start(self, models: Path) -> None:
        # ① ネットワーク ② PostgreSQL（初期化用の一時サーバーは TCP で待ち受けないので、TCP で確かめる）③ OCR ワーカー
        common = ("--detach", "--pull", "never", "--label", self._label, "--network", self._name)
        _docker("network", "create", "--internal", "--label", self._label, self._name)
        _docker("run", *common, "--name", self.pg, "--network-alias", "postgres",
                "--tmpfs", "/var/lib/postgresql/data",
                "--env", "POSTGRES_USER=sherpa", "--env", "POSTGRES_HOST_AUTH_METHOD=trust", PG_IMAGE)
        _wait(lambda: _docker("exec", self.pg, "pg_isready", "-h", "127.0.0.1", "-U", "sherpa", check=False).returncode == 0,
              "PostgreSQL の起動", 90)
        environment = {
            "PGHOST": "postgres", "SHERPA_OCR_SAMPLES_ONLY": "1", "SHERPA_OCR_WORLD_ROOT": "/app/sherpa/ingest/ocr_samples",
            "SHERPA_DERIVED_DIR": "/tmp/derived", "SHERPA_OBSERVATION_DIR": "/tmp/observations", "HOME": "/tmp/ocr-home",
            "PYTHONPYCACHEPREFIX": "/tmp/ocr-pycache", "PADDLE_PDX_CACHE_HOME": "/models",
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True", "FLAGS_use_mkldnn": "0",
        }
        _docker("run", *common, "--name", self.ocr, "--init", "--read-only", "--tmpfs", "/tmp:size=1g,mode=1777",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                "--workdir", "/app",
                "--mount", f"type=bind,source={PRODUCT},target=/app/sherpa,readonly",
                "--mount", f"type=bind,source={models},target=/models,readonly",
                *(arg for key, value in environment.items() for arg in ("--env", f"{key}={value}")),
                OCR_IMAGE, "python", "-c", _LAUNCH, "--paddle-cache", "/models", "--worker-id", self.worker_id)

    def workers(self, *action: str) -> list[list]:
        return json.loads(_docker("exec", self.ocr, "python", "-c", _WORKERS, self.worker_id, *action).stdout)

    def heartbeats(self) -> list[dict]:
        """生存の記録の全行。表がまだ無いときは空。"""
        done = _docker("exec", self.pg, "psql", "-U", "sherpa", "-At", "-c", _HEARTBEATS, check=False)
        return json.loads(done.stdout) if done.returncode == 0 else []

    def logs(self) -> str:
        done = _docker("logs", self.ocr, check=False)
        return done.stdout + done.stderr

    def wait_idle(self, after: float) -> float:
        """`after` より新しい idle の記録を待ち、その時刻を返す。行は常にこのワーカーの 1 つだけ。"""
        def idle() -> float | None:
            running = _docker("inspect", "--format", "{{.State.Running}}", self.ocr).stdout.strip()
            assert running == "true", f"OCR のコンテナが終了しました:\n{self.logs()[-3000:]}"
            rows = self.heartbeats()
            assert {row["worker_id"] for row in rows} <= {self.worker_id}
            return next((row["seen"] for row in rows
                         if row["status"] == "idle" and row["available"] and row["seen"] > after), None)
        return _wait(idle, "idle の生存の記録")


@pytest.fixture
def stack() -> Iterator[Stack]:
    models = Path(os.environ[MODELS_ENV]).expanduser().resolve()
    assert (models / "official_models").is_dir(), f"{MODELS_ENV} の直下に official_models/ がありません"
    token = uuid.uuid4().hex[:12]
    label = f"sherpa.test.ocr-watchdog={token}"
    running = Stack(token, label)
    try:
        running.start(models)
        yield running
    finally:
        _reclaim(label)


def test_stopped_worker_is_replaced_and_its_heartbeat_resumes(stack):
    # ① 正常: 記録が進む間は起動し直さない
    first_seen = stack.wait_idle(after=0)
    (old_pid, _state), = stack.workers()
    stack.wait_idle(after=first_seen)
    assert [pid for pid, _state in stack.workers()] == [old_pid]

    # ② 停止: 子だけを止めると記録が途絶え、期限までは起動し直さない
    assert [pid for pid, _state in stack.workers("stop")] == [old_pid]
    _wait(lambda: stack.workers() == [[old_pid, "T"]], "子ワーカーの停止", 10)
    frozen = stack.heartbeats()
    time.sleep(_SILENCE_SECONDS)
    assert stack.heartbeats() == frozen
    assert stack.workers() == [[old_pid, "T"]]

    # ③ 復旧: 同じ worker_id の記録が、別の PID の子 1 つから続けて届く
    resumed = stack.wait_idle(after=frozen[0]["seen"])
    (new_pid, _state), = stack.workers()
    assert new_pid != old_pid
    stack.wait_idle(after=resumed)
    assert [pid for pid, _state in stack.workers()] == [new_pid]
    logs = stack.logs()
    assert logs.count("OCR ワーカーを起動し直します") == 1 and "生存の記録の途絶・1/3 回目" in logs
