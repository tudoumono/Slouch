"""取り込みワーカーが SIGKILL で消えても、先読みの子・soffice が残らない（実プロセスで確かめる）。"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]

_FAKE_WORKER = r'''
import os, subprocess, sys, time
from sherpa.ingest import md_prefetch
path, arm, ext = sys.argv[1:]
jobs = [md_prefetch.Job(rel=f"a{i}{ext}", path=path, arm_name=arm, ext=ext) for i in range(2)]
pf = md_prefetch.Prefetcher(jobs, workers=2)
for job in jobs:
    pf.take(job.rel, path)
holder = 0
if arm == "pdf_text":
    pids = [c._proc.pid for c in pf._pdf._idle]
    # 待機中の PDF の子は親側 pipe の EOF でも終わる。別プロセスに開いたまま持たせ、親の見張りだけで終わるかを見る
    fds = [c._conn.fileno() for c in pf._pdf._idle]
    holder = subprocess.Popen(["sleep", "300"], pass_fds=fds, stdout=subprocess.DEVNULL).pid
else:
    pids = list(pf._pool._processes)
print(holder, *pids, flush=True)
time.sleep(300)
'''


def _alive(pid: int) -> bool:
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                         check=False).stdout.strip()   # 消えた pid では ps が失敗する
    return bool(out) and not out.startswith("Z")


def _wait_gone(pids, limit: float) -> bool:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.2)
    return False


@pytest.mark.slow
@pytest.mark.parametrize("arm,ext", [("ooxml", ".docx"), ("pdf_text", ".pdf")])
def test_prefetch_children_exit_when_parent_is_sigkilled(tmp_path, arm, ext):
    env = {**os.environ, "SHERPA_INGEST_CHILD_DIR": str(tmp_path / "children"), "PYTHONPATH": str(_REPO)}
    src = tmp_path / f"x{ext}"
    src.write_bytes(b"%PDF-1.4\n")   # 中身の変換の成否は問わない（子が起動して残ればよい）
    parent = subprocess.Popen([sys.executable, "-c", _FAKE_WORKER, str(src), arm, ext], cwd=_REPO, env=env,
                              stdout=subprocess.PIPE, text=True)
    holder, kids = 0, []
    try:
        holder, *kids = [int(x) for x in parent.stdout.readline().split()] or [0]
        assert kids and all(_alive(p) for p in kids)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait()
        assert _wait_gone(kids, 20), "親が消えても先読みの子が残っている"
    finally:
        for p in kids:
            if _alive(p):
                os.kill(p, signal.SIGKILL)
        if holder and _alive(holder):
            os.kill(holder, signal.SIGKILL)
        if parent.poll() is None:
            parent.kill()


def _reap(run_dir: Path) -> str:
    out = subprocess.run(
        ["bash", "-c", f'. "{_REPO}/scripts/lib/run-common.sh"; sherpa_reap_ingest_children'],
        env={**os.environ, "RUN_DIR": str(run_dir)}, capture_output=True, text=True, check=True).stdout
    return out.strip()


def _dead_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_reap_kills_orphan_group_but_not_a_reused_pid(tmp_path):
    from sherpa.ingest import child_registry

    run = tmp_path / "run"
    os.environ["SHERPA_INGEST_CHILD_DIR"] = str(run / "ingest_children")
    orphan = subprocess.Popen(["sleep", "300"], start_new_session=True)
    bystander = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        child_registry.register(orphan.pid, mode="group", owner=_dead_pid())
        child_registry.register(bystander.pid, mode="group", owner=_dead_pid())
        f = run / "ingest_children" / str(bystander.pid)
        f.write_text(f.read_text().replace("lstart=", "lstart=Thu Jan  1 00:00:00 1970 #"), encoding="utf-8")   # pid が別物に再利用された状態
        assert _reap(run) == "1"
        assert orphan.wait(timeout=10) == -signal.SIGKILL
        assert bystander.poll() is None
        assert not list((run / "ingest_children").iterdir())
    finally:
        os.environ.pop("SHERPA_INGEST_CHILD_DIR", None)
        for p in (orphan, bystander):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_reap_leaves_children_of_a_living_owner(tmp_path):
    from sherpa.ingest import child_registry

    run = tmp_path / "run"
    os.environ["SHERPA_INGEST_CHILD_DIR"] = str(run / "ingest_children")
    kid = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        child_registry.register(kid.pid, mode="group", owner=os.getpid())
        assert _reap(run) == "0"
        assert kid.poll() is None
    finally:
        os.environ.pop("SHERPA_INGEST_CHILD_DIR", None)
        kid.kill()
        kid.wait()
