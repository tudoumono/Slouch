"""取り込み中の状況取得が、参照元の停止で待たされず、確認を重ねず、復旧後に確かめ直すこと。"""
from __future__ import annotations

import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import pytest

from sherpa.routers.world_admin import source_reach, status

pytestmark = pytest.mark.unit

_SHORT = 0.05   # 止まった参照元を待つ試験の待ち時間
_GUARD = 5.0    # 試験が固まらないための上限


class _Mount:
    """`Path.stat` の代わり。`blocked` のパスは `release` まで戻らない。"""

    def __init__(self, monkeypatch, root: Path):
        self.root, self.blocked, self.release = root, set(), threading.Event()
        self.calls: Counter[str] = Counter()
        self.threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self.wait = lambda sec: monkeypatch.setattr(source_reach, "_REACH_WAIT_SEC", sec)
        real = Path.stat

        def fake(path, *args, **kwargs):
            if path.parent != root:
                return real(path, *args, **kwargs)
            with self._lock:
                self.calls[path.name] += 1
                self.threads.append(threading.current_thread())
            if path.name in self.blocked:
                assert self.release.wait(_GUARD)
            return real(path, *args, **kwargs)
        monkeypatch.setattr(Path, "stat", fake)

    def add(self, name: str, *, blocked: bool = False) -> str:
        (self.root / name).mkdir()
        if blocked:
            self.blocked.add(name)
        return str(self.root / name)

    def recover(self) -> None:
        self.wait(_GUARD)
        self.blocked.clear()
        self.release.set()
        _until(lambda: not source_reach._reach_running)


def _until(done) -> None:
    limit = time.monotonic() + _GUARD
    while not done():
        assert time.monotonic() < limit
        time.sleep(0.005)


@pytest.fixture
def mount(monkeypatch, tmp_path):
    made = _Mount(monkeypatch, tmp_path)
    made.wait(_GUARD)
    yield made
    made.recover()


@pytest.fixture
def get_status(monkeypatch):
    """DB と周辺の記録を固定し、`world_status` を呼ぶ。"""
    def call(root: str, *, active: bool = True) -> dict:
        progress = {"stage": "office_md", "done": 3, "total": 10}
        monkeypatch.setattr(status.base, "_current_user", lambda request: {"uid": "admin"})
        monkeypatch.setattr(status.base, "_require_admin", lambda user: None)
        monkeypatch.setattr(status.base, "valid_world", lambda wid: True)
        monkeypatch.setattr(status.store, "get_world_status_row", lambda wid: {"root_path": root})
        monkeypatch.setattr(status.run_summary, "_run_state_cached", lambda wid: {})
        monkeypatch.setattr(status.run_summary, "_ingest_summary", lambda wid, row, state: {
            "ingest_active": active, "last_run_id": None, "running_progress": progress if active else None,
            "actions": {name: {"allowed": True, "reason": None} for name in ("refresh", "delete")}})
        monkeypatch.setattr(status.resolve_settings, "pending", lambda row: False)
        monkeypatch.setattr(status, "_ocr_remaining", lambda wid: {"counted": False})
        monkeypatch.setattr(status, "_ocr_followup", lambda wid: {"available": False})
        return status.world_status("w1", None)
    return call


def test_blocked_source_returns_progress_as_unreachable_then_recovers(mount, get_status):
    """停止中は時間内に DB の進捗を返し、操作は削除だけ残す。復旧後の取得は確かめ直して届くと返す。"""
    root = mount.add("a", blocked=True)
    mount.wait(_SHORT)
    started = time.monotonic()
    out = get_status(root)
    assert time.monotonic() - started < _GUARD / 2
    _until(lambda: mount.calls["a"])
    assert out["source_reachable"] is False
    assert out["running_progress"] == {"stage": "office_md", "done": 3, "total": 10}
    assert not out["actions"]["refresh"]["allowed"] and out["actions"]["delete"]["allowed"]
    get_status(root)
    assert mount.calls["a"] == 1          # 止まった確認に重ねない

    mount.recover()
    out = get_status(root)
    assert out["source_reachable"] is True and out["actions"]["refresh"]["allowed"]
    assert mount.calls["a"] == 2


def test_concurrent_requests_share_one_running_check(mount, monkeypatch):
    """同じパスへの同時の取得は確認 1 回を共有し、全員がその結果を受け取る。"""
    joined: list[int] = []

    class Joined(Future):
        def result(self, timeout=None):
            joined.append(id(self))
            return super().result(timeout)
    monkeypatch.setattr(source_reach, "Future", Joined)
    root = mount.add("a", blocked=True)
    with ThreadPoolExecutor(8) as pool:
        waiting = [pool.submit(source_reach.is_directory_shared, root) for _ in range(8)]
        _until(lambda: len(joined) == 8)   # 全員が加わってから確認を終わらせる
        mount.release.set()
        assert [w.result(_GUARD) for w in waiting] == [True] * 8
    assert mount.calls["a"] == 1


def test_finished_result_is_not_reused(mount):
    """終わった確認の結果は残さず、次の取得で消えたフォルダを届かないと返す。"""
    root = mount.add("a")
    assert source_reach.is_directory_shared(root) is True
    Path(root).rmdir()
    assert source_reach.is_directory_shared(root) is False
    Path(root).write_text("x", encoding="utf-8")   # フォルダでないものも届くとは返さない
    assert source_reach.is_directory_shared(root) is False
    assert mount.calls["a"] == 3


def test_stuck_mounts_never_exceed_the_limit(mount):
    """止まったパスが増えてもスレッドは上限まで。空きが無い確認は始めずに False、復旧後は使える。"""
    stuck = [mount.add(f"s{i}", blocked=True) for i in range(source_reach._REACH_LIMIT)]
    healthy = mount.add("ok")
    mount.wait(_SHORT)
    assert not any(source_reach.is_directory_shared(path) for path in stuck)
    _until(lambda: len(mount.threads) == source_reach._REACH_LIMIT)
    for _ in range(3):
        assert source_reach.is_directory_shared(healthy) is False
    assert mount.calls["ok"] == 0
    assert len(mount.threads) == source_reach._REACH_LIMIT
    assert all(thread.daemon for thread in mount.threads)   # プロセスの終了で待たれない

    mount.recover()
    assert source_reach.is_directory_shared(healthy) is True


def test_one_stuck_mount_does_not_affect_another_folder(mount):
    """止まったフォルダがあっても、別のフォルダは確かめて届くと返す。"""
    stuck, healthy = mount.add("s", blocked=True), mount.add("ok")
    mount.wait(_SHORT)
    assert source_reach.is_directory_shared(stuck) is False
    mount.wait(_GUARD)
    assert source_reach.is_directory_shared(healthy) is True


def test_idle_world_checks_directly_without_a_thread(mount, get_status):
    """取り込み中でない取得は、従来どおり要求のスレッドで 1 回確かめる。"""
    root = mount.add("a")
    assert get_status(root, active=False)["source_reachable"] is True
    assert mount.threads == [threading.current_thread()]
