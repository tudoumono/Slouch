"""共有フォルダの走査で、同じファイルへの重複アクセスを減らしても、列挙・署名・リンク逸脱と不可読の扱いが変わらないこと。

合成したフォルダを実際に歩き、`os.lstat`／`os.stat`／`os.scandir`（ファイルシステムとの境界）だけを数える・失敗させる。
"""
from __future__ import annotations

import os
from collections import Counter
from types import SimpleNamespace

import pytest

from sherpa import scope_infer
from sherpa.ingest import source_scan


def _put(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def base(tmp_path):
    return tmp_path.resolve()


@pytest.fixture
def root(base):
    made = base / "share"
    made.mkdir()
    return made


def _scan_per_file(root):
    """ファイルごとに実体を確かめて stat する走査（`stats` を渡さない `safe_files`）の結果。"""
    skipped, unreadable, files, parts = {}, [], [], []
    for rp, rel in scope_infer.safe_files(root, skipped=skipped, unreadable=unreadable):
        st = rp.stat()
        files.append((rp, rel))
        parts.append((rel, st.st_mtime_ns, st.st_ctime_ns, st.st_size))
    return files, sorted(parts), skipped, unreadable


def _count_access(monkeypatch, fn):
    """`fn` の中の lstat・stat をパスごとに数える。"""
    calls = Counter()
    with monkeypatch.context() as patch:
        for name in ("lstat", "stat"):
            real = getattr(os, name)

            def counted(p, *a, _real=real, **k):
                calls[str(p)] += 1
                return _real(p, *a, **k)
            patch.setattr(os, name, counted)
        fn()
    return calls


def _after_first_lstat(monkeypatch, target, action):
    """`target` の最初の lstat が済んだ直後に、一度だけ `action` を行う。"""
    real, done = os.lstat, []

    def lstat(p, *a, **k):
        st = real(p, *a, **k)
        if not done and str(p) == str(target):
            done.append(True)
            action()
        return st
    monkeypatch.setattr(os, "lstat", lstat)
    return done


def _fail_for(monkeypatch, name, target):
    real = getattr(os, name)

    def failing(p, *a, **k):
        if str(p) == str(target):
            raise PermissionError(13, "denied")
        return real(p, *a, **k)
    monkeypatch.setattr(os, name, failing)


def test_each_file_is_touched_once(root, monkeypatch):
    many = scope_infer._DIR_CHECK_ENTRIES * 2 + 5
    for i in range(many):
        _put(root / "a" / "b" / f"f{i:03d}.txt")
    _put(root / "a" / "single.txt")
    files = [str(p) for p in root.rglob("*.txt")]

    before = _count_access(monkeypatch, lambda: _scan_per_file(root))
    after = _count_access(monkeypatch, lambda: source_scan._scan_walk(root))

    assert len(files) == many + 1
    assert {after[f] for f in files} == {1}
    assert min(before[f] for f in files) >= 3
    assert sum(after.values()) * 3 < sum(before.values())


def test_result_is_the_same_as_checking_every_file(base, root, monkeypatch):
    for i in range(scope_infer._DIR_CHECK_ENTRIES + 1):
        _put(root / "many" / f"f{i:03d}.txt", "x" * i)
    for rel in ("top.txt", "many/sub/deep.cbl", "資料/仕様.md", ".git/config", "many/~$lock.docx", "denied/a.txt"):
        _put(root / rel)
    _put(base / "outside" / "secret.txt")
    (root / "link.txt").symlink_to(base / "outside" / "secret.txt")
    (root / "linkdir").symlink_to(base / "outside")
    _fail_for(monkeypatch, "scandir", root / "denied")

    files, parts, skipped, unreadable = _scan_per_file(root)
    scan = source_scan._scan_walk(root)

    assert (scan.walk.files, scan.parts) == (files, parts)
    assert scan.walk.skipped == skipped == {"symlink": 2, "unreadable_dir": 1}
    assert scan.walk.unreadable == unreadable == ["denied"]
    assert not scan.walk.complete
    assert source_scan._sig(scan.parts) == source_scan._sig(parts)
    rels = {rel for _rp, rel in files}
    assert {"top.txt", "many/sub/deep.cbl", "資料/仕様.md"} <= rels
    assert not rels & {"link.txt", ".git/config", "many/~$lock.docx", "denied/a.txt"}


@pytest.mark.parametrize("swapped", ["d", "d/sub"])
def test_folder_swapped_for_a_link_during_the_walk_does_not_leak(base, root, monkeypatch, swapped):
    """lstat の途中でフォルダ（途中の階層も）が root の外へのリンクに替わったら、その分を外へ出た実体として除く。"""
    names = ("a.txt", "b.txt")
    folder = "d/sub"
    outside = base / "outside"
    for name in names:
        _put(root / folder / name)
        _put((outside if swapped == folder else outside / "sub") / name, "secret")
    _put(root / "z.txt")

    def swap():
        (root / swapped).rename(base / "moved")
        (root / swapped).symlink_to(outside)
    done = _after_first_lstat(monkeypatch, root / folder / "a.txt", swap)

    scan = source_scan._scan_walk(root)

    assert done
    assert [rel for _rp, rel in scan.walk.files] == ["z.txt"]
    assert [part[0] for part in scan.parts] == ["z.txt"]
    assert scan.walk.skipped == {"outside_root": 2}


def test_folders_behind_a_swapped_link_are_not_entered(base, root, monkeypatch):
    """lstat の途中で親がリンクに替わったら、リンク先の下のフォルダを列挙しない。"""
    outside = base / "outside"
    for rel in ("a.txt", "sub/x.txt"):
        _put(root / "d" / rel)
        _put(outside / rel, "secret")
    _put(root / "z.txt")

    def swap():
        (root / "d").rename(base / "moved")
        (root / "d").symlink_to(outside)
    done = _after_first_lstat(monkeypatch, root / "d" / "a.txt", swap)
    real, entered = os.scandir, []

    def scandir(p, *a, **k):
        entered.append(str(p))
        return real(p, *a, **k)
    monkeypatch.setattr(os, "scandir", scandir)

    scan = source_scan._scan_walk(root)

    assert done
    assert entered == [str(root), str(root / "d")]
    assert [rel for _rp, rel in scan.walk.files] == ["z.txt"]
    assert scan.walk.skipped == {"outside_root": 2}


def test_file_swapped_for_a_link_is_not_followed(base, root, monkeypatch):
    """lstat の後でファイルが外へのリンクに替わっても、リンク先の情報を取らず、使う前の確認で外れる。"""
    for name in ("a.txt", "b.txt", "c.txt"):
        _put(root / name)
    _put(base / "outside.txt", "secret")
    target = root / "b.txt"

    def swap():
        target.unlink()
        target.symlink_to(base / "outside.txt")
    done = _after_first_lstat(monkeypatch, target, swap)
    scans = []

    calls = _count_access(monkeypatch, lambda: scans.append(source_scan._scan_walk(root)))

    assert done and calls[str(target)] == 1
    assert {part[0]: part[3] for part in scans[0].parts} == {"a.txt": 1, "b.txt": 1, "c.txt": 1}
    assert [rel for _rp, rel in scans[0].walk.files_for(root)] == ["a.txt", "c.txt"]


def test_folder_removed_during_the_walk_is_not_recorded_as_read(base, root, monkeypatch):
    """lstat の後にフォルダごと消えたファイルへ、確かめられていない更新時刻と大きさを付けない。"""
    _put(root / "d" / "a.txt")
    _put(root / "z.txt")
    _after_first_lstat(monkeypatch, root / "d" / "a.txt", lambda: (root / "d").rename(base / "moved"))

    parts = dict((part[0], part[1:]) for part in source_scan._scan_walk(root).parts)

    assert parts["d/a.txt"] == (None, None, None)
    assert None not in parts["z.txt"]


def test_unreadable_file_is_reported_and_recovers(root, monkeypatch):
    _put(root / "d" / "a.txt")
    _put(root / "d" / "b.txt")
    with monkeypatch.context() as patch:
        _fail_for(patch, "lstat", root / "d" / "a.txt")
        scan = source_scan._scan_walk(root)
        assert [part[0] for part in scan.parts] == ["d/b.txt"]
        assert scan.walk.skipped == {"unreadable_file": 1}
        assert scan.walk.unreadable == ["d"] and not scan.walk.complete
        with pytest.raises(PermissionError):
            list(scope_infer.safe_files(root, strict=True, stats={}))

    recovered = source_scan._scan_walk(root)

    assert [part[0] for part in recovered.parts] == ["d/a.txt", "d/b.txt"]
    assert recovered.walk.complete


def test_changes_are_seen_by_the_next_walk(root):
    """結果は走査をまたいで使い回さない。"""
    _put(root / "a.txt")
    first = source_scan._scan_walk(root).parts
    _put(root / "a.txt", "changed")
    second = source_scan._scan_walk(root).parts

    assert (first[0][3], second[0][3]) == (1, len("changed"))
    assert source_scan._sig(first) != source_scan._sig(second)


def test_reused_listing_still_has_file_details(root):
    """列挙を使い回す範囲の中（lstat が渡らない）でも、更新時刻と大きさを付ける。"""
    _put(root / "a.txt")
    scan = source_scan._scan_walk(root)

    with scope_infer.walk_reuse_scope():
        scope_infer.reuse_walk(scan.walk)
        reused = source_scan._scan_walk(root)

    assert reused.parts == scan.parts and None not in reused.parts[0]


@pytest.mark.parametrize("expires_at, expected", [(1, 1), (2, 1 + scope_infer._DIR_CHECK_ENTRIES)])
def test_deadline_stops_the_walk(root, monkeypatch, expires_at, expected):
    for i in range(scope_infer._DIR_CHECK_ENTRIES + 2):
        _put(root / f"f{i:03d}.txt")
    now = [0.0]
    monkeypatch.setattr(scope_infer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    seen = []

    with pytest.raises(scope_infer.ScopeWalkDeadlineExceeded):
        for _rp, rel in scope_infer.safe_files(root, deadline=50.0, stats={}):
            seen.append(rel)
            if len(seen) == expires_at:
                now[0] = 100.0

    assert len(seen) == expected


def test_first_file_is_reported_before_the_rest_is_touched(root, monkeypatch):
    """応答の遅い共有でも、最初の 1 件を確かめた時点で件数を出す。"""
    for i in range(3):
        _put(root / f"f{i}.txt")
    real, touched, reports = os.lstat, [], []

    def lstat(p, *a, **k):
        if str(p).endswith(".txt"):
            touched.append(os.path.basename(p))
        return real(p, *a, **k)
    monkeypatch.setattr(os, "lstat", lstat)

    source_scan._scan_walk(root, progress=lambda count: reports.append((count, list(touched))))

    assert reports[0] == (1, ["f0.txt"])
    assert touched == ["f0.txt", "f1.txt", "f2.txt"]


@pytest.mark.parametrize("count, expected", [(0, [0]), (1, [1]), (6, [1, 3, 6]), (7, [1, 3, 6, 7])])
def test_progress_reports_first_interval_and_last(root, monkeypatch, count, expected):
    monkeypatch.setattr(source_scan, "_SCAN_PROGRESS_INTERVAL", 3)
    for i in range(count):
        _put(root / f"f{i}.txt")
    calls = []

    source_scan._scan_walk(root, progress=calls.append)

    assert calls == expected


def test_progress_reports_by_time_when_the_walk_is_slow(root, monkeypatch):
    for i in range(4):
        _put(root / f"f{i}.txt")
    step = source_scan._SCAN_PROGRESS_SECONDS * 0.6
    now = [0.0]

    def monotonic():
        now[0] += step
        return now[0]
    monkeypatch.setattr(source_scan, "time", SimpleNamespace(monotonic=monotonic))
    calls = []

    source_scan._scan_walk(root, progress=calls.append)

    assert calls == [1, 3, 4]


def test_stop_raised_by_progress_ends_the_walk(root):
    class Stopped(Exception):
        pass

    for i in range(3):
        _put(root / f"f{i}.txt")
    calls = []

    def stop(count):
        calls.append(count)
        raise Stopped

    with pytest.raises(Stopped):
        source_scan._scan_walk(root, progress=stop)
    assert calls == [1]
