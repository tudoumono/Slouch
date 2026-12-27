"""書庫の同期中に容量不足が起きた場合の停止と再開。"""
import errno
import json
import os
import zipfile

import pytest
from archive_fixture import (
    CAPACITY,
    MEMBER,
    NAMES,
    WORLD,
    _entry,
    _extracted,
    _inject,
    _write_archive,
    env,
)

from sherpa.ingest import archive_extract as ax


def _seed_then_update(env, name: str) -> bytes:
    """旧版を取り込んでから原本だけ新版に更新し、旧版時点の manifest を返す。"""
    _write_archive(env.root / name, "旧版")
    assert env.sync() == []
    assert _extracted(env, name) == "旧版"
    _write_archive(env.root / name, "更新した新版")
    env.events.clear()
    return env.manifest.read_bytes()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("code", CAPACITY, ids=lambda c: errno.errorcode[c])
@pytest.mark.parametrize("stage", ["write", "retire", "publish", "manifest"])
def test_capacity_error_stops_ingest_and_next_sync_recovers(monkeypatch, env, stage, code, name):
    """容量不足なら LowDiskStop で止まり、空きが戻った次の取り込みで新版になる。"""
    before = _seed_then_update(env, name)
    with monkeypatch.context() as m:
        _inject(m, env, stage, code)
        with pytest.raises(ax.background.LowDiskStop):
            env.sync()
    assert any(e == "mark_failed" for e, _ in env.events)
    assert env.manifest.read_bytes() == before, "前回の manifest が変わっている"
    assert "after_old_removed" not in [e for e, _ in env.events], "未完了なのに完了と記録した"
    assert not [p for p in env.work.rglob("*") if p.is_file()], "作業領域に書きかけが残っている"
    if stage != "manifest":   # manifest の書き込みは差し替えの後なので、展開先はすでに新しい
        assert _extracted(env, name) == "旧版"

    assert env.sync() == []
    assert _extracted(env, name) == "更新した新版"
    assert _entry(env, name)["status"] == "ok"


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO], ids=lambda c: errno.errorcode[c])
@pytest.mark.parametrize("stage", ["hash", "write"])
def test_ordinary_io_error_keeps_previous(monkeypatch, env, stage, code, name):
    """容量不足以外の読取不能は止めず、前回の記録と展開物を維持する。"""
    before = json.loads(_seed_then_update(env, name))
    with monkeypatch.context() as m:
        _inject(m, env, stage, code)
        assert env.sync() == [name]
    assert _entry(env, name) == {**before[name], "last_sync_error": "read_failed"}
    assert _extracted(env, name) == "旧版"
    assert "mark_failed" not in [e for e, _ in env.events]


@pytest.mark.parametrize("stage", ["retire", "publish"])
def test_ordinary_swap_error_is_recorded_without_stopping(monkeypatch, env, stage):
    """容量不足以外の差し替え失敗は止めず、error と記録して旧版を残す。"""
    _seed_then_update(env, NAMES[0])
    with monkeypatch.context() as m:
        _inject(m, env, stage, errno.EACCES)
        env.sync()
    entry = _entry(env, NAMES[0])
    assert (entry["status"], entry["reason"]) == ("error", "other")
    assert _extracted(env, NAMES[0]) == "旧版"


def test_ordinary_manifest_error_marks_row_failed(monkeypatch, env):
    """容量不足以外の manifest 書き込み失敗は止めず、行へ失敗を残す。"""
    _seed_then_update(env, NAMES[0])
    with monkeypatch.context() as m:
        _inject(m, env, "manifest", errno.EACCES)
        assert env.sync() == [None]
    failed = [args[1:] for event, args in env.events if event == "mark_failed"]
    assert failed == [(WORLD, "archives", "archive_extract_failed")]
@pytest.mark.parametrize("removed", ["first.zip", "second.zip"])
def test_archive_removed_after_manifest_capacity_error_leaves_no_orphan(monkeypatch, env, removed):
    """初回取り込みが manifest の容量不足で止まり、再開前に原本が消えても展開物を孤児にしない。"""
    names = ["first.zip", "second.zip"]
    kept = next(name for name in names if name != removed)
    for name in names:
        _write_archive(env.root / name, f"{name} の本文")

    with monkeypatch.context() as m:
        _inject(m, env, "manifest", errno.ENOSPC)
        with pytest.raises(ax.background.LowDiskStop):
            env.sync()
        assert not env.manifest.exists(), "書き込みに失敗した manifest が残っている"
        (env.root / removed).unlink()

    assert env.sync() == []

    derived = env.manifest.parent
    orphans = [p for p in derived.rglob("*")
               if any(removed in part for part in p.relative_to(derived).parts)]
    assert not orphans, f"原本のない書庫の展開物が残っている: {orphans}"
    assert {p.relative_to(env.archives).parts[0]
            for p in env.archives.rglob("*") if p.is_file()} == {kept}
    assert not [p for p in env.work.rglob("*") if p.is_file()], "作業領域にファイルが残っている"

    assert removed not in json.loads(env.manifest.read_text(encoding="utf-8"))
    assert _entry(env, kept)["status"] == "ok"
    assert _extracted(env, kept) == f"{kept} の本文"


@pytest.mark.parametrize("name", NAMES)
def test_reverted_archive_after_manifest_capacity_error_restores_old_content(monkeypatch, env, name):
    """新版の manifest 書き込みで止まった後に旧版へ戻しても、旧 hash の一致だけで新版の展開物を採用しない。"""
    source = env.root / name
    _write_archive(source, "旧版")
    # 書庫は作り直すと内部の時刻で hash が変わりうるので、旧版はバイト列ごと控えておく
    old_bytes, old_stat = source.read_bytes(), source.stat()
    old_hash = ax.file_hash.sha256_hex(source)
    assert env.sync() == []
    assert _extracted(env, name) == "旧版"
    before = env.manifest.read_bytes()

    _write_archive(source, "更新した新版")
    assert source.read_bytes() != old_bytes
    with monkeypatch.context() as m:
        _inject(m, env, "manifest", errno.ENOSPC)
        with pytest.raises(ax.background.LowDiskStop):
            env.sync()
        assert env.manifest.read_bytes() == before, "前回の manifest が変わっている"
        source.write_bytes(old_bytes)
        # 更新時刻まで旧版と同じにして、最も「変更なし」と誤判定しやすい状態にする
        os.utime(source, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    assert ax.file_hash.sha256_hex(source) == old_hash
    with monkeypatch.context() as m:
        _inject(m, env, "hash", errno.EACCES)
        assert env.sync() == [None]
    assert env.manifest.with_suffix(".pending").exists()

    assert env.sync() == []
    assert _extracted(env, name) == "旧版", "旧版の hash で新版の展開物を採用した"
    assert _entry(env, name)["status"] == "ok"
    assert not [p for p in env.work.rglob("*") if p.is_file()], "作業領域にファイルが残っている"

    assert env.sync() == []
    assert _extracted(env, name) == "旧版"
def test_archive_moved_into_directory_of_same_name(env):
    """書庫 x.zip が普通のディレクトリ x.zip の中へ移ったら、旧展開物だけが消え x.zip/y.zip は残る。"""
    outer, nested = "x.zip", "x.zip/y.zip"
    source = env.root / outer
    _write_archive(source, "移動する書庫の本文")
    with zipfile.ZipFile(source, "a") as zf:
        zf.writestr("extra.txt", "追加の本文")
    assert env.sync() == []
    assert _extracted(env, outer) == "移動する書庫の本文"
    assert _entry(env, outer)["status"] == "ok"

    # 同じパスをファイルからディレクトリに変えるため、いったん別の場所へ退避する
    parked = env.root.parent / "parked.zip"
    source.rename(parked)
    source.mkdir()
    parked.rename(env.root / nested)

    # 2 回目は、後片付けが次の取り込みまで遅れて新しい展開物を消さないことの確認
    for attempt in ("移動直後", "変更なしの再取り込み"):
        assert env.sync() == [], attempt
        texts = {p.relative_to(env.archives).as_posix(): p.read_text(encoding="utf-8")
                 for p in env.archives.rglob("*.txt")}
        assert texts == {
            f"{nested}/{MEMBER}": "移動する書庫の本文",
            f"{nested}/extra.txt": "追加の本文",
        }, f"{attempt}: 旧 x.zip の中身が残ったか、x.zip/y.zip の展開物が消えた"
        manifest = json.loads(env.manifest.read_text(encoding="utf-8"))
        assert outer not in manifest, f"{attempt}: 原本のない x.zip の記録が残っている"
        assert manifest[nested]["status"] == "ok", attempt
        assert not [p for p in env.work.rglob("*") if p.is_file()], f"{attempt}: 作業領域にファイルが残っている"


def test_directory_replaced_by_archive_containing_same_named_directory(env):
    """x.zip/y.zip がなくなり x.zip が書庫になっても、その内部ディレクトリ y.zip を旧展開物として消さない。"""
    outer, nested = "x.zip", "x.zip/y.zip"
    directory, old_source = env.root / outer, env.root / nested
    directory.mkdir()
    _write_archive(old_source, "旧 y.zip の本文")
    with zipfile.ZipFile(old_source, "a") as zf:
        zf.writestr("old_only.txt", "旧 y.zip だけにある本文")
    assert env.sync() == []
    assert _extracted(env, nested) == "旧 y.zip の本文"
    assert _entry(env, nested)["status"] == "ok"

    old_source.unlink()
    directory.rmdir()
    _write_archive(env.root / outer, "新 x.zip の本文")
    with zipfile.ZipFile(env.root / outer, "a") as zf:
        # 旧 y.zip の展開先と同じパスに重ね、削除と取り違えの両方を検出する
        zf.writestr(f"y.zip/{MEMBER}", "新 x.zip の内部ディレクトリの本文")
        zf.writestr("y.zip/new_only.txt", "新 x.zip だけにある本文")

    # 2 回目は、後片付けが次の取り込みまで遅れて内部ディレクトリを消さないことの確認
    for attempt in ("置き換え直後", "変更なしの再取り込み"):
        assert env.sync() == [], attempt
        texts = {p.relative_to(env.archives).as_posix(): p.read_text(encoding="utf-8")
                 for p in env.archives.rglob("*.txt")}
        assert texts == {
            f"{outer}/{MEMBER}": "新 x.zip の本文",
            f"{nested}/{MEMBER}": "新 x.zip の内部ディレクトリの本文",
            f"{nested}/new_only.txt": "新 x.zip だけにある本文",
        }, f"{attempt}: 内部ディレクトリ y.zip が消えたか、旧 y.zip の中身が残っている"
        manifest = json.loads(env.manifest.read_text(encoding="utf-8"))
        assert nested not in manifest, f"{attempt}: 原本のない x.zip/y.zip の記録が残っている"
        assert manifest[outer]["status"] == "ok", attempt
        assert not [p for p in env.work.rglob("*") if p.is_file()], f"{attempt}: 作業領域にファイルが残っている"
