"""もう一方の検索データ（A／B）を作るとき、変換した資料を作り直さずハードリンクで共有する。
設計: docs/design/rag.md「変換結果の保存と戻し」。
"""
from __future__ import annotations

import json
import os
import shutil

import pytest

from sherpa import worlds
from sherpa.ingest.derived import conv_cache, publish
from sherpa.publication import binding
from tests._replace_row import offline_row
from tests.unit.test_convcache_perfile_resume import (
    _new_world,
    _snapshot_layers,
    _wrap_convert_with_arms,
    _write_fixture_files,
)

W, NAMES = "sample_shared", ["a.xlsx", "b.xlsx", "c.xlsx"]


def _build(source, slot):
    with binding.select(W, {"slot": slot}):
        publish.build_derived(source, worlds.derived_md_dir(W), world=W, row=offline_row(W))
        return worlds.derived_dir(W), _snapshot_layers(W)


def _content(root) -> dict:
    """公開する 3 層の本体（印と来歴の小さなメタを除く）の実体。"""
    return {p.relative_to(root).as_posix(): p.stat().st_ino for layer in ("md", "rag", "ir")
            for p in (root / layer).rglob("*") if p.is_file() and p.name[0] != "." and not p.name.endswith(".derived.json")}


@pytest.fixture
def first(tmp_path, monkeypatch):
    source = _new_world(tmp_path, monkeypatch, W)
    _write_fixture_files(source, NAMES)
    calls = _wrap_convert_with_arms(monkeypatch)
    root, layers = _build(source, "A")
    assert len(calls) == len(NAMES)
    calls.clear()
    return source, root, layers, calls


def test_other_slot_shares_the_converted_files_and_keeps_them_after_the_source_is_gone(first):
    source, a_root, a_layers, calls = first
    b_root, b_layers = _build(source, "B")

    assert b_root != a_root and not calls and b_layers == a_layers
    assert _content(b_root) == _content(a_root) and len(_content(b_root)) >= 3 * len(NAMES)      # 同じ実体
    shutil.rmtree(a_root)
    assert _build(source, "B")[1] == a_layers and not calls


def test_only_changed_files_are_converted_and_the_live_slot_is_not_touched(first):
    source, a_root, _layers, calls = first
    before = {p: (p.stat().st_ino, p.read_bytes()) for p in a_root.rglob("*") if p.is_file()}
    _write_fixture_files(source, ["b.xlsx"])
    os.utime(source / "b.xlsx", ns=(1, 1))
    (source / "c.xlsx").unlink()
    _root, layers = _build(source, "B")

    assert len(calls) == 1 and not any("c.xlsx" in name for name in layers)
    assert before == {p: (p.stat().st_ino, p.read_bytes()) for p in a_root.rglob("*") if p.is_file()}


def test_a_changed_pipeline_does_not_reuse_the_other_slot(first, monkeypatch):
    source, _root, _layers, calls = first
    monkeypatch.setattr(conv_cache, "_current_conv_cache_pipeline_sig", lambda: "changed")
    _build(source, "B")
    assert len(calls) == len(NAMES)


def test_reconverting_one_file_never_returns_the_other_slot(first):
    """「再変換」は必ず変換し直す。自分の側の枠を消しても、もう一方の同じ鍵の結果を返さない。"""
    source, _root, _layers, calls = first
    _build(source, "B")
    with binding.select(W, {"slot": "B"}):
        derived = worlds.derived_md_dir(W)
        shutil.rmtree(worlds.derived_dir(W) / "_conv_cache")
        publish.derive_one(source, derived, source / "a.xlsx", "a.xlsx", row=offline_row(W), world=W)
    assert calls == ["a.xlsx"]


@pytest.mark.parametrize("mark", [{"password_protected": True}, {"legacy_failure": {"reason": "legacy_conversion_failed", "limit": 1}}])
def test_a_failure_notice_is_checked_again_by_each_slot(first, mark):
    source, a_root, _layers, calls = first
    meta_path = conv_cache._conv_cache_slot(a_root / "_conv_cache", "a.xlsx")[0]
    meta = json.loads(meta_path.read_text())
    meta["rep_delta"].update(mark)
    meta_path.write_text(json.dumps(meta))
    _build(source, "B")
    assert calls == ["a.xlsx"]


def test_a_linked_or_custom_location_is_not_shared(first, tmp_path):
    _source, a_root, _layers, _calls = first
    with binding.select(W, {"slot": "B"}):
        assert conv_cache._conv_cache_shared_root(W, worlds.derived_dir(W) / "_conv_cache") == a_root / "_conv_cache"
        assert conv_cache._conv_cache_shared_root(W, tmp_path / "other" / "_conv_cache") is None
        assert conv_cache._conv_cache_shared_root(None, worlds.derived_dir(W) / "_conv_cache") is None
        moved = tmp_path / "moved"
        (a_root / "_conv_cache").rename(moved)
        (a_root / "_conv_cache").symlink_to(moved)
        assert conv_cache._conv_cache_shared_root(W, worlds.derived_dir(W) / "_conv_cache") is None


def test_missing_shared_rag_is_reconverted_without_touching_live_slot(first):
    source, a_root, a_layers, calls = first

    def files(root):
        return [p for p in root.rglob("*") if p.is_file()]

    def snap():
        return {p: (p.stat().st_ino, p.read_bytes()) for p in files(a_root)}

    rag = {p.stat().st_ino for p in files(a_root / "rag")
           if "a.xlsx" in p.relative_to(a_root).as_posix()}
    cached = [p for p in files(a_root / "_conv_cache") if p.stat().st_ino in rag]
    assert cached
    for p in cached:
        p.unlink()
    before = snap()
    _root, layers = _build(source, "B")

    assert calls == ["a.xlsx"]
    assert set(layers) == set(a_layers)
    assert snap() == before


def test_restore_removes_links_on_second_failure(tmp_path, monkeypatch):
    from pathlib import Path

    srcs = []
    for s in list(conv_cache._CONV_CACHE_SIDECAR_SUFFIXES)[:2]:
        p = tmp_path / "c" / conv_cache.base._LAYER_FOR_SIDECAR_SUFFIX[s] / f"a{s}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
        srcs.append(p)
    real, linked = os.link, []

    def link(src, dst):
        if Path(src) == srcs[1]:
            raise OSError("link")
        real(src, dst)
        linked.append(Path(src))

    def copy(src, dst):
        Path(dst).write_text("partial")
        raise OSError("copy")

    monkeypatch.setattr(conv_cache.os, "link", link)
    monkeypatch.setattr(conv_cache.shutil, "copy2", copy)
    out = tmp_path / "out"
    assert not conv_cache._conv_cache_restore(
        tmp_path / "c", "a", out / "md", out / "rag", out / "ir")
    assert linked == [srcs[0]]
    assert [p.read_text() for p in srcs] == ["x", "x"]
    assert not [p for p in out.rglob("*") if p.is_file()]


@pytest.mark.parametrize("denied", [False, True])
def test_failed_asset_restore_stops_if_cleanup_is_denied(tmp_path, monkeypatch, denied):
    src = tmp_path / "cache" / "rag" / "a.assets"
    src.mkdir(parents=True)
    (src / "image").write_bytes(b"x")
    out = tmp_path / "out"
    dst = out / "a.assets"

    def fail_copy(src_file, target):
        os.link(src_file, target)
        raise OSError("interrupted")

    monkeypatch.setattr(conv_cache, "_link_or_copy", fail_copy)
    args = (tmp_path / "cache", "a", out, out, out)
    if denied:
        def deny_remove(path):
            raise PermissionError("denied")

        monkeypatch.setattr(shutil, "rmtree", deny_remove)
        with pytest.raises(conv_cache.RestoreCleanupError):
            conv_cache._conv_cache_restore(*args, own=False)
    else:
        assert not conv_cache._conv_cache_restore(*args, own=False)
        assert not dst.exists()
    assert (src / "image").read_bytes() == b"x"


def fail(code):
    def f(*a, **k):
        raise OSError(code, "synthetic")
    return f

@pytest.mark.parametrize("kind", ["sidecar", "assets"])
def test_restore_keeps_enospc(tmp_path, monkeypatch, kind):
    import errno

    c = tmp_path / "cache"
    s = next(iter(conv_cache._CONV_CACHE_SIDECAR_SUFFIXES))
    src = (c / "rag/a.assets/sub/i.png" if kind == "assets"
           else c / conv_cache.base._LAYER_FOR_SIDECAR_SUFFIX[s] / f"a{s}")
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x")
    monkeypatch.setattr(conv_cache.os, "link", fail(errno.EXDEV))
    monkeypatch.setattr(conv_cache.shutil, "copy2", fail(errno.ENOSPC))
    with pytest.raises(OSError) as e:
        conv_cache._conv_cache_restore(c, "a", *(tmp_path / d for d in ("md", "rag", "ir")))
    assert e.value.errno == errno.ENOSPC
    assert not (tmp_path / "rag/a.assets").exists()


@pytest.mark.parametrize("bad", ["a.md", "x.png"])
def test_restore_raises_enospc(tmp_path, monkeypatch, bad):
    import errno
    from pathlib import Path

    c, o = tmp_path / "c", tmp_path / "o"
    for p in ("ir/a.evidence.json", "md/a.md", "rag/a.assets/x.png"):
        f = c / p
        f.parent.mkdir(parents=True)
        f.write_text("{}")

    def copy(s, d):
        if Path(s).name == bad:
            raise OSError(errno.ENOSPC, "full")
        return shutil.copyfile(s, d)

    monkeypatch.setattr(conv_cache, "_link_or_copy", copy)
    with pytest.raises(OSError) as e:
        conv_cache._conv_cache_restore_content(
            c, "a", "b", o / "md", o / "rag", o / "ir")
    assert e.value.errno == errno.ENOSPC
    assert not [p for p in o.rglob("*") if p.is_file()]


def test_cache_store_stops_on_full_disk(tmp_path, monkeypatch):
    import errno

    assets = tmp_path / "rag" / "a.assets"
    assets.mkdir(parents=True)
    (assets / "x").write_bytes(b"x")

    def full(*args):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(conv_cache, "_link_or_copy", full)
    with pytest.raises(OSError) as error:
        conv_cache._conv_cache_store(tmp_path / "cache", "a", "k", {}, tmp_path / "md", assets.parent, tmp_path / "ir")
    assert error.value.errno == errno.ENOSPC


@pytest.mark.parametrize("kind", ["enospc", "cleanup"])
def test_stop_before_publication(first, monkeypatch, kind):
    import errno
    from sherpa.ingest.derived import build_file as loop

    source, root, initial, _ = first
    assert len(NAMES) >= 3
    before, seen = _content(root), []
    if kind == "enospc":
        error, expected = OSError(errno.ENOSPC, "full"), loop.background.LowDiskStop
    else:
        error = conv_cache.RestoreCleanupError("cleanup")
        expected = conv_cache.RestoreCleanupError

    original = loop._convert_file

    def stop(run, fs):
        seen.append(fs.rel)
        if len(seen) == 1:
            return original(run, fs)
        raise error

    monkeypatch.setattr(loop.background, "in_run", lambda: True)
    monkeypatch.setattr(loop, "_convert_file", stop)
    with pytest.raises(expected) as caught:
        _build(source, "B")

    assert (caught.value.__cause__ if kind == "enospc" else caught.value) is error
    assert len(seen) == 2  # 後続へ進まない
    assert _content(root) == before
    with binding.select(W, {"slot": "B"}):
        assert _content(worlds.derived_dir(W)) == {}
    monkeypatch.setattr(loop, "_convert_file", original)
    rebuilt, layers = _build(source, "B")
    assert layers == initial
    assert _content(rebuilt).keys() == before.keys()
