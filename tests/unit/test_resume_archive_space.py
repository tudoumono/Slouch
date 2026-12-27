"""展開後に容量不足で止まった初回の再開で、展開済みの書庫の分を二重に求めない。書庫の展開は実物を使い、DB・空き・通信だけを模擬する。"""
import json
import random
import socket
import zipfile
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate as de
from sherpa import worlds
from sherpa.ingest import archive_extract, initial_space, resume_estimate, source_scan
from sherpa.ingest.derived import conv_cache
from sherpa.publication import binding

WORLD = "w1"
RECORD = {"slot": "A", "id": "r1", "settings": {
    "provider": "ollama", "model": "m", "dimensions": 1024, "target": "t", "embed_table_max_rows": 20}}
NAMES = ("a.zip", "b.zip")


def _write_archive(path, seed):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("sub/data.bin", random.Random(seed).randbytes(1_000_000))
        zf.writestr("book.xlsx", b"synthetic" * 100)   # 行数を数えられない Excel


@pytest.fixture
def world(monkeypatch, tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    for seed, name in enumerate(NAMES):
        _write_archive(root / name, seed)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setenv("SHERPA_OBSERVATION_DIR", str(tmp_path / "observations"))
    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)

    def refuse(*_args, **_kwargs):
        raise AssertionError("試験中の通信は禁止")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(de.ocr_routes, "ocr_enabled", lambda: False)
    disks = {place: de.Fs(("dev", 1), 1000 * de.GIB, 2000 * de.GIB) for place in de.PLACES}
    monkeypatch.setattr(de, "place_filesystems", lambda _world: disks)
    monkeypatch.setattr(conv_cache, "_current_conv_cache_pipeline_sig", lambda: "sig")
    monkeypatch.setattr(archive_extract, "replace_rows", SimpleNamespace(
        before_swap=lambda *_args, **_kwargs: None, after_old_removed=lambda *_args, **_kwargs: None,
        settings_sig=lambda *_args, **_kwargs: "s"))

    def world_state(_world):
        scan = source_scan._scan_walk(root)
        state = source_scan._WorldState(("sig", source_scan._manifest(scan.parts)))
        state.scan = scan
        return state

    monkeypatch.setattr(source_scan, "world_state", world_state)
    with worlds.pin_world_root(WORLD, root), binding.select(WORLD, RECORD):
        yield root


def _extract(root):
    found = archive_extract.sync_world_archives(WORLD, root, row=SimpleNamespace(world=WORLD, ingest_no=1))
    assert {name: found[name]["status"] for name in NAMES} == dict.fromkeys(NAMES, "ok")


def _needs(monkeypatch, check, *args):
    seen = []
    with monkeypatch.context() as patch:
        patch.setattr(initial_space, "check_capacity", lambda needs, *_args, **_kwargs: seen.append(needs))
        check(WORLD, source_scan.world_state(WORLD)[1], *args)
    return seen[0]


def _before_extraction(monkeypatch, root):
    return _needs(monkeypatch, initial_space.check_registration, root)


def _sizes(root):
    return [(root / name).stat().st_size for name in NAMES]


def test_resume_does_not_ask_for_extracted_bytes_again(world, monkeypatch):
    first = _before_extraction(monkeypatch, world)
    assert first["derived"] > 3 * sum(_sizes(world))
    _extract(world)
    resumed = _before_extraction(monkeypatch, world)
    assert resumed["derived"] < min(_sizes(world))
    after = _needs(monkeypatch, initial_space.check_expanded_registration, worlds.archives_dir(WORLD))
    assert all(resumed[place] >= after[place] for place in after)   # 展開後の再判定より少なく見積もらない

    monkeypatch.setattr(archive_extract, "extract_archive", lambda *_args, **_kwargs: pytest.fail("再展開した"))
    _extract(world)


def _change_source(root):
    _write_archive(root / "a.zip", 9)


def _lose_member(_root):
    (worlds.archives_dir(WORLD) / "a.zip/sub/data.bin").unlink()


def _replace_with_link(_root):
    dest = worlds.archives_dir(WORLD) / "a.zip"
    moved = worlds.derived_dir(WORLD) / "moved"
    dest.rename(moved)
    dest.symlink_to(moved, target_is_directory=True)


def _lose_record(_root):
    path = worlds.archive_manifest_path(WORLD)
    records = json.loads(path.read_text(encoding="utf-8"))
    del records["a.zip"]
    path.write_text(json.dumps(records), encoding="utf-8")


@pytest.mark.parametrize("damage", [_change_source, _lose_member, _replace_with_link, _lose_record])
def test_unconfirmed_archive_keeps_full_estimate(world, monkeypatch, damage):
    _extract(world)
    damage(world)
    a, b = _sizes(world)
    assert 3 * a < _before_extraction(monkeypatch, world)["derived"] < 3 * a + 9 * b


def test_interrupted_extraction_keeps_full_estimate(world, monkeypatch):
    _extract(world)
    worlds.archive_manifest_path(WORLD).with_suffix(".pending").write_text(json.dumps(list(NAMES)), encoding="utf-8")
    assert _before_extraction(monkeypatch, world)["derived"] > 9 * sum(_sizes(world))


def _option():
    return next(item for item in resume_estimate.options(WORLD, rows=20, dim=1024)
                if (item["rows"], item["dim"]) == (20, 1024))


def test_options_agree_with_check_and_report_uncounted_excel(world, monkeypatch):
    before = _option()
    assert any("2件の書庫" in text for text in before["warnings"])
    assert not any("未変換のExcel" in text for text in before["warnings"])
    _extract(world)
    after = _option()
    assert after["peak_bytes"] == sum(_before_extraction(monkeypatch, world).values())
    assert after["peak_bytes"] < before["peak_bytes"]
    assert not any("件の書庫" in text for text in after["warnings"])
    assert any("2件の未変換のExcel" in text for text in after["warnings"])
