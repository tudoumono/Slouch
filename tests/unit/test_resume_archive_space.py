"""展開後に容量不足で止まった初回の再開で、展開済みの書庫の分を二重に求めない。書庫の展開は実物を使い、DB・空き・通信だけを模擬する。"""
import json
import os
import random
import shutil
import socket
import zipfile
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate as de
from sherpa import worlds
from sherpa.ingest import archive_extract, background, initial_space, resume_estimate, source_scan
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

    def world_state(_world, progress=None):
        scan = source_scan._scan_walk(root, progress)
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


CONVERTED = ("own.docx", "a.zip/doc.docx", "b.zip/doc.docx")


def _save_conversion(rel, path):
    meta_path, content = conv_cache._conv_cache_slot(
        conv_cache._conv_cache_root_for(worlds.derived_dir(WORLD) / "md"), rel)
    files = {f"md/{rel}.md": "表", f"rag/{rel}.rag.md": "<!-- chunk:c0 -->\n品目: 部品\n",
             f"rag/{rel}.rag_chunks.jsonl": json.dumps({
                 "chunk_id": "c0", "source_rel_path": rel, "content_type": "table_record",
                 "parent_id": "t1", "body": "品目: 部品"}, ensure_ascii=False) + "\n"}
    for name, text in files.items():
        (content / name).parent.mkdir(parents=True, exist_ok=True)
        (content / name).write_text(text, encoding="utf-8")
    meta_path.write_text(json.dumps({
        "key": conv_cache._conv_cache_source_key(path, "sig"), "rep_delta": {}, "files": list(files)}), encoding="utf-8")


@pytest.fixture
def converted(world):
    """直置きと書庫内の Word が、展開・変換まで済んで止まった資料フォルダ。"""
    # 1 件の変換の量が、書庫 1 件ごとの概算の差に埋もれない大きさにする。
    (world / "own.docx").write_bytes(b"own" * 200_000)
    for name in NAMES:
        with zipfile.ZipFile(world / name, "w") as zf:
            zf.writestr("doc.docx", name.encode() * 120_000)
            zf.writestr("data.bin", b"data" * 100)
    _extract(world)
    for rel in CONVERTED:
        _save_conversion(rel, (world if rel == "own.docx" else worlds.archives_dir(WORLD)) / rel)
    return world


def _count_lookups(monkeypatch):
    seen, lookup = [], conv_cache._conv_cache_lookup

    def counted(root, rel, key):
        seen.append(rel)
        return lookup(root, rel, key)

    monkeypatch.setattr(conv_cache, "_conv_cache_lookup", counted)
    return seen


def _check_twice(monkeypatch, root, between=lambda _root: None):
    """展開の前後の判定を続けて行い、`(前の必要量, 後の必要量, 後に照合した資料, 後の明細, 全件を数え直した必要量)` を返す。"""
    lookups, seen, index = _count_lookups(monkeypatch), [], {}
    monkeypatch.setattr(initial_space, "check_capacity", lambda needs, *_args, **_kwargs: seen.append(needs))
    manifest = source_scan.world_state(WORLD)[1]
    measured = initial_space.check_registration(WORLD, manifest, root)
    assert set(CONVERTED) <= set(lookups)
    between(root)
    lookups.clear()
    archives = worlds.archives_dir(WORLD)
    assert initial_space.check_expanded_registration(WORLD, manifest, archives, measured, index_manifest=index)
    again = list(lookups)
    assert initial_space.check_expanded_registration(WORLD, manifest, archives)
    return seen[0], seen[1], again, index, seen[2]


def test_unchanged_resume_looks_up_saved_conversions_once(converted, monkeypatch):
    before, after, again, index, full = _check_twice(monkeypatch, converted, _extract)
    assert again == []
    assert after == before
    assert all(after[place] >= full[place] for place in full)
    assert set(index) == {*CONVERTED, "a.zip/data.bin", "b.zip/data.bin"}
    assert index["a.zip/data.bin"] == (None, None, 400)


def _replace_archive(root):
    with zipfile.ZipFile(root / "a.zip", "w") as zf:
        zf.writestr("doc.docx", b"new" * 210_000)
    _extract(root)


def _replace_original(root):
    (root / "own.docx").write_bytes(b"new" * 210_000)


def _replace_member(_root):
    (worlds.archives_dir(WORLD) / "a.zip/doc.docx").write_bytes(b"new" * 210_000)


def _cache_root():
    return conv_cache._conv_cache_root_for(worlds.derived_dir(WORLD) / "md")


def _lose_conversion(_root):
    conv_cache._conv_cache_slot(_cache_root(), CONVERTED[1])[0].unlink()


def _lose_content(_root):
    shutil.rmtree(conv_cache._conv_cache_slot(_cache_root(), CONVERTED[1])[1])   # 鍵は残す


def _lose_content_file(_root):
    (conv_cache._conv_cache_slot(_cache_root(), CONVERTED[1])[1] / f"rag/{CONVERTED[1]}.rag.md").unlink()


@pytest.mark.parametrize("change", [_replace_archive, _replace_original, _replace_member, _lose_conversion,
                                    _lose_content, _lose_content_file])
def test_change_between_checks_counts_everything_again(converted, monkeypatch, change):
    before, after, again, index, full = _check_twice(monkeypatch, converted, change)
    assert sorted(again) == sorted(CONVERTED)
    assert after == full
    assert after["derived"] > before["derived"]   # 使えなくなった変換結果の分が戻る
    assert set(CONVERTED) <= set(index)


@pytest.mark.parametrize(("change", "same", "expected"), [
    (lambda _root: None, True, ["own.docx"]),   # 書庫本体とソースは、数え直すときも属性を見ない
    (_lose_conversion, False, []),              # 手元の照合で違うと分かれば、原本には触れない
])
def test_unchanged_check_touches_only_needed_originals(converted, monkeypatch, change, same, expected):
    (converted / "prog.cbl").write_text("       IDENTIFICATION DIVISION.\n", encoding="utf-8")
    seen, touched = [], []
    unchanged, lstat = initial_space._unchanged, os.lstat

    def recorded(path, *args, **kwargs):
        name = os.fspath(path)
        if isinstance(name, str) and name.startswith(f"{converted}{os.sep}"):
            touched.append(os.path.relpath(name, converted))
        return lstat(path, *args, **kwargs)

    def spied(*args):
        with monkeypatch.context() as patch:
            patch.setattr(os, "lstat", recorded)
            result = unchanged(*args)
        seen.append((result, list(touched)))
        return result

    monkeypatch.setattr(initial_space, "_unchanged", spied)
    _check_twice(monkeypatch, converted, change)
    assert seen[0] == (same, expected)


def test_without_saved_work_the_second_check_is_not_skipped(converted, monkeypatch):
    shutil.rmtree(_cache_root())
    monkeypatch.setattr(initial_space, "check_capacity", lambda *_args, **_kwargs: None)
    measured = initial_space.check_registration(WORLD, source_scan.world_state(WORLD)[1], converted)
    assert getattr(measured, "checked", None) is None


def test_nested_archive_stays_out_of_the_index(converted, monkeypatch):
    (worlds.archives_dir(WORLD) / "a.zip/inner.zip").write_bytes(b"nested")
    path = worlds.archive_manifest_path(WORLD)
    records = json.loads(path.read_text(encoding="utf-8"))
    records["a.zip"]["extracted_count"] += 1
    path.write_text(json.dumps(records), encoding="utf-8")
    _before, after, _again, index, full = _check_twice(monkeypatch, converted)
    assert set(index) == {*CONVERTED, "a.zip/data.bin", "b.zip/data.bin"}
    assert after == full


def test_path_collision_still_stops_after_saved_work_is_found(converted, monkeypatch):
    monkeypatch.setattr(initial_space, "check_capacity", lambda *_args, **_kwargs: None)
    manifest = {**source_scan.world_state(WORLD)[1], "a.zip/doc.docx": (1, 1, 10)}
    measured = initial_space.check_registration(WORLD, manifest, converted)
    with pytest.raises(FileExistsError):
        initial_space.check_expanded_registration(
            WORLD, manifest, worlds.archives_dir(WORLD), measured, index_manifest={})


def test_uncounted_member_is_counted_again(converted, monkeypatch):
    with zipfile.ZipFile(converted / "b.zip", "a") as zf:
        zf.writestr("book.xlsx", b"synthetic" * 100)
    _extract(converted)
    _save_conversion("b.zip/doc.docx", worlds.archives_dir(WORLD) / "b.zip/doc.docx")
    _before, after, again, _index, full = _check_twice(monkeypatch, converted)
    assert sorted(again) == sorted([*CONVERTED, "b.zip/book.xlsx"])
    assert after == full


def test_unchanged_resume_still_checks_current_free_space(converted, monkeypatch):
    lookups = _count_lookups(monkeypatch)
    manifest = source_scan.world_state(WORLD)[1]
    measured = initial_space.check_registration(WORLD, manifest, converted)
    lookups.clear()
    full_disks = {place: de.Fs(("dev", 1), 0, 2000 * de.GIB) for place in de.PLACES}
    monkeypatch.setattr(de, "place_filesystems", lambda _world: full_disks)
    with pytest.raises(background.LowDiskStop):
        initial_space.check_expanded_registration(WORLD, manifest, worlds.archives_dir(WORLD), measured, index_manifest={})
    assert lookups == []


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
