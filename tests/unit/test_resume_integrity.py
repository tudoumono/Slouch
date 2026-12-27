"""再開のとき、壊れた変換結果キャッシュの枠を使わず、その資料だけを変換し直すことを固定する。"""
from __future__ import annotations

import os
from types import SimpleNamespace

import openpyxl
import pytest

from sherpa import json_io, worlds
from sherpa.ingest.derived import conv_cache, conv_cache_integrity, publish
from tests._replace_row import offline_row
from tests.unit.test_convcache_perfile_resume import (
    _new_world,
    _snapshot_layers,
    _wrap_convert_with_arms,
    _write_fixture_files,
)

W, NAMES, BROKEN = "resume-integrity", ["a.xlsx", "b.xlsx", "c.xlsx"], "b.xlsx"
REL, KEY = "sub/a.xlsx", "key"


def _replace(path, data):
    path.unlink()   # ハードリンクで中身を共有する公開側まで壊さない
    path.write_bytes(data)


def _empty_all(content):
    files = [path for path in content.rglob("*") if path.is_file()]
    assert files
    for path in files:
        _replace(path, b"")


def _tear_chunks(content):
    chunks = content / "rag" / f"{BROKEN}.rag_chunks.jsonl"
    data = chunks.read_bytes()
    _replace(chunks, data[:len(data) // 2])


def _drop_human_md(content):
    (content / "md" / f"{BROKEN}.md").unlink()


def _forget(meta_path, *keys):
    """`keys` を書かなかった旧い版の枠にする。"""
    meta = json_io.read_json(meta_path)
    for key in keys:
        del meta[key]
    json_io.write_json_atomic(meta_path, meta)


@pytest.fixture
def warnings(monkeypatch):
    """枠を使わなかった知らせだけを集める。"""
    lines = []

    def warning(text, *args, **_kwargs):
        if text.startswith("変換結果キャッシュの枠"):
            lines.append(text % args)

    monkeypatch.setattr(conv_cache.base._log, "warning", warning)
    return lines


@pytest.fixture
def built(tmp_path, monkeypatch, warnings):
    monkeypatch.setenv("SHERPA_MD_WORKERS", "1")   # 子プロセスの変換は数えられない
    source = _new_world(tmp_path, monkeypatch, W)
    _write_fixture_files(source, NAMES)
    calls = _wrap_convert_with_arms(monkeypatch)
    derived = worlds.derived_md_dir(W)

    def build():
        calls.clear()
        warnings.clear()
        report = publish.build_derived(source, derived, world_sig="s1", row=offline_row("w"))
        assert report.get("error") is None, report
        return list(calls)

    assert build() == NAMES
    root = conv_cache._conv_cache_root_for(derived)
    return SimpleNamespace(source=source, build=build, layers=_snapshot_layers(W),
                           slot=lambda rel: conv_cache._conv_cache_slot(root, rel))


@pytest.mark.parametrize("forgotten", [(), ("sizes",), ("sizes", "files")], ids=["now", "no_sizes", "no_files"])
@pytest.mark.parametrize("damage", [_empty_all, _tear_chunks, _drop_human_md])
def test_only_the_damaged_document_is_converted_again(built, warnings, damage, forgotten):
    for name in NAMES:
        _forget(built.slot(name)[0], *forgotten)
    damage(built.slot(BROKEN)[1])

    assert built.build() == [BROKEN]
    assert any(BROKEN in line and "理由: " in line for line in warnings)
    assert _snapshot_layers(W) == built.layers
    assert built.build() == [] and warnings == []


@pytest.mark.parametrize("forgotten", [("sizes",), ("sizes", "files")])
def test_an_old_slot_is_read_once_and_then_checked_by_size_only(built, monkeypatch, forgotten):
    before = {name: json_io.read_json(built.slot(name)[0]) for name in NAMES}
    for name in NAMES:
        _forget(built.slot(name)[0], *forgotten)
    read = []
    check = conv_cache_integrity._check_chunk_rows
    monkeypatch.setattr(conv_cache_integrity, "_check_chunk_rows",
                        lambda chunks, rag_md: (read.append(chunks.name), check(chunks, rag_md))[1])

    assert built.build() == []
    assert len(set(read)) == len(NAMES)
    assert {name: json_io.read_json(built.slot(name)[0])["sizes"] for name in NAMES} == {
        name: meta["sizes"] for name, meta in before.items()}
    read.clear()
    assert built.build() == [] and read == []
    assert _snapshot_layers(W) == built.layers


def test_a_source_changed_with_its_time_restored_is_converted_from_the_current_text(built):
    source = built.source / BROKEN
    before = source.stat()
    book = openpyxl.Workbook()
    book.active["A1"], book.active["B1"] = "No", "内容"
    book.active["A2"], book.active["B2"] = 1, "CURRENTTEXT"
    book.save(source)
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    _empty_all(built.slot(BROKEN)[1])

    assert built.build() == [BROKEN]
    for suffix in (".rag.md", ".rag_chunks.jsonl"):
        text = json_io.read_text_maybe_gzip(worlds.derived_rag_dir(W) / (BROKEN + suffix))
        assert "CURRENTTEXT" in text and "NEEDLE" not in text


# ---- 枠 1 つだけの確認 ----

@pytest.fixture
def slot(tmp_path):
    """人向け MD と断片が 0 バイトの、正常な空の資料の枠。"""
    layers = {name: tmp_path / name for name in ("md", "rag", "ir")}
    for suffix, text in ((".md", ""), (".md.meta.json", "{}"), (".evidence.json", "{}"), (".context.json", "{}"),
                         (".rag.md", "生成手段: 規則\n"), (".rag_chunks.jsonl", "")):
        path = layers[conv_cache.base._LAYER_FOR_SIDECAR_SUFFIX[suffix]] / (REL + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    root = tmp_path / "cache"

    def store():
        conv_cache._conv_cache_store(root, REL, KEY, {}, layers["md"], layers["rag"], layers["ir"])

    store()
    meta, content = conv_cache._conv_cache_slot(root, REL)
    return SimpleNamespace(meta=meta, content=content, store=store, outside=tmp_path / "outside",
                           hit=lambda: conv_cache._conv_cache_lookup(root, REL, KEY))


@pytest.mark.parametrize("forgotten", [(), ("sizes",), ("sizes", "files")])
def test_an_empty_document_is_still_a_hit(slot, warnings, forgotten):
    _forget(slot.meta, *forgotten)
    assert slot.hit() is not None and warnings == []


def test_an_old_slot_that_never_had_human_md_is_still_a_hit(slot, warnings):
    (slot.content / "md" / f"{REL}.md").unlink()
    _forget(slot.meta, "sizes", "files")   # 版の記録（human_md_sig）も無い枠
    assert slot.hit() is not None and warnings == []


def _to_link(path, outside):
    path.rename(outside)
    path.symlink_to(outside)


@pytest.mark.parametrize("forgotten", [(), ("sizes",)])
@pytest.mark.parametrize("place", ["", "rag", f"rag/{REL}.rag_chunks.jsonl", ".."],
                         ids=["slot", "layer", "file", "parent"])
def test_a_link_with_the_same_contents_is_refused(slot, warnings, place, forgotten):
    _forget(slot.meta, *forgotten)
    _to_link(slot.content.parent if place == ".." else slot.content / place, slot.outside)
    assert slot.hit() is None
    assert len(warnings) == 1 and "リンク" in warnings[0]


@pytest.mark.parametrize("parent", [False, True])
def test_a_linked_slot_is_replaced_without_touching_its_target(slot, parent):
    linked = slot.content.parent if parent else slot.content

    def outside():
        return {path: path.read_bytes() for path in slot.outside.rglob("*") if path.is_file()}

    _to_link(linked, slot.outside)
    before = outside()
    assert before
    slot.store()
    assert slot.hit() is not None and not linked.is_symlink()
    assert before == outside()


@pytest.mark.parametrize("forgotten", [(), ("sizes",)])
@pytest.mark.parametrize("absolute", [False, True])
def test_a_recorded_path_outside_the_slot_is_refused(slot, warnings, absolute, forgotten):
    secret = slot.content.parent / "secret"
    secret.write_bytes(b"x")
    name = str(secret) if absolute else "../secret"
    meta = json_io.read_json(slot.meta)
    meta["files"].append(name)
    meta["sizes"][name] = 1
    json_io.write_json_atomic(slot.meta, meta)
    _forget(slot.meta, *forgotten)
    assert slot.hit() is None
    assert len(warnings) == 1 and "パスが不正" in warnings[0]


def test_a_document_path_outside_the_cache_is_refused(slot):
    meta = json_io.read_json(slot.meta)
    assert "パスが不正" in conv_cache_integrity.find_damage(
        meta, slot.content, "../a.xlsx", conv_cache._CONV_CACHE_SIDECAR_SUFFIXES)


def test_a_file_added_after_saving_is_refused(slot, warnings):
    meta = json_io.read_json(slot.meta)
    name = f"ir/{REL}.context.json"
    meta["files"].remove(name)
    del meta["sizes"][name]
    json_io.write_json_atomic(slot.meta, meta)
    assert slot.hit() is None
    assert len(warnings) == 1 and name in warnings[0]


def test_old_plain_chunks_cut_between_lines_are_refused(slot, warnings):
    _forget(slot.meta, "sizes")
    rag = slot.content / "rag"
    _replace(rag / f"{REL}.rag.md", "<!-- chunk:c1 -->\n一\n<!-- chunk:c2 -->\n二\n".encode())
    chunks = rag / f"{REL}.rag_chunks.jsonl"
    _replace(chunks, b'{"chunk_id": "c1"}\n{"chunk_id": "c2"}\n')
    assert slot.hit() is not None and warnings == []
    _replace(chunks, b'{"chunk_id": "c1"}\n')
    assert slot.hit() is None
    assert len(warnings) == 1 and "件数" in warnings[0]
