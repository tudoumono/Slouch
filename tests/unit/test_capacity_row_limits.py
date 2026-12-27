"""表をまとめる行数の設定を、取り込み前の容量の見積もりに反映する。

実害の再現: 行数を小さくするとベクトルが増えるのに、固定の割合で見積もって空き不足を見落とす。
"""
from __future__ import annotations

import math
import os
import time
import zipfile

import openpyxl
import pytest

from sherpa import disk_estimate as de, disk_sources, table_rows
from sherpa.es import row_groups
from sherpa.ingest import initial_space

DIM = 1024
ROW_BYTES = de._cache_row_bytes(DIM)


@pytest.fixture(autouse=True)
def _no_ocr(monkeypatch):
    monkeypatch.setenv("SHERPA_OCR_ENABLED", "0")


def _save(path, rows):
    """`rows` を 1 行目から書く。None は空行、行の中の None は空のセル。"""
    wb = openpyxl.Workbook()
    ws = wb.active
    for r, values in enumerate(rows, 1):
        for c, value in enumerate(values or (), 1):
            if value is not None:
                ws.cell(r, c, value)
    wb.save(path)
    return path


def _table(n):
    return [["番号", "名称", "数量"], *([i, f"品{i:04d}", i * 2] for i in range(n))]


def _measure(path):
    return de.measure_ooxml(path, "xlsx", deadline=time.monotonic() + 60)


def _use_rows(monkeypatch, rows):
    record = None if rows is None else {"settings": {"embed_table_max_rows": rows}}
    monkeypatch.setattr(table_rows.binding, "current", lambda world=None: record)


def _xlsx_counts(size=de.MB):
    counts = de._new_counts()
    de._add(counts, "xlsx", size, media=0)
    return counts


# ---- 中身を数えた xlsx ----

def test_table_vectors_follow_the_row_limit(tmp_path):
    measured = _measure(_save(tmp_path / "a.xlsx", _table(400)))
    _derived, chunks = measured                      # 戻り値は今までどおり 2 要素
    assert chunks == 401
    assert measured.vectors[0] == 401
    assert measured.vectors[4] == math.ceil(401 / 5)
    assert measured.vectors[19] == math.ceil(401 / 20)
    assert math.ceil(401 / 50) <= measured.vectors[49] < measured.vectors[19]
    assert list(measured.vectors) == sorted(measured.vectors, reverse=True)


@pytest.mark.parametrize("row", [
    ["本文だけの行です"],                              # 値が 1 つ
    ["項目", None, None, "離れた値"],                  # 間に空の列がある
    [1, 2, 3],                                        # 見出しになる行が無い
])
def test_rows_that_are_not_a_table_are_not_divided_by_the_row_limit(tmp_path, row):
    vectors = _measure(_save(tmp_path / "a.xlsx", [row] * 300)).vectors
    ratio = de.COEFS["xlsx"].vec_ratio
    assert vectors[49] == vectors[19] == pytest.approx(300 * ratio)
    assert vectors[0] == pytest.approx(300)


def test_each_small_table_keeps_its_own_vector(tmp_path):
    rows = []
    for _ in range(40):
        rows += [*_table(4), None]
    vectors = _measure(_save(tmp_path / "a.xlsx", rows)).vectors
    assert vectors[49] == vectors[19] == 40
    assert vectors[2] == 40 * 2
    assert vectors[0] == 40 * 5


def _actual_vectors(rows, max_rows):
    """実際の索引と同じ束ね方でベクトルの本数を数える。"""
    header = [str(v) for v in rows[0]]
    records, anchors = [], {}
    for i, values in enumerate(rows):
        body = "\n".join(f"{k}: {v}" for k, v in zip(header, values))
        records.append({"chunk_id": f"c{i}", "content_type": "table_record", "parent_id": "t", "body": body})
        anchors[f"c{i}"] = f"出所: a.xlsx\n{body}"
    entries = row_groups._iter_rag_chunk_entries(None, "a.xlsx", anchors, {}, records, max_rows=max_rows)
    return sum(not skip for *_entry, skip in entries)


@pytest.mark.parametrize("wide", [False, True])
def test_estimate_is_not_below_the_real_grouping(tmp_path, wide):
    rows = _table(300)
    if wide:
        rows = [[f"とても長い列の見出し{c}" for c in range(12)],
                *([f"{i}行{c}列" + "長い値" * 12 for c in range(12)] for i in range(300))]
    vectors = _measure(_save(tmp_path / "a.xlsx", rows)).vectors
    for n in (1, 2, 19, 20, 21, 22, 25, 50):
        assert vectors[n - 1] >= _actual_vectors(rows, n)
    if wide:
        assert vectors[49] > math.ceil(301 / 50)      # 1 本の上限（7600 バイト）で、設定の行数までは入らない


def test_images_are_not_bundled():
    features = {"rows": 0.0, "cells": 0.0, "text": 0.0, "other_rows": 0.0, "table_groups": [0.0] * 50,
                "media_n": 7, "media_bytes": 10}
    assert set(disk_sources._estimate_xlsx(features).vectors) == {7.0}


# ---- 必要量 ----

def test_unmeasured_xlsx_grows_for_small_limits_and_never_shrinks():
    def embed(counts, rows):
        return de.compute_needs(counts, None, mode="register", dim=DIM, max_rows=rows)["embed"]

    counts = _xlsx_counts()
    chunks = 620 + 4
    assert embed(counts, None) == embed(counts, 20) == embed(counts, 50) == math.ceil(chunks * 0.25 * ROW_BYTES)
    assert embed(counts, 1) == chunks * ROW_BYTES
    other = de._new_counts()
    de._add(other, "docx", de.MB, media=0)
    assert embed(other, 1) == embed(other, 50)


def test_measured_and_unmeasured_files_are_added_separately(tmp_path):
    counts = _xlsx_counts()
    measured = _measure(_save(tmp_path / "a.xlsx", _table(400)))
    de._add(counts, "xlsx", 1000, measured=measured, media=0)
    need = de.compute_needs(counts, None, mode="register", dim=DIM, max_rows=20)
    assert need["embed"] == pytest.approx((measured.vectors[19] + (620 + 4) * 0.25) * ROW_BYTES, abs=1)


def test_manifest_estimate_uses_the_selected_slot(monkeypatch):
    items = {"a.xlsx": [1, 1, de.MB]}
    _use_rows(monkeypatch, 1)
    small = de.manifest_needs(items, DIM)["embed"]
    _use_rows(monkeypatch, None)
    assert small == pytest.approx(4 * de.manifest_needs(items, DIM)["embed"], abs=4)


# ---- 画面の見積もり ----

def _fss():
    return {p: de.Fs(("dev", 1), 500 * de.GIB, 600 * de.GIB) for p in de.PLACES}


def test_registration_uses_new_setting_and_existing_world_keeps_its_own(monkeypatch):
    monkeypatch.setattr(de.disk_estimate_dim, "embed_dim", lambda *a, **k: (DIM, True))
    monkeypatch.setattr(de, "initial_cache_linked", lambda: True)
    monkeypatch.setattr(de, "conv_cache_linked", lambda world: True)
    monkeypatch.setattr(de, "_uses_large_cache_pages", lambda world: False)
    monkeypatch.setattr(de.embed_cache, "_embed_cache_kind", lambda path: "i8")
    monkeypatch.setattr(de.indices, "_concrete_indices", lambda world: [])
    counts = _xlsx_counts()

    def embed(world, *, system, created):
        monkeypatch.setattr(de.store, "get_system_settings", lambda: {"embed_table_max_rows": system})
        _use_rows(monkeypatch, created)
        mode = "update" if world else "register"
        return de._estimate(counts, counts, world, mode, _fss())["needs"]["embed"]

    assert embed(None, system=1, created=50) == pytest.approx(4 * embed(None, system=20, created=1), abs=4)
    kept = embed("w", system=1, created=20)
    assert embed("w", system=50, created=20) == kept
    assert embed("w", system=1, created=None) == kept      # 行数を持たない旧索引は 20 行
    assert embed("w", system=50, created=1) == pytest.approx(4 * kept, abs=4)


def test_changed_setting_does_not_reuse_the_previous_estimate(tmp_path, monkeypatch):
    root = str(tmp_path)
    settings = {"embed_table_max_rows": 20}
    monkeypatch.setattr(de.store, "get_system_settings", lambda: dict(settings))
    monkeypatch.setattr(de, "_JOBS", {})
    job = de._Job(root=root, world_id=None, mode="register", state="ready", result={"status": "ok"},
                  finished=time.monotonic())
    de._JOBS[de._job_key(root, None)] = job
    assert de.latest(root, None) == {"status": "ok"}
    settings["embed_table_max_rows"] = 1
    assert de.latest(root, None) is None


# ---- 登録中の確認 ----

@pytest.fixture
def _registration(monkeypatch):
    seen = []
    monkeypatch.setattr(de.disk_estimate_dim, "registration_dim", lambda world: (DIM, True))
    monkeypatch.setattr(de, "initial_cache_linked", lambda: True)
    monkeypatch.setattr(initial_space, "_check_needs", lambda world, needs, *a, **k: seen.append(needs["embed"]))
    return seen


def _identity(path):
    st = path.stat()
    return [st.st_mtime_ns, st.st_ctime_ns, st.st_size]


@pytest.mark.parametrize("archived", [False, True])
def test_registration_check_follows_the_row_limit(tmp_path, monkeypatch, _registration, archived):
    root = tmp_path.resolve() / "docs"
    root.mkdir()
    path = _save(root / "a.xlsx", _table(400))
    for rows in (1, 20, 50):
        _use_rows(monkeypatch, rows)
        if archived:
            assert initial_space.check_expanded_registration("w", {"a.zip": [1, 1, 100]}, root)
        else:
            measured = initial_space.check_registration("w", {"a.xlsx": _identity(path)}, root)
            assert len(measured["a.xlsx"]) == 2
    one, default, most = _registration
    assert one == 401 * ROW_BYTES
    assert one > default > most > 0


def test_registration_vectors_are_not_below_the_coefficient(tmp_path):
    """変換後の見直しは係数の見積もりとの差だけを足す。事前の値がそれより小さいと、足した後も不足する。"""
    root = tmp_path.resolve()
    path = _save(root / "a.xlsx", _table(10))
    with zipfile.ZipFile(path, "a") as zf:
        zf.writestr("xl/extra.bin", os.urandom(de.MB))
    identity = _identity(path)
    measured = initial_space._measure_one(root, "a.xlsx", identity, time.monotonic() + 60)
    floor = 620 * identity[2] / de.MB + 4
    assert measured.vectors[49] == pytest.approx(floor * 0.25)
    assert measured.vectors[0] == pytest.approx(floor)
