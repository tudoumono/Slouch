"""先読みの計画の契約: 原本の大きさを続けて測り直さず、キャッシュ照合の前後と計画後の書き換えの確認は残す。"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

from sherpa.ingest import md_prefetch
from sherpa.ingest.derived import guards, plan

CONV = {".docx", ".pdf"}


def _source(tmp_path: Path, ext: str) -> Path:
    path = tmp_path / f"sample{ext}"
    if ext == ".pdf":
        path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    else:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("word/document.xml", "<document/>")
    return path


def _grow(path: Path) -> None:
    with path.open("ab") as f:
        f.write(b"\0" * 100)


def _check(path: Path, cache_hit=lambda rp, rel: None):
    return plan._plan_candidate(path, path.name, path.suffix, conv=CONV, cache_hit=cache_hit)


@pytest.fixture
def stat_calls(monkeypatch) -> list[str]:
    """`os.stat` の呼び出し先の名前を順に記録する（結果は本物のまま）。"""
    calls: list[str] = []
    real = os.stat

    def counting(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)):
            calls.append(os.path.basename(os.fspath(path)))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", counting)
    return calls


@pytest.mark.parametrize("ext, expected", [(".docx", 2), (".pdf", 3)])
def test_size_is_measured_once_before_and_once_after_the_cache_lookup(tmp_path, stat_calls, ext, expected):
    """照合の前後で 1 回ずつ測る（PDF はパスワードの確認が末尾の位置を知るためにもう 1 回）。"""
    path = _source(tmp_path, ext)
    source = md_prefetch.source_stat(path)
    stat_calls.clear()

    result = _check(path)

    assert stat_calls.count(path.name) == expected
    assert result == (True, (source, ("ok", None, None)), source[0])


def test_cache_hit_stops_after_the_first_measurement(tmp_path, stat_calls):
    path = _source(tmp_path, ".docx")
    stat_calls.clear()
    assert _check(path, lambda rp, rel: object()) == (False, None, None)
    assert stat_calls.count(path.name) == 1


@pytest.mark.parametrize("ext, cap", [(".docx", "_OFFICE_FILE_CAP_BYTES"), (".pdf", "_PDF_FILE_CAP_BYTES")])
def test_size_cap_boundary_stops_before_the_cache_lookup(tmp_path, monkeypatch, ext, cap):
    path = _source(tmp_path, ext)
    size = path.stat().st_size
    looked_up = []

    def cache_hit(_rp, rel):
        looked_up.append(rel)

    monkeypatch.setattr(guards, cap, size)
    assert _check(path, cache_hit)[0] is True
    monkeypatch.setattr(guards, cap, size - 1)
    assert _check(path, cache_hit) == (False, None, None)
    assert looked_up == [path.name]


def test_prefetch_limit_boundary_keeps_the_verdict(tmp_path, monkeypatch):
    path = _source(tmp_path, ".docx")
    source = md_prefetch.source_stat(path)
    memo = (source, ("ok", None, None))
    monkeypatch.setattr(plan, "_PREFETCH_MAX_FILE_BYTES", source[0])
    assert _check(path) == (True, memo, source[0])
    monkeypatch.setattr(plan, "_PREFETCH_MAX_FILE_BYTES", source[0] - 1)
    assert _check(path) == (False, memo, None)


def test_growth_during_the_cache_lookup_is_guarded(tmp_path, monkeypatch):
    """照合の間に上限を超えた原本は、照合前の大きさで通さない。"""
    path = _source(tmp_path, ".docx")
    monkeypatch.setattr(guards, "_OFFICE_FILE_CAP_BYTES", path.stat().st_size)

    ok, memo, size = _check(path, lambda rp, rel: _grow(rp))

    assert (ok, size) == (False, None)
    assert memo == (md_prefetch.source_stat(path), ("guard", "size_exceeded", None))


def test_growth_during_inspection_is_measured_again_after_the_plan(tmp_path, monkeypatch):
    """計画が測った後の書き換えは、控えた stat との食い違いで分かり、測り直しの判定が新しい大きさを見る。"""
    path = _source(tmp_path, ".docx")
    before = md_prefetch.source_stat(path)
    monkeypatch.setattr(guards, "_OFFICE_FILE_CAP_BYTES", before[0])
    real = guards._office_uncompressed_total_bytes

    def grow_then_measure(rp):
        total = real(rp)
        _grow(rp)
        return total

    monkeypatch.setattr(guards, "_office_uncompressed_total_bytes", grow_then_measure)
    _ok, memo, _size = _check(path)

    assert memo[0] == before != md_prefetch.source_stat(path)
    assert plan._precheck_target(path, ".docx", CONV) == ("guard", "size_exceeded", None)


def test_unmeasurable_source_is_left_to_the_main_loop(tmp_path):
    """大きさを測れない原本は控えを残さず、本体ループの判定に任せる。"""
    assert _check(tmp_path / "missing.docx") == (True, None, None)
