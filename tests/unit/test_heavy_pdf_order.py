"""重い PDF の後回しの契約: 同じ回の最後に必ず処理し、並びは毎回同じ。選んだ資料の再変換は渡された順のまま。"""
from __future__ import annotations

import shutil
from pathlib import Path

import openpyxl
import pytest

from sherpa import json_io
from sherpa.ingest import background
from sherpa.ingest.derived import build, plan
from tests.unit.test_pdf_bound import _pdf

LIGHT_FIRST = ["b.pdf", "c-heavy.xlsx", "e.pdf"]
HEAVY_LAST = ["a-heavy.pdf", "d-heavy.pdf"]


@pytest.fixture
def src(tmp_path, monkeypatch) -> Path:
    """a と d は同じ内容の重い PDF。上限は軽い PDF と同じ大きさにする（ちょうどは軽い扱い）。"""
    monkeypatch.setenv("SHERPA_MD_WORKERS", "1")
    root = tmp_path / "src"
    root.mkdir()
    shutil.copyfile(_pdf(root / "a-heavy.pdf", "Heavy body " * 400), root / "d-heavy.pdf")
    light = [_pdf(root / name, text) for name, text in (("b.pdf", "Second body"), ("e.pdf", "Fourth body"))]
    book = openpyxl.Workbook()
    book.active["A1"], book.active["A2"] = "項目", "表の本文"
    book.save(root / "c-heavy.xlsx")
    limit = max(p.stat().st_size for p in light)
    assert all((root / name).stat().st_size > limit for name in ("a-heavy.pdf", "c-heavy.xlsx"))
    monkeypatch.setattr(plan, "_PREFETCH_MAX_FILE_BYTES", limit)
    return root


def _build(src: Path, out: Path, **kw) -> tuple[list[str], dict]:
    done: list[str] = []
    rep = build._build_derived_into_staging(src, out, on_file=lambda _rp, rel: done.append(rel), **kw)
    return done, rep


@pytest.mark.parametrize("workers", ["1", pytest.param("2", marks=pytest.mark.slow)])
def test_heavy_pdfs_are_processed_last_in_the_same_run(src, tmp_path, monkeypatch, workers):
    """直列でも先読みでも、重い PDF は最後に全件処理する。同じ内容の後続は自分の名前で復元し、次の回も同じ並びになる。"""
    monkeypatch.setenv("SHERPA_MD_WORKERS", workers)
    out = tmp_path / "out" / "md"
    done, rep = _build(src, out)
    assert done == LIGHT_FIRST + HEAVY_LAST
    assert (rep["converted"], rep["failed"], rep["content_cache_restored"]) == (5, 0, 1)
    for rel in HEAVY_LAST:
        assert "Heavy body" in (tmp_path / "out" / "md.staging" / (rel + ".md")).read_text(encoding="utf-8")
    rag = json_io.read_text_maybe_gzip(tmp_path / "out" / "rag.staging" / "d-heavy.pdf.rag.md")
    assert "Heavy body" in rag and "a-heavy.pdf" not in rag

    again, rep = _build(src, out)
    assert again == done
    assert rep["conversion_metrics"]["cache_restored"] == 5


@pytest.mark.slow
def test_stop_before_heavy_pdfs_then_resume_completes_them(src, tmp_path, monkeypatch):
    """軽い資料の後で止めると重い PDF には進まず、次の回は軽い資料をキャッシュから戻して重い PDF まで終える。"""
    monkeypatch.setattr("sherpa.es_publish.MIN_FREE_BYTES", 0)
    out = tmp_path / "out" / "md"
    done: list[str] = []

    def on_file(_rp, rel):
        done.append(rel)
        if rel == LIGHT_FIRST[-1]:
            background.request_stop()

    background.bind_run(1)
    try:
        with pytest.raises(background.StopRequested):
            build._build_derived_into_staging(src, out, on_file=on_file)
        assert done == LIGHT_FIRST
        background.start_accepting()               # 停止要求を取り消す
        resumed, rep = _build(src, out)
    finally:
        background.start_accepting()
        background.unbind_run()
    assert resumed == LIGHT_FIRST + HEAVY_LAST
    assert (rep["converted"], rep["failed"]) == (5, 0)
    assert rep["conversion_metrics"]["cache_restored"] == len(LIGHT_FIRST) + 1    # 残りの 1 件は同じ内容の重い PDF


def test_selected_files_keep_the_given_order(src, tmp_path):
    names = ["d-heavy.pdf", "b.pdf"]
    done, _rep = _build(src, tmp_path / "out" / "md", only=[(src / n, n) for n in names])
    assert done == names


def test_only_pdfs_over_the_limit_move_and_unreadable_ones_stay(tmp_path):
    """上限ちょうど・大きさを測れない PDF・PDF 以外は元の位置に残る。拡張子の大文字小文字は問わない。"""
    limit = plan._PREFETCH_MAX_FILE_BYTES
    sizes = {"over.PDF": limit + 1, "equal.pdf": limit, "missing.pdf": None, "over.docx": limit + 1,
             "over2.pdf": limit + 2, "small.pdf": 1}
    for name, size in sizes.items():
        if size is not None:
            with (tmp_path / name).open("wb") as f:
                f.truncate(size)
    ordered = plan._defer_heavy_pdfs([(tmp_path / name, name) for name in sizes])
    assert [rel for _rp, rel in ordered] == [
        "equal.pdf", "missing.pdf", "over.docx", "small.pdf", "over.PDF", "over2.pdf"]
