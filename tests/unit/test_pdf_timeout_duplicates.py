"""同じ内容の PDF の時間切れの契約: 同じ回の後続は抽出せずに個別の失敗として知らせ、次の回では抽出し直す。

差し替えるのは PDF を抽出する子（別プロセスの境界）だけ。
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from sherpa.ingest import background, pdf_bound
from sherpa.ingest.derived import build, convert


def _pdf(path: Path, width: int) -> Path:
    """空白 1 ページの PDF。`width` を変えると内容が変わる。"""
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=width, height=300)
    with path.open("wb") as f:
        writer.write(f)
    return path


@pytest.fixture
def extracted(monkeypatch) -> list[str]:
    """抽出を頼まれた rel の記録。子はどの PDF でも時間切れになる。"""
    calls: list[str] = []

    class TimingOutChild:
        def __init__(self, cancelled=None):
            pass

        def extract(self, path, rel, assets_dir, **_kw):
            calls.append(rel)
            raise pdf_bound.PdfTimeout

        def quality(self, path):
            return "good", 1000.0

        def close(self):
            pass

    monkeypatch.setattr(pdf_bound, "PdfChild", TimingOutChild)
    monkeypatch.setattr(background, "in_run", lambda: True)
    monkeypatch.setattr("sherpa.es_publish.MIN_FREE_BYTES", 0)
    monkeypatch.setenv("SHERPA_MD_WORKERS", "1")
    return calls


@pytest.fixture
def src(tmp_path) -> Path:
    """a と b は同じ内容、c は別の内容。"""
    root = tmp_path / "src"
    root.mkdir()
    shutil.copyfile(_pdf(root / "a.pdf", 300), root / "b.pdf")
    _pdf(root / "c.pdf", 400)
    return root


@pytest.mark.parametrize("workers", ["1", "2"])
def test_duplicate_is_not_extracted_again_but_reported(extracted, src, tmp_path, monkeypatch, workers):
    """直列でも先読みでも、同じ内容の後続は抽出しない。知らせと失敗は資料ごとに出し、次の回では抽出し直す。"""
    monkeypatch.setenv("SHERPA_MD_WORKERS", workers)
    out = tmp_path / "out" / "md"
    for _ in range(2):
        extracted.clear()
        rep = build._build_derived_into_staging(src, out)
        assert sorted(extracted) == ["a.pdf", "c.pdf"]
        assert (rep["converted"], rep["failed"], rep["unhandled_failed"]) == (0, 3, 0)
        assert [(f["doc"], f["reason"]) for f in rep["conversion_failures"]] == [
            (rel, "pdf_extraction_timeout") for rel in ("a.pdf", "b.pdf", "c.pdf")]
        assert rep["published_notice_count"] == 3


def test_source_changed_during_extraction_is_not_matched(extracted, src, tmp_path, monkeypatch):
    """抽出中に先頭の原本が変わったら、どの内容が時間切れになったか確かめられないので後続も抽出する。"""
    timing_out = pdf_bound.PdfChild.extract

    def extract(self, path, rel, assets_dir, **kw):
        if rel == "a.pdf":
            with Path(path).open("ab") as f:
                f.write(b"\n% changed\n")
        return timing_out(self, path, rel, assets_dir, **kw)

    monkeypatch.setattr(pdf_bound.PdfChild, "extract", extract)
    build._build_derived_into_staging(src, tmp_path / "out" / "md")
    assert extracted == ["a.pdf", "b.pdf", "c.pdf"]


def test_selected_files_are_always_extracted(extracted, src, tmp_path):
    """選んだ資料の再変換では、同じ内容でも抽出を省かない。"""
    only = [(src / rel, rel) for rel in ("a.pdf", "b.pdf")]
    build._build_derived_into_staging(src, tmp_path / "out" / "md", only=only)
    assert extracted == ["a.pdf", "b.pdf"]


def test_convert_with_arms_propagates_exceptions():
    """アームの例外はそのまま呼び出し元へ届き、次のアームへ進まない。"""
    class Arm:
        def __init__(self, name, exc):
            self.name, self._exc = name, exc

        def accepts(self, path):
            return True

        def convert(self, path):
            raise self._exc

    with pytest.raises(pdf_bound.PdfTimeout):
        convert._convert_with_arms("a.pdf", [Arm("pdf_text", pdf_bound.PdfTimeout()), Arm("vision", AssertionError())])
