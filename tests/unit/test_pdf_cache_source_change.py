"""変換の途中で入れ替わった PDF の結果を、元の内容と同じ別の PDF へ使い回さないことを確かめる。"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from sherpa.ingest import md_prefetch
from sherpa.ingest.derived import build_cache, convert, publish
from tests._replace_row import offline_row


def _pdf(path: Path, text: str) -> Path:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = writer._add_object(DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica")}))
    page = writer.add_blank_page(width=300, height=300)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    content = DecodedStreamObject()
    content.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET\n".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(content)
    with path.open("wb") as f:
        writer.write(f)
    return path


@pytest.mark.parametrize("moment", ["before_extract", "after_planned_hash"])
def test_replaced_pdf_result_is_not_shared_with_same_content_copy(tmp_path, monkeypatch, moment):
    """ハッシュを取った後に a.pdf が入れ替わっても、b.pdf（入れ替わる前の a.pdf の写し）は自分の本文になる。"""
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    source = _pdf(src / "a.pdf", "Original body")
    shutil.copyfile(source, src / "b.pdf")
    replacement = _pdf(tmp_path / "replacement.pdf", "Replaced body")

    def swap(path) -> None:
        if Path(path).name == "a.pdf" and replacement.exists():
            os.replace(replacement, source)

    if moment == "before_extract":                 # 鍵もハッシュも古い
        monkeypatch.setattr(md_prefetch, "worker_count", lambda: 1)
        convert_with_arms = convert._convert_with_arms

        def swap_then_convert(path, enabled):
            swap(path)
            return convert_with_arms(path, enabled)

        monkeypatch.setattr(convert, "_convert_with_arms", swap_then_convert)
    else:                                          # 鍵は新しく、先読みの計画で取ったハッシュだけが古い
        monkeypatch.setattr(md_prefetch, "worker_count", lambda: 2)
        any_hit = build_cache._conv_cache_any_hit

        def swap_then_lookup(run, rp, rel, *, retire_stale=False):
            if retire_stale:                       # 本体ループの照合だけ（計画の照合では入れ替えない）
                swap(rp)
            return any_hit(run, rp, rel, retire_stale=retire_stale)

        monkeypatch.setattr(build_cache, "_conv_cache_any_hit", swap_then_lookup)

    first = publish.build_derived(src, out / "md", row=offline_row("w"))

    assert not replacement.exists(), "入れ替わる状況を作れていない"
    assert (first["converted"], first["failed"]) == (2, 0)
    copied = (out / "md" / "b.pdf.md").read_text(encoding="utf-8")
    assert "Original body" in copied and "Replaced body" not in copied
    assert not (out / "_conv_cache" / "a.pdf.key.json").exists()
    assert (out / "_conv_cache" / "b.pdf.key.json").is_file()

    second = publish.build_derived(src, out / "md", row=offline_row("w"))

    assert (second["converted"], second["failed"]) == (2, 0)
    assert second["conversion_metrics"]["cache_restored"] == 1
    assert "Replaced body" in (out / "md" / "a.pdf.md").read_text(encoding="utf-8")
    assert "Original body" in (out / "md" / "b.pdf.md").read_text(encoding="utf-8")
