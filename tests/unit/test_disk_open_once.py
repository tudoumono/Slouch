"""容量の見積もりで、同じ原本への stat と ZIP を開く回数を減らしても、数えた結果と安全側の扱いが変わらないこと。"""
import os
import time
import zipfile
from collections import Counter

import docx
import pytest

from sherpa import disk_estimate as de
from sherpa.ingest import initial_space

_PARTS = {
    "xlsx": ("xl/worksheets/sheet1.xml",
             '<worksheet><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>架空</t></is></c></row></sheetData></worksheet>'),
    "pptx": ("ppt/slides/slide1.xml", "<p:sld><p:sp><a:p><a:t>架空</a:t></a:p></p:sp></p:sld>"),
}


def _office(path, images=2):
    """画像を `images` 枚含む、合成した Office 文書を書く。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    family = path.suffix[1:]
    if family == "docx":
        document = docx.Document()
        document.add_paragraph("架空の本文")
        document.save(path)
    else:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(*_PARTS[family])
    with zipfile.ZipFile(path, "a") as zf:
        for i in range(images):
            zf.writestr(f"extra/media/synthetic{i}.png", f"image-{i}")
    return path


def _entry(path):
    st = path.stat()
    return [st.st_mtime_ns, st.st_ctime_ns, st.st_size]


def _later():
    return time.monotonic() + 60


@pytest.fixture
def root(tmp_path):
    made = tmp_path.resolve() / "docs"
    made.mkdir()
    return made


@pytest.fixture
def ocr(monkeypatch):
    monkeypatch.setattr(de.ocr_routes, "ocr_enabled", lambda *a, **k: True)


@pytest.fixture
def zips(monkeypatch):
    """ZIP を開いた回数。"""
    opened, real = [], zipfile.ZipFile.__init__

    def init(self, file, *args, **kwargs):
        opened.append(file)
        real(self, file, *args, **kwargs)
    monkeypatch.setattr(zipfile.ZipFile, "__init__", init)
    return opened


def _during_measure(monkeypatch, action):
    """最初の計測の最中に、一度だけ `action` を行う。"""
    real, done = de.measure_ooxml, []

    def measure(*args, **kwargs):
        if not done:
            done.append(True)
            action()
        return real(*args, **kwargs)
    monkeypatch.setattr(de, "measure_ooxml", measure)
    return done


# ---- 登録・更新の見積もり ----

def test_unmeasured_files_are_stated_once(root, monkeypatch):
    for i in range(5):
        (root / f"f{i}.txt").write_text("x" * i)
    _office(root / "same.xlsx")
    manifest = {p.name: _entry(p) for p in root.iterdir()}
    size = sum(values[2] for values in manifest.values())
    calls = Counter()
    with monkeypatch.context() as patch:
        for name in ("lstat", "stat"):
            def counted(p, *args, _real=getattr(os, name), **kwargs):
                calls[str(p)] += 1
                return _real(p, *args, **kwargs)
            patch.setattr(os, name, counted)
        total, delta = de.count_sources(root, manifest=manifest)

    assert {calls[str(root / name)] for name in manifest} == {1}
    assert de._file_total(total) == 6 and sum(v[1] for v in total["families"].values()) == size
    assert de._file_total(delta) == 0 and delta["removed"] == 0


@pytest.mark.parametrize("family", ["docx", "xlsx", "pptx"])
def test_one_opened_zip_gives_the_same_result(root, zips, family):
    path = _office(root / f"a.{family}")
    estimate, images = de.measure_ooxml(path, family, deadline=_later()), de.count_ooxml_media(path)
    zips.clear()

    total, _ = de.count_sources(root)

    assert len(zips) == 1
    assert estimate is not None and images == 2
    assert total["measured"][family] == [1, path.stat().st_size, *estimate]
    assert total["ocr_media"] == images and "ocr_unknown" not in total


def test_timeout_keeps_the_image_count_and_broken_zip_is_unknown(root):
    path = _office(root / "a.xlsx")
    assert de.inspect_ooxml(path, "xlsx", deadline=time.monotonic() - 1) == (None, 2)
    path.write_bytes(b"broken")
    assert de.inspect_ooxml(path, "xlsx", deadline=_later()) == (None, None)


def test_files_changed_while_measuring_are_checked_again(root, tmp_path, monkeypatch):
    """計測の間に、同じフォルダの残りが更新・リンク化・削除されても、列挙時の古い stat を使わない。"""
    outside = tmp_path / "outside.txt"
    outside.write_text("secret" * 100)
    for name in ("0.txt", "b.txt", "c.txt", "d.txt"):
        (root / name).write_text("x")
    _office(root / "a.xlsx")

    def change():
        (root / "b.txt").write_text("changed")
        (root / "c.txt").unlink()
        (root / "c.txt").symlink_to(outside)
        (root / "d.txt").unlink()
    done = _during_measure(monkeypatch, change)

    total, _ = de.count_sources(root)

    assert done and total["families"]["document"] == [2, 1 + len("changed")]


def test_folder_swapped_while_measuring_does_not_leak(root, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    for folder in (root / "d", outside):
        folder.mkdir()
        for name in ("0.txt", "b.txt"):
            (folder / name).write_text("x")
    _office(root / "d" / "a.xlsx")

    def swap():
        (root / "d").rename(tmp_path / "moved")
        (root / "d").symlink_to(outside)
    done = _during_measure(monkeypatch, swap)

    total, _ = de.count_sources(root)

    assert done and total["families"]["document"] == [1, 1]


def test_replaced_source_is_not_read(root, tmp_path, zips):
    """列挙した後に替わった原本は、リンクでも通常のファイルでも中身を開かず、不明とする。"""
    path = _office(root / "a.xlsx")
    listed = os.lstat(path)
    assert None not in de._inspect_listed(path, "xlsx", listed, deadline=_later())
    zips.clear()
    path.rename(tmp_path / "moved.xlsx")
    path.symlink_to(tmp_path / "moved.xlsx")
    assert de._inspect_listed(path, "xlsx", listed, deadline=_later()) == (None, None)
    path.unlink()
    assert de._inspect_listed(path, "xlsx", listed, deadline=_later()) == (None, None)
    path.write_bytes(b"replaced")
    assert de._inspect_listed(path, "xlsx", listed, deadline=_later()) == (None, None)
    assert zips == []


# ---- 初回の取り込みの直前の判定 ----

def _inventory(root):
    manifest = {p.name: _entry(p) for p in sorted(root.iterdir())}
    return initial_space._with_media(initial_space._measure_xlsx(manifest, root), manifest, root)


def test_registration_opens_each_source_once(root, ocr, zips):
    for name in ("a.xlsx", "b.docx"):
        _office(root / name)
    zips.clear()

    found = _inventory(root)

    assert len(zips) == 2
    assert set(found) == {"a.xlsx"} and found.media == {"a.xlsx": 2, "b.docx": 2}


def test_registration_budgets_stay_separate(root, ocr, monkeypatch, caplog):
    for name in ("a.xlsx", "b.docx"):
        _office(root / name)
    with monkeypatch.context() as patch:
        patch.setattr(de, "_MEASURE_BUDGET_SEC", -1)
        found = _inventory(root)
        assert found == {} and found.media == {"a.xlsx": 2, "b.docx": 2}
    caplog.clear()
    with monkeypatch.context() as patch:
        patch.setattr(initial_space, "_MEDIA_BUDGET_SEC", -1)
        found = _inventory(root)
        assert set(found) == {"a.xlsx"} and found.media == {"a.xlsx": 2}
    assert "含められない資料=1" in caplog.text


def test_registration_keeps_changed_source_unknown(root, ocr, caplog):
    path = _office(root / "a.xlsx")
    manifest = {"a.xlsx": [*_entry(path)[:2], 1]}
    found = initial_space._with_media(initial_space._measure_xlsx(manifest, root), manifest, root)
    assert found == {} and found.media == {}
    assert "含められない資料=1" in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
def test_expanded_xlsx_is_opened_once(root, monkeypatch, zips, enabled):
    monkeypatch.setattr(de.ocr_routes, "ocr_enabled", lambda *a, **k: enabled)
    _office(root / "pack.zip" / "a.xlsx")
    zips.clear()

    counts = initial_space._expanded_counts({"pack.zip": [0, 0, 10]}, root)

    assert len(zips) == 1
    assert counts["measured"]["xlsx"][0] == 1
    assert counts.get("ocr_media", 0) == (2 if enabled else 0)
