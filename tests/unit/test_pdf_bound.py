"""PDF 抽出の時間上限の契約: 固まった子を孫ごと止めて回収し、後続の PDF は続き、時間切れをキャッシュに残さない。

子は本物の spawn で起こす。固まるのは原本を開くところ（子だけが読む `sitecustomize` の audit hook）で、製品のコードは差し替えない。
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import pytest

from sherpa.ingest import background, md_prefetch, pdf_bound
from sherpa.ingest.derived import plan, publish
from tests._replace_row import offline_row

pytestmark = pytest.mark.slow

STALL_NAME = "a-stall.pdf"
STALL_SEC = 60        # 上限が効かない実装でも試験が終わるように、固まる時間は有限にする
SHORT_SEC = 1.0
SHARED_SEC = 5.0      # 固まる PDF と正常な PDF が同じ期限を使う試験用（子の初回 import の分の余裕）

_SITECUSTOMIZE = f'''
import os, sys

_dir = os.environ["TEST_PDF_STALL_DIR"]


def _hook(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    if os.path.basename(os.fsdecode(args[0])) != {STALL_NAME!r} or not os.path.exists(os.path.join(_dir, "on")):
        return
    import subprocess, time
    grandchild = subprocess.Popen(["sleep", "{STALL_SEC}"])
    marker = os.path.join(_dir, str(os.getpid()))
    with open(marker + ".tmp", "w") as f:
        f.write(f"{{os.getpid()}} {{grandchild.pid}}")
    os.replace(marker + ".tmp", marker + ".stalled")
    time.sleep({STALL_SEC})


sys.addaudithook(_hook)
'''


class Stall:
    """子が `STALL_NAME` を開くと固まる状態の入り切りと、固まった子の記録。"""

    def __init__(self, root: Path):
        self.root = root
        (root / "on").touch()

    def off(self) -> None:
        (self.root / "on").unlink()

    def pids(self) -> list[tuple[int, int]]:
        """固まった回数ぶんの (子の pid, 孫の pid)。"""
        return [tuple(map(int, p.read_text().split())) for p in sorted(self.root.glob("*.stalled"))]

    def wait_started(self) -> None:
        assert _until(lambda: bool(self.pids()), 30), "子が固まる状況を作れていない"


@pytest.fixture
def stall(tmp_path, monkeypatch) -> Stall:
    site, root = tmp_path / "site", tmp_path / "stall"
    site.mkdir()
    root.mkdir()
    (site / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site), *([inherited] if inherited else [])]))
    monkeypatch.setenv("TEST_PDF_STALL_DIR", str(root))
    return Stall(root)


def _until(ok, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not ok():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _ps_state(pid: int) -> str:
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout.strip()


def _assert_reaped(child: int, grandchild: int) -> None:
    """子は終了まで回収済み（ゾンビも不可）、孫は止まっている（孫の回収は init の仕事なのでゾンビは許す）。"""
    assert _until(lambda: _ps_state(child) == "", 5), "子が残っている"
    assert _until(lambda: _ps_state(grandchild)[:1] in ("", "Z"), 5), "子が起こしたプロセスが残っている"


def _pdf(path: Path, text: str) -> Path:
    """本文 1 行の PDF。内容一致でまとめられないよう、`text` は資料ごとに変える。"""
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


def _job(path: Path) -> md_prefetch.Job:
    return md_prefetch.Job(path.name, str(path), "pdf_text", ".pdf")


def test_stalled_child_is_killed_and_next_pdf_succeeds(stall, tmp_path, monkeypatch):
    """期限で `PdfTimeout` になり、子と孫が残らず、同じ `PdfChild` で次の PDF を抽出できる。作業フォルダと素材は残らない。"""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(work))
    stalled, good = _pdf(tmp_path / STALL_NAME, "Stalled body"), _pdf(tmp_path / "b.pdf", "Healthy body")
    stalled_assets = tmp_path / "rag" / (STALL_NAME + ".assets")

    with contextlib.closing(pdf_bound.PdfChild()) as child:
        monkeypatch.setattr(pdf_bound, "PDF_TIMEOUT_SEC", SHORT_SEC)
        started = time.monotonic()
        with pytest.raises(pdf_bound.PdfTimeout):
            child.extract(stalled, STALL_NAME, stalled_assets, render=True)
        assert time.monotonic() - started < STALL_SEC / 2
        [pids] = stall.pids()
        _assert_reaped(*pids)
        assert not stalled_assets.exists()

        monkeypatch.setattr(pdf_bound, "PDF_TIMEOUT_SEC", STALL_SEC)
        got = child.extract(good, "b.pdf", tmp_path / "rag" / "b.pdf.assets", render=True)
        assert not got.timed_out
        assert "Healthy body" in got.result.md
    assert list(work.iterdir()) == []


def test_pool_reports_timeout_without_blocking_other_pdfs(stall, tmp_path, monkeypatch):
    """先読み用のプールは時間切れを結果で返し、同時に渡した PDF と、その後に渡した PDF は成功する。"""
    monkeypatch.setattr(pdf_bound, "PDF_TIMEOUT_SEC", SHARED_SEC)
    stalled = _pdf(tmp_path / STALL_NAME, "Stalled body")
    parallel, later = _pdf(tmp_path / "b.pdf", "Parallel body"), _pdf(tmp_path / "c.pdf", "Later body")

    with contextlib.closing(pdf_bound.PdfChildPool()) as pool, ThreadPoolExecutor(2) as threads:
        timed_out, ok = threads.map(pool.run, [_job(stalled), _job(parallel)])
        assert timed_out.timed_out
        assert not ok.timed_out and "Parallel body" in ok.result.md
        after = pool.run(_job(later))
        assert not after.timed_out and "Later body" in after.result.md
    [pids] = stall.pids()
    _assert_reaped(*pids)


def test_cancel_releases_the_waiting_thread(stall, tmp_path):
    """期限の前でも、取り消しと終了で固まった子が止まり、待っていたスレッドが戻る（戻り方の形は問わない）。"""
    stalled = _pdf(tmp_path / STALL_NAME, "Stalled body")
    with ThreadPoolExecutor(1) as threads:
        with contextlib.closing(pdf_bound.PdfChildPool()) as pool:
            waiting = threads.submit(pool.run, _job(stalled))
            stall.wait_started()
            pool.cancel()
        assert wait([waiting], timeout=STALL_SEC / 4).done
    [pids] = stall.pids()
    _assert_reaped(*pids)


@pytest.mark.parametrize("route", ["prefetch", "serial"])
def test_timeout_is_published_once_and_not_cached(stall, tmp_path, monkeypatch, route):
    """時間切れは資料単位の失敗として公開され、他の PDF は変換される。原本が同じでも、次の更新では変換し直して成功する。"""
    monkeypatch.setattr(pdf_bound, "PDF_TIMEOUT_SEC", SHARED_SEC)
    monkeypatch.setenv("SHERPA_MD_WORKERS", "2")
    if route == "serial":                      # 大きい PDF と同じ扱い（先読みに出さず、取り込みワーカーの本体ループで処理する）
        monkeypatch.setattr(plan, "_PREFETCH_MAX_FILE_BYTES", 0)
        monkeypatch.setattr(background, "in_run", lambda: True)
        monkeypatch.setattr("sherpa.es_publish.MIN_FREE_BYTES", 0)
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _pdf(src / STALL_NAME, "Stalled body")
    _pdf(src / "b.pdf", "Second body")
    _pdf(src / "c.pdf", "Third body")

    first = publish.build_derived(src, out / "md", row=offline_row("w"))
    [pids] = stall.pids()                      # 1 回だけ＝時間切れをやり直していない
    _assert_reaped(*pids)
    assert (first["converted"], first["failed"], first["unhandled_failed"]) == (2, 1, 0)
    assert [(f["doc"], f["reason"]) for f in first["conversion_failures"]] == [(STALL_NAME, "pdf_extraction_timeout")]
    notice = (out / "md" / (STALL_NAME + ".md")).read_text(encoding="utf-8")
    assert "Stalled body" not in notice
    assert "Third body" in (out / "md" / "c.pdf.md").read_text(encoding="utf-8")
    assert list(out.rglob(STALL_NAME + ".assets")) == []

    stall.off()
    second = publish.build_derived(src, out / "md", row=offline_row("w"))
    assert (second["converted"], second["failed"]) == (3, 0)
    assert "Stalled body" in (out / "md" / (STALL_NAME + ".md")).read_text(encoding="utf-8")
