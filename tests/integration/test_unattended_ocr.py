"""画像だけの資料を登録してから、OCR・公開・検索への後追いが人手なしで終わることを実 PG・ES・Neo4j で確かめる。

文字の読み取りは 2 通りに分ける。
- `SubstituteEngine`: 画像の背景色から決まった語を返す軽量の代替。つなぎ目の検収であり、認識の精度は確かめない。
- 実 PaddleOCR: `SYNTH_OCR_MODELS` があるときだけ、推論を既存の Docker イメージで行う。指定した後の失敗は skip にしない。
検索への反映は、取り込みワーカーが呼ぶ `ocr_followup.run_pass` だけで進め、進み具合は `summary` で見る。
埋め込みの送信先は、この試験が立てる 127.0.0.1 のサーバーだけ。
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest
from _ingest_queue import drain_ingest_queue
from _paddle_container import MODELS_ENV, container_engine
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from sherpa import api, scope_sel, store, worlds
from sherpa.es import base, missing_vectors, search
from sherpa.ingest import ocr_chunks, ocr_engine, ocr_followup, ocr_runtime, ocr_text, ocr_worker
from sherpa.publication import binding, state, updates
from sherpa.store import ocr_documents

pytestmark = pytest.mark.slow

WORKER = "test-unattended-ocr"
MODEL = "sample"
ROUND_LIMIT = 50
REST_SEC = 0.05         # 製品では 10〜300 秒ある巡回の休止を、試験ではここまで縮める
FOLLOW_UP_LIMIT = 600   # 後追いの上限の秒数。複合試験の別プロセスの上限（900 秒）より先に、理由を出して落とす
IMAGE_SIZE = (900, 240)
# 画像の中だけにある語 → 背景色。代替エンジンは JPEG やページの描画を経ても残る背景色で語を見分ける
COLOURS = {
    "ZEBRASCAN": (255, 200, 200), "ZEBRAPAGE": (200, 255, 200), "ZEBRAMIX": (200, 200, 255),
    "ZEBRASHEET": (255, 255, 180), "ZEBRADOC": (180, 255, 255), "ZEBRANEW": (255, 180, 255),
    "ZEBRASECRET": (220, 220, 160),
}
COLOUR_TOLERANCE = 10
SCAN, MIXED = "scan/scan.pdf", "mixed/mixed.pdf"
BOOK, MEMO, SECRET = "office/book.xlsx", "office/memo.docx", "office/credentials.xlsx"
# (画像の中の語, 原本, PDF のページ)
SCAN_PLACE, PAGE_PLACE = ("ZEBRASCAN", SCAN, 1), ("ZEBRAPAGE", SCAN, 2)
SHEET_PLACE = ("ZEBRASHEET", BOOK, None)
OTHER_PLACES = [("ZEBRAMIX", MIXED, 2), ("ZEBRADOC", MEMO, None)]


def plain(text):
    """強調の印・空白・大文字小文字の違いを除く（実エンジンは語の途中に空白を入れることがある）。"""
    return re.sub(r"</?em>|\s", "", text).upper()


# ---- 合成した原本 ----

def picture(word):
    image = Image.new("RGB", IMAGE_SIZE, COLOURS[word])
    ImageDraw.Draw(image).text((60, 80), word, fill="black", font=ImageFont.load_default(size=72))
    return image


def png(word):
    buffer = io.BytesIO()
    picture(word).save(buffer, "PNG")
    return buffer.getvalue()


def _pdf_stream(data, entries=b""):
    return b"<< " + entries + b" /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"


def _pdf_page(number, page):
    """`number` 番から始まる、1 ページ分のオブジェクトの列。`page` は文字の層にする str か、全面に貼る Image。"""
    width, height = IMAGE_SIZE
    if isinstance(page, str):
        content = b"BT /F1 24 Tf 60 120 Td (" + page.encode("ascii") + b") Tj ET"
        resources, extra = b"/Font << /F1 3 0 R >>", []
    else:
        buffer = io.BytesIO()
        page.save(buffer, "JPEG", quality=95)
        content = b"q %d 0 0 %d 0 0 cm /Im0 Do Q" % (width, height)
        resources = b"/XObject << /Im0 %d 0 R >>" % (number + 2)
        extra = [_pdf_stream(buffer.getvalue(), (
            b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
            b"/BitsPerComponent 8 /Filter /DCTDecode") % page.size)]
    header = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << %s >> /Contents %d 0 R >>" % (
        width, height, resources, number + 1)
    return [header, _pdf_stream(content), *extra]


def write_pdf(path, pages):
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for page in pages:
        kids.append(len(objects) + 1)
        objects += _pdf_page(kids[-1], page)
    objects[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (
        len(kids), b" ".join(b"%d 0 R" % kid for kid in kids))
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    size = len(objects) + 1
    path.write_bytes(out + b"xref\n0 %d\n0000000000 65535 f \n" % size + table
                     + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, len(out)))


def write_xlsx(path, word, anchors):
    """本文のセルと、同じ画像を `anchors` の各位置に貼ったブックを書く。"""
    import openpyxl
    from openpyxl.drawing.image import Image as SheetImage

    book = openpyxl.Workbook()
    book.active.append(["品名", "数量"])
    book.active.append(["送風機", 3])
    for anchor in anchors:
        book.active.add_image(SheetImage(io.BytesIO(png(word))), anchor)
    book.save(path)
    book.close()


def write_docx(path, word):
    """1 段落の本文と、画像 1 枚の docx を書く。"""
    package = "http://schemas.openxmlformats.org/package/2006"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    drawing = "http://schemas.openxmlformats.org/drawingml/2006"
    main = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
    extent = 'cx="{}" cy="{}"'.format(*(side * 6350 for side in IMAGE_SIZE))
    parts = {
        "[Content_Types].xml":
            f'<Types xmlns="{package}/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            f'<Override PartName="/word/document.xml" ContentType="{main}"/></Types>',
        "_rels/.rels":
            f'<Relationships xmlns="{package}/relationships">'
            f'<Relationship Id="rId1" Type="{office}/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/_rels/document.xml.rels":
            f'<Relationships xmlns="{package}/relationships">'
            f'<Relationship Id="rId1" Type="{office}/image" Target="media/image1.png"/></Relationships>',
        "word/document.xml":
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            f'xmlns:r="{office}" xmlns:a="{drawing}/main" xmlns:pic="{drawing}/picture" '
            f'xmlns:wp="{drawing}/wordprocessingDrawing"><w:body>'
            "<w:p><w:r><w:t>点検の記録を次の写真に示す。</w:t></w:r></w:p>"
            f'<w:p><w:r><w:drawing><wp:inline><wp:extent {extent}/><wp:docPr id="1" name="photo"/>'
            f'<a:graphic><a:graphicData uri="{drawing}/picture"><pic:pic>'
            '<pic:nvPicPr><pic:cNvPr id="1" name="photo"/><pic:cNvPicPr/></pic:nvPicPr>'
            '<pic:blipFill><a:blip r:embed="rId1"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext {extent}/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p></w:body></w:document>",
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, xml in parts.items():
            archive.writestr(name, '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + xml)
        archive.writestr("word/media/image1.png", png(word))


def write_sources(root):
    for folder in ("scan", "mixed", "office"):
        (root / folder).mkdir(parents=True)
    write_pdf(root / SCAN, [picture("ZEBRASCAN"), picture("ZEBRAPAGE")])
    write_pdf(root / MIXED, ["Printed text layer", picture("ZEBRAMIX")])
    write_xlsx(root / BOOK, "ZEBRASHEET", ["D2", "D30"])      # 同じ画像を 2 か所に貼る
    write_xlsx(root / SECRET, "ZEBRASECRET", ["D2"])          # 秘匿名の資料は OCR にかけない
    write_docx(root / MEMO, "ZEBRADOC")


def fingerprints(root):
    return {path.relative_to(root).as_posix(): (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


# ---- 代替エンジンとループバックの埋め込み ----

class SubstituteEngine:
    """背景色から語を返す代替。仕事を受け取れるよう、エンジンの素性だけは製品の設定と同じ値を名乗る。"""

    engine_profile_hash = ocr_engine.profile_hash()
    model_revision = "test-substitute-not-paddle"

    def predict(self, image_bytes, *, media_type):
        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        _, background = max(image.getcolors(maxcolors=width * height))
        word, = [word for word, colour in COLOURS.items()
                 if all(abs(a - b) <= COLOUR_TOLERANCE for a, b in zip(background, colour, strict=True))]
        return ocr_engine.OCRPrediction([
            ocr_engine.EngineLine(text=word, confidence=0.95, bbox=[0, 0, width, height], line_id="0")])


def vector(text):
    """語ごとに向きの違うベクトル。画像の語を含まない文は全部同じ向きになる。"""
    return [1.0 if word in plain(text) else 0.1 for word in COLOURS]


@dataclass
class Embedder:
    url: str
    texts: list = field(default_factory=list)

    def sent_words(self):
        return {word for word in COLOURS for text in self.texts if word in plain(text)}


@contextmanager
def loopback_embedder():
    """Infinity と同じ形で答える 127.0.0.1 のサーバー。受け取った文を全部残す。"""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/embeddings" or body["model"] != MODEL:
                self.send_error(404)
                return
            embedder.texts.extend(body["input"])
            rows = [{"index": i, "embedding": vector(text)} for i, text in enumerate(body["input"])]
            payload = json.dumps({"model": MODEL, "data": rows}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    embedder = Embedder(f"http://127.0.0.1:{server.server_port}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield embedder
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---- 登録・OCR・後追い ----

@dataclass
class Site:
    world: str
    root: Path
    client: TestClient
    system: dict
    embedder: Embedder

    def ingest(self, path, payload=None):
        """受付からワーカーまで通常の経路で 1 回取り込む。"""
        response = self.client.post(path, json=payload)
        assert response.status_code in (200, 202), response.text
        assert drain_ingest_queue() == 1
        record = next(r for r in store.list_ingest_runs(self.world) if r["id"] == response.json()["run_id"])
        assert record["status"].startswith("auto_published"), record.get("extraction_snapshot", {}).get("flags")

    def refresh(self):
        self.ingest(f"/worlds/{self.world}/refresh")

    @contextmanager
    def published(self):
        with binding.bind(self.world, state.read(self.world)["live"]):
            yield


@pytest.fixture
def site(auth_disabled, monkeypatch, tmp_path):
    world = "test_ocr_" + uuid4().hex[:12]
    root = tmp_path / "docs"
    write_sources(root)
    for name in ("SHERPA_DISABLE_EMBED", "SHERPA_OCR_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setenv("SHERPA_OBSERVATION_DIR", str(tmp_path / "observations"))
    with loopback_embedder() as embedder:
        system = {"ocr_enabled": True,
                  "ai_registry": {embedder.url: {"name": "検索用", "kind": "infinity",
                                                 "models": [{"name": MODEL, "embed": True, "rerank": False}]}},
                  "ai_assignments": {"embed": {"connection": embedder.url, "model": MODEL}}}
        for getter in ("get_system_settings", "_read_system_settings_fresh"):
            monkeypatch.setattr(store, getter, lambda **kw: dict(system))
        built = Site(world, root, TestClient(api.app), system, embedder)
        try:
            built.ingest("/worlds", {"path": str(root), "world_id": world})
            yield built
        finally:
            if store.get_world(world):
                worlds.delete(world)
            state.clear(world, unregistered=True)


def run_ocr(engine):
    """製品のワーカーと同じ順（仕事 → 無ければ展開）で、仕事も展開も無くなるまで進める。終えた仕事の数を返す。"""
    current, job_is_current, load_ir, source, assets, generation_root, publish = ocr_runtime._runtime_callbacks()
    done = 0
    for _ in range(ROUND_LIMIT):
        with updates.ocr_live() as available:
            assert available
            result = ocr_worker.run_once(
                WORKER, engine=engine, job_is_current=job_is_current, load_ir=load_ir, resolve_source=source,
                resolve_asset_root=assets, publish_document=publish)
            if result.status != "idle":
                assert result.status == "succeeded", (result.status, result.error_code)
                done += 1
                continue
            expanded = ocr_worker.run_refresh_once(
                WORKER, engine_profile_hash=engine.engine_profile_hash, canonical_is_current=current,
                resolve_generation_root=generation_root, publish_document=publish, tidy=True)
        if expanded.status == "idle":
            return done
        assert expanded.status == "refresh_completed", (expanded.status, expanded.error_code)
    pytest.fail("OCR の仕事が終わりません")


def wait_for_turn(world):
    """巡回の休止が明けるまで待つ。短くするのは休止の残りだけで、返る間隔や文書ごとの再試行の時刻は製品のまま。"""
    resting = ocr_followup._rounds.resting
    if world not in resting:
        return
    resting[world] = min(resting[world], time.monotonic() + REST_SEC)
    while (left := resting[world] - time.monotonic()) > 0:
        time.sleep(left)


def follow_up(world):
    """取り込みワーカーと同じ入口で、続きが無くなるまで検索へ反映する。(最後に返った間隔, 始めた文書の数) を返す。"""
    # ほかの資料フォルダがあると、返る間隔がこの資料フォルダのものとは限らない
    assert [row["world_id"] for row in store.list_worlds_db()] == [world], "試験用 DB にほかの資料フォルダが残っています"
    started = []
    deadline = time.monotonic() + FOLLOW_UP_LIMIT
    for _ in range(ROUND_LIMIT):
        # 休止中に呼ぶと、何も見ないまま休止の残りが返り、終わりと見分けられない
        wait_for_turn(world)
        before = len(started)
        wait = ocr_followup.run_pass(should_stop=lambda: False, on_start=started.append)
        assert set(started) <= {world}
        if wait != ocr_followup.NEXT_SEC:
            return wait, len(started)
        # この試験の文書数では、続きがあると返る回は必ず 1 件以上を始めている
        assert len(started) > before, f"続きがあるのに後追いが進みません: {ocr_followup.summary(world)}"
        if time.monotonic() >= deadline:
            break
    pytest.fail(f"OCR の後追いが終わりません: started={len(started)} {ocr_followup.summary(world)}")


def settle(site, engine, places):
    """OCR と後追いを最後まで進め、`places` の原本が全部反映済みになったことを確かめる。(終えた仕事, 始めた文書) の数を返す。"""
    done = run_ocr(engine)
    wait, started = follow_up(site.world)
    progress = ocr_followup.summary(site.world)
    assert wait == ocr_followup.IDLE_SEC, progress
    # 保留・復旧待ちも見落とさないよう、失敗の数ではなく反映済みの数で確かめる
    assert progress["done"] == len({rel for _, rel, _ in places}), progress
    assert (progress["pending"], progress["failed"]) == (0, 0), progress
    return done, started


# ---- 検索・出典の確かめ ----

def indexed(world, word):
    """索引の中で `word` を含む断片の `_source`。"""
    base._req("POST", f"/{base._index(world)}/_refresh")
    hits = base._req("POST", f"/{base._index(world)}/_search", {"size": 500, "track_total_hits": True})["hits"]
    assert hits["total"]["value"] == len(hits["hits"])
    rows = [hit["_source"] for hit in hits["hits"]]
    return [row for row in rows if word in plain(row["text"])]


def text_path(world, rel):
    return ocr_text.document_path(ocr_text.tree_dir(worlds.observation_dir(world)), rel)


def check_found(site, word, rel, page):
    """語が 1 つの断片だけに入り、範囲を守って語句でも意味でも引け、断片から原本のページと公開の版へ戻れる。"""
    folder = rel.split("/")[0]
    with site.published():
        chunk, = [c for c in ocr_chunks.build_chunks(site.world, rel) if word in plain(c["text"])]
        assert chunk["page"] == page
        assert page is not None or chunk["image"]
        assert chunk["publication_hash"] == ocr_documents.publication_state(site.world, rel)["published_hash"]
        row, = indexed(site.world, word)
        assert (row["doc_id"], row["chunk_id"], row["extraction_method"]) == (rel, chunk["chunk_id"], "ocr_text")
        assert row["locator"] == {
            key: chunk[key] for key in ("page", "image", "publication_hash") if chunk[key] is not None}
        for scope in (scope_sel.ALL, [folder]):
            for find in (search.search, search.search_knn_only):
                hits, reason = find(site.world, word, scope_paths=scope)
                assert reason is None and hits
                assert (hits[0]["doc_id"], hits[0]["chunk_id"]) == (rel, chunk["chunk_id"])
                assert word in plain(hits[0]["text"])
        other = "mixed" if folder == "scan" else "scan"
        hits, reason = search.search(site.world, word, scope_paths=[other])
        assert reason is None and all(hit["doc_id"].startswith(other + "/") for hit in hits)


def check_absent(site, word):
    with site.published():
        assert indexed(site.world, word) == []
        hits, reason = search.search(site.world, word, scope_paths=scope_sel.ALL)
        assert reason is None and all(word not in plain(hit["text"]) for hit in hits)


def check_all_found(site, places):
    for place in places:
        check_found(site, *place)
    with site.published():
        assert missing_vectors.count_missing_vectors(site.world) == 0


# ---- 代替エンジンでの検収 ----

def test_registered_images_become_searchable_once_with_their_source(site, caplog):
    originals = fingerprints(site.root)
    places = [SCAN_PLACE, PAGE_PLACE, SHEET_PLACE, *OTHER_PLACES]
    check_absent(site, "ZEBRASCAN")                      # 登録だけでは画像の中の語は出ない
    site.embedder.texts.clear()                          # 上の検索の質問を、後追いの送信に数えない
    logger = logging.getLogger("sherpa")
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.DEBUG, logger="sherpa"):
            done, started = settle(site, SubstituteEngine(), places)
    finally:
        logger.removeHandler(caplog.handler)

    assert done >= len(places)
    assert started == len({rel for _, rel, _ in places})      # 1 つの文書を 1 回で反映し終える
    assert all(word not in plain(caplog.text) for word in COLOURS)
    assert site.embedder.sent_words() == {word for word, _, _ in places}      # 秘匿名の資料の語は送らない
    check_absent(site, "ZEBRASECRET")
    assert not text_path(site.world, SECRET).exists()
    check_all_found(site, places)
    assert fingerprints(site.root) == originals

    site.embedder.texts.clear()
    # もう一度回しても、読み直し・送り直し・重複は無い
    assert settle(site, SubstituteEngine(), places) == (0, 0)
    assert site.embedder.sent_words() == set()
    check_all_found(site, places)


def test_changed_and_deleted_sources_replace_and_remove_ocr_text(site):
    places = [SCAN_PLACE, PAGE_PLACE, SHEET_PLACE, *OTHER_PLACES]
    settle(site, SubstituteEngine(), places)
    check_all_found(site, places)

    write_pdf(site.root / SCAN, [picture("ZEBRANEW"), picture("ZEBRAPAGE")])
    site.refresh()
    check_absent(site, "ZEBRASCAN")                      # 読み直す前でも、前の中身の語は出さない
    assert not text_path(site.world, SCAN).exists()
    kept = [("ZEBRANEW", SCAN, 1), PAGE_PLACE, *OTHER_PLACES]
    settle(site, SubstituteEngine(), [*kept, SHEET_PLACE])
    check_absent(site, "ZEBRASCAN")
    check_all_found(site, [*kept, SHEET_PLACE])

    (site.root / BOOK).unlink()
    site.refresh()
    check_absent(site, "ZEBRASHEET")
    settle(site, SubstituteEngine(), kept)
    check_absent(site, "ZEBRASHEET")
    assert ocr_documents.publication_state(site.world, BOOK) is None
    assert not text_path(site.world, BOOK).exists()
    check_all_found(site, kept)


def test_revoked_embedding_destination_receives_no_ocr_text(site):
    """OCR の後追いの前に送信先の登録を外したら、読んだ文字を送らず、完了とも報告しない。"""
    assert run_ocr(SubstituteEngine()) > 0
    site.embedder.texts.clear()
    site.system["ai_registry"] = {}

    assert follow_up(site.world) == (ocr_followup.BLOCKED_SEC, 0)

    progress = ocr_followup.summary(site.world)
    assert (progress["done"], progress["reason"]) == (0, "embedding_not_allowed"), progress
    assert site.embedder.texts == []
    with site.published():
        assert indexed(site.world, "ZEBRASCAN") == []    # 語句だけの反映へも落とさない
    assert text_path(site.world, SCAN).is_file()         # 公開した読み取りの結果は残る


# ---- 実 PaddleOCR での検収 ----

@pytest.fixture
def paddle():
    # skip は指定が無いときだけ。モデル・イメージの不備や推論の失敗は、そのまま試験の失敗にする
    if not os.environ.get(MODELS_ENV, "").strip():
        pytest.skip(f"実 PaddleOCR の検収は未実施です（{MODELS_ENV} が未指定）")
    with container_engine() as engine:
        yield engine


def test_real_paddle_reads_registered_images(paddle, site):   # paddle を先に置き、未指定なら登録の前に skip する
    originals = fingerprints(site.root)
    places = [SCAN_PLACE, PAGE_PLACE, SHEET_PLACE, *OTHER_PLACES]
    done, _ = settle(site, paddle, places)
    assert done >= len(places)
    check_all_found(site, places)
    assert fingerprints(site.root) == originals
