import io
import math
import socket
import time
import zipfile

import psycopg
import pytest

from sherpa import disk_estimate
from sherpa.ingest import text_kind

PAGE = 4096
META_RATIO = 0.02
COMMON_FILE_BYTES = 512
DEEP = 6
DEPTH_GAP = PAGE * 3 * DEEP
SOURCE_EXT = min(text_kind.CODE_EXT)
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_RELS = "http://schemas.openxmlformats.org/package/2006/relationships"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """データベースと外部への通信を禁止し、OCR を無効に固定する。"""
    calls = []

    def block(name):
        def blocked(*_args, **_kwargs):
            calls.append(name)
            raise RuntimeError(f"テスト中の通信は禁止されています: {name}")
        return blocked

    monkeypatch.setattr(psycopg, "connect", block("psycopg.connect"))
    monkeypatch.setattr(psycopg.Connection, "connect", block("Connection.connect"))
    monkeypatch.setattr(socket.socket, "connect", block("socket.connect"))
    for name in ("get_world", "get_system_settings"):
        monkeypatch.setattr(disk_estimate.store, name, block(name))
    monkeypatch.setattr(disk_estimate.ocr_routes, "ocr_enabled", lambda: False)
    yield
    # 呼び出し先が例外を握りつぶしても、通信しようとした事実を見逃さない。
    assert calls == [], "見積もりの途中で通信を試みています"


def _rel(depth, name):
    """親フォルダを指定した数だけ重ねた相対パスを作る。"""
    return "/".join([f"階層{i}" for i in range(depth)] + [name])


def _needs(depth, name, size, *, linked=True):
    """1 ファイルだけの明細から、置き場ごとの必要量を求める。"""
    return disk_estimate.manifest_needs({_rel(depth, name): [1, 1, size]}, 0, linked=linked, initial=True)


def _converted(family, size):
    """変換で作られる派生物の大きさ。リンクできないときは、この分がもう 1 組要る。"""
    coef = disk_estimate.COEFS[family]
    return coef.derived_ratio * size + coef.derived_file


def _expected(family, size, depth, *, linked=True):
    """仕様の式から求めた、派生物の置き場の必要量。"""
    converted = _converted(family, size)
    raw = converted + disk_estimate.COEFS[family].cache_ratio * size + COMMON_FILE_BYTES
    meta = raw * META_RATIO
    if converted:
        meta = max(meta, PAGE * (4 + depth * 3))
    return pytest.approx(math.ceil(raw + meta + (0 if linked else converted)), abs=1)


def _others(needs):
    """派生物以外の置き場。階層やリンクの違いで変わってはいけない。"""
    return {place: value for place, value in needs.items() if place != "derived"}


def _docx_bytes():
    """実データを使わず、段落だけの小さな docx をメモリ上で組み立てる。"""
    body = "".join(f"<w:p><w:r><w:t>合成した段落 {i}</w:t></w:r></w:p>" for i in range(20))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="{_RELS}"/>')
        zf.writestr("word/document.xml",
                    f'<w:document xmlns:w="{_W}"><w:body>{body}<w:sectPr/></w:body></w:document>')
    return buf.getvalue()


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("depth", [0, DEEP])
@pytest.mark.parametrize("size", [10_000, 1_500_000, 100_000_000])
def test_docx_uses_larger_of_ratio_and_floor(size, depth, linked):
    """小さい原本は階層の下限、中くらいは深さ 6 だけ下限、大きい原本は既存の 2% が効く。"""
    got = _needs(depth, "資料.docx", size, linked=linked)
    assert got["derived"] == _expected("docx", size, depth, linked=linked)


def test_depth_and_link_gaps_are_independent():
    """階層の差はリンクの有無で変わらず、リンクの差は深さで変わらない。"""
    needs = {(depth, linked): _needs(depth, "資料.docx", 10_000, linked=linked)
             for depth in (0, DEEP) for linked in (True, False)}
    for linked in (True, False):
        gap = needs[DEEP, linked]["derived"] - needs[0, linked]["derived"]
        assert gap == pytest.approx(DEPTH_GAP, abs=1), "階層の差が仕様の式と違います"
    for depth in (0, DEEP):
        gap = needs[depth, False]["derived"] - needs[depth, True]["derived"]
        assert gap == pytest.approx(_converted("docx", 10_000), abs=1), "リンクの差が複製の分と違います"
    assert all(_others(n) == _others(needs[0, True]) for n in needs.values())


def test_image_without_ocr_ignores_depth():
    shallow, deep = _needs(0, "画像.png", 10_000), _needs(DEEP, "画像.png", 10_000)
    assert shallow["ocr"] == deep["ocr"] == 0
    assert shallow == deep


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize(("family", "name"), [("document", "メモ.txt"), ("source", f"処理{SOURCE_EXT}")])
def test_files_without_derivatives_ignore_depth(family, name, linked):
    """派生物を作らない種類は、深さが違っても必要量が変わらない。"""
    shallow = _needs(0, name, 10_000, linked=linked)
    deep = _needs(DEEP, name, 10_000, linked=linked)
    assert shallow == deep
    assert deep["derived"] == _expected(family, 10_000, DEEP)


@pytest.mark.parametrize("linked", [True, False])
def test_measured_docx_depth_gap_on_first_registration(tmp_path, linked):
    """初回未完了の再開でも初回と同じ階層分を見込む。"""
    data = _docx_bytes()
    counted, listed = {}, {}
    for depth in (0, DEEP):
        root, rel = tmp_path / f"原本{depth}", _rel(depth, "資料.docx")
        path = root / rel
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        measured = disk_estimate.measure_ooxml(path, "docx", deadline=time.monotonic() + 30)
        assert measured is not None, "合成した docx の中身を数えられません"

        total, delta = disk_estimate.count_sources(root, manifest={})
        assert total["measured"]["docx"][0] == delta["measured"]["docx"][0] == 1
        counted[depth] = [
            disk_estimate.compute_needs(total, None, mode="register", dim=0, linked=linked),
            disk_estimate.compute_needs(total, delta, mode="update", dim=0, linked=linked),
        ]
        listed[depth] = _needs(depth, "資料.docx", path.stat().st_size, linked=linked)

    for shallow, deep in zip(counted[0], counted[DEEP], strict=True):
        assert deep["derived"] - shallow["derived"] == pytest.approx(DEPTH_GAP, abs=1)
    gap = listed[DEEP]["derived"] - listed[0]["derived"]
    assert gap == pytest.approx(DEPTH_GAP, abs=1), "明細からの見積もりに階層の差が出ていません"
    assert _others(listed[DEEP]) == _others(listed[0])


def test_published_manifest_does_not_recharge_directories(tmp_path):
    name = _rel(DEEP, "資料.pdf")
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"pdf")
    de = disk_estimate
    prior = {name: [1, 1, 3]}
    total, delta = de.count_sources(tmp_path, manifest=prior)
    assert not total.get("conversion_dirs") and not delta.get("conversion_dirs")
    assert de.manifest_needs(prior, 0) == de.manifest_needs({"資料.pdf": [1, 1, 3]}, 0)
    first, _ = de.count_sources(tmp_path)
    assert de.compute_needs(first, None, mode="register", dim=0) == de.manifest_needs(prior, 0, initial=True)
