"""初回取り込みの xlsx 実測が、明細と一致する原本だけを安全に読むことを確かめる。"""
import io
import itertools
import os
import socket
import time
import zipfile

import psycopg
import pytest

from sherpa import disk_estimate, disk_sources
from sherpa.ingest import initial_space

ROWS = 1000
COLS = "ABCDEFGH"
TEXT = "合成した明細" * 30
GOOD = "正常.xlsx"
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_DOC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG = "http://schemas.openxmlformats.org/package/2006"
_CT = "application/vnd.openxmlformats-officedocument.spreadsheetml"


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
    assert calls == [], "実測の途中で通信を試みています"


def _rels(*items):
    """部品どうしの関連付けを、渡した順に rId1 から番号を振って作る。"""
    body = "".join(f'<Relationship Id="rId{i}" Type="{_DOC_REL}/{kind}" Target="{target}"/>'
                   for i, (kind, target) in enumerate(items, 1))
    return f'<Relationships xmlns="{_PKG}/relationships">{body}</Relationships>'


def _xlsx_bytes(rows):
    """全セルが同じ共有文字列を指すブック。圧縮後は小さく、展開した本文は大きい。"""
    body = "".join(
        f'<row r="{r}">' + "".join(f'<c r="{c}{r}" t="s"><v>0</v></c>' for c in COLS) + "</row>"
        for r in range(1, rows + 1))
    kinds = {"workbook": "sheet.main", "worksheets/sheet1": "worksheet", "sharedStrings": "sharedStrings"}
    types = "".join(f'<Override PartName="/xl/{part}.xml" ContentType="{_CT}.{kind}+xml"/>'
                    for part, kind in kinds.items())
    parts = {
        "[Content_Types].xml": f'<Types xmlns="{_PKG}/content-types"><Default Extension="rels" '
                               f'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>{types}</Types>',
        "_rels/.rels": _rels(("officeDocument", "xl/workbook.xml")),
        "xl/workbook.xml": f'<workbook xmlns="{_MAIN}" xmlns:r="{_DOC_REL}"><sheets>'
                           '<sheet name="明細" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": _rels(("worksheet", "worksheets/sheet1.xml"),
                                            ("sharedStrings", "sharedStrings.xml")),
        "xl/sharedStrings.xml": f'<sst xmlns="{_MAIN}" count="{rows * len(COLS)}" uniqueCount="1">'
                                f"<si><t>{TEXT}</t></si></sst>",
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{_MAIN}"><sheetData>{body}</sheetData></worksheet>',
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, xml in parts.items():
            zf.writestr(name, '<?xml version="1.0" encoding="UTF-8"?>' + xml)
    return buf.getvalue()


def _write(path, rows=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_xlsx_bytes(rows))
    return path


def _entry(path):
    # 明細の並びは [mtime_ns, ctime_ns, size] を前提にする。違う場合はここだけを直す。
    st = path.stat()
    return [st.st_mtime_ns, st.st_ctime_ns, st.st_size]


@pytest.fixture
def source(tmp_path):
    """正常な xlsx を 1 つ置いた原本フォルダ。除外の巻き添えが無いことも確かめる。"""
    return _write(tmp_path / "原本" / GOOD).parent


def test_dense_xlsx_exceeds_coefficient(source):
    """密な xlsx は、係数の見積もりを超える実測値がそのまま返る。"""
    rel = "階層0/階層1/密.xlsx"
    path = _write(source / rel, ROWS)
    got = initial_space._measure_xlsx({rel: _entry(path)}, source)
    assert set(got) == {rel}
    derived, chunks = got[rel]
    coef = disk_estimate.COEFS["xlsx"]
    limit = coef.derived_ratio * path.stat().st_size + coef.derived_file
    assert derived > limit, "密な xlsx の実測が係数の見積もりを超えていません"
    assert chunks > 1, "密な xlsx の断片が 1 つしか数えられていません"


def test_timeout_keeps_coefficient(source, monkeypatch):
    """時間内に数え終わらない xlsx は辞書に入れず、係数の見積もりに任せる。"""
    manifest = {"密.xlsx": _entry(_write(source / "密.xlsx", ROWS))}
    assert set(initial_space._measure_xlsx(manifest, source)) == {"密.xlsx"}
    # 時計を読むたびに大きく進め、制限時間の長さに依存せず必ず超過させる。
    ticks = itertools.count(time.monotonic(), 1_000_000.0)
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    assert initial_space._measure_xlsx(manifest, source) == {}


def test_only_listed_xlsx_is_measured(source):
    """明細に無い xlsx、xlsx 以外、既に消えた原本は結果に含めない。"""
    _write(source / "明細に無い.xlsx")
    other = _write(source / "資料.docx")
    manifest = {GOOD: _entry(source / GOOD), "資料.docx": _entry(other), "消えた.xlsx": [1, 1, 1]}
    assert set(initial_space._measure_xlsx(manifest, source)) == {GOOD}


def test_mtime_mismatch_is_excluded(source):
    """明細を作った後に更新時刻が変わった原本は、実測の対象から外す。"""
    path = _write(source / "更新.xlsx")
    manifest = {GOOD: _entry(source / GOOD), "更新.xlsx": _entry(path)}
    assert set(initial_space._measure_xlsx(manifest, source)) == set(manifest)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    assert set(initial_space._measure_xlsx(manifest, source)) == {GOOD}


@pytest.mark.parametrize("inside", [True, False])
@pytest.mark.parametrize("rel", ["リンク.xlsx", "リンク/資料.xlsx"])
def test_symlink_is_excluded(source, tmp_path, rel, inside):
    """リンク先の属性が明細と一致していても、末端・途中のどちらのリンクも辿らない。"""
    target = _write((source if inside else tmp_path) / "実体" / "資料.xlsx")
    link = source / rel.split("/")[0]
    link.symlink_to(target.parent if "/" in rel else target)
    manifest = {GOOD: _entry(source / GOOD), rel: _entry(target)}
    assert set(initial_space._measure_xlsx(manifest, source)) == {GOOD}


@pytest.mark.parametrize("rel", ["../外.xlsx", "階層/../内.xlsx", "{root}/内.xlsx", "内\0.xlsx"])
def test_invalid_relative_path_is_excluded(source, tmp_path, rel):
    """親への移動、絶対パス、NUL を含む名前は、実在する原本を指していても読まない。"""
    target = _write(tmp_path / "外.xlsx" if "外" in rel else source / "内.xlsx")
    (source / "階層").mkdir()
    manifest = {GOOD: _entry(source / GOOD), rel.replace("{root}", str(source)): _entry(target)}
    assert set(initial_space._measure_xlsx(manifest, source)) == {GOOD}


def test_source_is_opened_by_nofollow_walk(source, monkeypatch):
    """原本はパス直指定ではなく、親の dir_fd からリンクを辿らずに開く。"""
    path = _write(source / "階層" / "資料.xlsx")
    manifest = {"階層/資料.xlsx": _entry(path)}
    opened, real_open = [], os.open

    def spy(name, flags, mode=0o777, *, dir_fd=None):
        opened.append((os.fspath(name), flags, dir_fd))
        return real_open(name, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", spy)
    assert set(initial_space._measure_xlsx(manifest, source)) == set(manifest)
    for part in ("階層", "資料.xlsx"):
        hits = [(flags, dir_fd) for name, flags, dir_fd in opened if name == part]
        assert hits, f"dir_fd 相対で開かれていません: {part}"
        assert all(flags & os.O_NOFOLLOW and dir_fd is not None for flags, dir_fd in hits)
    assert str(path) not in [name for name, _, _ in opened], "原本を絶対パスで直接開いています"


def test_prefix_and_phonetic_do_not_change_shared_text(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_sources, "_MEASURE_READ_BYTES", 7)

    def measure(prefix, pronunciation):
        path = tmp_path / "table.xlsx"
        ns = f'xmlns:x="{_MAIN}"' if prefix else f'xmlns="{_MAIN}"'
        sheet = '<worksheet><sheetData><row><c t="s"><v>0</v></c></row></sheetData></worksheet>'
        strings = f"<sst><si><t>架空</t>{pronunciation}</si></sst>"
        with zipfile.ZipFile(path, "w") as book:
            for name, xml in (("worksheets/sheet1", sheet), ("sharedStrings", strings)):
                xml = xml.replace("<", "<" + prefix).replace("<" + prefix + "/", "</" + prefix)
                book.writestr(f"xl/{name}.xml", xml.replace(">", f" {ns}>", 1))
        return disk_estimate.measure_ooxml(path, "xlsx", deadline=time.monotonic() + 5)

    plain = measure("", "")
    assert plain == (110 + 340 + 2 * 8, 1)
    assert measure("x:", '<rPh sb="0" eb="2"><t>カクウ</t></rPh>') == plain
    assert measure("", '<rPh sb="0"><t>カクウ</t>') is None


def test_extension_only_is_not_a_workbook(source, caplog):
    path = _write(source / "sub/.xlsx")
    assert initial_space._measure_xlsx({"sub/.xlsx": _entry(path)}, source) == {}
    assert not caplog.records


def test_missing_root_warns_for_unmeasured_workbooks(source, caplog):
    assert initial_space._measure_xlsx({GOOD: _entry(source / GOOD)}, None) == {}
    assert "係数で見積もった資料=1 " in caplog.text


def test_partial_timeout_keeps_results_and_warns_once(source, monkeypatch, caplog):
    """途中で期限が切れても実測済みの結果を残し、未測定の件数だけを 1 回の警告で知らせる。"""
    logger = "sherpa.ingest.convert"
    names = [GOOD, "極秘甲.xlsx", "部門乙/極秘丙.xlsx", "極秘丁.xlsx", "部門乙/極秘戊.XLSX"]
    for name in names[1:]:
        _write(source / name)
    # xlsx 以外が未測定の件数に混ざらないことも確かめる。
    manifest = {name: _entry(source / name) for name in names}
    manifest["対象外.docx"] = _entry(_write(source / "対象外.docx"))
    caplog.set_level("DEBUG")
    caplog.set_level("DEBUG", logger=logger)

    def warnings():
        return [r.getMessage() for r in caplog.records if r.name == logger and r.levelname == "WARNING"]

    full = initial_space._measure_xlsx(manifest, source)
    assert set(full) == set(names)
    assert warnings() == [], "全件を実測できたのに警告が出ています"
    caplog.clear()

    # 実時間に依存させず、2 件目を測り終えた直後に期限を過ぎた状態にする。
    now = [time.monotonic()]
    finished = []
    real_measure = disk_estimate.measure_ooxml

    def measure(*args, **kwargs):
        result = real_measure(*args, **kwargs)
        finished.append(result)
        if len(finished) == 2:
            now[0] += disk_estimate._MEASURE_BUDGET_SEC + 1
        return result

    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(disk_estimate, "measure_ooxml", measure)
    got = initial_space._measure_xlsx(manifest, source)

    assert got == {name: full[name] for name in names[:2]}, "期限切れの前に測れた結果が失われています"
    assert len(finished) == 2, "期限切れの後も実測を続けています"
    messages = warnings()
    assert len(messages) == 1, "警告は 1 回にまとめる必要があります"
    assert "係数で見積もった資料=3 " in messages[0]
    assert messages[0].endswith("確認した資料=2")

    # 本文に出ない付加情報からの漏れも見逃さないよう、記録の属性まで調べる。
    logged = caplog.text + "".join(repr(vars(r)) for r in caplog.records)
    for secret in (str(source), "正常", "極秘", "部門乙", "対象外", TEXT[:6]):
        assert secret not in logged, "ログにファイル名・パス・中身が出ています"
