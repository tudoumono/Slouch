"""sherpa.es.initial_volume.adjust の合成試験。

前提: needs は disk_estimate.manifest_needs の返値で、"es" はピーク込み、"embed" はキャッシュ量。
明細の値は [2] が原本サイズ。文書の件数はすべて偽のジェネレータで与える。
"""
import copy
import errno
import socket

import pytest

from sherpa import disk_estimate
from sherpa.es import doc_chunks, initial_volume
from sherpa.ingest import background

WORLD = "synthetic"
DIM = 8
MB = 1024 * 1024
MANY = 2000  # 1MB の xlsx の係数見積もり（約 624 件）を確実に超える件数
RAG_EXTS = frozenset({".xlsx", ".docx", ".pptx", ".pdf"})


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(disk_estimate.ocr_routes, "ocr_enabled", lambda: False)
    def refuse(*_args, **_kwargs):
        raise AssertionError("試験中の通信は禁止")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


def _manifest(*names):
    return {name: (0, 0, MB) for name in names}


def _docs(*names):
    return [{"name": name, "state": "ok", "doctype": ""} for name in names]


def _records(name, count, no_embed):
    for i in range(count):
        text = "x" * 1000
        yield f"{name}#{i}", {"doc_id": name, "text": text}, text, no_embed


@pytest.fixture
def run(monkeypatch, tmp_path):
    """(返値, 元の needs, 数えた文書名) を返す。元の needs が不変であることも毎回確かめる。"""

    def _run(manifest, docs, *, count=MANY, no_embed=False, dim=DIM, reader=None):
        calls = []

        def fake(world, d, *_args, **_kwargs):
            assert world == WORLD
            calls.append(d["name"])
            if reader is not None:
                return reader(d)
            return _records(d["name"], count, no_embed), None

        monkeypatch.setattr(doc_chunks, "_iter_doc_chunk_records", fake)
        needs = disk_estimate.manifest_needs(manifest, dim)
        before = copy.deepcopy(needs)
        out = initial_volume.adjust(WORLD, docs, tmp_path, RAG_EXTS, manifest, dim, needs)
        assert needs == before, "引数の needs を書き換えている"
        assert out is not needs, "コピーではなく元の needs を返している"
        return out, needs, calls

    return _run


def _others(needs):
    return {k: v for k, v in needs.items() if k not in ("es", "embed")}


def test_larger_measurement_raises_es_and_embed_only(run):
    """実測が大きければ es と embed だけが増え、ほかの置き場は変わらない。"""
    out, needs, calls = run(_manifest("a.xlsx"), _docs("a.xlsx"))
    vector_peak = MANY * DIM * disk_estimate._ES_VECTOR_BYTES_PER_DIM * disk_estimate._ES_PEAK_FACTOR

    assert calls == ["a.xlsx"]
    assert out["es"] > needs["es"]
    assert out["es"] >= vector_peak - 1
    assert out["embed"] > needs["embed"]
    assert out["embed"] >= MANY * disk_estimate._cache_row_bytes(DIM) - 1
    assert _others(out) == _others(needs)


@pytest.mark.parametrize("count", [0, 1])
def test_smaller_measurement_never_shrinks(run, count):
    """実測が小さくても、元の見積もりより縮めない。"""
    out, needs, calls = run(_manifest("a.xlsx"), _docs("a.xlsx"), count=count)

    assert calls == ["a.xlsx"]
    assert out == needs


def test_skipped_document_keeps_estimate(run):
    """索引の対象外として読み飛ばされた文書は、元の見積もりのまま残す。"""
    out, needs, _ = run(_manifest("a.xlsx"), _docs("a.xlsx"), reader=lambda _d: (None, None))

    assert out == needs


@pytest.mark.parametrize(
    ("manifest_names", "doc_names"),
    [
        (("a.pdf", "b.doc"), ("a.pdf", "b.doc")),
        (("a.xlsx",), ()),
        ((), ("a.xlsx",)),
        (("a.xlsx",), ("b.xlsx",)),
    ],
    ids=["not-ooxml", "manifest-only", "docs-only", "disjoint"],
)
def test_out_of_scope_is_not_read(run, manifest_names, doc_names):
    """OOXML 以外と、明細か docs の片方にしか無い文書は読まない。"""
    out, needs, calls = run(_manifest(*manifest_names), _docs(*doc_names))

    assert calls == []
    assert out == needs


def test_only_intersection_is_counted(run):
    """明細と docs の双方にある xlsx だけを数える。"""
    manifest = _manifest("a.xlsx", "manifest-only.xlsx", "c.pdf")
    out, needs, calls = run(manifest, _docs("a.xlsx", "docs-only.xlsx", "c.pdf"), count=MANY * 2)

    assert calls == ["a.xlsx"]
    assert out["es"] > needs["es"]
    assert out["embed"] > needs["embed"]


def test_other_families_do_not_change_increase(run):
    """ほかの種類の見積もりが混ざっても、xlsx の増分は変わらない。"""
    alone, alone_needs, _ = run(_manifest("a.xlsx"), _docs("a.xlsx"))
    mixed, mixed_needs, _ = run(_manifest("a.xlsx", "b.pdf"), _docs("a.xlsx", "b.pdf"))

    for key in ("es", "embed"):
        expected = alone[key] - alone_needs[key]
        assert mixed[key] - mixed_needs[key] == pytest.approx(expected, abs=2)


@pytest.mark.parametrize("large", ["word.DOCX", "slides.pptx"])
def test_ooxml_shortage_is_not_offset_by_other_formats(run, large):
    names = ("word.DOCX", "slides.pptx", "sheet.xlsx")

    def reader(doc):
        name = doc["name"]
        return _records(name, MANY if name == large else 1, False), None

    alone, baseline, _ = run(_manifest(large), _docs(large), reader=reader)
    mixed, needs, calls = run(_manifest(*names), _docs(*names), reader=reader)
    assert calls == list(names)
    for key in ("es", "embed"):
        assert mixed[key] - needs[key] == alone[key] - baseline[key] > 0


def test_same_disk_cache_is_not_counted_in_es(run):
    """es と embed は同じディスクなら呼び出し側で合算される。es にキャッシュ分が混ざると二重になる。"""
    vector, _, _ = run(_manifest("a.xlsx"), _docs("a.xlsx"))
    plain, needs, _ = run(_manifest("a.xlsx"), _docs("a.xlsx"), no_embed=True)
    expected = MANY * DIM * disk_estimate._ES_VECTOR_BYTES_PER_DIM * disk_estimate._ES_PEAK_FACTOR

    assert vector["es"] - plain["es"] == pytest.approx(expected, abs=2)
    assert plain["es"] > needs["es"]
    assert plain["embed"] == needs["embed"]


def test_zero_dim_does_not_add_cache(run):
    """埋め込みを使わない構成では、キャッシュ分を増やさない。"""
    out, needs, _ = run(_manifest("a.xlsx"), _docs("a.xlsx"), dim=0)

    assert out["es"] > needs["es"]
    assert out["embed"] == needs["embed"]


def _fail_on_open(_d):
    raise OSError("合成: 開けない")


def _fail_while_reading(d):
    def broken():
        yield from _records(d["name"], 1, False)
        raise OSError("合成: 途中で読めない")

    return broken(), None


@pytest.mark.parametrize("reader", [_fail_on_open, _fail_while_reading], ids=["open", "iterate"])
def test_read_error_stops_as_low_disk(run, reader):
    """数え切れなかったときは、見積もり不能として安全側に止める。"""
    with pytest.raises(background.LowDiskStop):
        run(_manifest("a.xlsx"), _docs("a.xlsx"), reader=reader)


def test_skipped_input_preserves_estimate_and_continues(run):
    def reader(doc):
        if doc["name"] == "bad.xlsx":
            return None, {"reason": "text_read_failed"}
        return _records(doc["name"], MANY, False), None

    names = ("bad.xlsx", "good.xlsx")
    result, needs, calls = run(_manifest(*names), _docs(*names), reader=reader)
    assert calls == list(names)
    single, baseline, _ = run(_manifest("good.xlsx"), _docs("good.xlsx"))
    for place in ("es", "embed"):
        assert result[place] - needs[place] == single[place] - baseline[place] > 0


@pytest.mark.parametrize("error", [errno.ENOSPC, errno.EDQUOT])
def test_storage_failure_interrupts_without_logging_content(run, caplog, error):
    seen = []

    def reader(doc):
        seen.append(doc["name"])
        raise OSError(error, "synthetic-private-content")

    names = ("bad.xlsx", "good.xlsx")
    with pytest.raises(background.LowDiskStop):
        run(_manifest(*names), _docs(*names), reader=reader)
    assert seen == ["bad.xlsx"]
    assert "synthetic-private-content" not in caplog.text


def test_stop_request_is_not_a_disk_error(run):
    def reader(doc):
        raise background.StopRequested()

    with pytest.raises(background.StopRequested) as exc:
        run(_manifest("book.xlsx"), _docs("book.xlsx"), reader=reader)
    assert not isinstance(exc.value, background.LowDiskStop)
