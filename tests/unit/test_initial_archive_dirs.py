"""初回登録の容量見積もりを、一時領域の合成ファイルだけで確かめる。

書庫展開後に階層の深さを含む増分が反映されること、中身を測定できないときに
初回チェックと手動診断が同じ結果になることを確認する。
"""
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from sherpa import disk_estimate as de
from sherpa.ingest import initial_space as registration

WORLD, DIM, HUGE, DIR_BYTES, DEEP = "synthetic", 16, 10 ** 15, 4096, "d1/d2/d3/d4/"
CONVERTED = {".docx": "docx", ".xlsx": "xlsx", ".pptx": "pptx", ".pdf": "pdf", ".png": "image"}
SOURCE = {"top.docx": 3000, "a/b/report.pdf": 5000, "a/photo.png": 700, "a/memo.txt": 120, "a/pack.zip": 900}
EXPANDED = {"in.xlsx": 4000, "in.pptx": 2500, "scan.png": 800, "note.txt": 60, "inner.zip": 600}



def _write_tree(root, files):
    """指定の大きさの合成ファイルを置く。"""
    for rel, size in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
    return root


def _manifest(root):
    """実際の stat から、取り込みと同じ形の明細を作る。"""
    stats = {p.relative_to(root).as_posix(): p.stat() for p in root.rglob("*") if p.is_file()}
    return {rel: [st.st_mtime_ns, st.st_ctime_ns, st.st_size] for rel, st in stats.items()}


def _nested(prefix):
    return {prefix + name: size for name, size in EXPANDED.items()}


def _merged(prefix):
    """展開後に数える全件。書庫本体は 0 バイト、入れ子書庫は実サイズの未知形式として置く。"""
    files = {rel: size for rel, size in SOURCE.items() if not rel.endswith(".zip")}
    files["a/pack.opaque"] = 0
    files.update({rel.replace(".zip", ".opaque"): size for rel, size in _nested(prefix).items()})
    return files


def _derived_by_hand(files, *, ocr, linked):
    """変換した資料の必要量を、製品側の集計を通さずに計算する。"""
    rows = [(rel, size, CONVERTED[Path(rel).suffix]) for rel, size in files.items() if Path(rel).suffix in CONVERTED]
    converted = sum(de.COEFS[f].derived_ratio * size + de.COEFS[f].derived_file for _, size, f in rows)
    dirs = sum(4 + 3 * rel.count("/") for rel, _, f in rows if ocr or f != "image")
    shared = converted + de._DERIVED_ALL_FILE_BYTES * len(files)
    total = max(shared * (1 + de._CONV_CACHE_OVERHEAD), shared + DIR_BYTES * dirs)
    return total if linked else total + converted


@pytest.fixture
def env(monkeypatch, tmp_path):
    """外部境界を固定値に置き換え、判定に渡った必要量と結果を記録する。"""
    state = SimpleNamespace(records=[], free={}, linked=True, ocr=True)
    real_assess = de.assess

    def forbidden(*_args, **_kwargs):
        raise AssertionError("外部への通信やコマンドの実行は禁止")

    def spy(needs, fss, *args, **kwargs):
        report = real_assess(needs, fss, *args, **kwargs)
        state.records.append((dict(needs), report))
        return report

    def filesystems(_world):
        return {p: de.Fs(("test", p), state.free.get(p, HUGE), HUGE) for p in de.PLACES}

    policy = {"log_max_mb": de._LOG_BASE_BYTES // de.log_files.MIB}
    for target, name, value in (
            (socket.socket, "connect", forbidden),
            (de.subprocess, "run", forbidden),
            (de, "assess", spy),
            (de, "place_filesystems", filesystems),
            (de.disk_estimate_dim, "embed_dim", lambda *_a, **_k: (DIM, True)),
            (de, "_uses_large_cache_pages", lambda _world: True),
            (de, "initial_cache_linked", lambda: state.linked),
            (de.ocr_routes, "ocr_enabled", lambda: state.ocr),
            (de.log_setup, "run_dir", lambda: tmp_path),
            (de.log_files, "read_policy", lambda *_a, **_k: policy)):
        monkeypatch.setattr(target, name, value)
    return state


def _check_expanded(env, manifest, root):
    assert registration.check_expanded_registration(WORLD, manifest, root) is True, "書庫があるのに再判定されない"
    return env.records[-1][0]


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("ocr", [True, False])
@pytest.mark.parametrize("prefix", ["", DEEP])
def test_expanded_total_matches_manifest_and_tree(env, tmp_path, prefix, ocr, linked):
    """実際の明細と合成の展開ツリーを合わせた総量が、再判定の必要量と一致する。"""
    env.ocr, env.linked = ocr, linked
    manifest = _manifest(_write_tree(tmp_path / "source", SOURCE))
    needs = _check_expanded(env, manifest, _write_tree(tmp_path / "expanded", _nested(prefix)))

    files = _merged(prefix)
    items = {rel: [0, 0, size] for rel, size in files.items()}
    expected = de.registration_cache_needs(
        de.manifest_needs(items, DIM, linked=linked, initial=True), WORLD, DIM)
    assert needs == expected, "置き場ごとの必要量が一致しない"
    # 画像2枚と5,000バイトのPDF。端数は置き場ごとに切り上げる。
    assert needs["ocr"] == (49_767 if ocr else 0)
    assert needs["derived"] == pytest.approx(_derived_by_hand(files, ocr=ocr, linked=linked), abs=1)


@pytest.mark.parametrize("ocr, converted", [(True, 3), (False, 2)])
def test_depth_adds_directories_and_can_stop(env, tmp_path, ocr, converted):
    """階層の深さは変換した資料だけを増やし、その増分だけで空き不足の停止に至る。"""
    env.ocr = ocr
    manifest = _manifest(_write_tree(tmp_path / "source", SOURCE))
    flat_root = _write_tree(tmp_path / "flat", _nested(""))
    deep_root = _write_tree(tmp_path / "deep", _nested(DEEP))
    flat = _check_expanded(env, manifest, flat_root)
    deep = _check_expanded(env, manifest, deep_root)
    increase = DIR_BYTES * 3 * DEEP.count("/") * converted
    assert deep["derived"] - flat["derived"] == pytest.approx(increase, abs=1)
    assert {**deep, "derived": 0} == {**flat, "derived": 0}, "変換した資料以外の必要量が変わった"

    env.free["derived"] = flat["derived"]
    _check_expanded(env, manifest, flat_root)
    with pytest.raises(registration.background.LowDiskStop):
        registration.check_expanded_registration(WORLD, manifest, deep_root)
    short = [line["places"] for line in env.records[-1][1]["lines"] if line["status"] == "short"]
    assert short == [["derived"]], "不足と判定された置き場が違う"


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("ocr", [True, False])
def test_initial_check_matches_manual_diagnosis(env, tmp_path, ocr, linked):
    """中身を測定できない原本では、初回チェックと手動診断の必要量と判定が同じになる。"""
    env.ocr, env.linked = ocr, linked
    root = _write_tree(tmp_path / "source", {**SOURCE, **_nested(DEEP)})
    # 合成ファイルは ZIP ではないため、手動診断でも要素数を測れず係数の式に戻る。
    total, _ = de.count_sources(root)
    assert all(values[0] == 0 for values in total["measured"].values()), "測定なしの前提が崩れている"

    registration.check_registration(WORLD, _manifest(root))
    manual = de.estimate_now(str(root), None)
    needs, initial = env.records[0]
    assert needs == manual["needs"], "初回チェックと手動診断の必要量が違う"
    assert (initial["status"], initial["need_bytes"]) == (manual["status"], manual["need_bytes"])
    keys = ("status", "places", "need_bytes", "free_bytes")
    initial_lines, manual_lines = ([[line[k] for k in keys] for line in r["lines"]] for r in (initial, manual))
    assert initial_lines == manual_lines, "置き場ごとの判定が違う"


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("margin", [-1, 0, 1])
def test_shared_device_boundary_excludes_expanded_usage(env, monkeypatch, tmp_path, margin, linked):
    """全置き場が同じ装置のとき、ES の確保分を含む境界の 1 バイト上下で判定が変わり、展開済みの分を再び足さない。"""
    env.linked = linked
    manifest = _manifest(_write_tree(tmp_path / "source", SOURCE))
    root = _write_tree(tmp_path / "expanded", _nested(DEEP))
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    assert used == sum(EXPANDED.values()) > 1, "二重計上を 1 バイト差と区別できる前提が崩れている"

    # 境界は再判定の結果から逆算せず、合成の明細から先に決める。
    files = _merged(DEEP)
    items = {rel: [0, 0, size] for rel, size in files.items()}
    expected = de.registration_cache_needs(
        de.manifest_needs(items, DIM, linked=linked, initial=True), WORLD, DIM)
    assert expected["derived"] == pytest.approx(_derived_by_hand(files, ocr=True, linked=linked), abs=1)
    growth = sum(expected.values())
    need = growth + de.es_publish.MIN_FREE_BYTES

    # 展開前の空きから展開先の実サイズを引き、展開済みの消費が空きにだけ現れる状態にする。
    before = need + used + margin
    shared = de.Fs(("test", "shared"), before - used, 64 * 1024**3)
    monkeypatch.setattr(de, "place_filesystems", lambda _world: {p: shared for p in de.PLACES})

    if margin < 0:
        with pytest.raises(registration.background.LowDiskStop):
            registration.check_expanded_registration(WORLD, manifest, root)
    else:
        _check_expanded(env, manifest, root)

    assert len(env.records) == 1, "再判定の回数が違う"
    needs, report = env.records[0]
    assert needs == expected, "展開済みの消費が必要量に混ざっている"
    assert len(report["lines"]) == 1, "同じ装置の置き場が合算されていない"
    line = report["lines"][0]
    assert line["places"] == [p for p in de.PLACES if expected[p] > 0]
    assert (line["need_bytes"], line["free_bytes"]) == (need, need + margin)
    assert line["status"] == ("short" if margin < 0 else "tight")


def test_dense_xlsx_is_measured_once_and_archive_tree_is_estimated_separately(env, monkeypatch, tmp_path):
    """原本の高密度Excelは初回だけ計測して展開後へ引き継ぎ、展開先の同名Excelは別の資料として見積もる。"""
    import os

    from openpyxl import Workbook

    opened = []
    real_measure = de.measure_ooxml

    def measure(stream, *args, **kwargs):
        opened.append(os.fstat(stream.fileno()).st_ino)
        return real_measure(stream, *args, **kwargs)

    def write_dense(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        book = Workbook(write_only=True)
        sheet = book.create_sheet("dense")
        for _ in range(rows):
            sheet.append(["項目", 1, "値", 2])
        book.save(path)
        return path

    def expanded(root, measured):
        assert registration.check_expanded_registration(WORLD, manifest, root, measured) is True
        return env.records[-1][0]

    def expected(extra):
        items = {"dense.xlsx": manifest["dense.xlsx"], "pack.opaque": [0, 0, 0], **extra}
        return de.registration_cache_needs(
            de.manifest_needs(items, DIM, linked=env.linked, initial=True, measured=measured), WORLD, DIM)

    monkeypatch.setattr(de, "measure_ooxml", measure)
    source = _write_tree(tmp_path / "source", {"pack.zip": 900})
    original = write_dense(source / "dense.xlsx", 8000)
    manifest = _manifest(source)

    measured = registration.check_registration(WORLD, manifest, source)
    initial = env.records[-1][0]
    assert set(measured) == {"dense.xlsx"}, "原本の高密度Excelが計測されていない"
    assert opened == [original.stat().st_ino], "初回の計測が原本1回だけになっていない"
    registration.check_registration(WORLD, manifest)
    assert sum(initial.values()) > sum(env.records[-1][0].values()), "係数を超える高密度の前提が崩れている"

    empty = tmp_path / "empty"
    carried = expanded(empty, measured)
    assert carried == expected({}), "初回の計測値が展開後に引き継がれていない"
    assert sum(carried.values()) > sum(expanded(empty, None).values()), "引き継いだ計測値が必要量に効いていない"

    # 原本と同じ相対パスに置き、計測値が名前だけで流用されないことを確かめる。
    inner = write_dense(tmp_path / "same" / "dense.xlsx", 3000)
    _write_tree(tmp_path / "other", {"other.xlsx": 0})
    (tmp_path / "other" / "other.xlsx").write_bytes(inner.read_bytes())
    same = expanded(tmp_path / "same", measured)
    assert same == expanded(tmp_path / "other", measured), "展開先のExcelに原本の計測値が流用されている"

    floor = expected({"other.xlsx": [0, 0, inner.stat().st_size]})
    assert same["es"] > floor["es"], "展開先のExcelが係数の見積もりを下回る"
    assert sum(same.values()) > sum(carried.values()), "展開先のExcelが必要量に加算されていない"
    assert opened.count(original.stat().st_ino) == 1, "展開後に原本を再計測している"
