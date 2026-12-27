"""合成した原本 40 件から、取り込み前の見積もりを次元と表の行数の設定ごとに出す（`pytest -s` で表を表示）。

原本の場所は環境変数 `SYNTH_SOURCE` で渡す。パスと資料名は、失敗時も含めて表示しない。
"""
from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path

import pytest

from sherpa import disk_estimate, embed_config

DIMS = (256, 512, 1024)
TABLE_ROWS = (20, 50)
FILES_PER_KIND = 10
# .txt は埋め込み対象の本文（document）の族で数えられる。
KINDS = {"xlsx": "xlsx", "docx": "docx", "pdf": "pdf", "txt": "document"}
FIXED_PLACES = {"neo4j", "logs", "tmp"}
DIM_PLACES = {"embed", "es"}


def _snapshot(root: str) -> list:
    return sorted((str(p), st.st_size, st.st_mtime_ns) for p in Path(root).rglob("*") for st in [p.lstat()])


def _count_read_only(root: str) -> tuple[dict, bool]:
    before = _snapshot(root)
    total, _ = disk_estimate.count_sources(root)
    return total, before == _snapshot(root)


def _seal(mp: pytest.MonkeyPatch) -> list[str]:
    """設定を合成値に固定し、通信と子プロセスを止める。製品側が例外を握りつぶしても分かるよう、呼び出しを記録する。"""
    calls: list[str] = []

    def blocked(kind: str):
        def call(*_args, **_kwargs):
            calls.append(kind)
            raise RuntimeError("この試験では外部呼び出しを禁止しています")
        return call

    mp.setattr(disk_estimate.store, "get_system_settings", lambda *_a, **_k: {})
    mp.setattr(disk_estimate.ocr_routes, "ocr_enabled", lambda *_a, **_k: True)
    mp.setattr(socket.socket, "connect", blocked("socket"))
    mp.setattr(socket.socket, "connect_ex", blocked("socket"))
    mp.setattr(subprocess, "Popen", blocked("subprocess"))
    return calls


def _row(label: str, values: list[int]) -> str:
    return "".join(f"{v:>16,}" for v in values) + f"  {label}"


def _totals(rows: list[dict]) -> list[int]:
    return [sum(row.values()) for row in rows]


def _minus(left: list[int], right: list[int]) -> list[int]:
    return [a - b for a, b in zip(left, right)]


def _forecast_lines(total: dict, needs: list[dict], settled: list[dict], unshared: list[dict], empty: list[dict],
                    default_rows: int) -> list[str]:
    """原本の内訳と、表の行数の設定が既定のときの予測。"""
    families = total["families"]
    lines = ["", f"原本: {sum(n for n, _ in families.values())} 件 {sum(s for _, s in families.values()):,} バイト"]
    for kind, family in KINDS.items():
        count, size = families[family]
        measured = total["measured"].get(family)
        note = f"（中身を計測 {measured[0]} 件、残りは族の係数）" if measured else "（族の係数）"
        lines.append(f"  {kind}: {count} 件 {size:,} バイト{note}")
    return lines + [
        "登録・linked=True・OCR 有効の予測（バイト。列は次元。ES は取り込み中の最大）",
        "".join(f"{dim:>16}" for dim in DIMS),
        *(_row(f"{place} {disk_estimate.PLACE_LABELS[place]}", [n[place] for n in needs])
          for place in disk_estimate.PLACES),
        _row("合計", _totals(needs)),
        _row("settled の es", [s["es"] for s in settled]),
        _row("settled の合計", _totals(settled)),
        _row("空集合の合計（新規の固定費）", _totals(empty)),
        _row("空集合との差（原本による増分）", _minus(_totals(needs), _totals(empty))),
        _row("キャッシュ非共有で増える分", _minus(_totals(unshared), _totals(needs))),
        "予備は含まない（空きの下限と判定の余裕の倍率は、compute_needs の後の assess で扱う）",
        f"ここまでは表の行数の設定が既定（{default_rows} 行）のときの値",
    ]


def _table_rows_lines(total: dict, empty: list[dict], by_rows: dict[int, list[dict]],
                      by_coef: dict[int, list[dict]]) -> list[str]:
    """表の行数の設定ごとの予測。xlsx の実測があるときは、係数だけの値も比較用に並べる。"""
    low, high = TABLE_ROWS
    counted, xlsx_files = total["measured"]["xlsx"][0], total["families"]["xlsx"][0]
    coef_label = "xlsx は係数のみ（表の実測行数を反映しない）"
    if total.get("xlsx_vectors"):
        rest = xlsx_files - counted
        sections = [(f"xlsx {counted} 件は表の実測行数を反映" + (f"、残り {rest} 件は係数のみ" if rest else ""), by_rows),
                    (f"比較用: {coef_label}", by_coef)]
    else:
        sections = [(coef_label, by_rows)]
    lines: list[str] = []
    for label, results in sections:
        lines.append(f"表の行数の設定ごとの予測: {label}")
        for rows, result in results.items():
            lines += [*(_row(f"{rows} 行の {place}", [n[place] for n in result]) for place in sorted(DIM_PLACES)),
                      _row(f"{rows} 行の合計", _totals(result)),
                      _row(f"{rows} 行の原本による増分", _minus(_totals(result), _totals(empty)))]
        lines += [*(_row(f"{high} 行 − {low} 行の {place}",
                         [b[place] - a[place] for a, b in zip(results[low], results[high])])
                    for place in sorted(DIM_PLACES)),
                  _row(f"{high} 行 − {low} 行の合計", _minus(_totals(results[high]), _totals(results[low])))]
    return lines


def test_source_forecast():
    root = os.environ.get("SYNTH_SOURCE")
    if not root:
        pytest.skip("SYNTH_SOURCE が未設定です")
    if not os.path.isdir(root):
        pytest.fail("SYNTH_SOURCE がディレクトリではありません", pytrace=False)

    with pytest.MonkeyPatch.context() as mp:
        calls = _seal(mp)
        # 通常の traceback は引数の値（原本のパス）を表示するため、例外の種類だけを伝える。
        error = None
        try:
            total, untouched = _count_read_only(root)
        except Exception as exc:
            error = type(exc).__name__
        if error:
            pytest.fail(f"原本を数えられませんでした（{error}）", pytrace=False)

        def forecast(counts: dict, **options) -> list[dict]:
            return [disk_estimate.compute_needs(counts, None, mode="register", dim=dim, **options) for dim in DIMS]

        needs = forecast(total, linked=True)
        settled = forecast(total, linked=True, settled=True)
        unshared = forecast(total, linked=False)
        empty = forecast(disk_estimate._new_counts(), linked=True)
        registered = [disk_estimate.registration_cache_needs(n, None, dim) for n, dim in zip(needs, DIMS)]
        default_rows = embed_config.EMBED_TABLE_MAX_ROWS_DEFAULT
        at_default = forecast(total, linked=True, max_rows=default_rows)
        by_rows = {rows: forecast(total, linked=True, max_rows=rows) for rows in TABLE_ROWS}
        # 実測の有無で行数の効き方が変わるため、xlsx の実測だけを外した値と比べる。
        coef_counts = {key: value for key, value in total.items() if key != "xlsx_vectors"}
        coef_counts["measured"] = {**total["measured"], "xlsx": disk_estimate._new_counts()["measured"]["xlsx"]}
        by_coef = {rows: forecast(coef_counts, linked=True, max_rows=rows) for rows in TABLE_ROWS}

    lines = _forecast_lines(total, needs, settled, unshared, empty, default_rows)
    lines += _table_rows_lines(total, empty, by_rows, by_coef)
    print("\n".join(lines))

    assert calls == []
    assert untouched, "数える前後で原本が変わりました"
    assert {f: n for f, (n, _) in total["families"].items() if n} == dict.fromkeys(KINDS.values(), FILES_PER_KIND)

    for need, done, separate, fixed in zip(needs, settled, unshared, empty):
        assert set(need) == set(disk_estimate.PLACES)
        assert all(value > 0 for value in need.values())
        assert {p for p in need if done[p] != need[p]} == {"es"} and done["es"] < need["es"]
        assert {p for p in need if separate[p] != need[p]} == {"derived"} and separate["derived"] > need["derived"]
        assert {p for p, value in fixed.items() if value} == FIXED_PLACES

    # 登録時は 32 KiB ページの補正が後段で入る。この 3 次元では値が変わらないことを確かめる。
    assert registered == needs
    for smaller, larger in zip(needs, needs[1:]):
        assert {p for p in smaller if smaller[p] != larger[p]} == DIM_PLACES
        assert all(smaller[p] < larger[p] for p in DIM_PLACES)

    low, high = TABLE_ROWS
    known = total.get("xlsx_vectors")
    assert at_default == needs
    assert bool(known) == bool(total["measured"]["xlsx"][0])
    assert by_coef[low] == by_coef[high]
    if not known:
        assert by_rows == by_coef
    for result in by_rows.values():
        assert all(value > 0 for value in _minus(_totals(result), _totals(empty)))
        for smaller, larger in zip(result, result[1:]):
            assert all(smaller[p] < larger[p] for p in DIM_PLACES)

    # 原本に low 行を超える表が無ければ、実測を反映していても差は 0 になる。
    saved = known["by_rows"][low - 1] - known["by_rows"][high - 1] if known else 0.0
    assert saved >= 0
    for dim, few, many in zip(DIMS, by_rows[low], by_rows[high]):
        assert {p for p in few if few[p] != many[p]} == (DIM_PLACES if saved else set())
        # 両辺の切り上げの分だけずれる。
        assert few["embed"] - many["embed"] == pytest.approx(saved * disk_estimate._cache_row_bytes(dim), abs=2)
        es_bytes = saved * disk_estimate._ES_VECTOR_BYTES_PER_DIM * dim * disk_estimate._ES_PEAK_FACTOR
        assert few["es"] - many["es"] == pytest.approx(es_bytes, abs=2)
