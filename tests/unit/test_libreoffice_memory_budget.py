"""LibreOffice 1 本の指定値（SHERPA_LEGACY_MEMORY_FIXED・2g〜6g）: 増やす分は残りからだけ出し、soffice の起動側まで渡る。"""
from __future__ import annotations

import json
import subprocess

import pytest

from test_mem_budget import GB, LIB, _budget, _env, _light

LO_KEYS = {"libreoffice_mb", "libreoffice_bytes", "libreoffice_wanted_mb", "libreoffice_raised", "libreoffice_workers", "rest_mb"}


def _light_line(tmp_path, total_mb, mode="", **extra):
    script = f'. "{LIB}"; MB_CPUS_GIVEN=""; mem_budget_compute {total_mb}; mem_budget_line {mode}'
    r = subprocess.run(["bash", "-c", script], env=_env(tmp_path, **{"SHERPA_OCR_MODEL": "", **extra}),
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize("total,workers,lo,rest,lo_workers", [
    (16 * GB, "4", 3975, 4096, 0),      # 残り 4096 を守れるところまで。先変換の分は無い
    (20 * GB, "4", 5427, 5428, 0),
    (24 * GB, "4", 6144, 7498, 0),
    (32 * GB, "4", 6144, 13069, 1),     # 自動（4096）なら 3 本
    (64 * GB, "8", 6144, 37071, 5),     # 自動（4096）なら 8 本
])
def test_libreoffice_fixed_6g_is_limited_by_the_remainder(tmp_path, total, workers, lo, rest, lo_workers):
    b = _light(tmp_path, total, SHERPA_LEGACY_MEMORY_FIXED="6g", SHERPA_LEGACY_WORKERS=workers)
    assert (b["libreoffice_mb"], b["rest_mb"], b["libreoffice_workers"]) == (lo, rest, lo_workers)
    assert b["libreoffice_wanted_mb"] == 6144 and b["libreoffice_bytes"] == lo * 1048576


@pytest.mark.parametrize("total", [4 * GB, 7934, 8 * GB, 15 * GB, 16 * GB, 20 * GB, 32 * GB, 64 * GB])
@pytest.mark.parametrize("model", ["", "medium"])
@pytest.mark.parametrize("fixed", ["2g", "5g", "6g"])
def test_libreoffice_fixed_never_takes_from_other_parts(tmp_path, total, model, fixed):
    auto = _budget(tmp_path, total, SHERPA_OCR_MODEL=model)
    b = _budget(tmp_path, total, SHERPA_OCR_MODEL=model, SHERPA_LEGACY_MEMORY_FIXED=fixed)
    assert {k: v for k, v in b.items() if k not in LO_KEYS} == {k: v for k, v in auto.items() if k not in LO_KEYS}
    lo, workers = b["libreoffice_mb"], b["libreoffice_workers"]
    assert lo <= 6144 and b["rest_mb"] >= 0
    assert b["libreoffice_raised"] is (lo > auto["libreoffice_mb"])
    if b["libreoffice_raised"]:
        assert lo - auto["libreoffice_mb"] == auto["rest_mb"] - b["rest_mb"]
        assert b["rest_mb"] - workers * lo >= 4096           # 本体 1 件（割り当て済み）と先変換の全部が上限まで使っても残る
    else:
        assert workers >= 1
        if workers > 1:
            assert b["rest_mb"] - (workers - 1) * lo >= 4096


@pytest.mark.parametrize("total", [4 * GB, 8 * GB, 15 * GB])
def test_libreoffice_fixed_without_spare_memory_keeps_auto_and_says_so(tmp_path, total):
    auto = _budget(tmp_path, total)
    b = _budget(tmp_path, total, SHERPA_LEGACY_MEMORY_FIXED="6g")
    assert {**b, "libreoffice_wanted_mb": None} == auto and b["libreoffice_wanted_mb"] == 6144
    out = _light_line(tmp_path, total, "--warnings", SHERPA_OCR_MODEL="medium", SHERPA_LEGACY_MEMORY_FIXED="6g")
    assert out.startswith("注意: LibreOffice 1 本 6144MB の希望をメモリの余力が足りないため")
    assert f"{auto['libreoffice_mb']}MB にしました" in out


@pytest.mark.parametrize("value,wanted", [("2048m", 2048), ("6143m", 6143), ("6144m", 6144), ("6145m", 6144), ("64g", 6144)])
def test_libreoffice_fixed_bounds(tmp_path, value, wanted):
    b = _light(tmp_path, 64 * GB, SHERPA_LEGACY_MEMORY_FIXED=value)
    assert b["libreoffice_mb"] == b["libreoffice_wanted_mb"] == wanted
    out = _light_line(tmp_path, 64 * GB, SHERPA_LEGACY_MEMORY_FIXED=value)
    assert "（指定値）" in out and ("6144MB までのため" in out) == (value in ("6145m", "64g"))


@pytest.mark.parametrize("bad", ["4096", "2047m", "0", "lots", "-6g", "5.5g"])
def test_libreoffice_unreadable_fixed_is_ignored_and_named(tmp_path, bad):
    assert _light(tmp_path, 32 * GB, SHERPA_LEGACY_MEMORY_FIXED=bad) == _light(tmp_path, 32 * GB)
    assert "無視した設定: SHERPA_LEGACY_MEMORY_FIXED" in _light_line(tmp_path, 32 * GB, SHERPA_LEGACY_MEMORY_FIXED=bad)


@pytest.mark.parametrize("value,same", [("08g", "8g"), ("06g", "6g"), ("0005g", "5g"), ("04096m", "4096m"), ("08192m", "8192m")])
def test_leading_zeros_are_read_as_decimal(tmp_path, value, same):
    assert (_light(tmp_path, 64 * GB, SHERPA_LEGACY_MEMORY_FIXED=value)
            == _light(tmp_path, 64 * GB, SHERPA_LEGACY_MEMORY_FIXED=same))
    r = subprocess.run(["bash", str(LIB), "--total-mb", str(64 * GB), "--line"],
                       env=_env(tmp_path, SHERPA_LEGACY_MEMORY_FIXED=value), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stderr == "" and "無視した設定" not in r.stdout


def test_libreoffice_fixed_yields_to_ocr_workers_and_neo4j_settings(tmp_path):
    """OCR の本数や Neo4j の指定で残りが減っていれば、その後に残った分だけで増やす。"""
    b = _light(tmp_path, 32 * GB, SHERPA_LEGACY_MEMORY_FIXED="6g", SHERPA_OCR_WORKERS="8")
    assert (b["ocr_workers"], b["ocr_limit_mb"], b["libreoffice_mb"], b["rest_mb"], b["libreoffice_workers"]) == (6, 2048, 4486, 4487, 0)
    b = _light(tmp_path, 32 * GB, SHERPA_LEGACY_MEMORY_FIXED="6g", SHERPA_NEO4J_HEAP_FIXED="10g")
    assert (b["neo4j_heap_mb"], b["libreoffice_mb"], b["rest_mb"], b["libreoffice_workers"]) == (10 * GB, 5797, 5797, 0)


def test_libreoffice_fixed_reports_fewer_workers_and_default_stays_silent(tmp_path):
    out = _light_line(tmp_path, 32 * GB, "--warnings", SHERPA_LEGACY_MEMORY_FIXED="6g")
    assert out == "注意: LibreOffice の先変換は 4本の希望をメモリの余力に合わせて 1本にしました\n"
    assert "LibreOffice 6.0（指定値）・先変換 1本" in _light_line(tmp_path, 32 * GB, SHERPA_LEGACY_MEMORY_FIXED="6g")
    out = _light_line(tmp_path, 24 * GB, SHERPA_LEGACY_MEMORY_FIXED="6g")
    assert "LibreOffice 6.0（指定値）・先変換なし" in out and "先変換はメモリの余力が足りないため行いません" in out
    assert _light_line(tmp_path, 32 * GB, "--warnings") == ""
    assert _light(tmp_path, 32 * GB)["libreoffice_wanted_mb"] is None


def test_libreoffice_fixed_in_dotenv_reaches_the_soffice_limit(tmp_path, monkeypatch):
    """.env の指定が、soffice の起動側（mem_guard）の読む 1 本の上限と本数になる。"""
    env = _env(tmp_path, SHERPA_OCR_MODEL="")
    (tmp_path / "empty.env").write_text("SHERPA_LEGACY_MEMORY_FIXED=6g\n", encoding="utf-8")
    r = subprocess.run(["bash", str(LIB), "--total-mb", str(32 * GB), "--json"], env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    (tmp_path / "mem_budget.json").write_text(r.stdout, encoding="utf-8")

    from sherpa import log_setup
    from sherpa.ingest import mem_guard
    monkeypatch.setattr(log_setup, "run_dir", lambda: tmp_path)
    assert mem_guard.soffice_limit_bytes() == 6 * 1024 ** 3
    assert mem_guard.soffice_workers_budget() == 1
    assert mem_guard.soffice_limit_raised() is True


def _use_budget(tmp_path, monkeypatch, budget: dict) -> None:
    from sherpa import log_setup
    (tmp_path / "mem_budget.json").write_text(json.dumps(budget), encoding="utf-8")
    monkeypatch.setattr(log_setup, "run_dir", lambda: tmp_path)


@pytest.mark.parametrize("fixed,limit_gb", [("", 3), ("2g", 2), ("6g", 3)])
def test_fixed_on_a_machine_without_allocation_never_raises_the_limit(tmp_path, monkeypatch, fixed, limit_gb):
    """割り当てが 0 の小さい機械で、2g の希望が既定の 3GB へ逆転しない。指定なし・大きい希望は既定のまま。"""
    from sherpa.ingest import mem_guard
    budget = _budget(tmp_path, 4 * GB, SHERPA_LEGACY_MEMORY_FIXED=fixed)
    assert budget["libreoffice_mb"] == 0
    _use_budget(tmp_path, monkeypatch, budget)
    monkeypatch.setattr(mem_guard, "total_bytes", lambda: 4 * 1024 ** 3)
    assert mem_guard.soffice_limit_bytes() == limit_gb * 1024 ** 3


def test_no_room_for_prefetch_disables_it(tmp_path, monkeypatch):
    from sherpa.ingest import mem_guard
    from sherpa.ingest.arms import legacy_prefetch
    monkeypatch.setenv("SHERPA_LEGACY_WORKERS", "4")
    _use_budget(tmp_path, monkeypatch, _light(tmp_path, 24 * GB, SHERPA_LEGACY_MEMORY_FIXED="6g"))
    assert mem_guard.soffice_workers_budget() == legacy_prefetch.worker_count() == 0
    _use_budget(tmp_path, monkeypatch, _light(tmp_path, 24 * GB))
    assert legacy_prefetch.worker_count() >= 1


@pytest.mark.parametrize("raised,workers,free,converted,checks", [
    (True, 1, [False], [], 1),                             # 1 本でも、空きを確かめるまで始めない
    (True, 1, [True, False], ["a.doc"], 2),                # 次のバッチの前でも確かめる
    (True, 1, [True, True], ["a.doc", "b.doc"], 2),
    (True, 2, [False], [], 1),                             # 1 本に減らして確かめずに進めない
    (False, 1, [], ["a.doc", "b.doc"], 0),                 # 増やしていなければ今まで通り
])
def test_raised_limit_checks_memory_even_for_one_worker(tmp_path, monkeypatch, raised, workers, free, converted, checks):
    from sherpa.ingest import mem_guard
    from sherpa.ingest.arms import legacy_prefetch
    _use_budget(tmp_path, monkeypatch, {"libreoffice_mb": 6144, "libreoffice_workers": workers, "libreoffice_raised": raised})
    answers, asked, seen = iter(free), [], []

    def wait(what):
        asked.append(what)
        return next(answers)

    monkeypatch.setattr(mem_guard, "wait_for_free_memory", wait)
    monkeypatch.setattr(legacy_prefetch.soffice, "_soffice_bin", lambda: "/bin/true")
    monkeypatch.setattr(legacy_prefetch.LegacyPrefetcher, "_convert",
                        lambda self, batch, store: seen.extend(e.rel for e in batch))
    names = ["a.doc", "b.doc"]
    for n in names:
        (tmp_path / n).write_bytes(n.encode())
    pf = legacy_prefetch.LegacyPrefetcher([(tmp_path / n, n) for n in names], tmp_path / "cache", workers=workers, batch=1)
    for t in pf._threads:
        t.join(timeout=10)
        assert not t.is_alive()
    assert seen == converted and len(asked) == checks
    for n in names:                                        # 先変換しなかった原本は、待たずに本体ループへ渡る
        pf.settle(n)
        assert pf._entries[n].state == ("done" if n in converted else "claimed")
    pf.close()
