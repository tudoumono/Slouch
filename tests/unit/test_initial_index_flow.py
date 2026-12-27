"""初回登録の書庫展開後の明細が、ES の全体構築の見積りまで届くことを確かめる合成試験。

DB・通信・公開の段はすべて差し替え、_run_locked_body_impl と _stage_es_build は本物を通す。
容量確認と書庫展開も偽物なので、展開後の明細の作り方そのものはこの試験の対象外。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sherpa import es_publish
from sherpa.ingest import initial_space
from sherpa.ingest.runs import full_run

WORLD = "合成ワールド"
SIG = "合成署名"
MEASURED = object()
REPLACE_ROW = object()
FINAL = {"status": "合成完了"}
EXPANDED = {
    "書庫.zip": "署名-書庫",
    "書庫.zip/資料1.txt": "署名-資料1",
    "書庫.zip/資料2.txt": "署名-資料2",
}


class _FakeRunState:
    """DB に触れずに段の間の値だけを運ぶ、取り込み状態の代役。"""

    def __init__(self, world, replace_row, reflect, run_id, op, finalize):
        self.world = world
        self.replace_row = replace_row
        self.reflect = reflect
        self.run_id = run_id
        self.op = op
        self.finalize = finalize
        self.sig = SIG
        self.manifest = {}
        self.walk = None
        self.archive_errors = []
        self.drep = None
        self.stage_state = {}
        self.early_embed = None
        self.office_progress = self.progress
        self.esr = None
        self.es_held = None

    def progress(self, *args, **kwargs):
        pass

    def es_progress(self, *args, **kwargs):
        pass

    def record(self, *args, **kwargs):
        raise AssertionError(f"途中終了は想定外です: {args} {kwargs}")


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """外部に触れる段を差し替え、呼び出しの順と引数を記録する。"""
    archives = tmp_path / "archives"
    h = SimpleNamespace(
        original={"書庫.zip": "署名-書庫"}, expanded={}, needs_check=True,
        archives=archives, root=tmp_path / "root", rs=None,
        events=[], registration=[], expansion=[], builds=[],
    )

    def stage_scan(rs, scan):
        h.events.append("走査")
        h.rs = rs
        rs.manifest = h.original
        rs.walk = SimpleNamespace(root=h.root)

    def stage_archives(rs):
        h.events.append("書庫展開")
        archives.mkdir()

    def check_registration(world, manifest, root):
        h.events.append("初回の容量確認")
        h.registration.append((world, manifest, root))
        return MEASURED

    def check_expanded(world, manifest, directory, measured, *, index_manifest):
        h.events.append("展開後の容量確認")
        h.expansion.append((world, manifest, directory, measured))
        index_manifest.update(h.expanded)
        return h.needs_check

    def build_world(world, *, content_sig, progress, row):
        # ここでの例外は _stage_es_build が握りつぶすため、記録だけして検証は呼び出し後に行う
        h.events.append("ES構築")
        h.builds.append((world, content_sig, row, es_publish._estimate.get()))
        return {"available": True}, None

    def event(name, result=None):
        def stage(rs):
            h.events.append(name)
            return result
        return stage

    monkeypatch.setattr(full_run.run_state, "_RunState", _FakeRunState)
    monkeypatch.setattr(full_run, "_stage_scan", stage_scan)
    monkeypatch.setattr(full_run, "_stage_archives", stage_archives)
    monkeypatch.setattr(full_run.worlds, "archives_dir", lambda world: archives)
    monkeypatch.setattr(initial_space, "check_registration", check_registration)
    monkeypatch.setattr(initial_space, "check_expanded_registration", check_expanded)

    # 先行埋め込みが持つ見積りを ES が引き継ぐため、派生の段も通す。
    monkeypatch.setattr(full_run, "_build_derived", lambda *a, **kw: {"resumed": True})
    monkeypatch.setattr(full_run.ocr_routes, "ocr_route_refresh_needed", lambda *_: False)
    monkeypatch.setattr(full_run.worlds, "derived_md_dir", lambda *_: tmp_path)
    monkeypatch.setattr(full_run, "_build_unpublished",
                        lambda rs: full_run._stage_derived(rs) or full_run._stage_es_build(rs))
    monkeypatch.setattr(full_run.replace_guard, "indexed_es", lambda row: None)
    monkeypatch.setattr(full_run.partial, "build_world", build_world)

    monkeypatch.setattr(full_run, "_publish_window", event("公開の窓"))
    monkeypatch.setattr(full_run, "_stage_es_after", event("ES後処理"))
    monkeypatch.setattr(full_run, "_stage_finalize", event("終端", FINAL))
    monkeypatch.setattr(full_run.unpublished, "discard_unpublished", event("破棄"))
    return h


def _run(h, *, initial):
    """本体を 1 回通し、ES の構築中に見えていた見積りを返す。"""
    assert es_publish._estimate.get() is None, "開始前に見積りが残っています"
    result = full_run._run_locked_body_impl(
        WORLD, replace_row=REPLACE_ROW, reflect=True,
        created_by="合成試験", initial_registration=initial,
    )
    assert result is FINAL
    assert h.rs.esr == {"available": True}, "ES の構築で例外が握りつぶされています"
    assert len(h.builds) == 1, "ES の構築は 1 回だけのはずです"
    world, sig, row, estimate = h.builds[0]
    assert (world, sig, row) == (WORLD, SIG, REPLACE_ROW)
    assert isinstance(estimate, es_publish.RebuildEstimate), "見積りが届いていません"
    assert estimate.world == WORLD
    assert es_publish._estimate.get() is None, "終了後に見積りが残っています"
    return estimate


def test_initial_registration_passes_expanded_manifest_to_es_estimate(harness):
    """初回登録では、展開後の明細が見積りに届き、元の明細は変わらない。"""
    harness.expanded = dict(EXPANDED)
    estimate = _run(harness, initial=True)

    assert estimate.manifest == EXPANDED, "展開後の明細が見積りに届いていません"
    assert estimate.initial is True
    assert harness.rs.index_manifest is estimate.manifest
    assert harness.rs.manifest is harness.original
    assert harness.original == {"書庫.zip": "署名-書庫"}, "元の明細が書き換わっています"
    assert harness.registration == [(WORLD, harness.original, harness.root)]
    assert harness.expansion == [(WORLD, harness.original, harness.archives, MEASURED)]
    assert harness.events == [
        "走査", "初回の容量確認", "書庫展開", "展開後の容量確認",
        "ES構築", "公開の窓", "ES後処理", "終端", "破棄",
    ]


@pytest.mark.parametrize("needs_check", [True, False])
def test_initial_registration_falls_back_to_original_when_expansion_is_empty(harness, needs_check):
    """展開後の明細が空なら、確認の結果によらず元の明細で見積もる。"""
    harness.needs_check = needs_check
    estimate = _run(harness, initial=True)

    assert len(harness.expansion) == 1
    assert estimate.manifest is harness.original, "元の明細に戻っていません"
    assert estimate.initial is True


def test_regular_update_does_not_use_expanded_manifest(harness):
    """通常更新では容量確認を呼ばず、元の明細を初回扱いにせず使う。"""
    harness.expanded = dict(EXPANDED)
    estimate = _run(harness, initial=False)

    assert harness.archives.is_dir()
    assert harness.registration == [] and harness.expansion == [], "通常更新で容量確認が呼ばれました"
    assert harness.rs.index_manifest is None
    assert estimate.manifest is harness.original
    assert estimate.initial is False
