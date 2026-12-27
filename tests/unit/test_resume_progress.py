"""容量不足で止まった回の記録に、終えたと確かめられない件数を残さないこと。模擬するのは ES・キャッシュの空きとキャッシュ DB の準備だけ。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sherpa.es import build, checkpoints, embed_cache, embed_fill
from sherpa.ingest import background, resource_meter, resume_control, substage
from sherpa.ingest.runs import run_state, stage_progress

WORLD = "docs"


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(resume_control, "_target_facts", lambda world: {})   # 送信先の控えは DB を読むので外す
    mark = stage_progress._stage_writer_mark()
    try:
        yield run_state._RunState(WORLD, None, True, None, "register", False)
    finally:
        substage.unbind()
        resource_meter.end()
        stage_progress._close_stage_writers(mark)


def _capacity_stop(run, stop=None):
    """止まった回として記録し、再開の見積もりが読む `(段, 済み, 残り)` を返す。"""
    result = run.record("failed", interrupted=True, stop=background.stop_record(stop or background.LowDiskStop(1)))
    saved = result["_pending_finalize"]["extraction_snapshot"]["capacity_stop"]
    return saved["stage"], saved["processed"], saved["remaining"]


def test_stop_after_reading_all_documents_does_not_report_them_as_embedded(run, monkeypatch):
    def low(_world):
        raise background.LowDiskStop(1)

    monkeypatch.setattr(embed_cache, "_live_keys_reset", lambda world: None)
    monkeypatch.setattr(checkpoints, "_space_point", low)
    docs = [{"name": f"note-{i}.md"} for i in range(3)]
    feed = SimpleNamespace(read=lambda d: iter([(d["name"], {}, d["name"], False)]))
    embedding = build._EmbedRun({"provider": "ollama", "model": "sample", "dim": 4})
    run.progress("es_index", done=0, total=None)

    with pytest.raises(background.LowDiskStop) as stopped:
        build._embed_docs(WORLD, docs, feed, run.es_progress, embedding, embed_fill._EmbedGuard(WORLD))

    assert (run.run_progress.done, run.run_progress.total) == (3, 3)   # 全部を読み終えたが、1 件も保存していない
    assert embedding.saved == 0
    assert _capacity_stop(run, stopped.value) == ("es_index", None, None)


@pytest.mark.parametrize("calls", [[], [(1, 3)], [(1, 3), (2, 3)], [(3, 3), (0, 3)], [(3, 3), (0, 3), (3, 3)]],
                         ids=["start", "first", "thinned", "bulk_start", "bulk_end"])
def test_es_index_counts_are_unknown_at_any_point(run, calls):
    run.office_progress(3, 3)   # 前の段の件数を引き継がない
    run.progress("es_index", done=0, total=None)
    for done, total in calls:
        run.es_progress(done, total)
    assert _capacity_stop(run) == ("es_index", None, None)


def test_conversion_keeps_its_finished_count(run):
    run.office_progress(0, 12)
    run.office_progress(7, 12)   # 画面への書き込みは間引かれる
    assert run.run_progress.done == 0
    assert _capacity_stop(run) == ("office_md", 7, 5)
