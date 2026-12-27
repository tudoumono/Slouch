"""検索の設定で除外した資料の保留（`path_excluded`）が続いても、ほかの資料の後追いが進み、送り直さないことを実 PG・ES・Neo4j で確かめる。

資料の合成・登録・OCR・後追いは `test_unattended_ocr` のものをそのまま使う。
除外した資料の反映の結果だけは差し替える。除外の設定から `path_excluded` になるまでの判定は、ここでは確かめない。
"""
from __future__ import annotations

import pytest
from test_unattended_ocr import (  # site は fixture
    BOOK, MEMO, MIXED, SCAN, SubstituteEngine, follow_up, run_ocr, site,
)

from sherpa.ingest import ocr_followup
from sherpa.ingest import ocr_followup_outcome as outcome
from sherpa.publication import state
from sherpa.store import ocr_followup as rows

pytestmark = pytest.mark.slow

# 後追いは名前の順に進むので、先頭の 2 件を除外すると、保留が続いた後にほかの資料が残る
EXCLUDED, OTHERS = [MIXED, BOOK], [MEMO, SCAN]


def tally(site):
    with site.published():
        groups = rows.tally(site.world, state.read(site.world)["live"]["id"])
    return {(group["status"], group["reason"], group["documents"]) for group in groups}


def test_excluded_documents_do_not_stop_others_or_retry(site, monkeypatch):
    assert len(EXCLUDED) >= outcome.HELD_STREAK          # 足りないと、後追いが止まる条件に届かず何も確かめられない
    assert run_ocr(SubstituteEngine()) > 0

    calls = []
    sync_document = ocr_followup._sync_document

    def sync(world, source_rel_path, job, saved_only):
        calls.append(source_rel_path)
        if source_rel_path in EXCLUDED:
            return outcome.ended("stale", "path_excluded")
        return sync_document(world, source_rel_path, job, saved_only)

    monkeypatch.setattr(ocr_followup, "_sync_document", sync)
    site.embedder.texts.clear()

    assert follow_up(site.world) == (ocr_followup.IDLE_SEC, len(EXCLUDED) + len(OTHERS))
    assert calls[:len(EXCLUDED)] == EXCLUDED             # 保留が続いた後に、ほかの資料へ進んでいる
    assert sorted(calls) == sorted([*EXCLUDED, *OTHERS])
    first = tally(site)
    assert {(reason, count) for status, reason, count in first if status == "held"} == {("path_excluded", len(EXCLUDED))}
    assert sum(count for status, _, count in first if status == "done") == len(OTHERS)
    assert site.embedder.sent_words() == {"ZEBRADOC", "ZEBRASCAN", "ZEBRAPAGE"}      # 除外した資料の語は送らない

    calls.clear()
    site.embedder.texts.clear()
    for _ in range(3):
        assert follow_up(site.world) == (ocr_followup.IDLE_SEC, 0)
        assert tally(site) == first
    assert calls == []
    assert site.embedder.texts == []
