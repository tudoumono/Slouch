"""OCR の後追い: 保留の理由の選び方（対象外のパスだけなら再開操作は要らない）。"""
from __future__ import annotations

import pytest

from sherpa.ingest.ocr_followup_summary import summarize


def _group(status, documents=1, *, reason=""):
    return {"status": status, "reason": reason, "documents": documents}


def _summarize(groups, *, blocked=None):
    return summarize(groups, excluded=0, bytes_added=0, blocked=blocked)


def test_only_path_excluded_is_reported_as_such():
    view = _summarize([_group("held", 3, reason="path_excluded"), _group("done", 2)])
    assert view == {
        "state": "held", "reason": "path_excluded", "pending": 3, "failed": 0, "done": 2, "bytes_added": 0}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("others", "expected"), [
    ([("capacity", 1)], "capacity"),
    ([("capacity", 1), ("index_stale", 2)], "index_stale"),
    ([("", 1)], ""),
    ([(None, 1)], ""),
    ([("", 5), ("capacity", 1)], "capacity"),
])
def test_path_excluded_never_hides_other_holds(others, expected, reverse):
    groups = [_group("held", 100, reason="path_excluded")]
    groups += [_group("held", documents, reason=reason) for reason, documents in others]
    view = _summarize(reversed(groups) if reverse else groups)
    assert (view["state"], view["reason"]) == ("held", expected)
    assert view["pending"] == 100 + sum(documents for _, documents in others)


@pytest.mark.parametrize("reason", ["", None])
def test_held_without_reason_stays_empty(reason):
    view = _summarize([_group("held", reason=reason)])
    assert (view["state"], view["reason"]) == ("held", "")


@pytest.mark.parametrize("status", ["manual", "running", "waiting", "pending"])
def test_states_before_held_keep_their_order(status):
    view = _summarize([_group("held", 100, reason="path_excluded"), _group(status, reason="why")])
    assert (view["state"], view["reason"], view["pending"]) == (status, "why", 101)


def test_held_still_comes_before_failed():
    view = _summarize([_group("held", reason="path_excluded"), _group("failed", 100, reason="why")])
    assert (view["state"], view["reason"], view["failed"]) == ("held", "path_excluded", 100)


def test_other_states_still_show_the_most_common_reason():
    groups = [_group("failed", 1, reason="why"), _group("failed", 2, reason="path_excluded")]
    assert _summarize(groups)["reason"] == "path_excluded"


def test_blocked_still_overrides_path_excluded():
    view = _summarize([_group("held", reason="path_excluded")], blocked="embedding_deferred")
    assert (view["state"], view["reason"]) == ("held", "embedding_deferred")
