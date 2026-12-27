"""OCR の後追い: 結果から次の状態を決める規則と、進み具合のまとめ。"""
from __future__ import annotations

import pytest

from sherpa.ingest import ocr_followup_outcome as outcome
from sherpa.ingest.ocr_followup_summary import summarize

NOW = 1_000_000.0


def _decide(state, recovery=None, *, attempts=1, reason="why"):
    return outcome.decide(outcome.ended(state, reason), recovery or {}, attempts=attempts, now=NOW)


def test_done_ignores_recovery():
    assert _decide("done", {"state": "manual"}).status == "done"


@pytest.mark.parametrize("state", ["failed", "stale"])
def test_automatic_retry_is_finite(state):
    first, second, last = (_decide(state, attempts=n) for n in (1, 2, outcome.MAX_ATTEMPTS))
    assert (first.status, first.next_at) == ("pending", NOW + outcome.RETRY_DELAYS_SEC[0])
    assert (second.status, second.next_at) == ("pending", NOW + outcome.RETRY_DELAYS_SEC[1])
    assert last.status == "failed"


def test_held_waits_for_the_administrator():
    held = _decide("held", reason="capacity")
    assert (held.status, held.reason, held.next_at) == ("held", "capacity", None)


@pytest.mark.parametrize("attempts", [1, outcome.MAX_ATTEMPTS])
def test_excluded_document_is_held_without_retry(attempts):
    assert _decide("stale", reason="path_excluded", attempts=attempts) == outcome.Outcome("held", "path_excluded")
    assert "path_excluded" in outcome.DOCUMENT_REASONS


@pytest.mark.parametrize("state", ["stale", "failed"])
def test_excluded_document_that_may_have_been_sent_keeps_the_saved_result(state):
    result = outcome.ended(state, "path_excluded", sent=True)
    first, last = (outcome.decide(result, {}, attempts=n, now=NOW) for n in (1, outcome.MAX_ATTEMPTS))
    assert (first.status, first.saved_only, last.status) == ("pending", True, "failed")


@pytest.mark.parametrize("state", ["manual", "failed", "waiting"])
def test_excluded_document_does_not_hide_the_recovery_state(state):
    assert _decide("stale", {"state": state}, reason="path_excluded").status == state


@pytest.mark.parametrize("state", ["manual", "failed"])
def test_recovery_that_gave_up_is_not_retried(state):
    assert _decide("failed", {"state": state, "reason": "gave_up"}).status == state


def test_waiting_is_finite_and_never_immediate():
    waiting = _decide("held", {"state": "waiting", "next_at": NOW - 10})
    assert (waiting.status, waiting.next_at) == ("waiting", NOW + outcome.MIN_WAIT_SEC)
    assert _decide("held", {"state": "waiting"}, attempts=outcome.MAX_WAITS).status == "manual"


def test_transient_failure_is_rechecked_a_limited_number_of_times():
    def _recheck(attempts, *, sent=False):
        result = {**outcome.ended("held", "es_unavailable", sent=sent), "recheck": True}
        return outcome.decide(result, {}, attempts=attempts, now=NOW)

    found = [_recheck(n) for n in range(1, outcome.MAX_WAITS + 1)]
    assert [item.status for item in found] == ["waiting"] * (outcome.MAX_WAITS - 1) + ["manual"]
    assert [item.next_at - NOW for item in found[:6]] == [60, 300, 900, 1800, 3600, 3600]
    assert found[-1].reason == "es_unavailable"
    assert (_recheck(1).saved_only, _recheck(1, sent=True).saved_only) == (False, True)


@pytest.mark.parametrize("reason", [
    "bulk_failed", "meta_update_failed", "refresh_failed", "rollback_incomplete", "old_delete_failed"])
@pytest.mark.parametrize("recovery", [{}, {"state": "failed", "reason": "gave_up"}, {"state": "waiting", "next_at": NOW}])
@pytest.mark.parametrize("attempts", [1, outcome.MAX_ATTEMPTS])
def test_index_write_failure_stops_for_the_administrator(reason, recovery, attempts):
    result = outcome.checked({"state": "failed", "reason": reason, "indexed": 2, "bytes_added": 7, "sent": True})
    ended = outcome.decide(result, recovery, attempts=attempts, now=NOW)
    assert ended == outcome.Outcome("manual", reason, indexed=2, bytes_added=7)


@pytest.mark.parametrize("reason", ["bulk_errors", "verify_failed", "invalid_job", "unexpected_error"])
def test_document_failure_does_not_stop_the_others(reason):
    result = outcome.ended("failed", reason, sent=True)
    first, last = (outcome.decide(result, {}, attempts=n, now=NOW) for n in (1, outcome.MAX_ATTEMPTS))
    assert (first.status, first.saved_only, last.status) == ("pending", True, "failed")


def test_unknown_outcome_is_treated_as_sent():
    assert outcome.checked(None)["sent"] is True
    plain = outcome.checked({"state": "held", "reason": "index_stale", "indexed": 0, "bytes_added": 0})
    assert (plain["recheck"], plain["sent"]) == (False, False)


@pytest.mark.parametrize("result", [
    None, {}, {"state": "ok", "indexed": 1, "bytes_added": 1}, {"state": "done", "indexed": 1},
    {"state": "done", "indexed": True, "bytes_added": 0}])
def test_malformed_result_is_not_success(result):
    assert outcome.checked(result)["state"] == "failed"


def test_reason_keeps_only_codes():
    assert outcome.code("capacity_low") == "capacity_low"
    assert outcome.code("読み取った本文") == "unlisted_reason"
    assert outcome.code("https://host/path") == "unlisted_reason"


def _group(status, documents=1, *, reason=""):
    # 行の無い文書の組は LEFT JOIN の結果なので、理由も None になる
    return {"status": status, "reason": None if status is None else reason, "documents": documents}


def _summarize(groups, *, excluded=0, size=0, blocked=None):
    return summarize(groups, excluded=excluded, bytes_added=size, blocked=blocked)


def test_summary_counts_documents_without_rows():
    groups = [_group("done"), _group("failed", reason="x"), _group(None, 3)]
    expected = {"state": "pending", "reason": "", "pending": 3, "failed": 1, "done": 1, "bytes_added": 5}
    assert _summarize(groups, size=5) == expected
    assert _summarize(groups, size=5, excluded=2) == {**expected, "pending": 1}


def test_summary_shows_what_needs_attention():
    groups = [_group("manual", reason="gave_up"), _group("running")]
    view = _summarize(groups)
    assert (view["state"], view["reason"], view["pending"]) == ("manual", "gave_up", 2)
    blocked = _summarize(groups, blocked="embedding_deferred")
    assert (blocked["state"], blocked["reason"], blocked["pending"]) == ("held", "embedding_deferred", 2)


def test_summary_when_finished_or_empty():
    assert _summarize([_group("done")], blocked="embedding_deferred")["state"] == "done"
    assert _summarize([])["state"] == "none"
    assert _summarize([_group(None)], excluded=1)["state"] == "none"
