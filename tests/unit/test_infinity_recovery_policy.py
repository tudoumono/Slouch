"""Infinity の復旧の状態遷移と上限（通信・保存・時計なし）。"""
import json

import pytest

from sherpa import infinity_recovery_policy as policy
from sherpa.embed_request import EmbedFailure

NOW = 1_000_000
DOWN = EmbedFailure("http", status=503, error_type="HTTPError")


def test_interval_doubles_from_30_to_900():
    assert [policy.interval(n) for n in range(1, 8)] == [30, 60, 120, 240, 480, 900, 900]


def test_begin_reserves_check_and_wait_before_they_happen():
    data = policy.begin({}, DOWN, NOW)
    assert policy.view(data) == {"state": "waiting", "reason": "http_503", "first_reason": "http_503",
                                 "last_reason": "http_503", "limit": None, "consecutive": 1, "total_checks": 1,
                                 "wait_seconds": 30, "resumes": 0, "next_at": NOW + 30}
    assert policy.origin_of(json.loads(json.dumps(data))) == DOWN


@pytest.mark.parametrize(("counts", "limit"), [
    ({"consecutive": 12}, "consecutive"),
    ({"total_checks": 36}, "total_checks"),
    ({"wait_seconds": 6 * 3600 - 59}, "wait_seconds"),
    ({"resumes": 6}, "resumes"),
])
def test_exceeding_any_limit_waits_for_a_person_and_keeps_the_origin(counts, limit):
    data = policy.reserve({**policy.begin({}, DOWN, NOW), **counts}, NOW)
    assert (data["state"], data["limit"], data["reason"], data["next_at"]) == ("manual", limit, "http_503", None)
    assert policy.origin_of(data) == DOWN
    assert policy.action(data, NOW + 10 ** 6) == "blocked"


@pytest.mark.parametrize("counts", [{"consecutive": 11}, {"total_checks": 35}, {"wait_seconds": 6 * 3600 - 900},
                                    {"resumes": 5}])
def test_the_last_allowed_check_is_reserved(counts):
    assert policy.reserve({**policy.begin({}, DOWN, NOW), **counts}, NOW)["state"] == "waiting"


def test_action_follows_the_reservation_and_the_claim():
    data = policy.begin({}, DOWN, NOW)
    assert policy.action({}, NOW) == "open"
    assert policy.action(data, NOW + 29) == "wait"
    assert policy.action(data, NOW + 30) == "probe"
    claimed = policy.claim(data, "t", NOW + 30)
    assert policy.action(claimed, NOW + 31) == "busy"
    assert policy.action(claimed, NOW + 30 + policy.LEASE_SECONDS) == "lost"


def test_a_clock_set_back_does_not_extend_the_wait():
    assert policy.action(policy.begin({}, DOWN, NOW), NOW - 86400) == "probe"


def test_settle_counts_the_resume_and_separates_the_blocking_cause():
    claimed = policy.claim(policy.begin({}, DOWN, NOW), "t", NOW + 30)
    ok = policy.settle(claimed, "ok", None, NOW + 31)
    assert (ok["state"], ok["resumes"], policy.action(ok, NOW + 31)) == ("recovered", 1, "open")
    again = policy.begin(ok, DOWN, NOW + 40)
    assert (again["consecutive"], again["total_checks"], again["wait_seconds"]) == (1, 2, 60)
    fatal = policy.settle(claimed, "fatal", "http_401", NOW + 31)
    assert (fatal["state"], fatal["reason"], policy.origin_of(fatal)) == ("failed", "http_401", DOWN)


def manual(**counts):
    return policy.reserve({**policy.begin({}, DOWN, NOW), "consecutive": policy.MAX_CONSECUTIVE, **counts}, NOW)


def test_a_manual_check_is_allowed_once_and_adds_to_the_totals():
    before = manual(total_checks=36, wait_seconds=7230)
    data = policy.allow_manual_check(before, NOW)
    assert (data["state"], data["total_checks"], data["wait_seconds"]) == ("waiting", 37, 7230)
    assert policy.action(data, NOW) == "probe"
    assert policy.allow_manual_check(data, NOW + 3600) is None


@pytest.mark.parametrize("end", [
    lambda claimed: policy.settle(claimed, "transient", "transport", NOW + 1),
    lambda claimed: policy.reserve(claimed, NOW + policy.LEASE_SECONDS)])
def test_a_manual_check_that_fails_or_is_lost_returns_to_manual(end):
    # 上限に余りがあっても、自動の確認へは戻らない
    data = end(policy.claim(policy.allow_manual_check(manual(total_checks=1), NOW), "t", NOW))
    assert (data["state"], data["next_at"], data["reason"], data["total_checks"]) == ("manual", None, "http_503", 2)
    assert policy.origin_of(data) == DOWN
    assert policy.allow_manual_check(data, NOW + policy.MANUAL_INTERVAL - 1) is None
    assert policy.allow_manual_check(data, NOW + policy.MANUAL_INTERVAL)["total_checks"] == 3


def test_only_a_manual_state_accepts_a_manual_check():
    waiting = policy.begin({}, DOWN, NOW)
    for data in ({}, waiting, policy.settle(waiting, "ok", None, NOW), policy.settle(waiting, "fatal", "http_401", NOW)):
        assert policy.allow_manual_check(data, NOW) is None


LIMIT = policy.MAX_ELAPSED_SECONDS


def outcome(data):
    return data["state"], data.get("limit")


def test_waiting_past_the_elapsed_limit_becomes_manual_without_another_check():
    data = policy.begin({}, DOWN, NOW)
    assert policy.refresh(data, NOW + LIMIT)["state"] == "waiting"
    late = policy.refresh(data, NOW + LIMIT + 1)
    assert outcome(late) == ("manual", "elapsed_seconds")
    assert (late["reason"], late["next_at"], late["total_checks"]) == ("http_503", None, 1)
    assert policy.origin_of(late) == DOWN and policy.action(late, NOW + LIMIT + 1) == "blocked"


def test_a_check_that_would_start_after_the_elapsed_limit_is_not_reserved():
    data = policy.begin({}, DOWN, NOW)
    assert policy.reserve({**data, "elapsed_seconds": LIMIT - 60}, NOW)["state"] == "waiting"
    assert outcome(policy.reserve({**data, "elapsed_seconds": LIMIT - 59}, NOW)) == ("manual", "elapsed_seconds")


def test_a_recovered_job_stays_open_but_a_new_failure_gets_no_new_time():
    recovered = policy.settle(policy.begin({}, DOWN, NOW), "ok", None, NOW + 31)
    late = NOW + LIMIT + 1
    data = policy.refresh(recovered, late)
    assert policy.action(data, late) == "open"
    assert outcome(policy.begin(data, DOWN, late)) == ("manual", "elapsed_seconds")
    assert outcome(policy.begin(recovered, DOWN, late)) == ("manual", "elapsed_seconds")


def test_a_clock_set_back_keeps_the_elapsed_time():
    data = policy.refresh(policy.begin({}, DOWN, NOW), NOW + LIMIT - 100)
    back = NOW - 86400
    data = policy.refresh(data, back)
    assert (data["state"], data["elapsed_seconds"]) == ("waiting", LIMIT - 100)
    assert outcome(policy.refresh(data, back + 101)) == ("manual", "elapsed_seconds")


def test_small_time_differences_are_not_recorded_but_still_count_against_the_limit():
    data = policy.begin({}, DOWN, NOW)
    assert policy.refresh(data, NOW + 59) is data and policy.refresh(data, NOW - 59) is data
    assert policy.refresh({}, NOW) == {}
    assert policy.refresh({**data, "elapsed_seconds": LIMIT}, NOW + 1)["state"] == "manual"


@pytest.mark.parametrize(("verdict", "expected"), [
    ("ok", ("manual", "http_503")), ("transient", ("manual", "http_503")), ("fatal", ("failed", "http_401"))])
def test_a_check_that_crosses_the_elapsed_limit_does_not_resume(verdict, expected):
    started = NOW + LIMIT - 10
    claimed = policy.claim(policy.refresh(policy.begin({}, DOWN, NOW), started), "t", started)
    late = policy.refresh(claimed, started + 11)
    assert (late["claim"], policy.action(late, started + 11)) == ("t", "busy")
    done = policy.settle(late, verdict, "http_401" if verdict == "fatal" else None, started + 12)
    assert (done["state"], done["reason"]) == expected and policy.generation(done) == 0
    # 確認したプロセスが消えていれば、期限の後に手動待ちになる
    assert outcome(policy.refresh(late, started + policy.LEASE_SECONDS)) == ("manual", "elapsed_seconds")


def test_a_manual_check_is_allowed_after_the_elapsed_limit_without_new_time():
    late = NOW + LIMIT + 1
    allowed = policy.allow_manual_check(policy.refresh(policy.begin({}, DOWN, NOW), late), late)
    assert policy.action(policy.refresh(allowed, late + 3600), late + 3600) == "probe"
    recovered = policy.settle(policy.claim(allowed, "t", late), "ok", None, late + 1)
    assert policy.action(policy.refresh(recovered, late + 2), late + 2) == "open"
    assert outcome(policy.begin(recovered, DOWN, late + 3)) == ("manual", "elapsed_seconds")


def test_a_record_without_the_elapsed_time_is_measured_from_its_reservation():
    data = policy.begin({}, DOWN, NOW)
    del data["elapsed_at"], data["elapsed_seconds"]
    assert policy.refresh(data, NOW + 30)["elapsed_seconds"] == 30
    assert policy.refresh(data, NOW + LIMIT)["state"] == "waiting"
    assert outcome(policy.refresh(data, NOW + LIMIT + 1)) == ("manual", "elapsed_seconds")


def test_release_keeps_the_reservation():
    data = policy.begin({}, DOWN, NOW)
    released = policy.release(policy.claim(data, "t", NOW + 30))
    assert policy.view(released) == policy.view(data)
    assert policy.action(released, NOW + 30) == "probe"


def test_view_is_empty_without_a_record_and_hides_internal_fields():
    assert policy.view({}) == {}
    assert set(policy.view(policy.begin({}, DOWN, NOW))) == {
        "state", "reason", "first_reason", "last_reason", "limit", "consecutive", "total_checks", "wait_seconds",
        "resumes", "next_at"}


def causes(data):
    shown = policy.view(data)
    return shown["state"], shown["first_reason"], shown["last_reason"], shown["limit"]


def test_view_separates_the_first_and_the_last_cause():
    data = policy.settle(policy.begin({}, DOWN, NOW), "transient", "timeout", NOW + 31)
    assert causes(data) == ("waiting", "http_503", "timeout", None)
    assert causes(policy.settle(data, "fatal", "http_401", NOW + 92)) == ("failed", "http_503", "http_401", None)
    recovered = policy.settle(data, "ok", None, NOW + 92)
    assert causes(recovered) == ("recovered", "http_503", "timeout", None)
    again = policy.begin(recovered, EmbedFailure("timeout"), NOW + 100)
    assert causes(again) == ("waiting", "timeout", "timeout", None)


def test_view_shows_the_limit_only_while_waiting_for_a_person():
    data = policy.settle({**policy.begin({}, DOWN, NOW), "total_checks": 36}, "transient", "transport", NOW + 31)
    assert causes(data) == ("manual", "http_503", "transport", "total_checks")
    allowed = policy.allow_manual_check(data, NOW + 100)
    assert causes(allowed) == ("waiting", "http_503", "transport", None)
    assert causes(policy.settle(allowed, "transient", "timeout", NOW + 101)) == (
        "manual", "http_503", "timeout", "total_checks")
    assert causes(policy.settle(allowed, "fatal", "http_401", NOW + 101)) == ("failed", "http_503", "http_401", None)


def test_view_says_unknown_when_the_record_lacks_the_cause_or_the_limit():
    old = manual()
    del old["last_reason"], old["limit"]
    assert causes(old) == ("manual", "http_503", "unknown", "unknown")
    failed = policy.settle(policy.begin({}, DOWN, NOW), "fatal", "http_401", NOW + 31)
    del failed["last_reason"]
    assert causes(failed) == ("failed", "http_503", "http_401", None)
    assert causes(policy.settle(policy.begin({}, DOWN, NOW), "transient", None, NOW + 31))[2] == "unknown"
