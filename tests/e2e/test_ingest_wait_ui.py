"""開始待ちとフォルダ確認中の表示: 件数・最後の報告からの時間・長引いたときの案内を、登録フォルダと処理状況の画面で確かめる。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from _ingest_ui import BUSY_ACTIONS, _open, _route_json
from mock_api import WORLD_STATUS_RESP
from playwright.sync_api import expect
from test_admin_progress_live import _COUNT, _REPORTED, _cell, _install_worlds, _status

NOW = datetime(2026, 1, 5, 3, 0, tzinfo=timezone.utc)
STATE, STAGE = 1, 2
POLL_MS = 3500       # 登録フォルダの確認の間隔（3 秒）より少し長い
SCAN_HINT = "共有フォルダの応答待ちなどの可能性があります"
START_HINT = "ほかの処理の終了待ちなどの可能性があります"
SOURCE_UNCONFIRMED = "共有フォルダへの接続を確認できません。応答待ちの可能性があります"


def _at(age_sec):
    return (NOW - timedelta(seconds=age_sec)).isoformat()


def _scanning(done, age_sec, **fields):
    return {"stage": "scanning", "stage_label": "フォルダを確認中", "done": done, "total": None,
            "updated_at": _at(age_sec), **fields}


def _accepted(age_sec):
    return {"stage": "accepted", "stage_label": "受け付けました", "done": None, "total": None,
            "updated_at": _at(age_sec)}


def _running(progress):
    return {"running_progress": progress, "ingest_active": True, "actions": BUSY_ACTIONS}


def _meter(page):
    return page.locator('[data-stat="w1"] .active-run .ui-progress')


def _shown_at(page, value):
    return page.evaluate("at => Sherpa.fmtDateTime(at)", value)


@pytest.mark.parametrize("done,count,age_sec,span,slow", [
    (0, "確認済み 0 件", 30, "30秒前", False),
    (1500, "確認済み 1,500 件", 599, "9分前", False),
    (1500, "確認済み 1,500 件", 600, "10分前", True),
    (None, "確認済みの件数はまだ報告がありません", 7500, "2時間5分前", True),
], ids=["zero", "before_limit", "at_limit", "never_counted"])
def test_scan_shows_count_and_time_since_last_report(page, web_base_url, done, count, age_sec, span, slow):
    page.clock.set_fixed_time(NOW)
    progress = _scanning(done, age_sec)
    _open(page, web_base_url, status=_running(progress))
    meter = _meter(page)
    expect(meter).to_contain_text("フォルダを確認中")
    expect(meter).to_contain_text(count)
    expect(meter).to_contain_text(f"最終進捗 {_shown_at(page, progress['updated_at'])}（{span}）")
    if slow:
        expect(meter).to_contain_text(SCAN_HINT)
        expect(meter).to_contain_text("「登録フォルダ」")
        expect(meter).to_contain_text("「処理状況の詳細確認」")
    else:
        expect(meter).not_to_contain_text("可能性")
    if done is None:
        expect(meter).not_to_contain_text("0 件")


@pytest.mark.parametrize("age_sec,span,slow", [(30, "30秒経過", False), (599, "9分経過", False), (600, "10分経過", True)])
def test_accepted_is_shown_as_waiting_to_start(page, web_base_url, age_sec, span, slow):
    page.clock.set_fixed_time(NOW)
    progress = _accepted(age_sec)
    _open(page, web_base_url, status=_running(progress))
    meter = _meter(page)
    expect(meter).to_contain_text("受付済み・開始待ち")
    expect(meter).to_contain_text("開始の報告待ち")
    expect(meter).not_to_contain_text("始まっていません")
    expect(meter).to_contain_text(f"受付 {_shown_at(page, progress['updated_at'])}（{span}）")
    expect(meter).not_to_contain_text("フォルダを確認中")
    expect(page.locator(".active-run .step")).to_have_count(0)
    if slow:
        expect(meter).to_contain_text(START_HINT)
        expect(meter).to_contain_text("「処理状況の詳細確認」")
    else:
        expect(meter).not_to_contain_text("可能性")


def test_scan_without_report_time_does_not_invent_elapsed(page, web_base_url):
    page.clock.set_fixed_time(NOW)
    _open(page, web_base_url, status=_running(_scanning(500, 0, updated_at=None)))
    meter = _meter(page)
    expect(meter).to_contain_text("確認済み 500 件")
    expect(meter).to_contain_text("最終進捗の時刻の記録なし")
    expect(meter).not_to_contain_text("秒前")
    expect(meter).not_to_contain_text("可能性")


@pytest.mark.parametrize("total,shown,hidden", [
    (None, "確認済み 0 件（総数は未確定）", "今の作業の残り"),
    (10, "今の作業の残り 10 件", "総数は未確定"),
], ids=["without_total", "with_total"])
def test_scan_step_uses_its_own_count(page, web_base_url, total, shown, hidden):
    page.clock.set_fixed_time(NOW)
    _open(page, web_base_url, status=_running(_scanning(
        1500, 30, step_label="圧縮ファイルの中身を確認しています", step_done=0, step_total=total)))
    meter = _meter(page)
    expect(meter).to_contain_text("圧縮ファイルの中身を確認しています")
    expect(meter).to_contain_text(shown)
    expect(meter).not_to_contain_text(hidden)


@pytest.mark.parametrize("done,shown", [
    (0, "工程全体 確認済み 0 件（総数は未確定）"),
    (1500, "工程全体 確認済み 1,500 件（総数は未確定）"),
    (None, "確認済みの件数はまだ報告がありません"),
], ids=["zero", "counted", "never_counted"])
def test_scan_step_without_count_shows_stage_count(page, web_base_url, done, shown):
    page.clock.set_fixed_time(NOW)
    _open(page, web_base_url, status=_running(_scanning(done, 30, step_label="架空の作業", step_done=None, step_total=None)))
    meter = _meter(page)
    expect(meter).to_contain_text("架空の作業")
    expect(meter).to_contain_text(shown)


@pytest.mark.parametrize("progress,shown", [
    (_scanning(1500, 30), "確認済み 1,500 件"),
    (_accepted(30), "開始の報告待ち"),
    (None, "最初の進捗を待っています"),
], ids=["scanning", "accepted", "no_report"])
def test_unconfirmed_source_while_running_keeps_progress(page, web_base_url, progress, shown):
    page.clock.set_fixed_time(NOW)
    _open(page, web_base_url, status={**_running(progress), "source_reachable": False})
    row = page.locator('[data-stat="w1"]')
    expect(row).to_contain_text(SOURCE_UNCONFIRMED)
    expect(row).not_to_contain_text("接続できません")
    expect(_meter(page)).to_contain_text(shown)
    if progress:
        expect(_meter(page)).to_contain_text(_shown_at(page, progress["updated_at"]))


def test_source_notice_follows_recovery_and_end_of_run(page, web_base_url):
    page.clock.install(time=NOW)
    running = _running(_scanning(1500, 30))
    _open(page, web_base_url, status={**running, "source_reachable": False})
    row = page.locator('[data-stat="w1"]')
    expect(row).to_contain_text(SOURCE_UNCONFIRMED)

    _route_json(page, "**/worlds/w1/status", {**WORLD_STATUS_RESP, **running})
    page.clock.fast_forward(POLL_MS)
    expect(row).not_to_contain_text(SOURCE_UNCONFIRMED)
    expect(_meter(page)).to_contain_text("確認済み 1,500 件")

    _route_json(page, "**/worlds/w1/status", {**WORLD_STATUS_RESP, "source_reachable": False})
    page.clock.fast_forward(POLL_MS)
    expect(row).to_contain_text("参照元フォルダに接続できません")
    expect(row).not_to_contain_text(SOURCE_UNCONFIRMED)


@pytest.mark.parametrize("screen", ["dashboard", "jobs"])
def test_admin_tables_do_not_assert_unreachable_while_running(page, web_base_url, screen):
    page.clock.set_fixed_time(NOW)
    progress = _scanning(1500, 30)
    offline = "参照元に接続できません（最終記録を表示）"
    _install_worlds(page, {
        "w0": _status(progress, label="稼働中の例", source_reachable=False),
        "w1": _status(None, label="停止中の例", source_reachable=False, ingest_active=False),
    })
    page.goto(f"{web_base_url}/admin.html#{screen}")
    expect(_cell(page, "稼働中の例", STATE)).to_have_text(f"処理中 ・ {SOURCE_UNCONFIRMED}")
    expect(_cell(page, "稼働中の例", _COUNT)).to_have_text("確認済み 1,500 件（総数は未確定）")
    expect(_cell(page, "稼働中の例", _REPORTED)).to_contain_text(_shown_at(page, progress["updated_at"]))
    expect(_cell(page, "停止中の例", STATE)).to_have_text(offline)
    if screen == "dashboard":
        issues = page.locator("#screen .adm-alert li")
        expect(issues.filter(has_text="稼働中の例")).to_have_text(f"稼働中の例 — {SOURCE_UNCONFIRMED}")
        expect(issues.filter(has_text="停止中の例")).to_have_text(f"停止中の例 — {offline}")


def test_stalled_scan_keeps_report_time_and_recovers_without_extra_requests(page, web_base_url):
    """自動更新のたびに経過だけが進み、最後の報告の時刻は残る。報告が再開すると案内が消える。確認の回数は増えない。"""
    page.clock.install(time=NOW)
    stalled = _scanning(500, 595)
    _open(page, web_base_url, status=_running(stalled))
    meter = _meter(page)
    reported = f"最終進捗 {_shown_at(page, stalled['updated_at'])}"
    expect(meter).to_contain_text(reported)
    page.wait_for_timeout(500)   # 開いた直後の読み込みが終わってから数える

    requests = []
    page.on("request", lambda r: requests.append(r.url) if r.url.endswith("/worlds/w1/status") else None)
    page.clock.fast_forward(POLL_MS)
    page.wait_for_timeout(200)
    assert len(requests) == 1
    page.clock.fast_forward(POLL_MS)
    expect(meter).to_contain_text(SCAN_HINT)
    expect(meter).to_contain_text(reported)

    _route_json(page, "**/worlds/w1/status", {**WORLD_STATUS_RESP, **_running(_scanning(1000, -7))})
    page.clock.fast_forward(POLL_MS)
    expect(meter).to_contain_text("確認済み 1,000 件")
    expect(meter).not_to_contain_text("可能性")


@pytest.mark.parametrize("screen", ["dashboard", "jobs"])
def test_admin_tables_tell_waiting_and_scanning_apart(page, web_base_url, screen):
    page.clock.set_fixed_time(NOW)
    cases = {
        "受付直後": (_accepted(30), "開始待ち", "開始の報告待ち", "30秒経過", None),
        "受付長時間": (_accepted(600), "開始待ち", "開始の報告待ち", "10分経過", START_HINT),
        "走査開始": (_scanning(0, 30), "処理中", "確認済み 0 件（総数は未確定）", "30秒前", None),
        "走査小段": (_scanning(1500, 30, step_label="架空の作業"), "処理中",
                 "工程全体 確認済み 1,500 件（総数は未確定）", "30秒前", None),
        "走査停滞": (_scanning(1500, 600), "処理中", "確認済み 1,500 件（総数は未確定）", "10分前", SCAN_HINT),
    }
    _install_worlds(page, {f"w{i}": _status(case[0], label=label) for i, (label, case) in enumerate(cases.items())})
    page.goto(f"{web_base_url}/admin.html#{screen}")
    for label, (progress, state, count, span, hint) in cases.items():
        expect(_cell(page, label, STATE)).to_have_text(state)
        expect(_cell(page, label, _COUNT)).to_have_text(count)
        expect(_cell(page, label, _REPORTED)).to_contain_text(_shown_at(page, progress["updated_at"]))
        expect(_cell(page, label, _REPORTED)).to_contain_text(span)
        if hint:
            expect(_cell(page, label, STAGE)).to_contain_text(hint)
        else:
            expect(_cell(page, label, STAGE)).not_to_contain_text("可能性")
