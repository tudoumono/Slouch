"""管理画面の進行中の件数表示と自動更新。"""
from __future__ import annotations

import re

import pytest
from test_admin_console_ui import _install_console

_COUNT, _REPORTED, _INDEXED, _SCANNED, _FAILED, _SYNCED = 3, 4, 5, 6, 7, 9
_PARTS = """const main = document.querySelector('#console > main');
  const box = main.querySelector('#screen .adm-box'), link = box.querySelector('a');"""
# 表の行の高さは完了時に変わるため、縦の位置は幅を持たせて比べる。
_READING = {
    "縦スクロール": ("main.scrollTop = 600", "main.scrollTop > 500"),
    "横スクロール": ("box.scrollLeft = 120", "box.scrollLeft === 120"),
    "フォーカス": ("link.focus()", "document.activeElement === link"),
}


def _progress(**fields):
    return {"stage": "es_index", "stage_label": "登録中", "done": 3, "total": 10,
            "updated_at": "2026-01-01T00:00:00Z", **fields}


def _step(done, total, **fields):
    return _progress(step_label="断片の登録", step_done=done, step_total=total, **fields)


def _status(progress, **fields):
    return {"label": "架空資料", "ingest_active": True, "running_progress": progress,
            "indexed": 900, "scanned": 950, "counts_as_of": "2026-01-01T00:00:00Z", **fields}


def _install_worlds(page, statuses):
    _install_console(page)

    def status(route):
        world = route.request.url.split("/worlds/")[1].split("/")[0]
        route.fulfill(json={"world_id": world, **statuses[world]})

    page.route("**/worlds", lambda route: route.fulfill(json={
        "worlds": [{"world_id": key, "label": value["label"]} for key, value in statuses.items()]}))
    page.route("**/worlds/*/status", status)


def _cell(page, label, column):
    return page.locator("#screen tbody tr").filter(has_text=label).first.locator("td").nth(column)


@pytest.mark.parametrize("screen", ["dashboard", "jobs"])
def test_running_count_follows_without_reload(page, web_base_url, screen):
    from playwright.sync_api import expect

    statuses = {"w1": _status(_step(120, 500))}
    _install_worlds(page, statuses)
    page.clock.install()
    page.goto(f"{web_base_url}/admin.html#{screen}")
    count, reported = _cell(page, "架空資料", _COUNT), _cell(page, "架空資料", _REPORTED)
    expect(count).to_have_text("120 / 500 件（残り 380 件）")
    expect(page.locator("#tools time")).to_contain_text("最終更新")
    for header in ("今の作業の件数", "進捗の最終報告", "利用可（前回集計）", "確認済み（前回集計）"):
        expect(page.locator("#screen th", has_text=header)).to_have_count(1)
    page.evaluate("window.notReloaded = true")

    latest = "2026-01-02T03:04:00Z"
    statuses["w1"] = _status(_step(480, 500, updated_at=latest))
    page.clock.fast_forward(31000)
    expect(count).to_have_text("480 / 500 件（残り 20 件）")
    expect(reported).to_have_text(page.evaluate("at => Sherpa.fmtDateTime(at)", latest))
    expect(_cell(page, "架空資料", _INDEXED)).to_have_text("900")
    expect(page.locator("#tools time")).to_contain_text("最終更新")

    statuses["w1"] = _status(None, ingest_active=False, last_run_status="published", indexed=1400)
    page.clock.fast_forward(31000)
    expect(_cell(page, "架空資料", _INDEXED)).to_have_text("1400")
    expect(count).to_have_text("—")
    expect(reported).to_have_text("—")
    assert page.evaluate("window.notReloaded") is True


def test_running_count_keeps_step_and_stage_units_apart(page, web_base_url):
    from playwright.sync_api import expect

    cases = {
        "開始直後": (_step(0, 500), "0 / 500 件（残り 500 件）"),
        "総数なし": (_step(7, None), "7 件処理済み（総数は未確定）"),
        "総数ゼロ": (_step(0, 0), "0 件処理済み（総数は未確定）"),
        "総数超過": (_step(12, 10), "12 件処理済み（総数は未確定）"),
        "親の件数": (_step(None, None), "工程全体 3 / 10 件（残り 7 件）"),
        "工程だけ": (_progress(), "3 / 10 件（残り 7 件）"),
        "件数なし": (_progress(done=None, total=None), "件数の報告なし"),
        "報告待ち": (None, "最初の報告待ち"),
    }
    statuses = {f"w{i}": _status(value, label=label) for i, (label, (value, _)) in enumerate(cases.items())}
    statuses["done"] = _status(_step(120, 500), label="終了済み", ingest_active=False)
    _install_worlds(page, statuses)
    page.goto(f"{web_base_url}/admin.html#jobs")
    for label, (_, text) in cases.items():
        expect(_cell(page, label, _COUNT)).to_have_text(text)
    expect(_cell(page, "報告待ち", _REPORTED)).to_have_text("報告なし")
    expect(_cell(page, "終了済み", _COUNT)).to_have_text("—")
    expect(_cell(page, "終了済み", _REPORTED)).to_have_text("—")


@pytest.mark.parametrize("screen", ["dashboard", "jobs"])
def test_missing_aggregate_is_not_shown_as_zero(page, web_base_url, screen):
    from playwright.sync_api import expect

    zero = {"ingest_active": False, "indexed": 0, "scanned": 0, "office_failed": 0}
    at = "2026-01-02T03:04:00Z"
    statuses = {
        "w1": _status(None, label="未集計の例", **zero, counts_as_of=None),
        "w2": _status(None, label="失敗記録の例", **zero, counts_as_of=None, failed_files={"total": 3, "items": []}),
        "w3": _status(None, label="失敗ゼロの例", **zero, counts_as_of=None, failed_files={"total": 0, "items": []}),
        "w4": _status(None, label="実測ゼロの例", **zero),
        "w5": _status(_step(1, 2, updated_at=at), label="日時の例", last_synced_at=at),
    }
    _install_worlds(page, statuses)
    page.goto(f"{web_base_url}/admin.html#{screen}")
    for label, counts, failures in (("未集計の例", "未計測", "未計測"), ("失敗記録の例", "未計測", "3"),
                                    ("失敗ゼロの例", "未計測", "0"), ("実測ゼロの例", "0", "0")):
        # 取得前の行も未計測と表示されるので、状態の取得が済んだことを先に確かめる。
        expect(_cell(page, label, 1)).to_have_text("記録なし")
        expect(_cell(page, label, _INDEXED)).to_have_text(counts)
        expect(_cell(page, label, _SCANNED)).to_have_text(counts)
        expect(_cell(page, label, _FAILED)).to_have_text(failures)
        expect(_cell(page, label, _SYNCED)).to_have_text("未計測")
    shown = page.evaluate("at => Sherpa.fmtDateTime(at)", at)
    expect(_cell(page, "日時の例", _REPORTED)).to_have_text(shown)
    expect(_cell(page, "日時の例", _SYNCED)).to_have_text(shown)


@pytest.mark.parametrize("reading", list(_READING))
def test_refresh_keeps_reading_position_until_released(page, web_base_url, reading):
    from playwright.sync_api import expect

    statuses = {"w1": _status(_step(120, 500))}
    _install_worlds(page, statuses)
    page.route("**/ingest/runs?*", lambda route: route.fulfill(json={"runs": [
        {"id": i, "status": "failed", "created_at": "2026-01-01T00:00:00Z", "failure_message": f"架空の失敗 {i}"}
        for i in range(1, 61)]}))
    page.set_viewport_size({"width": 1000, "height": 700})
    page.clock.install()
    page.goto(f"{web_base_url}/admin.html#jobs")
    updated, count = page.locator("#tools time"), _cell(page, "架空資料", _COUNT)
    expect(updated).to_contain_text("最終更新")
    page.locator("#screen tr", has_text="架空の失敗 60").evaluate("el => { window.keptRow = el; }")
    move, kept = _READING[reading]
    page.evaluate(f"() => {{ {_PARTS} {move}; }}")

    def expect_kept():
        assert page.evaluate(f"() => {{ {_PARTS} return {kept}; }}") is True
        assert page.evaluate("window.keptRow.isConnected") is True

    def next_refresh():
        before = updated.text_content()
        page.clock.fast_forward(31000)
        expect(updated).not_to_have_text(before)

    expect_kept()
    statuses["w1"] = _status(_step(300, 500))
    next_refresh()
    expect(count).to_have_text("300 / 500 件（残り 200 件）")
    expect(updated).to_contain_text("閲覧中")
    expect_kept()

    statuses["w1"] = _status(None, ingest_active=False, last_run_status="published", indexed=1400)
    next_refresh()
    expect(count).to_have_text("—")
    expect(_cell(page, "架空資料", _INDEXED)).to_have_text("1400")
    expect_kept()

    page.evaluate(f"() => {{ {_PARTS} main.scrollTop = 0; box.scrollLeft = 0; link.blur(); }}")
    next_refresh()
    expect(updated).to_have_text(re.compile(r"^最終更新 [\d:]+$"))
    assert page.evaluate("window.keptRow.isConnected") is False


def test_filter_survives_refresh_failure_and_recovery(page, web_base_url):
    from playwright.sync_api import expect

    failed = {"total": 2, "items": [
        {"doc": "a/report.xlsx", "stage": "conversion", "reason": "unavailable"},
        {"doc": "b/note.doc", "stage": "conversion", "reason": "unavailable"}]}
    statuses = {"w1": _status(_step(120, 500), failed_files=failed)}
    _install_worlds(page, statuses)
    page.clock.install()
    page.goto(f"{web_base_url}/admin.html#jobs")
    updated = page.locator("#tools time")
    expect(updated).to_contain_text("最終更新")
    search = page.get_by_role("searchbox", name="失敗を絞り込む")
    search.fill("xlsx")
    results, count = page.locator("[data-results]"), _cell(page, "架空資料", _COUNT)

    def expect_filter_kept():
        expect(search).to_have_value("xlsx")
        expect(search).to_be_focused()
        expect(results).to_contain_text("report.xlsx")
        expect(results).not_to_contain_text("note.doc")

    statuses["w1"] = _status(_step(300, 500), failed_files=failed)
    page.clock.fast_forward(31000)
    expect(count).to_have_text("300 / 500 件（残り 200 件）")
    expect(updated).to_contain_text("絞り込み中")
    expect_filter_kept()

    def unavailable(route):
        route.fulfill(status=503, json={"detail": "取得失敗"})

    page.route("**/worlds", unavailable)
    page.clock.fast_forward(31000)
    expect(updated).to_contain_text("自動更新できませんでした")
    expect(count).to_have_text("300 / 500 件（残り 200 件）")
    expect_filter_kept()

    page.unroute("**/worlds", unavailable)
    statuses["w1"] = _status(_step(450, 500), failed_files=failed)
    page.clock.fast_forward(31000)
    expect(count).to_have_text("450 / 500 件（残り 50 件）")
    expect(updated).to_contain_text("最終更新")
    expect_filter_kept()
