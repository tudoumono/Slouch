"""容量不足で止まった初回取り込みの再開（比較・条件の手入力・確認・受付後の表示）を、合成 API の応答と画面操作で確かめる。"""
from __future__ import annotations

from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest
from _ingest_ui import ACCEPTED, BUSY_ACTIONS, RUNNING_PROGRESS, _fulfill
from mock_api import WORLD_STATUS_RESP, install_api_mocks
from playwright.sync_api import expect

GIB = 1024 ** 3
FREE_GIB, RESERVE_GIB = 14, 10
STOP_REASON = "空き容量が足りないため、初回の取り込みを止めました。"
UNKNOWN_WARNING = "再利用できる件数を確認できません。"

STOPPED = {"ingest_active": False, "running_progress": None, "last_completed_at": None,
           "last_run_status": "failed", "last_failure_message": STOP_REASON}
RUNNING = {**STOPPED, "ingest_active": True, "running_progress": RUNNING_PROGRESS, "actions": BUSY_ACTIONS,
           "last_run_status": None, "last_failure_message": None}
COMPLETED = {**STOPPED, "last_completed_at": "2026-09-04T01:00:00+00:00",
             "last_run_status": None, "last_failure_message": None}


def _option(rows, dim, peak_gib):
    """`peak_gib` が None なら、見積もれなかった条件（数値は null・再開不可）。"""
    base = {"rows": rows, "dim": dim, "inputs": 1200, "free_bytes": FREE_GIB * GIB}
    if peak_gib is None:
        return {**base, "reused": None, "recompute": None, "peak_bytes": None, "final_bytes": None,
                "margin_bytes": None, "allowed": False, "warnings": [UNKNOWN_WARNING]}
    margin = FREE_GIB - RESERVE_GIB - peak_gib
    return {**base, "reused": 300, "recompute": 900, "peak_bytes": peak_gib * GIB, "final_bytes": (peak_gib - 1) * GIB,
            "margin_bytes": margin * GIB, "allowed": margin >= 0, "warnings": []}


# processed・remaining は「全件処理」と残る旧記録の形。ES 段の画面はこの値を使わない。
PLAN = {"eligible": True, "reason": STOP_REASON, "stage": "es_index", "processed": 1200, "remaining": 0,
        "rows": 10, "dim": 1024, "token": "plan-1",
        "options": [_option(10, 1024, 6), _option(20, 256, 5), _option(20, 128, None),
                    _option(50, 256, 3), _option(50, 128, 2)]}


def _plan_reusing(count, **changes):
    """現在の設定（先頭の条件）の照合結果を変えた計画。画面が取り直したことの目印にする。"""
    current, *others = PLAN["options"]
    return {**PLAN, **changes, "options": [{**current, "reused": count, "recompute": 1200 - count}, *others]}


def _open_stopped(page, web_base_url, plan=PLAN):
    """画面を開く。`status`・`plan`・`error`（(HTTP 状態, detail)）は途中で差し替えられる。POST は応答せずに `posts` へ溜める。"""
    live = SimpleNamespace(status=STOPPED, plan=plan, error=None, gets=[], posts=[])

    def handle_plan(route):
        if route.request.method == "POST":
            live.posts.append(route)
            return
        query = parse_qs(urlparse(route.request.url).query)
        asked = {key: int(values[0]) for key, values in query.items()}
        live.gets.append(asked)
        if live.error:
            _fulfill(route, {"detail": live.error[1]}, status=live.error[0])
            return
        requested = [_option(asked["rows"], asked["dim"], 3)] if asked else []
        _fulfill(route, {**live.plan, "options": [*live.plan["options"], *requested]})

    install_api_mocks(page)
    page.route("**/worlds/w1/status", lambda route: _fulfill(route, {**WORLD_STATUS_RESP, **live.status}))
    page.route("**/worlds/w1/resume-plan**", handle_plan)
    page.goto(f"{web_base_url}/ingest.html")
    return page.locator("#resume-plan"), live


def _wait_count(page, items, count):
    for _ in range(50):
        if len(items) >= count:
            break
        page.wait_for_timeout(100)
    assert len(items) == count


def _accept_dialogs(page):
    messages = []

    def accept(dialog):
        messages.append(dialog.message)
        dialog.accept()

    page.on("dialog", accept)
    return messages


def _row(box, rows, dim):
    return box.locator("#resume-options tr").filter(has_text=f"行数 {rows}・次元 {dim}")


def _pick(box, rows, dim):
    _row(box, rows, dim).get_by_role("button", name="選ぶ").click()


def _start_button(box):
    return box.get_by_role("button", name="この条件で再開")


def _expect_cells(row, texts):
    for i, text in enumerate(texts):
        expect(row.locator("td").nth(i)).to_have_text(text)


def test_compare_enter_condition_confirm_and_follow_resumed_run(page, web_base_url):
    box, live = _open_stopped(page, web_base_url)
    start, following = _start_button(box), box.locator("#resume-next")
    facts = box.locator("#resume-facts dd")
    expect(box).to_contain_text(STOP_REASON)
    expect(facts).to_have_text(["検索できるように登録", "300 件", "900 件", "行数 10・次元 1024"])
    expect(_row(box, 10, 1024)).to_contain_text("現在の設定")
    expect(_row(box, 10, 1024)).to_contain_text("容量が足りません")
    _expect_cells(_row(box, 50, 128), ["1,200 件", "300 件", "900 件", "2 GiB", "1 GiB", "14 GiB", "余裕 2 GiB"])
    _expect_cells(_row(box, 20, 128), ["1,200 件", "未確認", "未確認", "未確認", "未確認", "14 GiB", "未確認"])
    expect(_row(box, 20, 128)).to_contain_text(UNKNOWN_WARNING)
    expect(following).to_contain_text("不足 2 GiB")
    expect(start).to_be_disabled()

    _pick(box, 20, 128)
    expect(following).to_contain_text("必要な容量を確認できないため、再開できません")
    expect(start).to_be_disabled()
    _pick(box, 50, 128)
    expect(start).to_be_enabled()

    box.get_by_label("両方変える").check()
    box.locator("#resume-rows").fill("35")
    box.locator("#resume-dim").fill("192")
    expect(following).to_contain_text("まだ見積もっていません")
    expect(start).to_be_disabled()   # 直前に選んだ条件の見積もりで始めさせない
    live.plan = {**PLAN, "token": "plan-2"}
    box.get_by_role("button", name="この条件を見積もる").click()
    expect(_row(box, 35, 192)).to_contain_text("余裕 1 GiB")
    assert live.gets == [{}, {"rows": 35, "dim": 192}]
    expect(facts.nth(3)).to_have_text("行数 10・次元 1024")

    page.once("dialog", lambda dialog: dialog.dismiss())
    start.click()
    expect(start).to_be_enabled()
    page.wait_for_timeout(300)
    assert live.posts == []

    messages = _accept_dialogs(page)
    start.click()
    _wait_count(page, live.posts, 1)
    assert live.posts[0].request.post_data_json == {"rows": 35, "dim": 192, "token": "plan-2", "confirm_cost": True}
    for text in ("行数 35・次元 192", "再計算 900 件", "余裕 1 GiB", "品質が変わる", "料金"):
        assert text in messages[0]
    expect(page.locator("#list")).to_have_js_property("inert", True)   # 送信中に通常の取り込みを重ねない
    expect(start).to_be_disabled()
    start.click(force=True)
    page.wait_for_timeout(300)
    assert len(live.posts) == 1 and len(messages) == 1

    live.status = RUNNING
    _fulfill(live.posts[0], {"ok": True, "world_id": "w1", "run_id": 7, "note": ACCEPTED}, status=202)
    stat = page.locator('[data-stat="w1"]')
    expect(page.locator("#listmsg")).to_contain_text(ACCEPTED)
    expect(stat).to_contain_text("進行中の取り込み")
    expect(box).to_be_hidden()
    expect(page.locator("#list")).to_have_js_property("inert", False)

    live.status = COMPLETED
    expect(stat).not_to_contain_text("進行中の取り込み", timeout=10_000)   # 実行中の取り直しは 3 秒間隔
    last_success = stat.locator(".status-section").filter(has_text="最後に成功した取り込み")
    expect(last_success).to_be_visible()
    expect(last_success).not_to_contain_text("まだありません")
    expect(box).to_be_hidden()
    assert len(live.gets) == 2 and len(live.posts) == 1


@pytest.mark.parametrize("stage, matched, labels, counts", [
    ("es_index", {"reused": 0, "recompute": None},
     ["現在の設定で再利用できる入力", "再計算が必要な入力"], ["0 件", "未確認"]),
    ("other_stage", {}, ["処理済み", "残り"], ["1,200 件", "0 件"]),
])
def test_stop_counts_depend_on_stage(page, web_base_url, stage, matched, labels, counts):
    current, *others = PLAN["options"]
    box, _ = _open_stopped(page, web_base_url, plan={**PLAN, "stage": stage, "options": [{**current, **matched}, *others]})
    terms, values = box.locator("#resume-facts dt"), box.locator("#resume-facts dd")
    expect(values).to_have_count(4)
    for i, (label, count) in enumerate(zip(labels, counts), start=1):
        expect(terms.nth(i)).to_contain_text(label)
        expect(values.nth(i)).to_have_text(count)
    note = box.get_by_text("停止時の確定数ではありません")
    expect(note).to_have_count(1)
    expect(note).to_be_visible(visible=stage == "es_index")

    _pick(box, 50, 128)   # 条件の候補を選んでも、件数は現在の設定のまま
    for i, count in enumerate(counts, start=1):
        expect(values.nth(i)).to_have_text(count)


def test_shared_warning_is_shown_once_and_comparison_fits(page, web_base_url):
    """全条件に共通の長い注意は表の外に 1 回だけ出し、幅 1110 では横スクロールなしで条件を比べられる。"""
    shared = "容量は推定値です。ほかの処理が同じディスクを使うと、見積もりより多く必要になることがあります。" * 3
    options = [{**option, "warnings": [shared, *option["warnings"]]} for option in PLAN["options"]]
    page.set_viewport_size({"width": 1110, "height": 900})
    box, _ = _open_stopped(page, web_base_url, plan={**PLAN, "options": options})
    region, cautions = box.locator(".resume-table"), box.locator("#resume-cautions")
    expect(box.get_by_text(shared)).to_have_count(1)
    expect(cautions.get_by_text(shared)).to_be_visible()
    expect(cautions).to_contain_text("条件ごとの注意があります")
    expect(_row(box, 20, 128)).to_contain_text(UNKNOWN_WARNING)
    _pick(box, 50, 128)
    expect(_row(box, 50, 128).get_by_role("button", name="選択中")).to_be_visible()

    assert region.evaluate("e => e.scrollWidth <= e.clientWidth")
    assert region.bounding_box()["height"] < 600
    wrapped = region.evaluate("""e => [...e.querySelectorAll('tbody td:not(.resume-verdict)')].filter(cell => {
        const range = document.createRange();
        range.selectNodeContents(cell.querySelector('button') || cell);
        return new Set([...range.getClientRects()].map(r => Math.round(r.top))).size !== 1;
    }).map(cell => cell.textContent)""")
    assert wrapped == []

    page.set_viewport_size({"width": 700, "height": 900})
    assert region.evaluate("e => e.scrollWidth > e.clientWidth")
    assert box.evaluate("e => e.scrollWidth <= e.clientWidth")   # はみ出しは表の中だけに収める
    expect(cautions).to_be_visible()


@pytest.mark.parametrize("status, body, place, text, following", [
    (202, {"ok": True, "world_id": "w1", "run_id": 7, "note": ACCEPTED}, "#listmsg", ACCEPTED,
     "再開を受け付けました。始まらないときは"),
    (503, {"detail": "応答がありません"}, "#resume-error", "再開の受付結果を確認できません",
     "再開が始まっている可能性があります"),
])
def test_stale_stopped_status_after_sending_does_not_allow_second_start(
        page, web_base_url, status, body, place, text, following):
    """受付済み・受付結果が不明のどちらでも、状態がまだ「停止」のままの間は、token が変わってももう一度送らせない。"""
    box, live = _open_stopped(page, web_base_url)
    messages = _accept_dialogs(page)
    start = _start_button(box)
    _pick(box, 50, 128)
    start.click()
    _wait_count(page, live.posts, 1)

    live.plan = {**PLAN, "token": "plan-2"}
    _fulfill(live.posts[0], body, status=status)
    _wait_count(page, live.gets, 2)
    expect(page.locator(place)).to_contain_text(text)
    expect(box.locator("#resume-next")).to_contain_text(following)
    expect(start).to_be_disabled()
    start.click(force=True)
    page.wait_for_timeout(300)
    assert len(live.posts) == 1 and len(messages) == 1

    refresh = box.get_by_role("button", name="再開の情報を更新")
    live.plan = _plan_reusing(301, token="plan-3")
    refresh.click()
    expect(box.locator("#resume-facts dd").nth(1)).to_have_text("301 件")
    expect(start).to_be_disabled()   # 受付の直後は、手動で更新しても解除しない
    assert len(live.posts) == 1

    live.status = RUNNING
    refresh.click()
    expect(page.locator('[data-stat="w1"]')).to_contain_text("進行中の取り込み")
    expect(box).to_be_hidden()


@pytest.mark.parametrize("newer", ["plan", "running"])
def test_late_plan_response_does_not_replace_newer_state(page, web_base_url, newer):
    box, live = _open_stopped(page, web_base_url)
    processed = box.locator("#resume-facts dd").nth(1)
    expect(processed).to_have_text("300 件")
    held = []
    page.route("**/worlds/w1/resume-plan**", lambda route: route.fallback() if held else held.append(route))
    refresh = box.get_by_role("button", name="再開の情報を更新")
    refresh.click()
    _wait_count(page, held, 1)

    if newer == "plan":
        live.plan = _plan_reusing(700)
        refresh.click()   # 同じ状態の通知では取り直さないため、応答待ちの間も押せる更新ボタンを使う
    else:
        live.status = RUNNING
        page.evaluate("() => { loadStat('w1'); }")

    def expect_newer():
        if newer == "plan":
            expect(processed).to_have_text("700 件")
        else:
            expect(page.locator('[data-stat="w1"]')).to_contain_text("進行中の取り込み")
            expect(box).to_be_hidden()

    expect_newer()
    _fulfill(held[0], _plan_reusing(111))
    page.wait_for_timeout(300)
    expect_newer()


def test_repeated_same_status_keeps_pending_plan_and_entered_condition(page, web_base_url):
    """計画の応答を待つ間も条件を入力でき、同じ状態の通知が続いても問い合わせを重ねず、入力を消さない。"""
    box, live = _open_stopped(page, web_base_url)
    processed = box.locator("#resume-facts dd").nth(1)
    rows, dim = box.locator("#resume-rows"), box.locator("#resume-dim")
    refresh = box.get_by_role("button", name="再開の情報を更新")
    expect(processed).to_have_text("300 件")
    held = []
    page.route("**/worlds/w1/resume-plan**", lambda route: route.fallback() if held else held.append(route))
    refresh.click()
    _wait_count(page, held, 1)
    expect(box.locator("#resume-next")).to_contain_text("必要な容量を確認しています")
    expect(refresh).to_be_enabled()
    expect(_start_button(box)).to_be_disabled()

    box.get_by_label("両方変える").check()
    rows.fill("35")
    dim.fill("192")
    for _ in range(3):
        page.evaluate("() => loadStat('w1')")
    page.wait_for_timeout(300)
    assert live.gets == [{}]   # 保留中の 1 件のほかに、新しい問い合わせは無い

    _fulfill(held[0], _plan_reusing(400))
    expect(processed).to_have_text("400 件")
    page.evaluate("() => loadStat('w1')")
    page.wait_for_timeout(300)
    expect(rows).to_have_value("35")
    expect(dim).to_have_value("192")
    expect(box.get_by_label("両方変える")).to_be_checked()
    assert live.gets == [{}] and live.posts == []


def test_rejected_start_is_explained_and_next_try_uses_new_token(page, web_base_url):
    box, live = _open_stopped(page, web_base_url)
    _accept_dialogs(page)
    start, error = _start_button(box), box.locator("#resume-error")
    _pick(box, 50, 128)
    start.click()
    _wait_count(page, live.posts, 1)

    live.plan = {**PLAN, "token": "plan-2"}
    _fulfill(live.posts[0], {"detail": "状態が変わりました"}, status=409)
    _wait_count(page, live.gets, 2)
    expect(error).to_contain_text("再開できません: 状態が変わりました")
    expect(page.locator("#listmsg")).not_to_contain_text("受け付けました")
    expect(start).to_be_enabled()
    page.wait_for_timeout(300)
    assert len(live.posts) == 1   # 拒否されても自動では送り直さない

    start.click()
    _wait_count(page, live.posts, 2)
    expect(error).to_be_hidden()
    assert [route.request.post_data_json["token"] for route in live.posts] == ["plan-1", "plan-2"]
    assert live.posts[1].request.post_data_json["rows"] == 50


def test_plan_errors_keep_start_unavailable_until_refreshed(page, web_base_url):
    box, live = _open_stopped(page, web_base_url)
    start, options = _start_button(box), box.locator("#resume-options tr")
    expect(options).to_have_count(5)

    live.error = (422, "次元が大きすぎます")
    box.get_by_label("次元だけ変える").check()
    box.locator("#resume-dim").fill("9999")
    box.get_by_role("button", name="この条件を見積もる").click()
    expect(box.locator("#resume-error")).to_contain_text("この条件は見積もれません: 次元が大きすぎます")
    expect(options).to_have_count(5)   # 条件だけの拒否では、比較表を残す
    expect(start).to_be_disabled()

    live.error = (500, "boom")
    refresh = box.get_by_role("button", name="再開の情報を更新")
    refresh.click()
    expect(box).to_contain_text("再開の情報を取得できません: boom")
    expect(start).to_be_hidden()   # 有効か分からない古い計画では始めさせない

    live.error = None
    refresh.click()
    expect(box).to_contain_text(STOP_REASON)
    expect(box).not_to_contain_text("取得できません")
    expect(options).to_have_count(5)
    _pick(box, 50, 128)
    expect(start).to_be_enabled()
    assert live.posts == []


def test_ineligible_plan_shows_reason_without_start(page, web_base_url):
    reason = "容量不足以外の理由で止まっています"
    box, _ = _open_stopped(page, web_base_url, plan={
        **PLAN, "eligible": False, "reason": reason, "processed": None, "remaining": None, "token": "", "options": []})
    expect(box).to_contain_text(f"容量不足からの再開は行えません。理由: {reason}")
    expect(_start_button(box)).to_be_hidden()
