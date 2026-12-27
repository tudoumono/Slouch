"""無人運用の状態表示（Infinity の復旧待ち・OCR で読めた文字の追加埋め込み）を、合成 API の応答と画面操作で確かめる。"""
from __future__ import annotations

import re

import pytest
from _ingest_ui import _fulfill
from mock_api import WORLD_STATUS_RESP, install_api_mocks
from playwright.sync_api import expect

RETRY_URL = "**/worlds/w1/ocr-followup/retry"
WAITING = {"available": True, "state": "waiting", "first_reason": "http_503", "last_reason": "timeout",
           "limit": None, "total_checks": 3, "resumes": 0, "next_at": 1_800_000_000, "guidance": None}
MANUAL = {**WAITING, "state": "manual", "limit": "total_checks", "total_checks": 12, "resumes": 2, "next_at": None,
          "guidance": "Infinity に接続できるか確認し、直した後に「不足分を作成」を押してください。"}
RECOVERED = {**WAITING, "state": "recovered", "total_checks": 4, "resumes": 1, "next_at": None}
NO_RECOVERY = {"available": True}
FOLLOWUP_FAILED = {"available": True, "state": "failed", "reason": "timeout",
                   "pending": 2, "failed": 1, "done": 4, "bytes_added": 1048576}
FOLLOWUP_RESUMED = {**FOLLOWUP_FAILED, "state": "", "reason": "", "pending": 3, "failed": 0}
FAILED_COUNTS = "済み 4 件・残り 2 件・失敗 1 件"
RESUMED_COUNTS = "済み 4 件・残り 3 件・失敗 0 件"


def _open_live(page, web_base_url, recovery, followup=None, fake_clock=False, query=""):
    """画面を開き、状態の欄と、応答を途中で差し替えられる辞書を返す（`error` を真にすると 500 を返す）。"""
    live = {"ingest_recovery": recovery, "ocr_followup": followup, "error": False}

    def handle_status(route):
        if live["error"]:
            _fulfill(route, {"detail": "boom"}, status=500)
        else:
            _fulfill(route, {**WORLD_STATUS_RESP, "ingest_recovery": live["ingest_recovery"],
                             "ocr_followup": live["ocr_followup"]})

    install_api_mocks(page)
    page.route("**/worlds/w1/status", handle_status)
    if fake_clock:
        page.clock.install()
    page.goto(f"{web_base_url}/ingest.html{query}")
    return page.locator("#infinity-status"), live


def _advance_until(page, box, text, step_ms):
    """定期の取り直しで `text` が出るまで時計を進める。取り直しの通信中に進めた分は効かないため、数回まで繰り返す。"""
    for _ in range(4):
        page.clock.fast_forward(step_ms)
        try:
            expect(box).to_contain_text(text, timeout=1500)
            return
        except AssertionError:
            continue
    expect(box).to_contain_text(text)


def _accept_dialogs(page):
    messages = []

    def accept(dialog):
        messages.append(dialog.message)
        dialog.accept()

    page.on("dialog", accept)
    return messages


def test_waiting_shows_causes_and_changes_to_recovered_without_reload(page, web_base_url):
    box, live = _open_live(page, web_base_url, WAITING, fake_clock=True)
    expect(box).to_be_visible()
    expect(box).to_contain_text("Infinity の復旧を待っています")
    expect(box).to_contain_text("最初の原因: http_503")
    expect(box).to_contain_text("最後の原因: timeout")
    expect(box).to_contain_text("次に確認する時刻: 2027/1/15")
    expect(box).to_contain_text("確認 3 回")
    expect(box).not_to_contain_text("対応手順")   # 自動で待っている間は、担当者に作業を求めない

    live["ingest_recovery"] = RECOVERED
    _advance_until(page, box, "Infinity が復旧しました", 10_100)
    expect(box).to_contain_text("確認 4 回・再開 1 回")
    expect(box).not_to_contain_text("復旧を待っています")
    expect(box).not_to_contain_text("次に確認する時刻")
    expect(box).not_to_contain_text("対応手順")


def test_initial_load_shares_one_status_request(page, web_base_url):
    """初期表示では、資料フォルダの行と復旧の欄が 1 回の `/status` を共有する。"""
    calls = []
    page.on("request", lambda r: calls.append(r.method) if r.url.endswith("/worlds/w1/status") else None)
    box, _ = _open_live(page, web_base_url, WAITING)
    expect(box).to_contain_text("Infinity の復旧を待っています")
    expect(page.locator('[data-stat="w1"] details.adv')).to_be_visible()
    assert calls == ["GET"]


def test_retry_does_not_reuse_a_status_request_started_before_it(page, web_base_url):
    """再開の前に始まった `/status` が応答待ちでも、再開後の状態は取り直して表示する。"""
    box, live = _open_live(page, web_base_url, NO_RECOVERY, FOLLOWUP_FAILED)
    expect(box).to_contain_text(FAILED_COUNTS)
    held = []
    page.route("**/worlds/w1/status", lambda route: route.fallback() if held else held.append(route))
    page.evaluate("() => { loadStat('w1'); }")
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert len(held) == 1

    def resume(route):
        live["ocr_followup"] = FOLLOWUP_RESUMED
        _fulfill(route, {"ok": True, "world_id": "w1", "resumed": 1})

    page.route(RETRY_URL, resume)
    _accept_dialogs(page)
    box.get_by_role("button", name="追加埋め込みを再開").click()
    expect(box).to_contain_text(RESUMED_COUNTS)

    _fulfill(held[0], {**WORLD_STATUS_RESP, "ingest_recovery": NO_RECOVERY, "ocr_followup": FOLLOWUP_FAILED})
    page.wait_for_timeout(300)
    expect(box).to_contain_text(RESUMED_COUNTS)


def test_manual_shows_stop_reason_and_steps_until_recovered(page, web_base_url):
    box, live = _open_live(page, web_base_url, MANUAL)
    expect(box).to_be_visible()
    expect(box).to_contain_text("手動での対応が必要です")
    expect(box).to_contain_text("最初の原因: http_503")
    expect(box).to_contain_text("最後の原因: timeout")
    expect(box).to_contain_text("自動の確認を止めた理由: 確認の合計回数が上限に達しました")
    expect(box).to_contain_text(f"対応手順: {MANUAL['guidance']}")
    expect(box).to_contain_text("確認 12 回・再開 2 回")
    expect(box).not_to_contain_text("次に確認する時刻")

    live["ingest_recovery"] = RECOVERED
    page.reload()
    expect(box).to_contain_text("Infinity が復旧しました")
    expect(box).not_to_contain_text("手動での対応が必要です")
    expect(box).not_to_contain_text("対応手順")


def test_status_error_does_not_look_like_zero_and_clears_by_itself(page, web_base_url):
    box, live = _open_live(page, web_base_url, WAITING, FOLLOWUP_FAILED, fake_clock=True)
    expect(box).to_contain_text(FAILED_COUNTS)

    live["error"] = True
    _advance_until(page, box, "復旧と追加埋め込みの状態を取得できません: boom", 10_100)
    expect(box).not_to_contain_text("0 件")
    expect(box).not_to_contain_text("復旧しました")

    live["error"] = False
    _advance_until(page, box, FAILED_COUNTS, 30_100)
    expect(box).not_to_contain_text("状態を取得できません")


def test_retry_needs_confirmation_and_repeated_clicks_send_one_request(page, web_base_url):
    box, live = _open_live(page, web_base_url, NO_RECOVERY, FOLLOWUP_FAILED)
    methods, held = [], []

    def hold(route):
        methods.append(route.request.method)
        held.append(route)

    page.route(RETRY_URL, hold)
    expect(box).to_contain_text("一部だけ追加できました")
    expect(box).to_contain_text(FAILED_COUNTS)
    expect(box).to_contain_text("増えた容量 1.0 MiB")
    expect(box).to_contain_text("原因: timeout")

    retry = box.get_by_role("button", name="追加埋め込みを再開")
    page.once("dialog", lambda dialog: dialog.dismiss())
    retry.click()
    expect(retry).to_be_enabled()
    assert methods == []

    messages = _accept_dialogs(page)
    retry.click()
    expect(retry).to_be_disabled()
    retry.click(force=True)   # 応答を待つ間の連打。無効なボタンは通常の click では押せない
    retry.click(force=True)
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert methods == ["POST"]
    assert len(messages) == 1
    for text in ("料金", "すでに接続先へ送った可能性", "再送", "二重に課金される可能性"):
        assert text in messages[0]

    live["ocr_followup"] = FOLLOWUP_RESUMED
    _fulfill(held[0], {"ok": True, "world_id": "w1", "resumed": 1})
    expect(page.locator("#listmsg")).to_contain_text("追加埋め込みを 1 件再開しました。")
    expect(box).to_contain_text(RESUMED_COUNTS)
    expect(box).to_contain_text("残りがあります")
    expect(retry).to_have_count(0)
    assert methods == ["POST"] and len(messages) == 1


def _followup(state, reason, **counts):
    return {"available": True, "state": state, "reason": reason, "pending": 2, "failed": 0, "done": 4,
            "bytes_added": 0, **counts}


def test_unknown_result_is_never_resent_without_the_admin(page, web_base_url):
    unknown = _followup("held", "embedding_result_unknown")
    box, live = _open_live(page, web_base_url, NO_RECOVERY, unknown, fake_clock=True)
    held, messages = _hold_retries(page), _accept_dialogs(page)
    expect(box).to_contain_text("送信の結果が分からないため止めています")
    expect(box).to_contain_text("結果を確認できませんでした（embedding_result_unknown）")
    expect(box).to_contain_text("自動では送り直しません")

    live["ocr_followup"] = {**unknown, "pending": 1, "done": 5}
    _advance_until(page, box, "済み 5 件・残り 1 件・失敗 0 件", 10_100)
    assert held == [] and messages == []   # 定期の取り直しは状態を読むだけ

    retry = box.get_by_role("button", name="追加埋め込みを再開")
    retry.click()
    _wait_held(page, held, 1)
    expect(retry).to_be_disabled()
    assert len(messages) == 1
    assert "すでに接続先へ送った可能性" in messages[0] and "二重に課金される可能性" in messages[0]

    live["ocr_followup"] = FOLLOWUP_RESUMED
    _fulfill(held[0], {"ok": True, "world_id": "w1", "resumed": 1})
    expect(box).to_contain_text(RESUMED_COUNTS)
    expect(retry).to_have_count(0)


@pytest.mark.parametrize("reason", ["ocr_not_published", "source_not_in_publication"])
def test_waiting_for_publication_shows_cause_and_next_step(page, web_base_url, reason):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("held", reason))
    expect(box).to_contain_text("公開を待っています")
    expect(box).to_contain_text(f"（{reason}）")
    expect(box).to_contain_text("次の操作: 取り込みが動いていれば、終わるまで待ってください。")
    expect(box.get_by_role("button", name="追加埋め込みを再開")).to_be_enabled()


def test_changed_publication_is_rechecked_without_the_admin(page, web_base_url):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("pending", "publication_changed"))
    expect(box).to_contain_text("公開を待っています")
    expect(box).to_contain_text("次の操作: 自動で確認し直すため、操作は要りません。")
    expect(box.get_by_role("button", name="追加埋め込みを再開")).to_have_count(0)


@pytest.mark.parametrize("reason", [
    "bulk_failed", "meta_update_failed", "refresh_failed", "rollback_incomplete", "old_delete_failed"])
def test_index_write_failure_shows_cause_and_next_step(page, web_base_url, reason):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("manual", reason))
    expect(box).to_contain_text("手動での対応が必要です")
    expect(box).to_contain_text("原因: 検索の索引（Elasticsearch）")
    expect(box).to_contain_text(f"（{reason}）")
    expect(box).to_contain_text("次の操作: Elasticsearch が動いているか")
    expect(box.get_by_role("button", name="追加埋め込みを再開")).to_be_enabled()


ES_WAITING = "検索の索引（Elasticsearch）が使えるようになるのを待っています"
INFINITY_WAITING = "Infinity の復旧を待っています"
NEUTRAL_WAITING = "自動での再確認を待っています"
RETRY_NAME = "追加埋め込みを再開"


@pytest.mark.parametrize("reason, label, cause", [
    ("es_unavailable", ES_WAITING, "検索の索引（Elasticsearch）を使えませんでした"),
    ("es_unreachable", ES_WAITING, "検索の索引（Elasticsearch）に接続できませんでした"),
    ("index_unreadable", ES_WAITING, "検索の索引（Elasticsearch）を読み取れませんでした"),
    ("count_failed", ES_WAITING, "検索の索引（Elasticsearch）の件数を確認できませんでした"),
    ("search_failed", ES_WAITING, "検索の索引（Elasticsearch）を検索できませんでした"),
    ("space_unknown", "空き容量を確認できるようになるのを待っています", "空き容量を確認できませんでした"),
    ("publication_busy", "公開の処理が終わるのを待っています", "公開の処理と重なったため"),
    ("world_busy", "この資料フォルダの別の処理が終わるのを待っています", "この資料フォルダの別の処理と重なったため"),
    ("ocr_not_published", "公開を待っています", "まだ公開されていません"),
    ("path_excluded", NEUTRAL_WAITING, "資料が検索から除外されています"),
])
def test_followup_waiting_names_what_it_waits_for(page, web_base_url, reason, label, cause):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("waiting", reason))
    expect(box).to_contain_text(label)
    expect(box).to_contain_text(f"原因: {cause}" if reason != "ocr_not_published" else cause)
    expect(box).to_contain_text(f"（{reason}）")
    expect(box).not_to_contain_text(INFINITY_WAITING)
    expect(box).not_to_contain_text("次の操作")   # 自動で待っている間は、担当者に作業を求めない
    expect(box.get_by_role("button", name=RETRY_NAME)).to_have_count(0)


@pytest.mark.parametrize("reason, cause", [
    ("timeout", "Infinity が時間内に応答しませんでした"), ("http_503", "Infinity がエラーを返しました")])
def test_followup_infinity_failure_is_named_in_waiting_and_manual(page, web_base_url, reason, cause):
    box, live = _open_live(page, web_base_url, NO_RECOVERY, _followup("waiting", reason))
    expect(box).to_contain_text(INFINITY_WAITING)
    expect(box).to_contain_text(f"原因: {cause}（{reason}）")

    live["ocr_followup"] = _followup("manual", reason)
    page.reload()
    expect(box).to_contain_text("手動での対応が必要です")
    expect(box).to_contain_text(f"原因: {cause}（{reason}）")
    expect(box).to_contain_text("次の操作: Infinity に接続できるか確認し")
    expect(box.get_by_role("button", name=RETRY_NAME)).to_be_enabled()


@pytest.mark.parametrize("reason, shown", [
    ("", "原因: 不明"), ("unknown", "原因: 不明（unknown）"), ("unlisted_reason", "原因: unlisted_reason")])
def test_followup_waiting_without_known_reason_stays_neutral(page, web_base_url, reason, shown):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("waiting", reason))
    expect(box).to_contain_text(NEUTRAL_WAITING)
    expect(box).to_contain_text(shown)
    expect(box).not_to_contain_text(INFINITY_WAITING)


@pytest.mark.parametrize("reason, cause, step", [
    ("es_unavailable", "検索の索引（Elasticsearch）を使えませんでした", "Elasticsearch が動いているか、負荷が"),
    ("space_unknown", "空き容量を確認できませんでした", "Elasticsearch が動いているか、ディスクの空き容量を"),
    ("publication_busy", "公開の処理と重なったため", "取り込みが動いていれば、終わるまで待ってください。"),
    ("world_busy", "この資料フォルダの別の処理と重なったため", "取り込みなどの処理が動いていれば"),
    ("wait_limit", "Infinity の復旧を待つ間に、自動で確かめ直す回数の上限に達しました", "Infinity に接続できるか確認し"),
    ("unlisted_reason", "unlisted_reason", "原因とサーバーのログを確認し"),
])
def test_followup_manual_names_cause_and_next_step(page, web_base_url, reason, cause, step):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("manual", reason))
    expect(box).to_contain_text("手動での対応が必要です")
    expect(box).to_contain_text(f"原因: {cause}")
    expect(box).to_contain_text(reason)
    expect(box).to_contain_text(f"次の操作: {step}")
    expect(box.get_by_role("button", name=RETRY_NAME)).to_be_enabled()


def test_held_transient_failure_does_not_look_like_automatic_waiting(page, web_base_url):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("held", "es_unavailable"))
    expect(box).to_contain_text("保留しています")
    expect(box).to_contain_text("（es_unavailable）")
    expect(box).not_to_contain_text(ES_WAITING)
    expect(box.get_by_role("button", name=RETRY_NAME)).to_be_enabled()


EXCLUDED_NEXT = "次の操作: 除外を維持するなら、操作は要りません。除外の設定を変更したときは、利用者が「原本を再照合」を行ってください。"


def test_excluded_document_needs_no_action_and_offers_no_retry(page, web_base_url):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("held", "path_excluded"))
    expect(box).to_contain_text("検索から除外された資料のため止めています")
    expect(box).to_contain_text("原因: 資料が検索から除外されています（path_excluded）")
    expect(box).to_contain_text(EXCLUDED_NEXT)
    expect(box).not_to_contain_text(RETRY_NAME)   # ボタンも、押すよう求める案内も出さない
    expect(box).not_to_contain_text("ほかに失敗した分")


def test_excluded_document_does_not_block_retry_of_other_failures(page, web_base_url):
    box, live = _open_live(page, web_base_url, NO_RECOVERY, _followup("held", "path_excluded", failed=1))
    held, messages = _hold_retries(page), _accept_dialogs(page)
    expect(box).to_contain_text(FAILED_COUNTS)
    expect(box).to_contain_text(EXCLUDED_NEXT)
    expect(box).to_contain_text("ほかに失敗した分は、サーバーのログで原因を確認し")

    retry = box.get_by_role("button", name=RETRY_NAME)
    retry.click()
    _wait_held(page, held, 1)
    assert len(messages) == 1

    live["ocr_followup"] = _followup("held", "path_excluded")
    _fulfill(held[0], {"ok": True, "world_id": "w1", "resumed": 1})
    expect(box).to_contain_text("済み 4 件・残り 2 件・失敗 0 件")
    expect(box).to_contain_text(EXCLUDED_NEXT)
    expect(retry).to_have_count(0)


@pytest.mark.parametrize("failed", [0, 1])
@pytest.mark.parametrize("state, label", [
    ("manual", "手動での対応が必要です"), ("failed", None)])
def test_excluded_reason_outside_held_keeps_generic_step_and_retry(page, web_base_url, state, label, failed):
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup(state, "path_excluded", failed=failed))
    if label:
        expect(box).to_contain_text(label)
    expect(box).to_contain_text(f"済み 4 件・残り 2 件・失敗 {failed} 件")
    expect(box).to_contain_text("原因: 資料が検索から除外されています（path_excluded）")
    expect(box).to_contain_text("次の操作: 原因とサーバーのログを確認し")
    expect(box.get_by_role("button", name=RETRY_NAME)).to_be_enabled()
    for text in ("検索から除外された資料のため止めています", "操作は要りません", "原本を再照合", "ほかに失敗した分"):
        expect(box).not_to_contain_text(text)


def test_unlisted_reason_is_shown_as_text(page, web_base_url):
    reason = '<img src="x" alt="injected">'
    box, _ = _open_live(page, web_base_url, NO_RECOVERY, _followup("held", reason))
    expect(box).to_contain_text("保留しています")
    expect(box).to_contain_text(f"原因: {reason}")
    expect(box).to_contain_text("次の操作: 原因とサーバーのログを確認し")
    expect(box.locator("img")).to_have_count(0)


@pytest.mark.parametrize("failure", ["network", "http_503"])
def test_retry_failure_is_explained_and_can_be_tried_again(page, web_base_url, failure):
    box, live = _open_live(page, web_base_url, NO_RECOVERY, FOLLOWUP_FAILED)
    calls = []

    def fail_once(route):
        calls.append(route.request.method)
        if len(calls) > 1:
            live["ocr_followup"] = FOLLOWUP_RESUMED
            _fulfill(route, {"ok": True, "world_id": "w1", "resumed": 1})
        elif failure == "network":
            route.abort()
        else:
            _fulfill(route, {"detail": "再開を受け付けられませんでした"}, status=503)

    page.route(RETRY_URL, fail_once)
    _accept_dialogs(page)
    message = page.locator("#listmsg")
    retry = box.get_by_role("button", name="追加埋め込みを再開")

    retry.click()
    expect(message).to_contain_text(re.compile(r"再開できません: \S"))
    expect(message).not_to_contain_text("件再開しました")
    expect(box).to_contain_text(FAILED_COUNTS)   # 失敗しても件数と再開の入口を残す
    expect(retry).to_be_enabled()
    assert calls == ["POST"]

    retry.click()
    expect(message).to_contain_text("追加埋め込みを 1 件再開しました。")
    expect(message).not_to_contain_text("再開できません")
    expect(box).to_contain_text(RESUMED_COUNTS)
    assert calls == ["POST", "POST"]


def _hold_retries(page):
    """再開の POST を応答せずに溜める。"""
    held = []
    page.route(RETRY_URL, lambda route: held.append(route))
    return held


def _wait_held(page, held, count):
    for _ in range(50):
        if len(held) >= count:
            break
        page.wait_for_timeout(100)
    assert [route.request.method for route in held] == ["POST"] * count


def _switch_world(page, world):
    """合成 API のフォルダ一覧に無い world も選べるように、選択肢を足してから画面の読み直しを呼ぶ。"""
    page.evaluate("""(world) => {
        const v = document.getElementById('version');
        if (v.options && ![...v.options].some((o) => o.value === world)) v.add(new Option(world, world));
        v.value = world;
        load();
    }""", world)


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_retry_stays_locked_when_polling_redraws_the_button(page, web_base_url, outcome):
    box, live = _open_live(page, web_base_url, NO_RECOVERY, FOLLOWUP_FAILED, fake_clock=True)
    held, messages = _hold_retries(page), _accept_dialogs(page)
    message = page.locator("#listmsg")
    retry = box.get_by_role("button", name="追加埋め込みを再開")

    retry.click()
    _wait_held(page, held, 1)
    old_button = retry.element_handle()

    live["ocr_followup"] = {**FOLLOWUP_FAILED, "pending": 1, "done": 5}
    _advance_until(page, box, "済み 5 件・残り 1 件・失敗 1 件", 10_100)
    assert not old_button.evaluate("(el) => el.isConnected")   # ボタンが作り直された状態で確かめる
    expect(retry).to_be_disabled()
    retry.click(force=True)
    page.wait_for_timeout(300)
    assert len(held) == 1 and len(messages) == 1

    if outcome == "failure":
        _fulfill(held[0], {"detail": "再開を受け付けられませんでした"}, status=503)
        expect(message).to_contain_text("再開できません")
        expect(retry).to_be_enabled()   # 作り直された側のボタンで、手動のやり直しができる
        retry.click()
        _wait_held(page, held, 2)
        expect(retry).to_be_disabled()

    live["ocr_followup"] = FOLLOWUP_RESUMED
    _fulfill(held[-1], {"ok": True, "world_id": "w1", "resumed": 1})
    expect(message).to_contain_text("追加埋め込みを 1 件再開しました。")
    expect(box).to_contain_text(RESUMED_COUNTS)
    expect(retry).to_have_count(0)


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_retry_lock_and_result_follow_the_folder(page, web_base_url, outcome):
    w2_counts = "済み 7 件・残り 2 件・失敗 1 件"
    box, live = _open_live(page, web_base_url, NO_RECOVERY, FOLLOWUP_FAILED)
    page.route("**/worlds/w2/status", lambda route: _fulfill(route, {
        **WORLD_STATUS_RESP, "ingest_recovery": NO_RECOVERY, "ocr_followup": {**FOLLOWUP_FAILED, "done": 7}}))
    held, messages = _hold_retries(page), _accept_dialogs(page)
    message = page.locator("#listmsg")
    retry = box.get_by_role("button", name="追加埋め込みを再開")

    retry.click()
    _wait_held(page, held, 1)

    _switch_world(page, "w2")
    expect(box).to_contain_text(w2_counts)
    expect(retry).to_be_enabled()   # 送信中なのは w1 だけ

    _switch_world(page, "w1")
    expect(box).to_contain_text(FAILED_COUNTS)
    expect(retry).to_be_disabled()
    retry.click(force=True)
    page.wait_for_timeout(300)
    assert len(held) == 1 and len(messages) == 1

    _switch_world(page, "w2")
    expect(box).to_contain_text(w2_counts)
    if outcome == "success":
        live["ocr_followup"] = FOLLOWUP_RESUMED
        _fulfill(held[0], {"ok": True, "world_id": "w1", "resumed": 1})
        expect(message).to_contain_text("別の資料フォルダ: 追加埋め込みを 1 件再開しました。")
    else:
        _fulfill(held[0], {"detail": "再開を受け付けられませんでした"}, status=503)
        expect(message).to_contain_text("別の資料フォルダ: 再開できません")
    page.wait_for_timeout(500)   # w1 の状態を取り直していれば、ここで上書きされる
    expect(box).to_contain_text(w2_counts)
    expect(retry).to_be_enabled()

    _switch_world(page, "w1")
    if outcome == "success":
        expect(box).to_contain_text(RESUMED_COUNTS)
        expect(retry).to_have_count(0)
    else:
        expect(box).to_contain_text(FAILED_COUNTS)
        expect(retry).to_be_enabled()
        retry.click()
        _wait_held(page, held, 2)
        _fulfill(held[1], {"ok": True, "world_id": "w1", "resumed": 1})
        expect(message).to_contain_text("追加埋め込みを 1 件再開しました。")


NOT_REGISTERED = "まだ資料フォルダが登録されていません"


def _control_worlds(page):
    """`/worlds` の応答を途中で差し替える。`status` が 200 以外なら失敗、`worlds` があればその一覧、無ければ既定の応答。"""
    control = {"status": 200, "worlds": None}

    def handle(route):
        if control["status"] != 200:
            _fulfill(route, {"detail": "worlds-error"}, status=control["status"])
        elif control["worlds"] is not None:
            _fulfill(route, {"worlds": control["worlds"]})
        else:
            route.fallback()

    page.route("**/worlds", handle)
    return control


def _select_overview(page):
    page.evaluate("() => { window.IngestTabs.select('overview'); }")
    expect(page.locator("#tab-overview")).to_have_js_property("hidden", False)


@pytest.mark.parametrize("embedded", [False, True])
def test_temporary_worlds_failure_keeps_recovery_status_and_monitoring(page, web_base_url, embedded):
    box, live = _open_live(page, web_base_url, WAITING, fake_clock=True, query="?embed=1" if embedded else "")
    worlds = _control_worlds(page)
    if embedded:
        _select_overview(page)
    expect(box).to_contain_text(INFINITY_WAITING)

    worlds["status"] = 503
    page.evaluate("() => { reloadAll('w1'); }")
    expect(page.locator("#list")).to_contain_text("登録情報を取得できません")
    expect(page.locator("#version")).to_have_value("w1")
    expect(box).to_contain_text(INFINITY_WAITING)
    expect(page.locator("#rows")).not_to_contain_text(NOT_REGISTERED)

    live["ingest_recovery"] = RECOVERED   # `/worlds` が失敗したままでも、状態の取り直しは続く
    _advance_until(page, box, "Infinity が復旧しました", 10_100)

    worlds["status"] = 200
    page.evaluate("() => { reloadAll('w1'); }")
    expect(page.locator('[data-stat="w1"] details.adv')).to_be_attached()
    expect(box).to_contain_text("Infinity が復旧しました")


def test_worlds_failure_on_open_is_not_shown_as_unregistered(page, web_base_url):
    box, _ = _open_live(page, web_base_url, WAITING)
    expect(box).to_contain_text(INFINITY_WAITING)
    _control_worlds(page)["status"] = 503
    page.reload()
    expect(page.locator("#list")).to_contain_text("登録情報を取得できません")
    expect(page.locator("#rows")).to_contain_text("資料フォルダを確認できません")
    expect(page.locator("#rows")).not_to_contain_text(NOT_REGISTERED)
    expect(page.locator("#version")).to_have_value("")


def test_empty_worlds_still_clears_status_as_unregistered(page, web_base_url):
    box, _ = _open_live(page, web_base_url, WAITING)
    worlds = _control_worlds(page)
    expect(box).to_contain_text(INFINITY_WAITING)
    worlds["worlds"] = []
    page.evaluate("() => { reloadAll(); }")
    expect(page.locator("#rows")).to_contain_text(NOT_REGISTERED)
    expect(box).to_be_hidden()
    expect(box).to_have_text("")


def test_embedded_overview_shares_one_status_request(page, web_base_url):
    calls = []
    page.on("request", lambda r: calls.append(r.method) if r.url.endswith("/worlds/w1/status") else None)
    box, _ = _open_live(page, web_base_url, WAITING, query="?embed=1")
    expect(box).to_contain_text(INFINITY_WAITING)
    expect(page.locator('[data-stat="w1"] details.adv')).to_be_attached()
    assert calls == ["GET"]


def test_embedded_overview_monitors_only_the_current_folder(page, web_base_url):
    box, _ = _open_live(page, web_base_url, WAITING, fake_clock=True, query="?embed=1")
    worlds = _control_worlds(page)
    w2 = {"ingest_recovery": MANUAL}
    page.route("**/worlds/w2/status", lambda route: _fulfill(route, {
        **WORLD_STATUS_RESP, "ocr_followup": None, **w2}))
    _select_overview(page)
    page.evaluate("() => { load(); }")   # 取り込み状況タブを開いた後と同じく、w1 の監視を始めておく
    expect(box).to_contain_text(INFINITY_WAITING)

    worlds["worlds"] = [{"world_id": "w2", "label": "w2", "root_path": "/mnt/c/ProjectB"}]
    page.evaluate("() => { reloadAll('w2'); }")
    expect(box).to_contain_text("手動での対応が必要です")
    expect(page.locator("#version")).to_have_value("w2")

    old_calls = []
    page.on("request", lambda r: old_calls.append(r.url) if r.url.endswith("/worlds/w1/status") else None)
    w2["ingest_recovery"] = RECOVERED
    _advance_until(page, box, "Infinity が復旧しました", 30_100)
    page.clock.fast_forward(30_100)
    page.wait_for_timeout(300)
    assert old_calls == []


@pytest.mark.parametrize("source", ["worlds", "status", "retry"])
def test_lost_permission_clears_protected_content_and_stops_requests(page, web_base_url, source):
    box, _ = _open_live(page, web_base_url, WAITING, FOLLOWUP_FAILED, fake_clock=True)
    worlds = _control_worlds(page)
    denied, posts = page.locator("#access-denied"), []
    page.on("request", lambda r: posts.append(r.url) if r.url.endswith("/ocr-followup/retry") else None)
    expect(box).to_contain_text(FAILED_COUNTS)
    expect(denied).to_be_hidden()

    if source == "worlds":
        worlds["status"] = 403
        page.evaluate("() => { reloadAll('w1'); }")
    elif source == "status":
        page.route("**/worlds/w1/status", lambda route: _fulfill(route, {"detail": "forbidden"}, status=403))
        for _ in range(4):   # 取り直しの通信中に進めた分は効かないため、数回まで繰り返す
            page.clock.fast_forward(10_100)
            page.wait_for_timeout(300)
            if denied.is_visible():
                break
    else:
        page.route(RETRY_URL, lambda route: _fulfill(route, {"detail": "forbidden"}, status=403))
        _accept_dialogs(page)
        box.get_by_role("button", name=RETRY_NAME).click()

    expect(denied).to_be_visible()
    expect(page.locator("#main-content")).to_be_hidden()
    for selector in ("#infinity-status", "#list", "#listmsg", "#tree", "#rows", "#curpath"):
        expect(page.locator(selector)).to_have_text("")

    page.wait_for_timeout(300)
    later = []
    page.on("request", lambda r: later.append(r.url)
            if r.url.endswith(("/worlds/w1/status", "/ocr-followup/retry")) or "/ingest/preview" in r.url else None)
    for _ in range(2):
        page.clock.fast_forward(30_100)
        page.wait_for_timeout(300)
    assert later == []
    assert len(posts) == (1 if source == "retry" else 0)
