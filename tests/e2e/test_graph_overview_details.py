"""グラフの保存形式の表示。概要は未確認として詳細へ案内し、詳細は確かめられたときだけ確認済みと示す。"""
import pytest
from playwright.sync_api import expect

from test_publication_ui import _setup

CONFIRMED = "グラフの保存形式は確認済みです。"
UNVERIFIED = "グラフの保存形式は未確認です。「検索データの公開」の詳細で確認してください。"
GRAPH_ISSUE = "グラフの構築状態を確認してください。"
BACKEND_ISSUE = "検索基盤との接続または整合性を確認できません。"
INGESTING = "取り込み中のため、公開中のデータは未確認です。完了後に「再読み込み」で再確認してください。"
LIVE = dict(slot="A", id="one", status="ready", provider="ollama", model="sample", dimensions=1024)


def _open_details_from_overview(page, web_base_url, **checked):
    return _open_details(page, web_base_url, {**LIVE, **checked})


def _open_details(page, web_base_url, live):
    """概要の案内から詳細を開く。概要の応答は実際の API と同じく、詳細の検査結果を含めない。
    開いた後に `live` を書き換えると、次の再読み込みの応答に反映される。"""
    _setup(page, live=live)
    overview = {**LIVE, "graph_format_mismatch": None}
    if live.get("graph_pending"):
        overview["graph_pending"] = True
    page.route("**/admin/publication/w1?view=summary", lambda r: r.fulfill(json=dict(
        world="w1", mode="important", busy=False, live=overview)))
    page.goto(web_base_url + "/ingest.html?embed=1&section=folders")
    summary = page.locator("#currentcard .publication")
    expect(summary).to_contain_text(UNVERIFIED)
    expect(summary).not_to_contain_text("確認済み")
    summary.get_by_role("button", name="検索データの公開").click()
    panel = page.locator("#tab-publication")
    expect(panel.locator("table")).to_be_visible()
    return panel


@pytest.mark.parametrize("checked, alerts", [
    pytest.param(dict(graph_format_mismatch=True, blocked=[GRAPH_ISSUE]),
                 ["グラフの保存形式が古いため、「グラフのみ再構築」で作り直してください。", "公開中のデータ　" + GRAPH_ISSUE],
                 id="format-error"),
    pytest.param(dict(graph_format_mismatch=False, graph_pending=True, blocked=[]),
                 ["グラフの前回の照合が未完了です。「グラフのみ再構築」をやり直してください。"], id="pending"),
    # 接続できない場合も、形式の不一致は False で返ることがある。
    pytest.param(dict(graph_format_mismatch=False, blocked=[GRAPH_ISSUE]),
                 ["公開中のデータ　" + GRAPH_ISSUE], id="graph-unreachable"),
    pytest.param(dict(blocked=[BACKEND_ISSUE]), ["公開中のデータ　" + BACKEND_ISSUE], id="inspection-failed"),
])
def test_details_show_problem_without_claiming_confirmed(page, web_base_url, checked, alerts):
    panel = _open_details_from_overview(page, web_base_url, **checked)
    expect(panel.get_by_role("alert")).to_have_text(alerts)
    expect(panel).not_to_contain_text("確認済み")


@pytest.mark.parametrize("checked", [
    pytest.param(dict(graph_format_mismatch=None, blocked=[GRAPH_ISSUE]), id="issue"),
    pytest.param(dict(graph_format_mismatch=None, graph_pending=True, blocked=[]), id="pending"),
    pytest.param(dict(graph_format_mismatch=False, blocked=[]), id="no-issue"),
])
def test_ingesting_is_unverified_until_rechecked(page, web_base_url, checked):
    live = {**LIVE, **checked, "ingesting": True}
    panel = _open_details(page, web_base_url, live)
    expect(panel).to_contain_text(INGESTING)
    expect(panel.get_by_role("alert")).to_have_count(0)
    expect(panel).not_to_contain_text("確認済み")

    del live["ingesting"]
    live.pop("graph_pending", None)
    live.update(graph_format_mismatch=False, blocked=[])
    panel.locator('[data-pub="reload"]').click()
    expect(panel).to_contain_text(CONFIRMED)
    expect(panel).not_to_contain_text(INGESTING)

    live["blocked"] = [GRAPH_ISSUE]
    panel.locator('[data-pub="reload"]').click()
    expect(panel.get_by_role("alert")).to_have_text(["公開中のデータ　" + GRAPH_ISSUE])
    expect(panel).not_to_contain_text("確認済み")


def test_confirmed_is_cleared_on_failure_and_returns_after_recovery(page, web_base_url):
    panel = _open_details_from_overview(page, web_base_url, graph_format_mismatch=False, blocked=[])
    expect(panel).to_contain_text(CONFIRMED)
    expect(panel.get_by_role("alert")).to_have_count(0)

    outage = dict(active=True)
    page.route("**/admin/publication/w1?check=*", lambda r: r.fulfill(
        status=503, json=dict(detail="一時停止")) if outage["active"] else r.fallback())
    panel.locator('[data-pub="reload"]').click()
    expect(panel.get_by_role("alert")).to_contain_text("公開状態を確認できません。")
    expect(panel).not_to_contain_text("確認済み")
    expect(page.locator("#currentcard .publication")).not_to_contain_text("確認済み")

    outage["active"] = False
    page.locator("#tabbtn-publication").click()
    expect(panel).to_contain_text(CONFIRMED)
    expect(panel.get_by_role("alert")).to_have_count(0)
