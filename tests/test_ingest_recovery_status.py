"""資料画面の Infinity の復旧待ちと OCR の追加埋め込み（状態の応答・再開のルート・画面の文言）。"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi import HTTPException

from sherpa.api_models import folders
from sherpa.ingest.resume import RESUMABLE_OPS
from sherpa.routers.world_admin import status

OCR_JS = Path(__file__).resolve().parents[1] / "web" / "ingest-ocr.js"
RECOVERY = {"state": "waiting", "reason": "http_503", "first_reason": "http_503", "last_reason": "timeout",
            "limit": None, "consecutive": 1, "total_checks": 3, "wait_seconds": 60, "resumes": 0,
            "next_at": 1_800_000_000}
FOLLOWUP = {"state": "failed", "reason": "timeout", "pending": 2, "failed": 1, "done": 4, "bytes_added": 1048576}


def _raise(*_args, **_kwargs):
    raise RuntimeError("https://secret.example/本文")


@pytest.fixture
def admin(monkeypatch, tmp_path):
    monkeypatch.setattr(status.base, "_current_user", lambda request: {"id": "admin"})
    monkeypatch.setattr(status.base, "_require_admin", lambda user: None)
    monkeypatch.setattr(status.base, "valid_world", lambda wid: wid in ("w1", "missing"))
    monkeypatch.setattr(status.store, "get_world_status_row",
                        lambda wid: {"root_path": str(tmp_path)} if wid == "w1" else None)
    monkeypatch.setattr(status.run_summary, "_run_state_cached", lambda wid: {})
    monkeypatch.setattr(status.run_summary, "_ingest_summary",
                        lambda wid, row, state: {"actions": {}, "last_run_id": 7})
    monkeypatch.setattr(status.resolve_settings, "pending", lambda row: False)
    monkeypatch.setattr(status, "_ocr_remaining", lambda wid: {"counted": False})
    monkeypatch.setattr(status.infinity_recovery, "status", lambda job: {})
    monkeypatch.setattr(status.ocr_followup, "summary", lambda world: dict(FOLLOWUP))
    monkeypatch.setattr(status, "_recovery_jobs", {})
    monkeypatch.setattr(status.store, "list_ingest_runs", lambda wid, limit: [_run(7)])


def _run(run_id: int, *, interrupted: bool = False) -> dict:
    op = min(RESUMABLE_OPS - {"delete"})
    return {"id": run_id, "status": "failed" if interrupted else "running",
            "extraction_snapshot": {"op": op, "interrupted": interrupted}}


def test_status_reads_latest_run_and_selects_fields(admin, monkeypatch):
    jobs = []
    monkeypatch.setattr(status.infinity_recovery, "status",
                        lambda job: jobs.append(job) or {**RECOVERY, "text": "本文"})
    out = status.world_status("w1", None)
    assert jobs == ["ingest:7"]
    assert out["ingest_recovery"] == {"available": True, **RECOVERY, "guidance": None}
    assert out["ocr_followup"] == {"available": True, **FOLLOWUP}


def test_status_of_a_resumed_run_reads_the_first_interrupted_run(admin, monkeypatch):
    jobs = []
    monkeypatch.setattr(status.infinity_recovery, "status", lambda job: jobs.append(job) or dict(RECOVERY))
    monkeypatch.setattr(status.store, "list_ingest_runs", lambda wid, limit: [
        _run(7), _run(5, interrupted=True), _run(4, interrupted=True), {**_run(3), "status": "done"}])
    assert status.world_status("w1", None)["ingest_recovery"]["state"] == "waiting"
    assert jobs == ["ingest:4"]


def test_status_reads_the_history_once_per_run_until_it_expires(admin, monkeypatch):
    reads, jobs = [], []
    monkeypatch.setattr(status.infinity_recovery, "status", lambda job: jobs.append(job) or {})
    monkeypatch.setattr(status.store, "list_ingest_runs",
                        lambda wid, limit: reads.append(wid) or [{**_run(8), "status": "done"}, {**_run(7), "status": "done"}])
    status._ingest_recovery("w1", 7)
    status._ingest_recovery("w1", 7)
    assert reads == ["w1"]
    status._ingest_recovery("w1", 8)
    status._ingest_recovery("w2", 8)
    assert reads == ["w1", "w1", "w2"]
    assert jobs == ["ingest:7", "ingest:7", "ingest:8", "ingest:8"]
    monkeypatch.setattr(status, "_recovery_jobs", {"w1": (8, "ingest:old", 0.0)})
    status._ingest_recovery("w1", 8)
    assert jobs[-1] == "ingest:8"


def test_status_does_not_guess_when_the_run_cannot_be_identified(admin, monkeypatch):
    monkeypatch.setattr(status.infinity_recovery, "status", lambda job: pytest.fail("別の識別子で読んではいけない"))
    monkeypatch.setattr(status.store, "list_ingest_runs", lambda wid, limit: [])
    assert status.world_status("w1", None)["ingest_recovery"] == {"available": False}
    assert status._recovery_jobs == {}


@pytest.mark.parametrize(("state", "cause", "step"), [
    ("failed", "http_401", "API キー"), ("manual", "timeout", "接続できるか"), ("manual", "http_503", "接続できるか"),
    ("failed", "http_404", "モデルの設定"), ("manual", "unknown", "サーバーのログ"), ("manual", None, "サーバーのログ")])
def test_status_guides_by_the_last_cause(admin, monkeypatch, state, cause, step):
    monkeypatch.setattr(status.infinity_recovery, "status",
                        lambda job: {**RECOVERY, "state": state, "last_reason": cause})
    guidance = status.world_status("w1", None)["ingest_recovery"]["guidance"]
    assert step in guidance and "不足分を作成" in guidance


def test_status_without_record_is_not_a_failure(admin):
    assert status.world_status("w1", None)["ingest_recovery"] == {"available": True}


def test_status_failure_is_not_zero_and_not_logged_verbatim(admin, monkeypatch, caplog):
    monkeypatch.setattr(status.infinity_recovery, "status", _raise)
    monkeypatch.setattr(status.ocr_followup, "summary", _raise)
    out = status.world_status("w1", None)
    assert out["ingest_recovery"] == {"available": False}
    assert out["ocr_followup"] == {"available": False}
    assert "secret.example" not in caplog.text


@pytest.mark.parametrize("found", [{"state": "", "reason": ""}, {**FOLLOWUP, "pending": None}])
def test_status_missing_count_is_a_failure(admin, monkeypatch, found):
    monkeypatch.setattr(status.ocr_followup, "summary", lambda world: found)
    assert status.world_status("w1", None)["ocr_followup"] == {"available": False}


def test_response_model_keeps_new_fields():
    assert {"ingest_recovery", "ocr_followup"} <= set(folders.WorldStatusResponse.model_fields)
    models = [route.response_model for route in status.base.worlds_router.routes
              if getattr(route, "endpoint", None) is status.world_status]
    assert models == [folders.WorldStatusResponse]


def test_screen_reads_the_response_keys():
    screen = OCR_JS.with_name("ingest-status.js").read_text(encoding="utf-8")
    assert "infinityRecoveryHtml(s.ingest_recovery)" in screen
    assert "ocrFollowupHtml(s.ocr_followup, world)" in screen


def test_retry_resumes_only_the_given_world(admin, monkeypatch):
    called = []
    monkeypatch.setattr(status.ocr_followup, "retry", lambda world: called.append(world) or 3)
    assert status.world_ocr_followup_retry("w1", None) == {"ok": True, "world_id": "w1", "resumed": 3}
    assert called == ["w1"]


@pytest.mark.parametrize(("wid", "code"), [("../x", 422), ("missing", 404)])
def test_retry_rejects_unknown_world(admin, monkeypatch, wid, code):
    monkeypatch.setattr(status.ocr_followup, "retry", lambda world: pytest.fail("再開してはいけない"))
    with pytest.raises(HTTPException) as e:
        status.world_ocr_followup_retry(wid, None)
    assert e.value.status_code == code


def test_retry_requires_admin(admin, monkeypatch):
    def deny(user):
        raise HTTPException(403, "権限がありません")
    monkeypatch.setattr(status.base, "_require_admin", deny)
    monkeypatch.setattr(status.ocr_followup, "retry", lambda world: pytest.fail("再開してはいけない"))
    with pytest.raises(HTTPException) as e:
        status.world_ocr_followup_retry("w1", None)
    assert e.value.status_code == 403


def test_retry_failure_hides_details(admin, monkeypatch, caplog):
    monkeypatch.setattr(status.ocr_followup, "retry", _raise)
    with pytest.raises(HTTPException) as e:
        status.world_ocr_followup_retry("w1", None)
    assert e.value.status_code == 503
    assert "secret.example" not in e.value.detail + caplog.text


def _html(call: str) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node がありません")
    script = ("const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')"
              ".replace(/\"/g, '&quot;');\n" + OCR_JS.read_text(encoding="utf-8")
              + f"\nprocess.stdout.write({call});")
    return subprocess.run([node, "-e", script], check=True, capture_output=True, encoding="utf-8", timeout=30).stdout


def _recovery(**changes) -> str:
    return _html(f"infinityRecoveryHtml({json.dumps({'available': True, **RECOVERY, **changes})})")


def _followup(**changes) -> str:
    return _html(f"ocrFollowupHtml({json.dumps({'available': True, **FOLLOWUP, **changes})}, 'w1')")


def test_html_is_empty_for_old_server_and_no_record():
    assert _html("infinityRecoveryHtml(undefined) + ocrFollowupHtml(undefined, 'w1')") == ""
    assert _html("infinityRecoveryHtml({available: true})") == ""
    assert _followup(state="", reason="", pending=0, failed=0, done=0) == ""


def test_html_failure_does_not_show_zero():
    html = _html("infinityRecoveryHtml({available: false}) + ocrFollowupHtml({available: false}, 'w1')")
    assert html.count("確認できませんでした") == 2
    assert "0 件" not in html


def test_html_waiting_shows_both_reasons_and_next_check():
    html = _recovery(first_reason="<img src=x>", last_reason="<b>y</b>")
    assert "最初の原因: &lt;img src=x&gt;" in html
    assert "最後の原因: &lt;b&gt;y&lt;/b&gt;" in html
    assert "止めた理由" not in html and "対応手順" not in html
    assert "次に確認する時刻: 20" in html
    assert "次に確認する時刻: 未定" in _recovery(next_at=None)


def test_html_manual_shows_what_to_do():
    html = _recovery(state="manual", limit="total_checks", guidance="<i>確認</i>")
    assert "手動での対応が必要です" in html
    assert "自動の確認を止めた理由: 確認の合計回数が上限に達しました" in html
    assert "対応手順: &lt;i&gt;確認&lt;/i&gt;" in html
    assert "止めた理由: &lt;b&gt;" in _recovery(state="manual", limit="<b>")


def test_html_says_unknown_instead_of_hiding():
    html = _recovery(state="manual", first_reason=None, last_reason="unknown", limit="unknown", guidance=None)
    assert "最初の原因: 不明" in html and "最後の原因: 不明" in html
    assert "自動の確認を止めた理由: 不明" in html and "対応手順: 不明" in html
    assert "原因: 不明" in _followup(reason=None)


def test_html_followup_partial_and_retry():
    html = _followup(reason="<b>x</b>")
    assert "一部だけ追加できました" in html
    assert "済み 4 件・残り 2 件・失敗 1 件" in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert 'data-followup-retry="w1"' in html
    assert "追加できませんでした" in _followup(done=0)
    assert "data-followup-retry" not in _followup(state="waiting", failed=0)
