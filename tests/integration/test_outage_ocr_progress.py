"""公開済みの資料フォルダで、OCR の結果を検索へ反映する途中に実物の Infinity が止まっても、残りの OCR が終わることを確かめる。

登録するフォルダは 1 本だけ（0.20 の制限のまま）。表とスキャンを一緒に登録して公開まで済ませ、OCR を文書 1 件分だけ進めてから
止めてもらう。後追いの埋め込みが障害に当たって復旧待ちになった後、残りの文書の OCR を停止中に全部終える。
登録の途中で止まる場合は、公開前なので OCR は進まない（`test_unattended_combined`）。

環境変数と記録のファイルは `test_unattended_combined` と同じ。SYNTH_CONTROL はこの試験だけの空のディレクトリを使う。
Infinity を止める・起動するのは呼び出し側だけで、合図の順は次のとおり。
1. 試験が `ready` を作る（公開が済み、OCR が文書 1 件分だけ終わった。登録の途中ではない）
2. 呼び出し側が Infinity を止めて `stopped` を作る
3. 試験が `waiting` を作る（後追いが復旧待ちに入り、残りの OCR も終わった）。これより前に起動し直すと失敗にする
4. 呼び出し側が Infinity を起動し直す（合図は要らない）
"""
import time

import pytest
import test_infinity_real_outage as outage
import test_unattended_combined as combined
import test_unattended_ocr as ocr_case
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient
from test_infinity_real_outage import server, world  # 既存の fixture をこのファイルでも使う
from test_unattended_combined import ocr_on, paddle, record

from sherpa import api, infinity, infinity_recovery, llm
from sherpa import infinity_recovery_policy as policy
from sherpa.ingest import ocr_chunks, ocr_followup
from sherpa.publication import binding, state
from sherpa.store import ocr_documents
from sherpa.store import ocr_followup as followup_rows
from sherpa.store.db import _connect

pytestmark = combined.pytestmark

# 仕事 1 件で文書 1 件が終わるよう、画像は 1 文書に 1 枚。止まった文書と、停止中に読む文書が必ず別になる
PLACES = [("ZEBRASCAN", "scan/first.pdf", 1), ("ZEBRAPAGE", "scan/second.pdf", 1), ("ZEBRAMIX", "mixed/mixed.pdf", 2)]
SCANNED = {rel for _, rel, _ in PLACES}
POLL_SEC = 1.0


def write_sources(root):
    for folder in ("scan", "mixed"):
        (root / folder).mkdir(parents=True)
    outage.write_books(root)
    for word, rel, page in PLACES:
        ocr_case.write_pdf(root / rel, ["Printed text layer"] * (page - 1) + [ocr_case.picture(word)])


def read_documents(world):
    """画像の語まで読み終えて公開した原本と、その版。"""
    found = {}
    with binding.bind(world, state.read(world)["live"]):
        for word, rel, _page in PLACES:
            row = ocr_documents.publication_state(world, rel)
            if not row or not row["published_hash"]:
                continue
            if any(word in ocr_case.plain(chunk["text"]) for chunk in ocr_chunks.build_chunks(world, rel)):
                found[rel] = row["published_hash"]
    return found


def check_not_indexed(world):
    with binding.bind(world, state.read(world)["live"]):
        for word, _rel, _page in PLACES:
            assert ocr_case.indexed(world, word) == [], word


def read_first_document(engine, world, monkeypatch):
    """製品のワーカーと同じ入口を 1 段ずつ呼び、文書 1 件を読み終えたところで止める。(読み終えた文書, 終えた仕事の数) を返す。"""
    statuses = []
    limit = ocr_case.ROUND_LIMIT
    with monkeypatch.context() as single:
        single.setattr(ocr_case, "ROUND_LIMIT", 1)
        for _ in range(limit):
            step = combined.ocr_while_waiting(engine)
            assert step["publication_available"], step
            statuses += step["statuses"]
            assert statuses[-1] in ("succeeded", "refresh_completed"), statuses
            done = read_documents(world)
            if done:
                assert len(done) == 1, "残りの文書まで読み終えていて、停止中に進む分がありません"
                return done, statuses.count("succeeded")
    pytest.fail(f"最初の文書の OCR が終わりません: {statuses}")


def ask_to_stop(control):
    (control / "ready").touch(exist_ok=False)
    deadline = time.monotonic() + outage.STOPPED_LIMIT
    while not (control / "stopped").exists():
        assert time.monotonic() < deadline, f"{outage.STOPPED_LIMIT} 秒以内に stopped が作られませんでした"
        time.sleep(0.5)


def check_still_stopped():
    """`server` の準備で成功したのと同じ問い合わせが、今は失敗する。"""
    url = f"http://127.0.0.1:{int(outage.PORT)}"
    with pytest.raises((infinity.InfinityError, OSError)):
        infinity.list_models(infinity.Endpoint(url), allowed_urls=[url])


def unsettled(world):
    return followup_rows.unsettled(world, state.read(world)["live"]["id"])


def followup_states(world):
    """公開済みの文書ごとの、今の公開に合う後追いの状態（まだ行が無ければ None）。

    画像の無い表なども公開済みに入るので、件数ではなく文書ごとに見る。条件は `summary` の集計と同じものを使う。
    """
    live = state.read(world)["live"]
    with binding.select(world, live), _connect() as conn:
        found = conn.execute(
            "SELECT doc.source_rel_path, f.status FROM ocr_documents AS doc "
            f"LEFT JOIN public.ocr_followups AS f ON {followup_rows._RECORDED} WHERE {followup_rows._PUBLISHED}",
            {"world": world, "generation": live["id"]}).fetchall()
    return {row["source_rel_path"]: row["status"] for row in found}


def run_followup(world):
    """取り込みワーカーと同じ入口で 1 区切り進め、始めた文書の数を返す。"""
    started = []
    ocr_case.wait_for_turn(world)
    ocr_followup.run_pass(should_stop=lambda: False, on_start=started.append)
    assert set(started) <= {world}
    return len(started)


def hit_outage(server, world, rel):
    """後追いの実際の送信を失敗させ、`rel` が復旧待ちになったことを確かめる。(仕事, 復旧の状態) を返す。

    送る文字の無い文書（画像の無い表など）が先に並び、送信の無いまま区切りが終わることがあるので、最初の送信まで進める。
    """
    sent = len(server.attempts)
    for _ in range(ocr_case.ROUND_LIMIT):
        assert run_followup(world) >= 1, followup_states(world)
        if len(server.attempts) > sent:
            break
    errors = [attempt["error"] for attempt in server.attempts[sent:]]
    assert errors and set(errors) <= {"transport", "timeout", "http"}, errors
    states = followup_states(world)
    row, = unsettled(world)
    assert (row["source_rel_path"], row["status"]) == (rel, "waiting"), states
    assert states.pop(rel) == "waiting"
    assert set(states.values()) <= {None, "pending", "done"}, states   # 保留・失敗になった文書は無い
    waiting = infinity_recovery.status(row["job"])
    assert waiting["state"] == "waiting", waiting
    return row["job"], waiting


def watch_checks(server, job, monkeypatch):
    """`job` の復旧の確認と、その間に実際に出た HTTP の要求を控える。どちらも素通しし、結果は変えない。"""
    checks, answered = [], []
    check, urlopen = infinity_recovery.probe.check, llm.urlopen_no_redirect

    def send(*args, **kwargs):
        position = len(answered)
        answered.append(False)
        response = urlopen(*args, **kwargs)
        answered[position] = True
        return response

    def watched(c):
        before = len(answered)
        verdict, reason = check(c)
        if c["_recovery_job"] == job:
            checks.append({"verdict": verdict, "reason": reason, "answered": answered[before:],
                           "next_attempt": len(server.attempts)})
        return verdict, reason

    monkeypatch.setattr(llm, "urlopen_no_redirect", send)
    monkeypatch.setattr(infinity_recovery.probe, "check", watched)
    return checks


def check_recovery(server, waiting, recovered, checks):
    """実際に送った確認で復旧し、保存された回数と待ち時間がその確認の列と一致して、上限に収まることを確かめる。"""
    assert recovered["state"] == "recovered", recovered
    verdicts = [check["verdict"] for check in checks]
    assert verdicts and verdicts[-1] == "ok" and set(verdicts) <= {"transient", "ok"}, checks
    for check in checks:
        assert check["answered"], check   # 要求を出さずに結果だけ返した確認は数えない
        assert check["verdict"] != "ok" or check["answered"][-1], check
    # 最後の確認の直後に、止まっていた文書の送信が成功している
    resumed = checks[-1]["next_attempt"]
    assert [attempt["error"] for attempt in server.attempts[resumed:resumed + 1]] == [None], checks

    # 確認は行う前に数えるので、最初の 1 回は `waiting` に入っている。増えるのは、失敗の後の次の予約と、復旧後の新しい障害だけ
    expected = {key: waiting[key] for key in ("total_checks", "consecutive", "wait_seconds")}
    assert expected["total_checks"] >= 1, waiting
    for verdict in verdicts[:-1]:
        expected["total_checks"] += 1
        expected["consecutive"] = expected["consecutive"] + 1 if verdict == "transient" else 1
        expected["wait_seconds"] += policy.interval(expected["consecutive"])
    expected["resumes"] = waiting["resumes"] + verdicts.count("ok")
    assert {key: recovered[key] for key in expected} == expected, (waiting, recovered, checks)
    limits = {"total_checks": policy.MAX_CHECKS, "consecutive": policy.MAX_CONSECUTIVE,
              "wait_seconds": policy.MAX_WAIT_SECONDS, "resumes": policy.MAX_RESUMES}
    assert all(recovered[key] <= limit for key, limit in limits.items()), (recovered, limits)


def resume(world):
    """巡回だけを繰り返し、`SCANNED` を含む公開済みの文書が全部反映されるまで待つ。管理者の再開（`ocr_followup.retry`）は呼ばない。

    縮めるのは巡回の休止だけ。Infinity の復旧を確かめる時刻は製品が保存したものに従う。
    """
    deadline = time.monotonic() + outage.RESUME_LIMIT
    while True:
        run_followup(world)
        states = followup_states(world)
        # どれも管理者が再開するまで動かないので、上限まで待たずに落とす
        stuck = {rel: status for rel, status in states.items() if status in ("held", "manual", "failed")}
        assert not stuck, stuck
        if SCANNED <= states.keys() and set(states.values()) == {"done"}:
            progress = ocr_followup.summary(world)
            assert progress["done"] == len(states), (progress, states)
            return progress
        assert time.monotonic() < deadline, f"復旧待ちから反映の終わりまで {outage.RESUME_LIMIT} 秒を超えました: {states}"
        time.sleep(POLL_SEC)


def test_remaining_ocr_finishes_while_followup_waits_for_infinity(
        paddle, server, world, ocr_on, record, monkeypatch, tmp_path):
    monkeypatch.setattr(combined, "PLACES", PLACES)   # `check_ocr_found` に、この試験の原本を見させる
    seconds = record["seconds"]
    root = tmp_path / "docs"
    write_sources(root)
    originals = ocr_case.fingerprints(root)

    # `server` は登録の途中で止めてもらう合図を出す作り。ここでは公開の後に自分で出すので、済んだことにしておく
    server.gated = True
    started = time.monotonic()
    response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
    assert response.status_code in (200, 202), response.text
    run_id = response.json()["run_id"]
    assert drain_ingest_queue() == 1
    seconds["registration"] = round(time.monotonic() - started, 3)
    outage.check_published(world, run_id)
    assert read_documents(world) == {}

    first, record["ocr_jobs_before_outage"] = read_first_document(paddle, world, monkeypatch)
    check_not_indexed(world)

    ask_to_stop(server.control)
    job, waiting = hit_outage(server, world, *first)
    record["followup_waiting"] = {key: waiting[key] for key in ("state", "total_checks", "resumes")}
    checks = record["recovery_checks"] = watch_checks(server, job, monkeypatch)

    during = record["outage_ocr"] = combined.ocr_while_waiting(paddle)
    assert during["publication_available"] and during["statuses"][-1] == "idle", during
    assert set(during["statuses"]) <= {"succeeded", "refresh_completed", "idle"}, during
    assert during["jobs_done"] >= len(SCANNED) - 1, during
    hashes = read_documents(world)
    assert set(hashes) == SCANNED
    assert first.items() <= hashes.items()   # 復旧待ちの文書は読み直していない
    check_not_indexed(world)                 # ベクトルの無いまま反映してもいない
    row, = unsettled(world)
    assert (row["job"], row["status"]) == (job, "waiting")
    check_still_stopped()

    (server.control / "waiting").touch(exist_ok=False)
    started = time.monotonic()
    progress = record["progress"] = resume(world)
    seconds["resume"] = round(time.monotonic() - started, 3)
    assert (progress["pending"], progress["failed"]) == (0, 0), progress
    assert unsettled(world) == []
    check_recovery(server, waiting, infinity_recovery.status(job), checks)

    # もう一度回しても、読み直し・反映のやり直し・送り直しは無い
    sent = len(server.attempts)
    assert ocr_case.run_ocr(paddle) == 0
    assert ocr_case.follow_up(world) == (ocr_followup.IDLE_SEC, 0)
    assert len(server.attempts) == sent
    assert read_documents(world) == hashes
    # 表の行は登録のときに 1 回ずつ送ったきり
    assert sorted(group for attempt in server.attempts for group in attempt["groups"]) == outage.expected_groups()

    combined.check_ocr_found(world)
    combined.check_books(world, run_id)
    assert ocr_case.fingerprints(root) == originals
