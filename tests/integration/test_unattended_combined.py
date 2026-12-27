"""表の資料とスキャン PDF を一緒に登録し、途中で実物の Infinity が止まっても、公開・OCR・検索への反映まで進むことを確かめる。

PG・ES・Neo4j・Infinity・PaddleOCR はどれも実物を使う。Infinity を止める・起動するのは呼び出し側で、
合図（ready → stopped → waiting）と上限は `test_infinity_real_outage` と同じ。

環境変数（全部あるときだけ動く。足りないものは skip の理由に出す）:
- SYNTH_INFINITY_PORT・SYNTH_CONTROL: `test_infinity_real_outage` と同じ。合図の置き場所は試験ごとに空のものを使う
- SYNTH_OCR_MODELS: PaddleOCR のモデルのディレクトリ

停止中の OCR: 止まるのは初回の登録の途中で、公開版はまだ無い。OCR ワーカーは公開版の仕事だけを扱うので、進むとは決めつけず、
製品と同じ入口を呼んだ結果をそのまま記録する（`outage_ocr`）。進んだ件数が 0 でも失敗にはしない。

ワーカーの再起動: OCR の後の検索への反映は、このファイルを別のプロセスとして起動して行う。引き継ぐのは DB・ES・ファイルと設定だけ。
常駐ワーカーそのものの再起動や、処理の途中での強制終了は確かめない。

記録は SYNTH_CONTROL の `combined.json`（時間・容量・件数）と `timing.json`（登録側の送信ごとの時間）へ書く。
"""
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import test_infinity_real_outage as outage
import test_unattended_ocr as ocr_case
from _ingest_queue import drain_ingest_queue
from _paddle_container import MODELS_ENV, container_engine
from fastapi.testclient import TestClient
from test_infinity_real_outage import server, world  # 既存の fixture をこのファイルでも使う

from sherpa import api, infinity, infinity_recovery, llm, scope_sel, store
from sherpa.es import base, missing_vectors, search
from sherpa.ingest import background, ocr_engine, ocr_followup, ocr_runtime, ocr_worker
from sherpa.publication import binding, state, updates
from sherpa.store import ocr_documents
from sherpa.store.db import _connect

PLACES = [ocr_case.SCAN_PLACE, ocr_case.PAGE_PLACE, ("ZEBRAMIX", ocr_case.MIXED, 2)]
SCANNED = {rel for _, rel, _ in PLACES}
WORKER_LIMIT = 900   # 別プロセスのワーカー 1 回の上限の秒数
MISSING = [name for name in ("SYNTH_INFINITY_PORT", "SYNTH_CONTROL", MODELS_ENV) if not os.environ.get(name, "").strip()]

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(bool(MISSING), reason=f"未実施です（未指定: {', '.join(MISSING)}）"),
]


@pytest.fixture
def paddle():
    with container_engine() as engine:
        yield engine


@pytest.fixture
def record(server):
    """途中で失敗しても、そこまでの記録を残す。"""
    path = server.control / "combined.json"
    assert not path.exists(), "前回の記録 combined.json が残っています"
    data = {"seconds": {}}
    try:
        yield data
    finally:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.fixture
def ocr_on(server, monkeypatch, tmp_path):
    """`server` の設定に OCR の有効化だけを足し、その設定を返す。"""
    system = {**store.get_system_settings(), "ocr_enabled": True}
    monkeypatch.delenv("SHERPA_OCR_ENABLED", raising=False)
    monkeypatch.setenv("SHERPA_OBSERVATION_DIR", str(tmp_path / "observations"))
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))
    return system


def write_sources(root):
    for folder in ("scan", "mixed"):
        (root / folder).mkdir(parents=True)
    outage.write_books(root)
    ocr_case.write_pdf(root / ocr_case.SCAN, [ocr_case.picture("ZEBRASCAN"), ocr_case.picture("ZEBRAPAGE")])
    ocr_case.write_pdf(root / ocr_case.MIXED, ["Printed text layer", ocr_case.picture("ZEBRAMIX")])


# ---- 停止中 ----

def ocr_while_waiting(engine):
    """製品のワーカーと同じ順（仕事 → 無ければ展開）で、進めるところまで進め、返った状態をそのまま記録する。"""
    current, job_is_current, load_ir, source, assets, generation_root, publish = ocr_runtime._runtime_callbacks()
    statuses, available, started = [], False, time.monotonic()
    for _ in range(ocr_case.ROUND_LIMIT):
        with updates.ocr_live() as live:
            available = bool(live)
            if not available:
                break
            step = ocr_worker.run_once(
                ocr_case.WORKER, engine=engine, job_is_current=job_is_current, load_ir=load_ir, resolve_source=source,
                resolve_asset_root=assets, publish_document=publish)
            if step.status == "idle":
                step = ocr_worker.run_refresh_once(
                    ocr_case.WORKER, engine_profile_hash=engine.engine_profile_hash, canonical_is_current=current,
                    resolve_generation_root=generation_root, publish_document=publish, tidy=True)
        statuses.append(step.status)
        if step.status == "idle":
            break
    return {"publication_available": available, "statuses": statuses, "jobs_done": statuses.count("succeeded"),
            "seconds": round(time.monotonic() - started, 3)}


def supervise(server, world, run_id, finished, engine, record):
    """復旧待ちに入ったら、Infinity を起動し直してもらう前に OCR を試し、それから `waiting` を作る。"""
    job = f"ingest:{run_id}"
    waiting = {}

    def is_waiting():
        current = infinity_recovery.status(job)
        assert current.get("state") not in ("manual", "failed"), current
        if current.get("state") == "waiting":
            waiting.update(current)
        return bool(waiting)

    try:
        outage.wait_for(lambda: server.gated, server, finished, outage.READY_LIMIT, "初回の資料の送信の成功")
        outage.wait_for((server.control / "stopped").exists, server, finished, outage.STOPPED_LIMIT + 30, "stopped の合図")
        outage.wait_for(is_waiting, server, finished, outage.WAITING_LIMIT, "復旧待ち")
        assert outage.run_record(world, run_id)["status"] == "extracting"
        assert not (store.get_world(world) or {}).get("last_sig"), "待機中に公開されています"

        record["outage_ocr"] = ocr_while_waiting(engine)
        assert not {"failed", "publish_failed", "lease_lost"} & set(record["outage_ocr"]["statuses"]), record["outage_ocr"]
        # 試している間に復旧していたら、停止中の記録とは言えない
        assert not finished.is_set()
        assert infinity_recovery.status(job)["state"] != "recovered", "OCR を試している間に Infinity が復旧しました"

        (server.control / "waiting").touch(exist_ok=False)
        assert finished.wait(outage.RESUME_LIMIT), f"復旧待ちから取り込みの終わりまで {outage.RESUME_LIMIT} 秒を超えました"
        return waiting
    except BaseException:
        # 止めないと、取り込みを実行している側が復旧を待ち続けて戻らない
        if not finished.is_set():
            background.request_stop()
        raise


def drain_through_outage(server, world, run_id, engine, record):
    finished = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        watcher = pool.submit(supervise, server, world, run_id, finished, engine, record)
        try:
            drained = drain_ingest_queue()
        finally:
            finished.set()
        return drained, watcher.result()


# ---- 別プロセスのワーカー ----

class NoInference:
    """読み取りは前のプロセスで終わっているはずなので、推論を求められたら失敗させる。"""

    engine_profile_hash = ocr_engine.profile_hash()
    model_revision = "test-no-inference"

    def predict(self, image_bytes, *, media_type):
        raise AssertionError("前のプロセスで終わったはずの推論が残っています")


def worker_process():
    """別プロセスの本体。残っている OCR の仕事と検索への反映を最後まで進め、結果を `result` のファイルへ書く。"""
    order = json.load(sys.stdin)
    world_id, system = order["world"], order["system"]
    url = f"http://127.0.0.1:{int(outage.PORT)}/"
    urlopen, embed, sent = llm.urlopen_no_redirect, infinity.embed, []

    def send_to_server_only(request, *args, **kwargs):
        target = request if isinstance(request, str) else request.full_url
        assert target.startswith(url), "試験用の Infinity 以外への送信を止めました"
        return urlopen(request, *args, **kwargs)

    def counted(endpoint, model, texts, **options):
        sent.append(len(texts))
        return embed(endpoint, model, texts, **options)

    llm.urlopen_no_redirect, infinity.embed = send_to_server_only, counted
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        setattr(store, getter, lambda **kw: dict(system))
    # 接続先が親と違えば、何かを書き換える前にここで止まる
    assert [row["world_id"] for row in store.list_worlds_db()] == [world_id], "親と同じ試験用 DB につながっていません"

    started = time.monotonic()
    jobs = ocr_case.run_ocr(NoInference())
    wait, documents = ocr_case.follow_up(world_id)
    seconds = round(time.monotonic() - started, 3)
    found = {}
    with binding.bind(world_id, state.read(world_id)["live"]):
        for word, _rel, _page in PLACES:
            hits, reason = search.search(world_id, word, scope_paths=scope_sel.ALL, vector=False)
            assert reason is None, reason
            found[word] = [hits[0]["doc_id"], hits[0]["locator"].get("page")] if hits else None
    result = {"pid": os.getpid(), "ocr_jobs": jobs, "documents_started": documents, "idle": wait == ocr_followup.IDLE_SEC,
              "embed_requests": len(sent), "embed_texts": sum(sent), "seconds": seconds,
              "progress": ocr_followup.summary(world_id), "found": found}
    Path(order["result"]).write_text(json.dumps(result, ensure_ascii=False, default=str), encoding="utf-8")


def run_worker(world, system, result):
    paths = [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]
    ended = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        input=json.dumps({"world": world, "system": system, "result": str(result)}),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True, text=True, timeout=WORKER_LIMIT)
    assert ended.returncode == 0, ended.stderr[-4000:]
    return json.loads(result.read_text(encoding="utf-8"))


# ---- 容量・検索 ----

def folder_bytes(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file() and not path.is_symlink())


def sizes(world, tmp_path):
    """その時点の容量。ES はセグメントの併合、PG は不要領域の回収でも動くので、差は目安。"""
    with binding.bind(world, state.read(world)["live"]):
        index = base._index(world)
        for action in ("_refresh", "_flush"):
            base._req("POST", f"/{index}/{action}")
        stats = base._req("GET", f"/{index}/_stats/docs,store")["_all"]["primaries"]
    with _connect(connect_timeout=5) as conn:
        database = conn.execute("SELECT pg_database_size(current_database()) AS bytes").fetchone()["bytes"]
    return {"es_docs": stats["docs"]["count"], "es_bytes": stats["store"]["size_in_bytes"], "pg_bytes": int(database),
            "derived_bytes": folder_bytes(tmp_path / "derived"),
            "observation_bytes": folder_bytes(tmp_path / "observations")}


def check_ocr_found(world):
    """画像の中の語が重複なく 1 つの断片に入り、語句でも意味でも引け、原本のページと公開の版へ戻れる。"""
    with binding.bind(world, state.read(world)["live"]):
        for word, rel, page in PLACES:
            row, = ocr_case.indexed(world, word)
            assert (row["doc_id"], row["extraction_method"], row["locator"]["page"]) == (rel, "ocr_text", page)
            assert row["locator"]["publication_hash"] == ocr_documents.publication_state(world, rel)["published_hash"]
            for scope in (scope_sel.ALL, [rel.split("/")[0]]):
                hits, reason = search.search(world, word, scope_paths=scope)
                assert reason is None and hits, word
                assert (hits[0]["doc_id"], hits[0]["chunk_id"]) == (rel, row["chunk_id"])
                hits, reason = search.search_knn_only(world, word, scope_paths=scope)
                assert reason is None, word
                # 似た綴りの語どうしの順位は実モデル次第なので、先頭であることまでは求めない
                assert (rel, row["chunk_id"]) in [(hit["doc_id"], hit["chunk_id"]) for hit in hits], word
        assert missing_vectors.count_missing_vectors(world) == 0


def check_books(world, run_id):
    """表の行が過不足も重複も無く索引にあり、質問から元の表へ戻れる。"""
    outage.check_published(world, run_id)
    with binding.bind(world, state.read(world)["live"]):
        outage.check_search(world)


def test_tables_and_scans_survive_outage_and_worker_restart(paddle, server, world, ocr_on, record, tmp_path):
    root = tmp_path / "docs"
    write_sources(root)
    originals = ocr_case.fingerprints(root)
    seconds = record["seconds"]

    started = time.monotonic()
    response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
    assert response.status_code in (200, 202), response.text
    run_id = response.json()["run_id"]
    drained, waiting = drain_through_outage(server, world, run_id, paddle, record)
    seconds["registration_with_outage"] = round(time.monotonic() - started, 3)

    assert drained == 1
    outage.check_recovered(waiting, run_id)
    outage.check_sent_once(server)   # 質問の送信も控えに入るので、検索より先に確かめる
    check_books(world, run_id)

    before = record["before_ocr"] = sizes(world, tmp_path)
    started = time.monotonic()
    record["ocr_jobs_after_recovery"] = ocr_case.run_ocr(paddle)
    seconds["ocr"] = round(time.monotonic() - started, 3)
    assert record["outage_ocr"]["jobs_done"] + record["ocr_jobs_after_recovery"] >= len(PLACES)

    first = record["restarted_worker"] = run_worker(world, ocr_on, tmp_path / "worker-1.json")
    after = record["after_ocr"] = sizes(world, tmp_path)
    record["added"] = {key: after[key] - before[key] for key in before}
    again = record["restarted_again"] = run_worker(world, ocr_on, tmp_path / "worker-2.json")

    assert len({os.getpid(), first["pid"], again["pid"]}) == 3
    assert first["ocr_jobs"] == 0 and first["documents_started"] >= len(SCANNED) and first["embed_requests"] > 0, first
    # もう一度起動しても、読み直し・反映のやり直し・送り直しは無い
    assert (again["ocr_jobs"], again["documents_started"], again["embed_requests"]) == (0, 0, 0), again
    for result in (first, again):
        assert result["idle"], result
        assert (result["progress"]["pending"], result["progress"]["failed"]) == (0, 0), result
        assert result["progress"]["done"] >= len(SCANNED), result
        assert result["found"] == {word: [rel, page] for word, rel, page in PLACES}, result

    check_ocr_found(world)
    check_books(world, run_id)
    assert record["added"]["es_docs"] >= len(PLACES)
    assert record["added"]["observation_bytes"] > 0 or record["outage_ocr"]["jobs_done"] > 0
    assert ocr_case.fingerprints(root) == originals


if __name__ == "__main__":
    worker_process()
