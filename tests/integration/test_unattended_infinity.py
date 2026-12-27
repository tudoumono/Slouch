"""登録の途中で Infinity が 503 になっても、人の操作なしで待ち、直れば続きから公開まで進むことを実アプリの経路で確かめる。

相手は loopback の互換サーバー（合成ベクトル）。実サービスの Infinity の性能・モデルの品質・障害の出方は確かめない。
PG・ES・Neo4j は実物を使う。復旧の待ち時間は実装のまま（最初の確認まで 30 秒）動かす。

環境変数（省略可）:
- SHERPA_TEST_RECOVERY_TIMEOUT_S: 待機の確認と、正常化から終了までの、それぞれの上限の秒数（既定 600）
"""
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import openpyxl
import pytest
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient

from sherpa import api, embed_config, embed_request, infinity_recovery, llm, scope_sel, store, worlds
from sherpa.es import base, indices, missing_vectors, search
from sherpa.ingest import background
from sherpa.publication import binding, runtime, state

MODEL = "sample"
DIM = 256
ROWS_PER_VECTOR = 20
BOOKS = 20
ROWS_PER_BOOK = 100
BATCH = 8
# 既定の件数（50）で送られても、障害の後に送る分が必ず残る数にする
ACCEPTED_BEFORE_OUTAGE = 2
MARKER = re.compile(r"QX\d{5}")
STATUS_KEYS = {"state", "reason", "consecutive", "total_checks", "wait_seconds", "resumes", "next_at"}
TIMEOUT = float(os.environ.get("SHERPA_TEST_RECOVERY_TIMEOUT_S", "600"))


def marker(book, row):
    return f"QX{book:02}{row:03}"


def expected_groups():
    return [[marker(book, row) for row in range(start, start + ROWS_PER_VECTOR)]
            for book in range(BOOKS) for start in range(0, ROWS_PER_BOOK, ROWS_PER_VECTOR)]


def write_books(root):
    """互いに同じ行を持たない部品表を書き、原本の中身の控えを返す。"""
    for number in range(BOOKS):
        book = openpyxl.Workbook()
        book.active.append(["商品ID", "品名", "地域"])
        for row in range(ROWS_PER_BOOK):
            book.active.append([marker(number, row), f"部品{number}の{row}", "東"])
        book.save(root / f"parts-{number:02}.xlsx")
        book.close()
    return source_digests(root)


def source_digests(root):
    return {path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in sorted(root.iterdir())}


def vector(text):
    """同じ20行のまとまりに属する文は同じ向きにし、商品ID の質問でその行のまとまりが意味検索に当たるようにする。"""
    found = MARKER.search(text)
    seed = f"{found.group()[:4]}-{int(found.group()[4:]) // ROWS_PER_VECTOR}" if found else text
    rng = random.Random(seed)
    values = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


class InfinityServer:
    """資料の要求を決まった回数だけ受けた後、`recover` を呼ぶまで全部の要求に 503 を返す。

    本文は残さず、文ごとの商品ID の並びだけを控える。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._down = self._recovered = False
        self.accepted = []   # 200 を返した資料の要求ごとの、文ごとの商品ID
        self.refused = []    # 503 を返した資料の要求ごとの、文ごとの商品ID
        self.unexpected = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self._reply(*server._get(self.path))

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                self._reply(*server._post(self.path, json.loads(raw)))

            def _reply(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host_port = f"127.0.0.1:{self._httpd.server_address[1]}"
        self.url = f"http://{self.host_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def recover(self):
        with self._lock:
            self._down, self._recovered = False, True

    def _unexpected(self, status, reason):
        with self._lock:
            self.unexpected.append(reason)
        return status, {"error": "unexpected request"}

    def _get(self, path):
        with self._lock:
            if self._down:
                return 503, {"error": "unavailable"}
        if path == "/health":
            return 200, {"unix": time.time()}
        if path == "/models":
            return 200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
        return self._unexpected(404, f"GET {path}")

    def _post(self, path, body):
        if path != "/embeddings":
            return self._unexpected(404, f"POST {path}")
        if body.get("model") != MODEL or body.get("dimensions") != DIM:
            return self._unexpected(400, "モデルか次元の指定が違う")
        texts = body["input"]
        groups = [sorted(set(found)) for found in map(MARKER.findall, texts) if found]
        with self._lock:
            if groups and not self._recovered and len(self.accepted) >= ACCEPTED_BEFORE_OUTAGE:
                self._down = True
            if groups:
                (self.refused if self._down else self.accepted).append(groups)
            if self._down:
                return 503, {"error": "unavailable"}
        rows = [{"index": i, "embedding": vector(text)} for i, text in enumerate(texts)]
        return 200, {"object": "list", "model": MODEL, "data": rows}


@pytest.fixture
def server():
    running = InfinityServer()
    try:
        yield running
    finally:
        running.close()


@pytest.fixture
def world(auth_disabled):
    name = "test_unattended_" + uuid4().hex[:12]
    try:
        yield name
    finally:
        background.start_accepting()   # 時間切れで出した停止要求を後の試験へ残さない
        data = state.read(name)
        if data:
            for slot in (data["live"], data["standby"]):
                if slot and slot["slot"] == "B":
                    runtime.delete(name, slot)
        if store.get_world(name):
            worlds.delete(name)
        state.clear(name, unregistered=True)


@pytest.fixture
def foreign(server, monkeypatch, tmp_path):
    """互換サーバーだけを送信先として許可した設定にする。AI の送信口からそれ以外へ出ようとした回数の控えを返す。"""
    system = {"ollama_allowlist": [server.host_port], "embed_provider": "ollama",
              "ai_registry": {server.url: {"name": "検索用", "kind": "infinity",
                                            "models": [{"name": MODEL, "embed": True, "rerank": False}]}},
              "ai_assignments": {"embed": {"connection": server.url, "model": MODEL}},
              "infinity_embed_dim": DIM, "embed_table_max_rows": ROWS_PER_VECTOR, "embed_batch_size": BATCH}
    blocked = []
    send = llm.urlopen_no_redirect

    def send_to_server_only(request, *args, **kwargs):
        target = request if isinstance(request, str) else request.full_url
        if not target.startswith(server.url + "/"):
            blocked.append("互換サーバー以外")
            raise AssertionError("互換サーバー以外への送信を止めました")
        return send(request, *args, **kwargs)

    monkeypatch.delenv("SHERPA_DISABLE_EMBED", raising=False)
    monkeypatch.setenv("SHERPA_DERIVED_DIR", str(tmp_path / "derived"))
    monkeypatch.setattr(llm, "urlopen_no_redirect", send_to_server_only)
    for getter in ("get_system_settings", "_read_system_settings_fresh"):
        monkeypatch.setattr(store, getter, lambda **kw: dict(system))
    # 通常の再送（合計 31 秒）は回数を変えず、間隔だけを無くす
    monkeypatch.setattr(embed_request, "_RETRY_BACKOFF_SCHEDULE", (0,))
    return blocked


def run_record(world, run_id):
    return next(run for run in store.list_ingest_runs(world) if run["id"] == run_id)


def confirm_waiting(server, world, run_id, finished):
    """待機に入ったことを確かめてから互換サーバーを直し、待機中の状態を返す。"""
    deadline = time.monotonic() + TIMEOUT
    try:
        while not finished.is_set():
            assert time.monotonic() < deadline, "待機の状態にならないまま時間切れになりました"
            current = infinity_recovery.status(f"ingest:{run_id}")
            assert current.get("state") not in ("manual", "failed"), current["state"]
            if server.refused and current.get("state") == "waiting":
                assert run_record(world, run_id)["status"] == "extracting"
                assert not (store.get_world(world) or {}).get("last_sig"), "待機中に公開されています"
                return current
            time.sleep(0.05)
        raise AssertionError("待機の状態を示さずに取り込みが終わりました")
    finally:
        # 確認に失敗しても直す。直さないと、取り込みを実行している側が戻らない
        server.recover()
        if not finished.wait(TIMEOUT):
            background.request_stop()


def drain_through_outage(server, world, run_id):
    """取り込みを 1 件実行し、その間に別のスレッドで待機を確かめて障害を直す。`(処理した件数, 待機中の状態)`。"""
    finished = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        watcher = pool.submit(confirm_waiting, server, world, run_id, finished)
        try:
            drained = drain_ingest_queue()
        finally:
            finished.set()
        return drained, watcher.result()


def check_status(waiting, recovered, started_at):
    assert STATUS_KEYS <= set(waiting)
    assert isinstance(waiting["reason"], str) and waiting["reason"]
    assert waiting["consecutive"] >= 1
    assert waiting["total_checks"] >= waiting["consecutive"]
    assert waiting["wait_seconds"] > 0
    assert waiting["next_at"] > started_at
    assert recovered["state"] == "recovered"
    assert recovered["resumes"] > waiting["resumes"]
    assert recovered["total_checks"] >= waiting["total_checks"]


def check_sent_once(server):
    """20 行のまとまりが過不足なく 1 回ずつ受理され、障害の前に受理された分を送り直していないことを確かめる。"""
    assert len(server.accepted) > ACCEPTED_BEFORE_OUTAGE
    assert server.refused
    before = [group for request in server.accepted[:ACCEPTED_BEFORE_OUTAGE] for group in request]
    later = [group for request in [*server.refused, *server.accepted[ACCEPTED_BEFORE_OUTAGE:]] for group in request]
    assert before
    assert not [group for group in before if group in later]
    assert sorted(group for request in server.accepted for group in request) == expected_groups()


def check_published(world, run_id):
    assert run_record(world, run_id)["status"].startswith("auto_published")
    assert store.get_world(world)["last_sig"]
    settings = state.read(world)["live"]["settings"]
    assert settings["dimensions"] == DIM
    assert embed_config.effective_embed_table_max_rows(settings) == ROWS_PER_VECTOR
    assert missing_vectors.count_missing_vectors(world) == 0
    hits = base._req("POST", f"/{base._index(world)}/_search",
                     {"size": 5000, "track_total_hits": True, "_source": ["text"]})["hits"]
    assert hits["total"]["value"] == len(hits["hits"]) == indices.count(world)
    found = [name for hit in hits["hits"] for name in set(MARKER.findall(hit["_source"]["text"]))]
    assert sorted(found) == [marker(book, row) for book in range(BOOKS) for row in range(ROWS_PER_BOOK)]


def check_search(world):
    for book, row in ((0, 0), (7, 43), (BOOKS - 1, ROWS_PER_BOOK - 1)):
        query = marker(book, row)
        hits, reason = search.search(world, query, scope_paths=scope_sel.ALL)
        assert reason is None
        # 全文検索の本文は強調の印で語が分かれるので、外してから比べる
        assert any(query in re.sub(r"</?em>", "", hit["text"]) and f"parts-{book:02}.xlsx" in hit["doc_id"]
                   for hit in hits), query
        hits, reason = search.search_knn_only(world, query, scope_paths=scope_sel.ALL, k=1)
        assert reason is None
        assert len(hits) == 1 and query in hits[0]["text"], query
        assert len(hits[0]["row_group_chunk_ids"]) == ROWS_PER_VECTOR


@pytest.mark.slow
def test_registration_resumes_after_infinity_outage(server, foreign, world, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    sources = write_books(root)
    started_at = time.time()

    response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
    assert response.status_code in (200, 202), response.text
    run_id = response.json()["run_id"]
    assert infinity_recovery.status(f"ingest:{run_id}") == {}

    drained, waiting = drain_through_outage(server, world, run_id)

    assert drained == 1
    assert foreign == []
    assert server.unexpected == []
    check_status(waiting, infinity_recovery.status(f"ingest:{run_id}"), started_at)
    check_sent_once(server)   # 質問の送信も控えに入るので、検索より先に確かめる
    check_published(world, run_id)
    # 公開版を選ばないと、公開版に保存された Infinity でなく現在の設定（Ollama）で照合される
    with binding.bind(world, state.read(world)["live"]):
        check_search(world)
    assert foreign == []
    assert server.unexpected == []
    assert source_digests(root) == sources
