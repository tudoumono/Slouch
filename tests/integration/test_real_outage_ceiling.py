"""実物の Infinity が止まったまま戻らないとき、プロセスを起動し直しても保存済みの上限で止まり、公開済みの資料が残ることを確かめる。

復旧する場合は test_infinity_real_outage.py、互換サーバーでの上限の網羅は test_infinity_restart_limits.py が受け持つ。
環境変数と `ready`・`stopped` の合図は test_infinity_real_outage.py と同じ。違いは次のとおり。
- `ready` は、資料の公開と、別プロセスからの送信 1 回が成功した後に作る
- 呼び出し側は `stopped` を作った後、試験が終わるまで Infinity を起動しない（`waiting` は作らない）
- 2 つの試験は合図のファイル名が同じなので、続けて動かすときは `SYNTH_CONTROL` を分ける

合成するのは子プロセスの復旧の時計と待ち、通常の再送の間隔だけ。上限と判定は実装の値を使い、接続の失敗・PG への保存・プロセスの異常終了は実際に起こす。
"""
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
import test_infinity_real_outage as outage
import test_infinity_restart_limits as limits
from _ingest_queue import drain_ingest_queue
from fastapi.testclient import TestClient
from test_infinity_real_outage import server, world  # fixture として使う

from sherpa import api, infinity_recovery, infinity_recovery_probe, recovery_store, store
from sherpa import infinity_recovery_policy as policy
from sherpa.es import base
from sherpa.ingest import background
from sherpa.publication import binding, state

pytestmark = outage.pytestmark


class RealApp(limits.App):
    """`limits.App` の既定の設定は互換サーバー用なので、実物の Infinity の設定に差し替える。"""

    def __init__(self, system, *args):
        super().__init__(*args)
        self._system = system

    def _run(self, text, at, **options):
        return super()._run(text, at, **{"system": self._system, **options})


@pytest.fixture
def job():
    name = f"test:{uuid4().hex}"
    try:
        yield name
    finally:
        with recovery_store._connect() as conn:
            conn.execute("DELETE FROM recovery_jobs WHERE job=%s", (name,))


def register(world, root):
    root.mkdir()
    outage.write_books(root)
    response = TestClient(api.app).post("/worlds", json={"path": str(root), "world_id": world})
    assert response.status_code in (200, 202), response.text
    # 停止の合図より前に Infinity が落ちると、実際の時計で復旧を待ち続ける
    watchdog = threading.Timer(outage.READY_LIMIT, background.request_stop)
    watchdog.start()
    try:
        assert drain_ingest_queue() == 1
    finally:
        watchdog.cancel()
    return response.json()["run_id"]


def stored_documents(version):
    """公開版の文書ごとの版番号。書き直しや送り直しがあれば変わる。"""
    with binding.select(*version):
        hits = base._req("POST", f"/{base._index(version[0])}/_search",
                         {"size": 5000, "version": True, "seq_no_primary_term": True, "_source": False})["hits"]["hits"]
    return {hit["_id"]: (hit["_version"], hit["_primary_term"], hit["_seq_no"]) for hit in hits}


def test_unrecovered_outage_stops_at_ceiling_across_restarts(server, world, job, monkeypatch, tmp_path):
    monkeypatch.setattr(outage, "BOOKS", outage.BOOKS[:1])   # 実モデルへの送信を減らす
    server.gated = True   # 取り込みの途中では止めず、公開まで進める
    captured, enter = [], infinity_recovery._enter

    def keep(recovery_job, c):
        captured.append(dict(c))
        return enter(recovery_job, c)

    monkeypatch.setattr(infinity_recovery, "_enter", keep)
    run_id = register(world, tmp_path / "docs")
    assert captured, "取り込みが復旧つきの送信を通りませんでした"
    assert all(a["error"] is None for a in server.attempts)
    assert sorted(group for a in server.attempts for group in a["groups"]) == outage.expected_groups()
    outage.check_published(world, run_id)
    live = state.read(world)["live"]
    version = world, live
    documents = stored_documents(version)
    assert documents
    with binding.select(*version):   # ここで食い違うと、上限でなく設定の不一致で止まる
        assert infinity_recovery_probe._target_fault(captured[0]) is None

    app = RealApp(store.get_system_settings(), SimpleNamespace(port=int(outage.PORT)), captured[0], version, job, tmp_path)
    result = app.send("DOC-1", int(time.time()))
    assert result["value"] == 1
    assert result["connects"] >= 1
    assert app.saved() == {}

    server._wait_until_stopped()
    start = int(time.time())

    # 0・30・90 秒に実際に接続して失敗し、次の確認（210 秒）を待つ間に落ちる
    app.crash("DOC-2", start, die_waiting=100)
    saved = app.saved()
    assert (saved["state"], saved["total_checks"], saved["next_at"]) == ("waiting", 3, start + 210)

    # 確認で接続する瞬間に落ちる。使った 1 回は戻らない
    app.crash("DOC-2", start + 210, die_connecting=True)
    saved = app.saved()
    assert saved["claim"]
    assert (saved["state"], saved["total_checks"]) == ("waiting", 3)

    result = app.send("DOC-2", start + 210)
    assert result["value"] is None
    assert result["connects"] >= policy.MAX_CONSECUTIVE - 3
    ceiling = app.view()
    assert (ceiling["state"], ceiling["limit"], ceiling["reason"]) == ("manual", "consecutive", "transport")
    assert (ceiling["consecutive"], ceiling["total_checks"]) == (policy.MAX_CONSECUTIVE,) * 2
    assert ceiling["wait_seconds"] == sum(policy.interval(n) for n in range(1, policy.MAX_CONSECUTIVE + 1))
    assert (ceiling["resumes"], ceiling["next_at"]) == (0, None)

    # 起動し直しても、時間が経っても、手動待ちのまま接続しない
    late = start + policy.MAX_ELAPSED_SECONDS + limits.HOUR
    for at in (start + 8 * limits.HOUR, late):
        result = app.send("DOC-2", at)
        assert (result["value"], result["connects"]) == (None, 0)
        assert app.view() == ceiling

    # 人が許した 1 回は実際に接続して失敗し、手動待ちへ戻る。その後の起動でも接続しない
    assert app.retry(late) is True
    result = app.send("DOC-2", late)
    assert result["value"] is None
    assert result["connects"] >= 1
    retried = {**ceiling, "consecutive": ceiling["consecutive"] + 1, "total_checks": ceiling["total_checks"] + 1}
    assert app.view() == retried
    result = app.send("DOC-2", late + limits.HOUR)
    assert (result["value"], result["connects"]) == (None, 0)
    assert app.view() == retried

    assert state.read(world)["live"] == live
    outage.check_published(world, run_id)
    assert stored_documents(version) == documents
