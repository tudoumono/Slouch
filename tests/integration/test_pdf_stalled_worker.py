"""固まった PDF があっても、中断後に再開した取り込みが残りの資料を公開することの確認（本物の worker を子プロセスで動かす・要 Postgres＋Neo4j＋ES）。

固まるのは PDF 抽出の子だけ（`test_pdf_bound` の audit hook）。製品の値で変えるのは、worker 内の抽出の時間上限だけ。
"""
from __future__ import annotations

import json
import os
import pathlib
import urllib.request

import openpyxl
import pytest
from _ingest_crash import run_worker_once
from test_ingest_stop_matrix import (  # noqa: F401  (registered_world は fixture)
    W, _enqueue_refresh, _es_state, _rows, _settle_orphan, _wait_stopped, registered_world)

from sherpa import store
from sherpa.ingest import resume
from sherpa.store import db
from tests.unit.test_pdf_bound import _SITECUSTOMIZE, STALL_NAME, Stall, _assert_reaped, _pdf

pytestmark = pytest.mark.slow

TIMEOUT_SEC = 10      # 正常な PDF の子の初回 import を含めて足り、固まる時間（60 秒）より十分短い

# worker 自身も原本を開く（内容ハッシュ）ので、hook は worker の起動後に PYTHONPATH へ足し、その子にだけ読ませる
_WORKER = f"""
import os
from sherpa import app_version
from sherpa.ingest import ingest_worker, pdf_bound

pdf_bound.PDF_TIMEOUT_SEC = {TIMEOUT_SEC}
os.environ["PYTHONPATH"] = os.pathsep.join([os.environ["TEST_PDF_SITE"], os.environ["PYTHONPATH"]])
ingest_worker.process_one("crash-child", app_version.current())
"""


@pytest.fixture
def stall(tmp_path) -> Stall:
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")
    (tmp_path / "stall").mkdir()
    return Stall(tmp_path / "stall")


def _work(stall: Stall, **kill):
    env = {"TEST_PDF_SITE": str(stall.root.with_name("site")), "TEST_PDF_STALL_DIR": str(stall.root),
           "SHERPA_MD_WORKERS": "2"}
    return run_worker_once(code=_WORKER, extra_env=env, **kill)


def _add_sources() -> None:
    """固まる PDF・正常な PDF・名前順で後ろの Excel を足す。"""
    root = pathlib.Path(store.get_world(W)["root_path"])
    _pdf(root / STALL_NAME, "Stalled body")
    _pdf(root / "b.pdf", "Healthy body")
    wb = openpyxl.Workbook()
    wb.active.append(["No", "Content"])
    wb.active.append([1, "Following body"])
    wb.save(root / "z-later.xlsx")


def _published_text() -> str:
    """公開中の ES の索引から取り出した全文書。"""
    base = f"{os.environ['ES_URL'].rstrip('/')}/{','.join(_es_state()['targets'])}"
    urllib.request.urlopen(urllib.request.Request(f"{base}/_refresh", method="POST"), timeout=30).close()
    with urllib.request.urlopen(f"{base}/_search?size=1000", timeout=30) as res:
        return json.dumps([h["_source"] for h in json.load(res)["hits"]["hits"]], ensure_ascii=False)


def test_resumed_worker_publishes_the_rest_and_records_the_stalled_pdf(registered_world, stall, monkeypatch):
    """時間切れの後・ES の書き込みで中断 → 自動再開が正常な PDF と後続の Excel を公開し、固まった PDF だけを失敗として回に残す。"""
    _add_sources()
    stopped_id = _enqueue_refresh(W)
    child = _work(stall, kill_on_http_send="/_bulk")
    assert child.returncode == -9, child.stderr[-2000:]
    assert stall.pids(), "中断の前に PDF の子が固まっていない"
    _wait_stopped()
    _settle_orphan()

    monkeypatch.setenv("SHERPA_RESUME_INTERRUPTED", "1")
    assert W in resume.resume_interrupted()
    child = _work(stall)
    assert child.returncode == 0, child.stderr[-2000:]

    with db._connect() as c:
        run = c.execute("SELECT * FROM ingest_runs WHERE version=%s ORDER BY id DESC LIMIT 1", (W,)).fetchone()
    record = json.dumps(run, ensure_ascii=False, default=str)
    assert run["id"] > stopped_id and run["status"] in ("auto_published", "auto_published_with_flags"), record
    assert STALL_NAME in record and "pdf_extraction_timeout" in record, record
    assert _rows() == []

    published = _published_text()
    assert "Healthy body" in published and "Following body" in published
    assert "Stalled body" not in published
    for pids in stall.pids():
        _assert_reaped(*pids)
