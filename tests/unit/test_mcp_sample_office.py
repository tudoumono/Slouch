"""確認用の一時フォルダだけで、同梱の原本の内容を検証する。"""
import time
from contextlib import closing

import pytest
from test_connectivity_tools import fake
from test_mcp_http_server import window

from sherpa import connectivity_tools as tools
from sherpa import mcp_sample_office


@pytest.mark.slow
@pytest.mark.usefixtures("real_mcp_window")
def test_read_five_formats(window, tmp_path, monkeypatch):
    monkeypatch.setenv("SHERPA_MCP_HTTP_PORT", str(window[0]))
    mcp_sample_office.prepare(tmp_path)
    env = tools._server_env("mcpcheckoffice")
    env["SHERPA_MCP_WORLD_ROOT"] = str(tmp_path)
    with closing(tools._HttpServer(env, "admin")) as server:
        tools._initialize(server)
        session = tools._Session(server, time.monotonic() + tools.TOTAL_TIMEOUT_S)
        tools._row_list(session, False)
        mcp_sample_office.check(session)
        assert {p.suffix for p in tmp_path.iterdir()} == {".xls", ".xlsx", ".docx", ".pptx", ".pdf"}


def test_wrong_legacy_excel_text_fails(fake, tmp_path):
    mcp_sample_office.prepare(tmp_path)
    results = fake.cfg["results"]
    results["list_docs"] = lambda *_: {"body": {"docs": [{"rel_path": p.name} for p in tmp_path.iterdir()]}}
    results["doc_outline"] = {"body": {"doc_id": "stock.xls", "headings": [{"title": "在庫"}]}}
    results["read_doc"] = {"body": {"doc_id": "stock.xls", "text": "別の本文"}}
    with closing(tools._HttpServer({}, "admin")) as server:
        session = tools._Session(server, time.monotonic() + tools.TOTAL_TIMEOUT_S)
        with pytest.raises(tools._Ng, match="本文"):
            mcp_sample_office.check(session)
        assert session.stages[-1]["status"] == "ng"
