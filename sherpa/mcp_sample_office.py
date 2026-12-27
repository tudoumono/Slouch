"""同梱した架空の Office・PDF 原本を MCP の形式別の道具と本文で照合する。"""
from pathlib import Path
from shutil import copyfile

from . import connectivity_office
from . import connectivity_tools as tools

# fixtures/eval_v020（配送料金）、eval_v021（備品貸出）、eval/office_ja と旧 Excel の見本。
_SAMPLES = {
    "stock.xls": ("在庫", "見本の在庫数"),
    "rates.xlsx": ("基本料金", "上限重量"),
    "shipping.docx": ("配送料金計算", "重量区分"),
    "loan.pptx": ("貸出条件の改定案", "返却期限"),
    "guide.pdf": ("E-PDF-101", "ACCOUNT_NO"),
}


def prepare(root: Path) -> None:
    """MCP が一覧に出す道具を決める前に、見本を置く。"""
    for name in _SAMPLES:
        copyfile(Path(__file__).with_name("office_samples") / name, root / name)


def check(session) -> None:
    tools._fail([("list_docs", tools._list_docs(session))])
    if session.list_stage["status"] == "incomplete" or session.more_docs:
        raise tools._Incomplete("見本の一覧を最後まで取得できませんでした。")
    if sorted(d["rel_path"] for d in session.docs + session.added_docs) != sorted(_SAMPLES):
        raise tools._Ng("Office・PDF の一覧が見本と一致しません。")

    for name, (title, text) in _SAMPLES.items():
        label, tool = connectivity_office.FORMATS[Path(name).suffix]
        if tool and tool not in session.tools:
            raise tools._Ng(f"MCP の一覧に {tool} がありません。")
        requests = connectivity_office.read_requests(tool, name)
        calls = tools._calls(session, requests, prefix=label + " ・ ")
        tools._fail(calls)
        outline, body = (call.body for _, call in calls[-2:])
        if tool:
            field = tool.partition("_")[2]
            values = calls[0][1].body[field]
            key = {"slides": "texts", "sheets": "name"}.get(field, "text")
            if not any(isinstance(item, dict) and title in str(item.get(key)) for item in values):
                _mismatch(session, -3, label, "形式別の読み取り結果")
        if not any(isinstance(h, dict) and title in str(h.get("title")) for h in outline["headings"]):
            _mismatch(session, -2, label, "見出し")
        if text not in body["text"]:
            _mismatch(session, -1, label, "本文")


def _mismatch(session, index, label, part):
    reason = f"{label} の{part}が見本と一致しません。"
    session.stages[index].update(status="ng", detail=reason)
    raise tools._Ng(reason)
