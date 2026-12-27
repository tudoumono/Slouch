"""`ocr_page_live_check.py` の表示の整形（記録の末尾・仕事の行の内訳・片付けの結果・まとめと終了コード）。

守ること: 渡された値だけを使う（データベース・Docker・環境変数・台本の定数に触らない）。
"""
from __future__ import annotations


def _tail(text: str, lines: int = 3) -> str:
    return " | ".join(text.strip().splitlines()[-lines:])[:400]


def _states(rows: list[dict]) -> str:
    return "・".join(f"{s} {sum(1 for r in rows if r['status'] == s)}" for s in sorted({r["status"] for r in rows})) or "なし"


def _left_line(left: list[str]) -> str:
    return f"片付け: {'残した物なし' if not left else '残った物 → ' + '・'.join(left)}"


def _report(results: list, left: list[str], blockers: list[str], rehearse: bool) -> int:
    print("\n== まとめ ==")
    order = {"OK": 0, "NG": 0, "未確認": 0}
    for r in sorted(results, key=lambda r: r.key):
        mark = "OK" if r.ok else ("未確認" if r.ok is None else "NG")
        order[mark] += 1
        print(f"[{mark}] {r.label}")
    for b in blockers:
        print(f"本物の OCR のワーカーを起こせない理由: {b}")
    print("\n" + _left_line(left))
    note = "（予行＝偽の推論。本物の OCR の確かめではありません）" if rehearse else ""
    print(f"\n{'NG があります' if order['NG'] else 'NG なし'}・OK {order['OK']}・NG {order['NG']}・未確認 {order['未確認']}"
          f"（時間とメモリの数字は合否にしない）{note}")
    return 1 if order["NG"] or left else 0
