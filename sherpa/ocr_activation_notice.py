"""OCR が見本専用のときの案内（稼働状況・導入状況・取り込み画面で共通）。
設計: docs/design/operations.md「起動・停止・状態」
"""
from __future__ import annotations

import logging
from typing import NamedTuple

import psycopg

from .store.worlds import list_worlds_db

_log = logging.getLogger(__name__)
_TIMEOUT_SEC = 2


class Notice(NamedTuple):
    """status は `ops_resources` の状態と同じ値（ok／incomplete／ng）。"""
    status: str
    message: str


NOT_REGISTERED = Notice("ok", "現在は見本のみです。"
                              "OCR が有効な場合は、初回の資料取り込みの成功後に自動で切り替わります。")
INGESTING = Notice("incomplete", "まだ登録資料を読み取れません（現在は見本のみ）。"
                                 "OCR が有効な場合は、取り込みの成功後に自動で切り替わります。")
NOT_SWITCHED = Notice("ng", "取り込み済みの資料がありますが、まだ登録資料を読み取れません（現在は見本のみ）。"
                            "OCR が有効でも切り替わらない場合は、サーバーの Slouch ディレクトリで make up を実行してください。")
UNKNOWN = Notice("incomplete", "現在は見本のみです。資料の登録状況を確認できませんでした。")


def samples_only_notice() -> Notice:
    """見本専用と判定された後にだけ呼ぶ。資料フォルダの登録状況から案内を選ぶ。"""
    try:
        # 守ること: 期限を両方渡す（省くと DB の初期化が走る）。
        rows = list_worlds_db(connect_timeout=_TIMEOUT_SEC, statement_timeout_ms=_TIMEOUT_SEC * 1000)
    except (psycopg.Error, OSError) as exc:
        _log.warning("OCR の案内に使う資料の登録状況を取得できません（%s）", type(exc).__name__)
        return UNKNOWN
    if not rows:
        return NOT_REGISTERED
    # last_sig は取り込みの開始時に空になり、成功時に確定する。1 件でも確定済みなら切り替わっているはず。
    return NOT_SWITCHED if any(row["last_sig"] for row in rows) else INGESTING
