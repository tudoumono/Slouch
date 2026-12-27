"""Infinity の一時的な障害からの復旧の状態遷移と上限。通信・保存・待ちはしない（保存形の dict を受け取り、新しい dict を返す）。

守ること: 確認の回数・待ち時間・再開は、行う前に数えて保存する（途中で落ちても、再起動で上限が増えない）。
守ること: 保存形に鍵・接続先・送った文・応答の本文を入れない。
守ること: 最初の障害からの経過は、復旧・手動再開・時計の逆行で減らさない（障害を繰り返しても上限が延びない）。
"""
from __future__ import annotations

from typing import Literal

from .embed_request import EmbedFailure

WAITING, RECOVERED, MANUAL, FAILED = "waiting", "recovered", "manual", "failed"
UNKNOWN = "unknown"  # 記録に無い原因・上限。空で返すと「無かった」と区別できない

MAX_CONSECUTIVE = 12
MAX_CHECKS = 36
MAX_WAIT_SECONDS = 6 * 60 * 60
MAX_ELAPSED_SECONDS = 24 * 60 * 60  # 最初の障害からの実時間。プロセスの停止中と、復旧して動いていた間も含む
MAX_RESUMES = 6
FIRST_WAIT = 30
LONGEST_WAIT = 900
LEASE_SECONDS = 120  # 1 回の確認を 1 つのスレッドが受け持つ期限。確認の途中で落ちたときだけ、これを過ぎてからほかが引き継ぐ
MANUAL_INTERVAL = 60  # 手動再開を続けて受け付けない間隔。連打で上限を超えた確認を重ねさせない
_CLOCK_SLACK = 60

Action = Literal["open", "blocked", "wait", "busy", "lost", "probe"]
Verdict = Literal["ok", "transient", "fatal"]


def interval(consecutive: int) -> int:
    """続けて `consecutive` 回目の確認の前に待つ秒数。"""
    return min(FIRST_WAIT * 2 ** (consecutive - 1), LONGEST_WAIT)


def reason_of(failure: EmbedFailure) -> str:
    if failure.kind == "http":
        return f"http_{failure.status}"
    return "timeout" if failure.kind == "timeout" else "transport"


def origin_of(data: dict) -> EmbedFailure:
    """保存してある元の障害。"""
    return EmbedFailure(**data["origin"])


def generation(data: dict) -> int:
    """送信を許した時点の世代。再開のたびに進むので、前の世代の遅れて届いた失敗を新しい障害に数えない。"""
    return data.get("resumes", 0)


def is_open(data: dict) -> bool:
    return data.get("state") in (None, RECOVERED)


def refresh(data: dict, now: float) -> dict:
    """読み込んだ状態に今の時刻を反映する。自動の待機が総経過時間の上限を過ぎていれば手動待ちにする。変化が無ければ `data` 自身を返す。
    復旧済みは上限を過ぎても止めない。確認中は受け持ちの期限まで結果を待つ（確認を重ねさせない）。
    """
    if not data.get("state"):
        return data
    data = _observe(data, now)
    checking = data.get("claim") and _pending(data["lease_until"], now, LEASE_SECONDS)
    if data["state"] != WAITING or checking or not _expired(data, now):
        return data
    return _expire(data)


def _observe(data: dict, now: float) -> dict:
    """最初の障害からの経過を進める。開始時刻との差で求めると時計の逆行で縮むため、進んだ分だけを足していく。"""
    at = data.get("elapsed_at")
    if at is None:
        # この項目が無い頃の記録では、予約した待ちの累積と次の確認の時刻を経過の下限として使う
        at = data.get("next_at") or int(now)
        data = {**data, "elapsed_at": at, "elapsed_seconds": data.get("wait_seconds", 0)}
    # 小さな差は保存しない。送信のたびの書き込みと、時計が少しずれたプロセス間での二重の加算を避ける
    if abs(now - at) < _CLOCK_SLACK:
        return data
    return {**data, "elapsed_at": int(now), "elapsed_seconds": _elapsed(data, int(now))}


def _elapsed(data: dict, now: float) -> float:
    return data["elapsed_seconds"] + max(0, now - data["elapsed_at"])


def _expired(data: dict, now: float) -> bool:
    """手動再開で許した 1 回は、上限を過ぎた後に人が選んだものなので止めない。"""
    return not data.get("manual_retry") and _elapsed(data, now) > MAX_ELAPSED_SECONDS


def _expire(data: dict) -> dict:
    return {**data, "state": MANUAL, "limit": "elapsed_seconds", "claim": None, "lease_until": None, "next_at": None}


def action(data: dict, now: float) -> Action:
    """次にすること（`data` は `refresh` 済み）。open＝送ってよい／blocked＝人の対応待ち／wait＝確認の時刻まで待つ／busy＝ほかが確認中／lost＝確認が途中で消えた／probe＝確認する"""
    if is_open(data):
        return "open"
    if data["state"] != WAITING:
        return "blocked"
    if data.get("claim"):
        return "busy" if _pending(data["lease_until"], now, LEASE_SECONDS) else "lost"
    return "wait" if _pending(data["next_at"], now, LONGEST_WAIT) else "probe"


def _pending(at: float, now: float, longest: int) -> bool:
    """`at` がまだ先か。予約した長さより先に見えるのは時計が戻ったときなので、いつまでも待たずに期限が来た扱いにする。"""
    return 0 < at - now <= longest + _CLOCK_SLACK


def begin(data: dict, failure: EmbedFailure, now: float) -> dict:
    """新しい障害の始まり。累積の数は引き継ぐ。"""
    origin = {"kind": failure.kind, "status": failure.status, "error_type": failure.error_type}
    reason = reason_of(failure)
    return reserve({**data, "state": WAITING, "reason": reason, "last_reason": reason, "origin": origin,
                    "consecutive": 0}, now)


def reserve(data: dict, now: float) -> dict:
    """次の確認 1 回と、その前の待ち時間を数えておく。どれかの上限を超えるなら手動待ち（`reason` は元の障害のまま）。
    手動再開で許した 1 回が済んでいれば、上限に余りがあっても手動待ちへ戻す。
    """
    counted = {**_observe(data, now), "claim": None, "lease_until": None, "manual_retry": False}
    if data.get("manual_retry"):
        return {**counted, "state": MANUAL, "next_at": None}
    consecutive, checks = data["consecutive"] + 1, data.get("total_checks", 0) + 1
    wait = interval(consecutive)
    waited = data.get("wait_seconds", 0) + wait
    over = next((name for name, value, limit in (
        ("resumes", generation(data) + 1, MAX_RESUMES), ("consecutive", consecutive, MAX_CONSECUTIVE),
        ("total_checks", checks, MAX_CHECKS), ("wait_seconds", waited, MAX_WAIT_SECONDS),
        ("elapsed_seconds", _elapsed(counted, now) + wait, MAX_ELAPSED_SECONDS)) if value > limit), None)
    if over:
        return {**counted, "state": MANUAL, "limit": over, "next_at": None}
    return {**counted, "consecutive": consecutive, "total_checks": checks, "wait_seconds": waited,
            "next_at": int(now) + wait}


def claim(data: dict, token: str, now: float) -> dict:
    """予約済みの確認を 1 つのスレッドが受け持つ。"""
    return {**data, "claim": token, "lease_until": int(now) + LEASE_SECONDS}


def release(data: dict) -> dict:
    """確認を送る前に中止した受け持ちを返す。予約は数えたまま残し、次の呼び出しが同じ 1 回を使う。"""
    return {**data, "claim": None, "lease_until": None}


def allow_manual_check(data: dict, now: float) -> dict | None:
    """手動待ちのジョブに確認を 1 回だけ許す。累積は消さずに足す。手動待ちでない（`failed` を含む）・直前に受け付けたばかりなら None。"""
    if data.get("state") != MANUAL or _pending(data.get("manual_at", 0) + MANUAL_INTERVAL, now, MANUAL_INTERVAL):
        return None
    return {**data, "state": WAITING, "manual_retry": True, "manual_at": int(now), "next_at": int(now),
            "consecutive": data["consecutive"] + 1, "total_checks": data.get("total_checks", 0) + 1}


def settle(data: dict, verdict: Verdict, reason: str | None, now: float) -> dict:
    """受け持った確認の結果。自動の再開は、送り直す前にここで数える。確認の間に総経過時間の上限を過ぎたら、成功でも再開しない。"""
    if verdict == "transient":
        return reserve({**data, "last_reason": reason}, now)
    data = _observe(data, now)
    if verdict == "ok" and _expired(data, now):
        return _expire(data)
    done = {**data, "claim": None, "lease_until": None, "next_at": None, "manual_retry": False}
    if verdict == "ok":
        return {**done, "state": RECOVERED, "resumes": generation(data) + 1, "limit": None}
    return {**done, "state": FAILED, "reason": reason, "last_reason": reason}


def view(data: dict) -> dict:
    """画面などへ渡す状態。記録が無ければ空。`wait_seconds` は待ち時間の累積、`next_at` は待機中だけ値を持つ。
    `first_reason` は今の障害の始まり、`last_reason` は最後に失敗した確認の原因。`limit` は手動待ちだけ値を持つ。記録に無いものは `unknown`。
    """
    if not data.get("state"):
        return {}
    # `last_reason` が無い頃の記録でも、復旧の失敗なら `reason` が最後の原因
    last = data.get("last_reason") or (data["reason"] if data["state"] == FAILED else None)
    return {"state": data["state"], "reason": data["reason"], "first_reason": reason_of(origin_of(data)),
            "last_reason": last or UNKNOWN,
            "limit": (data.get("limit") or UNKNOWN) if data["state"] == MANUAL else None,
            "consecutive": data["consecutive"],
            "total_checks": data.get("total_checks", 0), "wait_seconds": data.get("wait_seconds", 0),
            "resumes": generation(data), "next_at": data["next_at"]}
