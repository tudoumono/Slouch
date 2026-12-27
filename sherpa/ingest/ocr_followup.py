"""公開した OCR を、取り込みの依頼が無いあいだに少しずつ検索へ反映する（取り込みワーカーが呼ぶ）。
OCR ワーカーとは DB の公開の記録だけでつながり、文書の lock を持たないので待たせない。
公開世代が変わった（作り直した）ら、公開済みの文書を全部もう一度反映する。
資料フォルダは順番に巡回し、公開先の固定・送信の許可・止める判断は資料フォルダごとに独立させる。
"""
from __future__ import annotations

import bisect
import logging
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from ..publication import binding, state
from ..store import ocr_followup as rows
from ..store.replace_rows import ReplaceAborted
from . import background, ocr_followup_summary
from . import ocr_followup_outcome as outcome
from . import ocr_followup_target as target

_log = logging.getLogger("sherpa")

# 公開先の読み取りを持つ間は更新・切り替えを断るので、1 回を短く区切る
BATCH = 5
PASS_SEC = 20.0
NEXT_SEC = 10.0       # 続きがあるときの間隔
IDLE_SEC = 60.0
BLOCKED_SEC = 300.0
PAGE = 200            # 待ちが尽きたときに、公開の記録から 1 度に足す文書の数
NAME_LIMIT = 1000     # 進み具合を数えるときに、秘匿名かを確かめる文書の上限

# 接続先・ES・資料フォルダの lock の復旧待ちと、手動待ち。この状態で終えたら、同じ資料フォルダの別の文書へ進まない
_STOPS = ("waiting", "manual")


@dataclass
class _Rounds:
    """巡回と照合の続きの控え。このプロセスの中だけに持つ。失っても最初から見直すだけで、送信の可否には使わない。"""
    worlds: set[str] | None = None                                     # 前の回に登録されていた資料フォルダ
    last: str | None = None                                            # 最後に区切りまで進めた資料フォルダ
    resting: dict[str, float] = field(default_factory=dict)            # 次に見る時刻（monotonic）
    scanned: dict[str, tuple[str, str]] = field(default_factory=dict)  # 照合の続き（世代, 最後に見た文書）


_rounds = _Rounds()


def run_pass(*, should_stop: Callable[[], bool], on_start: Callable[[str], None]) -> float:
    """後追いを 1 区切り進め、次に呼ぶまでの秒数を返す。`should_stop` が真なら次の文書へ進まない。`on_start` は 1 件を始める前に呼ぶ。"""
    worlds = sorted(target.registered_worlds())
    if _rounds.worlds != set(worlds):
        rows.forget_unregistered()
        for known in (_rounds.resting, _rounds.scanned):
            for gone in known.keys() - set(worlds):
                del known[gone]
        _rounds.worlds = set(worlds)
    if not worlds:
        return IDLE_SEC
    deadline = time.monotonic() + PASS_SEC
    waits: dict[str, float] = {}
    for world in _turns(worlds):
        if should_stop() or time.monotonic() >= deadline:
            break
        waits[world] = _visit(world, should_stop, on_start)
        _rounds.resting[world] = time.monotonic() + waits[world]
        if waits[world] == NEXT_SEC:
            _rounds.last = world
            break
    now = time.monotonic()
    return max(NEXT_SEC, min(waits.get(world, _rounds.resting.get(world, now) - now) for world in worlds))


def _turns(worlds: list[str]) -> list[str]:
    """今見てよい資料フォルダを、最後に進めたものの次から順に返す。"""
    if _rounds.last is None:
        # ワーカーは取り込み 1 件ごとに終わる。始まりを固定すると、名前の早い資料フォルダだけが進む
        start = random.randrange(len(worlds))
    else:
        start = bisect.bisect_right(worlds, _rounds.last)
    now = time.monotonic()
    return [world for world in worlds[start:] + worlds[:start] if _rounds.resting.get(world, now) <= now]


def _visit(world: str, should_stop: Callable[[], bool], on_start: Callable[[str], None]) -> float:
    """資料フォルダ 1 つを 1 区切り進め、次に見るまでの秒数を返す（`NEXT_SEC` は続きがある）。"""
    try:
        with rows.exclusive(world) as held:
            if not held:
                return IDLE_SEC
            with target.opened(world) as (live, standby):
                return _advance(world, live, standby, should_stop, on_start)
    except target.NotReady as exc:
        _log.info("OCR の検索への反映を見送りました: world=%s reason=%s", world, exc.reason)
        return BLOCKED_SEC
    except ImportError:
        raise  # 導入の不備で、どの資料フォルダでも同じ
    except Exception as exc:  # noqa: BLE001 - 1 つの資料フォルダの不調で、ほかの巡回を止めない
        _log.warning("OCR の検索への反映に失敗しました（間隔を空けて再試行）: world=%s error=%s", world, type(exc).__name__)
        return BLOCKED_SEC


def _advance(world: str, live: dict[str, Any], standby: list[str], should_stop: Callable[[], bool],
             on_start: Callable[[str], None]) -> float:
    # ① 途中で終わった行を決着させ、止まっているかを見る ② 待ちが尽きていれば足す ③ 進める行があれば、送ってよいかを確かめる ④ 1 件ずつ進める
    generation = live["id"]
    if _stopped(world, generation):
        return IDLE_SEC
    if not rows.has_due(world, generation):
        _refill(world, generation, standby)
        if not rows.has_due(world, generation):
            return IDLE_SEC
    if _held_in_a_row(world, generation):
        _log.info("保留が続いているため、OCR の検索への反映を管理者の再開まで止めています: world=%s", world)
        return IDLE_SEC
    target.check_sending(world, live)
    deadline = time.monotonic() + PASS_SEC
    for _ in range(BATCH):
        if should_stop() or time.monotonic() >= deadline:
            break
        row = rows.claim(world, generation)
        if row is None:
            return NEXT_SEC if _cursor(world, generation) else IDLE_SEC
        on_start(world)
        status = _process(world, row)
        if status in _STOPS or (status == "held" and _held_in_a_row(world, generation)):
            return IDLE_SEC
    return NEXT_SEC


def _held_in_a_row(world: str, generation: str) -> bool:
    """文書によらない理由の保留が続いているか。続いていれば、残りの文書まで保留にしないよう進めない。"""
    return rows.held_streak(world, generation, ignore=outcome.DOCUMENT_REASONS) >= outcome.HELD_STREAK


def _stopped(world: str, generation: str) -> bool:
    """途中で終わった行を決着させ、復旧待ち・手動待ちで止まっているかを返す。公開が動いた文書と公開待ちの文書の行では止めない。"""
    stopped = False
    for row in rows.unsettled(world, generation):
        if _renew(world, row):
            continue
        if row["status"] == "running":
            ended = _settle(row, outcome.ended("failed", "interrupted", sent=True), _recovery_status(row["job"]))
            stopped = stopped or ended in _STOPS
        else:
            stopped = stopped or row["stops"]
    return stopped


def _cursor(world: str, generation: str) -> str:
    """照合の続きの位置。空なら最初から。"""
    seen, after = _rounds.scanned.get(world, (generation, ""))
    return after if seen == generation else ""


def _refill(world: str, generation: str, standby: list[str]) -> None:
    """公開済みで行の無い文書を、前の続きから名前の順に足す。足せたか、最後まで見たら終える。
    区切りごとに全件を照合しないよう、待ちが尽きたときだけ呼ぶ。要らない行は最後まで見たときに消す。
    """
    while True:
        page = rows.unrecorded(world, generation, after=_cursor(world, generation), limit=PAGE)
        documents = target.with_jobs(generation, page)
        rows.record(world, generation, documents)
        after = page[-1]["source_rel_path"] if len(page) == PAGE else ""
        _rounds.scanned[world] = (generation, after)
        if not after:
            rows.prune(world, generation, keep=standby)
        if documents or not after:
            return


def _renew(world: str, row: dict[str, Any]) -> bool:
    """公開が動いた文書の行だけを今の公開に合わせる（無くなっていれば消す）。動いていなければ何もせず False。
    公開待ちの行は変えずに True を返す（実行中のまま残った行も、同じ中身で公開が済んだ後に決着させる）。
    """
    current = target.published_document(world, row["generation"], row["source_rel_path"])
    if current is None:
        if target.is_excluded(row["source_rel_path"]):
            rows.discard(row)
        else:
            rows.forget(row)
    elif (current["job"], current["source_content_hash"]) == (row["job"], row["source_content_hash"]):
        return False
    else:
        rows.record(world, row["generation"], [current])
    return True


def _process(world: str, row: dict[str, Any]) -> str:
    """1 件を進め、終えた状態を返す。"""
    refusal = target.document_refusal(world, row)
    if refusal:
        status = _finish(row, outcome.refused(refusal, now=time.time()))
        if refusal == "publication_changed":
            _renew(world, row)
        return status
    sent = False
    try:
        with background.followup_scope():
            result = outcome.checked(_sync_document(world, row["source_rel_path"], row["job"], row["saved_only"]))
            sent = result["sent"]
            if result["state"] != "done":
                background.raise_if_stop_requested()  # 停止要求で止まった回を、保留や失敗に数えない
    except background.LowDiskStop:
        return _settle(row, outcome.ended("held", "low_disk"), {})
    except background.StopRequested:
        return _finish(row, outcome.released("stop_requested", sent=sent))
    except ImportError:
        _finish(row, outcome.released("module_missing"))  # 文書の失敗ではなく導入の不備
        raise
    except (ReplaceAborted, Exception) as exc:  # noqa: BLE001 - 文書 1 件の境界。失敗を行に残して決着させる
        # 例外の文には本文や接続先が入りうるので、型だけを残す
        result = outcome.ended("failed", "error:" + type(exc).__name__, sent=True)
    return _settle(row, result, {} if result["state"] == "done" else _recovery_status(row["job"]))


def _settle(row: dict[str, Any], result: dict[str, Any], recovery: dict[str, Any]) -> str:
    return _finish(row, outcome.decide(result, recovery, attempts=row["attempts"], now=time.time()))


def _finish(row: dict[str, Any], ended: outcome.Outcome) -> str:
    # 送ったかもしれない文書は、間に別の理由の回が入っても、自動では送り直さない
    saved_only = ended.status in ("pending", "waiting") and (ended.saved_only or row["saved_only"])
    written = rows.finish(row, **{**asdict(ended), "saved_only": saved_only})
    log = _log.info if ended.status in ("done", "pending") else _log.warning
    log("OCR の検索への反映: world=%s job=%s state=%s reason=%s attempts=%s recorded=%s",
        row["world"], row["job"], ended.status, ended.reason, row["attempts"], written)
    return ended.status


def _sync_document(world: str, source_rel_path: str, job: str, saved_only: bool) -> Any:
    from ..es import ocr_index
    return ocr_index.sync_document(world, source_rel_path, job=job, saved_only=saved_only)


def _recovery_status(job: str) -> dict[str, Any]:
    from .. import infinity_recovery
    return infinity_recovery.status(job)


def _allow_manual_check(job: str) -> None:
    from .. import infinity_recovery
    # 受け付けない場合（回数の上限で手動待ちにした文書など）も行は戻す。接続先が手動待ちのままなら、次の回は送らずに手動待ちへ戻る
    infinity_recovery.request_manual_retry(job)


def summary(world: str) -> dict[str, Any]:
    """公開中の世代の進み具合（`state`・`reason`・`pending`・`failed`・`done`・`bytes_added`）。何も変えない。"""
    data = state.read(world)
    if not data:
        return ocr_followup_summary.empty("publication_missing")
    live = data["live"]
    generation = live["id"]
    with binding.select(world, live):
        groups = rows.tally(world, generation)
        if not groups:
            return ocr_followup_summary.empty()
        excluded = 0
        if any(group["status"] is None for group in groups):
            # 秘匿名かは SQL で決められない。残りが多い間は上限で打ち切り、上限より後ろの秘匿名は待ちに数える
            names = rows.unrecorded(world, generation, after="", limit=NAME_LIMIT)
            excluded = len(names) - len(target.with_jobs(generation, names))
        blocked = "publication_busy" if data["busy"] or live["status"] != "ready" else target.sending_refusal(world, live)
    return ocr_followup_summary.summarize(
        groups, excluded=excluded, bytes_added=rows.bytes_added(world, generation), blocked=blocked)


def retry(world: str) -> int:
    """公開中の世代で止まっている文書（復旧待ち・保留・手動待ち・失敗）を待ちに戻し、戻した数を返す。送信は次の回が許可を確かめてから行う。
    守ること: 管理者の明示的な操作からだけ呼ぶ（手動待ちの文書に、接続先の復旧の確認を 1 回許すため）。
    """
    data = state.read(world)
    if not data:
        return 0
    generation = data["live"]["id"]
    # 行より先に許す。許可を保存できなければ例外で終わり、行は止まったまま残る
    for row in rows.unsettled(world, generation):
        if row["status"] == "manual":
            _allow_manual_check(row["job"])
    return rows.retry(world, generation)
