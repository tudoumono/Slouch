"""PDF の抽出を専用の子プロセスに任せ、資料ごとの時間上限で止める親側。

期限を過ぎた子はプロセスグループごと止め、終了を回収してから作業フォルダを消す。成果物は成功を確かめてから移す。
設計: docs/design/rag.md「人向け MD と RAG 正本の作り分け（マージの実際）」
"""
from __future__ import annotations

import json
import logging
import multiprocessing
import os
import shutil
import signal
import tempfile
import threading
import time
from pathlib import Path

from . import child_registry, pdf_child, pdf_handoff

_log = logging.getLogger("sherpa.ingest.convert")

PDF_TIMEOUT_SEC = 900            # 1 資料の抽出の上限（暫定）
_START_TIMEOUT_SEC = 120
_STOP_WAIT_SEC = 10
_POLL_SEC = 0.5
_MAX_REPLY_BYTES = 64 * 1024
_RECYCLE_RSS_KB = 1024 * 1024    # 大きい PDF を処理した子はメモリを抱えたままになるので使い回さない


class PdfTimeout(Exception):
    """1 資料の抽出が上限を超え、子を止めて回収した。"""


class PdfChildCrashed(RuntimeError):
    """子が結果を返さずに終わった・起動や停止ができない・受け渡しが壊れている（資料の時間切れとは分ける）。"""


class PdfCancelled(Exception):
    """先読みを終えるため、処理中の子を止めた。"""


class PdfChild:
    """使い回す子 1 つ。同時に使うのは 1 スレッドだけ。止めた後の次の依頼では新しい子を起動する。"""

    def __init__(self, cancelled: threading.Event | None = None):
        self._cancelled = cancelled
        self._proc = None
        self._conn = None

    def extract(self, path: Path, rel: str, assets_dir: Path | None, *, render: bool,
                guard: bool = False, text: bool = True):
        """PDF 1 件を抽出して `Prefetched` を返す。`assets_dir` を渡すと、成功したときだけ素材をそこへ移す。

        例外: 時間切れ `PdfTimeout`・子の異常 `PdfChildCrashed`・子や親の入出力 `OSError`・中身の誤り `PdfChildError`。
        """
        if assets_dir is not None:
            assets_dir.parent.mkdir(parents=True, exist_ok=True)
        # 素材を rename で移せるよう、作業フォルダは公開前の置き場と同じ場所に作る
        work = Path(tempfile.mkdtemp(prefix=".pdf-", dir=assets_dir.parent if assets_dir is not None else None))
        try:
            self._call({"kind": "extract", "path": str(path), "rel": rel, "work": str(work), "render": render,
                        "assets": assets_dir.name if assets_dir is not None else None, "guard": guard, "text": text})
            try:
                got = pdf_handoff.load(work, assets_dir)
            except (KeyError, TypeError, ValueError) as exc:
                raise PdfChildCrashed("PDF の抽出結果の受け渡しが壊れています") from exc
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if got.max_rss_kb > _RECYCLE_RSS_KB:
            self.close()
        return got

    def quality(self, path: Path) -> tuple[str, float]:
        """文字の層の品質（`pdf_md._pdf_quality_and_avg`）を子で求める。"""
        quality, average = self._call({"kind": "quality", "path": str(path)})["quality"]
        return str(quality), float(average)

    def close(self) -> None:
        try:
            self._stop()
        except PdfChildCrashed:
            _log.error("PDF の抽出の子を停止できませんでした", exc_info=True)

    def _call(self, request: dict) -> dict:
        try:
            self._ensure_started()
            self._conn.send_bytes(json.dumps(request).encode("ascii"))
            reply = self._receive(PDF_TIMEOUT_SEC)
        except (EOFError, OSError) as exc:
            code = self._stop()
            raise PdfChildCrashed(f"PDF の抽出の子が異常終了しました（終了コード {code}）") from exc
        except BaseException:
            self._stop()                          # 返事を読み残した子を次の資料に使わない
            raise
        if reply["status"] == "ok":
            return reply
        if reply["errno"] is not None:
            raise OSError(reply["errno"], os.strerror(reply["errno"]))
        raise pdf_handoff.child_error(reply["error"])

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._stop(group=False)                   # 終了を確かめた pid は再利用されうるので、グループへは送らない
        ctx = multiprocessing.get_context("spawn")
        conn, child_conn = ctx.Pipe()
        try:
            proc = ctx.Process(target=pdf_child.main, args=(child_conn, os.getpid()), daemon=True, name="pdf-extract")
            proc.start()
        except BaseException:
            conn.close()
            raise
        finally:
            child_conn.close()                    # 親に残すと、子が消えても EOF にならない
        self._proc, self._conn = proc, conn
        try:
            self._receive(_START_TIMEOUT_SEC)
        except PdfTimeout as exc:
            raise PdfChildCrashed("PDF の抽出の子を起動できませんでした") from exc

    def _receive(self, limit: float) -> dict:
        deadline = time.monotonic() + limit
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PdfTimeout
            if self._cancelled is not None and self._cancelled.is_set():
                raise PdfCancelled
            if self._conn.poll(min(remaining, _POLL_SEC)):
                return json.loads(self._conn.recv_bytes(_MAX_REPLY_BYTES))

    def _stop(self, *, group: bool = True) -> int | None:
        """子をグループごと止めて回収し、終了コードを返す。回収できなければ `PdfChildCrashed`。"""
        proc, conn = self._proc, self._conn
        self._proc = self._conn = None
        if conn is not None:
            conn.close()
        if proc is None:
            return None
        pid = proc.pid
        if group:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass                              # グループを作る前・既に終了。下の kill と join で確かめる
        proc.kill()
        proc.join(_STOP_WAIT_SEC)
        code = proc.exitcode
        if code is None:
            raise PdfChildCrashed(f"PDF の抽出の子を停止できません（pid {pid}）")
        child_registry.unregister(pid)
        proc.close()
        return code


class PdfChildPool:
    """先読みの担当スレッドが使い回す子の置き場。同時に動く子の数は、呼び出すスレッドの数で決まる。"""

    def __init__(self) -> None:
        self._cancelled = threading.Event()
        self._idle: list[PdfChild] = []

    def run(self, job):
        """先読み 1 件（`md_prefetch.Job`）。時間切れは例外にせず `timed_out` で返す（親でやり直させない）。"""
        from .md_prefetch import Prefetched, source_stat
        stat = source_stat(job.path)
        try:
            child = self._idle.pop()
        except IndexError:
            child = PdfChild(self._cancelled)
        try:
            return child.extract(Path(job.path), job.rel, Path(job.assets_dir) if job.assets_dir else None,
                                 render=job.render, guard=True)
        except PdfTimeout:
            return Prefetched(job.arm_name, None, False, [], None, stat, timed_out=True)
        finally:
            self._idle.append(child)

    def cancel(self) -> None:
        """処理中の子を止めさせる（担当スレッドが自分の子を止めて戻る）。"""
        self._cancelled.set()

    def close(self) -> None:
        """担当スレッドが全て戻った後に呼ぶ。"""
        while self._idle:
            self._idle.pop().close()
