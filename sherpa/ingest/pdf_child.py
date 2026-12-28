"""PDF の抽出を行う子プロセス（起動と停止は `pdf_bound`）。

DB・system_settings・ネットワーク・モデルは使わない。書き込むのは依頼ごとの作業フォルダだけ。
設計: docs/design/rag.md「人向け MD と RAG 正本の作り分け（マージの実際）」
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path

from . import child_registry, pdf_handoff

_log = logging.getLogger("sherpa.ingest.convert")


def main(conn, parent_pid: int) -> None:
    """依頼を 1 件ずつ処理する。親が pipe を閉じたら終わる。"""
    os.setsid()                                   # 画像の復号が起動する外部コマンドも、親がグループごと止められるように
    child_registry.guard_parent(parent_pid, mode="group")
    from . import evidence, md_prefetch  # noqa: F401  読み込みの時間を資料の期限に含めない
    from .derived import convert, evidence_build, pdf_md, plan  # noqa: F401
    _send(conn, {"status": "ready"})
    while True:
        try:
            request = json.loads(conn.recv_bytes())
        except EOFError:
            return
        _send(conn, _answer(request))


def _send(conn, message: dict) -> None:
    conn.send_bytes(json.dumps(message).encode("ascii"))


def _answer(request: dict) -> dict:
    from .derived import pdf_md
    from .md_prefetch import _max_rss_kb
    path = Path(request["path"])
    try:
        if request["kind"] == "quality":
            return {"status": "ok", "quality": list(pdf_md._pdf_quality_and_avg(path))}
        started = time.monotonic()
        work = Path(request["work"])
        got = compute(path, request["rel"], request["render"],
                      str(work / request["assets"]) if request["assets"] is not None else None,
                      guard=request["guard"], text=request["text"])
        got.elapsed_ms = (time.monotonic() - started) * 1000
        got.max_rss_kb = _max_rss_kb()
        pdf_handoff.save(work, got)
        return {"status": "ok"}
    except MemoryError:
        raise                                     # 子ごと終わらせ、親に異常終了として扱わせる
    except Exception as exc:
        _log.warning("PDF の抽出に失敗しました: %s", path.name, exc_info=True)
        return {"status": "error", "error": type(exc).__name__,
                "errno": exc.errno if isinstance(exc, OSError) else None}


def compute(path: Path, rel: str, render: bool, assets_dir: str | None, *, guard: bool = True, text: bool = True):
    """① 入口ガードの再判定（`guard`）② 本文（`text`。vision が担当なら行わない）③ Evidence と人向け MD ④ 素材の書出しと描画。

    中身が原因の Evidence・描画の失敗は `evidence_error` に入れて返す（親が失敗の知らせにする）。OSError とメモリ不足は送出する。
    """
    from .arms import pdf_text_arm
    from .derived import convert, pdf_md, plan
    from .md_prefetch import Prefetched, source_stat

    got = Prefetched("pdf_text" if text else "vision", None, False, [], None, source_stat(path))
    if guard and plan._precheck_target(path, ".pdf", {".pdf"})[0] != "ok":
        got.guard_ok = False
        return got
    if text:
        got.result = pdf_text_arm.PdfTextArm().convert(path)
    else:
        got.partial = None                        # vision の本文は親が作るので、部分抽出の判定も親が行う
    if got.result is None:                        # 失敗の理由の判定に使う値も、親で PDF を開き直さずに済むよう子で求める
        got.pdf_quality = pdf_md._pdf_quality_and_avg(path)
        got.pdf_encrypted = pdf_md._pdf_is_encrypted(path)
    try:
        _extract(got, path, rel, render, assets_dir)
    except MemoryError:
        raise
    except Exception as exc:
        if isinstance(exc, OSError) and exc.errno is not None:
            raise
        _log.warning("PDF の Evidence を作れませんでした: %s", rel, exc_info=True)
        got.evidence = got.rendered = None
        got.assets_ready = False
        got.evidence_error = exc
        if assets_dir is not None:
            shutil.rmtree(assets_dir, ignore_errors=True)
    if got.result is not None:
        convert._check_partial_extraction(path, got.result.md, rel, None, got.partial)
    return got


def _extract(got, path: Path, rel: str, render: bool, assets_dir: str | None) -> None:
    from . import evidence as ingest_evidence
    from .derived import evidence_build, pdf_md

    evidence = ingest_evidence.extract(path)
    if got.result is not None:
        pdf_md._apply_pdf_human_md(got.result, evidence, path)
    if assets_dir is None:
        got.evidence = evidence
        return
    if render:
        got.rendered = evidence_build._render_evidence_for_prefetch(path, rel, evidence, Path(assets_dir))
    else:
        evidence_build._extract_evidence_assets(path, path, evidence, Path(assets_dir), rel)
        got.evidence = evidence
    got.assets_ready = True
