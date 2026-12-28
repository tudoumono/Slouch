"""派生物の作り直しで、PDF の抽出を時間上限つきの子に任せる段と、時間切れの知らせ。"""
from __future__ import annotations

import weakref
from pathlib import Path

from .. import md_prefetch, pdf_bound
from . import base, build_cache, build_notices, build_run, convert, pdf_md, plan, sigs

TIMEOUT_REASON = "pdf_extraction_timeout"


class _BoundedArm:
    """PDF を担当するアームの代わり。受理の判定は元のアームのまま、PDF を読む計算だけを子に任せる。"""

    def __init__(self, arm, run: build_run._BuildRun, fs: build_run._FileState, child: pdf_bound.PdfChild):
        self._arm, self._run, self._fs, self._child = arm, run, fs, child
        self.halt: BaseException | None = None    # 時間切れとシステムの障害。アームの失敗として丸めさせない

    def __getattr__(self, name):
        return getattr(self._arm, name)

    def convert(self, path):
        run, fs = self._run, self._fs
        text = self._arm.name == "pdf_text"
        try:
            pre = self._child.extract(
                Path(path), fs.rel, run.dr_rag / (fs.rel + ".assets"),
                render=not plan._vlm_observation_possible(), text=text)
        except (pdf_bound.PdfTimeout, pdf_bound.PdfChildCrashed, OSError) as exc:
            self.halt = exc
            raise
        adopt(fs, pre)
        fs.pre = pre
        # vision は Evidence を先に取る（時間切れになる PDF をモデルへ送らない）
        return pre.result if text else self._arm.convert(path)


def _child(run: build_run._BuildRun) -> pdf_bound.PdfChild:
    """この回で使い回す子。回の状態が捨てられるときに止める。"""
    if run.pdf_child is None:
        run.pdf_child = pdf_bound.PdfChild()
        weakref.finalize(run, run.pdf_child.close)
    return run.pdf_child


def run_arm(run: build_run._BuildRun, fs: build_run._FileState) -> None:
    """先読みの結果が無い PDF を変換する（`fs.arm_name`・`fs.result`・`fs.pre` を決める）。時間切れなら `fs.timed_out` を立てる。"""
    child = _child(run)
    proxies = {arm.name: _BoundedArm(arm, run, fs, child) for arm in run.enabled if arm.name in ("pdf_text", "vision")}
    halt = None
    try:
        pdf_md.decide_quality(fs.rp, child)
        try:
            fs.arm_name, fs.result = convert._convert_with_arms(
                fs.conv_path, [proxies.get(arm.name, arm) for arm in run.enabled])
        except Exception:
            if all(proxy.halt is None for proxy in proxies.values()):
                raise
        for proxy in proxies.values():
            halt, proxy.halt = proxy.halt, None
            if halt is not None:
                raise halt
    except pdf_bound.PdfTimeout:
        fs.timed_out = True
    finally:
        halt = None                               # 例外とフレームの循環で run が残ると、子の停止が遅れる


def adopt(fs: build_run._FileState, pre) -> None:
    """子が求めた品質と暗号化の判定を引き継ぐ（親で PDF を開き直さない）。"""
    fs.pdf_encrypted = pre.pdf_encrypted
    if pre.pdf_quality is not None and pre.source_stat == md_prefetch.source_stat(fs.rp):
        pdf_md.remember_quality(pdf_md._pdf_quality_cache_key(fs.rp), pre.pdf_quality)


def is_encrypted(fs: build_run._FileState) -> bool:
    return fs.pdf_encrypted if fs.pdf_encrypted is not None else pdf_md._pdf_is_encrypted(fs.rp)


def _remember_timeout(run: build_run._BuildRun, fs: build_run._FileState) -> None:
    """時間切れになった内容をこの回だけ覚える。ハッシュを取った後に原本が変わっていれば覚えない。"""
    stat, content_hash = run.content_hash_memo.get(fs.rel, (None, None))
    if stat is not None and content_hash is not None and stat == md_prefetch.source_stat(fs.rp):
        run.pdf_timeout_hashes.add(content_hash)


def same_content_timed_out(run: build_run._BuildRun, fs: build_run._FileState) -> bool:
    """この回で時間切れになった PDF と同じ内容か。選んだ資料の再変換では必ず抽出するので False。"""
    if run.only is not None or not run.pdf_timeout_hashes:
        return False
    if build_cache._content_hash(run, fs.rp, fs.rel) not in run.pdf_timeout_hashes:
        return False
    base._log.info("同じ内容の PDF がこの更新で時間切れになっているため、抽出を省きます: %s", fs.rel)
    return True


def publish_timeout(run: build_run._BuildRun, fs: build_run._FileState) -> None:
    """時間切れの知らせを出して失敗に数える。変換結果キャッシュへは保存しない。"""
    _remember_timeout(run, fs)
    build_notices._publish_failed_size_notice(
        run, fs.rp, fs.rel, TIMEOUT_REASON, {"timeout_sec": pdf_bound.PDF_TIMEOUT_SEC})
    fs.human_md_sig_for_rel = sigs._current_pdf_human_md_sig()   # 今の版で評価済みの印（全件の作り直しを繰り返さない）
    fs.done_label = "失敗"
