"""埋め込みの送信・再試行・失敗の分類。"""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import enum
import json
import logging
import re
import socket
import threading
import time
import urllib.error
from array import array
from collections.abc import Callable

from . import embed_shrink, embed_vectors, llm


_TIMEOUT = 60
_SAFE_REMOTE_ERROR_FIELD = re.compile(r"[A-Za-z0-9_.-]{1,80}")
# 429/5xx と一時的な通信エラーだけ再送する（429 以外の 4xx は再送しない）
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_RETRY_MAX_RETRIES = 5  # 最初の送信を含めない再送回数
_RETRY_BACKOFF_SCHEDULE = (1, 2, 4, 8, 16)
_RETRY_MAX_TOTAL_SECONDS = 300
_RETRY_AFTER_MAX_SECONDS = 60
_CANCEL_CHECK_SECONDS = 1  # 再送を待つ間に中止を確かめる間隔
# 埋め込み API には `encoding_format: "base64"` を付けて送り、float32 リトルエンディアンのバイト列を `array('f')` に戻す。
# 次の 2 つはプロセスの間だけ持つ切り替えの記録（再起動で戻る）
_float_only_urls: set = set()  # base64 の指定に 400 を返し、指定なしでは通った接続先（送信先 URL）
_ollama_legacy_urls: set = set()  # `/v1/embeddings` が 404 で、`/api/embed` なら通った Ollama（ベース URL）
_switch_lock = threading.Lock()
# 専用ログ（sherpa.embed）
_log = logging.getLogger("sherpa.embed")


class SendCancelled(Exception):
    """呼び出し元が後続の埋め込み送信を中止した。"""


_send_check: contextvars.ContextVar[Callable[[], None] | None] = contextvars.ContextVar("embed_send_check", default=None)


def check_send() -> None:
    check = _send_check.get()
    if check is not None:
        check()


class SendGroup(list):
    """一緒に成否が決まる送信の future の列。`abort` は、この列の送信だけを次の送信の直前（再送・復旧待ちの間を含む）で止める。
    守ること: 内部の中止は `bound` の中で写したコンテキスト（送信用のスレッド）だけに見せる。呼び出し元の `check_send` は利用者の停止だけを伝える。
    """

    def __init__(self):
        super().__init__()
        self._aborted = threading.Event()

    def abort(self) -> None:
        self._aborted.set()

    @contextlib.contextmanager
    def bound(self):
        before = _send_check.get()

        def check() -> None:
            if before is not None:
                before()
            if self._aborted.is_set():
                raise SendCancelled

        token = _send_check.set(check)
        try:
            yield
        finally:
            _send_check.reset(token)


class Unfilled(enum.Enum):
    """隔離の付いた送信で、ベクトルの代わりに置く印。"""
    ISOLATED = "isolated"  # その入力だけが拒まれると確かめた
    MISSED = "missed"      # 取れなかった（原因がその入力とは言えない）


ISOLATED, MISSED = Unfilled.ISOLATED, Unfilled.MISSED

_INPUT_STATUSES = frozenset({400, 413, 422})  # 入力のせいかもしれない失敗。守ること: これだけで入力のせいと決めない
_ISOLATION_MAX_SENDS = 256  # 1 回の処理で、原因の切り分けのために足してよい送信の数（再送を含む）
_CONTROL_TEXT = "isolation check"  # 設定が生きているかを確かめる決まった文
_BILLED_PROVIDERS = frozenset({"openai"})


class Isolation:
    """取り込み 1 回ぶんの、切り分けの送信の残りと、以降の送信をやめる印。並列の送信で共有する。"""

    def __init__(self, max_sends: int = _ISOLATION_MAX_SENDS):
        self._lock = threading.Lock()
        self._left = max_sends
        self._stopped = threading.Event()

    def take(self) -> bool:
        """切り分けの送信 1 回を、送る前に数える。残りが無ければ False。"""
        with self._lock:
            if self._left <= 0:
                return False
            self._left -= 1
            return True

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self._left <= 0

    def stop(self) -> None:
        self._stopped.set()

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()


# 立っている送信だけ、拒まれた入力を切り分ける（取り込み専用。検索の質問と接続診断は立てない）
_isolation: contextvars.ContextVar[Isolation | None] = contextvars.ContextVar("embed_isolation", default=None)
_probing: contextvars.ContextVar[bool] = contextvars.ContextVar("embed_probing", default=False)


def request_timeout(c: dict | None) -> int:
    """接続設定 `c` の 1 回の待ち時間。設定が既定のままなら `c` は何も持たず `_TIMEOUT`。"""
    return (c or {}).get("timeout_s", _TIMEOUT)


def _safe_failure_fields(exc: Exception) -> tuple[int | None, str, str | None]:
    """API 失敗から本文・key・header・message を除いた分類だけを返す。"""
    status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
    error_type = type(exc).__name__
    error_code = None
    if isinstance(exc, urllib.error.HTTPError):
        try:
            payload = json.loads(exc.read())
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                selected_type = error.get("type")
                selected_code = error.get("code")
                if isinstance(selected_type, str) and _SAFE_REMOTE_ERROR_FIELD.fullmatch(selected_type):
                    error_type = selected_type
                if isinstance(selected_code, str) and _SAFE_REMOTE_ERROR_FIELD.fullmatch(selected_code):
                    error_code = selected_code
        except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return status, error_type, error_code


@dataclasses.dataclass(frozen=True)
class EmbedFailure:
    """埋め込みが失敗した理由（接続診断用）。状態コード・例外の型名・期限切れ・応答の検証だけを持ち、鍵や本文は入れない。
    kind: "http"｜"error"（通信などの例外）｜"timeout"（1 回の要求の待ち時間切れ）｜"deadline"｜"dimension"（次元不一致）｜"invalid"（応答の形が不正）
    `last`: 復旧や切り分けの途中で元の障害と違う失敗になったときの、直近の失敗。ほかの項目は元の障害のまま残す。
    守ること: 続けてよいか・入力のせいかの判断は `latest` で行う（元の障害で決めると、後から起きた設定や保存の異常を見落とす）。
    """
    kind: str
    status: int | None = None
    error_type: str | None = None
    got_dim: int | None = None
    deployment_not_found: bool = False
    last: EmbedFailure | None = None

    @property
    def latest(self) -> EmbedFailure:
        return self.last or self

    def then(self, failure: EmbedFailure) -> EmbedFailure:
        """元の障害を残し、直近の失敗を `failure` にする。"""
        origin = dataclasses.replace(self, last=None)
        return origin if failure.latest == origin else dataclasses.replace(origin, last=failure.latest)


# `embed_with_failure` が立てる失敗の受け皿（最初の 1 件だけ残す）。並列ワーカーへはコンテキストごと渡る
_failure_sink: contextvars.ContextVar[list | None] = contextvars.ContextVar("embed_failure_sink", default=None)


# 件数を減らして送り直せる送信が立てる、待ち時間切れの受け皿（立っていなければ待ち時間切れも今までどおり再送する）
_timeout_sink: contextvars.ContextVar[list | None] = contextvars.ContextVar("embed_timeout_sink", default=None)
# 分割した後の 1 回ごとの送信を包む `(部分, 送信) -> ベクトル群か None`（無ければそのまま送る）。並列ワーカーへはコンテキストごと渡る
_send_wrap: contextvars.ContextVar[Callable | None] = contextvars.ContextVar("embed_send_wrap", default=None)


def _note_failure(failure: EmbedFailure) -> None:
    sink = _failure_sink.get()
    if sink is not None and not sink:
        sink.append(failure)


def _log_embed_failure(c: dict, exc: Exception, first: EmbedFailure | None = None) -> None:
    """最後の失敗をログに残し、受け皿があれば同じ分類を渡す（`first` があれば、それを元の障害として残す）。守ること: `_safe_failure_fields` は応答の本文を読み切るので 1 回だけ呼ぶ。"""
    status, error_type, error_code = _safe_failure_fields(exc)
    failure = EmbedFailure("http" if status is not None else ("timeout" if is_timeout(exc) else "error"),
                           status=status, error_type=error_type,
                           deployment_not_found=status == 404 and error_code == "DeploymentNotFound")
    _note_failure(failure if first is None else first.then(failure))
    _log.warning(
        "embedding request failed: provider=%s status=%s error_type=%s error_code=%s",
        c.get("provider"), status, error_type, error_code,
    )


def _sleep(seconds: float) -> None:
    """`time.sleep` のモジュール関数越し呼び出し（テストが差し替えられるように）。"""
    time.sleep(seconds)


def _wait_retry(seconds: float) -> None:
    """再送までの待ち。中止の確かめが付いた送信では、待ちの途中でも止まれるように短く区切る。"""
    if _send_check.get() is None:
        _sleep(seconds)
        return
    while seconds > 0:
        step = min(seconds, _CANCEL_CHECK_SECONDS)
        _sleep(step)
        seconds -= step
        check_send()


def is_timeout(exc: BaseException) -> bool:
    """1 回の要求の待ち時間切れか（例外の型で決める）。`URLError` に包まれた待ち時間切れも含む。"""
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else None
    return isinstance(exc, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout))


def _retryable_http_status(exc: Exception) -> bool:
    """429/5xx のみ再送対象。"""
    return isinstance(exc, urllib.error.HTTPError) and exc.code in _RETRY_STATUSES


def _retryable_transport_error(exc: Exception) -> bool:
    """一時的な通信エラー（非 HTTPError の `URLError`／timeout／接続エラー）。"""
    if isinstance(exc, urllib.error.HTTPError):
        return False
    return isinstance(exc, (urllib.error.URLError, socket.timeout, ConnectionError))


def _is_retryable(exc: Exception) -> bool:
    return _retryable_http_status(exc) or _retryable_transport_error(exc)


def _delivery_unknown(exc: Exception) -> bool:
    """相手が処理した（課金した）かもしれない失敗か。つながる前の失敗（接続拒否・名前解決）は含めない。"""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500  # 中継が返したのか、処理の途中で失敗したのかを状態コードでは区別できない
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return _retryable_transport_error(exc) and not isinstance(reason, (ConnectionRefusedError, socket.gaierror))


def _retry_after_seconds(exc: Exception) -> int | None:
    """`Retry-After` ヘッダ（整数秒のみ・上限 `_RETRY_AFTER_MAX_SECONDS`）。無い・不正なら None（指数バックオフへ）。"""
    if not isinstance(exc, urllib.error.HTTPError) or exc.headers is None:
        return None
    raw = exc.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if seconds < 0:
        return None
    return min(seconds, _RETRY_AFTER_MAX_SECONDS)


def _note_switch(targets: set, key: str, message: str, *args) -> None:
    """切り替えを記録し、そのプロセスで最初の 1 回だけログに 1 行出す。"""
    with _switch_lock:
        if key in targets:
            return
        targets.add(key)
    _log.warning(message, *args)


def _post_embeddings(post, url: str, headers: dict, body: dict, timeout: int, provider: str) -> dict:
    """`encoding_format: "base64"` を付けて送る。400 が返り、付けずに送り直すと通ったら、その送信先は以降プロセスの間付けずに送る。
    付けずに送っても失敗するときは切り替えず、その失敗をそのまま送出する。
    切り分けの送信は初めから付けない（どの接続先でも通る形で、拒まれるたびに 2 回送らない）。
    """
    from . import metering
    check_send()
    if url in _float_only_urls or _probing.get():
        return post(url, headers, body, timeout)
    try:
        return post(url, headers, {**body, "encoding_format": "base64"}, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        exc.close()
    metering.acc_add(None)  # 400 で終わった試行も物理送信として数える
    check_send()
    r = post(url, headers, body, timeout)
    _note_switch(_float_only_urls, url,
                 "embedding endpoint rejected encoding_format=base64 (400); sending float from now on: provider=%s", provider)
    return r


def _ollama_vectors(vectors, raw_dim, requested_dim):
    if raw_dim is None or not isinstance(vectors, list):
        return vectors
    result = []
    for vector in vectors:
        if isinstance(vector, (list, array)) and len(vector) != raw_dim:
            _note_failure(EmbedFailure("dimension", got_dim=len(vector)))
            return None
        value = embed_vectors.local_vector(vector, raw_dim, requested_dim)
        if value is None:
            return None
        result.append(value)
    return result


def _embed_batch_once(texts: list, c: dict, timeout: int = _TIMEOUT) -> list | None:
    """1 回分の HTTP 送信（再送なし）。ネットワーク／HTTP 例外はそのまま送出する（`_embed_batch` が分類する）。応答の形が壊れていれば None。"""
    from . import metering
    if c["provider"] == "openai":
        # `cfg()` が渡した snapshot で接続先を解決する。送信は OpenAI 専用の送信前ガード付き `llm.openai_post_json`
        _sys_s = c.get("system_settings")
        r = _post_embeddings(llm.openai_post_json, llm.openai_url("embeddings", system_settings=_sys_s),
                             llm.openai_headers(c["key"], system_settings=_sys_s),
                             {"model": c["model"], "input": texts, "dimensions": c["dim"]}, timeout, "openai")
        metering.acc_add(metering.usage_from_openai_embed(r))
        # ここから先は応答の解析。壊れた応答は例外にせず None（再送ループに二重計上させない）
        return embed_vectors._parse_openai_embeddings(r, len(texts), c.get("dim"))
    if c["provider"] == "ollama":
        # Ollama の文書・質問は環境の HTTP(S)_PROXY へ渡さない
        base = c["url"]
        requested_dim = c.get("requested_dim")
        try:
            body, raw_dim = embed_vectors.local_request(c["model"], texts, requested_dim)
        except ValueError:
            _note_failure(EmbedFailure("dimension"))
            return None
        with llm.no_proxy_requests():
            if base not in _ollama_legacy_urls:
                try:
                    r = _post_embeddings(llm.post_json, llm.ollama_url(base, "/v1/embeddings"), llm.JSON_HEADERS,
                                         body, timeout, "ollama")
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        raise
                    exc.close()
                    metering.acc_add(None)  # 404 で終わった試行も物理送信として数える
                else:
                    metering.acc_add(metering.usage_from_openai_embed(r))
                    vectors = embed_vectors._parse_openai_embeddings(r, len(texts), None if raw_dim else c.get("dim"))
                    return _ollama_vectors(vectors, raw_dim, requested_dim)
            check_send()
            r = llm.post_json(llm.ollama_url(base, "/api/embed"), llm.JSON_HEADERS, body, timeout)
        if base not in _ollama_legacy_urls:
            _note_switch(_ollama_legacy_urls, base,
                         "ollama has no /v1/embeddings (404); using /api/embed from now on")
        metering.acc_add(metering.usage_from_ollama_embed(r))
        return _ollama_vectors(r.get("embeddings"), raw_dim, requested_dim) if isinstance(r, dict) else None
    if c["provider"] == "infinity":
        from . import embed_infinity
        check_send()
        return embed_infinity.send(texts, c, timeout)


def _embed_batch(texts: list, c: dict, deadline: float | None = None) -> list | None:
    """1 バッチ分の送信＋429/5xx・一時的通信エラーの再送（`Retry-After` 優先・無ければ指数バックオフ・最大 `_RETRY_MAX_RETRIES` 回・合計 `_RETRY_MAX_TOTAL_SECONDS` 秒で打ち切り None）。
    `deadline`（`time.monotonic()` の絶対時刻・省略可）を渡すと、合計の打ち切りをそれより早め、初回を含む各送信の応答待ちも残り時間で切る（検索の質問用）。省略時の動作は変えない。
    `_timeout_sink` が立っているときは、待ち時間切れを再送せずに印を足して None で返す（呼び出し側が件数を減らして送り直す）。
    `_recovery_job` の付いた Infinity の設定では、ここの再送を使わず `infinity_recovery` に任せる（再送が重なって増えないように）。
    `_isolation` が立っているときは、課金される接続先へ届いたか分からない失敗を再送せず、以降の送信もやめる。切り分けの送信の再送は、切り分けの残りから数える。
    """
    if c.get("_recovery_job") and c.get("provider") == "infinity":
        from . import infinity_recovery
        return infinity_recovery.send(texts, c, deadline)
    from . import metering
    start = time.monotonic()
    give_up_at = (start + _RETRY_MAX_TOTAL_SECONDS if deadline is None
                  else min(start + max(_RETRY_MAX_TOTAL_SECONDS, request_timeout(c)), deadline))   # 総期限つきでも最初の要求は設定の待ち時間をまるごと使える
    retries = 0
    while True:
        # 合計上限は HTTP の応答待ちも含めて守る（再送時は残り時間を timeout の上限にする）
        timeout = request_timeout(c)
        if retries or deadline is not None:
            remaining = give_up_at - time.monotonic()
            if remaining < 1:
                _note_failure(EmbedFailure("deadline"))
                return None  # 1 秒未満では送らない
            timeout = min(request_timeout(c), int(remaining))
        check_send()
        try:
            got = _embed_batch_once(texts, c, timeout)
            if deadline is not None and time.monotonic() > deadline:
                _note_failure(EmbedFailure("deadline"))
                return None  # 期限を過ぎて届いた応答は使わない（検索は全文検索で続ける）
            if got is None:
                _note_failure(EmbedFailure("invalid"))
            return got
        except SendCancelled:
            raise
        except Exception as exc:
            # 失敗した試行も物理送信として数える（トークンは不明なので `acc_add(None)`）。送信前ガードの拒否は送っていないので数えない
            if not isinstance(exc, llm.PreflightRejected):
                metering.acc_add(None)
            isolation = _isolation.get()
            if isolation is not None and c.get("provider") in _BILLED_PROVIDERS and _delivery_unknown(exc):
                isolation.stop()
                _log_embed_failure(c, exc)
                return None
            sink = _timeout_sink.get()
            if sink is not None and is_timeout(exc):
                sink.append(True)
                _log_embed_failure(c, exc)
                return None
            if not _is_retryable(exc) or retries >= _RETRY_MAX_RETRIES:
                _log_embed_failure(c, exc)
                return None
            wait = _retry_after_seconds(exc)
            if wait is None:
                wait = _RETRY_BACKOFF_SCHEDULE[min(retries, len(_RETRY_BACKOFF_SCHEDULE) - 1)]
            if time.monotonic() + wait > give_up_at or (
                    isolation is not None and _probing.get() and not isolation.take()):
                _log_embed_failure(c, exc)
                return None
            check_send()
            retries += 1
            status, error_type, _error_code = _safe_failure_fields(exc)
            _log.warning(
                "embedding request retry: provider=%s attempt=%s status=%s error_type=%s wait=%.1fs",
                c.get("provider"), retries, status, error_type, wait,
            )
            _wait_retry(wait)


def _send_batch(batch: list, c: dict, deadline: float | None) -> list | None:
    """1 バッチを送る。`_isolation` が立っていれば、拒まれた入力を切り分ける（戻りに `Unfilled` が混じりうる）。"""
    isolation = _isolation.get()
    return _send_shrinking(batch, c, deadline) if isolation is None else _send_isolating(batch, c, deadline, isolation)


def _divisible(c: dict) -> bool:
    """守ること: Infinity の包みの無い送信（質問や比べる文と、決まった文）は分けない。別の要求では、同じモデルが答えたと言えない。"""
    return c.get("provider") != "infinity" or _send_wrap.get() is not None


def _send_part(part: list, c: dict, deadline: float | None) -> list | None:
    return _embed_batch(part, c) if deadline is None else _embed_batch(part, c, deadline)


def _send_once(part: list, c: dict, deadline: float | None, timed_out: list) -> list | None:
    """分けた 1 つを送る。待ち時間切れは再送せずに `timed_out` へ印を足す。"""
    wrap = _send_wrap.get()
    token = _timeout_sink.set(timed_out)
    try:
        return _send_part(part, c, deadline) if wrap is None else wrap(part, lambda p: _send_part(p, c, deadline))
    finally:
        _timeout_sink.reset(token)


def _send_shrinking(batch: list, c: dict, deadline: float | None) -> list | None:
    """1 バッチを送る。待ち時間切れなら、その回の中で件数を半分にして送り直す（`embed_shrink`）。"""
    if not _divisible(c):
        return _send_part(batch, c, deadline)
    return embed_shrink.send_halving(batch, lambda part, timed_out: _send_once(part, c, deadline, timed_out),
                                     embed_shrink.state_of(c, c.get("batch", embed_vectors._BATCH)))


def _observed(part: list, send: Callable) -> tuple[list | None, EmbedFailure | None]:
    """`send(part)` の `(ベクトル群, 失敗)`。失敗は呼び出し元の受け皿へ入れない（切り分けの途中の拒否を、処理の失敗に数えない）。"""
    sink: list = []
    token = _failure_sink.set(sink)
    try:
        vecs = send(part)
    finally:
        _failure_sink.reset(token)
    if isinstance(vecs, list) and len(vecs) == len(part):
        return vecs, None
    return None, sink[0] if sink else EmbedFailure("invalid")


def _input_suspected(failure: EmbedFailure) -> bool:
    last = failure.latest
    return last.kind == "http" and last.status in _INPUT_STATUSES


def _fail_isolating(c: dict, failure: EmbedFailure, isolation: Isolation) -> None:
    """入力のせいと言えない失敗を伝える。待てば直りうる失敗（429/5xx・待ち時間切れ）のほかは、以降の送信もやめる。"""
    _note_failure(failure)
    last = failure.latest
    if last.kind in ("timeout", "deadline") or (last.kind == "http" and last.status in _RETRY_STATUSES):
        return
    isolation.stop()
    _log.warning("embedding stopped (not attributable to a single input): provider=%s kind=%s status=%s error_type=%s"
                 " first_kind=%s first_status=%s",
                 c.get("provider"), last.kind, last.status, last.error_type, failure.kind, failure.status)


def _send_isolating(batch: list, c: dict, deadline: float | None, isolation: Isolation) -> list | None:
    """1 バッチを送り、拒まれたら原因の入力を切り分ける。取れた分はそのまま、ほかは `Unfilled` で返す（1 つも決まらなければ None）。"""
    if isolation.stopped:
        return None
    vecs, failure = _observed(batch, lambda part: _send_shrinking(part, c, deadline))
    if failure is None:
        return vecs
    if not _input_suspected(failure) or not _divisible(c):
        _fail_isolating(c, failure, isolation)
        return None
    token = _probing.set(True)
    try:
        out = _isolate(batch, c, deadline, isolation, failure)
    finally:
        _probing.reset(token)
    return None if all(v is MISSED for v in out) else out


def _isolate(batch: list, c: dict, deadline: float | None, isolation: Isolation, whole: EmbedFailure) -> list:
    """まとめて `whole` で拒まれた `batch` を、決まった文が通ることを確かめてから半分ずつ送る。
    守ること: 隔離するのは、単独で拒まれ、その後に同じ設定の送信が通った入力だけ。
    全部が分ければ通ったとき（件数や大きさの設定の異常）は、取れた分を返して以降の送信をやめる。
    """
    out: list = [MISSED] * len(batch)
    refused = [0] if len(batch) == 1 else []   # 単独で拒まれ、その後に通った送信がまだ無い位置

    def passed() -> None:
        for i in refused:
            out[i] = ISOLATED
        refused.clear()

    def probe(part: list) -> tuple[list | None, EmbedFailure | None]:
        if isolation.stopped or not isolation.take():
            return None, EmbedFailure("error", error_type="IsolationLimit")
        timed_out: list = []
        vecs, failure = _observed(part, lambda p: _send_once(p, c, deadline, timed_out))
        return vecs, (EmbedFailure("timeout") if failure is not None and timed_out else failure)

    def control() -> EmbedFailure | None:
        vecs, failure = probe([_CONTROL_TEXT])
        if failure is None and not embed_vectors.is_valid_vector(vecs[0], c.get("dim")):
            failure = EmbedFailure("invalid")
        if failure is None:
            passed()
        return failure

    def halves(start: int, end: int) -> list:
        middle = (start + end) // 2
        return [(middle, end), (start, middle)]

    try:
        failure = control()
        pending = halves(0, len(batch)) if len(batch) > 1 else []
        while failure is None and pending:
            start, end = pending.pop()
            vecs, why = probe(batch[start:end])
            if why is None:
                out[start:end] = vecs
                passed()
            elif not _input_suspected(why):
                failure = why
            elif end - start == 1:
                refused.append(start)
            else:
                pending.extend(halves(start, end))
        if failure is None and refused:
            failure = control()
    except SendCancelled:
        if all(v is MISSED for v in out):
            raise
        return out   # 取れた分を捨てない。利用者の停止なら、呼び出し元の `check_send` が止める
    if failure is None and not any(v is ISOLATED for v in out):
        failure = whole
    if failure is not None:
        _fail_isolating(c, whole.then(failure), isolation)
    return out


def reach_with_failure(texts: list, c: dict, *, deadline_s: float | None = None) -> tuple[list | None, EmbedFailure | None]:
    """設定の次元を使わず、通常の送信（`_embed_batch`）と同じ経路で 1 バッチ送り、`(応答のベクトル群, 失敗理由)` を返す。
    各ベクトルは自身の長さを次元とみなして有限・非ゼロを確かめる（次元の実測と、次元が未実測の Ollama への接続診断専用・索引や検索には使わない）。
    """
    sink: list = []
    token = _failure_sink.set(sink)
    try:
        vecs = _embed_batch(texts, c, None if deadline_s is None else time.monotonic() + deadline_s)
        if vecs is not None and not (len(vecs) == len(texts) and all(isinstance(v, (list, array)) and embed_vectors.is_valid_vector(v, len(v)) for v in vecs)):
            _note_failure(EmbedFailure("invalid"))
            vecs = None
    finally:
        _failure_sink.reset(token)
    return vecs, (sink[0] if sink and vecs is None else None)
