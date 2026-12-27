"""断片の埋め込みを取る（キャッシュに無い分だけ送り、失敗が続いたら打ち切る）。"""
from __future__ import annotations

import time
from contextlib import contextmanager, suppress

from .. import embedding_choice
from .. import embed_request
from .. import embeddings
from . import base, checkpoints, embed_cache, embed_keep


# 埋め込みのフラッシュ単位: `_embed_fill()` の不足分をこの件数のバッチに割り、成功ごとにキャッシュ DB へ即時フラッシュする
# （保持するベクトル量を有界にし、落ちても次回 sync でキャッシュヒットして再開できる）。`index_world()` の doc グループ化バッチサイズにも兼用する
_EMBED_FLUSH_CHUNKS = 500


_EMBED_GIVE_UP_AFTER = 3   # 埋め込みのまとまりがこの回数続けて失敗したら、その処理の残りでは送り先へ問い合わせない
_EMBED_COOLDOWN_SEC = 600  # 失敗した直後の `fill_missing_vectors` は、送り先を叩き直さない時間
_embed_failed_at: dict[str, float] = {}  # 資料フォルダ ID → 直近に埋め込みのまとまりが失敗した時刻（time.monotonic）
_destination_failed_at: dict[str, float] = {}  # 同じ形で、そのうち接続先の障害だったもの
_isolated_at: dict[str, set[tuple]] = {}  # 資料フォルダ ID → 今の実行で隔離した {(接続先, キー)}（`begin_run` が前の実行の分を捨てる）
_isolated_run: dict[str, int | None] = {}  # 資料フォルダ ID → `_isolated_at` を記録した取り込みの実行の番号（取り込みの外なら None）
_REFUSED_FEW = 10           # 拒まれた断片がこの件数までなら、割合が高くても（半数未満なら）個別の入力のせいとみなす
_REFUSED_WIDE_RATIO = 0.10  # 上の件数を超え、この割合以上なら、設定の不備を疑って公開しない


def destination_failed_recently(world: str) -> bool:
    at = _destination_failed_at.get(world)
    return at is not None and time.monotonic() - at < _EMBED_COOLDOWN_SEC


def begin_run(world: str, *, inherit: bool = False) -> None:
    """埋め込みを送る処理の入口で呼び、前の実行が隔離した記録を捨てる（接続先を直した後の再実行で、同じ断片を確かめ直せるように）。
    同じ取り込みの実行の中（作り直しの後の足し直しなど）では残す。取り込みの外では、入口の呼び出し 1 回を 1 つの実行とみなす。
    `inherit` は、同じ実行で先に送った分（`embed_early`）の続きのとき。番号が無くても記録を引き継ぐ。"""
    from ..ingest import background

    run_id = background.active_run_id()
    if not inherit and (run_id is None or _isolated_run.get(world) != run_id):
        _isolated_at.pop(world, None)
    _isolated_run[world] = run_id


def is_isolated(world: str, ec: dict, key: str) -> bool:
    """この断片だけが拒まれると、今の実行で確かめ済みか。真なら送り直さず、ベクトル無しで索引に入れてよい。"""
    return (ec.get("url"), key) in _isolated_at.get(world, ())


def _mark_isolated(world: str, ec: dict, keys: list) -> None:
    _isolated_at.setdefault(world, set()).update((ec.get("url"), key) for key in keys)
    base._embed_log.warning("es_index: 接続先がこの入力だけを拒んだ断片 %d 件を、ベクトル無しにして続けます（world=%s）", len(keys), world)


def any_isolated(world: str) -> bool:
    return bool(_isolated_at.get(world))


def refused_widely(refused: int, filled: int) -> bool:
    """拒まれた断片が、個別の入力のせいとみなせないほど多いか（`filled` はベクトルのある断片の数）。
    決まった短い文は通っても、入力の長さの上限などの設定の不備で本文だけが拒まれることがある。"""
    if not refused:
        return False
    if not filled or 1 < refused >= filled:
        return True
    return refused > _REFUSED_FEW and refused / (refused + filled) >= _REFUSED_WIDE_RATIO


def suspect_settings(world: str, refused: int, filled: int) -> None:
    """広範な拒否で公開を止めるときの後始末。個別のせいという記録を捨て（同じ実行の後の段でも、個別のせいとして扱わないように）、直後の足し直しを止める。"""
    _isolated_at.pop(world, None)
    _embed_failed_at[world] = time.monotonic()
    base._embed_log.warning("es_index: 埋め込みの入力が広く拒まれました（拒否 %d 件・ベクトルあり %d 件）。接続先の設定の不備を疑い、公開中の索引を残して止めます（world=%s）",
                            refused, filled, world)


class _Sending:
    """まとまり 1 つの送信。`pool` があれば作った時に送り始め、無ければ `collect` で送る。`olds` があれば送信ごとに同じモデルかを確かめる。
    `isolation` は、同じ処理のまとまりで共有する切り分けの残り。"""

    def __init__(self, texts: list, ec, world: str, olds: list | None = None, pool=None, keys: list | None = None,
                 isolation: embed_request.Isolation | None = None):
        self.texts, self.ec, self.world, self.keys = texts, ec, world, keys or []
        self.isolation = isolation or embed_request.Isolation()
        self._sink: list = []
        self._sent, self._wrap, self._differed = embed_keep.checked_send(ec, olds) if olds else (ec, None, [])
        self._futures = None
        self._received = False
        if pool is not None:
            with self._watched():
                self._futures = embeddings.send_ahead(texts, self._sent, pool)

    @contextmanager
    def _watched(self):
        token = embeddings._failure_sink.set(self._sink)
        wrap_token = embed_request._send_wrap.set(self._wrap)
        isolation_token = embed_request._isolation.set(self.isolation)
        try:
            yield
        finally:
            embed_request._isolation.reset(isolation_token)
            embed_request._send_wrap.reset(wrap_token)
            embeddings._failure_sink.reset(token)

    def _receive(self, metrics: dict):
        self._received = True
        extra = {} if self._futures is None else {"futures": self._futures}
        with self._watched():
            return embeddings.embed(self.texts, self._sent, world=self.world, metrics=metrics, **extra)

    def done(self) -> bool:
        return all(future.done() for future in self._futures or ())

    def raised(self) -> bool:
        """送信のスレッドが例外で終わったか（全部の終わりを待ってから呼ぶ）。真なら `collect` もその例外を投げる。"""
        return any(not future.cancelled() and future.exception() is not None for future in self._futures or ())

    def collect(self, metrics: dict) -> tuple:
        """`(ベクトルか embed_request.Unfilled の列, 入力のせいと言えない失敗があったか)`。1 つも決まらなければ列は None。違うモデルなら `EmbedModelMismatch`。"""
        new = self._receive(metrics)
        if self._differed:
            raise embed_keep.mismatch(self.world, self.ec)
        return new, (not new or bool(self._sink) or any(v is embed_request.MISSED for v in new))

    def cancel(self) -> None:
        """受け取っていない送信をやめさせる（終わりは待たない）。"""
        if not self._received:
            embeddings.cancel_ahead(self._futures)

    def discard(self, metrics: dict) -> None:
        """受け取っていない送信を捨てる。未着手と再送・復旧待ちは取り消し、送ってしまった分は待って使用量だけを記録する。"""
        if self._futures is None or self._received:
            return
        self.cancel()
        with suppress(Exception):   # 捨てる分の失敗で、止めた理由を隠さない
            self._receive(metrics)


def _groups(need: list, ahead: _Sending | None) -> list:
    """`need` を `(開始位置, キー)` のまとまりに分ける。先に送った分があれば、それを最初のまとまりにする。"""
    first = ahead.keys if ahead is not None else []
    sent = set(first)
    rest = [k for k in need if k not in sent]
    return [*([(0, first)] if first else []),
            *((len(first) + s, rest[s:s + _EMBED_FLUSH_CHUNKS]) for s in range(0, len(rest), _EMBED_FLUSH_CHUNKS))]


class _EmbedGuard:
    """1 回の処理（索引作り・足し直し）の中で、埋め込みの送り先が使えないときに問い合わせを打ち切る。"""

    def __init__(self, world: str):
        self.world = world
        self.consecutive = 0
        self.failed_groups = 0
        self.checked = False   # この処理の中で、今の宛先を確かめ終えたか（新しい印は、書き終えるまで偽）
        self.olds: list | None = None   # Infinity の送信ごとに比べる、決まった文のベクトル
        self.isolation = embed_request.Isolation()
        self.isolated: set = set()   # この処理で、個別に拒まれてベクトル無しにしたキー
        self.refused_streak: list = []   # 全部が拒まれたまとまりが続いている間の、まとまりごとの拒まれた数

    @property
    def gave_up(self) -> bool:
        return self.consecutive >= _EMBED_GIVE_UP_AFTER

    def refuse_group(self, refused: int) -> int:
        """全部が個別に拒まれたまとまりを数える。`_EMBED_GIVE_UP_AFTER` 回続いたら見限り、その間に拒まれた数の合計を返す（まだなら 0）。"""
        self.refused_streak.append(refused)
        if len(self.refused_streak) < _EMBED_GIVE_UP_AFTER:
            return 0
        self.consecutive = max(self.consecutive, _EMBED_GIVE_UP_AFTER)
        return sum(self.refused_streak)

    def ok(self) -> None:
        self.consecutive = 0

    def failed(self, *, destination: bool = False) -> None:
        self.consecutive += 1
        self.failed_groups += 1
        _embed_failed_at[self.world] = time.monotonic()
        if destination:
            _destination_failed_at[self.world] = time.monotonic()

    def give_up(self) -> None:
        """宛先を確かめられなかった: この処理の残りでは確かめも送りもしない。"""
        self.consecutive = max(self.consecutive, _EMBED_GIVE_UP_AFTER)
        _embed_failed_at[self.world] = _destination_failed_at[self.world] = time.monotonic()


def _check_target(world: str, ec, guard: _EmbedGuard | None, filled: dict, key_text: dict, need: list) -> tuple:
    """`(embed_keep.check_target の返値, 送信ごとに比べる決まった文のベクトル)`。後ろは Infinity で送る分があるときだけ（ほかは None）。
    守ること: 印を書く前（`guard.olds` だけがある間）も、キャッシュに当たった分は比べてから使う。"""
    kept = guard.olds if guard is not None else None
    verdict = None
    if guard is None or not (guard.gave_up or guard.checked):
        verdict = embed_keep.NEW if kept and not filled else embed_keep.check_target(world, ec, filled, key_text)
        if guard is not None and verdict is None:
            guard.checked = True
            if kept and not embed_keep._same_refs(embed_keep.send_refs(world, ec, None) or kept, kept):
                raise embed_keep.mismatch(world, ec)
    if ec["provider"] != "infinity" or not need or verdict == embed_keep.UNCHECKED or (guard is not None and guard.gave_up):
        return verdict, None
    olds = kept or embed_keep.send_refs(world, ec, verdict)
    if guard is not None:
        guard.olds = olds
    return (verdict if olds else embed_keep.UNCHECKED), olds


class EmbedCacheWriteFailed(Exception):
    """取れたベクトルをキャッシュへ書けなかったので、全体の作り直しを打ち切る。"""


def _save_group(world: str, ec, new_map: dict, q_map: dict, rebuild: bool) -> dict:
    """取れたまとまりをすぐに永続化し、書けた分を返す。書けなければ（ENOSPC 等）取れなかった扱いの空にする。
    守ること: 全体の作り直しでは、ベクトルの欠けた索引を公開しないよう `EmbedCacheWriteFailed` で打ち切る。
    書いた分を読み直せないときも同じく打ち切る（読めないまま続けると、回のたびに全件を送り直す）。
    読み直しは自分の側だけを見る（別の側からの複製で埋まると、書けていないことに気づけない）。"""
    if not new_map:
        return new_map
    try:
        embed_cache._embed_cache_write_batch(world, new_map, q_map)
    except OSError as exc:
        if rebuild:
            raise EmbedCacheWriteFailed from exc
        base._embed_log.warning("es_index: embed キャッシュDBの書込に失敗（world=%s・ENOSPC等）"
                           "——このまとまりは取れなかった扱いにする", world)
        return {}
    if rebuild and not embed_cache._lookup_local(world, [next(iter(new_map))], ec["dim"], in_use=False):
        base._embed_log.warning("es_index: 書いた埋め込みをキャッシュから読み直せません。残りを送らずに止めます（world=%s）", world)
        raise EmbedCacheWriteFailed
    return new_map


def _receive_group(world: str, ec, batch_keys: list, key_text: dict, refs: list, olds: list | None,
                   isolation: embed_request.Isolation, *, pool, ahead: _Sending | None, metrics: dict | None) -> tuple:
    """まとまり 1 つを送って受け取り、送信の計測を `metrics` に足す。
    返値 `(refs のベクトル, 断片のベクトルか embed_request.Unfilled の列（決まらなければ None）, 入力のせいと言えない失敗があったか)`。"""
    api_metrics: dict = {}
    api_started = time.monotonic()
    sending = ahead if ahead is not None and batch_keys is ahead.keys else _Sending(
        refs + [key_text[k] for k in batch_keys], ec, world, olds, pool, isolation=isolation)
    new, fault = sending.collect(api_metrics)
    ref_vecs, new = (new[:len(refs)], new[len(refs):]) if new else ([], new)
    if any(isinstance(v, embed_request.Unfilled) for v in ref_vecs):   # 印を書けないまとまりのベクトルは、どのモデルのものか後で確かめられない
        isolation.stop()
        new, fault = None, True
    if metrics is not None:
        metrics["api_wait_ms"] = metrics.get("api_wait_ms", 0.0) + (time.monotonic() - api_started) * 1000
        metrics["api_cumulative_ms"] = metrics.get("api_cumulative_ms", 0.0) + api_metrics.get("api_cumulative_ms", 0.0)
        metrics["api_calls"] = metrics.get("api_calls", 0) + api_metrics.get("api_calls", 0)
        if api_metrics.get("input_tokens_unavailable"):
            metrics["input_tokens_unavailable"] = True
        if isinstance(api_metrics.get("input_tokens"), int):
            metrics["input_tokens"] = metrics.get("input_tokens", 0) + api_metrics["input_tokens"]
    return ref_vecs, new, fault


def _store_group(world: str, ec, batch_keys: list, new: list | None, fault: bool, guard: _EmbedGuard | None, *,
                 metrics: dict | None, rebuild: bool) -> tuple:
    """受け取ったまとまりを、個別に拒まれた分と取れた分に分けて記録し、取れた分を保存する。
    返値 `(拒まれたキー, 量子化したベクトル, 保存できた分, 入力のせいと言えない失敗があったか)`。"""
    isolated = [k for k, vec in zip(batch_keys, new or ()) if vec is embed_request.ISOLATED]
    new_map = {k: embeddings.to_vector(vec) for k, vec in zip(batch_keys, new or ()) if not isinstance(vec, embed_request.Unfilled)}
    q_map = {k: q for k, q in ((k, embeddings.quantize_vector(v)) for k, v in new_map.items()) if q is not None}
    fault = fault or len(q_map) < len(new_map)
    if isolated:
        _mark_isolated(world, ec, isolated)
        if guard is not None:
            guard.isolated.update(isolated)
    if metrics is not None:
        if isolated:
            metrics["isolated"] = metrics.get("isolated", 0) + len(isolated)
        if fault and (lost := len(batch_keys) - len(isolated) - len(q_map)):
            metrics["destination_failed"] = metrics.get("destination_failed", 0) + lost
    saved = _save_group(world, ec, {k: new_map[k] for k in q_map}, q_map, rebuild)
    return isolated, q_map, saved, fault


def _judge_group(world: str, guard: _EmbedGuard, isolation: embed_request.Isolation, *, fault: bool, unsaved: bool,
                 refused_all: int, metrics: dict | None) -> None:
    """まとまりの結果を `guard` に数え、続ける見込みが無ければ見限る。
    `refused_all` は、全部が個別に拒まれ、キャッシュの当たりも無いまとまりの件数（ほかは 0）。"""
    if fault or unsaved:
        guard.failed(destination=fault)
        if fault and isolation.stopped:
            guard.give_up()
    else:
        guard.ok()
    if not refused_all:
        guard.refused_streak.clear()
    elif refused := guard.refuse_group(refused_all):
        suspect_settings(world, refused, 0)
        if metrics is not None:
            metrics["destination_failed"] = metrics.get("destination_failed", 0) + refused


def _send_groups(world: str, ec, need: list, key_text: dict, filled: dict, target: tuple, guard: _EmbedGuard | None, *,
                 stop_points: bool, metrics: dict | None, rebuild: bool, pool, ahead: _Sending | None, had_hits: bool) -> int:
    """`need` をまとまりごとに送り、取れた分を保存して `filled` に足す。返値は新しく埋め込んだ数。`target` は `_check_target` の返値。
    守ること: 保存、見限りの判定、宛先の印の順に進める。何も保存できなかったまとまりでは印を書かない。"""
    verdict, olds = target
    isolation = guard.isolation if guard is not None else embed_request.Isolation()
    refs = list(embed_keep.REF_TEXTS) if verdict == embed_keep.NEW and not olds else []  # 最初に取れたまとまりに混ぜて印を書く
    embedded = 0
    total = len(need)
    groups = _groups(need, ahead)
    for bi, (start, batch_keys) in enumerate(groups):
        if stop_points:
            checkpoints._stop_point()
        if guard is not None and guard.gave_up:
            if metrics is not None:
                metrics["destination_failed"] = metrics.get("destination_failed", 0) + total - start
            break
        ref_vecs, new, fault = _receive_group(world, ec, batch_keys, key_text, refs, olds, isolation, pool=pool, ahead=ahead, metrics=metrics)
        isolated, q_map, saved, fault = _store_group(world, ec, batch_keys, new, fault, guard, metrics=metrics, rebuild=rebuild)
        if guard is not None:
            refused_all = 0 if len(isolated) < len(batch_keys) or had_hits else len(isolated)
            _judge_group(world, guard, isolation, fault=fault, unsaved=len(saved) < len(q_map), refused_all=refused_all, metrics=metrics)
        if not saved:
            continue
        if refs:
            embed_keep.write_target(world, ec, [embeddings.quantize_vector(embeddings.to_vector(v)) for v in ref_vecs])
            refs = []
        if olds and verdict == embed_keep.NEW:
            embed_keep.write_target(world, ec, olds)
            verdict = None
            if guard is not None:
                guard.checked = True
        filled.update(q_map)
        embedded += len(saved)
        if bi == 0 or bi == len(groups) - 1 or (bi + 1) % 10 == 0:  # 間引いて進捗を残す
            base._embed_log.info("es_index: embed 進捗 %d/%d チャンク（world=%s）",
                             min(start + len(batch_keys), total), total, world)
    return embedded


def _embed_fill(world: str, texts: list, ec, guard: _EmbedGuard | None = None, *,
                stop_points: bool = False, metrics: dict | None = None, rebuild: bool = False,
                pool=None, ahead: _Sending | None = None, target: tuple | None = None, keys: list | None = None, cached=frozenset(),
                hits: int = 0) -> tuple:
    """チャンク埋め込みを内容ハッシュでキャッシュし、未変更チャンクの再 embed（API コスト）を省く。取れなかったチャンクだけ `None` にして続ける。
    返値 `(vectors, reused, embedded)`。`vectors` は `texts` と同じ長さで、取れなかった位置が `None`（再送を使い切ったまとまり・キャッシュ書込の失敗・`guard` の打ち切り後）。重複チャンクは 1 回だけ embed し、キャッシュ済みベクトルも形状を検証する（壊れは miss）。
    `texts` は呼び出し元が有界なバッチに分けて渡す。本関数はこのバッチのキーを追加／更新するだけで、剪定は呼び出し元が 1 回だけ `_prune_embed_cache()` で行う。`ec` が None・`texts` が空なら全部 `None`。
    キャッシュ本体は SQLite KV（`_embed_cache_lookup_batch`／`_embed_cache_write_batch`）。不足分は `_EMBED_FLUSH_CHUNKS` 件単位のまとまりに割り、成功のたびに DB へ即時フラッシュする（途中で止まっても次回キャッシュヒットで続きから取る）。
    `stop_points` が真なら、まとまりごとの前に停止要求を確かめる。`rebuild`（全体の作り直し）なら、残す一覧を変えない（公開に成功した後に直す）。
    `metrics` の `destination_failed` に、その入力のせいと確かめられない失敗で取れなかった文の数と、送り先を見限った後・宛先を確かめられなかった回の送らなかった文の数を足す。
    その入力だけが拒まれると確かめた文は `isolated` に数えて `None` にし（`is_isolated`）、キーを `guard.isolated` に残して後続を続ける。同じ実行の間は送り直さない（`begin_run`）。
    全部が拒まれたまとまりが `_EMBED_GIVE_UP_AFTER` 回続いたら、個別の入力のせいとみなさず、拒まれた分も `destination_failed` に足して残りを送らない（後の成功の数で隠さない）。
    `texts` にキャッシュに当たった文があるまとまりは、この連続に数えない（未変更の文書に混じる少数の拒否で止めない）。`hits` は、呼び出し元が `texts` から除いた当たりの数。
    設定の異常・原因不明・課金される送信が届いたか分からない失敗では、取れた分を保存して、その処理の残りを送らない。
    新しい分を送る前に、今の宛先が前と同じモデルかを確かめ終える（違えば `embed_keep.EmbedModelMismatch`・確かめられなければ送らない）。
    `ahead` は `embed_ahead` が先に送った分、`pool` は残りも同じ並列の上限で送るためのプール、`target` は先に済ませた `_check_target` の返値。
    `keys` は `texts` と同じ順の計算済みのキー、`cached` は宛先を確かめた後にキャッシュにあると分かったキー（引き直さず、`reused` に数えて `vectors` では `None` にする）。
    守ること: 確かめられない回・見限った後は、確かめも送りもしない。
    """
    if not ec or not texts:
        return [None] * len(texts), 0, 0
    dim = ec["dim"]
    keys = keys or [embed_cache._chunk_key(ec, t) for t in texts]
    key_text = dict(zip(keys, texts))  # distinct チャンク（重複本文は 1 回だけ embed）
    known = cached.union(ahead.keys if ahead is not None else ())   # 先読みで有無が分かったキー
    cache_started = time.monotonic()
    deferred = embedding_choice.deferred()
    if deferred:
        filled = embed_keep.deferred_hits(world, ec, list(key_text))
    else:
        filled = embed_cache._embed_cache_lookup_batch(world, [k for k in key_text if k not in known], dim, in_use=not rebuild)  # 形状検証済みの既存ベクトルだけ再利用
    if metrics is not None:
        metrics["bundle_count"] = metrics.get("bundle_count", 0) + len(texts)
        metrics["cache_lookup_ms"] = metrics.get("cache_lookup_ms", 0.0) + (time.monotonic() - cache_started) * 1000
    if deferred:
        return [filled.get(k) for k in keys], len(filled), 0
    lacking = [k for k in key_text if k not in filled and k not in cached]
    reused = len(key_text) - len(lacking)
    sent = set(ahead.keys if ahead is not None else ())
    need = [k for k in lacking if k in sent or not is_isolated(world, ec, k)]
    if metrics is not None and len(need) < len(lacking):
        metrics["isolated"] = metrics.get("isolated", 0) + len(lacking) - len(need)
    if guard is not None:
        guard.isolated.update(set(lacking).difference(need))
    verdict, olds = target or _check_target(world, ec, guard, filled, key_text, need)
    if verdict == embed_keep.UNCHECKED:
        if guard is not None:
            guard.give_up()
        # Infinity の作り直しでは、モデルを確かめられないキャッシュの分も取れなかった数に入れる（呼び出し元が索引の作成を止める）
        lost = len(key_text) if rebuild and ec["provider"] == "infinity" else len(need)
        if metrics is not None and lost:
            metrics["destination_failed"] = metrics.get("destination_failed", 0) + lost
        return [filled.get(k) for k in keys], reused, 0
    embedded = _send_groups(world, ec, need, key_text, filled, (verdict, olds), guard, stop_points=stop_points, metrics=metrics,
                            rebuild=rebuild, pool=pool, ahead=ahead, had_hits=bool(reused or hits)) if need else 0
    return [filled.get(k) for k in keys], reused, embedded
