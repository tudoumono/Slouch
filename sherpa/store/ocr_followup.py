"""公開した OCR を検索へ反映する後追いの進み具合（`ocr_followups`）。本文は持たず、文書の相対パス・ハッシュ・状態だけを持つ。
守ること: 表は公開先 A・B で共通なので `public.` を付けて引く（B の読み取り中は接続の search_path が B の台帳を先に見る）。
"""
from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Iterable, Iterator
from typing import Any

from .db import _connect, _ensure
from .ingest_queue import _embedding_payload
from .ocr_documents import _lock_connection

# 後追いの実行の lock の第 1 引数。他の 2 引数形の lock と重ならない固定値
FOLLOWUP_LOCK_NS = 0x4F435246

# 有料の接続先へ送ったかもしれない文書の目印。`reason` の前に付けて保存し、この module の外へは `saved_only` として渡す。
# `reason` を空に戻す管理者の再開と新しい公開で、目印も消える
_SAVED_ONLY = "saved_only:"

# 行を作ったときと同じ原本の文書
_SAME_SOURCE = ("doc.world=f.world AND doc.source_rel_path=f.source_rel_path "
                "AND doc.source_content_hash=f.source_content_hash")
# 原本は同じまま、仕事の行だけが変わって次の公開を待っている。同じ中身で公開し直されることがあるので、
# 送信の結果不明や回数の上限を忘れないよう行を残し、公開が済むまで送らず、ほかの文書も止めない
_AWAITING = ("EXISTS (SELECT 1 FROM ocr_documents AS doc "
             f"WHERE {_SAME_SOURCE} AND doc.published_seq IS DISTINCT FROM doc.change_seq)")
# 公開待ちを取ってから見送ると、待ちが尽きず、新しい公開の照合（待ちが尽きたときだけ）へ進めなくなる
_DUE = f"f.status IN ('pending','waiting') AND f.next_at<=now() AND NOT {_AWAITING}"
# 公開が済んだ文書（`ocr_documents.published_documents` と同じ条件に、原本のハッシュがあることを足したもの）。
# 守ること: `ocr_documents` は公開先を選んだ中で `public.` を付けずに引く（この表と違い、選んだ公開先の台帳を見る）
_PUBLISHED = ("doc.world=%(world)s AND doc.published_seq=doc.change_seq AND doc.published_hash IS NOT NULL "
              "AND doc.source_content_hash<>''")
# その文書の今の公開と同じ中身で作った行
_RECORDED = ("f.world=doc.world AND f.generation=%(generation)s AND f.source_rel_path=doc.source_rel_path "
             "AND f.publication_hash=doc.published_hash AND f.source_content_hash=doc.source_content_hash")


@contextlib.contextmanager
def exclusive(world: str) -> Iterator[bool]:
    """資料フォルダごとに 1 つのプロセスだけが後追いを進める lock。取れなければ待たずに False を渡す。接続が切れれば外れる。"""
    key = int.from_bytes(hashlib.sha1(world.encode("utf-8")).digest()[:4], "big", signed=True)
    with _lock_connection() as connection:
        yield bool(connection.execute("SELECT pg_try_advisory_lock(%s, %s)", (FOLLOWUP_LOCK_NS, key)).fetchone()[0])


def forget_unregistered() -> int:
    """登録の無くなった資料フォルダの行を消す。"""
    _ensure()
    with _connect() as c:
        return c.execute(
            "DELETE FROM public.ocr_followups AS f "
            "WHERE NOT EXISTS (SELECT 1 FROM public.worlds AS w WHERE w.world_id=f.world)").rowcount


def unrecorded(world: str, generation: str, *, after: str, limit: int) -> list[dict[str, Any]]:
    """公開済みで、今の公開に合う行がまだ無い文書を、`after` より後ろから名前の順に `limit` 件まで返す。公開先を選んだ中で呼ぶ。"""
    _ensure()
    with _connect() as c:
        return c.execute(
            "SELECT doc.source_rel_path, doc.source_content_hash, doc.published_hash FROM ocr_documents AS doc "
            f"WHERE {_PUBLISHED} AND doc.source_rel_path>%(after)s "
            f"AND NOT EXISTS (SELECT 1 FROM public.ocr_followups AS f WHERE {_RECORDED}) "
            "ORDER BY doc.source_rel_path LIMIT %(limit)s",
            {"world": world, "generation": generation, "after": after, "limit": limit}).fetchall()


def prune(world: str, generation: str, *, keep: Iterable[str] = ()) -> None:
    """`keep`（待機側の世代）と今の世代のほかの行と、公開の無くなった文書の行を消す（公開待ちの行は残す）。`exclusive` の中、公開先を選んだ中で呼ぶ。"""
    _ensure()
    with _connect() as c:
        c.execute("DELETE FROM public.ocr_followups WHERE world=%s AND NOT (generation = ANY(%s::text[]))",
                  (world, sorted({generation, *keep})))
        c.execute(
            "DELETE FROM public.ocr_followups AS f WHERE f.world=%(world)s AND f.generation=%(generation)s "
            f"AND NOT EXISTS (SELECT 1 FROM ocr_documents AS doc WHERE {_PUBLISHED} "
            f"AND doc.source_rel_path=f.source_rel_path) AND NOT {_AWAITING}", {"world": world, "generation": generation})


def forget(row: dict[str, Any]) -> None:
    """公開の無くなった文書の行を消す（公開待ちの行は残す）。`exclusive` の中、公開先を選んだ中で呼ぶ。
    OCR ワーカーは `exclusive` を持たずに公開するので、呼ぶ側が確かめた後に同じ中身で公開が済んでいた行も残す。
    """
    _ensure()
    with _connect() as c:
        c.execute(
            "DELETE FROM public.ocr_followups AS f "
            "WHERE f.world=%s AND f.generation=%s AND f.source_rel_path=%s "
            f"AND NOT EXISTS (SELECT 1 FROM ocr_documents AS doc WHERE {_SAME_SOURCE} "
            "AND (doc.published_seq IS DISTINCT FROM doc.change_seq OR doc.published_hash=f.publication_hash))",
            (row["world"], row["generation"], row["source_rel_path"]))


def discard(row: dict[str, Any]) -> None:
    """公開の状態によらず行を消す（秘匿名になり、対象から外れた文書）。`exclusive` の中で呼ぶ。"""
    _ensure()
    with _connect() as c:
        c.execute("DELETE FROM public.ocr_followups WHERE world=%s AND generation=%s AND source_rel_path=%s",
                  (row["world"], row["generation"], row["source_rel_path"]))


def record(world: str, generation: str, documents: Iterable[dict[str, Any]]) -> None:
    """渡した文書の行を今の公開に合わせる。`documents` は `source_rel_path`・`source_content_hash`・`published_hash`・`job` を持つ。
    新しい公開は最初からの待ちにする。変わらない行は触らない。
    守ること: `exclusive` の中で呼ぶ（動いている行を戻さない）。
    """
    items = list(documents)
    if not items:
        return
    columns = [[item[name] for item in items] for name in
               ("source_rel_path", "source_content_hash", "published_hash", "job")]
    _ensure()
    with _connect() as c:
        c.execute(
            "INSERT INTO public.ocr_followups AS f "
            "(world, generation, source_rel_path, source_content_hash, publication_hash, job) "
            "SELECT %s::text, %s::text, item.rel, item.content, item.published, item.job "
            "FROM unnest(%s::text[], %s::text[], %s::text[], %s::text[]) AS item(rel, content, published, job) "
            "ON CONFLICT (world, generation, source_rel_path) DO UPDATE SET "
            "source_content_hash=EXCLUDED.source_content_hash, publication_hash=EXCLUDED.publication_hash, "
            "job=EXCLUDED.job, status='pending', reason='', attempts=0, next_at=now(), indexed=0, updated_at=now() "
            "WHERE f.job<>EXCLUDED.job OR f.source_content_hash<>EXCLUDED.source_content_hash",
            (world, generation, *columns))


def _decoded(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "reason": row["reason"].removeprefix(_SAVED_ONLY), "saved_only": row["reason"].startswith(_SAVED_ONLY)}


def unsettled(world: str, generation: str) -> list[dict[str, Any]]:
    """実行中のまま残った行（`exclusive` の中では、前のプロセスが途中で終わった行だけになる）と、復旧待ち・手動待ちの行。
    `stops` が真の行が 1 件でもあれば、同じ接続先へ別の文書を送り続けない。
    手動待ちに使える索引が無く世代の行を全部見るため、1 区切り・管理者の再開 1 回につき 1 度だけ呼ぶ。
    """
    _ensure()
    with _connect() as c:
        found = c.execute(
            "SELECT *, (status='manual' OR (status='waiting' AND next_at>now())) AS stops FROM public.ocr_followups "
            "WHERE world=%s AND generation=%s AND status IN ('running','manual','waiting') ORDER BY source_rel_path",
            (world, generation)).fetchall()
    return [_decoded(row) for row in found]


def held_streak(world: str, generation: str, *, ignore: Iterable[str]) -> int:
    """最後に反映できた文書より後に、`ignore` 以外の理由で保留になった文書の数（公開待ちの文書は数えない）。
    世代の行を全部見るため、進める行があるときと、保留が出たときだけ、公開先を選んだ中で呼ぶ。
    """
    _ensure()
    with _connect() as c:
        return int(c.execute(
            "SELECT count(*) AS held FROM public.ocr_followups AS f "
            "WHERE f.world=%(world)s AND f.generation=%(generation)s AND f.status='held' "
            f"AND NOT (f.reason = ANY(%(ignore)s::text[])) AND NOT {_AWAITING} AND f.updated_at>COALESCE("
            "(SELECT max(updated_at) FROM public.ocr_followups "
            " WHERE world=%(world)s AND generation=%(generation)s AND status='done'), '-infinity'::timestamptz)",
            {"world": world, "generation": generation, "ignore": sorted(ignore)}).fetchone()["held"])


def has_due(world: str, generation: str) -> bool:
    """`claim` で取れる行があるか。公開先を選んだ中で呼ぶ。"""
    _ensure()
    with _connect() as c:
        return c.execute("SELECT 1 AS hit FROM public.ocr_followups AS f "
                         f"WHERE f.world=%s AND f.generation=%s AND {_DUE} LIMIT 1",
                         (world, generation)).fetchone() is not None


def claim(world: str, generation: str) -> dict[str, Any] | None:
    """進められる文書を 1 件、実行中にして返す。送る前に試行回数を進め、途中で落ちた回も数える。
    復旧待ちの明けた文書を先に取る（接続先が戻ったかを、同じ 1 件だけで確かめる）。
    守ること: 公開待ちのほかに `unsettled` の `stops` の行が無いと確かめてから、`exclusive` の中、公開先を選んだ中で呼ぶ。
    守ること: 1 件を選ぶ部分は MATERIALIZED のまま置く。FROM の副問い合わせにすると、結合の途中で選び直されて複数の行が実行中になる。
    """
    _ensure()
    with _connect() as c:
        row = c.execute(
            "WITH due AS MATERIALIZED (SELECT f.source_rel_path FROM public.ocr_followups AS f "
            f"  WHERE f.world=%(world)s AND f.generation=%(generation)s AND {_DUE} "
            "  ORDER BY (f.status='waiting') DESC, f.next_at, f.updated_at, f.source_rel_path "
            "  LIMIT 1 FOR UPDATE SKIP LOCKED) "
            "UPDATE public.ocr_followups AS f SET status='running', attempts=f.attempts+1, updated_at=now() FROM due "
            "WHERE f.world=%(world)s AND f.generation=%(generation)s AND f.source_rel_path=due.source_rel_path "
            "RETURNING f.*", {"world": world, "generation": generation}).fetchone()
    return None if row is None else _decoded(row)


def finish(row: dict[str, Any], *, status: str, reason: str, next_at: float | None = None, indexed: int = 0,
           bytes_added: int = 0, refund: bool = False, saved_only: bool = False) -> bool:
    """`claim` した回の結果を書く。別の回・別の公開の行に変わっていたら何も書かず False。
    `next_at` は Unix 秒（None は今）。`refund` は送らずに終えた回の試行回数を戻す。
    `saved_only` は、次の回に保存済みのベクトルだけを使わせる（次の `claim` の行に同じ名前で返る）。
    """
    _ensure()
    with _connect() as c:
        return c.execute(
            "UPDATE public.ocr_followups SET status=%s, reason=%s, "
            "next_at=COALESCE(to_timestamp(%s::double precision), now()), indexed=%s, bytes_added=bytes_added+%s, "
            "attempts=GREATEST(attempts-%s, 0), updated_at=now() "
            "WHERE world=%s AND generation=%s AND source_rel_path=%s AND job=%s AND attempts=%s AND status='running' "
            "RETURNING 1 AS hit",
            (status, _SAVED_ONLY + reason if saved_only else reason, next_at, indexed, bytes_added, int(refund),
             row["world"], row["generation"], row["source_rel_path"], row["job"], row["attempts"]),
        ).fetchone() is not None


def retry(world: str, generation: str) -> int:
    """止まっている文書を最初からの待ちに戻し、戻した数を返す（管理者の再開）。"""
    _ensure()
    with _connect() as c:
        return c.execute(
            "UPDATE public.ocr_followups SET status='pending', reason='', attempts=0, next_at=now(), updated_at=now() "
            "WHERE world=%s AND generation=%s AND status IN ('waiting','held','manual','failed')",
            (world, generation)).rowcount


def tally(world: str, generation: str) -> list[dict[str, Any]]:
    """公開済みの文書の数を、状態と理由の組ごとに返す（`status`・`reason`・`documents`）。
    今の公開に合う行の無い文書は `status` が None の組になる（秘匿名の文書を含む）。公開先を選んだ中で呼ぶ。
    """
    _ensure()
    with _connect() as c:
        return c.execute(
            f"SELECT f.status, regexp_replace(f.reason, '^{_SAVED_ONLY}', '') AS reason, count(*) AS documents "
            f"FROM ocr_documents AS doc LEFT JOIN public.ocr_followups AS f ON {_RECORDED} WHERE {_PUBLISHED} "
            "GROUP BY 1, 2",
            {"world": world, "generation": generation}).fetchall()


def bytes_added(world: str, generation: str) -> int:
    _ensure()
    with _connect() as c:
        return int(c.execute("SELECT COALESCE(sum(bytes_added), 0) AS total FROM public.ocr_followups "
                             "WHERE world=%s AND generation=%s", (world, generation)).fetchone()["total"])


def embedding_deferred(world: str) -> bool:
    """管理者が埋め込みを延期したままか（取り込みの依頼と同じ判定を使う）。"""
    _ensure()
    with _connect() as c:
        return _embedding_payload(c, world, "followup", {}).get("embedding") == "defer"
