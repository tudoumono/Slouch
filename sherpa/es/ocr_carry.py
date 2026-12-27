"""索引の入れ替え（全体の作り直し・文書ごとの入れ替え）で消える OCR の断片の引き継ぎ。
断片は写さない。① ベクトルの鍵を控えてキャッシュに残し（`save_keys`）② 後追いの済みの行を待ちへ戻す（`mark_lost`）。
入れ直しは後追い（`ingest.ocr_followup`）が、公開済みの OCR の結果とキャッシュのベクトルから行う。
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, field

from .. import worlds
from . import base, embed_cache, ocr_index_chunks, ocr_index_guard

_RELS_PER_QUERY = 1000
_HEAVY = ["text", "vector_text", "embedding"]
# OCR の断片の欄のうち重要度でないもの（`ocr_index_chunks._document_meta`・`_body` とベクトルの欄）。
# 守ること: 断片に欄を足したらここにも足す（漏れると、変わっていない画像の OCR まで更新のたびに消えて入れ直しになる）
_NOT_IMPORTANCE = frozenset({*_HEAVY, "vector_status", "doc_id", "ext", "branch", "top_scope", "scopes",
                             "extraction_method", "chunk_id", "locator"})


def save_keys(world: str, idx: str, ec: dict, rels: list | None = None) -> set | None:
    """入れ替える前の索引 `idx` にある OCR の断片の鍵を `ocr_keys` に控える。`rels` を渡すとその文書だけを読み、控えた鍵を返す（省略時は空の集合）。
    索引を読めなければ None（呼び出し元はキャッシュを掃除しない）。キャッシュ DB に書けなければ OSError。
    索引に OCR の無い文書の前の控えは残す（入れ直しが済む前に、もう一度入れ替えても失わない）。対象でなくなった文書の控えは消す。
    """
    keys: set = set()
    conn = embed_cache._embed_cache_connect(world, create=False)
    if conn is None:
        if embed_cache._embed_cache_db_path(world).exists():
            raise OSError(f"embed cache DB へ接続できません（world={world}）")
        return keys
    try:
        kept = None if rels is None else [rel for rel in rels if _wanted(world, rel)]
        conn.execute("CREATE TEMP TABLE ocr_seen (doc_id TEXT, key TEXT, PRIMARY KEY (doc_id, key)) WITHOUT ROWID")
        if not _scan(world, idx, ec, kept, conn, keys):
            return None
        with conn:
            conn.execute(embed_cache._OCR_DDL)
            conn.execute("DELETE FROM ocr_keys WHERE doc_id IN (SELECT doc_id FROM temp.ocr_seen)")
            conn.execute("INSERT INTO ocr_keys(doc_id, key) SELECT doc_id, key FROM temp.ocr_seen")
        if rels is None:
            saved = [row[0] for row in conn.execute("SELECT DISTINCT doc_id FROM ocr_keys")]
            gone = [rel for rel in saved if not _wanted(world, rel)]
        else:
            gone = sorted(set(rels) - set(kept))
        with conn:
            conn.executemany("DELETE FROM ocr_keys WHERE doc_id=?", [(rel,) for rel in gone])
        return keys
    except sqlite3.Error as exc:
        embed_cache._stop_if_cache_full(exc)
        raise OSError(str(exc)) from exc
    finally:
        conn.close()


def _scan(world: str, idx: str, ec: dict, rels: list | None, conn, keys: set) -> bool:
    """OCR の断片だけを scroll で読み、鍵を一時表へ入れる。索引を読めなければ False。"""
    from . import doc_replace

    def page(hits: list) -> bool:
        rows = []
        for hit in hits:
            src = hit.get("_source") or {}
            rel, text = src.get("doc_id"), src.get("text")
            if isinstance(rel, str) and isinstance(text, str):
                rows.append((rel, embed_cache._chunk_key(ec, text)))
        with conn:
            conn.executemany("INSERT OR IGNORE INTO temp.ocr_seen(doc_id, key) VALUES (?, ?)", rows)
        if rels is not None:
            keys.update(key for _rel, key in rows)
        return False

    filters = [[ocr_index_chunks.MARKED]] if rels is None else [
        [ocr_index_chunks.MARKED, {"terms": {"doc_id": part}}] for part in embed_cache._sql_chunks(rels, _RELS_PER_QUERY)]
    try:
        for each in filters:
            doc_replace._scroll_each(idx, {"bool": {"filter": each}}, ["doc_id", "text"], page)
    except sqlite3.Error:
        raise
    except Exception as exc:  # noqa: BLE001 - 読めない原因によらず、控えが欠けたままキャッシュを掃除させない
        base._embed_log.warning("es_index: OCR の断片を読めませんでした（埋め込みのキャッシュの掃除を見送ります）: world=%s error=%s",
                                world, type(exc).__name__)
        return False
    return True


@dataclass(frozen=True)
class Survey:
    """索引の OCR の断片の調べ（`survey`）。`drop` は OCR の断片だけを持つ文書のうち断片を消す rel、`stale` は今の文書のうち OCR が古い rel。
    `unseen` が真なら、原本が消えたのか見えないだけなのかを確かめられない文書があり、ほかの 2 つは空。"""
    drop: list = field(default_factory=list)
    stale: list = field(default_factory=list)
    unseen: bool = False


def survey(world: str, idx: str, *, known: set, checked: set, res_map: dict) -> Survey:
    """索引 `idx` の OCR の断片を 1 回の scroll で読み、消す文書と入れ替える文書を分ける。確かめられなければ例外（呼び出し元は更新を見送る）。
    `known` は今の文書と部分更新の控えの rel、`checked` はそのうち OCR が今の原本のものかを比べる rel、`res_map` は重要度の解決結果。
    `known` に無い文書（変換結果の無い画像など）は、原本が対象のままで、公開と重要度が今と同じと確かめられたものだけを残す。
    """
    from . import doc_replace

    found: dict = {}
    baked: dict = {}

    def page(hits: list) -> bool:
        for hit in hits:
            src = hit.get("_source") or {}
            rel = src.get("doc_id")
            if not isinstance(rel, str) or (rel in known and rel not in checked):
                continue
            found.setdefault(rel, set()).add(ocr_index_guard.bare_hash((src.get("locator") or {}).get("publication_hash")))
            if rel not in known:
                baked.setdefault(rel, set()).add(_comparable({k: v for k, v in src.items() if k not in _NOT_IMPORTANCE}))
        return False

    doc_replace._scroll_each(idx, {"bool": {"filter": [ocr_index_chunks.MARKED]}}, {"excludes": _HEAVY}, page)
    present = {rel: _presence(world, rel) for rel in sorted(baked)}
    if None in present.values():
        return Survey(unseen=True)
    drop = {rel for rel, here in present.items() if not here or baked[rel] != {_importance_now(res_map, rel)}}
    outdated = _outdated(world, {rel: found[rel] for rel in found if rel not in drop}, set(baked))
    return Survey(drop=sorted(drop | (outdated & set(baked))), stale=sorted(outdated - set(baked)))


def _comparable(fields: dict) -> str:
    return json.dumps({k: v for k, v in fields.items() if v is not None}, ensure_ascii=False, sort_keys=True)


def _importance_now(res_map: dict, rel: str) -> str:
    """今 OCR の断片を入れるなら焼き込む重要度の欄（`ocr_index_chunks._document_meta` と同じ決め方）。"""
    from ..ingest import importance

    return _comparable(importance.public_fields(res_map.get(rel)) if res_map else {})


def _outdated(world: str, found: dict, ocr_only: set) -> set:
    """`found`（`{rel: {公開のハッシュ}}`）のうち、OCR の断片が今の原本のものと確かめられない文書。
    画像だけの差し替えは派生の MD も来歴も変えないことがあり、文書の印では見つからない。原本は読まず、公開中の Evidence のハッシュと比べる。
    Evidence が無い・読めない文書も含める（grep 用の平文の片付け `ocr_text_sync.drop_outdated` と同じ扱い）。
    ただし `ocr_only` の文書の Evidence があるのに読めないときは例外にする（消すと、その文書は検索から丸ごと落ちる）。
    """
    from ..ingest import ocr_text_sync

    if not found:
        return set()
    recorded = _recorded_sources(world, sorted(found))
    outdated = set()
    for rel, publications in sorted(found.items()):
        source = ocr_index_guard.bare_hash(ocr_text_sync.current_content_hash(world, rel))
        if not source and rel in ocr_only and _evidence_exists(world, rel):
            raise OSError("ocr evidence unreadable")
        if not source or not all(publication and (source in recorded.get((rel, publication), ())
                                                  or _published_from(world, rel, publication, source))
                                 for publication in publications):
            outdated.add(rel)
    return outdated


def _evidence_exists(world: str, rel: str) -> bool:
    """公開中の派生に、その文書の Evidence のファイルがあるか（場所は `ocr_text_sync.current_content_hash` と同じ）。確かめられなければ OSError。"""
    from ..ingest import derived_generation

    try:
        os.lstat(os.path.join(derived_generation.active_ir_dir(worlds.derived_dir(world)), rel + ".evidence.json"))
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _recorded_sources(world: str, rels: list) -> dict:
    """後追いの行にある、OCR の公開ごとの原本のハッシュ `{(rel, 公開のハッシュ): {原本のハッシュ}}`。
    公開と原本の組は世代が変わっても変わらないので、世代では絞らない。"""
    from ..store.db import _connect, _ensure

    _ensure()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT source_rel_path, publication_hash, source_content_hash FROM public.ocr_followups "
            "WHERE world=%(world)s AND source_rel_path = ANY(%(rels)s::text[])", {"world": world, "rels": rels}).fetchall()
    out: dict = {}
    for row in rows:
        key = (row["source_rel_path"], ocr_index_guard.bare_hash(row["publication_hash"]))
        out.setdefault(key, set()).add(ocr_index_guard.bare_hash(row["source_content_hash"]))
    return out


def _published_from(world: str, rel: str, publication: str, source: str) -> bool:
    """OCR の台帳で、`publication` が原本 `source` の今の公開か。
    守ること: `published_seq` も見る（読み直しを待つ間は、原本のハッシュだけが新しく、公開は前の原本のままのことがある）。"""
    from ..store import ocr_documents

    document = ocr_documents.publication_state(world, rel)
    return bool(document and document["published_seq"] == document["change_seq"]
                and ocr_index_guard.bare_hash(document["published_hash"]) == publication
                and ocr_index_guard.bare_hash(document["source_content_hash"]) == source)


def mark_lost(world: str, rels: list | None = None) -> None:
    """これから入れ替える索引の公開世代で、反映済みの OCR を待ちへ戻す（`rels` を渡すとその文書だけ）。
    守ること: 別名の付け替えの前に呼び、書けなければ付け替えない（後に書くと、間で落ちたとき消えたことに気づけない）。
    付け替えに失敗しても、後追いは索引にある断片を見て何も書かずに済みへ戻す。
    原本の有無では絞らない: 断片は渡した文書すべてで消えるので、済みのまま残すと、同じ中身の原本が戻っても入れ直されない。
    """
    from ..publication import binding
    from ..store.db import _connect, _ensure

    if rels is not None and not rels:
        return
    record = binding.current(world)
    generation = record["id"] if record else None
    _ensure()
    with _connect() as connection:
        connection.execute(
            "UPDATE public.ocr_followups SET status='pending', reason='index_replaced', attempts=0, next_at=now(), "
            "indexed=0, updated_at=now() WHERE world=%(world)s AND status='done' "
            "AND (%(generation)s::text IS NULL OR generation=%(generation)s::text) "
            "AND (%(rels)s::text[] IS NULL OR source_rel_path = ANY(%(rels)s::text[]))",
            {"world": world, "generation": generation, "rels": rels})


def unconfirmed(world: str, rels: list) -> bool:
    """`rels` に、原本が消えたのか見えないだけ（共有の切断・権限など）なのかを確かめられない文書があるか。"""
    return any(_presence(world, rel) is None for rel in rels)


def _wanted(world: str, rel: str) -> bool:
    """今も OCR を索引に入れる対象の文書か（原本があり、秘匿名・除外でない）。確かめられなければ対象とみなす。"""
    return _presence(world, rel) is not False


def _presence(world: str, rel: str) -> bool | None:
    """対象の原本があれば True、無い・秘匿名・除外なら False、確かめられなければ None。
    変換結果の無い画像も対象なので、文書の一覧では判定しない。
    守ること: `os.path.lexists` を使わない（切断や権限のエラーも「無い」にする）。"""
    try:
        ocr_index_guard._check_name(world, rel)
    except ocr_index_guard.Halt as halt:
        return None if halt.state == ocr_index_guard.HELD else False
    root = worlds.world_dir(world)
    if not root:
        return None
    try:
        os.lstat(os.path.join(root, rel))
        return True
    except (FileNotFoundError, NotADirectoryError, ValueError):
        # 共有が外れると、根ごと「無い」に見える
        return False if os.path.isdir(root) else None
    except OSError:
        return None
