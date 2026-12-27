"""公開待機側の、OCR の作り直しの回（refresh run）の行を先頭へ戻す。ワーカーが使う操作は ``ocr_refresh_runs`` に置く。
設計: docs/design/data.md「OCR（非同期・隔離ワーカー）」
"""
from __future__ import annotations

import re

from .db import _connect, _ensure
from .ocr_jobs import _tagged_hash, _world_id


_GENERATION_RE = re.compile(r"^[0-9a-f]{64}$")


def rewind_idle_refresh_run(world: str, canonical_generation_id: str, engine_profile_hash: str) -> bool:
    """展開の途中で止まったrunを、先頭からのqueuedへ戻す。戻したらTrue。有効なleaseを持つrunと終わったrunは変えない。

    守ること: 待機側を、その側の排他を取って作り直すときだけ呼ぶ。待機側にはcursorから続けるworkerがいないので、
    戻さないと``force``のenqueueがいつまでも受け付けられない。公開中の側はworkerが続きを進めるので呼ばない。
    仕事と文書の行は消さない（同じ仕事は``ocr_jobs_dispatch_key``で1行に保たれる）。
    """
    selected_world = _world_id(world)
    generation = canonical_generation_id.strip().lower()
    if _GENERATION_RE.fullmatch(generation) is None:
        raise ValueError("invalid canonical generation id")
    profile = _tagged_hash(engine_profile_hash)
    _ensure()
    with _connect() as connection:
        row = connection.execute(
            "UPDATE ocr_refresh_runs SET status='queued', attempts=0, cursor_rel_path=NULL, "
            "manifests_processed=0, selected_count=0, excluded_count=0, failed_binding_count=0, jobs_enqueued=0, "
            "lease_owner=NULL, lease_token=NULL, lease_expires_at=NULL, error_code=NULL, error_detail=NULL, "
            "finished_at=NULL, updated_at=now() "
            "WHERE world=%s AND canonical_generation_id=%s AND engine_profile_hash=%s "
            "AND (status='queued' OR (status='leased' AND lease_expires_at<=now())) RETURNING id",
            (selected_world, generation, profile),
        ).fetchone()
    return row is not None
