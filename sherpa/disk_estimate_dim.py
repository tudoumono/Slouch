"""取り込み前のディスク容量の見積もりに使う、埋め込みの次元。
設計: docs/design/operations.md「取り込み前のディスク容量の見積もり」
"""
from __future__ import annotations

import os

from . import embed_infinity, embedding_choice, embeddings, store
from .es import indices
from .publication import binding


def deferred_without_vectors(world: str) -> bool:
    from . import disk_estimate

    return embedding_choice.deferred() and disk_estimate.no_saved_vectors(world)


def registration_dim(world: str) -> tuple[int, bool]:
    """初回の延期でも、既存キャッシュから索引に入るベクトルは見込む。"""
    if deferred_without_vectors(world):
        return 0, True
    return embed_dim(world, probe=False)


def embed_dim(world_id: str | None = None, *, probe: bool = True) -> tuple[int, bool]:
    """`(埋め込みの次元, 次元が分かっているか)`。無効なら `(0, True)`。
    Ollama と Infinity は、資料を含まない決まった短い文を 1 件送って測る。測れないときは索引のメタの保存値、
    無ければ最大側で見て「分かっていない」を返す（0 にしない）。
    """
    if os.environ.get("SHERPA_DISABLE_EMBED"):
        return 0, True
    try:
        if not world_id:
            system = store.get_system_settings()
            if embed_infinity.assignment(system):
                dim = embed_infinity.assigned_dimension(system)
                return (dim, True) if dim else (embeddings.EMBED_DIM_MAX, False)
        live = binding.current(world_id) if world_id else None
        if world_id and not probe and live is not None:
            # 登録中に全体設定の宛先が変わっても、選択済みの公開先だけで見積もる。
            saved = live["settings"]
            dim = saved.get("dimensions")
            if type(dim) is int and dim > 0:
                return dim, True
            if "provider" in saved and saved["provider"] is None:
                return 0, True
            return embeddings.EMBED_DIM_MAX, False
        cfg = embeddings.cfg(probe=probe and not world_id)
        if not cfg:
            saved = live["settings"] if live else {}
            if not saved.get("provider"):
                return 0, True
            cfg = {"dim": saved.get("dimensions")}
        if cfg.get("dim"):
            return int(cfg["dim"]), True
        return _stored_dim(world_id, cfg) or (embeddings.EMBED_DIM_MAX, False)
    except Exception:
        return embeddings.EMBED_DIM_MAX, False


def _stored_dim(world_id: str | None, cfg: dict) -> tuple[int, bool] | None:
    """同じモデルで作った索引に保存した次元。無ければ None。"""
    try:
        meta = (indices._index_meta(world_id) or {}) if world_id else {}
    except Exception:
        return None
    if meta.get("embed_provider") != cfg.get("provider") or meta.get("embed_model") != cfg.get("model"):
        return None
    stored = meta.get("dim")
    if isinstance(stored, int) and not isinstance(stored, bool) and stored > 0:
        return stored, True
    return None
