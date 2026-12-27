"""索引の作成時に選んだ表の区切りを、再開・更新・補充でも使う。"""

from . import embed_config
from .publication import binding


def for_world(world: str) -> int:
    # 公開管理を始める前の索引も、設定を持たない旧スロットも20行で作られている。
    record = binding.current(world)
    settings = (record or {}).get("settings") or {}
    return embed_config.effective_embed_table_max_rows(settings)
