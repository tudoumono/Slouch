"""資料フォルダの列挙・解決に使う、symlink を辿らないファイル種別の判定。
設計: docs/design/scope.md「資料フォルダの登録・解決・付け替え（registry）」
"""
from __future__ import annotations

import os
import stat as stat_mod
from pathlib import Path


def is_dir_strict(p: Path) -> bool:
    """`os.lstat()` でディレクトリかどうかを判定する（symlink は辿らない）。何も握りつぶさず、`FileNotFoundError` も他の `OSError` も呼び出し元へ伝播させる（扱いの分岐は呼び出し元の責務）。"""
    st = os.lstat(p)
    return stat_mod.S_ISDIR(st.st_mode)


def lstat_kind(p) -> str | None:
    """`os.lstat()` ベースで種別（`"dir"`／`"file"`／`"symlink"`／`None`）を返す。ENOENT だけは `None`、それ以外の `OSError` は呼び出し元へ伝播させる。"""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return None
    if stat_mod.S_ISLNK(st.st_mode):
        return "symlink"
    if stat_mod.S_ISDIR(st.st_mode):
        return "dir"
    if stat_mod.S_ISREG(st.st_mode):
        return "file"
    return None
