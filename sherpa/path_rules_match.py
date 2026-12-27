"""優先・除外の判定に使う、相対パスの正規化と包含の判定（設定・DB・ファイルシステムには触れない）。
設計: docs/design/settings.md「優先と除外」
"""
from __future__ import annotations

import posixpath


def normalize_scope(scope_paths) -> list:
    """`scope.normalize_scope_paths` と同じ（strip・空除去・重複排除）。循環 import を避けて複製している。"""
    out: list = []
    for x in scope_paths or []:
        s = (x or "").strip().strip("/")
        if s and s not in out:
            out.append(s)
    return out


def under(rel: str, paths) -> bool:
    """`rel` が `paths` のどれかと同じか、その配下にあるか。"""
    rp = (rel or "").strip("/")
    if "//" in rp or "/./" in rp or rp.startswith(("./", "..")) or "/.." in rp or rp.endswith("/."):
        rp = posixpath.normpath(rp).lstrip("/")  # `A/./B` や `A/../B` で除外を迂回させない
    return any(rp == p or rp.startswith(p + "/") for p in paths)
