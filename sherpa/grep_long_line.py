"""保持の上限を超えた 1 行を、メモリを有界に保ったまま照合する（`grep_tool._CappedStreamReader` が使う）。
設計: docs/design/rag.md「読み取り部品の道具」
"""
from __future__ import annotations

import re

from . import text_encoding

# `str.splitlines()` が行の区切りとみなす文字（`\n` は読み取り側で除いてあるので含めない）。
_LOGICAL_BREAK_RE = re.compile("[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


class _LongLine:
    """上限を超えた 1 行を、メモリを有界に保ったまま最後まで見る。先頭の `line_max` バイトと、語の長さぶん重ねた区切り窓を順に `matcher` で調べ、一致した区切りを返す。"""

    def __init__(self, line_max: int, seam: int, matcher, encoding: str = "utf-8"):
        self._line_max = line_max
        self._encoding = "utf-8" if encoding == "utf-8-sig" else encoding
        self._seam = seam
        self._matcher = matcher
        self._head = b""
        self._win = b""
        self._hit_head = False
        self._hit_win: bytes | None = None
        self.overflowed = False  # 行の途中に行区切りがあり窓を使えない（窓では行番号が狂う）。先頭だけを返す
        self._scan_tail = b""

    def _has_inner_break(self, part: bytes) -> bool:
        """これまでに渡した全部の片（窓の側も含む）に、行末の CR 以外の論理改行があるか。多バイトの区切り文字が片の境目をまたぐ分は直前の 3 バイトを重ねて拾う。"""
        data = self._scan_tail + part
        self._scan_tail = data[-3:]
        text = text_encoding.decode(data, self._encoding)
        return bool(_LOGICAL_BREAK_RE.search(text[:-1] if text.endswith("\r") else text))

    def feed(self, part: bytes) -> None:
        if self.overflowed:
            return
        broke = bool(part) and self._has_inner_break(part)
        if len(self._head) < self._line_max:
            take = part[: self._line_max - len(self._head)]
            self._head += take
            part = part[len(take):]
            if len(self._head) == self._line_max and not broke:
                self._hit_head = bool(self._matcher(self._head))
                self._win = self._head[-self._seam:]
        if broke:
            self.overflowed = True
            return
        if not part or self._hit_head or self._hit_win is not None:
            return
        self._win += part
        if len(self._win) >= self._line_max:
            if self._matcher(self._win):
                self._hit_win = self._win
            self._win = self._win[-self._seam:]

    @property
    def windowed(self) -> bool:
        return self._hit_win is not None and not self._hit_head

    def finish(self) -> bytes:
        if self.overflowed:
            return self._head
        if not self._hit_head and self._hit_win is None and self._win and self._matcher(self._win):
            self._hit_win = self._win
        return self._head if self._hit_win is None or self._hit_head else self._hit_win
