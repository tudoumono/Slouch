"""資料フォルダの管理のエンドポイントの要求のモデル。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, StrictInt

from sherpa import embed_config

from . import base


# world（取込ディレクトリ）レジストリ管理（register/rebind/delete）。

class WorldReq(BaseModel):
    path: str  # 参照元（フォルダ選択で得た WSL パス）。
    label: str | None = None  # 表示名（未指定はフォルダ名）。UI が見せるのはこれ。
    world_id: str | None = None  # 内部識別子（省略時は自動採番・UI からは出さない）。


class RebindReq(BaseModel):
    path: str
    label: str | None = None


class DiffReq(BaseModel):
    path: str  # 差分チェック対象フォルダ（登録しない・読み取り専用）。


class FileStateReq(BaseModel):
    start: bool = False


class DiskEstimateReq(BaseModel):
    fill_only: bool = False
    defer_embedding: bool = False
    label: str | None = None
    path: str | None = None  # 登録前のフォルダ（フォルダ選択で得た WSL パス）。
    world_id: str | None = None  # 登録済みの資料フォルダの更新前の見積もり。


class ReconvertReq(BaseModel):
    rel: str  # 再変換対象（world root 相対パス・失敗一覧の 1 行）。


class ResumePlanReq(BaseModel):
    rows: StrictInt = Field(ge=embed_config.EMBED_TABLE_MAX_ROWS_MIN, le=embed_config.EMBED_TABLE_MAX_ROWS_MAX)
    dim: StrictInt = Field(ge=embed_config.EMBED_DIM_MIN, le=embed_config.EMBED_DIM_MAX)
    token: str = Field(min_length=1, max_length=128)  # `GET /worlds/{wid}/resume-plan` が返した確認の印。
    confirm_cost: Literal[True]  # 埋め込みを作り直す費用の確認。


class RerunReq(BaseModel):
    world: str | None = base._WorldField
