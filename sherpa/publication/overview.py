"""登録フォルダの概要に、公開状態と取り込み先を表示する。"""
from . import models, state


def summary(world):
    """保存済みの公開記録だけを返す。
    守ること: 開いたままの画面が取り込みの排他を妨げないよう、検索データの読取ロックを取らず、グラフにも接続しない。"""
    data = state.read(world)
    if not data:
        saved = models.existing(world, preview=True)
        target = {"provider": saved.get("provider"), "model": saved.get("model"),
                  "endpoint": models.display_endpoint(saved)} if saved else None
        return dict(world=world, mode="important", busy=False, live=None, embedding=target)
    slot = data["live"]
    live = {key: slot.get(key) for key in ("slot", "id", "status")}
    live["endpoint"] = models.display_endpoint(slot["settings"])
    live.update({k: slot["settings"].get(k) for k in ("provider", "model", "dimensions")})
    if not data["busy"] and slot["status"] == "ready":
        if slot.get("graph_pending"):
            live["graph_pending"] = True
        live["graph_format_mismatch"] = None  # 未確認。実検査は公開の詳細（runtime.inspect_slot）で行う
    return dict(world=world, mode=data["mode"], busy=data["busy"], live=live)
