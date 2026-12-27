"""初回グラフ作成時、接続中の Neo4j のデータ領域を確認できた場合だけ空きを監視する。"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from . import background

_log = logging.getLogger(__name__)


def _volume(uri, result):
    from neo4j.exceptions import ResultConsumedError

    from ..disk_estimate import _compose_project

    endpoint = urlsplit(uri)
    if (not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW")
            or endpoint.scheme != "bolt" or endpoint.hostname not in ("localhost", "127.0.0.1")
            or os.getenv("DOCKER_HOST") or os.getenv("DOCKER_CONTEXT")):
        return None
    try:
        address = result.consume().server.address
    except ResultConsumedError:
        return None
    if address[0] != "127.0.0.1" or address[1] != (endpoint.port or 7687):
        return None
    deadline = time.monotonic() + 5

    def docker(*args):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return subprocess.run(["docker", "--context", "default", *args], check=True, capture_output=True,
                              text=True, timeout=remaining).stdout.strip()

    project = _compose_project()
    name = f"{project}_neo4j"
    ids = docker("ps", "--filter", f"volume={name}", "--filter", f"label=com.docker.compose.project={project}",
                 "--filter", "label=com.docker.compose.service=neo4j", "--format", "{{.ID}}").splitlines()
    if len(ids) != 1:
        return None
    template = (
        "{{.State.Pid}}\t"
        "{{range $dest, $_ := .HostConfig.Tmpfs}}{{json $dest}}{{println}}{{end}}"
        '{{range .HostConfig.Mounts}}{{if eq .Type "tmpfs"}}{{json .Target}}{{println}}{{end}}{{end}}'
        "\t{{json .NetworkSettings.Ports}}\t{{json .Mounts}}"
    )
    pid, tmpfs, ports, mounts = docker("inspect", "--format", template, ids[0]).split("\t")
    for line in tmpfs.splitlines():
        target = os.path.normpath(json.loads(line))
        if target == "/data" or target.startswith("/data/"):
            return None
    if int(pid) <= 0 or json.loads(ports).get("7687/tcp") != [{"HostIp": "127.0.0.1", "HostPort": str(address[1])}]:
        return None
    data = [m for m in json.loads(mounts) if m["Destination"] == "/data" or m["Destination"].startswith("/data/")]
    if len(data) != 1 or data[0]["Destination"] != "/data" or data[0]["Type"] != "volume" or data[0]["Name"] != name:
        return None
    driver, options, path = docker("volume", "inspect", "--format",
                                   "{{.Driver}}\t{{if .Options}}true{{else}}false{{end}}\t{{.Mountpoint}}", name).split("\t")
    if driver != "local" or options != "false" or not path.startswith("/") or path != data[0]["Source"]:
        return None
    return Path(path), Path(f"/proc/{int(pid)}/root/data")


def initial_check(uri, result):
    """Docker の照会は最初だけ。別の置き場や、見つからないディレクトリの親の空きでは判定しない。"""
    from ..es_publish import MIN_FREE_BYTES

    def read():
        fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if not os.path.samestat(initial, data.stat()) or not os.path.samestat(initial, os.fstat(fd)):
                raise OSError
            return shutil.disk_usage(fd).free
        finally:
            os.close(fd)

    try:
        paths = _volume(uri, result)
        if paths:
            source, data = paths
            initial = source.stat()
            free = read()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        paths = None
    if not paths:
        _log.warning("Neo4j の保存先を照合できないため、グラフの空き監視を行いません")
        return None
    if free < MIN_FREE_BYTES:
        raise background.LowDiskStop(free)

    def check():
        try:
            free = read()
        except OSError as exc:
            _log.warning("Neo4j の保存先または空きを確認できなくなったため、取り込みを中断します")
            raise background.LowDiskStop(None) from exc
        if free < MIN_FREE_BYTES:
            raise background.LowDiskStop(free)

    return check
