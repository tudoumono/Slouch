"""実 PaddleOCR 推論だけを既存の Docker イメージで行う、試験用の engine。

ホスト側（`run_once` と DB）はそのまま動かし、画像と結果だけを stdin/stdout の 1 行 1 JSON で渡す。
コンテナの中では製品の `PaddleProcessSupervisor` を使う。
"""
from __future__ import annotations

import base64
import contextlib
import inspect
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from sherpa.ingest import ocr_engine
from sherpa.ingest.ocr_errors import (
    OCRInferenceProcessError,
    OCRResourceExhaustedError,
    OCRUnavailableError,
)

IMAGE = "sherpa/ocr-worker:paddleocr-3.7.0-cpu"
MODELS_ENV = "SYNTH_OCR_MODELS"

_READY_TIMEOUT_SECONDS = 180.0
# コンテナ内の supervisor が時間切れを報告し、子を止め終えるまでの余裕
_REPLY_GRACE_SECONDS = 20.0
_EXIT_GRACE_SECONDS = 15.0
_DOCKER_COMMAND_TIMEOUT_SECONDS = 30.0

# profile hash と推論の資源に効く設定。ホストとずれると hash が合わず、仕事を取れない
_FORWARDED_ENV = (
    "SHERPA_OCR_MODEL",
    "SHERPA_OCR_ONEDNN",
    "SHERPA_OCR_THREADS",
    "SHERPA_OCR_MAX_IMAGE_SIDE",
    "SHERPA_OCR_MAX_IMAGE_PIXELS",
    "SHERPA_OCR_DET_LIMIT_TYPE",
    "SHERPA_OCR_DET_LIMIT_SIDE_LEN",
    "SHERPA_OCR_REC_BATCH_SIZE",
    "SHERPA_OCR_MAX_PIXELS",
    "SHERPA_OCR_MAX_INPUT_BYTES",
)

# `run_once` の失敗の分類を保つため、コンテナ内の例外を同じ種類へ戻す
_REMOTE_ERRORS: dict[str, type[Exception]] = {
    cls.__name__: cls
    for cls in (
        OCRInferenceProcessError,
        OCRResourceExhaustedError,
        OCRUnavailableError,
        TimeoutError,
        MemoryError,
        ValueError,
    )
}


def _bridge() -> None:
    """コンテナ側の本体。ソースを `python -c` へ渡すので、この関数の外の名前を参照しない。"""
    import base64
    import json
    import os
    import queue
    import threading
    from pathlib import Path

    # Paddle と推論の子が標準出力へ書いても応答に混ざらないよう、応答用の口を分けて 1 は stderr へ向ける
    requests_in = os.fdopen(os.dup(0), "rb")
    replies_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)

    from sherpa.ingest import ocr_engine

    def reply(message):
        replies_out.write(json.dumps(message) + "\n")
        replies_out.flush()

    models = Path("/models")
    availability = ocr_engine.paddle_availability(models)
    if not availability.available:
        reply({"kind": "unavailable", "reason": availability.unavailable_reason})
        return

    inbox = queue.Queue()
    host_gone = threading.Event()

    def read_requests():
        for line in requests_in:
            inbox.put(line)
        host_gone.set()
        inbox.put(None)

    def stop_if_host_gone():
        if host_gone.is_set():
            raise EOFError("host closed stdin")

    work_root = Path("/tmp/paddle-work")
    work_root.mkdir(parents=True, exist_ok=True)
    supervisor = ocr_engine.PaddleProcessSupervisor(models, work_root=work_root)
    threading.Thread(target=read_requests, daemon=True).start()
    try:
        reply({"kind": "ready", "engine_profile_hash": supervisor.engine_profile_hash})
        while (line := inbox.get()) is not None:
            request = json.loads(line)
            try:
                prediction = supervisor.predict_monitored(
                    base64.b64decode(request["image_base64"], validate=True),
                    media_type=request["media_type"],
                    timeout_seconds=request["timeout_seconds"],
                    on_tick=stop_if_host_gone,
                    poll_seconds=0.5,
                )
                answer = {"kind": "result", "payload": prediction.to_payload()}
            except Exception as exc:
                answer = {"kind": "error", "error_type": type(exc).__name__, "detail": str(exc)}
            if host_gone.is_set():
                return
            reply({**answer, "request_id": request["request_id"]})
    finally:
        supervisor.close()


def _docker(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=check,
        timeout=_DOCKER_COMMAND_TIMEOUT_SECONDS,
    )


def container_exists(name: str) -> bool:
    """停止済みも含めて、その名前のコンテナが残っているか。"""
    listed = _docker(
        "ps", "--all", "--filter", f"name={name}", "--format", "{{.Names}}", check=True
    )
    return name in listed.stdout.split()


def _models_dir() -> Path:
    raw = os.environ.get(MODELS_ENV, "").strip()
    if not raw:
        raise RuntimeError(f"{MODELS_ENV} にローカルのモデルディレクトリを指定してください")
    models = Path(raw).expanduser().resolve()
    if not (models / "official_models").is_dir():
        raise RuntimeError(f"{MODELS_ENV} の直下に official_models/ がありません: {models}")
    return models


def _readonly_mount(source: Path, target: str) -> str:
    if "," in str(source):
        raise RuntimeError(f"--mount はカンマを含むパスを扱えません: {source}")
    return f"type=bind,source={source},target={target},readonly"


def _run_command(name: str, models: Path) -> list[str]:
    product = Path(ocr_engine.__file__).resolve().parents[1]
    forwarded = [arg for key in _FORWARDED_ENV if key in os.environ for arg in ("--env", key)]
    return [
        "docker", "run", "--rm", "--interactive", "--init",
        "--name", name,
        "--pull", "never",
        "--network", "none",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--workdir", "/app",
        "--mount", _readonly_mount(product, "/app/sherpa"),
        "--mount", _readonly_mount(models, "/models"),
        *forwarded,
        IMAGE,
        "python", "-c", f"{inspect.getsource(_bridge)}\n_bridge()\n",
    ]


class ContainerEngine:
    """`ocr_worker.run_once` へ渡せる engine。コンテナは 1 度だけ起動し、止めた後は再起動しない。"""

    engine_profile_hash = ocr_engine.profile_hash()
    model_revision = ocr_engine.profile_hash()

    def __init__(self, models: Path):
        self.container_name = f"sherpa-paddle-test-{uuid.uuid4().hex}"
        self._usable = True
        self._reclaimed = False
        self._outbox: queue.Queue[bytes | None] = queue.Queue()
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=30)
        # Ctrl-C を docker CLI へ直接届けず、回収の順序をこちらで決める
        self._process = subprocess.Popen(
            _run_command(self.container_name, models),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        for target in (self._write_requests, self._read_replies):
            threading.Thread(target=target, daemon=True).start()

    def _write_requests(self) -> None:
        # 書き込みは詰まりうるので別スレッドで行う。相手の終了は _read_replies が EOF で検知する
        with contextlib.suppress(OSError), self._process.stdin as stream:
            while (line := self._outbox.get()) is not None:
                stream.write(line)
                stream.flush()

    def _read_replies(self) -> None:
        for line in self._process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                message = None
            self._inbox.put(message if isinstance(message, dict) else {"kind": "invalid"})
        self._inbox.put(None)

    def _read_stderr(self) -> None:
        for line in self._process.stderr:
            self._stderr_tail.append(line.decode("utf-8", errors="replace").rstrip()[:500])

    def _exit_error(self) -> Exception:
        try:
            exit_code: int | None = self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            exit_code = None
        self._stderr_thread.join(timeout=1)
        detail = f"OCR container exited (exitcode={exit_code})\n" + "\n".join(self._stderr_tail)
        # 137 = SIGKILL。製品の supervisor と同じく資源不足として扱う
        return (OCRResourceExhaustedError if exit_code == 137 else OCRInferenceProcessError)(detail)

    def _receive(
        self, *, timeout_seconds: float, on_tick: Callable[[], None], poll_seconds: float
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        while True:
            on_tick()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("OCR container did not reply in time")
            try:
                message = self._inbox.get(timeout=min(poll_seconds, remaining))
            except queue.Empty:
                continue
            if message is None:
                raise self._exit_error()
            return message

    def wait_ready(self) -> None:
        message = self._receive(
            timeout_seconds=_READY_TIMEOUT_SECONDS, on_tick=lambda: None, poll_seconds=1.0
        )
        if message.get("kind") == "unavailable":
            raise OCRUnavailableError(f"OCR container is unavailable: {message.get('reason')}")
        if message.get("kind") != "ready":
            raise OCRInferenceProcessError("OCR container sent an invalid ready message")
        if message.get("engine_profile_hash") != self.engine_profile_hash:
            raise OCRUnavailableError("OCR container profile does not match the host profile")

    def predict_monitored(
        self,
        image_bytes: bytes,
        *,
        media_type: str,
        timeout_seconds: float,
        on_tick: Callable[[], None],
        poll_seconds: float = 1.0,
    ) -> ocr_engine.OCRPrediction:
        if timeout_seconds <= 0 or poll_seconds <= 0:
            raise ValueError("positive timeout and poll interval are required")
        if not self._usable:
            raise OCRInferenceProcessError("OCR container has already been stopped")
        request_id = uuid.uuid4().hex
        request = {
            "request_id": request_id,
            "media_type": media_type,
            "timeout_seconds": timeout_seconds,
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
        }
        self._outbox.put(json.dumps(request).encode("ascii") + b"\n")
        try:
            message = self._receive(
                timeout_seconds=timeout_seconds + _REPLY_GRACE_SECONDS,
                on_tick=on_tick,
                poll_seconds=poll_seconds,
            )
            if message.get("request_id") != request_id:
                raise OCRInferenceProcessError("OCR container response id mismatch")
        except BaseException:
            # 応答を受け取れないまま抜けると推論が残り、次の応答ともずれる
            self.reclaim()
            raise
        if message.get("kind") == "result":
            return ocr_engine.OCRPrediction.from_payload(message["payload"])
        error_type = str(message.get("error_type"))
        detail = f"{error_type}: {message.get('detail')}"
        raise _REMOTE_ERRORS.get(error_type, OCRInferenceProcessError)(detail)

    def predict(self, image_bytes: bytes, *, media_type: str) -> ocr_engine.OCRPrediction:
        return self.predict_monitored(
            image_bytes,
            media_type=media_type,
            timeout_seconds=ocr_engine.PADDLE_CPU_PROFILE.max_input_seconds,
            on_tick=lambda: None,
        )

    def reclaim(self) -> None:
        """自分が起動したコンテナだけを止め、残っていないことを確かめる。"""
        self._usable = False
        if self._reclaimed:
            return
        self._outbox.put(None)
        try:
            self._process.wait(timeout=_EXIT_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                _docker("rm", "--force", self.container_name)
                self._process.wait(timeout=_EXIT_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=_EXIT_GRACE_SECONDS)
        deadline = time.monotonic() + _EXIT_GRACE_SECONDS
        while container_exists(self.container_name):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"OCR container could not be removed: {self.container_name}")
            _docker("rm", "--force", self.container_name)
            time.sleep(0.5)
        self._reclaimed = True


@contextlib.contextmanager
def container_engine() -> Iterator[ContainerEngine]:
    """実 PaddleOCR のコンテナを 1 つ起動して engine を渡し、抜けるときに回収する。"""
    engine = ContainerEngine(_models_dir())
    try:
        engine.wait_ready()
        yield engine
    finally:
        engine.reclaim()
