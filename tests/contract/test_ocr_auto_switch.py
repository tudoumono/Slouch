"""見本だけを読む OCR ワーカーを、登録された資料フォルダへ切り替える契約（偽の docker と DB で流す）。"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _fake_bin import write_fake

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "ocr-switch-test"
SAMPLE_WORKER = f"true|{PROJECT}|ocr-worker|1|"

FAKE_DOCKER = r"""#!/bin/sh
echo "ARGS $* ROOT=${SHERPA_OCR_WORLD_ROOT:-} SAMPLES=${SHERPA_OCR_SAMPLES_ONLY:-}" >> "$FAKE_DOCKER_LOG"
case "$1" in
  image)
    [ "${FAKE_IMAGE_MISSING:-}" != 1 ] || exit 1
    case "$*" in
      *sherpa.overlay*) echo "sha256:original $FAKE_PLATFORM " ;;
      *Architecture*) echo "$FAKE_PLATFORM" ;;
    esac ;;
  inspect)
    [ "${FAKE_INSPECT_FAIL:-}" != 1 ] || exit 1
    echo "$FAKE_INSPECT" ;;
  compose)
    case " $* " in
      *" ps -q ocr-worker "*) [ "${FAKE_PS_FAIL:-}" != 1 ] || exit 1; printf '%s\n' $FAKE_IDS ;;
      *" up -d "*) exit "${FAKE_UP_RC:-0}" ;;
    esac ;;
esac
exit 0
"""


def _sha256(path: str) -> str:
    return hashlib.sha256(os.fsencode(path)).hexdigest()


@pytest.fixture
def switch(tmp_path):
    """使い捨てのアプリの木で ocr-up.sh を流し、結果と docker の呼び出し行を返す関数。"""
    tmp = tmp_path.resolve()
    app = tmp / "app"
    (app / "scripts/ocr").mkdir(parents=True)
    (app / "scripts/lib").symlink_to(ROOT / "scripts/lib")
    shutil.copy(ROOT / "scripts/ocr/ocr-up.sh", app / "scripts/ocr")
    (app / "scripts/ocr/ocr_runtime.py").symlink_to(ROOT / "scripts/ocr/ocr_runtime.py")
    (app / "VERSION").write_text("test")
    (app / "sherpa/ingest/ocr_samples").mkdir(parents=True)
    (app / "sherpa/__init__.py").touch()
    (app / "sherpa/store.py").write_text(
        "import json, os\ndef list_worlds_db(): return json.loads(os.environ['FAKE_REGISTRY'])\n")
    (tmp / "models/official_models").mkdir(parents=True)
    (tmp / "world").mkdir()
    (tmp / "empty.env").touch()
    log = tmp / "docker.log"
    log.touch()
    (tmp / "bin").mkdir()
    write_fake(tmp / "bin/docker", FAKE_DOCKER)

    def run(*args: str, roots: tuple[str, ...] = ("{tmp}/world",), **extra: str | None):
        """extra の None は、その環境変数を渡さないことを表す。"""
        paths = [r.replace("{tmp}", str(tmp)) for r in roots]
        registry = json.dumps([{"root_path": p} for p in paths])
        env = {
            **os.environ,
            "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}",
            "PYTHON_BIN": sys.executable,
            "FAKE_DOCKER_LOG": str(log),
            "FAKE_PLATFORM": "linux/amd64",
            "FAKE_IDS": "aaaaaaaaaaaa bbbbbbbbbbbb",
            "FAKE_INSPECT": f"{SAMPLE_WORKER}{app}",
            "FAKE_REGISTRY": registry,
            "COMPOSE_PROJECT_NAME": PROJECT,
            "SHERPA_COMPOSE_PROJECT": "",
            "SHERPA_ENV_FILE": str(tmp / "empty.env"),
            "SHERPA_OCR_ENABLED": "1",
            "SHERPA_OCR_WORLD_ROOT": "",
            "SHERPA_OCR_MODEL_CACHE": str(tmp / "models"),
            "SHERPA_OBSERVATION_DIR": str(tmp / "obs"),
            "SHERPA_OCR_EXPECTED_ROOT_SHA256": _sha256(paths[0] if paths else "") if args else None,
            **{k: v and v.replace("{tmp}", str(tmp)) for k, v in extra.items()},
        }
        env = {k: v for k, v in env.items() if v is not None}
        r =subprocess.run(["bash", str(app / "scripts/ocr/ocr-up.sh"), *args],
                           env=env, capture_output=True, text=True)
        return r, log.read_text(encoding="utf-8").splitlines()

    run.tmp = tmp
    return run


def _ups(lines: list[str]) -> list[str]:
    return [ln for ln in lines if " up -d " in ln]


def _assert_refused(result, lines: list[str]) -> None:
    assert result.returncode != 0
    assert "【失敗】" in result.stderr
    assert not _ups(lines)


def test_switches_only_the_sample_workers_and_keeps_their_count(switch):
    r, lines = switch("--activate-registered", SHERPA_OCR_WORKERS_RESOLVED="1", SHERPA_NEO4J_HEAP_RESOLVED="1228m")
    assert r.returncode == 0, r.stderr
    up, = _ups(lines)
    assert " up -d --no-deps --no-build --pull never --scale ocr-worker=2 ocr-worker " in up
    assert up.endswith(f"ROOT={switch.tmp / 'world'} SAMPLES=0")
    assert not any(ln.startswith(("ARGS pull", "ARGS rmi", "ARGS tag", "ARGS build")) or " build " in ln for ln in lines)


def test_container_check_reads_only_the_needed_keys(switch):
    _, lines = switch("--activate-registered")
    inspects = [ln for ln in lines if ln.startswith("ARGS inspect ")]
    assert [ln.split(" ROOT=")[0].rsplit(" ", 1)[1] for ln in inspects] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]
    for line in inspects:
        assert " -f " in line and 'eq . "SHERPA_OCR_SAMPLES_ONLY=1"' in line
        assert '{{index .Config.Labels "com.docker.compose.project.working_dir"}}' in line
        assert "json" not in line and "{{.}}" not in line


@pytest.mark.parametrize("extra", [
    {"SHERPA_OCR_ENABLED": "0"},
    {"SHERPA_OCR_MODEL_CACHE": "{tmp}/no-models"},
    {"SHERPA_OCR_WORLD_ROOT": "{tmp}/world"},
], ids=["disabled", "no_models", "explicit_root"])
def test_refuses_when_the_settings_do_not_allow_it(switch, extra):
    _assert_refused(*switch("--activate-registered", **extra))


def test_refuses_an_explicit_root_written_in_the_env_file(switch):
    env_file = switch.tmp / "explicit.env"
    env_file.write_text(f"SHERPA_OCR_WORLD_ROOT={switch.tmp / 'world'}\n", encoding="utf-8")
    _assert_refused(*switch("--activate-registered", SHERPA_ENV_FILE=str(env_file)))


def test_refuses_when_the_db_is_unavailable_without_leaking_the_detail(switch):
    r, lines = switch("--activate-registered", FAKE_REGISTRY="password=example")
    _assert_refused(r, lines)
    assert "登録情報を読めません" in r.stderr and "password=example" not in r.stderr


@pytest.mark.parametrize("roots", [
    (),
    ("{tmp}/world", "{tmp}/other"),
    ("",),
    ("/",),
    ("//",),
    ("world",),
    ("{tmp}/missing",),
    ("{tmp}/file",),
    ("{tmp}/link",),
    ("{tmp}/link/child",),
    ("{tmp}/other/../world",),
    ("{tmp}/a$HOME",),
    ("{tmp}/a:b",),
], ids=["none", "multiple", "empty", "root", "double_slash", "relative", "missing", "file", "symlink",
        "symlink_parent", "dotdot", "dollar", "colon"])
def test_refuses_unusable_registrations(switch, roots):
    for name in ("other", "world/child", "a$HOME", "a:b"):
        (switch.tmp / name).mkdir()
    (switch.tmp / "file").touch()
    (switch.tmp / "link").symlink_to(switch.tmp / "world")
    r, lines = switch("--activate-registered", roots=roots)
    _assert_refused(r, lines)
    assert "一致しません" not in r.stderr


@pytest.mark.parametrize("expected", [None, "", "0" * 64], ids=["unset", "empty", "mismatch"])
def test_refuses_without_the_matching_root_digest(switch, expected):
    r, lines = switch("--activate-registered", SHERPA_OCR_EXPECTED_ROOT_SHA256=expected)
    _assert_refused(r, lines)
    assert ("一致しません" if expected else "渡されていません") in r.stderr


def test_refuses_when_the_registration_changed_after_the_request(switch):
    (switch.tmp / "other").mkdir()
    r, lines = switch("--activate-registered", roots=("{tmp}/other",),
                      SHERPA_OCR_EXPECTED_ROOT_SHA256=_sha256(str(switch.tmp / "world")))
    _assert_refused(r, lines)
    assert "一致しません" in r.stderr and str(switch.tmp / "other") not in r.stderr


@pytest.mark.parametrize("working_dir", ["{tmp}/other-app", "{tmp}/missing-app", "", "."],
                         ids=["other_checkout", "missing", "no_label", "relative"])
def test_refuses_workers_started_from_another_checkout(switch, working_dir):
    (switch.tmp / "other-app").mkdir()
    r, lines = switch("--activate-registered", FAKE_INSPECT=SAMPLE_WORKER + working_dir)
    _assert_refused(r, lines)
    assert ("別のフォルダ" if working_dir.startswith("{tmp}") else "起動元のフォルダ") in r.stderr


def test_accepts_the_same_checkout_reached_through_a_symlink(switch):
    (switch.tmp / "app-link").symlink_to(switch.tmp / "app")
    r, lines = switch("--activate-registered", FAKE_INSPECT=SAMPLE_WORKER + "{tmp}/app-link")
    assert r.returncode == 0, r.stderr
    assert len(_ups(lines)) == 1


@pytest.mark.parametrize("extra", [
    {"FAKE_IDS": ""},
    {"FAKE_PS_FAIL": "1"},
    {"FAKE_INSPECT_FAIL": "1"},
    {"FAKE_INSPECT": f"true|{PROJECT}|ocr-worker||{{tmp}}/app"},
    {"FAKE_INSPECT": f"false|{PROJECT}|ocr-worker|1|{{tmp}}/app"},
    {"FAKE_INSPECT": "true|another-project|ocr-worker|1|{tmp}/app"},
    {"FAKE_IMAGE_MISSING": "1"},
    {"FAKE_PLATFORM": "linux/arm64"},
], ids=["not_running", "ps_fails", "inspect_fails", "already_registered", "stopped", "other_project",
        "no_image", "other_arch"])
def test_refuses_other_containers_and_never_touches_images(switch, extra):
    r, lines = switch("--activate-registered", **extra)
    _assert_refused(r, lines)
    assert not any(ln.startswith(("ARGS pull", "ARGS rmi")) or " build " in ln for ln in lines)


def test_failed_switch_is_reported(switch):
    r, lines = switch("--activate-registered", FAKE_UP_RC="1")
    assert r.returncode != 0 and "【失敗】" in r.stderr
    assert len(_ups(lines)) == 1


def test_normal_start_keeps_its_behaviour_and_announces_the_automatic_switch(switch):
    r, lines = switch(roots=())
    assert r.returncode == 0, r.stderr
    up, = _ups(lines)
    assert "--no-deps" not in up and up.endswith("SAMPLES=1")
    assert "自動で" in r.stdout and "make up" not in r.stdout
    assert not any(ln.startswith("ARGS inspect ") for ln in lines)


def test_normal_start_still_skips_without_failing(switch):
    r, lines = switch(SHERPA_OCR_ENABLED="0")
    assert r.returncode == 0 and "起動しません" in r.stdout
    assert not _ups(lines)
