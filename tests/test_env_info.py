import getpass
import json
import platform
import socket
import sys

import pytest

from selective_refusal import env_info


def test_collect_is_json_serializable_and_complete():
    info = env_info.collect_env_info()
    json.dumps(info)
    assert set(info["packages"]) == set(env_info.PACKAGES)
    assert info["packages"]["torch"] is not None
    assert info["cuda_available"] == (info["gpu"] is not None)


@pytest.mark.parametrize("identifier", [socket.gethostname(), getpass.getuser()])
def test_does_not_leak_machine_or_user_identity(identifier):
    # Short or generic names (e.g. a host called "linux") can match version strings by chance.
    if len(identifier) < 4 or identifier.lower() in platform.platform().lower():
        pytest.skip(f"identifier too generic to check: {identifier!r}")
    assert identifier not in json.dumps(env_info.collect_env_info())


def test_missing_command_returns_none():
    assert env_info._run(["definitely-not-an-installed-binary"]) is None


def test_failing_command_returns_none():
    assert env_info._run([sys.executable, "-c", "raise SystemExit(1)"]) is None


def test_empty_output_is_distinct_from_failure():
    assert env_info._run([sys.executable, "-c", "pass"]) == ""


def fake_git(commit, status, cwds):
    def run(cmd, cwd=None):
        cwds.append(cwd)
        return commit if "rev-parse" in cmd else status

    return run


@pytest.mark.parametrize(
    ("commit", "status", "dirty"),
    [
        ("abc123", "", False),  # clean tree
        ("abc123", " M src/x.py", True),
        ("abc123", None, None),  # status failed: unknown, not clean
        (None, None, None),  # not a repo
    ],
)
def test_git_fields(monkeypatch, commit, status, dirty):
    cwds = []
    monkeypatch.setattr(env_info, "_run", fake_git(commit, status, cwds))
    info = env_info.collect_env_info()
    assert info["git_commit"] == commit
    assert info["git_dirty"] is dirty
    # git must run from the package dir, not the caller's cwd.
    assert cwds and all(cwd == env_info._PACKAGE_DIR for cwd in cwds)


def test_write_creates_dir_and_file(tmp_path):
    path = env_info.write_env_info(tmp_path / "run" / "nested")
    assert path.name == "env_info.json"
    assert json.loads(path.read_text(encoding="utf-8"))["python"]
