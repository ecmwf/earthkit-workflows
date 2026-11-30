# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable

import pytest

import cascade.executor.platform as platform
import cascade.executor.runner.setup as setup


def test_get_new_worker_method_defaults_by_platform(monkeypatch) -> None:
    monkeypatch.setattr(platform.sys, "platform", "darwin")
    monkeypatch.delenv("CASCADE_NEW_WORKER_METHOD", raising=False)
    assert platform.get_new_worker_method() == "multiprocessing"
    monkeypatch.setattr(platform.sys, "platform", "linux")
    assert platform.get_new_worker_method() == "multiprocessing"
    monkeypatch.setattr(platform.sys, "platform", "plan9")
    assert platform.get_new_worker_method() == "popen"
    monkeypatch.setenv("CASCADE_NEW_WORKER_METHOD", "popen")
    assert platform.get_new_worker_method() == "popen"
    monkeypatch.setenv("CASCADE_NEW_WORKER_METHOD", "multiprocessing")
    assert platform.get_new_worker_method() == "multiprocessing"
    monkeypatch.setenv("CASCADE_NEW_WORKER_METHOD", "invalid")
    with pytest.raises(ValueError):
        platform.get_new_worker_method()


@dataclass
class _FakePopen:
    args: list[str]
    env: dict[str, str]
    stdout: BinaryIO | None = None
    stderr: BinaryIO | None = None
    alive: bool = True
    killed: bool = False
    terminated: bool = False

    @property
    def pid(self) -> int:
        return 1234

    def poll(self) -> int | None:
        return None if self.alive else 0

    def is_alive(self) -> bool:
        return self.alive

    def wait(self, timeout: float | None = None) -> int:
        self.alive = False
        return 0

    def terminate(self) -> None:
        self.terminated = True
        self.alive = False

    def kill(self) -> None:
        self.killed = True
        self.alive = False


def test_launch_in_venv_popen(monkeypatch) -> None:
    captured_args: list[str] | None = None
    captured_env: dict[str, str] | None = None
    captured_stdout: BinaryIO | None = None
    captured_stderr: BinaryIO | None = None

    def fake_popen(args, env, stdout=None, stderr=None):  # type: ignore[no-untyped-def]
        nonlocal captured_args, captured_env, captured_stdout, captured_stderr
        captured_args = list(args)
        captured_env = dict(env)
        captured_stdout = stdout
        captured_stderr = stderr
        return _FakePopen(args=list(args), env=dict(env), stdout=stdout, stderr=stderr)

    monkeypatch.setattr(setup.subprocess, "Popen", fake_popen)

    monkeypatch.setenv("CASCADE_NEW_WORKER_METHOD", "popen")
    handle = setup.launch_in_venv("demo.module", "/tmp/demo-venv", {"X_TEST": "1"})

    assert isinstance(handle, setup.PopenWorkerProcessHandle)
    assert captured_args == ["/tmp/demo-venv/bin/python", "-m", "demo.module"]
    assert captured_env is not None
    assert captured_env["VIRTUAL_ENV"] == "/tmp/demo-venv"
    assert captured_env["X_TEST"] == "1"
    assert captured_env["PATH"].startswith("/tmp/demo-venv/bin")
    assert captured_stdout is None
    assert captured_stderr is None
    assert handle.pid == 1234


def test_launch_in_venv_popen_redirects_stdio(tmp_path, monkeypatch) -> None:
    captured_stdout_name: str | None = None
    captured_stderr_name: str | None = None

    def fake_popen(args, env, stdout=None, stderr=None):  # type: ignore[no-untyped-def]
        nonlocal captured_stdout_name, captured_stderr_name
        captured_stdout_name = None if stdout is None else stdout.name
        captured_stderr_name = None if stderr is None else stderr.name
        return _FakePopen(args=list(args), env=dict(env), stdout=stdout, stderr=stderr)

    monkeypatch.setattr(setup.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("CASCADE_NEW_WORKER_METHOD", "popen")

    stdout_path = str(tmp_path / "worker.stdout.txt")
    stderr_path = str(tmp_path / "worker.stderr.txt")
    setup.launch_in_venv(
        "demo.module",
        "/tmp/demo-venv",
        {"X_TEST": "1"},
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )

    assert captured_stdout_name == stdout_path
    assert captured_stderr_name == stderr_path


class _FakeProcess:
    def __init__(self) -> None:
        self.started = False
        self.alive = True
        self.exitcode = None
        self.pid = 4321
        self.terminated = False
        self.killed = False
        self.target: object | None = None
        self.args: tuple[object, ...] | None = None

    def start(self) -> None:
        self.started = True

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout: float | None = None) -> None:
        self.alive = False
        if self.exitcode is None:
            self.exitcode = 0

    def terminate(self) -> None:
        self.terminated = True
        self.alive = False
        self.exitcode = -15

    def kill(self) -> None:
        self.killed = True
        self.alive = False
        self.exitcode = -9


def test_launch_in_venv_multiprocessing(monkeypatch) -> None:
    fake_process = _FakeProcess()

    class _FakeContext:
        def Process(self, target, args):  # type: ignore[no-untyped-def]
            fake_process.target = target
            fake_process.args = tuple(args)
            return fake_process

    monkeypatch.setattr(setup.mp, "get_context", lambda method: _FakeContext())

    monkeypatch.setenv("CASCADE_NEW_WORKER_METHOD", "multiprocessing")
    handle = setup.launch_in_venv("demo.module", "/tmp/demo-venv", {"X_TEST": "1"})

    assert isinstance(handle, setup.MpWorkerProcessHandle)
    assert fake_process.started
    assert fake_process.args == ("demo.module", "/tmp/demo-venv", {"X_TEST": "1"}, None, None)
    assert fake_process.target is setup._launch_worker_module
    assert handle.pid == 4321
    assert handle.poll() is None
    assert handle.is_alive()
    handle.terminate()
    assert fake_process.terminated
    assert handle.poll() == -15
    assert handle.wait() == -15


def test_launch_in_venv_multiprocessing_redirects_stdio(monkeypatch) -> None:
    fake_process = _FakeProcess()

    class _FakeContext:
        def Process(self, target, args):  # type: ignore[no-untyped-def]
            fake_process.target = target
            fake_process.args = tuple(args)
            return fake_process

    monkeypatch.setattr(setup.mp, "get_context", lambda method: _FakeContext())
    monkeypatch.setenv("CASCADE_NEW_WORKER_METHOD", "multiprocessing")

    setup.launch_in_venv(
        "demo.module",
        "/tmp/demo-venv",
        {"X_TEST": "1"},
        stdout_path="/tmp/worker.stdout.txt",
        stderr_path="/tmp/worker.stderr.txt",
    )
    assert fake_process.args == (
        "demo.module",
        "/tmp/demo-venv",
        {"X_TEST": "1"},
        "/tmp/worker.stdout.txt",
        "/tmp/worker.stderr.txt",
    )


def _run_create_venv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[str]]:
    commands: list[list[str]] = []

    def fake_run_command(
        command: list[str], checker: Callable[[subprocess.CompletedProcess], None]
    ) -> subprocess.CompletedProcess[str]:
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr=" + dummy==1.0\n")

    monkeypatch.setattr(setup, "run_command", fake_run_command)
    monkeypatch.setattr(setup, "initial_venv_packages", lambda: ["dummy==1.0"])
    monkeypatch.setattr(setup, "venv_root", str(tmp_path))
    td, installed = setup.create_venv(["https://example.com/simple/"])
    td.cleanup()
    assert installed == {"dummy": "1.0"}
    return commands


def test_create_venv_passes_cache_and_offline_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VENV_CACHE", "/some/cache")
    monkeypatch.setenv("VENV_OFFLINE", "1")
    venv_cmd, install_cmd = _run_create_venv(monkeypatch, tmp_path)
    assert venv_cmd[:2] == ["uv", "venv"]
    assert install_cmd[:3] == ["uv", "pip", "install"]
    for command in (venv_cmd, install_cmd):
        assert "--offline" in command
        assert command[command.index("--cache-dir") + 1] == "/some/cache"
    assert install_cmd[-1] == "dummy==1.0"
    assert "--extra-index-url" in install_cmd


def test_create_venv_omits_cache_and_offline_flags_when_unset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("VENV_CACHE", raising=False)
    monkeypatch.delenv("VENV_OFFLINE", raising=False)
    venv_cmd, install_cmd = _run_create_venv(monkeypatch, tmp_path)
    for command in (venv_cmd, install_cmd):
        assert "--offline" not in command
        assert "--cache-dir" not in command


def test_terminate_worker_grace_period(tmp_path) -> None:
    calls: list[tuple[str, float | None]] = []

    @dataclass
    class _TermProc(setup.WorkerProcessHandle):
        alive: bool = True
        terminated: bool = False
        killed: bool = False

        @property
        def pid(self) -> int:
            return 9999

        def poll(self) -> int | None:
            return None if self.alive else 0

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            calls.append(("terminate", None))
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int | None:
            calls.append(("wait", timeout))
            if timeout is not None:
                raise TimeoutError
            self.alive = False
            return 0

        def kill(self) -> None:
            calls.append(("kill", None))
            self.killed = True
            self.alive = False

    proc = _TermProc()
    venv_dir = setup.tempfile.TemporaryDirectory(dir=tmp_path)

    setup.terminate_worker(proc, venv_dir)

    assert calls == [("terminate", None), ("wait", 5), ("kill", None), ("wait", None)]
