# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Macos-vs-Linux specific code"""

import fcntl
import logging
import multiprocessing as mp
import os
import signal
import socket
import subprocess
import sys
import threading
import typing
from types import FrameType

from cascade.low.exceptions import CascadeInternalError

logger = logging.getLogger(__name__)

NewWorkerMethod = typing.Literal["popen", "multiprocessing"]

NEW_WORKER_METHOD_BY_PLATFORM: dict[str, NewWorkerMethod] = {
    "darwin": "multiprocessing",
    "linux": "multiprocessing",
}


def get_bindabble_self() -> str:
    """Returns a hostname such that zmq can bind to it"""

    if sys.platform == "darwin":
        # NOTE on macos, getfqdn usually returns like '66246.local', which can't then be bound to
        # This is a stopper for running a cluster of macos devices -- but we don't plan that yet
        return "localhost"
    else:
        # NOTE not sure if fqdn or hostname is better -- all we need is for it to be resolvable within cluster
        return socket.gethostname()  # socket.getfqdn()


MpSituation = typing.Literal["worker", "executor-loc", "executor-shm", "executor-dataserver", "gateway", "other"]
_MpSituation = typing.get_args(MpSituation)


def get_mp_ctx(situation: MpSituation) -> mp.context.ForkContext | mp.context.SpawnContext | mp.context.ForkServerContext:
    """Generally, forking is safe everywhere as we try to be careful not to
    initialize non-safe objects prior to forking. However, combination of
    mac + mps + anemoi + pickled callables causes xpc_error_connection_invalid,
    thus we stick to spawn on darwin platforms. Setting
    OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES helps some but not fully.

    We distinguish in which situation is this method called, as fine graining
    may be (eventually) possible
    """

    if situation not in _MpSituation:
        raise CascadeInternalError(f"{situation=} is not in {_MpSituation}")
    if sys.platform == "darwin":
        return mp.get_context("spawn")
    elif situation in ("executor-loc"):
        # NOTE in the case of executor being launched locally, from eg cascade main
        # after it has constructed a jobInstance, there is a chance of the process
        # being tainted with some imports such as earthkit.workflows.fluent which in
        # turn brings in numpy -- therefore, we cannot allow to fork
        return mp.get_context("forkserver")
    else:
        return mp.get_context("fork")


SIGTERM_EXIT_CODE = 128 + signal.SIGTERM


def _sigterm_to_exit(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(SIGTERM_EXIT_CODE)


def install_sigterm_exit() -> None:
    """Converts SIGTERM into SystemExit, so that `finally` blocks and context managers
    get to run. By default, python just dies on SIGTERM without running either.

    Must be called explicitly in every process entrypoint that needs it -- do not rely on inheritance
    via fork, as the start method may be forkserver/spawn. Only effective in the main thread.
    """
    if threading.current_thread() is not threading.main_thread():
        logger.warning("not in main thread, cannot install sigterm handler")
        return
    signal.signal(signal.SIGTERM, _sigterm_to_exit)


def get_new_worker_method() -> NewWorkerMethod:
    env_value = os.environ.get("CASCADE_NEW_WORKER_METHOD")
    if env_value is not None and env_value != "":
        if env_value in typing.get_args(NewWorkerMethod):
            return typing.cast(NewWorkerMethod, env_value)
        raise ValueError(f"unrecognized CASCADE_NEW_WORKER_METHOD={env_value!r}")
    return NEW_WORKER_METHOD_BY_PLATFORM.get(sys.platform, "popen")


# NOTE not really perftested, more like for fun
if sys.platform == "darwin":

    def advise_seqread(fd: int) -> None:
        # after https://github.com/python/cpython/issues/113092 merged, use that instead
        F_RDADVISE = 44
        # taken from https://github.com/phracker/MacOSX-SDKs/blob/master/MacOSX10.8.sdk/System/Library/Frameworks/Kernel.framework/Versions/A/Headers/sys/fcntl.h#L235
        try:
            fcntl.fcntl(fd, F_RDADVISE, 1)
        except OSError:
            pass
else:

    def advise_seqread(fd: int) -> None:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        except OSError:
            pass


if sys.platform == "darwin":

    def get_fdcount() -> int:
        try:
            # -p targets only this process ID
            # -F f tells lsof to output file descriptor lines prefixed with 'f'
            cmd = ["lsof", "-p", str(os.getpid()), "-F", "f"]
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode()

            # Strip the 'f' prefix to examine the raw FD value
            # If it's purely digits (like '3' or '12'), it is a real numerical FD
            # This safely ignores 'cwd', 'txt', 'rtd', and shared memory 'mem' tags
            fd_count = sum(1 for line in out.splitlines() if line.startswith("f") and line[1:].isdigit())
            return fd_count
        except Exception:
            return -1
else:

    def get_fdcount() -> int:
        try:
            # -1 because the listdir call itself opens an fd
            return len(os.listdir("/proc/self/fd")) - 1
        except FileNotFoundError:
            return -1
