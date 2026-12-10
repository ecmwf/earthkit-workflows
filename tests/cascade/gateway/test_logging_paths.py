# (C) Copyright 2026- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Gateway runs a small local job with file logging configured via path templates"""

import time
from multiprocessing import Process
from pathlib import Path

import pytest

import cascade.gateway.api as api
import cascade.gateway.client as client
from cascade.deployment.logging import LoggingConfig
from cascade.gateway.api import LocalProcesses
from cascade.gateway.server import serve
from cascade.ygg.transport import ensure_clean_zmq_state
from tests.cascade.gateway.test_run import get_job_succ, tries_limit

url = "tcp://localhost:12356"


def _run_one_job(logging_config: LoggingConfig, workers: int) -> str:
    ensure_clean_zmq_state()
    gw = Process(
        target=serve,
        args=(url,),
        kwargs={"loggingConfigSer": logging_config.ser_cliparam(), "report_transport": "ipc"},
    )
    gw.start()
    try:
        ji = get_job_succ()
        js = api.JobSpec(envvars={}, job_instance=ji, infra_spec=LocalProcesses(workers_per_host=workers, hosts=1))
        res = client.request_response(api.SubmitJobRequest(job=js), url)
        assert isinstance(res, api.SubmitJobResponse)
        assert res.error is None and res.job_id is not None
        job_id = res.job_id
        for _ in range(tries_limit):
            prog = client.request_response(api.JobProgressRequest(job_ids=[job_id]), url)
            assert isinstance(prog, api.JobProgressResponse)
            p = prog.progresses[job_id]
            assert p is not None and p.failure is None
            if p.pct == "100.00" and ji.jobInstance.ext_outputs[0] in prog.datasets[job_id]:
                break
            time.sleep(2)
        else:
            raise AssertionError("job did not complete")
        shutdown = client.request_response(api.ShutdownRequest(), url, 3000)
        assert hasattr(shutdown, "error") and shutdown.error is None
        gw.join(5)
        assert gw.exitcode == 0
        return job_id
    except BaseException:
        if gw.is_alive():
            gw.kill()
        raise


@pytest.mark.concurrency_filelock("conflictInExecutorHostname")
def test_file_logging_with_templates(tmp_path: Path) -> None:
    cfg = LoggingConfig(
        gateway_path_template=str(tmp_path / "gateway" / "gw-{createdAt}"),
        job_path_template=str(tmp_path / "jobs" / "job-{createdAt}-{jobId}" / "{host}.{role}"),
    )
    job_id = _run_one_job(cfg, workers=2)

    gateway_logs = list((tmp_path / "gateway").glob("gw-*.logs.txt"))
    assert len(gateway_logs) == 1
    assert gateway_logs[0].name.startswith("gw-") and gateway_logs[0].name.endswith("Z.logs.txt")

    job_dirs = list((tmp_path / "jobs").iterdir())
    assert len(job_dirs) == 1
    assert job_dirs[0].name.startswith("job-") and job_dirs[0].name.endswith(f"Z-{job_id}")
    files = {f.name for f in job_dirs[0].iterdir()}
    prefixes = {"controller.controller", "host_0.executor", "host_0.shm", "host_0.dsr"}
    worker_prefixes = {f.split(".logs.txt")[0] for f in files if ".worker_" in f and f.endswith(".logs.txt")}
    assert len(worker_prefixes) == 2
    assert all(w.startswith("host_0.worker_") for w in worker_prefixes)
    expected = {f"{p}.{s}.txt" for p in prefixes | worker_prefixes for s in ("logs", "stdout", "stderr")}
    # NOTE controller, executor, shm and dsr write only the logs file, workers have all three
    required = {f"{p}.logs.txt" for p in prefixes} | {f"{p}.{s}.txt" for p in worker_prefixes for s in ("logs", "stdout", "stderr")}
    assert required <= files
    assert files <= expected


@pytest.mark.concurrency_filelock("conflictInExecutorHostname")
def test_stdout_logging_creates_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _run_one_job(LoggingConfig(), workers=1)
    assert list(tmp_path.iterdir()) == []
