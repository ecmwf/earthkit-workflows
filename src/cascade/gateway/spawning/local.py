# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Spawning for LocalProcesses infra spec."""

import datetime as dt
import logging
import os
import subprocess

from cascade.controller.report import JobId
from cascade.deployment.logging import LoggingConfig, LoggingKey, created_at_token
from cascade.gateway.api import JobSpec, LocalProcesses
from cascade.gateway.spawning.common import SpawnedJob, allocate_port_range
from cascade.low.serde import json_dumps

logger = logging.getLogger(__name__)


def spawn_local(
    job_spec: JobSpec,
    addr: str,
    job_id: JobId,
    loggingConfig: LoggingConfig,
    enqueued_at: dt.datetime,
    infra: LocalProcesses,
) -> SpawnedJob:
    base = ["python", "-m", "cascade.main", "local"]

    # TODO remove the json at job collection time or earlier
    with open(f"/tmp/{job_id}.json", "wb") as f:
        f.write(json_dumps(job_spec.job_instance.model_dump()))
    base += ["--instance", f"/tmp/{job_id}.json"]

    infra_args = ["--workers_per_host", f"{infra.workers_per_host}", "--hosts", f"{infra.hosts}"]
    report = ["--report_address", f"{addr},{job_id}"]
    logs = [
        "--loggingConfigSer",
        loggingConfig.withContext({LoggingKey.jobId: job_id, LoggingKey.createdAt: created_at_token(enqueued_at)}).ser_cliparam(),
    ]
    port_base = allocate_port_range(1 + infra.hosts * infra.workers_per_host * 10)
    # NOTE new session => own process group, so that we can kill the whole tree (executors, workers, ...)
    # in case the controller fails to shut them down
    proc = subprocess.Popen(
        base + infra_args + report + ["--port_base", str(port_base)] + logs,
        env={**os.environ, **job_spec.envvars},
        close_fds=True,
        start_new_session=True,
    )
    return SpawnedJob(procs=[proc], pgid=proc.pid)
