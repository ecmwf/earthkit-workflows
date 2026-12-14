# Singlehost deployment

Gateway, controller and executors all run on one host.
This does not scale beyond one machine, but needs no cluster infrastructure and is the recommended first contact with Cascade.
Read [deployment.md](./deployment.md) first for the general requirements.

## Install and start

```bash
uv venv cascade-venv && source cascade-venv/bin/activate
uv pip install earthkit-workflows
python -m cascade.gateway --url tcp://localhost:15355
```

The gateway launches each `LocalProcesses` job as `python -m cascade.main local ...`, resolving `python` via `PATH`.
Hence start the gateway with its venv activated (or via `uv run`), so that the job processes use the same installation.
The gateway environment, extended by the job's `envvars`, is inherited by all job processes.

With `--report_transport ipc`, the controllers report to the gateway via a unix socket under `/tmp` instead of TCP.
This only works for `LocalProcesses` jobs.

## Smoke test

Run the following against the gateway started above.
It submits a single-task job, polls its progress, retrieves the result and prints `42`.

```python
import time

import cascade.gateway.api as api
import cascade.gateway.client as client
from cascade.low.builders import JobBuilder, TaskBuilder
from cascade.low.core import DatasetId, JobInstanceRich, TaskId


def hello() -> int:
    return 42


url = "tcp://localhost:15355"
job = JobInstanceRich(
    jobInstance=JobBuilder().with_node("hello", TaskBuilder.from_callable(hello)).with_output("hello").build().get_or_raise(),
    checkpointSpec=None,
)
spec = api.JobSpec(job_instance=job, envvars={}, infra_spec=api.LocalProcesses(workers_per_host=2, hosts=1))
job_id = client.request_response(api.SubmitJobRequest(job=spec), url).job_id

while not (progress := client.request_response(api.JobProgressRequest(job_ids=[job_id]), url).progresses[job_id]).completed:
    time.sleep(1)
print(progress)

result = client.request_response(api.ResultRetrievalRequest(job_id=job_id, dataset_id=DatasetId(TaskId("hello"), "0")), url)
print(api.decoded_result(result, job.jobInstance))
```

Stop the gateway with `client.request_response(api.ShutdownRequest(), url)`, or with `SIGTERM`.

## Sizing

* `workers_per_host` is the number of worker processes, each registered with the scheduler as one CPU. Size it to the number of cores you want Cascade to use.
* `hosts` greater than 1 starts several executors on the same machine. This is useful for exercising cross-host data transfers, but brings no extra capacity. Note that in this mode each executor's shared memory server assumes the full `/dev/shm` capacity.
* GPUs, if detected, are distributed one per worker across all executors on the machine, see [configuration.md](./configuration.md#gpus).

## Without the gateway

A job serialized to JSON (`JobInstanceRich.model_dump_json()`) can be run directly, without a gateway:

```bash
python -m cascade.main local --instance job.json --workers_per_host 4 --hosts 1 [--port_base 12345] [--loggingConfigSer ...]
```

No results are retrievable this way, the run just finishes or fails.
The singlehost integration tests (`just integration job_numpyTrivial local`) use the equivalent Python function `cascade.main.run_locally`.
