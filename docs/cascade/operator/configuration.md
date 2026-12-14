# Configuration

Cascade has a small configurable surface: the gateway CLI, a few fields of the job submission, and environment variables.
This document lists them, together with implicit behaviour (ports, temporary files, fixed timeouts) that is not configurable today but matters when provisioning.
Values quoted here are the current defaults in code and may change.

## Gateway

`python -m cascade.gateway` takes the following parameters (underscores and dashes are interchangeable):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--url` | required | ZMQ endpoint the client API binds to, eg `tcp://0.0.0.0:15355`. |
| `--loggingConfigSer` | none | Logging configuration for the gateway and all jobs, see [telemetry.md](./telemetry.md). Without it, everything logs to stderr. |
| `--shared_path` | none | Shared filesystem root. Required for `SlurmCluster` jobs; for `SshCluster` it replaces per-node wheel copying. See [deploymentSlurm.md](./deploymentSlurm.md). |
| `--max_concurrent_jobs` | unlimited | Jobs running at once; further jobs wait in the queue. Notably for `LocalProcesses`, all running jobs share the gateway host. |
| `--max_queue_length` | 50 | Submissions beyond this are rejected with `queue full`. |
| `--max_jobs_history` | 20 | Completed jobs kept, including their results, before the oldest are evicted. |
| `--report_transport` | `tcp` | How controllers report to the gateway: `tcp` (random port on all interfaces), or `ipc` (unix socket in `/tmp`, local jobs only). |
| `--troika_config` | none | Troika config file, required for `SlurmCluster` jobs with a `troika` spec. |

Job results are held in gateway memory until the client deletes them (`ResultDeletionRequest`) or the job is evicted.
Size `--max_jobs_history` with the job output volume and gateway RAM in mind.

## Job submission

These are set by the submitting client per job, but often owned by whoever operates the client side:

* `infra_spec`: the launcher and the size, see [deployment.md](./deployment.md#what-runs-where). `workers_per_host` is the number of worker processes per executor, each registered with the scheduler as 1 CPU (and 1 GPU, if available). `hosts` is the number of executors.
* `envvars`: exported to the job processes. For `SshCluster` and troika, the gateway environment does not propagate, so this (or the remote login environment) is the way to set variables on the remote hosts.
* `custom_pip_indices` (of the job instance): extra package sources for worker venvs. Absolute paths become `--find-links`, anything else `--extra-index-url`.
* `checkpointSpec` (of the job instance): only the `fs` storage type exists, ie a directory which needs to be reachable at the same path from the executors and the controller.

## Environment variables

Variables meant to be set by the Operator, either in the gateway environment (inherited by `LocalProcesses` and `SlurmCluster` jobs) or via the job `envvars`:

| Variable | Read by | Effect |
| --- | --- | --- |
| `CASCADE_VENV_ROOT` | executor | Directory for the worker venvs. Defaults to the temp directory. Set it when `/tmp` is mounted `noexec` (symptom: `failed to map segment from shared object` on import of binary packages). |
| `TMPDIR` | all | Python's temp directory: worker venvs (unless `CASCADE_VENV_ROOT`), shared memory page-out, isolator dumps, gateway wheel builds. Does *not* move the hardcoded `/tmp` paths listed below. |
| `CASCADE_NEW_WORKER_METHOD` | executor | `multiprocessing` (default on Linux and macOS; on Linux the worker is forked from the executor) or `popen` (a fresh interpreter of the worker venv). |
| `CASCADE_ISOLATOR_OUTPUT` | worker | Path prefix of directories into which tasks flagged `isolate` dump a reproducer. Defaults to `cascade_isolator_` in the temp directory. These are never cleaned up. |
| `CUDA_VISIBLE_DEVICES` | executor | Restricts which GPUs the executor hands out to its workers. Set to the empty string to disable GPUs on a host. |
| `UV_*` | executor (via `uv`) | Standard uv settings (cache, index, offline mode) apply to worker venv creation and package installs. |

Variables set by Cascade itself, listed so that they are recognized when seen in a process environment:

| Variable | Meaning |
| --- | --- |
| `CASCADE_SHM_SOCKET` | Address of the host's shared memory server, set by the executor for its children. Do not set. |
| `CASCADE_WORKER_SETUP` | Per-worker identity, set by the executor. Do not set. |
| `CASCADE_GANG_WORLD_SIZE`, `CASCADE_GANG_RANK`, `CASCADE_GANG_COORDINATOR` | Set for tasks of a gang (eg distributed training), for the task code to bootstrap its own communication. |
| `CUDA_VISIBLE_DEVICES` | Set per worker to the GPU assigned to it. |

## Logging and telemetry

Logging is configured once on the gateway and propagated to every process of every job, see [telemetry.md](./telemetry.md) for the format of the configuration and the file layout.
Metrics are not exported as such; performance events are emitted as structured lines into the logs, see [troubleshooting.md](./troubleshooting.md#tracing-events).
OpenTelemetry support for both logs and metrics is planned, but not available yet.

## Shared memory

Every executor runs a shared memory server holding all datasets of its host in `/dev/shm`.

* Capacity is `shm_vol_gb` if given, otherwise the available size of `/dev/shm`; in either case capped by the available size of `/dev/shm` as reported by `findmnt`. If `findmnt` is missing, the cap is assumed to be 128GiB.
* `shm_vol_gb` defaults to 64 for distributed executors (`SlurmCluster`, `SshCluster`), and is unset for `LocalProcesses`. It is a parameter of `cascade.main dist`, but none of the launchers sets it, so it is effectively fixed today.
* When full, datasets not currently being read are paged out to disk under the temp directory (preferring those already consumed), and paged back in on demand. A single dataset larger than the capacity fails the task with `capacity exceeded`.
* The capacity only accounts for Cascade datasets. Worker process memory comes on top, and `/dev/shm` usage counts against host RAM (and cgroup limits, where applicable).

## GPUs

Each executor detects GPUs via `nvidia-smi -L`, counting MIG partitions as separate devices.
The first workers on a host each get one GPU, via `CUDA_VISIBLE_DEVICES`; workers beyond the number of GPUs get none and only run CPU tasks.
On unified memory systems (`nvidia-smi` reporting the GPU memory as `N/A` or `Not Supported`, or macOS), all workers share the GPU.
A job with a GPU task fails immediately if none of its workers has a GPU.

## Ports

| Port | Bound by | Notes |
| --- | --- | --- |
| `--url` | gateway | Client API. |
| random | gateway, on all interfaces | Controller reports. Advertised to controllers as `tcp://<gateway hostname>:<port>`. |
| random | controller host | Acknowledgements from the gateway to the controller's reporter. |
| per-job base, from 12345 upwards | controller (all launchers); executors (`LocalProcesses`) | The gateway hands out non-overlapping ranges from a counter starting at 12345, which is never reset or wrapped while the gateway runs. Keep the gateway `--url` port out of this range. |
| 12345, 12346 | each executor in `SlurmCluster` / `SshCluster` | Fixed: control and data port. |
| 12355 upwards | gang tasks | Coordinator port for a gang (incremented per gang within a job), on the host of its first member, bound by the task code. |

Workers talk to their executor via IPC sockets, and the shared memory server via a unix socket, both under `/tmp`.

## Temporary files

| Path | Created by | Cleaned up |
| --- | --- | --- |
| `/tmp/<job_id>.json` | gateway, `LocalProcesses` job definition | no |
| `/tmp/cascade_<job_id>.json`, `/tmp/<wheel>` on each node | gateway, `SshCluster` | no |
| `/tmp/cascJob.<job_id>.json`, `/tmp/troikascade.<job_id>.sh` | gateway, troika | no |
| `<shared_path>/cascade-slurm/jobs/<job_id>/` | gateway, `SlurmCluster` | no |
| `/tmp/cascShmSock-<uuid>` | shared memory server socket | no |
| `/tmp/<host>.<worker>.<attempt>.socket`, eg `/tmp/h1.w0.0.socket` | worker IPC sockets | *TODO*: verify, likely by zmq on clean exit only |
| `cascade_worker_venv_*` under `CASCADE_VENV_ROOT` or the temp directory | executor | at executor termination |
| temp directory, `tmp*` | shared memory page-out | at shared memory server exit |
| `/dev/shm/sCasc<host id>*` | datasets | on purge and at shared memory server exit |

Anything marked "at exit" leaks if the process is killed with `SIGKILL`, eg by an OOM killer or a Slurm time limit.
Periodic cleanup of the `/tmp` entries older than any possible job is safe; cleanup of `/dev/shm` is safe only when no Cascade job runs on the host.

## Fixed timeouts

Not configurable, but useful when interpreting logs and job durations:

| What | Value |
| --- | --- |
| Gateway: grace for job processes on termination, then killed | 10 s |
| Controller: waiting for all executors to register, then the job fails | 3 min |
| Controller: waiting for executors to confirm shutdown | 3 min |
| Executor: heartbeat (a re-sent registration) period | 2 s |
| Executor: grace for workers on shutdown, then killed | 5 s |
| Worker: waiting for shared memory space or a dataset (`allocate`/`get`) | 60 s |
| Controller: waiting for the gateway to acknowledge the final report | 3.1 s |
| Client (`cascade.gateway.client.request_response`) default timeout | 1 s |
