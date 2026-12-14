# Troubleshooting

Where to look, what the signals mean, and a few common failure cases.
For where logs are written, see [telemetry.md](./telemetry.md); for the knobs referenced below, see [configuration.md](./configuration.md).

## Sources of information

* **Gateway API**: `JobProgressRequest` returns per job `started`, `completed`, `pct` (completed tasks, as a percentage string such as `"23.68"`) and `failure`, plus the overall `queue_length`. With `detailed_report=True`, also the ids of completed and planned tasks. An empty `job_ids` list returns all jobs known to the gateway.
* **Logs**: one stream per process, see the roles in [telemetry.md](./telemetry.md). Start with the controller log, then the executor log of the affected host, then the worker logs (and their `.stdout.txt`/`.stderr.txt`, where the task code's own output and native crashes end up).
* **Launcher output**: for Slurm, the `slurm-*.out`/`.err` files in the job directory; for all launchers, the gateway's stderr, which receives the output of `srun`, `ssh` and `troika` themselves.
* **Host**: `dmesg` for OOM kills, `df /dev/shm` and `ls /dev/shm` for shared memory, and leftover processes (`python -m cascade.main ...`, `cascade.executor.runner.entrypoint`).

### Failure messages

A failed job has `failure` set to the representation of a Cascade error, eg `CascadeUserError('host=h1; worker=h1.w0; ...; <description>', parent=...)`.
The leading key-value pairs are context (host, worker, task), and the class gives the first triage:

* `CascadeUserError`: the job itself (task code, package requirements, resource demands). Hand over to the job author, unless resources are the culprit, see below.
* `CascadeInfrastructureError`: hosts, network, shared memory, processes dying. The Operator's domain; a re-run may succeed.
* `CascadeInternalError`: a Cascade bug, hand over to Developers. Some infrastructure problems are currently misreported as internal, eg a missing `uv` binary or a failing `uv venv`, so read the description first.

### Tracing events

Performance events are logged at debug level by the loggers `cascade.low.tracing.marker` and `cascade.low.tracing.tracer`, with the message starting with `#`:

* marker: `#<labels>;action=<event>;at=<epoch ns>`, where labels are eg `host`, `worker`, `task`. Events are the task lifecycle (`task_planned`, `task_enqueued`, `task_started`, `task_loaded`, `task_computed`, `task_published`, `task_completed`), the dataset transfer lifecycle (`transmit_planned` ... `transmit_completed`), and the controller loop phases (`ctrl_assign`, `ctrl_plan`, `ctrl_flush`, `ctrl_wait`, `ctrl_shutdown`).
* tracer: `#<metric>=<ns>`, durations such as `wrk_compute`, `wrk_ser`, `ctrl_wait`.

Timestamps come from each host's clock. No parsing tool is shipped. *TODO*: link one once available.

### Log lines worth watching

| Message (substring) | Process | Meaning |
| --- | --- | --- |
| `dataset started with actual capacity` | shm | Effective shared memory capacity in bytes. Check it is what you provisioned. |
| `configured with more capacity than available, trimming` | shm | `/dev/shm` is smaller than the configured capacity. |
| `half a sec nap` | any | A socket bind failed, typically port in use. After three attempts the process continues *unbound*, see the registration case below. |
| `failed to heartbeat for` | controller | An executor has been silent; persistent repetition indicates a dead or unreachable host. |
| `received failure ... proceeding with a shutdown` | controller | The job is failing; the message contains the original error. |
| `not all hosts exited during grace period` | controller | Some executors did not confirm shutdown; check those hosts for leftovers. |
| `failed to report to controller! This will stall the whole job` | executor | The executor failed during startup and could not tell the controller. |
| `had remaining processes in group` | gateway | Leftover processes of a finished local job were killed. Harmless if occasional. |

## Common cases

**Job stays enqueued** (`started=False`).
The gateway is at `--max_concurrent_jobs`. Check whether the running jobs progress; if one is stuck, terminate it with `ShutdownRequest(only_these=[job_id])`.

**Job stays started at 0.00 and never progresses or fails.**
No report from the controller reaches the gateway.
Either the launch failed before any Cascade process started (eg `srun` rejected the request, `ssh` failed; see the gateway's stderr and the Slurm `.err` files), or the controller cannot reach the gateway (the compute nodes cannot resolve the gateway's hostname, or a firewall blocks its random report port; see the controller log).
The gateway does not detect this on its own, so terminate the job explicitly.

**Job fails with `failed to receive registration in due time`** (after 3 minutes).
Some executor never registered with the controller.
Either it did not start at all (check the launcher output and the Slurm `.err` file of that host), it cannot reach the controller (hostname resolution, firewall), or the controller could not bind its own port (`half a sec nap` in the controller log, eg due to leftover processes of a previous job).
Executors that start but fail during their setup report the actual error instead, which then becomes the job failure.

**Job fails with `process on <worker> failed to terminate correctly: <pid> -> <exit code>`.**
A worker process died. A negative exit code is the killing signal, `-9` often being the OOM killer: check `dmesg`, then lower `workers_per_host` or provision more memory, keeping in mind `/dev/shm` content counts against RAM.
If the message context contains `shm=server ... down`, the shared memory server died first and the worker failure is a consequence.
Otherwise, the worker logs show the cause, often user code (eg a segfault in a native library).

**Job fails with `shm failure during ...`, caused by `capacity exceeded` or `shm server request timed out`.**
Shared memory is too small for the job's datasets, or page-out cannot keep up.
Check the capacity log line above, enlarge `/dev/shm` (notably in containers), and make sure the temp directory has space for page-out.

**Worker venv or package installation fails** (`command failed with ...` from `uv`, or a missing `uv` binary).
Check that the package index is reachable from the executor hosts (or the uv cache is populated), and that the venv root is not `noexec` (`failed to map segment from shared object` when importing binary packages; set `CASCADE_VENV_ROOT`).
Conflicting or non-existent package requirements are an issue of the job, not of the deployment.

**Job fails with `environment contains no gpu yet job demands one`.**
No executor detected a GPU: check `nvidia-smi -L` on the executor hosts and that `CUDA_VISIBLE_DEVICES` is not set to the empty string in their environment.

**Disk or `/dev/shm` filling up over time.**
Leftovers of killed jobs, see the cleanup notes in [configuration.md](./configuration.md#temporary-files).
