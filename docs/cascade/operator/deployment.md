# Deployment

This document covers what is common to all Cascade deployments: process placement, infrastructure requirements and installation.
Deployment-specific details are in:

* [deploymentSinglehost.md](./deploymentSinglehost.md): gateway, controller and executors on one host. Not scalable, but the quickest way to a working installation.
* [deploymentSlurm.md](./deploymentSlurm.md): gateway on a Slurm submit host, each job running as a Slurm job step over several nodes.

Kubernetes is planned but not supported today; see `../developer/changeSpecs/kubernetes_deployment.md` for the design notes.

## What runs where

The only long-lived process is the **gateway**, started by the Operator.
Everything else is started per job by the gateway, as decided by the `infra_spec` of each submitted job:

| `infra_spec` | Where the controller and executors run | Launch mechanism |
| --- | --- | --- |
| `LocalProcesses` | as subprocesses on the gateway host | `python -m cascade.main local` |
| `SlurmCluster` | one Slurm node for the controller, one node per executor | `srun` of the staged launcher scripts |
| `SlurmCluster` with `troika` | single remote host, all in one process tree | `troika submit` of a generated script |
| `SshCluster` | controller on one given host, one executor per given host | `ssh` from the gateway host |

Note the `infra_spec` is chosen by the *submitting client*, not by the gateway configuration.
The gateway does not restrict it, eg a client can submit a `LocalProcesses` job to a gateway intended for Slurm, which then runs on the gateway host.

Each executor then starts on its host a shared memory server, a data server, and `workers_per_host` worker processes, each in its own temporary venv.

## Infrastructure requirements

All hosts (gateway, controller, executors):

* Linux. macOS works for development, but cannot form a multi-host cluster.
* Python 3.11 or newer.
* [`uv`](https://docs.astral.sh/uv/) on `PATH`. Executors create every worker venv with `uv venv` and install packages with `uv pip install`; remote launchers use `uv run --with`.
* Access to a Python package index (or a uv cache / local wheelhouse), see Installation below.

Executor hosts additionally:

* `/dev/shm` mounted as tmpfs and sized for the datasets of a job. Its available size is read via `findmnt` (from `util-linux`) and is an upper bound for the shared memory capacity, see [configuration.md](./configuration.md#shared-memory). Note that Docker defaults `/dev/shm` to 64MB.
* Local disk space for worker venvs and for datasets paged out of shared memory, both under the temp directory by default.
* An exec-mounted location for worker venvs. If `/tmp` is mounted `noexec`, set `CASCADE_VENV_ROOT`.
* For GPUs: `nvidia-smi` on `PATH`. Without it, the host is considered to have no GPU.

Network:

* Clients must reach the gateway's `--url` port.
* Hostnames as returned by `hostname` must be resolvable among all hosts of a job, and between the job hosts and the gateway host. Addresses are exchanged by hostname, not by IP.
* The controller reports to the gateway on a *random* port bound on all interfaces of the gateway host, and receives acknowledgements on a random port of its own host. Allow these in both directions.
* Within a job, the controller and executors talk on fixed and allocated TCP ports, see [configuration.md](./configuration.md#ports). In practice, allow unrestricted TCP among the hosts of an allocation.
* Workers and their executor communicate over IPC sockets under `/tmp`, ie never over the network.

Security:

* No endpoint is authenticated, and messages between Cascade processes are deserialized with `pickle`. Deploy on a trusted network only, and bind the gateway to an interface that only trusted clients can reach.
* The `SshCluster` launcher disables SSH host key checking.

## Installation

Cascade ships as part of the `earthkit-workflows` package (`pip install earthkit-workflows`, or `uv pip install earthkit-workflows`).
It is installed on the gateway host by the Operator, and the rest follows from how the gateway itself was installed:

* **Gateway installed from a package index**: remote launchers run `uv run --with earthkit-workflows==<gateway version>`, and every worker venv installs the same pin. Every host running the controller or an executor thus needs to reach the index, or have the version in its uv cache.
* **Gateway installed from a local wheel or an editable checkout**: with `--shared_path`, the gateway builds the wheel (editable case) and stages it under `<shared_path>/cascade-slurm/wheels/` at startup; without it, the `SshCluster` launcher copies the wheel to `/tmp` of each node for each job. The wheel's dependencies are still resolved from the index.

Worker venvs are created at executor start, one per worker, and each installs `earthkit-workflows` plus whatever packages the job's tasks declare.
The overhead is small only when the uv cache is warm and on the same filesystem as the venvs (so that uv can hardlink); consider pointing `UV_CACHE_DIR` and `CASCADE_VENV_ROOT` to the same local filesystem.
Standard uv environment variables (eg `UV_CACHE_DIR`, `UV_INDEX_URL`, `UV_OFFLINE`), when present in the environment of the executor processes, thus apply to these installs.
Jobs may additionally declare `custom_pip_indices`: absolute paths are passed as `--find-links`, anything else as `--extra-index-url`.

## Starting and stopping the gateway

```bash
python -m cascade.gateway --url tcp://0.0.0.0:15355 [--shared_path /shared] [--loggingConfigSer ...]
```

All gateway parameters are listed in [configuration.md](./configuration.md#gateway).
The gateway runs in the foreground and keeps all state (queue, progress, job results) in memory; a restart loses it.

It stops on a `ShutdownRequest` (with `only_these` unset) or on `SIGTERM`.
In both cases it first terminates all jobs: it signals the locally spawned processes, waits up to 10 seconds, then kills what remains.
For `LocalProcesses` this kills the whole job process tree, and for `SlurmCluster` `srun` forwards the signal to the job steps.
For `SshCluster` and troika, only the local `ssh`/`troika` client is terminated, and the remote processes may keep running.

## Other launchers

`SshCluster` is exercised by the integration tests (`integration_tests/deployments/plain_cluster`), but is not further documented here.
It requires passwordless SSH from the gateway host to all listed hosts (`ssh_key_path` and `ssh_config_path` of the `infra_spec` are passed to `ssh -i` and `ssh -F`), `python3` on the controller host (used to query its hostname), and `uv` everywhere.
The job's `envvars` are exported in the remote shell.

The troika launcher requires the gateway to be started with `--troika_config`, a venv with `earthkit-workflows` already present on the remote host, and the remote host being able to resolve the gateway hostname.
*TODO*: the troika path does not propagate the logging configuration, and is not covered by the integration tests. Confirm whether it is still supported.
