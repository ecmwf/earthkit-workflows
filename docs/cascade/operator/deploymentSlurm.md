# Slurm deployment

The gateway runs on a Slurm submit host, and launches every `SlurmCluster` job as one `srun` over `hosts + 1` nodes: the first node runs the controller, each other node runs one executor.
Read [deployment.md](./deployment.md) first for the general requirements.
The integration tests contain a minimal, containerized example of this setup in `integration_tests/deployments/slurm_cluster`, with a gateway container, a Slurm controller and two Slurm worker nodes.

## Infrastructure

* **Gateway host** is a Slurm client: `srun` on `PATH`, the cluster's `slurm.conf` and munge key in place (in the integration test, it runs the same image as the Slurm nodes, just without `slurmd`).
* **Compute nodes** need `bash`, `scontrol` and `uv` on `PATH`.
* **Shared filesystem** mounted at the *same path* on the gateway host and on all compute nodes, passed to the gateway as `--shared_path`. The gateway refuses Slurm jobs without it.
* **Network** as described in [deployment.md](./deployment.md#infrastructure-requirements). Notably, the compute nodes must resolve the gateway host's `hostname`, and reach random ports on it.
* **Node exclusivity**: executors in this mode always bind the fixed ports `12345` and `12346`. Two Cascade jobs whose executors land on the same node collide, so configure the partition to not share nodes between jobs (eg `OverSubscribe=EXCLUSIVE`).

## Starting the gateway

```bash
python -m cascade.gateway --url tcp://0.0.0.0:15355 --shared_path /shared [--loggingConfigSer ...]
```

At startup, the gateway stages the launcher scripts, and possibly the `earthkit-workflows` wheel (see [deployment.md](./deployment.md#installation)), under `<shared_path>/cascade-slurm/`.
The integration test starts it via `uv run --with <wheel> python -m cascade.gateway ...` over SSH, see `integration_tests/harness.py`.

## What happens per job

For each job the gateway creates `<shared_path>/cascade-slurm/jobs/<job_id>/`, containing:

* `instance.json`: the job definition,
* `config.sh`: exported variables for the launcher, including the job's `envvars`,
* `slurm-<slurm job id>-<task id>.out` / `.err`: stdout and stderr of each Slurm task. Task 0 is the controller.

These directories are not cleaned up by Cascade.

The gateway then runs `<shared_path>/cascade-slurm/scripts/launch_slurm.sh`, which `exec`s into

```bash
srun -J cascade-devel-01 --nodes=$((EXECUTOR_HOSTS+1)) --ntasks-per-node=1 --qos=np --kill-on-bad-exit=1 ...
```

and each task runs `slurm_entrypoint.sh`, which in turn runs `uv run --with <earthkit-workflows spec> python -m cascade.main dist --idx $SLURM_PROCID ...`.
Consequences:

* `srun` is a child process of the gateway for the whole job duration. It is not an `sbatch` submission, and a gateway shutdown terminates the job.
* The job name and `--qos=np` are hardcoded. *TODO*: these need to become configurable; until then the cluster must accept the `np` QOS.
* No partition, account or time limit is passed. They come from the Slurm defaults, or from the `srun` input environment variables (eg `SLURM_PARTITION`, `SLURM_ACCOUNT`, `SLURM_TIMELIMIT`) of the gateway process. *TODO*: verify that these reach `srun`, they should as the launcher inherits the gateway environment.
* `srun` propagates the gateway environment to the compute nodes (Slurm's default `--export=ALL`), so envvars such as `CASCADE_VENV_ROOT` or `UV_CACHE_DIR` can be set on the gateway.
* `uv run` on the compute nodes runs in the `srun` working directory, ie the gateway's working directory. Start the gateway in a directory without a `pyproject.toml`, otherwise `uv run` may pick up that project.
* The controller occupies a whole node, while running no tasks itself.
* The entrypoint runs with `set -x` and a debug dump, so the `.err` files contain the full launch commands.
* The `SHM_VOL_GB` variable in `config.sh` has no effect, executors use their default shared memory limit of 64GB (capped by `/dev/shm`). See [configuration.md](./configuration.md#shared-memory).

## Logs

With a `job_path_template` set in the logging config, each process writes its own log file at the resolved path, as seen by *its* node, so the template should point into a shared filesystem.
Without it, all logs go to the Slurm task's `.out`/`.err` files above.
The gateway's own log is configured independently via `gateway_path_template`.
See [telemetry.md](./telemetry.md).
