# Telemetry

Today, telemetry consists of logs only: performance events are emitted as log lines too (see [troubleshooting.md](./troubleshooting.md#tracing-events)).
OpenTelemetry support for logs and metrics is planned, but not available yet.

## Logging

Logging is configured by one `LoggingConfig` (`deployment/logging`) that the gateway receives as a cli param and propagates to every job and all its processes.
File logging is controlled by two path templates, each a path prefix to which `.logs.txt` (and for workers also `.stdout.txt`, `.stderr.txt`) is appended:

- `gateway_path_template`: the gateway's own log; the only key is `{createdAt}` (gateway start, UTC `YYYYmmddTHHMMSSZ`).
- `job_path_template`: every process of every job; keys are `{jobId}`, `{createdAt}` (enqueue time of the job at the gateway), `{host}` and `{role}`, the latter two mandatory. The controller runs with host `controller`, executors and their subprocesses with `host_<i>`, where `i` starts at 0 for `LocalProcesses` and at 1 for the distributed launchers; roles are `controller`, `executor`, `shm`, `dsr` (data server), `worker_w<n>`. Eg `controller.controller`, `host_0.executor`, `host_0.worker_w1`.

If a template is `None`, the respective processes log to stderr, and worker stdout/stderr is inherited from the executor.
Templates are resolved by each process when it sets up logging, from the context accumulated during propagation (`jobId`, `createdAt`, `host`).
A template referencing a key that is not set in the context is an error (`LoggingContextMissing`), eg `{jobId}` when running `cascade.main local` standalone.
Parent directories are created by the process itself as needed, so eg a directory per job is possible: `/logs/job-{createdAt}-{jobId}/{host}.{role}`.
For multi-host deployments, the paths are resolved on each host, so point the job template into a shared filesystem.

Further fields:

- `formatter`: `line` (default, `{asctime}:{levelname}:{name}:{process}:{message}`) or `json`. *TODO*: `json` currently fails at logging setup, see `../developer/vent.md`.
- `disable`: no log output at all.
- `ignore`: Cascade does not configure logging, leaving whatever the process has.

Log levels are fixed in `cascade.deployment.logging.defaults`: `DEBUG` for most `cascade` subpackages, so expect a high log volume.

The cli param is the base64 of the config's json. To produce it:

```bash
python -c 'from cascade.deployment.logging import LoggingConfig; print(LoggingConfig(gateway_path_template="/logs/gateway-{createdAt}", job_path_template="/logs/job-{createdAt}-{jobId}/{host}.{role}").ser_cliparam())'
```

and pass the output as `--loggingConfigSer` to `python -m cascade.gateway`.
