### Logging

Logging is configured by one `LoggingConfig` (`deployment/logging`) that the gateway receives as a cli param and propagates to every job and all its processes.
File logging is controlled by two path templates, each a path prefix to which `.logs.txt` (and for workers also `.stdout.txt`, `.stderr.txt`) is appended:

- `gateway_path_template`: the gateway's own log; the only key is `{createdAt}` (gateway start, UTC `YYYYmmddTHHMMSSZ`).
- `job_path_template`: every process of every job; keys are `{jobId}`, `{createdAt}` (enqueue time of the job at the gateway), `{host}` and `{role}`, the latter two mandatory. The controller runs with host `controller`, executors and their subprocesses with `host_<i>`; roles are `controller`, `executor`, `shm`, `dsr`, `worker_<w>`. Eg `controller.controller`, `host_0.executor`, `host_0.worker_1`.

If a template is `None`, the respective processes log to stdout.
Templates are resolved by each process when it sets up logging, from the context accumulated during propagation (`jobId`, `createdAt`, `host`).
A template referencing a key that is not set in the context is an error (`LoggingContextMissing`), eg `{jobId}` when running `cascade.main local` standalone.
Parent directories are created by the process itself as needed, so eg a directory per job is possible: `/logs/job-{createdAt}-{jobId}/{host}.{role}`.


