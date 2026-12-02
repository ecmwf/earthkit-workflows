# Cascade Overall Review: Known State

This file lists findings that a review of `src/cascade` against `docs/cascade/development/guideline.md` should *not* report again.
Two categories: known breaches that are already tracked elsewhere, and patterns that look like breaches but are accepted.
The open findings of the latest review are in `overallReviewResult.md`.

## Known breaches, tracked elsewhere

* Duplicated reliability/transport logic between the legacy `cascade.executor.comms` (`Listener`, `ReliableSender`, `callback`, `send_data`, `Syn`/`Ack` in `executor.msg`, the hand-rolled retry in `executor.data_server`) and `cascade.ygg`.
  Tracked by `changeSpecs/ygg_comm_layer`; report only concrete bugs in the legacy code, not the duplication itself.
* Heavyweight multi-process tests living in `tests/cascade` instead of `integration_tests`. Acknowledged in the guideline itself (General, caveat).
* Component modules depending on each other beyond APIs and contract classes (eg `controller` importing `scheduler.assign`, `scheduler.core`, `scheduler.checkpoints`, `executor.checkpoints`). Acknowledged in the guideline itself ("we are far from there at the moment"), as long as the allowed direction (`controller -> executor, scheduler`; `gateway -> controller, executor`) is respected.

## Accepted patterns (non-breaches)

* `import a.b.c as c`, ie an alias equal to the last module path component (eg `import cascade.shm.api as api`, `import cascade.executor.platform as platform`), is equivalent to `from a.b import c` and is not considered aliasing. Renaming aliases (eg `as shm_api`, `as resend_grace_ms`) are still breaches.
* `src/cascade/main.py` is the composition root (process entrypoints) and may depend on any component module.
* `cascade.executor.bridge.Bridge` is a controller sub-component (see `architecture.md`) but lives in `cascade.executor`; this is allowed by the dependency rules and is not a placement breach.
* `cascade.executor.platform` being imported by `controller`, `gateway` and `main` is within the allowed dependency directions.
* `cascade.shm.func` duplicating `assert_never` and error classes of `cascade.low` is intentional, to keep `shm` standalone.
* The in-body `import torch` in `cascade.executor.runner.memory.Memory.flush` is necessitated by runtime (optional dependency, only imported if the task already imported it).
* `assert x is not None` used purely for type narrowing of stdlib `Optional` attributes (eg `SharedMemory.buf`, `Popen.pid`) is tolerated.
* Overriding stdlib methods whose names shadow builtins (eg `JSONFormatter.format`) is not a "builtin as variable name" breach.
* Mutable, non-frozen dataclasses that hold process-local runtime state and never cross a process boundary are not contracts and need not be frozen: `controller.core.State`, `low.execution_context.JobExecutionContext`, `scheduler.core.{ComponentCore, Preschedule, GangPreparation, ComponentSchedule, Schedule, Assignment}`, `gateway.router.Job`, `executor.executor.WorkerHandle`, `executor.comms._InFlightRecord`, `ygg.reliability.InflightMessage`, `shm.dataset.Dataset`, `shm.algorithms.Entity`, `low.builders.JobBuilder`, `executor.runner.setup.{Popen,Mp}WorkerProcessHandle`.
* Stateful service classes (`YggNode`, `Executor`, `DataServer`, `Bridge`, `JobRouter`, `Manager`, `PackagesEnv`, `Memory`, `Reporter`) are not contracts; the "plain, stateless, frozen" rule does not apply to them.
