# Cascade Overall Review: Results

Scope: `src/cascade` (excluding `src/earthkit`), reviewed against `docs/cascade/development/guideline.md`.
Items listed in `overallReviewState.md` as known/accepted are not repeated here.

Each section is a self-contained task. It states the guideline element, the offending locations, and hints for fixing.
Priority legend: **P1** soundness/robustness (likely bugs, crashes, hangs), **P2** design/contract breach, **P3** hygiene.
Line numbers refer to the reviewed commit and may drift.

---

## 1. [P2] Standalone module `ygg` depends on `cascade.low`

**Guideline**: High Level Code Organization -- "standalone modules must not depend on any other module".

**Breach**:
- `src/cascade/ygg/api.py:13`, `ygg/registry.py:9`, `ygg/transport.py:15`, `ygg/protocol.py:11` import `cascade.low.exceptions.CascadeInternalError`
- `src/cascade/ygg/reliability.py:12` imports `cascade.low.exceptions.CascadeInfrastructureError`
- `src/cascade/ygg/protocol.py:11`: the import is not even used

**Hints**:
- Mirror what `shm` does: introduce `ygg/func.py` (or `ygg/exceptions.py`) with `YggInternalError` / `YggInfrastructureError`, and have callers (controller, gateway, executor) map them to Cascade errors at the boundary, similarly to `cascade.executor.runner.memory.shm_guard`.
- Remove the unused import in `protocol.py` right away.

---

## 2. [P2] Standalone modules consumed via non-API submodules or private internals

**Guideline**: High Level Code Organization -- "other modules may depend on them only through their `.api` or `.client` submodules".

**Breach**:
- `src/cascade/executor/executor.py:67` imports `cascade.shm.server.entrypoint`
- `src/cascade/executor/runner/memory.py:26` imports `cascade.shm.func` (`ShmInfrastructureError`, `ShmInternalError`)
- `src/cascade/executor/comms.py:19`, `executor/runner/entrypoint.py:38`, `executor/data_server.py:50` import `cascade.ygg.transport` (`get_context`, `ensure_clean_zmq_state`, `get_callback_socket`)
- `src/cascade/controller/report.py:24` imports `cascade.ygg.types.HostEndpoints`
- `src/cascade/gateway/server.py:122` reaches into `ygg._listener._socket_by_lane["control"]` (with a `ty: ignore`), and mutates `ygg.control_address` from the outside (`server.py:108-111`)

**Hints**:
- Re-export the needed names from `shm/api.py` or `shm/client.py` (errors, a `start_server`-style entrypoint) and from `ygg/api.py` (`HostEndpoints`, context helpers).
- For the gateway: add a supported `YggNode` API exposing a pollable handle (eg `YggNode.pollables()` or `register_into(poller)`), and an `advertised_address` constructor parameter instead of overwriting `control_address`.
- `executor.comms` legacy usage of `ygg.transport` disappears with the ygg migration (see `changeSpecs/ygg_comm_layer`); still, re-export from `ygg.api` in the interim.

---

## 3. [P3] Private cross-module function use

**Guideline**: High Level Code Organization (dependencies through APIs and contract classes), general encapsulation.

**Breach**: `src/cascade/gateway/spawning/wheels.py:22` imports `_earthkit_install_spec` from `cascade.executor.runner.packages`.

**Hints**: make it public (eg `earthkit_install_spec`) with a docstring, or move it to a shared place such as `cascade.deployment`, since both the gateway and the worker venv setup need it.

---

## 4. [P2] Gateway API contracts not expressed as `CascadeBaseModel`

**Guideline**: Common Code Guidelines -- objects crossing a boundary to a non-Cascade party (external client, json) use pydantic via `CascadeBaseModel`.

**Breach**:
- `src/cascade/gateway/api.py:23-77`: `TroikaSpec`, `LocalProcesses`, `SlurmCluster`, `SshCluster`, `JobSpec` are plain mutable `@dataclass`es embedded in pydantic requests sent by external clients. `extra="forbid"` from `CascadeBaseModel` does not apply to them, and `InfraSpec` is an undiscriminated `Union` (`LocalProcesses` and `SlurmCluster` share all required fields, resolution relies on pydantic smart-union heuristics).
- `src/cascade/controller/report.py:31` `JobProgress` is a plain mutable dataclass, yet it is exposed to external clients through `api.JobProgressResponse.progresses`. Module-level instances `JobProgressStarted` / `JobProgressEnqueued` (`report.py:52-53`) are shared by every `Job` in `gateway/router.py` (`router.py:103`), so any in-place mutation would corrupt all jobs.

**Hints**:
- Convert the infra specs and `JobSpec` to `CascadeBaseModel`; add a `kind: Literal["local", "slurm", "ssh"]` discriminator field and use `Field(discriminator="kind")`.
- Make `JobProgress` a `CascadeBaseModel` (frozen) or a frozen dataclass; if it stays a dataclass, split the external representation (pydantic) from the internal controller-to-gateway message.

---

## 5. [P2] Inter-process dataclasses not `frozen=True, eq=True, slots=True`

**Guideline**: Common Code Guidelines -- for Cascade-internal cross-process contracts use `@dataclass(frozen=True, eq=True, slots=True)`; keep objects plain, stateless, frozen.

**Breach** (non-exhaustive, all cross a process boundary):
- `src/cascade/executor/msg.py`: every message class (`frozen=True` only). Additionally `TaskSequence` (list/set fields) and `ExecutorRegistration` (list field) are declared frozen+eq, hence hashable, but `hash()` fails at runtime; `Listener.acked: set[Syn]` relies on hashing `Syn` only.
- `src/cascade/shm/api.py:46-206`: all request/response classes; `EmptyCommand` subclasses are plain classes.
- `src/cascade/ygg/types.py:17-54`, `src/cascade/ygg/protocol.py:18-27`
- `src/cascade/low/core.py:72` (`DatasetId`), `low/core.py:177` (`WorkerId`)
- `src/cascade/executor/runner/setup.py:147` (`WorkerSetup`, passed via envvar), `setup.py:173` (`RunnerContext`, passed via shm; missing explicit `eq=True`)
- `src/cascade/controller/report.py:31,56` (`JobProgress`, `ControllerReport`): not frozen at all, pickled to the gateway
- process-local value objects should follow the same convention for consistency (lower priority): `executor/runner/runner.py:33` (`ExecutionContext`), `deployment/logging/__init__.py:70` (`ProcessLogPaths`, missing explicit `eq=True`), `executor/platform/gpu.py:88` (`GpuInfo`)

**Hints**:
- Apply `@dataclass(frozen=True, eq=True, slots=True)` uniformly; python >= 3.11 handles pickling of frozen slotted dataclasses.
- For messages with collection fields, switch to `tuple`/`frozenset` so that the generated `__hash__` is valid.
- Run the full test suite after the change; `dataclasses.replace` (used in `executor.py:493`) keeps working with slots.

---

## 6. [P3] Versioning scaffolding contradicts Cross-Process Compatibility

**Guideline**: Cross-Process Compatibility -- all processes come from the same commit, no versioning in messages.

**Breach**: `src/cascade/executor/msg.py:26-50`: `VERSION = 1  # for serde compatibility`, `_Message` protocol with `__sdver__`, `element`/`message` decorators. None of it is used (grep finds no `@message`/`@element`), and the `Message` union below carries a "this explicit list is a disgrace" comment.

**Hints**: delete `VERSION`, `_Message`, `element`, `message`, and the related TODO/NOTE comments. Keep the explicit `Message` union (it is the honest contract), drop the derogatory comment.

---

## 7. [P2] Missing `NewType` for semantically restricted primitives

**Guideline**: Common Code Guidelines -- use `typing.NewType` for primitives in restricted contexts.

**Breach**:
- `src/cascade/executor/msg.py:53`: `BackboneAddress = str` is a plain alias, not a `NewType`, so any `str` is accepted wherever an address is expected.
- `src/cascade/ygg/api.py:39,42,59,86`: `register_host`, `unregister_host`, `send_message_to_host`, `broadcast` take `host_id: str` although `ygg.types.HostId` exists; addresses are `str` throughout `ygg` (`HostEndpoints`, `IncomingMessage.source_address`, `Syn.ack_address`).
- `src/cascade/shm`: dataset `key`, `shmid`, `rdid` are all `str` (`shm/api.py`, `shm/client.py`, `shm/dataset.py`); `executor/runner/memory.py:31` `ds2shmid` returns `str`.
- `deser_fun: str` (fully qualified name of a deserializer) in `executor/msg.py:127`, `shm/api.py`, `executor/serde.py:70`; `annotation: str` in `executor/serde.py`.
- `bridge.py` composes host ids by string concatenation `HostId("data." + host)` (`bridge.py:90,130,169,174,179,183,194,210`), bypassing any typing of the data-lane identity.

**Hints**: introduce `BackboneAddress = NewType(...)`, `ygg.types.Address`, `shm.api.ShmKey`/`ShmId`/`ReaderId`, `executor.serde.DeserFun`. For the `data.` prefix, use a helper `data_host(host: HostId) -> HostId` or, better, register both lanes per host in ygg once migrated.

---

## 8. [P2] Missing or dishonest type annotations

**Guideline**: Common Code Guidelines -- always use type annotations, present and honest; `typing.cast` where logic erases type info; `ty:ignore` for checker limitations; no string annotations unless necessary.

**Breach**:
- Missing return annotations: `controller/act.py:72` `flush_queues`, `controller/notify.py:40,82`, `executor/comms.py:78` `callback`, `executor/data_server.py:362`, `executor/platform/__init__.py:35` `get_bindabble_self`, `executor/runner/memory.py:72,83`, `low/tracing.py:118,122,126`, `main.py:36`, `scheduler/api.py:34,159`, `scheduler/assign.py:336,371,393`, `shm/api.py:277,286`, `shm/dataset.py:219`, `shm/server.py:57,116`.
- Missing parameter annotations: `executor/config.py:39` (`filename`), `executor/msg.py:40,46` (`clazz`), `deployment/logging/json_formatter.py:18` (`record`), `executor/runner/memory.py:177` and `executor/runner/packages.py:697` (`__exit__` args), `low/tracing.py:122` (`f`), `low/builders.py:87` and `low/func.py:140` (`*args/**kwargs`).
- Dishonest: `executor/runner/setup.py:192` `RunnerContext.project(self, taskSequence: Any)` while `TaskSequence` is importable from `executor.msg` (already imported there for `BackboneAddress`); `setup.py:240-251` returns the untyped `cloudpickle.loads` result as `RunnerContext` without a `cast`.
- Loose containers: `as_dict_config -> dict`, `logging_config: dict` (`data_server.py:61,366`, `shm/server.py:117`), `Callable` without signature (`shm/disk.py:51,69`, `low/core.py:61,65`), `CheckpointSpec.storage_params: Any` (`low/core.py:238`).
- String annotations: `ygg/api.py:150` `-> "YggNode"` (use `Self`).
- Old-style `# type: ignore` instead of `ty: ignore[...]`: `shm/disk.py:44`, `shm/client.py:60,83`, `low/views.py:21`, `low/func.py:98`.

**Hints**: fix mechanically; for `_name` access in shm use `cast` or `ty: ignore[unresolved-attribute]`; for `low/views.py:21` type the defaultdict properly.

---

## 9. [P3] Import rules: in-body imports, aliases, unused imports

**Guideline**: Common Code Guidelines -- imports at top level unless necessitated by runtime (with an explanatory comment); no aliasing unless name collision or standard shortcut.

**Breach**:
- `src/cascade/executor/runner/entrypoint.py:221`: in-body import under `if __name__ == "__main__":` without comment; `WorkerSetup` and `load_runner_ctx_from_shm` are already imported at the top (`entrypoint.py:34`), only `WORKER_SETUP_ENVVAR` is missing there.
- `src/cascade/low/func.py:51,88`: in-body import of `cascade.low.exceptions` marked only `*exceptional in-body import*`. There is no import cycle (`low.exceptions` imports only `low.tracing`), so it is not necessitated by runtime; if the intent is keeping `func` dependency-free, the comment must say so.
- Renaming aliases without a collision: `executor/executor.py:30-36,67` (`runner_setup`, `shm_api`, `shm_client`, `resend_grace_ms`, `comms_default_timeout_ms`, `shm_server`), `executor/bridge.py:17-18` (`resend_grace_ms`, `executor_heartbeat_grace_ms`), `executor/data_server.py:19` (`PythonExecutor`), `executor/runner/memory.py:19`, `executor/data_server.py:25`.
- Unused imports (ruff F401) in `executor/comms.py`, `executor/executor.py` (incl. the whole `executor.config` import), `executor/runner/entrypoint.py`, `executor/runner/runner.py`, `executor/runner/setup.py`, `gateway/api.py`, `gateway/server.py`, `low/core.py`, `low/into.py`, `main.py`, `ygg/protocol.py`. Run `uvx ruff check src/cascade --select F401,F541,F841,E713`.

**Hints**: consider enabling `F` rules in `[tool.ruff] lint.select` (currently only `I`) so this is enforced automatically.

---

## 10. [P2] Exceptions outside the Cascade contract, and misclassification

**Guideline**: Error Handling -- raise `CascadeInfrastructureError` / `CascadeInternalError` / `CascadeUserError` when context is available; never disrupt the general-purpose catches.

**Breach**:
- `src/cascade/executor/runner/packages.py:78` `PkgInstallException(BaseException)`: derives from `BaseException`, hence bypasses every `except Exception` general-purpose handler (`runner/entrypoint.py:140`, executor and data server loops). Only the explicit catch in `execute_sequence` handles it.
- `src/cascade/gateway/client.py:95-102` `serialize_response` raises `ValueError`.
- `src/cascade/gateway/spawning/wheels.py:50,54` `ValueError` and `assert` in `EkwInstallSpec`.
- `src/cascade/executor/platform/__init__.py:101` `ValueError` for a bad `CASCADE_NEW_WORKER_METHOD` (user/config error).
- `src/cascade/gateway/server.py:116` `NotImplementedError(report_transport)` (user/config error).
- `src/cascade/shm/func.py:24` `assert_never` raises `TypeError` rather than `ShmInternalError`.
- Misclassified:
  - `executor/runner/packages.py:113-118` `check_run_result` maps any failing command to `CascadeInternalError`; it is used by `setup.create_venv` for `uv venv` and `uv pip install earthkit-workflows`, which fail mostly on network/index/disk problems (infrastructure).
  - `executor/runner/packages.py:103-110` `FileNotFoundError` for a missing `uv` binary is a deployment (infrastructure) problem.
  - `executor/runner/setup.py:362` `OSError` on `Popen` ("env may be too large") mapped to `CascadeInternalError`.
  - `gateway/client.py:77-89` `parse_request` maps malformed *client* requests to `CascadeInternalError`.
  - `shm/server.py:107-109` converts every server-side exception into `OkResponse(error=repr(e))`, and `shm/client.py:121` turns every non-`wait`/`conflict` error into `ShmInfrastructureError`, so server-side `ShmInternalError` (invalid state transitions) reaches Cascade as an infrastructure error.
- Chaining convention: many sites do `raise X(..., parent=e) from e` or `raise X(...)` inside `except` without `logger.exception` and without `from None` (eg `executor/data_server.py:359`, `executor/runner/runner.py:99,116`, `executor/runner/memory.py:48-54`, `gateway/client.py:44-75`, `gateway/spawning/wheels.py:116`). The guideline pattern is `logger.exception(...); raise <Cascade class> from None`.

**Hints**:
- Make `PkgInstallException` an `Exception` (or a `CascadeUserError` subclass carrying `issues`/`was_clean`).
- Introduce an infra-flavoured checker for venv/bootstrap commands; keep `CascadeInternalError` only for commands Cascade fully controls.
- Encode the error class in shm responses (eg `error_kind` byte) so `shm.client` can raise the matching `Shm*Error`.
- Agree on one chaining style; the `parent` attribute already preserves the cause for serialization, so `from None` plus `logger.exception` matches the guideline.

---

## 11. [P1] Error information loss across processes

**Guideline**: Error Handling -- errors must be serialized and propagated across hosts without fundamental information loss.

**Breach**:
- Controller to gateway: `src/cascade/controller/report.py:152` reports failure as `JobProgress.failed(repr(ex))`; the gateway (`gateway/router.py`) and its clients only receive a string, the Cascade error class (Infrastructure/Internal/User) cannot be reconstructed. `cascade.low.exceptions.ser` exists for exactly this.
- Gateway to client: every `*Response.error` in `gateway/api.py` is `str | None`, filled with `repr(e)` in `gateway/server.py:46-79`.
- Worker to executor: in `src/cascade/executor/runner/entrypoint.py:179-216` the main loop calls `memory.provide(...)` (`entrypoint.py:192,213`) outside of `execute_sequence`'s try/except, and there is no catch-all around the loop. A deserialization failure (eg the dataset type needs a package that this worker has not yet installed, see section 17) kills the worker without a `TaskFailure`; the executor then raises a generic `CascadeUserError("process ... failed to terminate correctly")` (`executor/executor.py:387`) and the actual cause is only in the worker log.

**Hints**:
- Change `JobProgress.failure` (and possibly response `error` fields) to carry `ser(e)` output, or a small pydantic model `{type, description, context}`; deserialize with `des` in `gateway.api` helpers.
- Wrap the entrypoint loop body in a try/except that reports `TaskFailure`/`ExecutorFailure`-like message with `ser(e)` before exiting.

---

## 12. [P1] Gateway main loop can be crashed by a single bad input

**Guideline**: Error Handling (general-purpose catches), Performance ("no performance gain is worth decreased safety and soundness").

**Breach**:
- `src/cascade/gateway/server.py:33-37`: `parse_request` failure propagates out of `handle_fe`, out of the `serve` loop, triggering the `finally` which terminates *all* jobs. The REP socket also never gets a reply.
- `src/cascade/gateway/router.py:93-113` `maybe_spawn` is called from `job_became_completed` (`router.py:173-178`), which is invoked from `handle_reports` (no try/except in `server.py:145`). A spawn failure (ssh/scp `check=True` failures, wheel build failure) therefore crashes the gateway. Also, `self.jobs[job_id]` is set to `JobProgressStarted` before `spawn_subprocess` runs, so on failure the job stays "started" forever with no process.
- `src/cascade/gateway/router.py:278-286` `handle_reports` unpickles any payload arriving on the report socket; a `CascadeInternalError` from `deserialize` would crash the loop too.

**Hints**: catch per-request in `handle_fe` and reply with an error response; catch spawn errors in `maybe_spawn`, mark the job as failed (`JobProgress.failed(ser(e))`) and continue with the queue; catch per-message in `handle_reports`.

---

## 13. [P1] Blocking work in the executor main loop and in workers

**Guideline**: Performance Considerations -- be very careful with blocking work; send and poll with bounded intervals.

**Breach**:
- `src/cascade/executor/executor.py:307-308` `_start_worker` runs `runner_setup.create_venv` (a `uv venv` plus `uv pip install earthkit-workflows` subprocess) synchronously. It is called from `_restart_worker` (`executor.py:412-420`) inside `recv_loop`, ie while handling `TaskSequence(requires_new_worker=True)` and `RunnerRestartRequest`. During this, no acks are sent, no messages forwarded, no healthcheck, no retries.
- `executor.py:332-338` `start_workers` creates all venvs sequentially before registering.
- `src/cascade/shm/client.py:169-180` `ensure()` loops forever on `ConnectionRefusedError`/`FileNotFoundError`; called from `Executor.register` (`executor.py:349`). If the shm server process dies at startup, the executor hangs indefinitely.
- `src/cascade/shm/client.py:104` `sock.recv(1024)` has no timeout (TODO acknowledges it); a stuck/dead shm server hangs the caller (worker, data server thread, executor shutdown).
- `src/cascade/executor/runner/entrypoint.py:180` worker loop `socket.recv()` without timeout; if the executor is SIGKILLed, workers block forever (orphans).

**Hints**:
- Create venvs off the main loop: a small thread pool producing ready venvs (eg one spare venv per host, pre-created at startup, see section 17), with completion delivered as a local message.
- Add a deadline to `ensure()` and a socket timeout (`settimeout`) to `_send_command`, mapping timeout to `ShmInfrastructureError`.
- Use a poller with a bounded timeout in the worker loop and exit when the parent process is gone (`os.getppid()` check or `PR_SET_PDEATHSIG`).

---

## 14. [P1] Blocking and resource leaks in the data server

**Guideline**: Performance Considerations (blocking work, message and data lane split), safety and soundness.

**Breach** (`src/cascade/executor/data_server.py`):
- `:304-315` on `DatasetPurge`, `to_wait` is computed but then `wait(self.futs_in_progress.values(), return_when=ALL_COMPLETED)` waits for *all* in-flight transfers, not just those of the purged dataset, blocking the data lane.
- `:82-103` `maybe_clean` blocks in `wait(FIRST_COMPLETED)` whenever `cap=2` futures are in progress; acks and new commands are not consumed meanwhile.
- `:240-249` in `_send_payload`'s `finally`, `tracker.wait(timeout=10.0)` blocks a pool thread for up to 10s and, if it raises `zmq.NotDone`, `buf.close()` is skipped: the shm reader is never released, so the dataset can no longer be purged nor paged out.
- `:147` `logger.exception("failed to store payload of {payload.header.ds}, ...")` is missing the `f` prefix.
- `:78-79` `self.invalid` and `self.acks` grow without bound (TODO notes it).
- `:82-99` any failed future is reported as `DatasetTransmitFailure`, even for persist/retrieve commands (which have dedicated failure messages).

**Hints**: wait only on `to_wait`; close `buf` in a nested `try/finally` independent of the tracker; move the cap logic to "do not accept new work" rather than "block the loop"; bound the sets by time or by explicit purge acknowledgement.

---

## 15. [P2] Blocking work in the gateway loop

**Guideline**: Performance Considerations -- blocking work, message-driven design.

**Breach**:
- `src/cascade/gateway/spawning/ssh.py:26-45,73-76`: `subprocess.run(..., check=True)` per node for `ssh cat >`, `scp` of the wheel (`wheels.py:147`), and the hostname query, all synchronously in the gateway's request handling (`enqueue_job -> maybe_spawn`).
- `src/cascade/gateway/spawning/wheels.py:62-76` `build_wheel` (`uv build`) runs lazily on the first SSH job, inside a request.
- `src/cascade/gateway/router.py:311-361` `shutdown(only_these=[...])` blocks the whole gateway up to `job_termination_grace_s` for a single-job termination request (TODO acknowledges it).

**Hints**: run spawning in a worker thread/process and report completion through an internal socket polled by `serve`; keep per-job termination deadlines in the router instead of a blocking loop.

---

## 16. [P1] Controller-side checkpoint I/O and output deserialization

**Guideline**: Performance Considerations (blocking work), safety and soundness.

**Breach**:
- `src/cascade/controller/act.py:80-92` (`flush_queues`, virtual host branch) and `src/cascade/executor/checkpoints.py:127-151` (`possible_repersist`) run checkpoint retrieval/persist synchronously in the controller loop (NOTE acknowledges blocking).
- More importantly, both go through `retrieve_dataset`, which calls `shm.client.allocate` (`executor/checkpoints.py:115`). The controller process never calls `shm.api.publish_socket_addr` (only `Executor._init_side_effects` does, in the executor process), so `get_socket_addr` raises `ShmInternalError("missing sock addr ...")`. `tests/cascade/controller/test_run.py::test_checkpoints` uses `retrieve_id == persist_id` and no checkpointed ext output, so neither path is exercised. Likely broken in real runs; verify with a test where a checkpointed dataset is also an `ext_output`, and where `retrieve_id != persist_id`.
- `src/cascade/controller/core.py:64-68` `State.receive_payload` deserializes every fetched output in the controller loop, even when the controller only forwards bytes to the gateway (`notify.py:132-133`).

**Hints**: on the controller, read checkpoint files directly into `bytes` (no shm), or delegate retrieve/repersist to an executor's data server; deserialize outputs lazily (store bytes plus `deser_fun`, deserialize in `run_locally` only).

---

## 17. [P2] Pip installs are not done eagerly while waiting for datasets

**Guideline**: Performance Considerations -- "Heavy work should be done in advance ... `pip` installs are done eagerly, while waiting for datasets to arrive."

**Breach**: `src/cascade/executor/runner/entrypoint.py:199-215` stores a `TaskSequence` with missing inputs as `waiting_ts`, but `pckg.extend(...)` is only called inside `execute_sequence` (`entrypoint.py:112`), ie after all inputs arrived, task by task. Meanwhile, inputs are eagerly deserialized via `memory.provide(ds, "Any")` (`entrypoint.py:192,213`) *before* the packages needed for their deserialization are installed (see section 11 for the failure mode). The guideline describes behaviour that is not implemented.

**Hints**: on receiving a `TaskSequence`, first install the union of `environment` of all its tasks (or at least of the head task), then start fetching/deserializing inputs; alternatively, fetch only the shm buffer eagerly and defer deserialization until after the install. If the current behaviour is intentional, update the guideline instead.

---

## 18. [P1] Heartbeat logic (`GraceWatcher`) is inverted, causing extra ZMQ traffic

**Guideline**: Performance Considerations -- keep ZMQ communication minimal.

**Breach**: `src/cascade/executor/comms.py:52-68` `GraceWatcher.is_breach`:
- returns `1` whenever the *log* timestamp is older than `grace_ms`, regardless of whether `step()` happened recently; the docstring says a breach requires the step to be stale.
- the 1-vs-2 meaning is the opposite of the docstring (2 should signal "log now").
- consequences: `Executor.healthcheck` (`executor/executor.py:396-402`) sends a full `ExecutorRegistration` every `heartbeat_grace_ms` even while actively messaging; `Bridge.recv_events` (`executor/bridge.py:137-139`) logs missing-heartbeat warnings on every loop iteration once breached, not rate-limited. Also `now` is computed once but `self._now()` is called again for each comparison.

**Hints**: compute `breach_step` first, return 0 if not breached; return 2 if breached and the log grace elapsed (then reset `log_time_ms`), else 1. Add unit tests for the three outcomes.

---

## 19. [P1] Reliability bugs in the legacy comms layer

**Guideline**: Performance Considerations -- "message delivery must be reliable"; safety and soundness.

Note: the duplication with `ygg` itself is tracked (see `overallReviewState.md`); these are concrete bugs in code that is still live.

**Breach**:
- `src/cascade/executor/comms.py:124-135` `Listener.__init__` bind retry: the `if attempts == 0: raise` branch is unreachable inside `while attempts > 0`, so after three failed binds the loop exits silently and the listener runs unbound (messages never arrive, no error raised).
- `src/cascade/executor/comms.py:138` `Listener.acked` grows without bound (TODO acknowledges); executors and the bridge live for the whole job.
- `src/cascade/executor/bridge.py:129-130,209-210` pops entries from `sender.hosts` without closing the sockets.
- `src/cascade/ygg/reliability.py:33-46` `DedupCache.is_duplicate` purges by iterating the whole cache on every incoming message (O(n) per message with a 60s TTL); the gateway receives many reports per job.

**Hints**: raise `CascadeInfrastructureError` after the last bind failure; prune `acked` by age; close sockets on removal; in `DedupCache`, keep an insertion-ordered deque and purge from the head only.

---

## 20. [P1] Shared memory server soundness

**Guideline**: safety and soundness; Error Handling (infrastructure errors).

**Breach** (`src/cascade/shm/dataset.py` unless noted):
- `:197-208` `page_out_at_least` acquires `pageout_all` non-blocking and releases it only from page-out callbacks. If `lottery` returns no winners (nothing pageoutable at that moment), the lock is never released and page-out is disabled for the rest of the process lifetime; subsequent allocations keep getting `wait` until timeout.
- `:138` `self.free_space -= size` in the main thread is not under `pageout_one`, while page-out callbacks do `free_space += ...` under the lock from disk threads: data race on the capacity accounting.
- `:210-217` `page_in` sets status `paged_in` before checking free space; on the `insufficient space` raise, the dataset stays in `paged_in` forever and every `get` returns `wait`.
- `src/cascade/shm/api.py:211` `FreeSpaceResponse` serializes `free_space` (bytes) into 4 bytes; any capacity >= 4 GiB raises `OverflowError` (only exercised in tests with tiny capacities today).
- `src/cascade/shm/client.py:93-106` opens a new socket per command and per retry.

**Hints**: release `pageout_all` when `winners` is empty; take `pageout_one` around all `free_space` mutations; check space before the state transition; use 8 bytes; reuse a client socket per process.

---

## 21. [P1] Port allocation is unsound for long-lived gateways and gangs

**Guideline**: safety and soundness.

**Breach**:
- `src/cascade/gateway/spawning/common.py:31-37` `allocate_port_range` increments a global counter forever, starting at 12345. With eg 1 host x 10 workers it grows by 101 per job, so a gateway exceeds 65535 after roughly 500 jobs.
- `src/cascade/main.py:204` executors in `dist` mode always use port base `12345`, independent of the gateway allocation.
- `src/cascade/scheduler/assign.py:125` `gang_port = 12355` is a process-global that increments per gang; on local multi-host runs executors use `portBase + 1 + i*10` (`main.py:103`), so `12356`/`12357` (executor 1) collide with the second gang's coordinator port.

**Hints**: as the TODO in `assign.py` says, centralize port handling; prefer binding to random ports and reporting them in registration; at minimum wrap the gateway counter within a configurable range and pick gang ports from an executor-reported free range.

---

## 22. [P1] Unquoted envvar exports in generated shell commands

**Guideline**: safety and soundness.

**Breach**: `src/cascade/gateway/spawning/troika.py:36` and `src/cascade/gateway/spawning/ssh.py:88` build `export {k}={v}` without quoting, whereas `slurm.py:46` uses `shlex.quote`. Values with spaces, `;`, `$` break the job or execute arbitrary shell.

**Hints**: use `shlex.quote(v)` (and validate `k.isidentifier()`), sharing a helper with `slurm.write_slurm_exports`.

---

## 23. [P1] `get_mp_ctx` tuple-vs-string bug

**Guideline**: safety and soundness.

**Breach**: `src/cascade/executor/platform/__init__.py:66` `elif situation in ("executor-loc"):` is a substring test on a string, not a tuple membership. It works today only by coincidence of the literal values.

**Hints**: `situation == "executor-loc"` or `in ("executor-loc",)`.

---

## 24. [P3] Contracts mutated in place, object-oriented leftovers

**Guideline**: Common Code Guidelines -- keep contract objects plain, stateless, frozen; data-oriented over object-oriented.

**Breach**:
- `src/cascade/controller/impl.py:42` `job.jobInstance = jobInstance` mutates the caller's `JobInstanceRich`.
- `src/cascade/gateway/spawning/wheels.py:30-60` `EkwInstallSpec` is a mutable dataclass with a private lazily filled cache and behaviour (`get_local_wheel`); it is a gateway-lifetime service, not a contract.
- `src/cascade/executor/serde.py:40-53` `SerdeRegistry` is a class-level mutable global registry, re-populated per process.
- `src/cascade/executor/runner/packages.py:51-59` `Commands` class holding a lambda and a list as class attributes; `venv_command` is unused.

**Hints**: use `model_copy`/`dataclasses.replace` and return the new instance; split `EkwInstallSpec` into a frozen spec plus a cache function; replace `Commands` with module constants.

---

## 25. [P3] Dead or duplicated code

**Guideline**: general hygiene; Common Code Guidelines (keep contracts minimal).

**Breach**:
- `src/cascade/executor/config.py`: a copy of the logging dict config (missing the `cascade.ygg` logger) that `src/cascade/deployment/logging/defaults.py` supersedes; imported unused in `executor/executor.py:37`, still used by tests.
- `src/cascade/low/core.py:101` `JobDefinition` unused; `src/cascade/low/execution_context.py:107` `assign_task` raises `NotImplementedError`.
- `src/cascade/executor/msg.py:186-192` `Worker` duplicates `low.core.Worker` ("keep in sync").
- `src/cascade/executor/serde.py:59,70` `annotation` parameter unused.
- `src/cascade/executor/runner/memory.py:107` unused `shmid`.

**Hints**: delete; migrate tests to `deployment.logging`; for `Worker`, embed `low.core.Worker` fields or reuse the class.

---

## 26. [P3] Stale docstrings/comments and text style

**Guideline**: Common Code Guidelines (docstrings describe current behaviour, compact style); AGENTS.md (no fancy unicode, no double spaces after `.`).

**Breach**:
- Stale module docstrings: `controller/__init__.py` (mentions `executor` protocol, `plan`, `views`, `dynamic`, `assignments` modules that do not exist), `scheduler/__init__.py` (mentions a `graph` submodule; it is `precompute`), `shm/__init__.py` (UDP server, `port` parameter, `publish_client_port`, missing context manager), `executor/serde.py:60` (`custom_ser` attribute does not exist).
- Non-ASCII: `ygg/reliability.py:53` (arrow), `executor/runner/packages.py:647` (em dash).
- Double spaces after `.`: `executor/runner/packages.py:272,305,594,598`.
- Root logger use: `executor/runner/packages.py:238` `logging.debug(...)` instead of `logger.debug(...)`.
- f-strings without placeholders: `executor/checkpoints.py:94,132,135,138`, `executor/runner/entrypoint.py:122`, `gateway/spawning/troika.py:41`.

**Hints**: fix in one pass; the ruff `F541` rule catches the last item.

---

## 27. [P3] Outside the guideline: security observations

Not covered by the guideline, listed for an owner to decide.

- `pickle.loads` on bytes received from network sockets: `executor/serde.py:36-37` (`des_message`, all controller/executor traffic incl. tcp), `controller/report.py:66-71` (gateway report socket bound on `0.0.0.0`). Anyone reaching the port can execute code in the gateway/controller/executor.
- `deployment/isolator.py:60` writes *all* environment variables (possibly credentials) into `prepare.sh` in a world-readable temp dir by default.
- `gateway/spawning/common.py:44` disables SSH host-key checking (`StrictHostKeyChecking=no`).
- `low/func.py:164` and `low/builders.py:136` use `eval` on strings coming from job definitions.
