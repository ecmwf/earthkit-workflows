# Cascade integration guide

This document is for developers (and coding agents) of downstream projects that use Cascade as a library or as a service.
Read it before inspecting the code: it gives the outside-in view of how a job is submitted, observed and retrieved, and which modules form the integration contract.
For the internal structure (gateway, controller, scheduler, executor, workers) and the core design features, read `architecture.md`, which is located next to this file.

In an installed `earthkit-workflows` wheel, both files are part of the `cascade` package, ie, in the directory given by `python -c "import cascade, os; print(os.path.dirname(cascade.__file__))"`.
The `earthkit.workflows` package has its own `integration.md`, covering the declarative graph building that is typically compiled into Cascade jobs.

## Glossary

- **Job**: the unit of submission, a DAG of tasks. Represented by `JobInstance`, wrapped into `JobInstanceRich` for submission.
- **Task**: a node of the DAG, a single callable with its static inputs and environment requirements. Represented by `TaskInstance`.
- **Dataset**: a single output of a task, identified by `DatasetId`, ie, the pair of task id and output name. Datasets are the unit of data flow and of result retrieval.
- **External output**: a dataset declared in `JobInstance.ext_outputs`, ie, to be delivered out of the job to the gateway. All other datasets are internal to the job.
- **Gateway**: the single long-lived process that accepts jobs, launches them, and serves progress and results.
- **Controller, Executor, Worker**: per-job processes started by the gateway, see `architecture.md`.

## Lifecycle of a job

1. **Build** a `JobInstance` (module `cascade.low.core`). Either compile it from an `earthkit.workflows` graph (see its `integration.md`), assemble it with the builders in `cascade.low.builders`, or construct it directly.
2. **Declare outputs** by setting `ext_outputs` on the `JobInstance`. Only these datasets are ever retrievable. Compilation from `earthkit.workflows` does not set them, the caller does.
3. **Submit** a `SubmitJobRequest` to the gateway (module `cascade.gateway.api`), sent with the request-response helper from `cascade.gateway.client`. The request carries the job, environment variables for the job processes, and an `infra_spec` selecting where the job runs: local subprocesses of the gateway, Slurm, or a set of hosts over SSH. The response contains the job id, or an error.
4. **Observe** with `JobProgressRequest`. The response holds per-job progress (enqueued, started with a percentage, completed, or failed with a failure description), and the list of external output datasets available so far. Optionally it also lists planned and completed tasks.
5. **Retrieve** each available dataset with `ResultRetrievalRequest`, and decode the response with the helper in `cascade.gateway.api`.
6. **Clean up** with `ResultDeletionRequest` to free the results held by the gateway, and with `ShutdownRequest` to terminate selected jobs or the whole gateway.

The gateway is started either as `python -m cascade.gateway` (see the module for its parameters) or embedded via `cascade.gateway.server`.
The logging configuration for the gateway and all the job processes it launches is given by `cascade.deployment.logging`.

For tests and development, a job can also run without a gateway: `cascade.main` provides a local run that launches the controller and executors on the current host and returns the external outputs directly.

## Integration surface

These modules form the contract that downstream code is expected to import:

| Module | Role |
| --- | --- |
| `cascade.gateway.api` | Request and response models of the gateway, job and infrastructure specs, result decoding |
| `cascade.gateway.client` | Synchronous request-response over ZMQ |
| `cascade.gateway.server` | Running the gateway embedded in another process |
| `cascade.controller.report` | Job id and job progress models, as exposed by the gateway api |
| `cascade.low.core` | The job model: jobs, tasks, datasets, edges, constraints |
| `cascade.low.builders` | Convenience builders for the job model |
| `cascade.low.exceptions` | Exception hierarchy: internal, infrastructure and user errors |
| `cascade.deployment.logging` | Logging configuration propagated to all processes |
| `cascade.main` | Local run without a gateway |
| `cascade.low.func` | General utilities, such as `Either` and `assert_never`. Usable, but not specific to Cascade |

Everything else, notably `cascade.controller` (except `report`), `cascade.scheduler`, `cascade.executor`, `cascade.shm`, `cascade.ygg` and the gateway internals (`router`, `spawning`), is internal and may change without notice.
A downstream need to import from those modules indicates a missing contract, which should be raised upstream instead.

## Behaviours to know

- **The gateway is stateful but not persistent.** It keeps the queue, progress and results in memory, and a restart loses them. It limits the queue length and the number of concurrent jobs, and evicts the oldest completed jobs, including their results, beyond a configured history length.
- **Communication is ZMQ request-response, unauthenticated, with pickled payloads.** Deploy on a trusted network only. The client raises an infrastructure error on timeout or connection failure; all other failures are reported in the `error` field of the response, not raised.
- **Job failures are data, not exceptions.** A failed job is reported as completed with a failure description in its progress. Results published before the failure remain retrievable.
- **Results appear incrementally.** Tasks may publish outputs while still running (generator tasks), and each external output is available as soon as it is computed, not at job end. See the Generator Tasks section of `architecture.md`.
- **Each worker runs in its own venv.** Every task declares its pip requirements, installed on the fly with `uv` on top of the same `earthkit-workflows` version as the gateway. Callables are shipped either by fully qualified name or cloudpickled, so they must be importable or unpicklable in the worker environment. See the Heterogeneous environment section of `architecture.md`.
- **The infrastructure is chosen per job by the submitting client**, via `infra_spec`, not by the gateway configuration.
- **Intermediate datasets never leave the job.** They live in the shared memory of the executors, are transferred only between hosts that need them, and are purged once no longer needed.

## Where to look next

- **Module docstrings.** The top-level docstrings of the Cascade modules document their responsibilities and contracts, and are authoritative over this document when they differ.
- **`architecture.md`** next to this file, for the system structure and core design features.
- **Repository docs**, at `https://github.com/ecmwf/earthkit-workflows/tree/<version>/docs/cascade`: operator documentation (deployment, configuration, troubleshooting) and the job building tutorial.
