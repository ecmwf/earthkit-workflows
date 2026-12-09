# Cascade System Architecture

Cascade is a distributed workflow runtime built around four stable components.
This document has two parts, meant to be read together: the system structure (components, roles, communication), and the core features, ie, the design choices that shaped that structure.
Each core feature names the components below that implement it.

* *TODO*: add a glossary or unify terminology. Worker ~ Runner, Task ~ DAG Node, Job ~ Workflow, ...
* *TODO*: for visionary parts in the Scheduler section, retain only what is implemented and migrate the parts labelled *vision* into changeSpecs

## Components and Structure

- **Scheduler** decides what can run next and where.
- **Controller** drives the runtime loop and turns scheduling decisions into execution commands.
- **Executor** runs those commands on each host and manages worker processes plus host-local data movement.
- **Gateway** provides multi-job lifecycle management and external API.

### Main runtime roles

| Component | Sub-component | Responsibility | Typical process count |
| --- | --- | --- | --- |
| Gateway | - | Accept job submissions, start jobs, expose progress/results API | 1 per deployment/control plane |
| Controller | - | Per-job orchestration loop (schedule, dispatch, react to events) | 1 per job |
| Controller | Scheduler | Decides what can run next and where | In-controller component |
| Controller | Bridge | Communication adapter to all executors | In-controller component |
| Executor | - | Per-host runtime agent (worker lifecycle, data server, shared memory coordination) | 1 per host in the job |
| Worker (Runner) | - | Execute task sequences in isolated worker processes | Many per executor/host |

### Who launches what

Startup follows this chain:

`Gateway -> job process -> Controller + Executors -> Workers`

- **Gateway** starts jobs in one of three ways:
  - locally,
  - via Slurm wrappers,
  - via an external launcher, possibly over an ssh connection.
- A **job process** runs the controller-side orchestration. Depending on the deployment mode, it either starts the executor processes itself or waits for externally started executors to join.
- Each **Executor** starts host-local services (notably a data server and a shared-memory service), then starts worker runner processes.
- **Workers** execute the task sequences that the controller assigns through the executor.

### Communication model

Cascade is message-driven and uses asynchronous channels between roles:

| From | To | Content | Plane |
| --- | --- | --- | --- |
| Client | Gateway | Request/response API: submit, progress, result retrieval, cleanup, shutdown | Control |
| Controller | Executors | Commands: task sequences, purge, transmit/persist/retrieve instructions (routed via the bridge) | Control |
| Executors | Controller | Events and health/failure messages: dataset published, transfer confirmations, task/executor failures, lifecycle events | Control |
| Controller | Gateway | Job progress and output publication reports (when gateway-managed submission is used) | Control |
| Executor main loop | Workers, data server | Coordination of workers and control-plane messages | Control |
| Data server | Executors, shared memory | Bulk dataset transport, persist and retrieve | Data |
| Workers | Executor, Controller | Outputs and events from executed callables | Data and control |

The planes are separated as follows:

- **Control plane**: scheduler/controller decisions, task dispatch, lifecycle and health signaling.
- **Data plane**: dataset publication, transfer, retrieval, persistence, and host-local memory management.

### Execution loop (per job)

For one submitted job, the controller repeatedly:

1. reads the environment and the precomputed schedule context,
2. asks the scheduler for the next assignments,
3. dispatches them through the bridge,
4. consumes executor events,
5. updates its state, until outputs are complete or a failure terminates the run.

### Integration and deployment boundaries

For platform teams and integrators, the key boundaries are:

- **Gateway API boundary**: where external systems submit and observe jobs.
- **Job launch boundary**: where cluster-specific launchers (for example Slurm, Kubernetes controllers, or custom operators) can be attached.
- **Executor host boundary**: where host capabilities and policies (CPU/GPU/memory isolation, storage, network) are enforced.
- **Message contract boundary**: where custom components can interoperate if they honor controller/executor message semantics.

This structure keeps scheduling logic, orchestration logic, and host execution mechanics separated, while allowing different deployment orchestrators and integration surfaces around a stable core runtime model.

### Logging

Logging is configured by one `LoggingConfig` (`deployment/logging`) that the gateway receives as a cli param and propagates to every job and all its processes.
File logging is controlled by two path templates, each a path prefix to which `.logs.txt` (and for workers also `.stdout.txt`, `.stderr.txt`) is appended:

- `gateway_path_template`: the gateway's own log; the only key is `{createdAt}` (gateway start, UTC `YYYYmmddTHHMMSSZ`).
- `job_path_template`: every process of every job; keys are `{jobId}`, `{createdAt}` (enqueue time of the job at the gateway) and `{hostAndRole}` (`<host>.<role>`, or just `<role>` when no host applies, eg `controller`, `host_0.executor`, `host_0.worker_1`). `{hostAndRole}` is mandatory.

If a template is `None`, the respective processes log to stdout.
Templates are resolved by each process when it sets up logging, from the context accumulated during propagation (`jobId`, `createdAt`, `host`).
A template referencing a key that is not set in the context is an error (`LoggingContextMissing`), eg `{jobId}` when running `cascade.main local` standalone.
Parent directories are created by the process itself as needed, so eg a directory per job is possible: `/logs/job-{createdAt}-{jobId}/{hostAndRole}`.

## Core Features

This section explains selected core features in Cascade that distinguish it from other workload executors.
It was written with these purposes:
 - for developers/operators familiar with other engines, to prevent false familiarity trap,
 - for workflow authors, to utilize the features when designing and implementing workflows to maximize efficiency,
 - for developers, as a reminder what must be preserved at high level,
 - for architects and decision makers, to allow for an informed high level comparison with alternatives.

Each feature is described in the same order: what Cascade does, where to find it in the code, and then, where useful, what other engines do and what the trade-offs are.

### Heterogeneous environment

**What Cascade does.**
Any pip install can be requested per *DAG node*, giving maximum flexibility.
Technically, all processes on a given host are launched with one (parent) venv, but can run `uv pip install --prefix {temporary_directory_per_node}` and have that temporary directory added to `sys.path`.
Given `uv`'s ability to create `venv`s at a fast pace and to hardlink cached dependencies, the overhead is negligible.
In many cases, such as numpy or arrow, serde does not rely on pickling but passes the underlying buffers.
This gives additional performance, in combination with the Shared Memory section.

**Code pointer.** Component: Executor (worker runner). See `cascade.executor.runner.package`.

**Other engines.**
When a DAG is running, individual nodes are executed in different processes, possibly on different hosts.
Those serialize and deserialize objects to facilitate data flow from sources to sinks, so the environments (python venvs) must be compatible.
Other solutions ensure this by enforcing the same docker image, or the same virtual env, for a particular DAG or even for the lifetime of a cluster.
This is a barrier, for example, when running a DAG with multiple ML models (whether ensemble or coupled), each trained with a different version of libraries.
It is also a barrier when minimizing the venv/image size by downloading bulkier libraries (like torch) only when needed.

**Trade-offs.**
Users can make a broken DAG, such as declaring a node with `numpy<2` and a node with `numpy>=2`, and expecting the serde to work correctly.
However, we tend to use stable data contracts and formats, so this is not expected to be a major problem.

### Shared Memory

**What Cascade does.**
Datasets live in `multiprocessing.shared_memory` from the python standard library (dubbed "POSIX style").
There is a single copy of a dataset in the RAM of the host, accessible by all processes without any locking, as read-only access is enforced.

This has further advantages.
Firstly, data can pass from one DAG node to another (on the same host or a different one) without bothering the producer for long.
The producer writes to shared memory and continues with other computations, while the Cascade agent handles the transfer to a different host.
The DAG node thus does not need to live longer than needed, for example to retry the data sending or to wait for the co-located process to start and acknowledge reception.
Secondly, it gives additional robustness: processes calculating DAG nodes can crash for e.g. OOM reasons, but no important data is lost, because the data remain persisted in shared memory.

The shared memory occupation is managed, moving data to disk if under pressure (a smarter solution would perhaps utilize kernel swapping implicitly).
This only prevents future OOMs and is not meant for checkpointing.

**Code pointer.** Component: Executor (shared-memory service). See `cascade.shm`.
**NOTE**: Sharing GPU memory is currently not possible, but support is planned.

**Other engines.**
An ideally parallelizable job has the data separable into disjoint partitions such that each computation requires exactly one partition.
Other solutions perform best when the DAGs consist primarily of a bunch of ideally parallelizable jobs, interleaved with some shuffles or partition coalescing.
Our tasks often don't have this property.
To put it very crudely, we can't separate the globe into e.g. continents and forecast weather per continent, since everything relates to everything.
Very often we have DAG nodes that are computationally independent but require the exact same data.
Due to the (current) nature of python, most solutions parallelize by spawning a number of processes (in the order of CPU cores) and then distributing data among them.
That risks having a dataset in RAM as many times as there are CPU cores, asking for an Out-of-Memory ticket to coredump.

**Trade-offs.**
This is not intended for dynamic message exchange between two coupled tasks in the MPI style, where it would not perform.
Our workflows handle this using e.g. `nccl`, `gloo` or `mpi`.
Cascade does not handle or enforce those, except for providing the group's addresses to each member when some nodes in the DAG are flagged as a so-called "gang", to facilitate the communication bootstrapping.

### Generator Tasks

**What Cascade does.**
DAG nodes can publish outputs while they still run, and the scheduler reacts not to DAG node completion, but to every single dataset publication.
Downstream tasks can thus start as soon as possible.

**Code pointer.** Components: Worker (publishing), Executor and Controller (event propagation), Scheduler (reaction).

**Other engines.**
Other solutions are based on the premise that at the end of each DAG node, its output is collected and provided to its DAG children.
However, we often have ML models which generate a number of outputs (such as forecasts for 1, 2, 3, ... days), and each output can be consumed by a single DAG node as an independent data partition.
Such an ML model cannot be decomposed into separate nodes, as it is auto-regressive in essence.
Some of the other solutions allow implementing this using agent concepts, but we find agents an impractical abstraction.
They fit well the role of a long-lived entity with an arbitrary number of message-like inputs and outputs, whereas we deal with a regular DAG node that just has more outputs, published gradually.

### Sophisticated Scheduling

**What Cascade does.**
The scheduler combines static analysis of the whole DAG with dynamic reaction to runtime events.
The three subsections below describe individual aspects.

**Code pointer.** Component: Scheduler. See the `cascade.scheduler` module, which holds all technical details for the following subsections.
**NOTE**: The Scheduler is still far from where we would like it to be.
The utilization of Profile information is minimal, the Scheduler does not take environment (required python packages) reconciliations into account, it cannot e.g. reuse loaded model weights to give a "dedicated inference service" behaviour when needed, etc.
Read this section as partially visionary still.

#### Lookahead
Cascade is intended for non-interactive DAG execution, where the whole DAG is known in advance, including information such as whether a particular DAG node needs a GPU or not.
The scheduler utilizes this information, trying for example to assign parents of a GPU-requiring DAG node to a GPU-powered host even if those parents don't need a GPU themselves, to reduce the amount of cross-host transfers.
Datasets are never broadcast.
Each is transferred only to where it is needed, and in time prior to the actual computation starting.

#### Profile-Awareness
In addition to the DAG being known in advance, we also know that the resource requirements (memory, cpu time) will remain more or less stable.
That is given by the domain: forecasts today operate on the same volume of data and with the same computation as they will do tomorrow.
The data themselves obviously change, and model weights may potentially too, but the shape is constant, at least between major version release cycles.

The scheduler utilizes this in multiple ways.
Firstly, it can guess when a particular computation on a host will finish, decide what the next task will be, and start sending datasets (if they are on a different host) in advance, as mentioned in the Lookahead section.
Secondly, it can tell whether a particular host would handle a given computation in terms of RAM capacity, and thus prevent an OOM.

The scheduler is a combination of a static one (the DAG structure and profile information are analyzed once, before any execution starts) and a dynamic one (to account for variance in network traffic speed, noisy neighbour effects, et cetera).
What can be precomputed will be, but no profile can be fully trusted.

Workflows from other domains may have varying data amounts influencing their structures.
For example, a job that counts webpage visits has a very different profile and shape over time.
This Cascade feature would then bring no advantage.

#### Task Fusing
Consider a simple DAG which is just a path.
In this case, there is no better workload executor than a `for` loop.
Cascade aims to get closer to this ideal state by fusing tasks, that is, bundling multiple DAG nodes into a single `for`-loop executable package.
This minimizes the amount of scheduler-executor messages and reduces pressure on the shared memory system.
It also allows keeping data on the GPU across DAG nodes.
As our DAG nodes are rather fine-grained (think thousands of nodes), without this optimization the majority of time would be spent on GPU back-and-forth.

Fusing is not limited to simple edge contractions.
Instead, the heaviest (in terms of data volume) source-sink paths in the DAG are searched for and marked as fuseable entities for the scheduler to pick.
During execution, the scheduler *may* decide to fuse those, depending on other input availability and output requirements.
The publish-multiple-outputs feature from the Generator Tasks section facilitates fusing even when an output of some DAG node in the middle of the fused path is required by other DAG nodes.

This leads to healthy scheduling patterns where long sequential data-heavy paths are executed by individual hosts, with occasional interchange or synchronization if the DAG is particularly interconnected or branching.
We are not aware of other solutions implementing this optimization, but it is rather important for us.

### ZMQ

**What Cascade does.**
ZMQ is the communication layer.
There is no blocking communication whatsoever, only sending messages and commands, and threads polling multiple sockets.
This comes without any requirement to distinguish whether a function is `async` or not.
Scheduler and executors thus allow naturally for a reactive design.

All of the scheduler, the executor agent (one per host, managing the shared memory data and distribution), and the individual executing processes (many per host) use messages for _all_ mutual communication.
There is no distinction in how they communicate, and the ZMQ implementation handles which of the tcp/ipc/inproc routes is chosen.
Refactoring the communication topology or patterns is relatively easy, as any coupling is very low, and we have done so multiple times already.

ZMQ frames allow low-memory-overhead transfer of large datasets.
Done naively, a dataset may live in memory up to three times when being transferred (once in executor, once in shared memory, once in ZMQ), whereas we manage one copy plus a single-frame overhead.

**Code pointer.** Component: all, via the communication layer. See `cascade.executor.comms`.

**Other engines.**
ZMQ gives better performance than, for example, http.
Other solutions use for example Tornado, but we found ZMQ more performant and stable.
