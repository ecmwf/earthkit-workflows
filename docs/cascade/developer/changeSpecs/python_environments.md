# Python environments: design notes

Status: exploratory idea (2026-11).

Related: `docs/ideas/gpu_scalability.md`.

## Problem

Scientific workflows combine tasks with heterogeneous Python dependencies: several ML model
checkpoints that pin incompatible `torch` / `anemoi-models` stacks, post-processing libraries,
plotting, data readers. Two naive extremes both fail:

- One global environment. This is impossible under hard version conflicts (`numpy<2` vs
  `numpy>=2`, competing ML stacks), and wasteful: lightweight CPU workers should not pull multi-GB
  CUDA/PyTorch stacks just because some other task in the same job needs them.
- A fresh environment per task. Process startup and heavy module imports (such as `torch`) are too
  slow, resolving overlapping requirement sets independently wastes time, and warm workers are lost.

### Where cascade falls short today

`cascade` creates a fresh temporary venv per worker under `CASCADE_VENV_ROOT` (no mutable venv
recycling). Each task's requirements are installed lazily on the worker by `PackagesEnv.extend()`.
If a requirement conflicts, `PackagesEnv` raises `PkgInstallException` (`packages.py:77`), either
before installing, on a pip "No solution found", or after installing during verification. A worker
that was still clean fails the task; a worker that was already mutated triggers a
`RunnerRestartRequest` and restarts with a fresh venv. This is adequate for simple runs, but:

- Resolved versions depend on task arrival order on a worker, so results are not deterministic across
  runs. For example `X<=N` landing before `X<=M` with `M<N` forces a restart that the reverse order
  avoids.
- Conflicts are discovered mid-run on live workers rather than upfront. (There are also small blind
  spots: `_postinstall_verify` skips versionless modules and `eccodes`/`gribapi`, and requirement
  spec parse errors are swallowed.)
- The scheduler (`scheduler/assign.py`) does not read `TaskDefinition.environment`, so it picks
  between workers with a matching environment and cold workers without any environment awareness. It
  cannot prefer compatible workers or avoid guaranteed restarts.
- There is no automatic, structured per-run record of the resolved environments. Pip installs are
  logged at DEBUG level, and `src/cascade/deployment/isolator.py` can snapshot a selected task's venv
  (`uv pip freeze`) when `TaskDefinition.isolate=True`, but that is opt-in debugging.
- Package installs sit on the worker and GPU critical path.

### Why release-time locking alone is not enough

Pinning everything when an application is released is attractive, but requirement sets also
originate from data -- model checkpoints in an artifact catalog, sometimes with platform-specific
direct wheel URLs -- and from upstream libraries, not only from the application's own release.

## Core model: constraints, resolved environments, and taints

A key property of Python environments is that tasks do not require one fixed environment ID; they
require any environment that satisfies their package constraints. Separating constraints from
concrete environments makes reuse across overlapping tasks straightforward.

**Constraint `C` (what a task declares).** Normalised pip requirement specifiers, not an environment
ID. Tasks often declare overlapping or subset requirements, for example `{numpy>=2}` and
`{numpy>=2, scipy>=1.12}`, so matching by exact equality of raw specs misses obvious reuse.

**Resolved environment `E` (what a worker or cache holds).** A concrete, internally consistent pinned
`pkg==version` set. It is known directly from a lock or pinned result, without scanning
`importlib.metadata` at runtime.
 - Reviewer Note: The reason why we consult imported state during installs, not lock/pinned result,
   is that a dependency _may_ be declared and installed, but not actually imported, during a task's run.
   Given how universal and dependency-rich python packages tend to be, this is a frequent phenomenon.
   Hence we are free to move it at runtime. If we did not so, we would end up with _more_ worker
   restarts.

**Matching by satisfaction (`E |= C`).** The question is never "is it the same environment" but
"does `E` satisfy `C`".
 - Reviewer Note: Note that `E |= C` is _not_ trivial to compute due to transitive packages. We
   basically need to do a shallow pip run to produce the new environment, something we cannot afford
   on the scheduler hot path.

**Worker taints (state beyond packages).** Even with identical packages, libraries can mutate global
process state (for example CUDA contexts or memory arenas), leaving a worker tainted until it
restarts. A task can declare taints (or an isolation taint) that stick to a worker process until
restart, forbidding incompatible tasks from sharing that process even when package versions agree.

### Hard base constraints and soft preferences

- Hard base constraints: minimal pins applied to every resolution for baseline runtime
  compatibility. The proposed minimal set for cascade is Python, `cloudpickle` and
  `earthkit-workflows`. This differs from today's worker bootstrap: `initial_venv_packages()` installs
  only `earthkit-workflows`, and `cloudpickle` is resolved afresh in each worker venv rather than
  pinned to the submitting side's version. The set is kept minimal because pinning the full
  dependency closure (about 70 packages) would conflict with ML stacks. This is baseline
  compatibility, not a blanket guarantee for pickled closures and globals, so tasks must still
  declare every package they import or reference.
    - Reviewer Note: earthkti-workflows _depends_ on cloudpickle (and a few other packages like zmq
      or msgspec). So it is part of the initial venv installation transitively. We don't consider
      cloudpickle pinned until it is imported -- this hack is required because the earthkit-workflows
      package consists of dependency-heavy earthkit part and thin cascade part. A possible
      improvement is in factoring cascade out, and pinning its full stack right at the install time.
- Soft preferences: an optional baseline lockfile or set of pins, passed to `uv` as dependency
  preferences. It biases new resolutions toward already-warm or suite-standard versions without
  failing on genuine conflicts.

## Scheduling and worker execution: serve, extend, switch

Upfront deterministic resolution fixes package versions. It never fixes a static task-to-worker
placement. The scheduler stays fully dynamic and uses environment distance as an affinity signal
alongside data locality and GPU availability.

The preference order below applies both to scheduler placement and to worker execution:

1. Serve (zero install). The worker's `E` satisfies `C` and carries no conflicting taint. The fast
   path is normalised set inclusion; the general case checks specifiers against installed versions.
2. Monotonic extend (no restart). Extend `E -> E' >= E` additively, without changing or removing any
   already-installed version, and with compatible taints. When backed by a jointly resolved group
   lock, extending within a group never conflicts. A worker stays eligible for every group whose
   pinned versions agree with what it has installed, so common early tasks do not force a premature
   commitment.
3. Switch / restart. Start a fresh minimal venv (materialised quickly from a warm `uv` wheel cache),
   or switch into an immutable, read-only prebuilt venv keyed by the resolved `E`. Mutable venvs are
   never recycled across jobs: past mutable recycling caused hard-to-debug contamination. Reuse comes
   only from immutable prebuilt venvs and a shared wheel cache.

- Reviewer Note: with a warm cache, venv creation is really fast -- on my device, 0.08s including
  a numpy install, compared to 0.03s python process start. For this reason I haven't really
  prioritized venv pre-creation or reuse, even though I agree its a legit idea. Warming the uv cache
  is related partially, and it is nice that venv pre-creation solves it as well -- it may even be
  that the most sensible way to warm the cache is to pre-create venvs.

### Determinism vs opportunistic cross-job reuse (policy knob)

- Strict-pinned compatibility: match warm workers only when their installed versions agree with the
  task's pinned group. Order-independent and deterministic across runs.
- Loose `E |= C` satisfaction: allow any warm worker that satisfies `C` across unrelated jobs, and
  record the actual `E` used in provenance. Maximises reuse when `C` is intentionally loose. To
  preserve the no-mutable-recycling invariant, cross-job reuse is restricted to warm workers backed
  by an immutable environment (a read-only prebuilt venv) that carry no conflicting taint. A worker
  whose venv was extended in place during one job is not offered to another job; it restarts into a
  fresh or prebuilt environment instead.

## Resolution and lazy materialisation with uv

Principle: resolve as early as information is available; materialise as late as a worker actually
needs the environment. Three composable layers:

1. Suite / deployment level (earliest, optional). Where a job family is known ahead of time, supply a
   shared baseline lockfile -- git-versioned, CI-tested, and usable to pre-populate offline or
   air-gapped HPC wheel caches -- as soft preferences or as pre-resolved groups.
2. Job / submission level (automatic). Deduplicate the unique task specs `C_1 ... C_K` (`K` is
   typically small). Run an optimistic `uv lock` on a synthetic `pyproject.toml`, with
   `[tool.uv] environments` restricted to the target cluster OS, architecture and Python. This avoids
   universal-resolution failures on Linux/CUDA-only wheels. Only on failure, partition into a small
   set of compatible buckets (greedily or by binary split; heuristic, not a guaranteed minimum),
   declare `[tool.uv] conflicts` between buckets (not within them), and lock once.
3. Worker / host level (lazy). Materialise only the group(s) actually run, from `uv`'s wheel cache
   (hardlinks or reflinks where the filesystem supports them). A CPU worker never downloads or
   installs `torch` even when CPU and GPU groups share one lockfile, while compatible groups keep
   identical shared library versions.

- Reviewer Note: Why would a CPU worker never download torch? It is a legit computation scenario.

### Practical packaging and uv notes

- `[tool.uv] conflicts` must be declared upfront and blocks syncing conflicting groups together.
  Separate GPU and CPU into different conflict buckets if heavy ML pins should not constrain CPU
  library versions.
  - Reviewer Note: we can't rely on external package being uv-aware -- or do I misunderstand this?
- `uv sync` is exact by default: it removes packages outside the selected groups. Use
  `uv sync --frozen --no-default-groups --group <g>` for fresh materialisation (or for syncing the
  full accumulated set of compatible groups). Monotonic extension of a live worker must preserve what
  is installed: use additive pinned installs of the missing packages, or `uv sync --inexact` with the
  accumulated groups.
- PEP 751 `pylock.toml` supports dependency-group markers and multiple versions of a package when a
  selection narrows each package to one entry. However, `uv`'s exporter (observed in `uv` 0.12.23)
  refuses to write conflicting groups into one `pylock.toml`. Practical options are `uv.lock` or
  per-group `pylock.<name>.toml` files.
- Extras pitfall: installed wheel metadata (`importlib.metadata`) does not record which extras were
  activated. Cascade currently has a related bug: `_is_already_satisfied` (`packages.py:531-536`)
  ignores `req.extras`, so `pkg[B]` looks satisfied when `pkg[A]` is installed and the install is
  skipped. Matching `E |= C` on extras requires expanding `Requires-Dist` extra markers explicitly.
  Where possible, prefer plain package lists (and separate lightweight compile-time wheels from
  runtime task wheels) to avoid extras ambiguity altogether.
- A related inconsistency: `create_venv` (`setup.py:262`) does not pass `VENV_CACHE` (`--cache-dir`),
  unlike the install path (`packages.py:571-572`), so the shared wheel cache is not used uniformly.

## Cross-environment serialisation

Minimal hard base constraints give baseline unpickling compatibility, not a guarantee. Closures,
defaults and globals can still depend on task-declared packages or types. `cloudpickle` is still used
today in `TaskDefinition.func` (when an `entrypoint` FQN is not used), in the default data serde
(`serde.py`), and in the runner context (`setup.py:213,242`), although registered serdes for data
object types (`FieldList`, `xarray`, `tensogram`) are the target for data objects.

Object types and wire formats are different things. `FieldList`, `xarray` and `tensogram` are object
types; GRIB and Arrow are wire formats. Registering a custom serde for a type does not by itself make
the encoding version-independent: that is a property the serializer must provide.

Data crossing conflicting environments (mostly between ML stacks) is mitigated by:

- identical versions within compatible groups
- task-declared requirements covering every package that functions and closures reference
- stable, version-independent wire encodings at conflict boundaries: standard formats such as GRIB or
  Arrow, or registered serdes for types like `FieldList`, `xarray` and `tensogram` that are
  explicitly designed to stay compatible across versions of the producing libraries
- caller-owned runtime diagnostics: tag payloads with the producing distribution versions, taken from
  the reported `E`, so that a load failure names the edge, the type and both versions
- optionally, a planning-time warning on major-version skew across an edge

## Generalising beyond tasks: out-of-process plugins

A second motivating caller has the same core problem. An application hosting out-of-process plugins
(process-per-plugin, such as Forecast-in-a-Box) faces conflicting plugin dependencies. For it this is
primarily a soundness and capability issue; live plugin updates without restarting the host arrive as
a side effect.

| Concern | Cascade task execution | Out-of-process plugin host |
|---|---|---|
| Shared (~80%) | normalising `C`, conflict bucketing, resolution cache, lazy / prebuilt materialisation, serve / extend / switch, pre-warming, reporting `E` | same |
| Process lifecycle | distributed executor and workers | local plugin host with lazy start and idle shutdown |
| Data / IPC | shm and GPU data plane | local RPC with a versioned wire protocol |
| Grouping bias | tasks group maximally | isolation taint / group per plugin, or per compatible plugin group |

Setting an isolation group per plugin lets the host application stay plugin-free, at the price of a
versioned RPC protocol and the need to measure interactive validation latency.

- Reviewer Note: this section is a bit confusing -- does it even belong here?

## Implementation strategy and staged rollout

The Environment Manager can be implemented initially as a self-contained internal module inside
`earthkit-workflows`, with narrow dependencies (standard packaging metadata and `uv`) and no coupling
to cascade's scheduler or comms, or to any host application. Process lifecycle, IPC, payload tagging
and edge-aware diagnostics stay in callers. That keeps the boundary clean enough to extract into a
standalone library later if warranted.

**Stage 1 (small, high value).**

- job-level hard base constraints
- internal resolution cache keyed by normalised requirement set, constraints, Python version and
  platform
- scheduler environment-distance preference (serve, then extend, then restart), plus additive pinned
  extension on live workers; along the way fix the extras handling in `packages.py:531-536` and the
  `VENV_CACHE` inconsistency at `setup.py:262`
- structured pinned `E` reported in job results
- caller-owned runtime serde diagnostics

**Stage 2 (grouping, sharing, pre-warming).**

- upfront optimistic locking and heuristic conflict bucketing (`uv.lock`)
- immutable read-only prebuilt group venvs per host or on shared storage, coexisting with
  worker-local additive extension
- worker taint support
- pre-warm API for external triggers (plugin install, checkpoint download, offline HPC staging)
- optional planning-time major-version warning

## Open questions

1. Lock and cache format (`uv.lock`, per-group `pylock.<name>.toml`, or plain pinned lists), and
   whether remote HPC workers may assume `uv` is installed.
2. Prebuilt read-only venv vs lazy worker extension: decide by measurement (grouping time, install
   from a warm `uv` cache, restart plus heavy import cost, disk footprint).
3. Platform-specific direct wheel URLs in data-defined constraints (for example model checkpoints),
   and early rejection on mismatched targets.
4. Default policy across jobs: strict-pinned or loose `E |= C`.
5. Taint semantics and granularity: what declares a taint, and which tasks conflict.
6. Eviction and garbage collection for prebuilt venvs and wheel caches on shared and local storage.

## Brief Thoughts (Vojta)
- My biggest concern with this proposal overal is that it seems to ignore the computation cost
  of resolving `E |= C` and where in spacetime it would happen. We pay it currently at the latest
  possible time on the worker because there it has to be paid anyway. Doing it during preschedule
  is combinatorially explosive (we don't know the assignemnt), during assign it degrades latency.
  - Evaluating `E |= C` is reliably fast when all elements of C are already present in E. If that
    will be the dominant case for a particular Graph, it suggest that there is not much advantage
    to gain by smart scheduling, ie, the source-close nodes dominate the environment resolution.
    It is only when sink-close nodes have a flipping power over E via their C's when the
    environment scheduling matters.
- Given how coupled the Anemoi stack currently is, we tend to have one big task at the beginning
  with torch dependency, and then subsequent tasks adding nothing big and being compatible by it
  by virtue of anemoi dependency included -- so I would say "due to current graphs, priority low".
  - In particular, this is the "source-close nodes dominate" from previous point.
- Concerns aside, there are many good ideas here that we should work on further. I like the most:
  - Warming uv cache, precreating venvs to fit the expected task -- this can overlap with waiting
    on dataset transfer and other delays!
  - Scheduler issuing environmental commands in advance, eg resolving for the whole TaskSequence
    at once
  - Reducing specifier sets to a few known in advance and pre-computing `E |= C` semi-manually
    (conceptually the same thing as `profile` of the run), allowing scheduler to make fast and
    confident decisions during `assign`
    - This is actually natural -- in the FIAB case, the C is determined by the block graph, which
      has another advantage of being small (ten-ish nodes). In principle, we could create a lock
      per block (either by the block author or at graph compile time). This could be done either
      naively (evaluate each block in isolation) which risks lower compatibility than theoretically
      possible, or smartly (lookahead in the whole block graph, multiple solutions) which would
      be optimal but perhaps more fitting to profile-like information, not compute-on-every-compile.
      We could then extend the job request with venv hint structure, where there would be top
      level locks and each task would point to one such. Cascade would then precreate venvs on
      every worker and keep them frozen during worker's lifetime. Alternatively, if we don't want
      the FIAB block design to seep into Cascade, we could do the calculation at Cascade, recovering
      the structure by calculating number of unique C's over the task graph (for block-derived task
      graph, this recovers perfectly, but works for some other non-block task graphs as well).
      To state explicitly -- the three biggest advantages of this approach is low problem size (block
      graph), no extra scheduler work at all, frozen pre-created venvs.
