This document describes best practices and decisions pertaining to the development of the `cascade` module, ie, `src/cascade` in this repository.
Keep in mind whenever making code changes.
It is to be understood as guidance on top of the tooling (type checker, linters, tests): only a small part is enforced automatically, the rest relies on the developer following it.

# General
* tests are separated into unit tests in `tests/cascade` which are quick to run with mocks, and `integration_tests` which are heavyweight multi-process tests
  * **caveat**: there are some heavyweight multi-process tests in `tests/cascade`. They are in the process of being moved to `integration_tests`, do not add any further such
  * when adding new functionality, try to add a minimum coverage by unit tests. Only add an integration test when it adds a substantially novel functionality
* project is managed by `uv`. Utilize that for running any python-related subcommands like `uv run pytest` or `uv run ty`
  * keep the pyproject.toml in sync with uv.lock. When you add a new dependency or update a constraint in pyproject, run the corresponding `uv lock` command
* utilize `just` for command running. `just val` is the "all typechecking and testing". Always run this prior to a commit, and also utilize pre-commit with prek
  * during development, utilize granular validation: first run type checking, then unit tests for the code you have created or changed, then the baseline integration test scenario
  * don't change formatting on a whim. When you notice a bug or breach of guidelines that is not related to or affecting your current task, do not fix it, but instead make a note of it by appending to the file `docs/cascade/development/vent.md`
* if you need to consult CI/CD pipelines, check GitHub Actions workflows in `.github/workflows/`. However, for regular work, relying on `justfile` is enough as the CI/CD mostly calls it as well.

# Common Code Guidelines
* always use type annotations. The type checker enforces it where annotations are present, so they must be present and honest
  * when a package has insufficient typing coverage (like sqlalchemy), or `ty` is not powerful enough to express a correct type, use a `ty:ignore` comment at the offending line
  * use `typing.cast` when the code logic is implicitly erasing the type information
  * do not use annotation-as-string unless necessary, that is, prefer `f: TypeExpression` instead of `f: "TypeExpression"`
* contracts and interfaces are captured by pydantic models or dataclasses; minimize usage of `kwargs` and other loosely typed patterns. Choose as follows:
  * does the object cross a boundary to a non-Cascade party (other language, external client, persisted json)?
    * yes: use pydantic, for the json serde
      * use `CascadeBaseModel` from `cascade.low.func` instead of `pydantic.BaseModel` directly. It sets `extra="forbid"` to catch misconfigured constructors early
      * only if the model requires dynamic field handling (e.g., `extra="allow"` for JSON Schema types), use another base and mark the reason clearly with a comment
    * no, including communication between Cascade spawned processes (say, Controller and Executor, even across hosts): use a dataclass, with custom serde. This path aims to be performant, hence no Pydantic+json
      * use `@dataclass(frozen=True, eq=True, slots=True)` for best type checker support: it provides immutability, hashability, and memory efficiency via slots. `eq=True` is set explicitly, despite being the default, for clarity
      * do not use NamedTuples or hand-written `__slots__` classes unless there is a very good reason
  * in either case, keep the objects plain, stateless, frozen, without functions, as we often serialize them over to other python processes or different languages
    * a few methods providing convenience views, ser/de, validation or conversion are fine. The point is to keep the codebase functional and data-oriented rather than object-oriented
* when using a primitive type in a semantically restricted context, utilize `typing.NewType`. For example, don't do `user_id: str` but `UserId = typing.NewType("UserId", str); user_id: UserId`, because not every string is a valid UserId. This prevents a mixture of ids and gives a stronger type validity
* use comments sparingly, for non-obvious code only. Add docstrings to functions called from other modules only. When adding a docstring, use compact style: don't separate out Args and Returns, describe everything in one or two paragraphs
  * when making a code change, do not refer to the previous state in the docstring or the comment. In other words, do not put in texts like "this function replaces the original function". This belongs in the commit message, not in the code
* all imports belong at the top level of the file. Don't import inside function definitions unless necessitated by runtime, and in that case, always add an explanatory comment at the site
* don't alias in imports unless there is a name collision, or unless it is a standard shortcut: `datetime as dt`, `multiprocessing as mp`, `numpy as np`, `xarray as xr`, `earthkit.data as ekd`
* never use python keywords and builtins as variable names. For example, don't use `id`, prefer `id_<something>` or `id_`

# High Level Code Organization and Placement
There are strong expectations on hierarchy and allowed imports between `cascade` submodules. Do not breach these even if it causes no runtime issue or circularity.
In detail:
- standalone modules must not depend on any other module, and other modules may depend on them only through their `.api` or `.client` submodules:
  - `shm` for shared memory management,
  - `ygg` for zmq communication,
- utility modules can be freely depended on by any non-standalone module, they provide common functionality and contracts:
  - `low` for base classes for contracts, structural and functional utilities,
  - `deployment` for logging and tools; depends on `low`
- component modules often have some sort of entrypoint: `scheduler`, `controller`, `executor`, `gateway`
  - *note*: ideally, we would like to minimize dependencies between them to only APIs and contract classes, but we are far from there at the moment
  - `controller` depends on `executor` and `scheduler`, which both depend on nothing else
  - `gateway` depends on `controller` and `executor`

# Cross-Process Compatibility
There is a lot of communication between processes which reside possibly on different hosts, including different platforms.
The core assumption, enforced by Gateway, is that they all come from the same version (same _commit_) of this repo. Hence we don't need any backward/forward compatibility or versioning in the messages.

Similarly, clients of the Gateway are responsible for using, on their own, the exact same version of `gateway.api`, without the `gateway` providing any discovery support. Most expectedly, the clients have _spawned_ the gateway themselves.

# Performance Considerations
Performance is critical in Cascade: the system must cause as little overhead as possible on top of the executed workflows.
- Be very careful with blocking work. The whole system is message driven using ZMQ, never waiting on explicit acks or remote procedure finishes. All functions are `sync`, but the design is effectively asynchronous as we send and `poll` with bounded intervals all over the place.
  - However, message delivery must be reliable, and the `ygg` layer takes care of that. When sending a message, consider that it may take a long time to deliver and process.
  - I/O is the typical blocking bottleneck, hence we distinguish a message lane and a data lane in `ygg`, mirrored by the split of the Executor's data manager.
- Heavy work should be done in advance, while waiting for other things, for example:
  - calculating the pre-schedule at the Job's start is CPU-intensive, and thus is done while waiting for Executors to report to the Controller,
  - `pip` installs are done eagerly, while waiting for datasets to arrive.
- Keep ZMQ communication minimal, in terms of both the number of messages and individual message size.

However, no performance gain is worth decreased safety and soundness of the system.

# Error Handling
Exceptions raised inside Cascade are often propagated outside of Cascade to the user who submitted a job. We keep a simple contract, defined in `cascade.low.exceptions`:
 - CascadeInfrastructureError: underlying infrastructure problem, such as os exceptions, network exceptions, lack of memory in shm, etc. This suggests that a re-run, perhaps with a different configuration (allocated memory, chunking size, ...), may help.
 - CascadeInternalError: code has reached an unexpected state, such as encountering an unexpected enum value, an internal invariant not upheld, etc. This suggests a programmer error. Neither a re-run nor a change of user config is likely to help, and instead an upgrade of the cascade library must happen.
 - CascadeUserError: user code problem. Cascade is a runner of user-provided functions, and we may encounter issues originating from that code. Errors of this kind suggest the user must change their code or configuration first.

There are general purpose catches in the code that convert any non-Cascade error that leaks through to a Cascade error. Never disrupt these mechanisms.
Also, it is imperative that errors are correctly serialized and propagated across hosts, eg, an Executor failure needs to propagate to the Controller, and then to the Gateway, without (fundamental) information loss.

When raising an error yourself, raise one of the classes above if you have the necessary context to decide. If not, it is better to let the general purpose handler deal with it.
Similarly, when invoking 3rd party code that can raise, catch known cases and map them yourself if you have the context to decide or to add information.
We often do `try: ...; except Exception as e: logger.exception; raise <better class> from None`. We want the stack trace logged, but not propagated, assuming all the context is compacted into the class itself (hence the `None`).
