This document describes best practices and desicions pertaining to the development of the `cascade` module, ie, `src/cascade` in this repository.
Keep in mind whenever making code changes.

# General
* tests are separated into unit tests in `tests/cascade` which are quick to run with mocks, and `integration_tests` which are heavyweight multi-process tests
  * **caveat**: there are some heavyweight multi-process tests -- they are in the process of being moved to `integration_tests`, do not add any further such
  * when adding new functionality, try to add a minimum coverage by unit tests. Only add an integration test when it adds a substantially novel functionality
* project is managed by `uv` -- utilize that for running any python-related subcommands like `uv run pytest` or `uv run ty`
  * keep the pyproject.toml in sync with uv.lock -- when you add a new dependency or update a constraint in pyproject, run the corresponding `uv lock` command
* utilize `just` for command running -- `just val` is the "all typechecking and testing". Always run this prior to a commit, as well as utilizing pre-commit with prek
  * during development, utilize granular validation -- first, run type checking, then unit tests for the code you have created or changed, then the baseline integration test scenario
  * don't change formatting on a whim. When you notice a bug or breach of guidelines that is not related or affecting your current task, do not fix it, but instead make a note of it by append to the file `docs/cascade/development/vent.md`
* if you need to consult CI/CD pipelines, check GitHub Actions workflows in `.github/workflows/`. However, for regular work, relying on `justfile` is enough as the CI/CD mostly call it as well.

# Common Code Guidelines
* always use type annotations -- it is enforced
  * when working with a package with insufficient typing coverage like sqlalchemy, use `ty:ignore` comment
  * when `ty` is not powerful enough, use `ty:ignore `
  * use `typing.cast` when the code logic is implicitly erasing the type information
  * do not use annotation-as-string unless necessary -- that is, prefer `f: TypeExpression` instead of `f: "TypeExpression"`
* prioritize using pydantic BaseModel or dataclasses.dataclass object for capturing contracts and interfaces; try to minimize usage of `kwargs` and other loosely typed patterns
  * if an object would cross language/host boundaries go with pydantic to have json serde, otherwise dataclass. Do not use NamedTuples or slotted class unless very good reason
    * communication between Cascade spawned procesess (say, between Controller and Executor) aims to be performant, hence custom serde of dataclasses instead of Pydantic+json
  * when using pydantic, use `CascadeBaseModel` from `cascade.low.func` instead of `pydantic.BaseModel` directly, unless the model requires dynamic field handling (e.g., `extra="allow"` for JSON Schema types). These base models set `extra="forbid"` to catch misconfigured constructors early. If you need the dynamic model handling, mark it clearly with a comment.
  * ideally keep them plain, stateless, frozen, without functions -- we end up serializing those objects often over to other python processes or different languages
    * having a few methods that provide convenience views, ser/de, validation, conversion does not necessarilly hurt -- its primarily about keeping the codebase generally functional and data-oriented rather than object-oriented.
  * for simple immutable data transfer objects, use `@dataclass(frozen=True, eq=True, slots=True)` directly for best type checker support -- provides immutability, hashability, and memory efficiency via slots. We set `eq=True` explicitly, despite being a default, for clarity.
  * when using a primitive type in a semantically restricted context, utilize typing.NewType -- for example, dont do `user_id: str` but `UserId = typing.NewType("UserId", str); user_id: UserId`, because not every string is a valid UserId. This prevents a mixture of ids and gives a stronger type validity
* use comments sparingly, for non-obvious code only. Add docstrings to functions called from other modules only. When adding docstring, use compact style -- dont separate out Args and Returns, describe everything in one or two paragraphs. Do not make two spaces after a dot.
  * when making a code change, do not refer to the previous state in the docstring or the comment. In other words, do not put to docstring texts like "this function replaces the original function". This belongs to commit message, not to the code!
* all imports belong to top level of the file, dont import inside function definitions unless necessiated by runtime (and in that case, always add explanatory comment at the site)
* dont alias in imports unless there is a name collision, or unless its a standard shortcut: `datetime as dt`, `multiprocessing as mp`, `numpy as np`, `xarray as xr`, `earthkit.data as ekd`
* never use python keywords and builtins as variable names -- for example, don't use `id` variable, prefer `id_<something>` or `id_`

# High Level Code Organization and Placement
There are strong expectations on hierarchy and allowed imports between `cascade` submodules, do not breach these even if it causes no runtime issue or circularity.
In detail:
- standalone modules -- these must not denpend on any other module, and other modules in here can depend only on their `.api` or `.client` submodules:
  - `shm` for shared memory management,
  - `ygg` for zmq communication,
- utility modules -- they can be freely depended on by other modules (except for standalone), they provide some common functionality and contracts
  - `low` -- base classes for contracts, structural and functional utilities,
  - `deployment` -- logging and tools; depends on `low`
- component modules -- they often have some sort of entrypoint: `scheduler`, `controller`, `executor`, `gateway`
  - *note*: ideally, we would like to minimize dependencies between them to only APIs and contract classes, but we are far from there at the moment
  - `controller` depends on `executor` and `scheduler`, which both depend on nothing else
  - `gateway` depends on `controller` and `executor`

# Cross-Process Compatibility
There is a lot of communication between processes which reside possibly on different hosts, including different platforms.
Core assumption, enforced by Gateway, is that they all come from the same version (same _commit_) of this repo, hence we don't need to have any backward/forward compatibility or versioning in the messages.

Similarly, clients of the Gateway are responsible for using, on their own, the exact same version of `gateway.api`, without the `gateway` providing any discovery support (most expectedly it is that the clients have _spawned_ the gateway themselves).

# Performance Considerations
Performance is critical in Cascade -- the system must cause as little overhead on top of the executed workflows.
- Be very careful with blocking work -- the whole system is message driven using ZMQ, never waiting on explicit acks or remote proceduce finishes. All functions are `sync`, but design is effectively asynchronous as we send and `poll` with bounded intervals all over the place.
  - However, message delivery must be reliable -- the `ygg` layer takes care of that. When sending a message, consider it may take long time to deliver and process.
  - I/O is the typical blocking bottleneck -- hence why we distinguish message lane and data lane in `ygg`, mirrored by the split of Executor's data manager.
- Heavy work should be done in advance, when waiting for other things, for example:
  - Calculating pre-schedule at the Job's start is CPU-intensive, and thus is done while waiting for Executors to report to the Controller,
  - `pip` installs are done eagerly, while waiting for datasets to arrive.
- Pay attention to ZMQ communication being minimal -- in terms of the amount of messages and individual message size.

However, no performance gain is worth decreased safety and soundness of the system.

# Error Handling
Exceptions raised inside Cascade are often propagated outside of Cascade to the user who submitted a job. We keep a simple contract, defined in `cascade.low.exceptions`:
 - CascadeInfrastructureError -- underlying infrastructure problem -- os exceptions, network exceptions, lack of memory in shm, etc. This suggests that a re-run, perhaps with a different configuration (allocated memory, chunking size, ...), may help.
 - CascadeInternalError -- code has reached an unexpected state, such as encountering unexpected enum value, internal invariant not upheld, etc. This suggests a programmer error. Neither re-run, nor change of user config, are likely to help, and instead upgrade of the cascade library must happen.
 - CascadeUserError -- user code problem -- cascade is a runner of user-provided functions, and we may encounter issues originating from that code. Errors of this kind suggest the user must change their code or configuration first.

There are general purpose catches in the code that convert any non-Cascade error that leaks through to Cascade error -- never disrupt these mechanisms.
Also, it is imperative that errors are correctly serialized and propagated across hosts, eg, Executor failure needs to propagate to Controller, and then to Gateway, without (fundamental) information loss.

When raising an error yourself, consider raising one of the classes above, assuming you have the necessary context to decide -- but if not, it is better to let the general purpose handler to deal with it. 
Similarly, when invoking 3rd party code that can raise, consider catching known cases and mapping yourself, assuming you have the context to decide or to add any information.
We often do `try: ...; except Exception as e: logger.exception; raise <better class> from None` -- we want the stack trace logged, but possibly not propagated assumin all the context is compacted into the class itself (hence the `None`).
