# earthkit-workflows integration guide

This document is for developers (and coding agents) of downstream projects that use `earthkit.workflows` to declare task graphs.
Read it before inspecting the code: it gives the overall model, the typical path from a declaration to an executed job, and which modules form the integration contract.

In an installed `earthkit-workflows` wheel, this file is part of the `earthkit.workflows` package, ie, in the directory given by `python -c "import earthkit.workflows, os; print(os.path.dirname(earthkit.workflows.__file__))"`.
Execution is delegated to Cascade, a separate engine shipped in the same wheel as the `cascade` package, with its own `integration.md` and `architecture.md` in its package directory.

## Model

- **Graph**: a DAG of nodes, represented by the list of its sinks. Nodes hold a payload (a callable, a fully qualified callable name, or a ready Cascade task), possibly multiple named outputs, inputs referring to outputs of other nodes, and metadata.
- **Action**: the fluent, declarative layer above the graph. An action holds a labelled, multi-dimensional array of nodes (built on xarray, with optional named branches), and each operation (`map`, `reduce`, `broadcast`, `expand`, `join`, `select`, arithmetic and statistics, ...) returns a new action with new nodes appended. The dimensions and coordinates are a construction-time concept only, they do not exist in the resulting graph.
- **Backends**: the generic operations of actions (eg `mean`, `add`, `concatenate`) are dispatched at execution time to a backend chosen by the type of the data, such as xarray, array-api arrays, earthkit-data field lists or dicts. Additional backends can be registered.
- **Metadata**: each node carries requirements (pip packages, GPU need), artifacts, and builder information (eg the originating block and a display name). It can be set per call, by marking the callable, or by a context manager applying to all nodes created within it.

## From declaration to execution

1. **Declare** sources with `fluent.from_source`, chain operations on the resulting action, and obtain the graph with `.graph()`. Lower-level graphs can also be assembled or transformed directly with the `graph` module.
2. **Transform** the graph if needed, with the utilities of the `graph` module: deduplication of identical nodes, fusing, expansion, splitting, renaming, (de)serialisation, visualisation.
3. **Compile** the graph into a Cascade `JobInstance` with `compilers.graph2job`. Task ids are derived from the node names.
4. **Declare outputs** on the job instance (`ext_outputs`), as compilation does not set any. Without them, the job runs but delivers no results.
5. **Execute** via Cascade, either locally or through a Cascade gateway. See the `integration.md` of the `cascade` package.

## Integration surface

| Module | Role |
| --- | --- |
| `earthkit.workflows.fluent` | Actions, sources, merging, and the node metadata context manager |
| `earthkit.workflows.graph` | Graph and node model, graph transformations, (de)serialisation |
| `earthkit.workflows.compilers` | Compilation of a graph into an execution engine job, currently only Cascade |
| `earthkit.workflows.metadata` | Node metadata models: requirements, artifacts, builder metadata |
| `earthkit.workflows.mark` | Decorators attaching execution requirements to callables |
| `earthkit.workflows.decorators` | Turning a function into a reusable Cascade task |
| `earthkit.workflows.backends` | Backend registration and dispatch by data type |
| `earthkit.workflows.plugins` | Namespace package for third-party plugin packages |

The remaining modules, such as `adapters`, `nodetree` and the qubed integration, support the above and are not intended to be imported directly.

## Behaviours to know

- **The graph is executed out of process.** Payload callables are cloudpickled into the Cascade job and run in separate worker processes, possibly on other hosts and in other venvs. They must be picklable and must not rely on state of the declaring process, and the packages they need must be declared as requirements.
- **Node names matter.** They become Cascade task ids, which in turn identify results. Nodes from the fluent api get generated names, derived from the payload and the input names, so downstream code that needs to map results back should keep its own mapping from nodes to names.
- **Identical subgraphs are not merged automatically.** Use the deduplication utility of the `graph` module before compilation when the declaration may produce duplicates.
- **Backend dispatch is by type at runtime.** An operation on a type without a registered backend fails only when the job executes, not at declaration.
- **The Cascade dependency is in-wheel.** `earthkit.workflows` imports `cascade.low.core` for the task model; the two are versioned together.

## Where to look next

- **Module and function docstrings.** They are authoritative over this document when they differ.
- **The `cascade` package documents**, `integration.md` and `architecture.md` in its package directory.
- **Repository docs**, at `https://github.com/ecmwf/earthkit-workflows/tree/<version>/docs/earthkit-workflows`: an introduction to the fluent api and example notebooks.
