# Job building tutorial

The objective of this tutorial is to build sufficient understanding of Cascade for authoring jobs, starting with the low level interface and ending with an `earthkit-workflows`-like abstraction.
The tutorial job generates dummy data, projects out one variable, and calculates its mean over time.

Run each script from this directory, for example `uv run python t01_low.py`, as the scripts import each other by file name.
Each runnable script executes its job locally and prints the result.

| File | Content |
| --- | --- |
| `t00_generate.py` | Helper: generates a small dummy dataset. Not meant to be read closely |
| `t00_execute.py` | Helper: submits a job to a local Cascade run. Not meant to be read closely |
| `t01_low.py` | The job built with the lowest level interface. Verbose on purpose, it exposes all the available toggles |
| `t02_builders.py` | The same job with `JobBuilder` and `TaskBuilder`, which derive schemata and provide defaults |
| `t03_custom.py` | A small custom framework that expands whole subgraphs, motivating the abstraction level of `earthkit-workflows`. Ends with exercises |

Read `t01` to understand what a job is, but expect to write `t02`-style code in practice.
`t03` shows how to build your own abstractions, and is the bridge to the `ekw.fluent` module of `earthkit-workflows`.
