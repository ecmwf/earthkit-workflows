# Cascade documentation

Cascade is the distributed workflow engine in this repository.
This directory documents it for four personas:

- **Operator** deploys, configures and monitors a Cascade installation.
- **Developer** contributes to the core Cascade codebase.
- **User** authors jobs that run on Cascade.
- **Integrator** develops a downstream project which submits jobs to Cascade and consumes their results, possibly with the help of coding agents.

## Operator persona

The Operator provisions the infrastructure (hosts, Slurm partitions, shared filesystems, network), deploys the Cascade processes onto it, configures and tunes them, and monitors the jobs being executed.
The Operator is not actively developing Cascade and is not expected to be familiar with the code.
They do understand the overall architecture and runtime behaviour (as described in `architecture.md`) and the configurable surfaces (CLI parameters, environment variables, infrastructure assumptions).
They are capable of troubleshooting known errors stemming from bad configuration or transient infrastructure failures, such as unreachable hosts, exhausted shared memory or a missing binary.
Errors stemming from bugs in Cascade itself, or from the user code of a job, are out of scope: the Operator identifies them as such and hands them over to Developers or Users respectively.

## Documents

| Document | Operator | Developer | User | Integrator |
| --- | --- | --- | --- | --- |
| [architecture.md](./architecture.md) | read | read | read | read |
| [integration.md](./integration.md) | skim | read | skim | read |
| [operator/deployment.md](./operator/deployment.md) | read | skim | - | - |
| [operator/deploymentSinglehost.md](./operator/deploymentSinglehost.md) | read | read | - | - |
| [operator/deploymentSlurm.md](./operator/deploymentSlurm.md) | read | skim | - | - |
| [operator/configuration.md](./operator/configuration.md) | read | skim | - | - |
| [operator/telemetry.md](./operator/telemetry.md) | read | skim | - | - |
| [operator/troubleshooting.md](./operator/troubleshooting.md) | read | skim | - | - |
| [developer/guideline.md](./developer/guideline.md) | - | read | - | - |
| [developer/changeSpecs/](./developer/changeSpecs/) | - | read | - | - |
| [tutorials/jobBuilding/](./tutorials/jobBuilding/readme.md) | - | - | read | - |

* `architecture.md` covers both the system structure and the core design features, and should be read in full by everybody.
* `integration.md` is the entrypoint for Integrators: the lifecycle of a job as seen from outside, the modules forming the integration contract, and behaviours to know. It refers to `architecture.md` for the internals, and should be kept in sync with any change of the gateway api or of the job model.
* `operator/` holds the Operator guidelines. Start with `deployment.md`, which links the deployment-specific documents, then `configuration.md` and `troubleshooting.md`.
* *TODO*: we are missing Developer onboarding journey
* *TODO*: our user tutorials are suboptimal, we lack any troubleshooting/debugging tutorials
* `developer/vent.md` collects issues noticed in passing during development.
* `developer/changeSpecs/` holds loose design proposals and may contain ideas that are not planned.

## Documents bundled in the wheel

`integration.md` and `architecture.md` are also shipped inside the `cascade` package, so that Integrators and their coding agents can read them from the installed venv, matching the installed version.
This is implemented by symlinks `src/cascade/integration.md` and `src/cascade/architecture.md` pointing to the files in this directory, which are declared as package data in `pyproject.toml`.
The build dereferences the symlinks, so the wheel and sdist contain regular files, and editable installs see the files through the symlinks in `src/`.
Edit the files in this directory, not the symlinks.
In an editable install the package directory is in `src/` rather than in `site-packages`, hence locate the files via the import system rather than via a fixed `site-packages` path.

A downstream project can point its developers and agents to these files, eg, by adding to its `AGENTS.md`:

```markdown
* this project depends on `earthkit-workflows`, which contains the `cascade` workflow engine and the `earthkit.workflows` graph declaration library. Before inspecting their code, read the `integration.md` file in the package directory of each, and `architecture.md` next to the one of `cascade`. Find the package directories with `python -c "import cascade, earthkit.workflows, os; print(os.path.dirname(cascade.__file__), os.path.dirname(earthkit.workflows.__file__))"` run in the project venv, eg `.venv/lib/python3.X/site-packages/cascade/integration.md` for a regular install
```
