# Cascade documentation

Cascade is the distributed workflow engine in this repository.
This directory documents it for three personas:

- **Operator** deploys, configures and monitors a Cascade installation.
- **Developer** contributes to the core Cascade codebase.
- **User** authors jobs that run on Cascade.

## Operator persona

The Operator provisions the infrastructure (hosts, Slurm partitions, shared filesystems, network), deploys the Cascade processes onto it, configures and tunes them, and monitors the jobs being executed.
The Operator is not actively developing Cascade and is not expected to be familiar with the code.
They do understand the overall architecture and runtime behaviour (as described in `architecture.md`) and the configurable surfaces (CLI parameters, environment variables, infrastructure assumptions).
They are capable of troubleshooting known errors stemming from bad configuration or transient infrastructure failures, such as unreachable hosts, exhausted shared memory or a missing binary.
Errors stemming from bugs in Cascade itself, or from the user code of a job, are out of scope: the Operator identifies them as such and hands them over to Developers or Users respectively.

## Documents

| Document | Operator | Developer | User |
| --- | --- | --- | --- |
| [architecture.md](./architecture.md) | read | read | read |
| [operator/deployment.md](./operator/deployment.md) | read | skim | - |
| [operator/deploymentSinglehost.md](./operator/deploymentSinglehost.md) | read | read | - |
| [operator/deploymentSlurm.md](./operator/deploymentSlurm.md) | read | skim | - |
| [operator/configuration.md](./operator/configuration.md) | read | skim | - |
| [operator/telemetry.md](./operator/telemetry.md) | read | skim | - |
| [operator/troubleshooting.md](./operator/troubleshooting.md) | read | skim | - |
| [developer/guideline.md](./developer/guideline.md) | - | read | - |
| [developer/changeSpecs/](./developer/changeSpecs/) | - | read | - |
| [tutorials/jobBuilding/](./tutorials/jobBuilding/readme.md) | - | - | read |

* `architecture.md` covers both the system structure and the core design features, and should be read in full by everybody.
* `operator/` holds the Operator guidelines. Start with `deployment.md`, which links the deployment-specific documents, then `configuration.md` and `troubleshooting.md`.
* *TODO*: we are missing Developer onboarding journey
* *TODO*: our user tutorials are suboptimal, we lack any troubleshooting/debugging tutorials
* `developer/vent.md` collects issues noticed in passing during development.
* `developer/changeSpecs/` holds loose design proposals and may contain ideas that are not planned.
