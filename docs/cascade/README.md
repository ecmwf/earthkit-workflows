# Cascade documentation

Cascade is the distributed workflow engine in this repository.
This directory documents it for three personas:

- **Operator** deploys, configures and monitors a Cascade installation.
- **Developer** contributes to the core Cascade codebase.
- **User** authors jobs that run on Cascade.

| Document | Operator | Developer | User |
| --- | --- | --- | --- |
| [architecture.md](./architecture.md) | read | read | read |
| [development/guideline.md](./development/guideline.md) | - | read | - |
| [development/changeSpecs/](./development/changeSpecs/) | - | read | - |
| [tutorials/jobBuilding/](./tutorials/jobBuilding/readme.md) | - | - | read |

* `architecture.md` covers both the system structure and the core design features, and should be read in full by everybody.
* *TODO*: we are missing Operator guidelines
* *TODO*: we are missing Developer onboarding journey
* *TODO*: our user tutorials are suboptimal, we lack any troubleshooting/debugging tutorials
* `development/vent.md` collects issues noticed in passing during development.
* `development/changeSpecs/` holds loose design proposals and may contain ideas that are not planned.
