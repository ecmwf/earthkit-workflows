# earthkit-workflows documentation

earthkit-workflows is the declarative library for building task graphs in this repository, executed by Cascade (see `../cascade`).

## Documents

| Document | Content |
| --- | --- |
| [introduction.md](./introduction.md) | Introduction to the fluent api: read when you are about to write your first workflow |
| [integration.md](./integration.md) | Overview for developers when building on top of earthkit.workflows |
| [qubed.rst](./qubed.rst) | Specific tutorials for Qubed and expanding actions across dimensions |
| [ensemble_percentiles.ipynb](./ensemble_percentiles.ipynb), [examples/](./examples/) | More example notebooks and scripts |

`integration.md` should be kept in sync with any change of the integration contract it lists.

## Documents bundled in the wheel

`integration.md` is also shipped inside the `earthkit.workflows` package, so that developers and coding agents of downstream projects can read it from the installed venv, matching the installed version.
This is implemented by the symlink `src/earthkit/workflows/integration.md` pointing to the file in this directory, which is declared as package data in `pyproject.toml`.
The build dereferences the symlink, so the wheel and sdist contain a regular file, and editable installs see the file through the symlink in `src/`.
Edit the file in this directory, not the symlink.
In an editable install the package directory is in `src/` rather than in `site-packages`, hence locate the file via the import system rather than via a fixed `site-packages` path.

A downstream project can point its developers and agents to this file, eg, by adding to its `AGENTS.md`:

```markdown
* this project depends on `earthkit-workflows` for declaring task graphs. Before inspecting its code, read the `integration.md` file in the package directory of `earthkit.workflows`, found with `python -c "import earthkit.workflows, os; print(os.path.dirname(earthkit.workflows.__file__))"` run in the project venv, eg `.venv/lib/python3.X/site-packages/earthkit/workflows/integration.md` for a regular install. Execution is delegated to `cascade`, documented likewise in its package directory
```
