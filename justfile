# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

# this makes all the commands here use the local venv
set dotenv-path := ".env"

val:
    uv run ty check
    just val-scripts
    uv run pytest -n8 tests
val-scripts:
    #!/usr/bin/env bash
    set -euo pipefail
    # pep723 scripts are excluded from the plain `ty check` (see pyproject.toml) and checked here in an env with their own dependencies
    git ls-files '*.py' | while read -r f; do
        grep -q '^# /// script' "$f" || continue
        req="$(mktemp)"
        uv export --script "$f" --no-hashes > "$req"
        # ty does not follow the .pth indirection uv uses for --with packages, so pass the paths explicitly
        uv run --with-requirements "$req" python -c 'import subprocess, sys; raise SystemExit(subprocess.call(["ty", "check", "--extra-search-path=src", *(f"--extra-search-path={p}" for p in sys.path if p.endswith("site-packages")), sys.argv[1]]))' "$f"
        rm -f "$req"
    done
fmt:
    uv run prek --all-files
integration testCase deploymentKind:
    #!/usr/bin/env bash
    set -euo pipefail
    repo_root="$PWD"
    cd "$repo_root/integration_tests/deployments/{{deploymentKind}}"
    ./start.sh
    trap 'cd "$repo_root/integration_tests/deployments/{{deploymentKind}}" && ./stop.sh' EXIT
    cd "$repo_root/integration_tests"
    uv run --with-editable integration_tests_runtime python harness.py {{testCase}} {{deploymentKind}}
build:
    uv build
