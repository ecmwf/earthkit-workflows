# Repository and Organization
This repository consists of one package with two loosely coupled submodules:
 * Cascade the workflow engine,
 * earthkit-workflows declaratory language that depends on Cascade.
Ideally, you will work in one at the time in a single PR, or when a PR touches both, it will be minimal, contract-changing only.

When developing Cascade, you *must* consult:
1. docs/cascade/architecture.md for a brief overiew of the system,
2. docs/cascade/developer/guideline.md for best practices and design requirements.

When developing earthkit-workflows, follow best pythonic practices.

The `integration.md` files in docs/cascade and docs/earthkit-workflows are bundled in the wheel (via symlinks in src/, see the respective README.md) for downstream projects.
When changing the integration contract they describe (gateway api, job model, public modules, observable behaviour), update them accordingly.

# General
* always use `uv`, not plain `python` -- the codebase integrates with `uv` heavily and you'll get interpreter confusions etc if you avoid it
* do not use fancy unicode or emoji characters when writing text/markdown files, commit messages, comments, or docstring
* keep docstrings to a plain statement of current behaviour/contract; avoid trailing "so that" / "instead of" / "rather than" / "as before" explanatory clauses that explain why the behaviour matters to callers or contrast it with some other (hypothetical or historical) behaviour
* do not use double space after `.` when writing comments and doc strings
* when asked to fetch PR review comments, use the GitHub GraphQL API to fetch only **unresolved** threads:
  ```bash
  gh api graphql -f query='
  {
    repository(owner: "ecmwf", name: "earthkit-workflows") {
      pullRequest(number: PR_NUMBER) {
        reviewThreads(first: 50) {
          nodes {
            isResolved
            comments(first: 1) {
              nodes { path line originalLine body }
            }
          }
        }
      }
    }
  }' | jq -r '.data.repository.pullRequest.reviewThreads.nodes[] | select(.isResolved == false) | "File: \(.comments.nodes[0].path)\nLine: \(.comments.nodes[0].line // .comments.nodes[0].originalLine)\nComment: \(.comments.nodes[0].body)\n---"'
  ```
  This provides the actual inline review comments which `gh pr view` doesn't show properly, and filters out resolved threads
