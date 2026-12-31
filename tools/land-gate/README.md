# Land gate

Decides whether a PR to `main` can land without asking Laza.

| Tier | What | Where |
| --- | --- | --- |
| 0 | Build, tests, secrets, test integrity, size, risk, perf evidence | `land-gate` job in `.github/workflows/ci.yml` |
| 1 | LLM review of the diff | Run by the Eng Manager at landing time |
| 2 | Benchmark numbers for perf PRs | Run by the author on GPUs, outside Actions |

## Landing rule

- **`risk=low`, Tier 0 green, Tier 1 `pass`:** auto-land.
- **`risk=high`:** a one-line ask to Laza that lists what the PR touches.
- **Tier 0 red:** does not land.
- **`main` regresses after a land:** the Eng Manager lands a revert right away.

Use the job result for the exact head commit. The label can be stale, and anyone with write access can edit it.
A PR can also edit the job itself, so check that `git diff --name-only` shows no `.github/` path before an auto-land.

## Tier 0

| Check | Fails when |
| --- | --- |
| Build and tests | `lint` or `build-and-test` did not succeed |
| Secret scan | gitleaks finds a secret in any commit of the PR; `gitleaks:allow` comments are ignored |
| Tests kept | A test is deleted or renamed, newly ignored, skipped or put behind a `cfg`, or a threshold is loosened |
| Size | More than 400 code lines or 20 code files, or more than 1,000 lines in total |
| Perf evidence | A perf PR has no `Benchmark` heading followed by "before", "after" and at least two numbers |

A perf PR has the label `perf`, a title starting with "perf", or wording such as "faster", "speedup" or "tok/s" in its body.
After editing the title, body or labels, re-run the job.

### Size

Lines are added + deleted. Globs in `generated_allowlist.txt` count toward nothing. The 400-line and 20-file limits
also leave out tests and docs, but the 1,000-line cap includes them:

- **Tests:** anything under `tests/`, `*_test.rs`, `*_tests.rs`, `tests.rs`, `tools/land-gate/test_*.sh`, and lines
  inside a top-level `#[cfg(test)] mod x { .. }` block.
- **Docs:** `*.md`.

None of these exclusions apply to the secret scan or the test check.

### Risk

These never fail the job, but set `risk=high`:

- Any change to `.github/`, `tools/land-gate/`, `LICENSE*` or `.gitleaks*`, and any binary file.
- A `README*` line that claims a speedup.
- A new external crate: a registry or git dependency that is new to a `Cargo.toml` dependency table, or a crate or
  source that is new to `Cargo.lock`. `workspace = true` is looked up in the workspace manifest. Moving a dependency
  from a path to a registry or git source counts.

Path and workspace-internal crates, version bumps and new git revisions do not count. A crate that one member already
uses does count when another member, or another table such as `[dev-dependencies]`, starts to use it.

`main`'s copy of these scripts judges each PR, so a change to them takes effect only after it lands.

### What the test check cannot catch

- Assertions removed from, or rewritten inside, a test that stays.
- A bound that moves in a rewritten line. Only lines that are identical apart from their numbers are compared.
- A literal replaced by a constant, a bound on the left (`1e-3 > err`), a negated condition, or a bound inside a nested call.
- Changed expected values (`assert_eq!`), test inputs, fixtures and loop counts.
- A test deleted while another with the same name is added, a removed doctest, or a macro-generated test.

It can also be wrong the other way: a renamed test reads as deleted, and a raised limit in a test can be legitimate.
There is no override; Laza decides.

## Tier 1

The Eng Manager runs it only for `risk=low` PRs that passed Tier 0. Fill `review_prompt.md` with
`REVIEW_CHECKLIST.md`, the issue and the diff, and nothing else from the repository.
Use Laza's DeepSeek harness first, and escalate to Opus only on `fail` or `unsure`.

It does not run in Actions: GitHub runners cannot reach the harness on the local network, and adding an API key
secret is not approved.

## Run it locally

```bash
bash tools/land-gate/test_land_gate.sh
gh pr view <N> --json title,body,labels > /tmp/pr.json
GITLEAKS=/path/to/gitleaks tools/land-gate/gate.sh origin/main <head> /tmp/pr.json
```
