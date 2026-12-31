#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Unit tests for the land gate, on throwaway git repositories. Needs git, jq and awk; no gitleaks.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q .
git config user.name test
git config user.email test@example.com
export GITLEAKS=true  # stands in for gitleaks and always passes
passed=0 failed=0

commit() { rm -rf ./*; mkdir -p "$(dirname "$1")"; [ "$2" = DELETED ] || printf "%s\n" "$2" > "$1"; git add -A; git commit -q --allow-empty -m x; }
report() { if [ "$1" = ok ]; then passed=$((passed + 1)); else failed=$((failed + 1)); echo "FAILED: $2"; echo "$3"; fi; }
# tests <expected finding, or ""> <path> <before> <after>
tests() {
  commit "$2" "$3"; commit "$2" "$4"
  out="$("$here/check_tests.sh" HEAD~1 HEAD 2>&1)" && rc=0 || rc=$?
  if [ -z "$1" ]; then want=0; else want=1; fi
  if [ "$rc" = "$want" ] && [[ "$out" == *"$1"* ]]; then report ok; else report bad "[$1] $2: $3 => $4" "rc=$rc $out"; fi
}
# gate <expected text> <exit code> <path> <before> <after> [title] [body] [label]
gate() {
  commit "$3" "$4"; commit "$3" "$5"
  jq -n --arg t "${6:-fix: x}" --arg b "${7:-}" --arg l "${8:-bug}" '{title: $t, body: $b, labels: [{name: $l}]}' > .git/pr.json
  out="$("$here/gate.sh" HEAD~1 HEAD .git/pr.json 2>&1)" && rc=0 || rc=$?
  if [ "$rc" = "$2" ] && [[ "$out" == *"$1"* ]]; then report ok; else report bad "[$1] $3 ${6:-}" "rc=$rc $out"; fi
}

t=crates/a/src/x_tests.rs cu=csrc/sm70/tests/test_a.cu
two=$'#[test]\nfn a() {}\n#[tokio::test]\nasync fn b() {}'
tests "deleted test: fn b" $t "$two" $'#[test]\nfn a() {}'
tests "deleted test: fn a" $t "$two" "${two/'#[test]'/}"
tests "deleted test: fn a" $t "$two" "// ${two/$'\n'/$'\n// '}"
tests "deleted test: mod x_tests" crates/a/src/lib.rs $'#[cfg(test)]\nmod x_tests;' ''
tests "" $t "$two" $'#[tokio::test]\nasync fn b() {}\n#[test]\nfn a() {}\n#[test]\nfn c() {}'
tests "new #[ignore]: fn a" $t "$two" "${two/'#[test]'/$'#[test]\n#[ignore = "slow"]'}"
tests "new #[ignore]: fn a" $t "$two" "${two/'#[test]'/$'#[cfg_attr(miri, ignore)]\n#[test]'}"
tests "test now behind a cfg: fn a" $t "$two" "${two/'#[test]'/$'#[cfg(feature = "gpu")]\n#[test]'}"
tests "code compiled out" $t "$two" "#[cfg(any())]"$'\n'"$two"
tests "deleted test: native test_x" $cu $'bool test_x() {}\nok &= test_x();' $'bool test_x() {}\n// ok &= test_x();'
tests "deleted test file" csrc/sm70/tests/data.txt a DELETED
tests "tests skipped" run.sh 'cargo test' 'cargo test -- --skip slow'
tests "" run.sh 'x --skip-build' 'y --skip-build'

tests "loosened" $t 'assert!((x - 0.5).abs() < 1e-6);' 'assert!((x - 0.5).abs() < 1e-3);'
tests "" $t 'assert!((x - 0.5).abs() < 1e-3);' 'assert!((x - 0.7).abs() < 1e-6);'
tests "loosened" $t '    n < 1_000,' '    n < 2_000,'
tests "loosened" $t 'assert!(n >= 3);' 'assert!(n >= 2);'
tests "loosened" $t 'assert!(n < 3);' 'assert!(n <= 3);'
tests "" $t 'assert_eq!(n, 3, "n < 3");' 'assert_eq!(n, 4, "n < 4");'
tests "" $t 'for i in 0..n { if i > 3 {} }' 'for i in 0..n { if i > 4 {} }'
tests "loosened" $cu 'CHECK_TRUE(cos > 0.9999, "x");' 'CHECK_TRUE(cos > 0.999, "x");'
tests "loosened" $cu 'ok &= check_metrics(l, m, 0.9999, 5e-3);' 'ok &= check_metrics(l, m, 0.9999, 5e-2);'
tests "loosened" $cu 'if (err > 1e-3f) return false;' 'if (err > 1e-2f) return false;'
tests "loosened" crates/a/src/verify.rs 'const EXACT_TOL: f64 = 1e-4;' 'const EXACT_TOL: f64 = 1e-3;'
tests "" crates/a/src/lib.rs 'let ok = n < 100;' 'let ok = n < 200;'
tests "loosened" crates/a/src/lib.rs $'mod tests {\nassert!(n < 1);' $'mod tests {\nassert!(n < 2);'

gate "risk=low" 0 src/a.rs a b
gate "protected path: .github/w.yml" 0 .github/w.yml a b
gate "protected path: tools/land-gate/gate.sh" 0 tools/land-gate/gate.sh a b
gate "protected path: LICENSE" 0 LICENSE a b
gate "README performance claim" 0 README.md a 'Now 2x faster'
gate "risk=low" 0 README.md a 'Fix a typo'
gate "dev-dependencies.b" 0 c/Cargo.toml $'[dependencies]\na = "1"' $'[dependencies]\na = "2"\n[dev-dependencies]\nb.workspace = true'
gate "target.cfg(unix).dependencies.b" 0 c/Cargo.toml '' $'[target."cfg(unix)".dependencies.b]\nversion = "1"'
gate "risk=low" 0 c/Cargo.toml $'[dependencies]\na = "1"' $'[dependencies]\na = "2"\n[features]\nb = []'
gate "new dependency in Cargo.lock" 0 Cargo.lock '' $'[[package]]\nname = "z"\nsource = "registry"'
gate "400 lines" 0 src/a.rs '' "$(seq 399)"  # the empty line that seq replaces is the 400th
gate "| Size | FAIL | 401 lines" 1 src/a.rs '' "$(seq 400)"
gate "Perf evidence | FAIL" 1 src/a.rs a b 'Perf(moe): x'
gate "Perf evidence | FAIL" 1 src/a.rs a b 'fix: x' '' perf
gate "Perf evidence | FAIL" 1 src/a.rs a b 'fix: x' $'Now 12 tok/s\n## Benchmark\nbefore and after: TBD'
gate "with a Benchmark section" 0 src/a.rs a b 'perf: x' $'## Benchmark\n| Before | After |\n| 10 ms | 8 ms |'
NEEDS_JSON='{"lint":{"result":"success"},"build":{"result":"skipped"}}' gate "Build and tests | FAIL" 1 src/a.rs a b
NEEDS_JSON='{"lint":{"result":"success"}}' gate "Build and tests | pass" 0 src/a.rs a b
GITLEAKS=false gate "Secret scan | FAIL" 1 src/a.rs a b

echo "land-gate tests: $passed passed, $failed failed"
[ "$failed" = 0 ]
