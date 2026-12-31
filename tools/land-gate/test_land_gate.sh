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
# deps <expected crate, or ""> <member before> <member after> [workspace before] [workspace after]
deps() {
  local n=0 ws='[workspace.dependencies]
ext = "1"
int = { path = "int" }'
  for pair in "$2|${4:-$ws}" "$3|${5:-${4:-$ws}}"; do
    commit crates/Cargo.toml "[workspace]
${pair#*|}"
    mkdir -p crates/a; printf '%s\n' "${pair%|*}" > crates/a/Cargo.toml; git add -A; git commit -q --amend -m "$((n += 1))"
  done
  echo '{"title":"fix: x","labels":[]}' > .git/pr.json
  out="$("$here/gate.sh" HEAD~1 HEAD .git/pr.json 2>&1)" && rc=0 || rc=$?
  if [ -z "$1" ]; then want="risk=low"; else want="$1"; fi
  if [ "$rc" = 0 ] && [[ "$out" == *"$want"* ]]; then report ok; else report bad "deps [$1] $2 => $3" "rc=$rc $out"; fi
}
d='[dependencies]' dev='[dev-dependencies]' build='[build-dependencies]'
deps "dependencies: z (registry)" "$d" "$d"$'\nz = "1"'
deps "dependencies: ext (registry)" "$d" "$d"$'\next.workspace = true'
deps "dev-dependencies: ext (registry)" "$d" "$dev"$'\next = { workspace = true, features = ["x"] }'
deps "build-dependencies: z (registry)" "$d" "$build"$'\nz = { version = "1", features = [\n  "path",\n] }'
deps "target.cfg(unix).dependencies: z (registry)" "$d" $'[target."cfg(unix)".dependencies.z]\nversion = "1"'
deps "dependencies: z (registry)" "$d" "$d"$'\nz = "1" # path = "../z"'
deps "dependencies: evil (registry)" "$d"$'\nz = "1"' "$d"$'\nz = { package = "evil", version = "1" }'
deps "" "$d" "$d"$'\nint.workspace = true'
deps "" "$d" "$dev"$'\nint = { workspace = true, features = ["test-support"] }\n[features]\nz = []'
deps "" "$d" "$d"$'\nz = { features = [\n  "x",\n], path = "../z" }\n[dev-dependencies.y]\npath = "../y"'
deps "" "$d"$'\nz = "1"\ny = { git = "https://e.com/y", rev = "a" }' "$d"$'\nz = { version = "2" }\ny = { git = "https://e.com/y", rev = "b" }'
deps 'z (git = "https://e.com/z")' "$d"$'\nz = "1"' "$d"$'\nz = { git = "https://e.com/z" }'
deps "z (registry)" "$d"$'\nz = { path = "../z" }' "$d"$'\nz = "1"'
deps "workspace.dependencies: int (registry)" "$d"$'\nint.workspace = true' "$d"$'\nint.workspace = true' \
  $'[workspace.dependencies]\nint = { path = "int" }' $'[workspace.dependencies]\nint = "1"'
lock=$'[[package]]\nname = "a"\nversion = "1"\nsource = "registry+u"'
gate "new external crate in Cargo.lock: z (registry+u)" 0 Cargo.lock "$lock" "$lock"$'\n[[package]]\nname = "z"\nsource = "registry+u"'
gate "new external crate in Cargo.lock: a (git+v)" 0 Cargo.lock "$lock" "${lock/registry+u/git+v?rev=1#1}"
gate "risk=low" 0 Cargo.lock "$lock" "${lock/'"1"'/'"2"'}"$'\n[[package]]\nname = "internal"\nversion = "1"'

s() { seq "$(($1 - 1))"; }  # replacing the empty line with n - 1 lines changes n lines
gate "Size | pass | 400 of 400 code lines, 1 of 20 code files, 400 of 1000 total" 0 src/a.rs '' "$(s 400)"
gate "Size | FAIL | 401 of 400 code lines" 1 src/a.rs '' "$(s 401)"
for f in tests/a.cu crates/a/tests/x/y.rs src/a_test.rs src/a_tests.rs src/a/tests.rs docs/a.md; do
  gate "Size | pass | 0 of 400 code lines, 0 of 20 code files, 1000 of 1000" 0 $f '' "$(s 1000)"
  gate "Size | FAIL | 0 of 400 code lines, 0 of 20 code files, 1001 of 1000" 1 $f '' "$(s 1001)"
done
gate "Size | FAIL | 401 of 400" 1 src/latests.rs '' "$(s 401)"
inline=$'fn a() {}\n\n#[cfg(test)]\nmod tests {\n    // x\n}'
gate "Size | pass | 0 of 400 code lines, 0 of 20 code files, 501 of 1000" 0 src/a.rs "$inline" "${inline/'    // x'/"$(s 501)"}"
gate "Size | pass | 2 of 400 code lines, 1 of 20 code files, 4 of 1000" 0 src/a.rs "$inline" "${inline/'// x'/'// y'}"$'\nfn b() {}\nfn c() {}'
gate "Size | FAIL | 501 of 400 code lines" 1 src/a.rs "$inline" "$inline"$'\n'"$(seq 501)"
commit src/a.rs x; mkdir many; for i in $(seq 21); do echo x > "many/$i.rs"; done; git add -A; git commit -q -m many
out="$("$here/gate.sh" HEAD~1 HEAD 2>&1 || true)"
if [[ "$out" == *"Size | FAIL | 21 of 400 code lines, 21 of 20 code files"* ]]; then report ok; else report bad "21 files" "$out"; fi

gate "Perf evidence | FAIL" 1 src/a.rs a b 'Perf(moe): x'
gate "Perf evidence | FAIL" 1 src/a.rs a b 'fix: x' '' perf
gate "Perf evidence | FAIL" 1 src/a.rs a b 'fix: x' $'Now 12 tok/s\n## Benchmark\nbefore and after: TBD'
gate "with a Benchmark section" 0 src/a.rs a b 'perf: x' $'## Benchmark\n| Before | After |\n| 10 ms | 8 ms |'
NEEDS_JSON='{"lint":{"result":"success"},"build":{"result":"skipped"}}' gate "Build and tests | FAIL" 1 src/a.rs a b
NEEDS_JSON='{"lint":{"result":"success"}}' gate "Build and tests | pass" 0 src/a.rs a b
GITLEAKS=false gate "Secret scan | FAIL" 1 src/a.rs a b

echo "land-gate tests: $passed passed, $failed failed"
[ "$failed" = 0 ]
