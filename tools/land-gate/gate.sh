#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Tier 0 land gate: prints a Markdown report, sets risk=low|high, exits 1 on any failed check.
# Usage: gate.sh <base> <head> [pr.json]    pr.json: {"title":..,"body":..,"labels":[{"name":..}]}
# Env: NEEDS_JSON (the workflow's toJSON(needs)), GITLEAKS (binary, default gitleaks).
set -euo pipefail
export LC_ALL=C
MAX_LINES=400
MAX_FILES=20
here="$(cd "$(dirname "$0")" && pwd)"
base="$(git merge-base "$1" "$2")"
head="$(git rev-parse --verify "$2^{commit}")"
pr="${3:-}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
rows=() high=() failed=0
row() { rows+=("| $1 | $2 | $3 |"); if [ "$2" = FAIL ]; then failed=1; fi; }
blob() { if git cat-file -e "$1:$2" 2>/dev/null; then git show "$1:$2"; fi; }
perf_words='speed-?ups?|faster|tok(ens)?/s|[0-9](x|×) (faster|speed)'

# --- Build and tests: results of the jobs this one needs ---
if [ -z "${NEEDS_JSON:-}" ]; then
  row "Build and tests" "not run" "no NEEDS_JSON (local run)"
else
  results="$(jq -r 'to_entries | map("\(.key): \(.value.result)") | join(", ")' <<< "$NEEDS_JSON")"
  if jq -e 'length > 0 and all(.[]; .result == "success")' <<< "$NEEDS_JSON" > /dev/null; then
    row "Build and tests" pass "$results"
  else
    row "Build and tests" FAIL "$results"
  fi
fi

# --- Secrets: every commit in the range, so a key that was added and then removed still counts ---
if "${GITLEAKS:-gitleaks}" git --no-banner --no-color --redact --ignore-gitleaks-allow -v \
  --log-opts="--remerge-diff $base..$head" . > "$tmp/gitleaks" 2>&1; then
  row "Secret scan" pass "gitleaks"
  rm "$tmp/gitleaks"
else
  row "Secret scan" FAIL "gitleaks, see below"
  sed -i -E '/^(Author|Email):/d' "$tmp/gitleaks"
fi

# --- Tests ---
if "$here/check_tests.sh" "$base" "$head" > "$tmp/tests" 2>&1; then
  row "Tests kept" pass "none deleted, skipped or loosened"
else
  row "Tests kept" FAIL "$(wc -l < "$tmp/tests") finding(s), see below"
fi

# --- Size and protected paths ---
mapfile -t generated < <(sed 's/#.*//; s/[[:space:]]*$//; /^$/d' "$here/generated_allowlist.txt")
lines=0 test_lines=0 files=0
while IFS= read -r -d '' rec; do
  IFS=$'\t' read -r add del path <<< "$rec"
  if [ -z "$path" ]; then IFS= read -r -d '' old; IFS= read -r -d '' path; else old="$path"; fi  # rename
  if [ "$add" = - ]; then add=0 del=0; high+=("binary file: $path"); fi
  for p in "$old" "$path"; do
    case "$p" in
      .github/*|tools/land-gate/*|LICENSE*|*/LICENSE*|.gitleaks*) high+=("protected path: $p") ;;
      README*|*/README*)
        claim="$(git diff "$base" "$head" -- "$p" | { grep -aiE "^\+.*($perf_words|[0-9](x|×)|提速|加速|更快)" || true; })"
        if [ -n "$claim" ]; then high+=("README performance claim: $p"); fi ;;
    esac
  done
  # shellcheck disable=SC2053  # the right side is a glob on purpose
  for g in "${generated[@]}"; do if [[ "$path" == $g ]]; then continue 2; fi; done
  files=$((files + 1)) lines=$((lines + add + del))
  if [[ "$path" =~ (^|/)tests?(/|\.rs$)|_tests?\.rs$|(^|/)test_[^/]*$ ]]; then test_lines=$((test_lines + add + del)); fi
done < <(git diff --numstat -z -M "$base" "$head")
size="$lines lines ($((lines - test_lines)) outside test files) in $files files; limit $MAX_LINES lines, $MAX_FILES files"
if [ "$lines" -gt "$MAX_LINES" ] || [ "$files" -gt "$MAX_FILES" ]; then row Size FAIL "$size"; else row Size pass "$size"; fi

# --- New dependencies: "<table>.<crate>" in Cargo.toml, crate names and sources in Cargo.lock ---
deps() {
  blob "$1" "$2" | awk '
    /^[ \t]*\[/ {
      t = $0; sub(/#.*/, "", t); gsub(/[][ \t"]/, "", t); dep = t ~ /(^|\.)(dev-|build-)?dependencies$|^patch\./
      if (t ~ /(^|\.)(dev-|build-)?dependencies\./) print t
    }
    dep && match($0, /^[ \t]*"?[A-Za-z0-9_.-]+"?[ \t]*=/) {
      k = substr($0, RSTART, RLENGTH); gsub(/[ \t"=]/, "", k); sub(/\..*/, "", k); print t "." k
    }
    t == "package" && /^name = / { crate = $3 }
    t == "package" && /^source = / { sub(/#.*/, "", $3); print crate, $3 }' | sort -u
}
while IFS= read -r f; do
  while IFS= read -r d; do high+=("new dependency in $f: $d"); done < <(comm -13 <(deps "$base" "$f") <(deps "$head" "$f"))
done < <(git diff --no-renames --name-only "$base" "$head" -- '*Cargo.toml' '*Cargo.lock')

# --- Tier 2: a perf PR needs before and after numbers in a Benchmark section ---
is_perf=unknown
if [ -n "$pr" ]; then
  is_perf="$(jq --arg w "$perf_words" '(.title | test("^perf"; "i")) or any(.labels[]; .name == "perf")
    or ((.body // "") | test($w; "i"))' "$pr")"
fi
if [ -z "$pr" ]; then
  row "Perf evidence" "not run" "no PR metadata"
elif [ "$is_perf" != true ]; then
  row "Perf evidence" pass "not a perf PR"
else
  section="$(jq -r '.body // ""' "$pr" | tr -d '\r' | awk '
    /^#+ / { level = length($1); if (on && level <= on) on = 0; if (!on && tolower($0) ~ /benchmark/) on = level; next } on')"
  numbers="$(grep -aoE '(^|[^A-Za-z0-9.])[0-9][0-9,]*(\.[0-9]+)?(ms|us|s|%|K)?($|[^A-Za-z0-9])' <<< "$section" | wc -l || true)"
  if grep -qi before <<< "$section" && grep -qi after <<< "$section" && [ "$numbers" -ge 2 ]; then
    row "Perf evidence" pass "perf PR with a Benchmark section"
  else
    row "Perf evidence" FAIL "perf PR without before and after numbers in a Benchmark section"
  fi
fi

risk=low
if [ "${#high[@]}" -gt 0 ]; then risk=high; fi
{
  printf '## Land gate: %s, risk=%s\n\n| Check | Result | Detail |\n| --- | --- | --- |\n' \
    "$([ "$failed" = 0 ] && echo pass || echo FAIL)" "$risk"
  printf '%s\n' "${rows[@]}"
  if [ "$risk" = high ]; then printf '\nHigh risk because:\n'; printf '%s\n' "${high[@]}" | sort -u | sed 's/^/- /'; fi
  for f in tests gitleaks; do
    if [ -s "$tmp/$f" ]; then printf '\n~~~text\n'; head -50 "$tmp/$f"; printf '~~~\n'; fi
  done
} | tee -a "${GITHUB_STEP_SUMMARY:-/dev/null}"
echo "risk=$risk" >> "${GITHUB_OUTPUT:-/dev/null}"
exit "$failed"
