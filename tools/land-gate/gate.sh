#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Tier 0 land gate: prints a Markdown report, sets risk=low|high, exits 1 on any failed check.
# Usage: gate.sh <base> <head> [pr.json]    pr.json: {"title":..,"body":..,"labels":[{"name":..}]}
# Env: NEEDS_JSON (the workflow's toJSON(needs)), GITLEAKS (binary, default gitleaks).
set -euo pipefail
export LC_ALL=C
MAX_LINES=400   # outside tests and docs
MAX_FILES=20    # outside tests and docs
MAX_TOTAL=1000  # everything except generated kernels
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
  result=FAIL
  if jq -e 'length > 0 and all(.[]; .result == "success")' <<< "$NEEDS_JSON" > /dev/null; then result=pass; fi
  row "Build and tests" "$result" "$results"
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
# Changed lines of <path> inside top-level `#[cfg(test)] mod x { .. }` blocks. rustfmt, which CI enforces,
# puts the closing brace in column 1; anything unusual is not recognized and so counts as code.
inline_test_lines() {
  { blob "$base" "$1"; echo '@@next'; blob "$head" "$2"; echo '@@next'
    git diff --text -M -U0 "$base" "$head" -- "$1" "$2"; } | awk '
    $0 == "@@next" { part++; start = NR; on = 0; next }
    part < 2 {
      line = NR - start
      if ($0 == "#[cfg(test)]") cfg = line
      else if (/^mod [a-z0-9_]+ \{$/ && cfg == line - 1) on = inside[part, cfg] = 1
      if (on) inside[part, line] = 1
      if (/^}/) on = 0
    }
    part == 2 && /^@@ / {
      for (side = 0; side < 2; side++) {
        split(substr($(side + 2), 2), r, ","); n = r[2] == "" ? 1 : r[2]
        for (i = 0; i < n; i++) if ((side, r[1] + i) in inside) count++
      }
    }
    BEGIN { part = 0 } END { print count + 0 }'
}
mapfile -t generated < <(sed 's/#.*//; s/[[:space:]]*$//; /^$/d' "$here/generated_allowlist.txt")
total=0 lines=0 files=0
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
  changed=$((add + del)) total=$((total + add + del))
  case "$path" in
    *.md|tests/*|*/tests/*|*_test.rs|*_tests.rs|*/tests.rs|tools/land-gate/test_*.sh) continue ;;
    *.rs)
      inline="$(inline_test_lines "$old" "$path")"
      if [ "$inline" -gt 0 ] && [ "$inline" = "$changed" ]; then continue; fi
      changed=$((changed - inline)) ;;
  esac
  files=$((files + 1)) lines=$((lines + changed))
done < <(git diff --numstat -z -M "$base" "$head")
size="$lines of $MAX_LINES code lines, $files of $MAX_FILES code files, $total of $MAX_TOTAL total lines"
result=pass
if [ "$lines" -gt "$MAX_LINES" ] || [ "$files" -gt "$MAX_FILES" ] || [ "$total" -gt "$MAX_TOTAL" ]; then result=FAIL; fi
row Size "$result" "$size"

# --- New external crates ---
while IFS= read -r f; do
  "$here/external_crates.sh" "$base" "$f" > "$tmp/before"
  "$here/external_crates.sh" "$head" "$f" > "$tmp/after"
  while IFS= read -r crate; do high+=("new external crate in $f: $crate"); done < <(comm -13 "$tmp/before" "$tmp/after")
done < <(git diff --no-renames --name-only "$base" "$head" -- '*Cargo.toml' '*Cargo.lock')

# --- Tier 2: a perf PR needs before and after numbers in a Benchmark section ---
is_perf=false perf=pass why="not a perf PR"
if [ -n "$pr" ]; then
  is_perf="$(jq --arg w "$perf_words" '(.title | test("^perf"; "i")) or any(.labels[]; .name == "perf")
    or ((.body // "") | test($w; "i"))' "$pr")"
else
  perf="not run" why="no PR metadata"
fi
if [ "$is_perf" = true ]; then
  why="perf PR with a Benchmark section"
  section="$(jq -r '.body // ""' "$pr" | tr -d '\r' | awk '
    /^#+ / { level = length($1); if (on && level <= on) on = 0; if (!on && tolower($0) ~ /benchmark/) on = level; next } on')"
  numbers="$(grep -aoE '(^|[^A-Za-z0-9.])[0-9][0-9,]*(\.[0-9]+)?(ms|us|s|%|K)?($|[^A-Za-z0-9])' <<< "$section" | wc -l || true)"
  if ! grep -qi before <<< "$section" || ! grep -qi after <<< "$section" || [ "$numbers" -lt 2 ]; then
    perf=FAIL why="perf PR without before and after numbers in a Benchmark section"
  fi
fi
row "Perf evidence" "$perf" "$why"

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
