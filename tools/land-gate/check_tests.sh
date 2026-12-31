#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fail when <base>..<head> deletes a test, skips one, or loosens a threshold.
# Usage: check_tests.sh <base> <head>. README.md lists what this cannot catch.
set -euo pipefail
export LC_ALL=C
base="$1" head="$2"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
gdiff() { git -c core.quotePath=off diff --text "$@"; }
blob() { if git cat-file -e "$1:$2" 2>/dev/null; then git show "$1:$2"; fi; }
export test_path='(^|/)tests?(/|\.rs$)|_tests?\.rs$|(^|/)test_[^/]*\.(cu|cpp|rs|sh)$'

# Lists tests as "<side> <kind> <name> <state>", with comments and strings removed.
# shellcheck disable=SC2016
inventory='
function emit(kind, name,   a) {
  a = attrs; gsub(/cfg\(test\)/, "", a)
  print side, kind, name, (a ~ /[[ (,]ignore/ ? "ignored" : a ~ /cfg\(/ ? "gated" : "runs")
}
{ gsub(/"([^"\\]|\\.)*"/, "\"\"") }
/^[ \t]*\/\*/ { comment = 1 }
comment { if (/\*\//) comment = 0; next }
{ sub(/\/\/.*/, "") }
/^[ \t]*$/ { next }
!rust {  # CUDA tests: every definition and call of test_*/run_*, and CTest registrations
  while (match($0, /(^|[^A-Za-z0-9_])((test|run)_[A-Za-z0-9_]+|onecat_add_test_if_exists) *\([a-z0-9_]*/)) {
    name = substr($0, RSTART, RLENGTH); $0 = substr($0, RSTART + RLENGTH)
    gsub(/^[^a-z]|[ \t]/, "", name)
    if (name !~ /^onecat/) sub(/\(.*/, "", name)
    emit("native", name)
  }
  next
}
/^[ \t]*#\[/ || open {
  attrs = attrs $0; open = gsub(/\[/, "[", attrs) > gsub(/\]/, "]", attrs)
  if ($0 !~ /\].*(fn|mod) /) next
}
match($0, /(^|[ \t])(fn|mod) [A-Za-z0-9_]+/) {
  split(substr($0, RSTART, RLENGTH), w, /[ \t]+/); name = w[1] == "" ? w[3] : w[2]
  if (/(^|[ \t])fn /) { if (attrs ~ /(\[|:)test(\]|\()/) emit("fn", name) }
  else if (name ~ /test/ || attrs ~ /cfg\((all\()?test/) emit(/;/ ? "mod" : "inline", name)
}
{ attrs = "" }'

while IFS= read -r -d '' f; do
  case "$f" in
    *.rs) rust=1 ;;
    csrc/sm70/tests/*|csrc/sm70/CMakeLists.txt) rust=0 ;;
    *) continue ;;
  esac
  blob "$base" "$f" | awk -v side=base -v rust="$rust" "$inventory" >> "$tmp/tests"
  blob "$head" "$f" | awk -v side=head -v rust="$rust" "$inventory" >> "$tmp/tests"
  # Where the inline test module starts; lines above it are production code.
  blob "$head" "$f" | awk -v f="$f" '/^[ \t]*(pub )?mod [a-z0-9_]*tests? *\{/ && !n { n = NR; print f "\t" n }' >> "$tmp/scopes"
done < <(gdiff --no-renames --name-only -z "$base" "$head")
touch "$tmp/tests" "$tmp/scopes"

{
  # Totals over all changed files, so moving a test between files is not a deletion.
  awk '{ k = $2 " " $3; seen[k]; n[$1, k]++; s[$1, k, $4]++ }
    END { for (k in seen) {
      if (k !~ /^inline/ && n["head", k] < n["base", k]) print "deleted test: " k
      if (s["head", k, "ignored"] > s["base", k, "ignored"]) print "new #[ignore]: " k
      if (s["head", k, "gated"] > s["base", k, "gated"] && s["head", k, "runs"] < s["base", k, "runs"])
        print "test now behind a cfg: " k
    } }' "$tmp/tests" | sort

  gdiff -M --diff-filter=D --name-only "$base" "$head" | { grep -E "$test_path" || true; } |
    { grep -v '\.rs$' || true; } | sed 's/^/deleted test file: /'

  gdiff -M -U0 "$base" "$head" -- . ':!*.md' ':!tools/land-gate' |
    awk -v scopes="$tmp/scopes" '
    BEGIN { while ((getline line < scopes) > 0) { split(line, p, "\t"); scope[p[1]] = p[2] } }
    # Sets skel (the line with numbers blanked), n, val[] and dir[]: 1 if growing loosens, -1 if shrinking does.
    function parse(s, in_test,   low, tol, isif, loop, call, op, pre, p, v, t) {
      gsub(/"([^"\\]|\\.)*"/, "\"\"", s); sub(/\/\/.*/, "", s)
      gsub(/<<|>>|->|=>|<[A-Za-z_][A-Za-z0-9_:, ]*>/, "@", s)
      low = tolower(s); n = 0; skel = ""; op = ""
      tol = low ~ /(^|[^a-z0-9])(tol|tolerance|atol|rtol|max_err|max_diff|max_ulps?)[a-z0-9_]*[ \t]*(:[^=]*)?=[^=]/ ||
        (in_test && low ~ /(^|[^a-z0-9_])((abs|rel)_)?(eps|epsilon)[ \t]*(:[^=]*)?=[^=]/)
      isif = low ~ /^[ \t}]*(else )?if[ (]/; loop = low ~ /^[ \t]*(for|while)[ (]/
      call = low ~ /(assert|check|expect)[a-z0-9_]*!?[ \t]*\(/ && low !~ /[<>]|assert_(eq|ne)/
      while (match(s, /[0-9][0-9_]*(\.[0-9_]+)?([eE][-+]?[0-9]+)?/)) {
        pre = substr(s, 1, RSTART - 1); v = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH)
        for (p = pre; match(p, /[<>!=]=?|[,;]|&&|\|\|/); p = substr(p, RSTART + RLENGTH)) op = substr(p, RSTART, RLENGTH)
        if (pre ~ /[A-Za-z_.]$/ || (pre == "" && skel != "")) { skel = skel pre v; continue }  # fp16, x.0
        skel = skel pre "#"; gsub(/_/, "", v); v += 0; if (pre ~ /[<>=(,][ \t]*-$/) v = -v
        t = op ~ /^</ ? 1 : op ~ /^>/ ? -1 : 0
        if (isif) t = (v > 0 && v < 1) ? -t : 0       # "if (err > 1e-3) fail"
        if (loop || !in_test) t = 0
        if (tol) t = 1
        else if (!t && in_test && v >= 0.99 && v < 1) t = -1  # cosine floor
        else if (!t && in_test && call && v > 0 && v < 0.1) t = 1  # check(a, b, 1e-3)
        val[++n] = v; dir[n] = t
      }
      skel = skel s; gsub(/[ \t]/, "", skel)
      strict = skel; gsub(/<=/, "<", skel); gsub(/>=/, ">", skel); if (isif || loop || !in_test) strict = skel
    }
    function hit(why) { print why ": " file ":" line_no ": " text }
    !minus && !plus {
      if (/^\+\+\+ /) { file = substr($0, 7); sub(/\t$/, "", file) }
      if (/^@@ /) {
        split($2, a, ","); split($3, b, ","); minus = a[2] == "" ? 1 : a[2]; plus = b[2] == "" ? 1 : b[2]
        line_no = substr(b[1], 2) - 1; split("", queued); split("", taken); split("", old)
      }
      next
    }
    /^\\/ { next }
    { text = substr($0, 2) }
    /^-/ {
      minus--; parse(text, 1); q = ++queued[skel]; old[skel, q, 0] = strict
      for (i = 1; i <= n; i++) old[skel, q, i] = val[i]
      next
    }
    {
      plus--; line_no++; is_test = file ~ ENVIRON["test_path"] || (file in scope && line_no > scope[file])
      if (file ~ /\.rs$/ && text ~ /^[ \t]*#!?\[cfg\((any\(\)|false|FALSE)\)/) hit("code compiled out")
      if (is_test && text ~ /^[ \t]*(#!\[cfg\(|# *if +0)/) hit("test code compiled out")
      if (file ~ /Cargo\.toml$/ && text ~ /^[ \t]*(auto)?tests? *= *false/) hit("test target disabled")
      if (file ~ /(\.ya?ml|\.sh|CMakeLists\.txt)$/ && text ~ /--skip([ =]|$)|cargo test.*--(no-run|exclude)|ctest.* -L?E |DISABLED +(TRUE|ON|1)/) hit("tests skipped")
      parse(text, is_test)
      if (taken[skel] >= queued[skel]) next
      q = ++taken[skel]; loose = length(strict) > length(old[skel, q, 0])
      for (i = 1; i <= n; i++) if ((val[i] - old[skel, q, i]) * dir[i] > 0) loose = 1
      if (loose) hit("loosened threshold")
    }'
} > "$tmp/findings"
cat "$tmp/findings"
[ ! -s "$tmp/findings" ]
