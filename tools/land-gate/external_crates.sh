#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Lists the external crates that a manifest or lockfile names at one commit: registry and git, not path.
# Usage: external_crates.sh <commit> <path to Cargo.toml or Cargo.lock>
# Versions and git revisions are left out, so a version bump does not change the list.
set -euo pipefail
export LC_ALL=C
commit="$1" path="$2"
blob() { if git cat-file -e "$commit:$1" 2>/dev/null; then git show "$commit:$1"; fi; }

if [[ "$path" == *.lock ]]; then
  blob "$path" | awk '{ gsub(/"/, "") } /^name = / { name = $3 }
    /^source = / { sub(/[?#].*/, "", $3); print name " (" $3 ")" }' | sort -u
  exit
fi

# The nearest manifest at or above this one with a [workspace] table resolves "workspace = true".
root="$path" dir="$path"
while [ "$dir" != . ]; do
  dir="$(dirname "$dir")"
  file="${dir#.}" file="${file:+$file/}Cargo.toml"
  if [ "$(blob "$file" | grep -c '^\[workspace' || true)" -gt 0 ]; then root="$file"; break; fi
done

{ blob "$root"; echo '@@manifest'; blob "$path"; } | awk '
  # "" for a path dependency, else "<crate> (<source>)".
  function resolve(name, v,   src) {
    if (v ~ /[{, ]path *= *"/) return ""
    src = match(v, /(git|registry) *= *"[^"]*"/) ? substr(v, RSTART, RLENGTH) : "registry"
    if (match(v, /package *= *"[^"]*"/)) { name = substr(v, RSTART, RLENGTH); gsub(/^[^"]*"|"$/, "", name) }
    return name " (" src ")"
  }
  $0 == "@@manifest" {
    for (k in val) { split(k, p, SUBSEP); if (p[1] == "workspace.dependencies") shared[p[2]] = resolve(p[2], val[k]) }
    split("", val); is_dep = open = 0; next
  }
  { gsub(/\047/, "\""); match($0, /^([^"#]|"[^"]*")*/); $0 = substr($0, 1, RLENGTH) }  # drop comments
  /^[ \t]*\[/ && !open {
    table = $0; name = ""; gsub(/^[ \t]*\[+|\]+[ \t]*$|["\t ]/, "", table)
    if (match(table, /(^|\.)(dev[-_]|build[-_])?dependencies\./)) {  # [dependencies.name]
      name = substr(table, RSTART + RLENGTH); table = substr(table, 1, RSTART + RLENGTH - 2)
    }
    is_dep = table ~ /(^|\.)(dev[-_]|build[-_])?dependencies$|^patch\./
    next
  }
  !is_dep || /^[ \t]*$/ { next }
  {
    if (!open) key = name
    if (key == "") {  # name = "1", name = { .. } or name.workspace = true
      match($0, /^[ \t]*[^.= \t]+/); key = substr($0, 1, RLENGTH); $0 = substr($0, RLENGTH + 1)
      gsub(/["\t ]/, "", key); sub(/^\./, " ")
    }
    val[table, key] = val[table, key] " " $0
    open += gsub(/[[{]/, "&") - gsub(/[]}]/, "&")  # a value can span lines
  }
  END {
    for (k in val) {
      split(k, p, SUBSEP)
      if (val[k] !~ /workspace *= *true/) crate = resolve(p[2], val[k])
      else crate = p[2] in shared ? shared[p[2]] : p[2] " (not in the workspace manifest)"
      if (crate != "") print p[1] ": " crate
    }
  }' | sort -u
