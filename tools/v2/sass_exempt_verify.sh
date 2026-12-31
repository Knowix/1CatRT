#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Proves that PATCHED is ORIGINAL plus SASS control-code marks, and that the driver can only load it.
# Usage: sass_exempt_verify.sh ORIGINAL.so PATCHED.so [onecat-sass]
# Needs cuobjdump in PATH. Exits non-zero on the first failed check.
set -euo pipefail
[[ $# -ge 2 ]] || { echo "Usage: $0 ORIGINAL.so PATCHED.so [onecat-sass]" >&2; exit 2; }
orig="$1" patched="$2" tool="${3:-onecat-sass}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

bits="$("$tool" diff "$orig" "$patched")"  # assigned first, so that a refusal stops the script
echo "[1/4] control bits: $bits"

# Same functions, addresses, opcodes and operands in the same order. The hex encodings are compared by [1/4].
dump() { cuobjdump -sass "$1" | sed -E 's@/\* 0x[0-9a-f]{16} \*/@@; s/[[:space:]]+$//' | grep -v '^$' > "$2"; }
dump "$orig" "$work/a" & dump "$patched" "$work/b" & wait
cmp "$work/a" "$work/b"
instructions="$(grep -cE '^[[:space:]]+/\*[0-9a-f]{4,}\*/' "$work/a")"
[[ "$instructions" -gt 0 ]] || { echo "no SASS found" >&2; exit 1; }
echo "[2/4] disassembly identical: $(grep -c 'Function :' "$work/a") functions, $instructions instructions, none added, removed or moved"

ptx="$(cuobjdump -lptx "$patched" 2>/dev/null | grep -c 'PTX file' || true)"
[[ "$ptx" -eq 0 ]] || { echo "$ptx PTX images embedded: the driver could compile over the patch" >&2; exit 1; }
[[ -z "$(cuobjdump -ptx "$patched" 2>/dev/null | grep '\.version' || true)" ]] || { echo "PTX text embedded" >&2; exit 1; }
echo "[3/4] no PTX embedded"

cuobjdump -lelf "$patched" | grep 'ELF file' > "$work/elf"
if grep -v '\.sm_70\.cubin' "$work/elf"; then echo "cubin of another architecture" >&2; exit 1; fi
echo "[4/4] $(wc -l < "$work/elf") cubins, all sm_70"
