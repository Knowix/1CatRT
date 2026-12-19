#!/bin/bash
# CPU-only dry run of the V9c / E2 tooling on mock dumps (engram_v9c_mock.py): no GPU, no engine.
# Clean mocks must PASS `check --verdict split`; each injected fault must FAIL it (the auditor verdict is printed
# too; on mocks it measures the mock's FP16 key/value rounding); `bits` must PASS on two clean mocks and FAIL on a
# one-bit flip. Usage: dryrun_cpu.sh OUTDIR   (env: PY, EVAL, CKPT, SIDE, REF, FIX as below)
set -u
OUT=${1:?outdir}
HERE=$(cd "$(dirname "$0")" && pwd)
B=${B:-$HOME/ai-lab/bench/2026-12-18-optb/engram}
PY=${PY:-$B/venv/bin/python}
EVAL=${EVAL:-$HOME/ai-lab/bench/2026-12-18-optb/eval}
CKPT=${CKPT:-/srv/models/DeepSeek-V4.1-Flash-1214/ckpt}
SIDE=${SIDE:-$HOME/ai-lab/optb/engram-sidecar}
REF=${REF:-$B/v9c/ref-1589ebaa}
FIX=${FIX:-$B/q5k_fixture.bin}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$OUT"
declare -A RC
mock() { # name ids line fault [label]
  local d=$OUT/$1
  rm -rf "$d"
  nice "$PY" -I "$HERE/engram_v9c_mock.py" --ids "$2" --line "$3" --ntok 64 --ref-dir "$REF" --ckpt "$CKPT" \
    --sidecar "$SIDE" --out "$d" --fault "$4" --cache-bits-label "${5:-}" || { echo "MOCK ERROR $1"; exit 3; }
}
ref() { nice "$PY" -I "$HERE/engram_v9c_ref.py" run --dump "$OUT/$1" --ref-dir "$REF" --ckpt "$CKPT" --sidecar "$SIDE" \
    --q5k-fixture "$FIX" --modes "$2" || { echo "REF ERROR $1"; exit 3; }; }
chk() { "$PY" -I "$HERE/engram_v9c_compare.py" check "$OUT/$1" --verdict split; RC[$1]=$?; }
echo "== $(date -u +%FT%TZ) dry run, tools at $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) $(sha256sum "$HERE"/*.py | awk '{print substr($1,1,12), $2}' | xargs)"
mock e2-clean "$EVAL/ppl/ppl.ids" 5 none; ref e2-clean exact,enginekv,native; chk e2-clean
mock p19-clean "$EVAL/prompts/19-long-8k.ids" 0 none 24; ref p19-clean exact,enginekv,native; chk p19-clean
for f in row emb hash rank scale; do mock e2-$f "$EVAL/ppl/ppl.ids" 5 $f; ref e2-$f exact,enginekv; chk e2-$f; done
mock p19-clean-b "$EVAL/prompts/19-long-8k.ids" 0 none 10
"$PY" -I "$HERE/engram_v9c_compare.py" bits "$OUT/p19-clean" "$OUT/p19-clean-b"; RC[bits-clean]=$?
mock p19-hout "$EVAL/prompts/19-long-8k.ids" 0 hout 10
"$PY" -I "$HERE/engram_v9c_compare.py" bits "$OUT/p19-clean" "$OUT/p19-hout"; RC[bits-hout]=$?
echo "== summary (split-verdict / bits exit codes: 0 PASS, 1 FAIL, 2 input error)"
ok=1
for k in e2-clean p19-clean bits-clean; do echo "$k rc=${RC[$k]} want 0"; [ "${RC[$k]}" = 0 ] || ok=0; done
for k in e2-row e2-emb e2-hash e2-rank e2-scale bits-hout; do echo "$k rc=${RC[$k]} want 1"; [ "${RC[$k]}" = 1 ] || ok=0; done
echo "DRYRUN $([ $ok = 1 ] && echo PASS || echo FAIL) $(date -u +%FT%TZ)"
