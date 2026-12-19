#!/bin/bash
# CPU-only dry run of the V9c / E2 / V9c-s tooling on mock dumps (engram_v9c_mock.py): no GPU, no engine.
# Verdict = auditor CHECKPOINT-6 section 2 (exit 0 PASS, 1 FAIL, 2 input error, 3 TRIPPED). Expected:
#   clean E2 and prompt-19 mocks -> 0; planted faults row / emb / hash / rank / scale -> 1;
#   trip1 (one key value inside K but past tripwire 1) -> 3; trip2 (keys rounded toward zero) -> 3;
#   bits on two clean mocks -> 0, on a one-bit h_out flip -> 1;
#   in situ (4-rank mock of prompt 03): ranks -> 0 and check -> 0; one bit differing on rank 2 -> ranks 1;
#   distinct rows of all of prompt 19 against the 1,024-entry cache (printed).
# Usage: dryrun_cpu.sh OUTDIR   (env: PY, EVAL, CKPT, SIDE, REF, FIX as below)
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
declare -A RC WANT
P19=$EVAL/prompts/19-long-8k.ids; PPL=$EVAL/ppl/ppl.ids; P03=$EVAL/prompts/03-en-summary.ids
mock() { # name ids line fault [label] [insitu-dir]
  local d=$OUT/$1
  rm -rf "$d"
  nice "$PY" -I "$HERE/engram_v9c_mock.py" --ids "$2" --line "$3" --ntok 64 --ref-dir "$REF" --ckpt "$CKPT" \
    --sidecar "$SIDE" --out "$d" --fault "$4" --cache-bits-label "${5:-}" ${6:+--insitu "$6"} \
    || { echo "MOCK ERROR $1"; exit 2; }
}
ref() { nice "$PY" -I "$HERE/engram_v9c_ref.py" run --dump "$1" --ref-dir "$REF" --ckpt "$CKPT" --sidecar "$SIDE" \
    --q5k-fixture "$FIX" --modes "$2" || { echo "REF ERROR $1"; exit 2; }; }
chk() { echo "== check $1 (want rc ${WANT[$1]})"; "$PY" -I "$HERE/engram_v9c_compare.py" check "$2"; RC[$1]=$?; }
echo "== $(date -u +%FT%TZ) dry run, tools at $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) $(sha256sum "$HERE"/*.py | awk '{print substr($1,1,12), $2}' | xargs)"
WANT=([e2-clean]=0 [p19-clean]=0 [e2-row]=1 [e2-emb]=1 [e2-hash]=1 [e2-rank]=1 [e2-scale]=1 [e2-trip1]=3 [e2-trip2]=3
      [bits-clean]=0 [bits-hout]=1 [insitu-ranks]=0 [insitu-check]=0 [insitu-rankdiff]=1)
mock e2-clean "$PPL" 5 none; ref $OUT/e2-clean exact,enginekv,native; chk e2-clean $OUT/e2-clean
mock p19-clean "$P19" 0 none 24; ref $OUT/p19-clean exact,enginekv,native; chk p19-clean $OUT/p19-clean
for f in row emb hash rank scale trip1 trip2; do
  mock e2-$f "$PPL" 5 $f; ref $OUT/e2-$f exact,enginekv; chk e2-$f $OUT/e2-$f
done
mock p19-clean-b "$P19" 0 none 10
echo "== bits clean (want 0)"; "$PY" -I "$HERE/engram_v9c_compare.py" bits "$OUT/p19-clean" "$OUT/p19-clean-b"; RC[bits-clean]=$?
mock p19-hout "$P19" 0 hout 10
echo "== bits hout (want 1)"; "$PY" -I "$HERE/engram_v9c_compare.py" bits "$OUT/p19-clean" "$OUT/p19-hout"; RC[bits-hout]=$?
rm -rf "$OUT/insitu" "$OUT/insitu-rankdiff"
mock p03-insitu "$P03" 0 none "" "$OUT/insitu"
echo "== insitu ranks (want 0)"; "$PY" -I "$HERE/engram_v9c_compare.py" insitu "$OUT/insitu" --ids "$P03" --line 0; RC[insitu-ranks]=$?
ref $OUT/insitu/check exact,enginekv,native; chk insitu-check $OUT/insitu/check
mock p03-rankdiff "$P03" 0 rankdiff "" "$OUT/insitu-rankdiff"
echo "== insitu rankdiff (want 1)"; "$PY" -I "$HERE/engram_v9c_compare.py" insitu "$OUT/insitu-rankdiff" --ids "$P03" --line 0; RC[insitu-rankdiff]=$?
echo "== distinct rows, all of prompt 19 (cache test evidence)"
nice "$PY" -I "$HERE/engram_v9c_ref.py" distinct --ids "$P19" --line 0 --ntok 0 --ref-dir "$REF" --ckpt "$CKPT" --slots 1024
echo "== summary (exit codes: 0 PASS, 1 FAIL, 2 input error, 3 TRIPPED)"
ok=1
for k in e2-clean p19-clean e2-row e2-emb e2-hash e2-rank e2-scale e2-trip1 e2-trip2 bits-clean bits-hout insitu-ranks insitu-check insitu-rankdiff; do
  echo "$k rc=${RC[$k]} want ${WANT[$k]}"; [ "${RC[$k]}" = "${WANT[$k]}" ] || ok=0
done
echo "DRYRUN $([ $ok = 1 ] && echo PASS || echo FAIL) $(date -u +%FT%TZ)"
