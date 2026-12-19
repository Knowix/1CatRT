#!/bin/bash
# V9c parts 1-2, E2 and V9c-s (auditor CHECKPOINT-4 B.3, CHECKPOINT-5 section 2, CHECKPOINT-6 section 2 = the
# binding verdict). For the M3 agent, when the coordinator relays the GPU lock.
#   run_v9c.sh gpu    TAG   four gated GPU-0 jobs (each takes gpu.lock through gpu_gate.py -> evalh.py gpu-cmd)
#   run_v9c.sh cpu    TAG   reference + verdicts on the dumps of TAG (CPU only, no lock)
#   run_v9c.sh insitu DIR   V9c-s, CPU only: DIR = the ONECAT_DSV41_ENGRAM_DUMP_DIR of the V9b capture run
#                           (prompt 03); ranks bit-identical, then reference + verdict
# Cases:
#   v9c1  prompt 19 (eval/prompts/19-long-8k.ids), first 64 tokens, full dump        -> check  (V9c part 1)
#   e2    README.zh-CN @400 (eval/ppl/ppl.ids line 5), first 64 tokens, full dump    -> check  (E2)
#   v9c2-b24 / v9c2-b10  prompt 19, ALL 7,588 tokens (CHECKPOINT-6 lifts the 4,096 cap for this test: no
#         attention runs), digest dump, ONECAT_ENGRAM_CACHE_BITS=24 / 10 -> bits (cache test); the cpu step logs the
#         distinct rows per layer against the 1,024 entries of the 10-bit cache (it must be overrun)
# Verdict exit codes: 0 PASS, 1 FAIL, 2 input error, 3 TRIPPED (a tripwire: report to the auditor, not a pass).
# Each dump runs two passes in one process: "prefill" (chunks of 512) and "decode" (chunks up to n-8, then 8
# single-token steps: the M <= 16 GEMM path and the history path), TP4 layout emulated on the one GPU.
set -u
MODE=${1:?gpu|cpu|insitu}; TAG=${2:?tag or dir}
B=$HOME/ai-lab/bench/2026-12-18-optb/engram
W=${W:-$HOME/ai-lab/optb/wt-v9c}
EVAL=$HOME/ai-lab/bench/2026-12-18-optb/eval
OUT=$B/v9c/gpu/$TAG
T=$W/tools/optb/v9c
PY=$B/venv/bin/python

if [ "$MODE" = gpu ]; then
  mkdir -p "$OUT"
  BIN=${BIN:-$(ls -t $HOME/ai-lab/optb/target-v9c/release/deps/onecat_models-* | grep -v '\.d$' | head -1)}
  export LD_LIBRARY_PATH=$W/build/cpp:/usr/local/cuda-12.8/lib64 CUDA_VISIBLE_DEVICES=0
  export ONECAT_ENGRAM_DIR=$HOME/ai-lab/optb/engram-sidecar ONECAT_V9C_GPU=0 ONECAT_V9C_TP=4
  echo "== $(date -Is) $TAG: binary $BIN ($(sha256sum "$BIN" | cut -c1-16)), commit $(git -C "$W" rev-parse --short HEAD)$(git -C "$W" diff --quiet HEAD || echo ' + DIRTY'), GPU 0"
  run_case() { # name ids line ntok dump cache_bits
    local name=$1 o=$OUT/$1
    rm -rf "$o"; mkdir -p "$o/gate"
    ( export ONECAT_V9C_IDS=$2 ONECAT_V9C_LINE=$3 ONECAT_V9C_NTOK=$4 ONECAT_V9C_DUMP=$5 ONECAT_V9C_OUT=$o/dump
      [ -n "$6" ] && export ONECAT_ENGRAM_CACHE_BITS=$6
      echo "== $name: ids $2 line $3 ntok $4 dump $5 cache_bits ${6:-default}"
      $PY -I $B/tools/gpu_gate.py --out "$o/gate" --busy-wait-s 3600 -- \
        "$BIN" --ignored --exact deepseek_v41::engram_v9c_check::engram_v9c_dump --nocapture --test-threads 1 )
    local rc=$?
    echo "== $name rc=$rc"; cat "$o/gate/cmd.log" 2>/dev/null | tail -20
    python3 -c "import json;d=json.load(open('$o/gate/gpu_cmd.json'));print('aer_diff',d['aer_diff'],'tripped',bool(d['tripped']),'vram_peak_mib',d['vram_peak_mib'],'s',round(d['seconds'],1))"
    [ $rc -eq 0 ] || { echo "STOP: $name failed or tripped"; exit $rc; }
  }
  run_case v9c1     "$EVAL/prompts/19-long-8k.ids" 0 64   full   ""
  run_case e2       "$EVAL/ppl/ppl.ids"            5 64   full   ""
  CN=${V9C_CACHE_NTOK:-0}   # 0 = all 7,588 tokens of prompt 19
  run_case v9c2-b24 "$EVAL/prompts/19-long-8k.ids" 0 "$CN" digest 24
  run_case v9c2-b10 "$EVAL/prompts/19-long-8k.ids" 0 "$CN" digest 10
  echo "== $(date -Is) GPU part done; next: run_v9c.sh cpu $TAG"
  exit 0
fi

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
REFARGS="--ref-dir $B/v9c/ref-1589ebaa --ckpt /srv/models/DeepSeek-V4.1-Flash-1214/ckpt"
say_rc() { case $1 in 0) echo PASS;; 1) echo FAIL;; 3) echo "TRIPPED (report to the auditor, not a pass)";; *) echo "input error";; esac; }

if [ "$MODE" = insitu ]; then
  D=$TAG   # the dump dir of the V9b capture run
  echo "== $(date -Is) V9c-s in situ on $D, tools $(git -C "$W" rev-parse --short HEAD)"
  $PY -I $T/engram_v9c_compare.py insitu "$D" --ids "$EVAL/prompts/03-en-summary.ids" --line 0; rc_r=$?
  [ $rc_r = 2 ] && exit 2
  nice $PY -I $T/engram_v9c_ref.py run --dump "$D/check" $REFARGS --sidecar $HOME/ai-lab/optb/engram-sidecar \
    --q5k-fixture $B/q5k_fixture.bin --modes exact,enginekv,native || { echo "REF ERROR"; exit 2; }
  $PY -I $T/engram_v9c_compare.py check "$D/check"; rc=$?
  echo "== V9c-s ranks rc=$rc_r ($(say_rc $rc_r)), verdict rc=$rc ($(say_rc $rc))"
  [ $rc_r = 0 ] && exit $rc
  exit 1
fi

[ "$MODE" = cpu ] || { echo "mode gpu|cpu|insitu"; exit 2; }
echo "== $(date -Is) $TAG CPU reference, tools $(git -C "$W" rev-parse --short HEAD), $(sha256sum $T/*.py | awk '{print substr($1,1,12), $2}' | xargs)"
rc_all=0
for c in v9c1 e2; do
  nice $PY -I $T/engram_v9c_ref.py run --dump "$OUT/$c/dump" $REFARGS --sidecar $HOME/ai-lab/optb/engram-sidecar \
    --q5k-fixture $B/q5k_fixture.bin --modes exact,enginekv,native || { echo "REF ERROR $c"; exit 2; }
  echo "== $c"
  $PY -I $T/engram_v9c_compare.py check "$OUT/$c/dump"; rc=$?; echo "== $c check rc=$rc ($(say_rc $rc))"
  [ $rc = 0 ] || rc_all=$([ $rc = 3 ] && [ $rc_all = 0 ] && echo 3 || echo 1)
done
$PY -I $T/engram_v9c_compare.py bits "$OUT/v9c2-b24/dump" "$OUT/v9c2-b10/dump"; rc=$?
echo "== v9c2 bits rc=$rc ($(say_rc $rc))"; [ $rc = 0 ] || rc_all=1
NT=$(python3 -c "import json;print(len(json.load(open('$OUT/v9c2-b10/dump/meta.json'))['tokens']))")
echo "== cache overrun evidence: distinct rows over the $NT tokens of the cache test (10 bits = 1,024 entries per layer)"
nice $PY -I $T/engram_v9c_ref.py distinct --ids "$EVAL/prompts/19-long-8k.ids" --line 0 --ntok "$NT" $REFARGS --slots 1024
echo "== $(date -Is) done rc_all=$rc_all"
exit $rc_all
