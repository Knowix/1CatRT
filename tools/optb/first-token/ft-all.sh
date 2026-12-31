#!/bin/bash
# ft-all.sh: the GATE 2 first-token sequence of optb/integ (auditor CHECKPOINT-2 G, coordinator order):
#   pack (CPU, if missing) -> 01 layer dump (GPU 0) -> 02 CPU float64 check (stop on FAIL) -> 03 Engram Q5_K row decode
#   (GPU 0) -> 04-06 TP4+EP4 bench, Mia dense fp8, patched comm lib, prompts 01 / 04 / 12 of eval/prompts (greedy 48
#   tokens + top-20 logprob trace) -> 07 prompt 01 on the UNPATCHED comm lib -> 08 prompt 01 with DENSE_SOURCE=official
#   -> compare_lp (04 vs 07, 04 vs 08).
# Each GPU step = one `evalh.py gpu-cmd` (gpu.lock, idle GPUs, AER/Xid guard, VRAM) around ft-step.sh (in-run
# corrected-error/NVRM watcher, comm-line check, code pin, RSS). Stops at the first failing step.
# Usage: bash ft-all.sh [FIRST_STEP_NUMBER]   (results: ~/ai-lab/bench/2026-12-18-optb/m3/first-token/)
set -u
FROM=${1:-1}
B=$HOME/ai-lab/bench/2026-12-18-optb/m3/first-token; W=$HOME/ai-lab/optb/wt-integ; U=$HOME/ai-lab/optb/wt-integ-unp
T=$W/tools/optb; E=$HOME/ai-lab/bench/2026-12-18-optb/eval; PY=$HOME/ai-lab/scratch/maya-ds/.venv/bin/python
MIA=/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3; PACK=$HOME/ai-lab/optb/integ-packs/mia-tp4
TB=$(cat $B/test-bin.path); STEP=$T/first-token/ft-step.sh
mkdir -p $B/runs; exec > >(tee -a $B/ft-all.log) 2>&1
say(){ echo "[$(date -u +%FT%TZ)] $*"; }
grep -q "SHA256 OK" $HOME/ai-lab/bench/2026-12-18-optb/audit/dl.log || { say "REFUSED: audit/dl.log has no SHA256 OK"; exit 2; }
[ "$(git -C $W rev-parse HEAD)" = "$(cat $B/pushed.sha)" ] || { say "REFUSED: wt-integ HEAD is not pushed.sha"; exit 2; }
say "ft-all from step $FROM, commit $(cat $B/pushed.sha), test bin $TB"
export OPTB_GPU_GATE=APPROVED CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1; unset ONECAT_HIER_TP4

if [ ! -f $PACK/stage_info.json ]; then
  say "pack (CPU) -> $PACK"; LOGDIR=$B bash $T/dsv41_mia_tp4.sh pack > $B/pack.log 2>&1 || { say "PACK FAILED"; tail -20 $B/pack.log; exit 1; }
  tail -3 $B/pack.log
fi

gstep(){ # gstep NAME MODE(-|comm) -- [VAR=value ...] CMD ...
  local n=$1 mode=$2; shift 3
  local envs=(); while [[ "${1:-}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do envs+=("$1"); shift; done
  [ "$mode" = - ] && mode=""
  say "== step $n"
  (cd $E && $PY -I evalh.py gpu-cmd --out $B/runs/$n -- env "${envs[@]}" bash $STEP $n $mode -- "$@")
  local rc=$?
  say "== step $n rc=$rc; $(python3 -c "import json;d=json.load(open('$B/runs/$n/gpu_cmd.json'));print('evalh aer_diff',d['aer_diff'] or 'none','tripped',bool(d['tripped']),'vram_peak_mib',d['vram_peak_mib'],'s',round(d['seconds'],1))" 2>&1)"
  cat $B/steps/$n/summary.txt 2>/dev/null
  [ $rc = 0 ] || { say "STOP at step $n (rc $rc)"; exit $rc; }
}
prompt(){ python3 -c "import json,sys;print(next(p['prompt_text'] for p in json.load(open('$E/prompts/manifest.json'))['prompts'] if p['n']==$1),end='')"; }
num(){ echo $((10#${1%%-*})); }
run(){ local n=$1; [ $(num $n) -ge $FROM ] || return 0; gstep "$@"; }

GT="--greedy-repeats 1 --greedy-logprobs 20"
run 01-layer-dump - -- CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$W/build/cpp ONECAT_EXL3_DIR=$MIA ONECAT_INTEG_CHECK_OUT=$B/layer-dump \
  ONECAT_INTEG_GPU=0 $TB --ignored --exact deepseek_v41::exl3_gpu_check::exl3_integ_layer_dump --nocapture --test-threads 1
if [ 2 -ge $FROM ]; then
  say "== step 02-layer-check (CPU)"
  python3 -I $T/integ_layer_check.py --mia $MIA --dump $B/layer-dump --ref-module $HOME/ai-lab/bench/2026-12-18-optb/dense/dense_ref.py \
    --json $B/layer-check.json > $B/layer-check.log 2>&1; rc=$?; cat $B/layer-check.log
  [ $rc = 0 ] || { say "STOP: layer check FAILED (rc $rc)"; exit 1; }
fi
run 03-engram-row - -- CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$W/build/cpp ONECAT_ENGRAM_DIR=$HOME/ai-lab/optb/engram-sidecar \
  ONECAT_ENGRAM_Q5K_FIXTURE=$HOME/ai-lab/bench/2026-12-18-optb/engram/q5k_fixture.bin \
  $TB --ignored --exact deepseek_v41::engram_tests::q5k_gpu_decode_matches_cpu_gpu --nocapture --test-threads 1
i=4
for p in 1 4 12; do
  n=$(printf "%02d-mia-p%02d" $i $p)
  run $n comm -- LD_LIBRARY_PATH=$W/build/cpp DENSE_SOURCE=mia LOGDIR=$B/steps/$n "PROMPT=$(prompt $p)" bash $T/dsv41_mia_tp4.sh first-token $GT
  i=$((i+1))
done
run 07-mia-p01-unpatched comm -- REPO=$U ONECAT=$W/crates/target/release/onecat LD_LIBRARY_PATH=$U/build/cpp DENSE_SOURCE=mia \
  LOGDIR=$B/steps/07-mia-p01-unpatched "PROMPT=$(prompt 1)" bash $T/dsv41_mia_tp4.sh first-token $GT
run 08-official-p01 comm -- LD_LIBRARY_PATH=$W/build/cpp DENSE_SOURCE=official LOGDIR=$B/steps/08-official-p01 "PROMPT=$(prompt 1)" \
  bash $T/dsv41_mia_tp4.sh first-token $GT
say "== compare top-20 logprobs"
python3 -I $T/first-token/compare_lp.py $B/steps/04-mia-p01/step.log $B/steps/07-mia-p01-unpatched/step.log --json $B/cmp-patched-vs-unpatched.json
python3 -I $T/first-token/compare_lp.py $B/steps/04-mia-p01/step.log $B/steps/08-official-p01/step.log --json $B/cmp-mia-vs-official.json
say "ft-all DONE"
