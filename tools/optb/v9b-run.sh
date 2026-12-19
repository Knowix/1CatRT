#!/bin/bash
# v9b-run.sh: auditor CHECKPOINT-4 V9b. Routed EP4 4-rank sum vs the all-expert reference on layers 1, 14, 20, 39,
# with REAL router outputs for REAL tokens (prompt 03, the first 512-token prefill chunk, rows 0..63 captured).
# Run from the merged optb/integ worktree (ft-step.sh's code pin wants wt-integ clean at pushed.sha).
#   bash v9b-run.sh plan      CPU   working set per layer and rank from checkpoint metadata (no CUDA context)
#   bash v9b-run.sh dryrun    CPU   mock capture + replay -> v9b_check.py, positive + 4 planted faults
#   bash v9b-run.sh capture   GPU   4 GPUs: one M3-config engine step (vrun.sh, prompt 03) with the moe_dump hook on
#   bash v9b-run.sh replay    GPU   GPU 0 only: exl3_v9b_routed_layers on the capture (like GATE 3 step 09)
#   bash v9b-run.sh check     CPU   v9b_check.py (float64 reference, 16 tokens, 4 jobs) -> V9B PASS / FAIL
# GPU steps go through evalh.py gpu-cmd + ft-step.sh (gpu.lock, idle GPUs, AER/Xid guard, 100 ms VRAM, code pin),
# exactly like step 09. rc 99 = BLOCKED: stop ALL GPU work.
set -u
WHAT=${1:?plan | dryrun | capture | replay | check}
W=${W:-$HOME/ai-lab/optb/wt-integ}; T=$W/tools/optb
V=$HOME/ai-lab/bench/2026-12-18-optb/m3/validation; V9=${V9:-$V/v9b}
E=$HOME/ai-lab/bench/2026-12-18-optb/eval; PY=$HOME/ai-lab/scratch/maya-ds/.venv/bin/python
MIA=/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3; REF=$HOME/ai-lab/bench/2026-12-18-optb/dense/dense_ref.py
LAYERS=${LAYERS:-1,14,20,39}; TOKENS=${TOKENS:-16}; JOBS=${JOBS:-4}
mkdir -p $V9/runs $V9/steps; exec > >(tee -a $V9/v9b-run.log) 2>&1
say(){ echo "[$(date -u +%FT%TZ)] $*"; }
testbin(){ # the onecat-models test binary of $W (builds it if needed; CARGO_BUILD_JOBS=4)
  (cd $W/crates && CARGO_BUILD_JOBS=4 ONECAT_SM70_LIB_DIR=$W/build/cpp cargo test --release -p onecat-models --no-run 2>&1) \
    | grep -oE 'target/release/deps/onecat_models-[0-9a-f]+' | tail -1 | sed "s#^#$W/crates/#"
}
say "v9b-run $WHAT, W=$W ($(git -C $W rev-parse --short HEAD)), V9=$V9, layers $LAYERS"

case $WHAT in
plan)
  TB=$(testbin); [ -x "$TB" ] || { say "no test binary"; exit 2; }
  CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=$W/build/cpp ONECAT_EXL3_DIR=$MIA ONECAT_V9B_LAYERS=0,$LAYERS ONECAT_V9B_TOKENS=64 \
    ONECAT_EXL3_KSPLIT=1 $TB --ignored --exact deepseek_v41::exl3_gpu_check::exl3_v9b_plan --nocapture --test-threads 1 \
    > $V9/plan.log 2>&1; rc=$?; grep -a V9B_PLAN $V9/plan.log; exit $rc
  ;;
dryrun)
  rm -rf $V9/dryrun
  nice python3 -I $T/v9b_mock.py --mia $MIA --ref-module $REF --out $V9/dryrun --layers 1,39 --tokens 2 --jobs $JOBS \
    > $V9/dryrun.log 2>&1; rc=$?; grep -a 'DRYRUN\|V9B_DRYRUN' $V9/dryrun.log; exit $rc
  ;;
capture)
  [ -e $V9/capture ] && { say "REFUSED: $V9/capture exists (the hook never overwrites; move it away first)"; exit 2; }
  M3CFG=$T/m3val/m3-config.env bash $T/m3val/vrun.sh v9b-capture 3 ONECAT_DSV41_MOE_DUMP_DIR=$V9/capture \
    ONECAT_DSV41_MOE_DUMP_LAYERS=$LAYERS ONECAT_DSV41_MOE_DUMP_ROWS=64
  rc=$?
  grep -a 'routed-MoE capture written' $V/steps/v9b-capture/step.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-220
  ls -l $V9/capture/L*/meta_r*.json 2>/dev/null | wc -l | xargs -I{} echo "meta files: {} (want 4 per layer)"
  exit $rc
  ;;
replay)
  TB=$(testbin); [ -x "$TB" ] || { say "no test binary"; exit 2; }
  export OPTB_GPU_GATE=APPROVED CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1; unset ONECAT_HIER_TP4
  n=v9b-replay
  (cd $E && $PY -I evalh.py gpu-cmd --out $V9/runs/$n -- env FT_STEPS_DIR=$V9/steps LOGDIR=$V9/steps/$n \
    CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$W/build/cpp ONECAT_EXL3_DIR=$MIA ONECAT_INTEG_GPU=0 ONECAT_EXL3_KSPLIT=1 \
    ONECAT_V9B_CAPTURE=$V9/capture ONECAT_V9B_LAYERS=$LAYERS ONECAT_INTEG_CHECK_OUT=$V9/replay \
    bash $T/first-token/ft-step.sh $n -- \
    $TB --ignored --exact deepseek_v41::exl3_gpu_check::exl3_v9b_routed_layers --nocapture --test-threads 1)
  rc=$?
  say "== $n rc=$rc; $(python3 -c "import json;d=json.load(open('$V9/runs/$n/gpu_cmd.json'));print('evalh aer_diff',d['aer_diff'] or 'none','tripped',bool(d['tripped']),'vram_peak_mib',d['vram_peak_mib'],'s',round(d['seconds'],1))" 2>&1)"
  grep -a 'V9B' $V9/steps/$n/step.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-260
  cat $V9/steps/$n/summary.txt 2>/dev/null
  [ $rc = 99 ] && say "BLOCKED at $n: stop ALL GPU work"
  exit $rc
  ;;
check)
  nice python3 -I $T/v9b_check.py --mia $MIA --ref-module $REF --replay $V9/replay --capture $V9/capture \
    --layers $LAYERS --tokens $TOKENS --jobs $JOBS --cache $V9/refcache --json $V9/v9b-check.json > $V9/v9b-check.log 2>&1
  rc=$?; grep -a '^V9B' $V9/v9b-check.log; exit $rc
  ;;
*) echo "unknown: $WHAT"; exit 2 ;;
esac
