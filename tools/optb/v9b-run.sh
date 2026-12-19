#!/bin/bash
# v9b-run.sh: auditor CHECKPOINT-4 V9b with the CHECKPOINT-6 section 1 conditions (binding). Routed EP4 4-rank sum vs
# the all-expert reference on layers 1, 14, 20, 39, with REAL router outputs for REAL tokens (prompt 03, the first
# 512-token prefill chunk, rows 0..63 = positions 0..63). The same capture run also writes the V9c-s in-situ Engram
# dump (CHECKPOINT-6 section 2, tools/optb/v9c on optb/v9c-tools).
# Run from the merged optb/integ worktree (ft-step.sh's code pin wants wt-integ clean at pushed.sha).
#   bash v9b-run.sh plan      CPU   working set per layer and rank from checkpoint metadata (no CUDA context)
#   bash v9b-run.sh dryrun    CPU   mock capture + replay -> v9b_check.py, positive + planted faults
#   bash v9b-run.sh capture   GPU   4 GPUs: one M3-config engine step (vrun.sh, prompt 03), MoE + Engram hooks on
#   bash v9b-run.sh hookoff   GPU   4 GPUs: the same step, same binary and M3 config, hook variables unset
#   bash v9b-run.sh cmp       CPU   compare_lp of capture vs hookoff (48 greedy rows, top-20 bits): want 48/48
#   bash v9b-run.sh replay    GPU   GPU 0 only: exl3_v9b_routed_layers on the capture (like GATE 3 step 09)
#   bash v9b-run.sh check     CPU   v9b_check.py: every section-1 condition -> one V9B PASS / FAIL / REPORT line
#   bash v9b-run.sh insitu    CPU   V9c-s: tools/optb/v9c/run_v9c.sh insitu on the Engram dump of the capture run
# Order: plan, dryrun, capture, hookoff, cmp, replay, check, insitu. GPU steps go through evalh.py gpu-cmd +
# ft-step.sh (gpu.lock, idle GPUs, AER/Xid guard, 100 ms VRAM, code pin), exactly like step 09. rc 99 = BLOCKED:
# stop ALL GPU work. The capture and hookoff launch lines differ ONLY by the ONECAT_DSV41_*_DUMP_* overrides
# (vrun.sh prints "overrides: ..."; ft-step.sh prints every ONECAT_* variable).
set -u
# hook variables come ONLY from the capture line below, never from the caller's environment
unset ${!ONECAT_DSV41_MOE_DUMP_@} ${!ONECAT_DSV41_ENGRAM_DUMP_@}
WHAT=${1:?plan | dryrun | capture | hookoff | cmp | replay | check | insitu}
W=${W:-$HOME/ai-lab/optb/wt-integ}; T=$W/tools/optb
V=$HOME/ai-lab/bench/2026-12-18-optb/m3/validation; V9=${V9:-$V/v9b}
E=$HOME/ai-lab/bench/2026-12-18-optb/eval; PY=$HOME/ai-lab/scratch/maya-ds/.venv/bin/python
MIA=/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3; REF=$HOME/ai-lab/bench/2026-12-18-optb/dense/dense_ref.py
LAYERS=${LAYERS:-1,14,20,39}; TOKENS=${TOKENS:-16}; JOBS=${JOBS:-4}; BAR_MIB=30720
P03=$E/prompts/03-en-summary.ids; CMPJ=$V/cmp-v9b-capture-vs-v9b-hookoff.json
mkdir -p $V9/runs $V9/steps; exec > >(tee -a $V9/v9b-run.log) 2>&1
say(){ echo "[$(date -u +%FT%TZ)] $*"; }
testbin(){ # the onecat-models test binary of $W (builds it if needed; CARGO_BUILD_JOBS=4)
  (cd $W/crates && CARGO_BUILD_JOBS=4 ONECAT_SM70_LIB_DIR=$W/build/cpp cargo test --release -p onecat-models --no-run 2>&1) \
    | grep -oE 'target/release/deps/onecat_models-[0-9a-f]+' | tail -1 | sed "s#^#$W/crates/#"
}
peak(){ # per-GPU peak of one gated run; fails if any GPU is over the bar
  python3 - "$1" "$BAR_MIB" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); bar = int(sys.argv[2]); p = d.get('vram_peak_mib') or {}
over = {g: m for g, m in p.items() if m > bar}
print('per-GPU peak MiB', p, 'bar', bar, 'OVER' if over or not p else 'ok', over or '')
sys.exit(1 if over or not p else 0)
PY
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
  for d in $V9/capture $V9/capture-engram; do
    [ -e $d ] && { say "REFUSED: $d exists (the hooks never overwrite; move it away first)"; exit 2; }; done
  M3CFG=$T/m3val/m3-config.env bash $T/m3val/vrun.sh v9b-capture 3 ONECAT_DSV41_MOE_DUMP_DIR=$V9/capture \
    ONECAT_DSV41_MOE_DUMP_LAYERS=$LAYERS ONECAT_DSV41_MOE_DUMP_ROWS=64 ONECAT_DSV41_ENGRAM_DUMP_DIR=$V9/capture-engram
  rc=$?
  python3 -I $T/v9b_check.py --lines-only --step-log $V/steps/v9b-capture/step.log --layers $LAYERS --prompt-ids $P03
  lrc=$?; peak $V/runs/v9b-capture/gpu_cmd.json; prc=$?
  say "capture rc=$rc, capture lines rc=$lrc, peak rc=$prc"; [ $rc != 0 ] && exit $rc; exit $(( lrc || prc ))
  ;;
hookoff)
  M3CFG=$T/m3val/m3-config.env bash $T/m3val/vrun.sh v9b-hookoff 3
  rc=$?; peak $V/runs/v9b-hookoff/gpu_cmd.json; prc=$?
  n=$(grep -ac 'diag capture written' $V/steps/v9b-hookoff/step.log); say "hookoff rc=$rc, peak rc=$prc, capture lines $n (want 0)"
  [ $rc != 0 ] && exit $rc; [ "$n" = 0 ] || exit 1; exit $prc
  ;;
cmp)
  bash $T/m3val/vrun.sh cmp v9b-capture v9b-hookoff
  python3 - $CMPJ <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); ok = d['steps_compared'] == 48 and d['bit_identical_steps'] == 48
print(f"V9B_HOOK hook-on vs hook-off: {d['bit_identical_steps']}/{d['steps_compared']} bit-identical (want 48/48) ->",
      'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
PY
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
  peak $V9/runs/$n/gpu_cmd.json || { [ $rc = 0 ] && rc=1; }
  [ $rc = 99 ] && say "BLOCKED at $n: stop ALL GPU work"
  exit $rc
  ;;
check)
  nice python3 -I $T/v9b_check.py --mia $MIA --ref-module $REF --replay $V9/replay --capture $V9/capture \
    --layers $LAYERS --tokens $TOKENS --jobs $JOBS --cache $V9/refcache --json $V9/v9b-check.json \
    --step-log $V/steps/v9b-capture/step.log --vrun-log $V/vrun.log --prompt-ids $P03 --hook-cmp $CMPJ --bar-mib $BAR_MIB \
    --gpu-json capture=$V/runs/v9b-capture/gpu_cmd.json --gpu-json hookoff=$V/runs/v9b-hookoff/gpu_cmd.json \
    --gpu-json replay=$V9/runs/v9b-replay/gpu_cmd.json > $V9/v9b-check.log 2>&1
  rc=$?; grep -a '^V9B' $V9/v9b-check.log; exit $rc
  ;;
insitu)
  [ -f $T/v9c/run_v9c.sh ] || { say "no $T/v9c/run_v9c.sh: run from the merged tree (optb/v9c-tools)"; exit 2; }
  W=$W bash $T/v9c/run_v9c.sh insitu $V9/capture-engram > $V9/v9c-insitu.log 2>&1; rc=$?
  tail -20 $V9/v9c-insitu.log; say "V9c-s insitu rc=$rc (0 PASS, 1 FAIL, 2 input error, 3 TRIPPED: report)"; exit $rc
  ;;
*) echo "unknown: $WHAT"; exit 2 ;;
esac
