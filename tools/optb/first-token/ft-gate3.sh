#!/bin/bash
# ft-gate3.sh: the GATE 3 first-token runs of optb/integ (auditor CHECKPOINT-3 G, "GATE 3" in RULES.md).
#   bash ft-gate3.sh layer                      GPU 0: layer dump, dense TP4 ranks 0-3 + routed EP4 on all 4 ranks,
#                                               then the CPU check incl. "4 rank outputs add up" (CHECKPOINT-3 A)
#   bash ft-gate3.sh run1                       TEST-ONLY measuring run: headroom 1,024 MiB, head copies + prefix
#                                               cache as built, VRAM trace on, prompt 01
#   bash ft-gate3.sh run2 HEADROOM COPIES SNAP  bar run: HEADROOM >= 1,774 MiB (from run 1's trace), COPIES =
#                                               all|int8|none, SNAP = 1|0 (prefix snapshots); prompt 01, then
#                                               compare_lp against run 1 (top-20 must be bit-identical)
# Every GPU step: evalh.py gpu-cmd (gpu.lock, idle GPUs, AER/Xid guard) around ft-step.sh (GATE 3 AER table from
# the first second, 100 ms nvidia-smi, ONECAT_* print, code pin, comm check, RSS).
# Fixed for both engine runs: 16K context, chunk 512, 1 stream, dense fp8 (Mia), MTP off, no CUDA graphs,
# ONECAT_HIER_TP4 unset, greedy 48 tokens x 2 rounds with top-20 logprob bits, one 512-token prefill tier + 16 decode.
set -u
WHAT=${1:?layer | run1 | run2 HEADROOM COPIES SNAP}
B=$HOME/ai-lab/bench/2026-12-18-optb/m3/first-token; W=$HOME/ai-lab/optb/wt-integ
T=$W/tools/optb; E=$HOME/ai-lab/bench/2026-12-18-optb/eval; PY=$HOME/ai-lab/scratch/maya-ds/.venv/bin/python
MIA=/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3
TB=$(cat $B/test-bin.path); STEP=$T/first-token/ft-step.sh
mkdir -p $B/runs; exec > >(tee -a $B/ft-gate3.log) 2>&1
say(){ echo "[$(date -u +%FT%TZ)] $*"; }
grep -q "SHA256 OK" $HOME/ai-lab/bench/2026-12-18-optb/audit/dl.log || { say "REFUSED: audit/dl.log has no SHA256 OK"; exit 2; }
[ "$(git -C $W rev-parse HEAD)" = "$(cat $B/pushed.sha)" ] || { say "REFUSED: wt-integ HEAD is not pushed.sha"; exit 2; }
say "ft-gate3 $*, commit $(cat $B/pushed.sha), test bin $TB"
export OPTB_GPU_GATE=APPROVED CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1; unset ONECAT_HIER_TP4

gstep(){ # gstep NAME MODE(-|comm) -- [VAR=value ...] CMD ...
  local n=$1 mode=$2; shift 3
  local envs=(); while [[ "${1:-}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do envs+=("$1"); shift; done
  [ "$mode" = - ] && mode=""
  say "== step $n"
  (cd $E && $PY -I evalh.py gpu-cmd --out $B/runs/$n -- env "${envs[@]}" bash $STEP $n $mode -- "$@")
  local rc=$?
  say "== step $n rc=$rc; $(python3 -c "import json;d=json.load(open('$B/runs/$n/gpu_cmd.json'));print('evalh aer_diff',d['aer_diff'] or 'none','tripped',bool(d['tripped']),'vram_peak_mib',d['vram_peak_mib'],'s',round(d['seconds'],1))" 2>&1)"
  cat $B/steps/$n/summary.txt 2>/dev/null
  [ $rc = 99 ] && say "BLOCKED at step $n: uncorrectable AER / Xid / NVRM - stop ALL GPU work"
  [ $rc = 0 ] || { say "STOP at step $n (rc $rc)"; exit $rc; }
}
prompt(){ python3 -c "import json,sys;print(next(p['prompt_text'] for p in json.load(open('$E/prompts/manifest.json'))['prompts'] if p['n']==$1),end='')"; }
engine(){ # engine NAME HEADROOM COPIES SNAP
  gstep $1 comm -- LD_LIBRARY_PATH=$W/build/cpp DENSE_SOURCE=mia LOGDIR=$B/steps/$1 "PROMPT=$(prompt 1)" \
    ONECAT_DSV41_KV_HEADROOM_MIB=$2 LMHEAD_COPIES=$3 PREFIX_SNAPSHOTS=$4 ONECAT_DSV41_VRAM_TRACE=1 \
    MAX_CONTEXT=16384 PREFILL_CHUNK=512 PLENS=512 DSTEPS=16 \
    bash $T/dsv41_mia_tp4.sh first-token --greedy-repeats 1 --greedy-logprobs 20
  say "VRAM trace of $1:"; grep -a 'DSV41 VRAM\|KV sizing\|KV\] resident' $B/steps/$1/step.log | sed 's/\x1b\[[0-9;]*m//g'
}

case $WHAT in
layer)
  gstep 09-layer-dump4 - -- CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$W/build/cpp ONECAT_EXL3_DIR=$MIA \
    ONECAT_INTEG_CHECK_OUT=$B/layer-dump4 ONECAT_INTEG_GPU=0 \
    $TB --ignored --exact deepseek_v41::exl3_gpu_check::exl3_integ_layer_dump --nocapture --test-threads 1
  say "== layer check 4 ranks (CPU)"
  python3 -I $T/integ_layer_check.py --mia $MIA --dump $B/layer-dump4 --ref-module $HOME/ai-lab/bench/2026-12-18-optb/dense/dense_ref.py \
    --json $B/layer-check4.json > $B/layer-check4.log 2>&1; rc=$?; cat $B/layer-check4.log
  [ $rc = 0 ] || { say "STOP: layer check FAILED (rc $rc)"; exit 1; }
  ;;
run1)
  [ -f $B/layer-check4.json ] && grep -q '"pass": true' $B/layer-check4.json || { say "REFUSED: 4-rank layer check not passed yet (ft-gate3.sh layer)"; exit 2; }
  say "RUN 1 = TEST-ONLY (headroom 1,024 MiB: above 30,720 MiB by construction; not an M3 result)"
  engine 10-run1-testonly 1024 all 1
  ;;
run2)
  H=${2:?headroom MiB}; C=${3:?all|int8|none}; S=${4:?1|0}
  [ "$H" -ge 1774 ] || { say "REFUSED: run 2 headroom $H < 1,774 MiB (GATE 3)"; exit 2; }
  [ -f $B/steps/10-run1-testonly/summary.txt ] || { say "REFUSED: run 1 missing"; exit 2; }
  engine 11-run2-bar $H $C $S
  say "== prompt 01 top-20: run 1 vs run 2 (must be bit-identical)"
  python3 -I $T/first-token/compare_lp.py $B/steps/10-run1-testonly/step.log $B/steps/11-run2-bar/step.log --json $B/cmp-run1-vs-run2.json
  ;;
*) say "unknown: $WHAT"; exit 2 ;;
esac
say "ft-gate3 $WHAT DONE"
