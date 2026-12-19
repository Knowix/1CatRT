#!/bin/bash
# vrun.sh: one M3 validation engine step of optb/integ (auditor CHECKPOINT-4 / GATE 4), `onecat bench` mode.
#   bash vrun.sh NAME PROMPT_N [VAR=value ...]   one engine load: prompt N of eval/prompts (greedy 48 tokens, with and
#                                               without top-20 logprob bits) + one 512-token prefill tier + 16 decode
#   bash vrun.sh cmp NAME_A NAME_B              compare_lp (top-20 bits, round 0) of two steps -> cmp-A-vs-B.json
# VARs go to dsv41_mia_tp4.sh; defaults = GATE 3 run 2: ONECAT_DSV41_KV_HEADROOM_MIB=1870 LMHEAD_COPIES=none
# PREFIX_SNAPSHOTS=1 VP_EMBED=0 GRAPHS=0 MAX_CONTEXT=16384 PREFILL_CHUNK=512 PLENS=512 DSTEPS=16 (later VARs win).
# Unpatched comm lib: REPO=~/ai-lab/optb/wt-integ-unp LD_LIBRARY_PATH=~/ai-lab/optb/wt-integ-unp/build/cpp.
# Every step: evalh.py gpu-cmd (gpu.lock, idle GPUs, AER/Xid guard) around ft-step.sh (GATE 3 watcher on the shared
# m4 history + BLOCKED marker, 100 ms nvidia-smi, ONECAT_* print, code pin, comm check, RSS). Steps land in
# ~/ai-lab/bench/2026-12-18-optb/m3/validation/steps/NAME. rc 99 = BLOCKED (stop ALL GPU work).
set -u
V=$HOME/ai-lab/bench/2026-12-18-optb/m3/validation; B=$HOME/ai-lab/bench/2026-12-18-optb/m3/first-token
W=$HOME/ai-lab/optb/wt-integ; T=$W/tools/optb; E=$HOME/ai-lab/bench/2026-12-18-optb/eval; PY=$HOME/ai-lab/scratch/maya-ds/.venv/bin/python
mkdir -p $V/runs $V/steps; exec > >(tee -a $V/vrun.log) 2>&1
say(){ echo "[$(date -u +%FT%TZ)] $*"; }
if [ "$1" = cmp ]; then
  say "== compare $2 vs $3"
  python3 -I $T/first-token/compare_lp.py $V/steps/$2/step.log $V/steps/$3/step.log --json $V/cmp-$2-vs-$3.json; exit $?
fi
NAME=$1; P=$2; shift 2
# M3CFG=path/to/m3-config.env: the pre-registered M3 configuration, applied after the run-2 defaults (later args win)
CFG=(); [ -n "${M3CFG:-}" ] && mapfile -t CFG < <(grep -vE '^\s*(#|$)' "$M3CFG")
[ "$(git -C $W rev-parse HEAD)" = "$(cat $B/pushed.sha)" ] || { say "REFUSED: wt-integ HEAD is not pushed.sha"; exit 2; }
prompt(){ python3 -c "import json,sys;print(next(p['prompt_text'] for p in json.load(open('$E/prompts/manifest.json'))['prompts'] if p['n']==$1),end='')"; }
export OPTB_GPU_GATE=APPROVED CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1; unset ONECAT_HIER_TP4
say "== step $NAME prompt $P, commit $(cat $B/pushed.sha), M3CFG=${M3CFG:-none} (${CFG[*]}), overrides: $*"
(cd $E && $PY -I evalh.py gpu-cmd --out $V/runs/$NAME -- env FT_STEPS_DIR=$V/steps LD_LIBRARY_PATH=$W/build/cpp DENSE_SOURCE=mia \
  LOGDIR=$V/steps/$NAME "PROMPT=$(prompt $P)" ONECAT_DSV41_KV_HEADROOM_MIB=1870 LMHEAD_COPIES=none PREFIX_SNAPSHOTS=1 VP_EMBED=0 \
  GRAPHS=0 MAX_CONTEXT=16384 PREFILL_CHUNK=512 PLENS=512 DSTEPS=16 ONECAT_DSV41_VRAM_TRACE=1 "${CFG[@]}" "$@" \
  bash $T/first-token/ft-step.sh $NAME comm -- bash $T/dsv41_mia_tp4.sh first-token --greedy-repeats 1 --greedy-logprobs 20)
rc=$?
say "== step $NAME rc=$rc; $(python3 -c "import json;d=json.load(open('$V/runs/$NAME/gpu_cmd.json'));print('evalh aer_diff',d['aer_diff'] or 'none','tripped',bool(d['tripped']),'vram_peak_mib',d['vram_peak_mib'],'s',round(d['seconds'],1))" 2>&1)"
grep -av dsv41_vram $V/steps/$NAME/summary.txt 2>/dev/null | cut -c1-400
say "VRAM trace (rank 1) + KV:"; grep -a 'DSV41 VRAM\|KV sizing\|KV\] resident' $V/steps/$NAME/step.log | sed 's/\x1b\[[0-9;]*m//g' | grep -a 'rank=1 \|KV\] resident' | sed -E 's/^.*Z +INFO [a-z_0-9:]+ //' | cut -c1-260
grep -a 'non-finite\|NaN\|panicked\|Error:' $V/steps/$NAME/step.log | head -3
[ $rc = 99 ] && say "BLOCKED at $NAME: stop ALL GPU work"
exit $rc
