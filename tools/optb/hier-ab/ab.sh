#!/bin/bash
# ab.sh: the m4 hierarchical TP4 all-reduce A/B arm on optb/integ-hier (auditor CHECKPOINT-3 D, CHECKPOINT-4 C,
# lab-notes/optb/m4/AB-ARM.md). Forced tokens: 5 prompts x 64 positions, every position a 1-token request on the
# same continuation (F0's greedy answer), so all arms see identical contexts.
#
# CPU only:
#   ab.sh prep              eval-harness mirrors (verbatim copy of eval/evalh.py, sha256 checked; prompts/ = the A/B
#                           prompts only; one mirror for all 5 and one per prompt) + pin files; no GPU
#   ab.sh compare           every comparison whose runs exist -> $AB/compare/*.json, $AB/VERDICT.txt
# GPU (ONLY when the coordinator says so; the caller sets OPTB_GPU_GATE=APPROVED; each run = one `evalh.py run`
# with the GPU lock, GATE 3 watcher, comm check, code pin, and the server under ft-step.sh):
#   ab.sh F0                flat, merged tree: greedy answers (the continuation) + forced rows (--forced-all)
#   ab.sh Fpre              flat, PRE-merge tree (FT_PRE_WT, default ~/ai-lab/optb/wt-integ, must be clean at the
#                           merge's first parent): forced rows on F0's continuation -> merge check (bit-identical)
#   ab.sh P1 | P2           OPTB_HIER_ARM=p2p (exact), forced on F0's continuation, all 5 prompts, cap 1,800 s
#   ab.sh H1 | H2 [KEY...]  OPTB_HIER_ARM=host (exact), one run PER PROMPT (cap 300 s each, model load included),
#                           runs named H1-KEY; default: all 5 prompts in turn, stopping at the first failure
# Order (AB-ARM.md): F0, Fpre, compare(F0 vs Fpre must PASS), P1, P2, H1, H2, compare. Stop at any rc != 0.
set -u
cd "$(dirname "$0")" || exit 2
HERE=$PWD; W=$(cd ../../.. && pwd)
# shellcheck disable=SC1091
set -a; . ./ab.env; set +a
AB=${AB:-$HOME/ai-lab/bench/2026-12-18-optb/m4/ab}; EVAL=$HOME/ai-lab/bench/2026-12-18-optb/eval
PY=${PY:-$HOME/ai-lab/scratch/maya-ds/.venv/bin/python}; PORT=${PORT:-8095}
PRE_WT=${FT_PRE_WT:-$HOME/ai-lab/optb/wt-integ}
mkdir -p $AB/runs $AB/compare $AB/engine-logs
say(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a $AB/ab.log; }

mirror(){ # mirror NAME KEY... -> $AB/mirror/NAME (evalh.py copy + prompts subset)
  local m=$AB/mirror/$1; shift; mkdir -p $m/prompts
  cp $EVAL/evalh.py $m/evalh.py
  [ "$(sha256sum < $m/evalh.py)" = "$(sha256sum < $EVAL/evalh.py)" ] || { say "mirror: evalh.py copy differs"; exit 2; }
  python3 - "$EVAL/prompts" "$m/prompts" "$@" <<'PYEOF'
import json, shutil, sys
src, dst, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
man = json.load(open(src + "/manifest.json"))
sel = [p for p in man["prompts"] if p["file"][:-4] in keys]
assert len(sel) == len(keys), ("unknown prompt key", keys)
for p in sel:
    shutil.copy(src + "/" + p["file"], dst + "/" + p["file"])
man["prompts"] = sel
man["ab_subset_of"] = src
json.dump(man, open(dst + "/manifest.json", "w"), indent=1, ensure_ascii=False)
PYEOF
}

prep(){
  [ -z "$(git -C $W status --porcelain)" ] || { say "prep: $W has uncommitted files"; exit 2; }
  git -C $W rev-parse HEAD > $AB/pushed.sha
  # pre-merge tree = first parent of the newest merge of optb/m4 into this branch (the optb/integ commit merged)
  git -C $W rev-parse "$(git -C $W rev-list --merges -n1 HEAD)^1" > $AB/pushed-pre.sha
  mirror all $AB_PROMPTS
  for k in $AB_PROMPTS; do mirror $k $k; done
  say "prep: merged tree $W at $(cat $AB/pushed.sha) (pre-merge parent $(cat $AB/pushed-pre.sha)); evalh.py $(sha256sum < $EVAL/evalh.py | cut -c1-16); prompts: $AB_PROMPTS"
  say "prep: builds: lib $(sha256sum < $W/build/cpp/lib1cat_sm70.so | cut -c1-16) onecat $(sha256sum < $W/crates/target/release/onecat | cut -c1-16)"
  [ "$(git -C $PRE_WT rev-parse HEAD)" = "$(cat $AB/pushed-pre.sha)" ] && [ -z "$(git -C $PRE_WT status --porcelain)" ] \
    && say "prep: pre-merge tree $PRE_WT is clean at the parent: Fpre can run" \
    || say "prep: NOTE pre-merge tree $PRE_WT is NOT clean at $(cat $AB/pushed-pre.sha) (HEAD $(git -C $PRE_WT rev-parse --short HEAD)); Fpre needs a tree at the parent (set FT_PRE_WT)"
}

# run NAME ARM MIRROR TREE PIN PHASES [FORCED_FROM]
run(){
  local n=$1 arm=$2 mir=$3 tree=$4 pin=$5 ph=$6 ff=${7:-}
  [ "${OPTB_GPU_GATE:-}" = APPROVED ] || { say "REFUSED $n: GPU runs need OPTB_GPU_GATE=APPROVED (set by the caller after the coordinator's go)"; exit 2; }
  [ -e $AB/runs/$n/run.json ] && { say "REFUSED $n: $AB/runs/$n exists (runs are never overwritten)"; exit 2; }
  if [ "$arm" = flat ]; then unset OPTB_HIER_ARM; else export OPTB_HIER_ARM=$arm; fi
  export FT_BENCH=$AB FT_PIN_FILE=$pin FT_WT=$tree LOGDIR=$AB/engine-logs/$n PORT LD_LIBRARY_PATH=$tree/build/cpp
  say "== $n arm=$arm tree=$tree@$(cat $pin | cut -c1-9) phases=$ph ${ff:+forced-from $ff} prompts=$(python3 -c "import json;print(' '.join(p['file'][:-4] for p in json.load(open('$AB/mirror/$mir/prompts/manifest.json'))['prompts']))")"
  (cd $AB/mirror/$mir && $PY -I evalh.py run --kind openai --name $n --out $AB/runs/$n --url http://127.0.0.1:$PORT \
     --phases $ph ${ff:+--forced-from $ff} --forced-all --forced-n 64 --comm-check \
     --pin-repo $tree --pin-sha-file $pin \
     --launch "bash $W/tools/optb/first-token/ft-step.sh $n comm -- bash $tree/tools/optb/dsv41_mia_tp4.sh serve") \
     > $AB/runs/$n.out 2>&1
  local rc=$?
  say "== $n rc=$rc; step summary: $(grep -a 'SUMMARY \(hier\|$n rc\|aer\)' $AB/steps/$n/step.log 2>/dev/null | cut -c1-300 | tr '\n' '|')"
  return $rc
}

cmp_(){ # cmp_ MODE NAME A B
  local out=$AB/compare/$2.json
  $PY -I $HERE/ab_compare.py $1 "$3" "$4" --json $out 2>&1 | tee -a $AB/compare/summary.txt | sed "s/^/  [$2] /"
}

compare(){
  : > $AB/compare/summary.txt
  local h1="" h2=""
  for k in $AB_PROMPTS; do [ -e $AB/runs/H1-$k/run.json ] && h1="$h1,$AB/runs/H1-$k"; [ -e $AB/runs/H2-$k/run.json ] && h2="$h2,$AB/runs/H2-$k"; done
  h1=${h1#,}; h2=${h2#,}
  [ -e $AB/runs/Fpre/run.json ] && cmp_ identical merge-check-F0-vs-Fpre $AB/runs/Fpre $AB/runs/F0
  [ -e $AB/runs/P2/run.json ] && cmp_ identical P1-vs-P2 $AB/runs/P1 $AB/runs/P2
  [ -e $AB/runs/P1/run.json ] && cmp_ ab P1-vs-F0 $AB/runs/F0 $AB/runs/P1
  [ -n "$h1" ] && [ -n "$h2" ] && cmp_ identical H1-vs-H2 "$h1" "$h2"
  [ -n "$h1" ] && cmp_ ab H1-vs-F0 $AB/runs/F0 "$h1"
  { echo "m4 A/B verdicts $(date -u +%FT%TZ) (merged tree $(cat $AB/pushed.sha))"; cat $AB/compare/summary.txt; } > $AB/VERDICT.txt
  cat $AB/VERDICT.txt
}

case ${1:-} in
  prep) prep ;;
  compare) compare ;;
  F0) run F0 flat all $W $AB/pushed.sha correct,forced ;;
  Fpre) run Fpre flat all $PRE_WT $AB/pushed-pre.sha forced $AB/runs/F0 ;;
  P1|P2) run $1 p2p all $W $AB/pushed.sha forced $AB/runs/F0 ;;
  H1|H2) r=$1; shift; for k in ${*:-$AB_PROMPTS}; do run $r-$k host $k $W $AB/pushed.sha forced $AB/runs/F0 || exit $?; done ;;
  *) sed -n 2,22p "$0"; exit 2 ;;
esac
