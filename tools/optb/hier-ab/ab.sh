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
#   ab.sh Fpre              flat, PRE-merge tree FT_PRE_WT (default ~/ai-lab/optb/wt-integ): clean, pinned to the
#                           optb/integ commit merged into this tree; forced rows on F0's continuation -> merge check
#   ab.sh H1 | H2 [KEY...]  OPTB_HIER_ARM=host (exact), one run PER PROMPT (cap 300 s each, model load included),
#                           runs named H1-KEY; default: all 5 prompts in turn, stopping at the first failure
#   ab.sh P1 | P2           OPTB_HIER_ARM=p2p (exact), forced on F0's continuation, all 5 prompts, cap 1,800 s;
#                           refused unless AB_STAGE=s4 (CHECKPOINT-5: P2P arms only after the V4 fix passes)
# AB_STAGE (stage tag, e.g. s4) suffixes every run name (F0-s4, ...); compare then also checks F0 vs F0-s4 (the
# stage-1 host results stand only if they are bit-identical) and H1 vs P1 (expected identical, THEORETICAL).
# Order (AB-ARM.md, CHECKPOINT-5 section 3): stage 1 = F0, Fpre, compare, H1, H2, compare (optional, idle GPU time);
# stage 2 (AB_STAGE=s4, after the V4 fix) = prep, F0, Fpre, compare, P1, P2, compare. Stop at any rc != 0.
set -u
cd "$(dirname "$0")" || exit 2
HERE=$PWD; W=$(cd ../../.. && pwd)
# shellcheck disable=SC1091
set -a; . ./ab.env; set +a
AB=${AB:-$HOME/ai-lab/bench/2026-12-18-optb/m4/ab}; EVAL=$HOME/ai-lab/bench/2026-12-18-optb/eval
PY=${PY:-$HOME/ai-lab/scratch/maya-ds/.venv/bin/python}; PORT=${PORT:-8095}
PRE_WT=${FT_PRE_WT:-$HOME/ai-lab/optb/wt-integ}
SFX=${AB_STAGE:+-$AB_STAGE}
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
  # pre-merge tree = the clean optb/integ tree FT_PRE_WT; its HEAD must be fully merged into this tree
  local pre; pre=$(git -C $PRE_WT rev-parse HEAD)
  [ -z "$(git -C $PRE_WT status --porcelain)" ] || { say "prep: $PRE_WT has uncommitted files"; exit 2; }
  [ "$(git -C $W merge-base HEAD $pre)" = "$pre" ] || { say "prep: $PRE_WT HEAD $pre is not merged into $W (re-merge first)"; exit 2; }
  echo $pre > $AB/pushed-pre.sha
  mirror all $AB_PROMPTS
  for k in $AB_PROMPTS; do mirror $k $k; done
  say "prep: merged tree $W at $(cat $AB/pushed.sha) (pre-merge parent $(cat $AB/pushed-pre.sha)); evalh.py $(sha256sum < $EVAL/evalh.py | cut -c1-16); prompts: $AB_PROMPTS"
  say "prep: builds: lib $(sha256sum < $W/build/cpp/lib1cat_sm70.so | cut -c1-16) onecat $(sha256sum < $W/crates/target/release/onecat | cut -c1-16)"
  say "prep: pre-merge tree $PRE_WT is clean at $pre and merged into $W: Fpre can run"
  say "prep: effective arm settings: $(set -a; . ./ab.env; for v in MAX_CONTEXT PREFILL_CHUNK MAX_CONC VP_EMBED LMHEAD_COPIES PREFIX_SNAPSHOTS ONECAT_DSV41_KV_HEADROOM_MIB GRAPHS DENSE_SOURCE ONECAT_DSV41_DENSE_FORMAT ONECAT_ENGRAM_CACHE_BITS ONECAT_EXL3_KSPLIT ONECAT_EXL3_MOE_TOKEN_CHUNK REQ_TIMEOUT_S; do printf '%s=%s ' $v "${!v}"; done)"
}

# run NAME ARM MIRROR TREE PIN PHASES [FORCED_FROM]
run(){
  local n=$1 arm=$2 mir=$3 tree=$4 pin=$5 ph=$6 ff=${7:-}
  [ "${OPTB_GPU_GATE:-}" = APPROVED ] || { say "REFUSED $n: GPU runs need OPTB_GPU_GATE=APPROVED (set by the caller after the coordinator's go)"; exit 2; }
  [ -e $AB/runs/$n/run.json ] && { say "REFUSED $n: $AB/runs/$n exists (runs are never overwritten)"; exit 2; }
  if [ "$arm" = flat ]; then unset OPTB_HIER_ARM; else export OPTB_HIER_ARM=$arm; fi
  export FT_BENCH=$AB FT_PIN_FILE=$pin FT_WT=$tree LOGDIR=$AB/engine-logs/$n PORT LD_LIBRARY_PATH=$tree/build/cpp
  say "== $n settings: $(for v in MAX_CONTEXT PREFILL_CHUNK MAX_CONC VP_EMBED LMHEAD_COPIES PREFIX_SNAPSHOTS ONECAT_DSV41_KV_HEADROOM_MIB GRAPHS DENSE_SOURCE REQ_TIMEOUT_S; do printf '%s=%s ' $v "${!v}"; done)"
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
  local hs="" h1="" h2="" k
  # host runs of this stage, else of stage 1 (they stand at s4 only if F0 vs F0-s4 is bit-identical)
  for k in $AB_PROMPTS; do [ -e $AB/runs/H1$SFX-$k/run.json ] && hs=$SFX; done
  for k in $AB_PROMPTS; do [ -e $AB/runs/H1$hs-$k/run.json ] && h1="$h1,$AB/runs/H1$hs-$k"; [ -e $AB/runs/H2$hs-$k/run.json ] && h2="$h2,$AB/runs/H2$hs-$k"; done
  h1=${h1#,}; h2=${h2#,}
  local F=$AB/runs/F0$SFX FH=$AB/runs/F0$hs
  [ -e $AB/runs/Fpre$SFX/run.json ] && cmp_ identical merge-check-F0$SFX-vs-Fpre$SFX $AB/runs/Fpre$SFX $F
  [ -n "$SFX" ] && [ -e $AB/runs/F0/run.json ] && [ -e $F/run.json ] && cmp_ identical carry-over-F0-vs-F0$SFX $AB/runs/F0 $F
  [ -n "$h1" ] && [ -n "$h2" ] && cmp_ identical H1$hs-vs-H2$hs "$h1" "$h2"
  [ -n "$h1" ] && cmp_ ab H1$hs-vs-F0$hs $FH "$h1"
  [ -e $AB/runs/P2$SFX/run.json ] && cmp_ identical P1$SFX-vs-P2$SFX $AB/runs/P1$SFX $AB/runs/P2$SFX
  [ -e $AB/runs/P1$SFX/run.json ] && cmp_ ab P1$SFX-vs-F0$SFX $F $AB/runs/P1$SFX
  [ -n "$h1" ] && [ -e $AB/runs/P1$SFX/run.json ] && { echo "  (H1 vs P1: expected identical, THEORETICAL; informational)" | tee -a $AB/compare/summary.txt; cmp_ identical H1$hs-vs-P1$SFX "$h1" $AB/runs/P1$SFX; }
  { echo "m4 A/B verdicts $(date -u +%FT%TZ) (merged tree $(cat $AB/pushed.sha), stage ${AB_STAGE:-1})"; cat $AB/compare/summary.txt; } > $AB/VERDICT$SFX.txt
  cat $AB/VERDICT$SFX.txt
}

case ${1:-} in
  prep) prep ;;
  compare) compare ;;
  F0) run F0$SFX flat all $W $AB/pushed.sha correct,forced ;;
  Fpre) run Fpre$SFX flat all $PRE_WT $AB/pushed-pre.sha forced $AB/runs/F0$SFX ;;
  P1|P2) [ "${AB_STAGE:-}" = s4 ] || { say "REFUSED $1: the p2p arms are blocked until the V4 fix passes (CHECKPOINT-5 S3); run them with AB_STAGE=s4"; exit 2; }
         run $1$SFX p2p all $W $AB/pushed.sha forced $AB/runs/F0$SFX ;;
  H1|H2) r=$1; shift; for k in ${*:-$AB_PROMPTS}; do run $r$SFX-$k host $k $W $AB/pushed.sha forced $AB/runs/F0$SFX || exit $?; done ;;
  *) sed -n 2,26p "$0"; exit 2 ;;
esac
