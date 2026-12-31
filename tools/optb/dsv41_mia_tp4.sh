#!/usr/bin/env bash
# Mia EXL3 DeepSeek-V4.1-Flash-1214 on 4x V100-32GB: TP4, no PP (V2's MLA decode kernel takes 16 query
# heads per rank, so DeepSeek-V4.1 runs at TP4 only). Attention / dense / norms TP4 as on main; routed EXL3
# experts whole per GPU (EP4, LPT by bytes, 96 per GPU per layer), summed by the existing TP all-reduce;
# dense FP8_BLOCK32 (RULES.md DECISION; indexer.wq_b / compressor / indexer.wk stay FP16); Engram from the sidecar (Q5_K rows, cache 2^24 per layer). One process, GPUs 0-3.
#
#   dsv41_mia_tp4.sh plan          CPU only: metadata + per-GPU allocation plan (dsv41_exl3_plan), no GPU touched
#   dsv41_mia_tp4.sh check         CPU only: download / sidecar / binaries / gate status
#   dsv41_mia_tp4.sh pack          CPU only: build the TP4 aux pack (raw tensors only; EXL3 stays in place)
#   dsv41_mia_tp4.sh first-token [bench args]   GPU: `onecat bench`, $PROMPT, 48-token greedy check + 16 decode steps, exit
#                                  (e.g. --greedy-repeats 1 --greedy-logprobs 20 for the top-20 logprob traces)
#   dsv41_mia_tp4.sh serve         GPU: OpenAI server on $HOST:$PORT (foreground)
#
# DENSE_SOURCE=mia (default: Mia EXL3 dense -> FP16 -> FP8_BLOCK32) | official (option X: the official FP8 dense
# tensors from $OFFICIAL_DENSE_DIR, the EXL3 hook only fills what option X does not cover, e.g. lm_head).
# A/B at first token: run first-token once per source.
#
# Memory switches (GATE 2 follow-up; all default off = engine defaults):
#   LMHEAD_COPIES=all|int8|none   -> ONECAT_DSV41_LMHEAD_COPIES (INT8/INT4 head copies only feed speculative
#                                    decoding; none saves ~241 MiB per GPU at TP4)
#   PREFIX_SNAPSHOTS=1|0          -> ONECAT_DSV41_PREFIX_SNAPSHOTS (0: no prefix-snapshot state rings)
#   VP_EMBED=1                    -> vocab-parallel embedding: `pack` writes embed_tokens.vp.weight
#                                    (ONECAT_PACK_DSV41_VOCAB_PARALLEL_EMBED=1) into $PACK (default
#                                    .../mia-tp4-vp); the engine detects it (-0.92 GiB per GPU, THEORETICAL)
#   ONECAT_DSV41_VRAM_TRACE=1 (default here): per-stage cudaMemGetInfo lines from rank init.
# GATE 2 first-token sequence (layer checks, 3 prompts, unpatched comm lib, official dense): tools/optb/first-token/ft-all.sh
# GPU modes refuse to start unless OPTB_GPU_GATE=APPROVED and some process already holds ~/ai-lab/optb/gpu.lock.
# They take no lock themselves: run them under the eval harness, which holds the lock, waits for idle GPUs and does
# the AER / kernel-log guard (lab-notes/optb/RULES.md GATE section):
#   $PY -I evalh.py gpu-cmd --out runs/m3-first-token -- bash .../dsv41_mia_tp4.sh first-token
#   $PY -I evalh.py run --kind openai --name m3-tp4 --url http://127.0.0.1:8095 --launch "bash .../dsv41_mia_tp4.sh serve"
set -euo pipefail

MODE=${1:-plan}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
MIA=${MIA:-/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3}
DL_LOG=${DL_LOG:-$HOME/ai-lab/bench/2026-12-18-optb/audit/dl.log}
VP_EMBED=${VP_EMBED:-0}
if [ "$VP_EMBED" = 1 ]; then
    PACK=${PACK:-$HOME/ai-lab/optb/integ-packs/mia-tp4-vp}
    export ONECAT_PACK_DSV41_VOCAB_PARALLEL_EMBED=1
else
    PACK=${PACK:-$HOME/ai-lab/optb/integ-packs/mia-tp4}
fi
LMHEAD_COPIES=${LMHEAD_COPIES:-all}
PREFIX_SNAPSHOTS=${PREFIX_SNAPSHOTS:-1}
ENGRAM_DIR=${ENGRAM_DIR:-$HOME/ai-lab/optb/engram-sidecar}
ONECAT=${ONECAT:-$REPO/crates/target/release/onecat}
PLAN_BIN=${PLAN_BIN:-$HOME/ai-lab/optb/target-integ-exl3/release/dsv41_exl3_plan}
HEADERS=${HEADERS:-$HOME/ai-lab/bench/2026-12-18-optb/m3/mia-meta}
LOGDIR=${LOGDIR:-$HOME/ai-lab/bench/2026-12-18-optb/m3/integ/runs}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8095}
MAX_CONTEXT=${MAX_CONTEXT:-16384}   # first runs: 16K (coordinator); raise after the VRAM peak is measured
MAX_CONC=${MAX_CONC:-1}
REQ_TIMEOUT_S=${REQ_TIMEOUT_S:-600}   # serve: --request-timeout-s (onecat default 600 s ends a long prefill stream)
HICACHE_GB=${HICACHE_GB:-0}              # serve: pinned host RAM (GiB, all ranks together) for idle conversations; 0 = off
GRAPHS=${GRAPHS:-0}          # 1 = CUDA graphs on (M3 V2 decides); 0 = --no-cudagraph (eager, GATE 2/3 runs)
PREFILL_CHUNK=${PREFILL_CHUNK:-512}     # GATE 2: first runs use 512
DENSE_SOURCE=${DENSE_SOURCE:-mia}
OFFICIAL_DENSE_DIR=${OFFICIAL_DENSE_DIR:-/srv/models/DeepSeek-V4.1-Flash-1214/official-dense}
GMU=${GMU:-0.94}   # 0.94 x 32,510 MiB ~= 30,560 MiB <= the 30,720 MiB bar; THEORETICAL, check at first load

# ---- engine environment ----
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export ONECAT_EXL3_DIR=$MIA
export ONECAT_EXL3_EXPERT_SPLIT=ep
export ONECAT_EXL3_KSPLIT=${ONECAT_EXL3_KSPLIT:-1}
export ONECAT_EXL3_MOE_TOKEN_CHUNK=${ONECAT_EXL3_MOE_TOKEN_CHUNK:-256}
export ONECAT_DSV41_DENSE_FORMAT=${ONECAT_DSV41_DENSE_FORMAT:-fp8}
export ONECAT_ENGRAM_DIR=$ENGRAM_DIR
export ONECAT_ENGRAM_CACHE_BITS=${ONECAT_ENGRAM_CACHE_BITS:-24}
# GATE 3: cudaMemGetInfo total is 32,494 MiB per card, so the 30,720 MiB bar needs >= 1,774 MiB free at all times;
# the bar-run headroom = 1,774 + (allocated after the KV pool + largest run-time dip, from the VRAM trace) + 64.
# Default kept at 2,304 (safe side); ft-gate3.sh passes the value per run.
export ONECAT_DSV41_KV_HEADROOM_MIB=${ONECAT_DSV41_KV_HEADROOM_MIB:-2304}
# optb/integ-hier: m4 A/B arm only (CHECKPOINT-3 D, CHECKPOINT-4 C). OPTB_HIER_ARM unset = flat (as on optb/integ),
# p2p / host = hierarchical TP4 all-reduce, exact modes only (EXACT and DENY never passed through).
unset ONECAT_HIER_TP4_EXACT ONECAT_HIER_TP4_DENY
case ${OPTB_HIER_ARM:-} in
    "") unset ONECAT_HIER_TP4 ;;
    p2p|host) export ONECAT_HIER_TP4=$OPTB_HIER_ARM ;;
    *) echo "REFUSED: OPTB_HIER_ARM=$OPTB_HIER_ARM (p2p | host | unset)" >&2; exit 2 ;;
esac
export NCCL_P2P_DISABLE=1   # TP4 uses no NCCL; set anyway (GATE condition 3)
export LD_LIBRARY_PATH=$REPO/build/cpp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4}
export ONECAT_DSV41_LMHEAD_COPIES=$LMHEAD_COPIES ONECAT_DSV41_PREFIX_SNAPSHOTS=$PREFIX_SNAPSHOTS
export ONECAT_DSV41_VRAM_TRACE=${ONECAT_DSV41_VRAM_TRACE:-1}

say() { echo "[$(date -u +%FT%TZ)] $*"; }
die() { echo "REFUSED: $*" >&2; exit 2; }

case $DENSE_SOURCE in
mia) export ONECAT_DSV41_DENSE_SOURCE=mia; unset ONECAT_DSV41_OFFICIAL_DENSE_DIR ;;
official)
    [ -d "$OFFICIAL_DENSE_DIR" ] || die "DENSE_SOURCE=official: $OFFICIAL_DENSE_DIR missing"
    export ONECAT_DSV41_DENSE_SOURCE=official ONECAT_DSV41_OFFICIAL_DENSE_DIR=$OFFICIAL_DENSE_DIR ;;
*) die "DENSE_SOURCE=$DENSE_SOURCE: expected mia | official" ;;
esac
sha_ok() { [ -f "$DL_LOG" ] && grep -q "SHA256 OK" "$DL_LOG"; }

check() {
    say "model dir   $MIA"
    if sha_ok; then say "download    SHA256 OK in $DL_LOG"; else say "download    NOT verified yet (no 'SHA256 OK' in $DL_LOG)"; fi
    for f in engram-01.json engram-14.json engram_hash.safetensors engram_small.safetensors; do
        if [ -s "$ENGRAM_DIR/$f" ]; then say "sidecar     $f ok"; else say "sidecar     $f MISSING"; fi
    done
    for b in "$ONECAT" "$PLAN_BIN" "$REPO/build/cpp/lib1cat_sm70.so"; do
        if [ -f "$b" ]; then say "binary      $b ok"; else say "binary      $b MISSING"; fi
    done
    if [ -f "$PACK/stage_info.json" ]; then say "pack        $PACK ok"; else say "pack        $PACK not built"; fi
    say "dense       format=$ONECAT_DSV41_DENSE_FORMAT source=$DENSE_SOURCE (official dir: $([ -d "$OFFICIAL_DENSE_DIR" ] && echo present || echo missing))"
    say "context     MAX_CONTEXT=$MAX_CONTEXT PREFILL_CHUNK=$PREFILL_CHUNK headroom=${ONECAT_DSV41_KV_HEADROOM_MIB} MiB"
    say "savers      LMHEAD_COPIES=$LMHEAD_COPIES PREFIX_SNAPSHOTS=$PREFIX_SNAPSHOTS VP_EMBED=$VP_EMBED (pack $PACK)"
    say "gpu gate    OPTB_GPU_GATE=${OPTB_GPU_GATE:-unset} (GPU modes need APPROVED)"
}

gpu_preflight() {
    [ "${OPTB_GPU_GATE:-}" = APPROVED ] || die "GPU mode needs OPTB_GPU_GATE=APPROVED (set only after the coordinator posts the gate for m3/integ in RULES.md)"
    if flock -n "$HOME/ai-lab/optb/gpu.lock" true 2>/dev/null; then
        die "nobody holds ~/ai-lab/optb/gpu.lock: run this under evalh.py (run --launch / gpu-cmd), which holds it and guards AER"
    fi
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || die "GPUs not idle"
    grep -q iommu=pt /proc/cmdline || die "iommu=pt missing from /proc/cmdline"
    sha_ok || [ "${ALLOW_UNVERIFIED:-0}" = 1 ] || die "Mia download not verified (dl.log has no 'SHA256 OK')"
    [ -f "$PACK/stage_info.json" ] || die "pack missing: run '$0 pack' first"
    [ -x "$ONECAT" ] || die "onecat binary missing: $ONECAT"
    mkdir -p "$LOGDIR"
}

run_tp4() {
    local sub=$1; shift
    local graph_flag=--no-cudagraph; [ "$GRAPHS" = 1 ] && graph_flag=""
    local tag; tag=$(date -u +%Y%m%dT%H%M%SZ)
    say "$sub (dense $ONECAT_DSV41_DENSE_FORMAT, source $DENSE_SOURCE) -> $LOGDIR/$sub-tp4-$DENSE_SOURCE-$tag.log"
    say "ONECAT_* for the engine: $(env | grep '^ONECAT_' | sort | tr '\n' ' ')"
    say "context MAX_CONTEXT=$MAX_CONTEXT PREFILL_CHUNK=$PREFILL_CHUNK headroom=$ONECAT_DSV41_KV_HEADROOM_MIB MiB LMHEAD_COPIES=$LMHEAD_COPIES PREFIX_SNAPSHOTS=$PREFIX_SNAPSHOTS VP_EMBED=$VP_EMBED GRAPHS=$GRAPHS MAX_CONC=$MAX_CONC REQ_TIMEOUT_S=$REQ_TIMEOUT_S HICACHE_GB=$HICACHE_GB pack=$PACK"
    set +e
    "$ONECAT" "$sub" --model "$MIA" --pack-dir "$PACK" --tp 4 --devices 0,1,2,3 --max-context "$MAX_CONTEXT" \
        --prefill-chunk "$PREFILL_CHUNK" --gpu-memory-util "$GMU" --mtp-steps 0 $graph_flag "$@" \
        2>&1 | tee "$LOGDIR/$sub-tp4-$DENSE_SOURCE-$tag.log"
    local rc=${PIPESTATUS[0]}
    set -e
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/[after] /'
    return "$rc"
}

case $MODE in
plan)
    [ -x "$PLAN_BIN" ] || die "planner missing: cargo build --release -p onecat-exl3 --bin dsv41_exl3_plan"
    "$PLAN_BIN" --exl3-dir "$MIA" --headers-dir "$HEADERS" --layer-split 40 --tp 4 --split ep \
        --dense "$ONECAT_DSV41_DENSE_FORMAT" --engram-cache-bits "$ONECAT_ENGRAM_CACHE_BITS" \
        --max-context "${PLAN_MAX_CONTEXT:-$MAX_CONTEXT}" --max-step-tokens "$PREFILL_CHUNK" \
        --headroom-mib "$ONECAT_DSV41_KV_HEADROOM_MIB" --lmhead-copies "$LMHEAD_COPIES" --vocab-parallel-embed "$VP_EMBED"
    ;;
check) check ;;
pack)
    sha_ok || [ "${ALLOW_UNVERIFIED:-0}" = 1 ] || die "Mia download not verified (dl.log has no 'SHA256 OK'); ALLOW_UNVERIFIED=1 only for a throwaway pack"
    [ -x "$ONECAT" ] || die "onecat binary missing: $ONECAT"
    mkdir -p "$(dirname "$PACK")" "$LOGDIR"
    say "pack -> $PACK"
    nice -n 10 "$ONECAT" pack --model "$MIA" --out "$PACK" --tp 4 2>&1 | tee "$LOGDIR/pack-$(basename "$PACK").log"
    du -sh "$PACK"
    ;;
first-token)
    gpu_preflight
    run_tp4 bench --prompt "${PROMPT:-The capital of France is}" --prefill-lens "${PLENS:-32}" \
        --decode-steps "${DSTEPS:-16}" --concurrency 1 --max-concurrency 1 --temperature 0 "${@:2}"
    ;;
serve)
    gpu_preflight
    run_tp4 serve --host "$HOST" --port "$PORT" --max-concurrency "$MAX_CONC" --default-greedy \
        --request-timeout-s "$REQ_TIMEOUT_S" --served-name dsv41-mia-exl3 --hicache-gb "$HICACHE_GB"
    ;;
*) die "unknown mode '$MODE' (plan | check | pack | first-token | serve)" ;;
esac
