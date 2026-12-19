#!/usr/bin/env bash
# Mia EXL3 DeepSeek-V4.1-Flash-1214 on 4x V100-32GB: PP2 x TP2, layers 20/20, routed experts EXL3 (split along the
# intermediate, 1152 per rank), dense INT8-QPN8, Engram from the sidecar (Q5_K rows, cache 2^24 per layer).
# Stage 0 = layers 0-19 on GPU0+1 (switch A, serves HTTP), stage 1 = layers 20-39 + head on GPU2+3 (switch B).
#
#   dsv41_mia_pp2tp2.sh plan          CPU only: metadata + per-GPU allocation plan (dsv41_exl3_plan), no GPU touched
#   dsv41_mia_pp2tp2.sh check         CPU only: download / sidecar / binaries / gate status
#   dsv41_mia_pp2tp2.sh pack          CPU only: build the two stage packs (raw tensors only; EXL3 stays in place)
#   dsv41_mia_pp2tp2.sh first-token   GPU: `onecat bench`, short prompt, 16 greedy tokens, both stages, then exit
#   dsv41_mia_pp2tp2.sh serve         GPU: OpenAI server on $HOST:$PORT (foreground; stage 1 runs as a PP worker)
#
# GPU modes refuse to start unless OPTB_GPU_GATE=APPROVED and some process already holds ~/ai-lab/optb/gpu.lock.
# They take no lock themselves: run them under the eval harness, which holds the lock, waits for idle GPUs and does
# the AER / kernel-log guard (lab-notes/optb/RULES.md GATE section):
#   $PY -I evalh.py gpu-cmd --out runs/m3-first-token -- bash .../dsv41_mia_pp2tp2.sh first-token
#   $PY -I evalh.py run --kind openai --name m3-pp2tp2 --url http://127.0.0.1:8095 --launch "bash .../dsv41_mia_pp2tp2.sh serve"
set -euo pipefail

MODE=${1:-plan}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
MIA=${MIA:-/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3}
DL_LOG=${DL_LOG:-$HOME/ai-lab/bench/2026-12-18-optb/audit/dl.log}
PACKS=${PACKS:-$HOME/ai-lab/optb/integ-packs}
ENGRAM_DIR=${ENGRAM_DIR:-$HOME/ai-lab/optb/engram-sidecar}
ONECAT=${ONECAT:-$REPO/crates/target/release/onecat}
PLAN_BIN=${PLAN_BIN:-$HOME/ai-lab/optb/target-integ-exl3/release/dsv41_exl3_plan}
HEADERS=${HEADERS:-$HOME/ai-lab/bench/2026-12-18-optb/m3/mia-meta}
LOGDIR=${LOGDIR:-$HOME/ai-lab/bench/2026-12-18-optb/m3/integ/runs}
NCCL_LIB=${NCCL_LIB:-$HOME/ai-lab/scratch/1cat/venv161/lib/python3.12/site-packages/nvidia/nccl/lib}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8095}
PP_PORT=${PP_PORT:-29561}
MAX_CONTEXT=${MAX_CONTEXT:-16384}
MAX_CONC=${MAX_CONC:-1}
PREFILL_CHUNK=${PREFILL_CHUNK:-2048}
GMU=${GMU:-0.94}   # 0.94 x 32,510 MiB ~= 30,560 MiB <= the 30,720 MiB bar; THEORETICAL, check at first load
LAYER_SPLIT=20,20

# ---- engine environment (same for both stages) ----
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export ONECAT_EXL3_DIR=$MIA
export ONECAT_EXL3_EXPERT_SPLIT=inter
export ONECAT_EXL3_KSPLIT=${ONECAT_EXL3_KSPLIT:-1}
export ONECAT_EXL3_MOE_TOKEN_CHUNK=${ONECAT_EXL3_MOE_TOKEN_CHUNK:-256}
export ONECAT_DSV41_DENSE_FORMAT=${ONECAT_DSV41_DENSE_FORMAT:-int8}
export ONECAT_ENGRAM_DIR=$ENGRAM_DIR
export ONECAT_ENGRAM_CACHE_BITS=${ONECAT_ENGRAM_CACHE_BITS:-24}
export ONECAT_DSV41_KV_HEADROOM_MIB=${ONECAT_DSV41_KV_HEADROOM_MIB:-1024}
unset ONECAT_HIER_TP4   # GATE 5: stays off until m4's defects are fixed
# NCCL stage hop: GATE 3 = no NCCL P2P until its own safety run; host shared memory over loopback, log the transport.
export NCCL_P2P_DISABLE=1 NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,P2P,SHM,NET}
export LD_LIBRARY_PATH=$REPO/build/cpp:$NCCL_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4}

say() { echo "[$(date -u +%FT%TZ)] $*"; }
die() { echo "REFUSED: $*" >&2; exit 2; }

sha_ok() { [ -f "$DL_LOG" ] && grep -q "SHA256 OK" "$DL_LOG"; }

check() {
    say "model dir   $MIA"
    if sha_ok; then say "download    SHA256 OK in $DL_LOG"; else say "download    NOT verified yet (no 'SHA256 OK' in $DL_LOG)"; fi
    for f in engram-01.json engram-14.json engram_hash.safetensors engram_small.safetensors; do
        [ -s "$ENGRAM_DIR/$f" ] && say "sidecar     $f ok" || say "sidecar     $f MISSING"
    done
    for b in "$ONECAT" "$PLAN_BIN" "$REPO/build/cpp/lib1cat_sm70.so"; do
        [ -x "$b" ] || [ -f "$b" ] && say "binary      $b ok" || say "binary      $b MISSING"
    done
    for s in 0 1; do
        [ -f "$PACKS/mia-pp2tp2-s$s/stage_info.json" ] && say "pack        stage $s ok" || say "pack        stage $s not built"
    done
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
    for s in 0 1; do [ -f "$PACKS/mia-pp2tp2-s$s/stage_info.json" ] || die "stage $s pack missing: run '$0 pack' first"; done
    [ -x "$ONECAT" ] || die "onecat binary missing: $ONECAT"
    mkdir -p "$LOGDIR"
}

# Starts stage 1 (worker, GPU2+3) in the background and runs stage 0 (GPU0+1) in the foreground.
run_pp() {
    local sub=$1; shift
    local tag; tag=$(date -u +%Y%m%dT%H%M%SZ)
    local common=(--model "$MIA" --tp 2 --pp 2 --pp-master "127.0.0.1:$PP_PORT" --max-context "$MAX_CONTEXT"
                  --prefill-chunk "$PREFILL_CHUNK" --gpu-memory-util "$GMU" --mtp-steps 0 --no-cudagraph)
    say "stage 1 -> $LOGDIR/$sub-stage1-$tag.log"
    "$ONECAT" "$sub" --pack-dir "$PACKS/mia-pp2tp2-s1" --pp-stage 1 --devices 2,3 "${common[@]}" "$@" \
        > "$LOGDIR/$sub-stage1-$tag.log" 2>&1 &
    S1=$!
    trap 'kill "$S1" 2>/dev/null || true' EXIT INT TERM
    set +e
    "$ONECAT" "$sub" --pack-dir "$PACKS/mia-pp2tp2-s0" --pp-stage 0 --devices 0,1 "${common[@]}" "$@" \
        2>&1 | tee "$LOGDIR/$sub-stage0-$tag.log"
    local rc=${PIPESTATUS[0]}
    set -e
    for _ in $(seq 30); do kill -0 "$S1" 2>/dev/null || break; sleep 1; done
    if kill -0 "$S1" 2>/dev/null; then say "stage 1 still alive after 30 s, TERM"; kill "$S1"; sleep 5; fi
    local rc1=0; wait "$S1" || rc1=$?; trap - EXIT INT TERM
    say "stage 0 rc=$rc, stage 1 rc=$rc1"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/[after] /'
    return $rc
}

case $MODE in
plan)
    [ -x "$PLAN_BIN" ] || die "planner missing: cargo build --release -p onecat-exl3 --bin dsv41_exl3_plan"
    "$PLAN_BIN" --exl3-dir "$MIA" --headers-dir "$HEADERS" --layer-split $LAYER_SPLIT --tp 2 \
        --dense "$ONECAT_DSV41_DENSE_FORMAT" --engram-cache-bits "$ONECAT_ENGRAM_CACHE_BITS" \
        --max-context "${PLAN_MAX_CONTEXT:-262144}" --max-step-tokens "$PREFILL_CHUNK" --slots "${PLAN_SLOTS:-8}"
    ;;
check) check ;;
pack)
    sha_ok || [ "${ALLOW_UNVERIFIED:-0}" = 1 ] || die "Mia download not verified (dl.log has no 'SHA256 OK'); ALLOW_UNVERIFIED=1 only for a throwaway pack"
    [ -x "$ONECAT" ] || die "onecat binary missing: $ONECAT"
    mkdir -p "$PACKS" "$LOGDIR"
    for s in 0 1; do
        say "pack stage $s -> $PACKS/mia-pp2tp2-s$s"
        nice -n 10 "$ONECAT" pack --model "$MIA" --out "$PACKS/mia-pp2tp2-s$s" --tp 2 --pp 2 --pp-stage $s \
            --layer-split $LAYER_SPLIT 2>&1 | tee "$LOGDIR/pack-s$s.log"
    done
    du -sh "$PACKS"/mia-pp2tp2-s*
    ;;
first-token)
    gpu_preflight
    run_pp bench --prompt "${PROMPT:-The capital of France is}" --prefill-lens "${PLENS:-32}" \
        --decode-steps "${DSTEPS:-16}" --concurrency 1 --max-concurrency 1 --temperature 0
    ;;
serve)
    gpu_preflight
    run_pp serve --host "$HOST" --port "$PORT" --max-concurrency "$MAX_CONC" --default-greedy \
        --served-name dsv41-mia-exl3
    ;;
*) die "unknown mode '$MODE' (plan | check | pack | first-token | serve)" ;;
esac
