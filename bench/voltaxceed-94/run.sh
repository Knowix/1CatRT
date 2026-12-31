#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# 1CatRT vs VoltaXceed on one byte-identical GGUF file (issue #94).
#
#   GGUF=/models/x.gguf ONECAT=.../onecat VX=.../vx OUT=results GPUS=1 ./run.sh speed
#   ... ./run.sh correct     20 greedy prompts, each engine and llama.cpp (LLAMA=.../llama-server)
#   ... ./run.sh probe       next-token top-20 on a fixed slice, each engine and llama.cpp
#   ... ./run.sh retok       token IDs for the saved outputs (CPU-only llama-server)
#   ... ./run.sh summary     Markdown tables from $OUT
#   ... ./run.sh prompts T   rebuild prompts/*.json from the text file T (CPU-only llama-server)
#
# One engine runs at a time. Every round starts both engines from cold, and the order flips each round.
# The script never changes power limits or clocks. It only records them.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-$PWD/results} GPUS=${GPUS:-1} ROUNDS=${ROUNDS:-5} PORT=${PORT:-18094}
CTX=${CTX:-20480} SLOTS=${SLOTS:-4} READY_S=${READY_S:-240}
CELLS=${CELLS:-"single-512 single-16384 conc-2 conc-4"}
CLIENT=${CLIENT:-$HERE/client/target/release/ggufbench}
ADDR=127.0.0.1:$PORT PID='' SMI=''
mkdir -p "$OUT/logs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DEVS=$(seq -s, 0 $((GPUS - 1)))
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }

command_of() {
  case $1 in
    1catrt) # fp16 KV and no drafting (--mtp-steps 0); CUDA graphs and 4,096-token prefill chunks are the defaults.
      CMD=("$ONECAT" serve --model "$GGUF" --cache-dir "$OUT/pack" --served-name bench --tp "$GPUS" --devices "$DEVS"
        --host 127.0.0.1 --port "$PORT" --kv-codec fp16 --mtp-steps 0 --max-context "$CTX"
        --max-concurrency "$SLOTS" --default-greedy) ;;
    voltaxceed) # fp16 KV keeps its Q4_K Tensor Core decode and MMQ prefill kernels on (the documented defaults).
      CMD=("$VX" dense serve "$GGUF" --alias bench --host 127.0.0.1 --port "$PORT" --ctx "$CTX" --max-slots "$SLOTS"
        --kv-f16 --no-drafter --no-vision --no-relax)
      if [ "$GPUS" = 1 ]; then CMD+=(--device 0); else CMD+=(--devices "$DEVS" --parallel pp); fi ;;
    llamacpp) CMD=("$LLAMA" -m "$GGUF" -ngl 999 -fa on -c "$CTX" -np 1 -sm none --host 127.0.0.1 --port "$PORT") ;;
  esac
}

start() { # engine tag
  command_of "$1"
  LOG=$OUT/logs/$2.log
  if curl -s -m 2 -o /dev/null "http://$ADDR/health"; then say "port $PORT is in use"; exit 1; fi
  echo "+ ${CMD[*]}" > "$LOG"
  # 4 GPUs: VoltaXceed rejects --tp 4 for this file (mixed Q4_K/Q6_K attention), so it runs its
  # pipeline mode, which stages through pinned host memory. ONECAT_DISABLE_NVLINK=1 keeps 1CatRT TP4
  # on host-memory exchange. Neither engine uses GPU peer-to-peer copies.
  ONECAT_DISABLE_NVLINK=1 setsid "${CMD[@]}" >> "$LOG" 2>&1 < /dev/null &
  PID=$!
  local t0=$SECONDS
  until curl -sf -m 2 -o /dev/null "http://$ADDR/health" && curl -sf -m 2 "http://$ADDR/v1/models" | grep -q '"id"'; do
    kill -0 "$PID" 2> /dev/null || { say "$1 exited during start, see $LOG"; PID=''; return 1; }
    [ $((SECONDS - t0)) -lt "$READY_S" ] || { say "$1 not ready after $READY_S s"; stop; return 1; }
    sleep 0.5
  done
  say "$1 ready after $((SECONDS - t0)) s: ${CMD[*]}"
}

stop() {
  [ -n "$PID" ] || return 0
  kill -TERM -- "-$PID" 2> /dev/null || true
  for _ in $(seq 40); do kill -0 "$PID" 2> /dev/null || break; sleep 0.5; done
  kill -KILL -- "-$PID" 2> /dev/null || true
  wait "$PID" 2> /dev/null || true
  PID=''
  for _ in $(seq 40); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 0.5; done
}
trap 'stop; [ -z "$SMI" ] || kill "$SMI" 2> /dev/null || true' EXIT

sampler() { # about 5 samples per second and GPU, with an epoch time stamp
  stdbuf -oL nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,utilization.gpu,clocks_throttle_reasons.active,memory.used \
    --format=csv,noheader,nounits -lms 200 | while IFS= read -r l; do echo "$EPOCHREALTIME, $l"; done >> "$1" &
  SMI=$!
}

speed() {
  local res=$OUT/cells-${GPUS}gpu.jsonl r order e c
  sampler "$OUT/telemetry-${GPUS}gpu.csv"
  for r in $(seq 0 $((ROUNDS - 1))); do
    order="1catrt voltaxceed"
    [ $((r % 2)) = 0 ] || order="voltaxceed 1catrt"
    for e in $order; do
      start "$e" "$e-${GPUS}gpu-r$r"
      for c in $CELLS; do "$CLIENT" cell "$e" "$ADDR" "$HERE/prompts/cells.json" "$c" 5 "$OUT/warmup-${GPUS}gpu.jsonl" > /dev/null; done
      for c in $CELLS; do "$CLIENT" cell "$e" "$ADDR" "$HERE/prompts/cells.json" "$c" "$r" "$res" | tee -a "$OUT/run.log"; done
      stop
    done
  done
}

each() { # what: run it once on every engine (llama.cpp only on one GPU)
  local e list="1catrt voltaxceed"
  [ "$GPUS" != 1 ] || list+=" llamacpp"
  for e in $list; do
    start "$e" "$e-${GPUS}gpu-$1"
    case $1 in
      correct) "$CLIENT" correct "$e" "$ADDR" "$HERE/prompts/correctness.json" 256 "$OUT/correct-${GPUS}gpu.jsonl" ;;
      probe) "$CLIENT" probe "$e" "$ADDR" "$HERE/prompts/cells.json" "$OUT/probe.jsonl" ;;
    esac
    say "$1 done on $e"
    stop
  done
}

# Tokenizer work only, on a CPU-only llama-server: safe to run while the GPUs are busy.
tokenizer() { # prompts TEXT | retok
  LOG=$OUT/logs/tokenizer.log
  CUDA_VISIBLE_DEVICES='' setsid "$LLAMA" -m "$GGUF" -ngl 0 -c 512 --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 < /dev/null &
  PID=$!
  until curl -sf -m 2 -o /dev/null "http://$ADDR/health"; do kill -0 "$PID"; sleep 0.5; done
  if [ "$1" = prompts ]; then
    "$CLIENT" corpus "$ADDR" "$2" 48300 "$HERE/prompts/cells.json"
    "$CLIENT" render "$ADDR" "$HERE/prompts/correctness.txt" "$HERE/prompts/correctness.json"
  else
    for f in "$OUT"/correct-*gpu.jsonl; do "$CLIENT" retok "$ADDR" "$f"; done
  fi
}

case ${1:-} in
  prompts) tokenizer prompts "$2" ;;
  retok) tokenizer retok ;;
  speed) speed ;;
  correct | probe) each "$1" ;;
  summary) "$CLIENT" summary "$OUT" "$HERE/prompts/cells.json" ;;
  *) sed -n '3,14p' "$0"; exit 2 ;;
esac
