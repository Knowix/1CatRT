#!/bin/bash
# ft-step.sh NAME [comm] -- CMD...   One GATE 2 first-token step of optb/integ, run INSIDE
#   evalh.py gpu-cmd --out runs/NAME -- bash ft-step.sh NAME [comm] -- CMD...
# evalh holds ~/ai-lab/optb/gpu.lock, waits for idle GPUs, snapshots AER + kernel log before/after, trips on
# uncorrectable AER / Xid and samples VRAM. This wrapper adds what evalh lacks (auditor CHECKPOINT-2 G.4/G.5):
#   * m4/run.sh's in-run watcher (every 2 s): 02:00.0 corrected > 175/s over 60 s | 00:01.3 Timeout > 3/s over 60 s |
#     any Rollover | any corrected error on a device other than 02:00.0 / 00:01.3 (00:03.2 + 0c:00.0 log-only,
#     CHECKPOINT-1 A) | any uncorrectable increase | link speed/width change | new Xid / NVRM / CmpltTO kernel line
#     -> kills the step's process group, rc 98;
#   * "comm": the engine's startup plan must show "[A4] Comm : pcie_host_mapped_ll [ACTIVE]" -- any other [A*] Comm
#     line, or none within 180 s, kills the step (rc 97);
#   * code pin: refuses unless wt-integ is clean and HEAD == pushed.sha; logs commit + sha256 of the lib actually
#     loaded (first LD_LIBRARY_PATH entry) and of the binary;
#   * peak VRAM per GPU (nvidia-smi, 2 s), peak RSS (max VmHWM over the step's processes), KV capacity line;
#   * evalh's TERM (its guard) kills the step session too;
#   * never returns while a step process or any GPU compute app is still alive (evalh then releases the lock).
set -u
NAME=$1; shift; COMM=0; [ "${1:-}" = comm ] && { COMM=1; shift; }; [ "${1:-}" = -- ] && shift
B=$HOME/ai-lab/bench/2026-12-18-optb/m3/first-token; W=$HOME/ai-lab/optb/wt-integ
O=$B/steps/$NAME; mkdir -p $O; LOG=$O/step.log; : > $LOG
say(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1 NCCL_DEBUG=INFO; unset ONECAT_HIER_TP4
HEAD=$(git -C $W rev-parse HEAD); PUSHED=$(cat $B/pushed.sha 2>/dev/null)
[ -z "$(git -C $W status --porcelain)" ] || { say "REFUSED: wt-integ has uncommitted files"; exit 2; }
[ "$HEAD" = "$PUSHED" ] || { say "REFUSED: HEAD $HEAD is not the pushed commit ($PUSHED)"; exit 2; }
LIBDIR=${LD_LIBRARY_PATH%%:*}
say "step $NAME commit $HEAD (pushed, clean)"
say "lib $(sha256sum $LIBDIR/lib1cat_sm70.so)"
say "bin $(sha256sum "$1" 2>/dev/null || echo "$1 (not a file)")"
say "env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ONECAT_HIER_TP4=${ONECAT_HIER_TP4:-unset} NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
say "onecat $(sha256sum $W/crates/target/release/onecat)"
say "cmd $*"

DEVS="0000:00:01.3 0000:02:00.0 0000:03:00.0 0000:03:08.0 0000:04:00.0 0000:05:00.0 0000:00:03.1 0000:08:00.0 0000:09:00.0 0000:09:08.0 0000:0a:00.0 0000:0b:00.0 0000:00:03.2 0000:0c:00.0"
snap(){ for d in $DEVS; do for f in aer_dev_correctable aer_dev_nonfatal aer_dev_fatal; do
  awk -v d=${d#0000:} -v f=$f '{print d, f, $1, $2}' /sys/bus/pci/devices/$d/$f; done; done > "$1"; }
links(){ for d in $DEVS; do echo "${d#0000:} $(tr ' ' _ < /sys/bus/pci/devices/$d/current_link_speed 2>/dev/null) $(cat /sys/bus/pci/devices/$d/current_link_width 2>/dev/null)"; done; }

L0=$(links); snap $O/w0; CUR=$(journalctl -k -b -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
# own session for the step, so the whole engine tree can be killed; evalh's killpg reaches only this wrapper,
# so a TERM from evalh (its AER/Xid guard) is turned into a kill of the step session here.
setsid "$@" >> $LOG 2>&1 < /dev/null &
PID=$!
t0=$(date +%s); hist=(); why=""; comm_ok=0; rss_peak=0; declare -A vpk
trap 'why="$why TERM/INT from evalh;"' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 2; t=$(( $(date +%s) - t0 )); snap $O/wn
  w=$(paste -d' ' $O/w0 $O/wn | awk '
    $3=="TOTAL_ERR_NONFATAL"||$3=="TOTAL_ERR_FATAL"{ if($8>$4) printf "uncorrectable %s %s +%d; ",$1,$3,$8-$4 }
    $3=="Rollover"{ if($8>$4) printf "Rollover %s +%d; ",$1,$8-$4 }
    $2=="aer_dev_correctable" && $3=="TOTAL_ERR_COR" && $1!="02:00.0" && $1!="00:01.3" && $1!="00:03.2" && $1!="0c:00.0" { if($8>$4) printf "corrected on %s +%d; ",$1,$8-$4 }')
  [ -n "$w" ] && why="$why$w"
  [ "$(links)" != "$L0" ] && why="$why link speed/width changed;"
  k=$(journalctl -k -b --after-cursor="$CUR" --no-pager 2>/dev/null | grep -iE 'CmpltTO|Xid|NVRM|Uncorrect|severity=(Uncorrected|Fatal)' | head -3)
  [ -n "$k" ] && why="$why kernel: $k;"
  hist+=("$(awk '$1=="02:00.0"&&$3=="TOTAL_ERR_COR"{a=$4} $1=="00:01.3"&&$3=="Timeout"{b=$4} END{print a+0, b+0}' $O/wn)")
  n=${#hist[@]}
  if [ $n -gt 30 ]; then
    read -r a1 b1 <<< "${hist[$((n-31))]}"; read -r a2 b2 <<< "${hist[$((n-1))]}"
    [ $(( (a2-a1)/60 )) -gt 175 ] && why="$why 02:00.0 corrected $(( (a2-a1)/60 ))/s over 60 s (> 175);"
    [ $((b2-b1)) -gt 180 ] && why="$why 00:01.3 Timeout $((b2-b1)) per 60 s (> 3/s);"
    [ $((n % 30)) = 0 ] && say "[watch ${t}s] 02:00.0 corrected $((a2-a1))/60 s, 00:01.3 Timeout $((b2-b1))/60 s"
  fi
  if [ $COMM = 1 ] && [ $comm_ok = 0 ]; then
    c=$(grep -aE '^\[A[0-9]+\] Comm +:' $LOG | head -1)
    if [ -n "$c" ]; then
      if echo "$c" | grep -qE 'Comm +: pcie_host_mapped_ll +\[ACTIVE'; then comm_ok=1; say "comm OK: $c"
      else why="$why wrong comm backend: $c;"; fi
    elif [ $t -gt 180 ]; then why="$why no [A*] Comm line after ${t}s;"; fi
  fi
  while read -r i m; do [ -n "$i" ] && [ "${m:-0}" -gt "${vpk[$i]:-0}" ] && vpk[$i]=$m; done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
  for p in $(ps -o pid= -s $PID 2>/dev/null); do
    [ -z "${libmap:-}" ] && libmap=$(grep -m1 -o '/[^ ]*lib1cat_sm70.so' /proc/$p/maps 2>/dev/null) && [ -n "$libmap" ] && say "loaded lib (pid $p maps): $libmap"
    h=$(awk '/^VmHWM/{print $2}' /proc/$p/status 2>/dev/null); [ -n "$h" ] && [ "$h" -gt $rss_peak ] && rss_peak=$h; done
  if [ -n "$why" ]; then
    say "WATCHER KILL at ${t}s: $why"; kill -TERM -- -$PID 2>/dev/null; sleep 5; kill -KILL -- -$PID 2>/dev/null
    touch $O/killed; break
  fi
done
wait $PID; rc=$?
# never hand the lock back while anything of this step or any GPU app is alive
while [ -n "$(ps -o pid= -s $PID 2>/dev/null)" ] || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  say "waiting for step processes / GPU apps to exit: $(ps -o pid=,comm= -s $PID | tr '\n' ' ') | $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ' ')"
  [ -n "$(ps -o pid= -s $PID 2>/dev/null)" ] && kill -KILL -- -$PID 2>/dev/null; sleep 5; done
journalctl -k -b --after-cursor="$CUR" --no-pager > $O/kernel.txt 2>&1
VP=""; for i in $(echo "${!vpk[@]}" | tr ' ' '\n' | sort -n); do VP="$VP gpu$i=${vpk[$i]}"; done
KV=$(grep -a 'KV\] resident' $LOG | head -1)
say "SUMMARY $NAME rc=$rc killed=$([ -e $O/killed ] && echo yes || echo no) comm_ok=$comm_ok"
say "SUMMARY vram_peak_mib (2 s samples):$VP"
say "SUMMARY rss_peak_kib (max VmHWM): $rss_peak"
say "SUMMARY kv: ${KV:-none}"
grep -aE '^(Prompt|Output|Tokens) +:' $LOG | while IFS= read -r l; do say "SUMMARY $l"; done
grep -a SUMMARY $LOG > $O/summary.txt
[ -e $O/killed ] && { grep -q 'wrong comm\|no \[A\*\] Comm' <<< "$why" && exit 97; exit 98; }
[ $COMM = 1 ] && [ $comm_ok = 0 ] && [ $rc = 0 ] && { say "STOP: no pcie_host_mapped_ll [ACTIVE] line"; exit 97; }
exit $rc
