#!/bin/bash
# ft-step.sh NAME [comm] -- CMD...   One first-token step of optb/integ, run INSIDE
#   evalh.py gpu-cmd --out runs/NAME -- bash ft-step.sh NAME [comm] -- CMD...
# evalh holds ~/ai-lab/optb/gpu.lock, waits for idle GPUs, snapshots AER + kernel log before/after, trips on
# uncorrectable AER / Xid and samples VRAM. This wrapper adds (auditor CHECKPOINT-3 B + G, "GATE 3" in RULES.md):
#   * in-run AER watcher from the FIRST second, sampled every 1 s, windows against the step's own baseline:
#       - any aer_dev_nonfatal/fatal increase on any of the 14 devices, or a new Xid / NVRM / CmpltTO /
#         "Uncorrect" / severity=Uncorrected|Fatal kernel line            -> kill, rc 99 = BLOCKED (stop ALL GPU work)
#       - any Rollover increase, any link speed/width change                -> kill, rc 98
#       - 02:00.0 TOTAL_ERR_COR > 10,500 in any 60 s; 00:01.3 Timeout > 180 in any 60 s -> kill, rc 98
#       - 08:00.0 + 00:03.1 TOTAL_ERR_COR together >= 3 in any 60 s or >= 6 in any 30 min -> kill, rc 98;
#         every switch-B event is logged with its time ("SWITCHB" lines); 08:00.0 total > 20 is flagged for the auditor
#       - TOTAL_ERR_COR increase on 03:00.0 03:08.0 09:00.0 09:08.0 04:00.0 05:00.0 0a:00.0 0b:00.0 -> kill, rc 98
#       - 00:03.2, 0c:00.0: log only
#     (a window that starts before the step uses the step's baseline, i.e. it is never longer than the step);
#   * "comm": the engine's startup plan must show "[A4] Comm : pcie_host_mapped_ll [ACTIVE]" -- any other [A*] Comm
#     line, or none within 180 s, kills the step (rc 97);
#   * code pin: refuses unless wt-integ is clean and HEAD == pushed.sha; logs commit + sha256 of the lib actually
#     loaded (first LD_LIBRARY_PATH entry) and of the binary, and every ONECAT_* variable of the step's environment;
#   * VRAM: nvidia-smi every 100 ms for the whole step (vram-100ms.csv), peak per GPU + time of the peak;
#     RSS: max VmHWM over the step's processes, and the last value seen before they exit;
#   * evalh's TERM (its guard) kills the step session too;
#   * never returns while a step process or any GPU compute app is still alive (evalh then releases the lock).
set -u
NAME=$1; shift; COMM=0; [ "${1:-}" = comm ] && { COMM=1; shift; }; [ "${1:-}" = -- ] && shift
B=$HOME/ai-lab/bench/2026-12-18-optb/m3/first-token; W=$HOME/ai-lab/optb/wt-integ
O=$B/steps/$NAME; mkdir -p $O; LOG=$O/step.log; : > $LOG
say(){ echo "[$(date -u +%FT%T.%2NZ)] $*" | tee -a $LOG; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1 NCCL_DEBUG=INFO; unset ONECAT_HIER_TP4
HEAD=$(git -C $W rev-parse HEAD); PUSHED=$(cat $B/pushed.sha 2>/dev/null)
[ -z "$(git -C $W status --porcelain)" ] || { say "REFUSED: wt-integ has uncommitted files"; exit 2; }
[ "$HEAD" = "$PUSHED" ] || { say "REFUSED: HEAD $HEAD is not the pushed commit ($PUSHED)"; exit 2; }
LIBDIR=${LD_LIBRARY_PATH%%:*}
say "step $NAME commit $HEAD (pushed, clean)"
say "lib $(sha256sum $LIBDIR/lib1cat_sm70.so)"
say "bin $(sha256sum "$1" 2>/dev/null || echo "$1 (not a file)")"
say "env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ONECAT_HIER_TP4=${ONECAT_HIER_TP4:-unset} NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
say "env ONECAT_* set for the step (the launcher prints its own, final set too): $(env | grep '^ONECAT_' | sort | tr '\n' ' ')"
say "onecat $(sha256sum $W/crates/target/release/onecat)"
say "cmd $*"

DEVS="0000:00:01.3 0000:02:00.0 0000:03:00.0 0000:03:08.0 0000:04:00.0 0000:05:00.0 0000:00:03.1 0000:08:00.0 0000:09:00.0 0000:09:08.0 0000:0a:00.0 0000:0b:00.0 0000:00:03.2 0000:0c:00.0"
FILES=$(for d in $DEVS; do for f in aer_dev_correctable aer_dev_nonfatal aer_dev_fatal; do echo /sys/bus/pci/devices/$d/$f; done; done)
# "dev file counter value", one awk for all 42 files
snap(){ awk '{n=split(FILENAME,p,"/"); d=p[n-1]; sub(/^0000:/,"",d); print d, p[n], $1, $2}' $FILES > "$1"; }
links(){ for d in $DEVS; do echo "${d#0000:} $(tr ' ' _ < /sys/bus/pci/devices/$d/current_link_speed 2>/dev/null) $(cat /sys/bus/pci/devices/$d/current_link_width 2>/dev/null)"; done; }
# counters for the rate windows: 02:00.0 cor, 00:01.3 Timeout, 08:00.0 cor, 00:03.1 cor
rates(){ awk '$3=="TOTAL_ERR_COR"&&$1=="02:00.0"{a=$4} $1=="00:01.3"&&$3=="Timeout"{b=$4}
  $3=="TOTAL_ERR_COR"&&$1=="08:00.0"{c=$4} $3=="TOTAL_ERR_COR"&&$1=="00:03.1"{d=$4} END{print a+0, b+0, c+0, d+0}' "$1"; }

L0=$(links); snap $O/w0; cp $O/w0 $O/wp; CUR=$(journalctl -k -b -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
echo "0 $(rates $O/w0)" > $O/aer-rates.txt
say "AER baseline: 08:00.0 TOTAL_ERR_COR $(awk '$1=="08:00.0"&&$3=="TOTAL_ERR_COR"{print $4}' $O/w0) since boot"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.free --format=csv,noheader,nounits -lms 100 > $O/vram-100ms.csv 2>&1 &
SMI=$!
# own session for the step, so the whole engine tree can be killed; evalh's killpg reaches only this wrapper,
# so a TERM from evalh (its AER/Xid guard) is turned into a kill of the step session here.
setsid "$@" >> $LOG 2>&1 < /dev/null &
PID=$!
t0=$(date +%s.%N); why=""; blocked=0; comm_ok=0; rss_peak=0; rss_last=""; flag20=0; nb=0; it=0
trap 'why="$why TERM/INT from evalh;"' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 1; it=$((it+1)); t=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}'); snap $O/wn
  u=$(paste -d' ' $O/w0 $O/wn | awk '($3=="TOTAL_ERR_NONFATAL"||$3=="TOTAL_ERR_FATAL") && $8>$4 { printf "uncorrectable %s %s +%d; ",$1,$3,$8-$4 }')
  k=$(journalctl -k -b --after-cursor="$CUR" --no-pager 2>/dev/null | grep -iE 'CmpltTO|Xid|NVRM|Uncorrect|severity=(Uncorrected|Fatal)' | head -3)
  [ -n "$u$k" ] && { blocked=1; why="$why BLOCKED: $u${k:+kernel: $k;}"; }
  w=$(paste -d' ' $O/w0 $O/wn | awk '
    $3=="Rollover" && $8>$4 { printf "Rollover %s +%d; ",$1,$8-$4 }
    $3=="TOTAL_ERR_COR" && $1~/^(03:00\.0|03:08\.0|09:00\.0|09:08\.0|04:00\.0|05:00\.0|0a:00\.0|0b:00\.0)$/ && $8>$4 { printf "corrected on %s +%d (limit: any); ",$1,$8-$4 }')
  [ -n "$w" ] && why="$why$w"
  [ "$(links)" != "$L0" ] && why="$why link speed/width changed: $(diff <(echo "$L0") <(links) | grep '^>' | tr '\n' ' ');"
  echo "$t $(rates $O/wn)" >> $O/aer-rates.txt
  # windows: now minus the last sample at or before now-60 / now-1800 (else the baseline at t=0)
  r=$(awk -v now=$t '{t[NR]=$1; a[NR]=$2; b[NR]=$3; s[NR]=$4+$5} END{
      i60=1; i30=1; for(i=1;i<=NR;i++){ if(t[i]<=now-60) i60=i; if(t[i]<=now-1800) i30=i }
      printf "%d %d %d %d", a[NR]-a[i60], b[NR]-b[i60], s[NR]-s[i60], s[NR]-s[i30] }' $O/aer-rates.txt)
  read -r d02 d13 sb60 sb30 <<< "$r"
  [ $d02 -gt 10500 ] && why="$why 02:00.0 corrected $d02 in 60 s (> 10,500);"
  [ $d13 -gt 180 ] && why="$why 00:01.3 Timeout $d13 in 60 s (> 180);"
  [ $sb60 -ge 3 ] && why="$why switch B (08:00.0+00:03.1) corrected $sb60 in 60 s (>= 3);"
  [ $sb30 -ge 6 ] && why="$why switch B (08:00.0+00:03.1) corrected $sb30 in 30 min (>= 6);"
  # switch-B events with their time (and which counters moved), log-only devices
  ev=$(paste -d' ' $O/wp $O/wn | awk '$2=="aer_dev_correctable" && $1~/^(08:00\.0|00:03\.1|00:03\.2|0c:00\.0)$/ && $8>$4 { printf "%s %s +%d; ",$1,$3,$8-$4 }')
  if [ -n "$ev" ]; then
    case "$ev" in *08:00.0*|*00:03.1*) nb=$((nb+1)); say "SWITCHB event at t=${t}s: $ev(switch B 60 s: $sb60, 30 min: $sb30)";;
      *) say "LOGONLY event at t=${t}s: $ev";; esac
  fi
  tot08=$(awk '$1=="08:00.0"&&$3=="TOTAL_ERR_COR"{print $4}' $O/wn)
  [ $flag20 = 0 ] && [ "${tot08:-0}" -gt 20 ] && { flag20=1; say "NOTE for the auditor: 08:00.0 TOTAL_ERR_COR passed 20 since boot ($tot08)"; }
  cp $O/wn $O/wp
  [ $((it % 60)) = 0 ] && say "[watch ${t}s] 60 s: 02:00.0 cor $d02, 00:01.3 Timeout $d13, switch B $sb60 (30 min $sb30)"
  if [ $COMM = 1 ] && [ $comm_ok = 0 ]; then
    c=$(grep -aE '^\[A[0-9]+\] Comm +:' $LOG | head -1)
    if [ -n "$c" ]; then
      if echo "$c" | grep -qE 'Comm +: pcie_host_mapped_ll +\[ACTIVE'; then comm_ok=1; say "comm OK: $c"
      else why="$why wrong comm backend: $c;"; fi
    elif [ ${t%.*} -gt 180 ]; then why="$why no [A*] Comm line after ${t}s;"; fi
  fi
  for p in $(ps -o pid= -s $PID 2>/dev/null); do
    [ -z "${libmap:-}" ] && libmap=$(grep -m1 -o '/[^ ]*lib1cat_sm70.so' /proc/$p/maps 2>/dev/null) && [ -n "$libmap" ] && say "loaded lib (pid $p maps): $libmap"
    h=$(awk '/^VmHWM/{print $2}' /proc/$p/status 2>/dev/null); [ -n "$h" ] && { [ "$h" -gt $rss_peak ] && rss_peak=$h; rss_last="pid $p VmHWM $h kB VmRSS $(awk '/^VmRSS/{print $2}' /proc/$p/status 2>/dev/null) kB at t=${t}s"; }; done
  if [ -n "$why" ]; then
    say "WATCHER KILL at ${t}s: $why"; kill -TERM -- -$PID 2>/dev/null; sleep 5; kill -KILL -- -$PID 2>/dev/null
    touch $O/killed; [ $blocked = 1 ] && touch $O/blocked; break
  fi
done
wait $PID; rc=$?
# never hand the lock back while anything of this step or any GPU app is alive
while [ -n "$(ps -o pid= -s $PID 2>/dev/null)" ] || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  say "waiting for step processes / GPU apps to exit: $(ps -o pid=,comm= -s $PID | tr '\n' ' ') | $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ' ')"
  [ -n "$(ps -o pid= -s $PID 2>/dev/null)" ] && kill -KILL -- -$PID 2>/dev/null; sleep 5; done
sleep 0.5; kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
journalctl -k -b --after-cursor="$CUR" --no-pager > $O/kernel.txt 2>&1
snap $O/wend
AERD=$(paste -d' ' $O/w0 $O/wend | awk '$8>$4 && ($3=="TOTAL_ERR_COR"||$3=="TOTAL_ERR_NONFATAL"||$3=="TOTAL_ERR_FATAL"||$3=="Rollover"||$3=="Timeout") { printf "%s %s +%d; ",$1,$3,$8-$4 }')
VP=$(awk -F', *' '$2~/^[0-9]+$/ && $3+0>pk[$2]+0 {pk[$2]=$3; at[$2]=$1} END{for(i=0;i<16;i++) if(i in pk) printf " gpu%d=%d@%s", i, pk[i], at[i]}' $O/vram-100ms.csv)
NS=$(grep -c . $O/vram-100ms.csv)
OVER=$(awk -F', *' '$2~/^[0-9]+$/ && $3+0>30720 {n[$2]++} END{for(i in n) printf " gpu%s:%d", i, n[i]}' $O/vram-100ms.csv)
KV=$(grep -a 'KV\] resident' $LOG | head -1)
say "SUMMARY $NAME rc=$rc killed=$([ -e $O/killed ] && echo yes || echo no) blocked=$([ -e $O/blocked ] && echo YES || echo no) comm_ok=$comm_ok"
say "SUMMARY vram_peak_mib (nvidia-smi 100 ms, $NS samples, value@time):$VP"
say "SUMMARY samples above 30,720 MiB:${OVER:- none}"
say "SUMMARY rss_peak_kib (max VmHWM): $rss_peak; last seen: ${rss_last:-none}"
say "SUMMARY aer increases over the step: ${AERD:-none}; switch-B events: $nb"
say "SUMMARY kv: ${KV:-none}"
grep -aE 'DSV41 VRAM runtime' $LOG | grep -aE 'end of run' | while IFS= read -r l; do say "SUMMARY ${l:0:400}"; done
grep -aE '^(Prompt|Output|Tokens) +:' $LOG | while IFS= read -r l; do say "SUMMARY $l"; done
grep -a SUMMARY $LOG > $O/summary.txt
[ -e $O/blocked ] && exit 99
[ -e $O/killed ] && { grep -q 'wrong comm\|no \[A\*\] Comm' <<< "$why" && exit 97; exit 98; }
[ $COMM = 1 ] && [ $comm_ok = 0 ] && [ $rc = 0 ] && { say "STOP: no pcie_host_mapped_ll [ACTIVE] line"; exit 97; }
exit $rc
