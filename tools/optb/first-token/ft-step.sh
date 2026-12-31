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
#     The rate windows use m4's SHARED counter history ~/ai-lab/bench/2026-12-18-optb/m4/snaps/gate3-history.txt
#     ("epoch 02:00.0_COR 00:01.3_Timeout 08:00.0_COR 00:03.1_COR", kept across runs and jobs, same rules as
#     m4/run.sh): 60 s windows from the newest sample >= 60 s old (or the oldest inside the window if that one is
#     > 75 s old); the 30 min switch-B window always from the newest sample >= 30 min old (events of other jobs and
#     between runs count). Switch-B events go to m4/snaps/switchB-events.txt too. A BLOCK writes m4/snaps/BLOCKED;
#     every later run (m3 and m4) refuses while it exists. A pre-run gate applies the windows before the start;
#   * "comm": the engine's startup plan must show "[A4] Comm : pcie_host_mapped_ll [ACTIVE]" -- any other [A*] Comm
#     line, or none within 180 s, kills the step (rc 97);
#   * code pin: refuses unless wt-integ is clean and HEAD == pushed.sha; logs commit + sha256 of the lib actually
#     loaded (first LD_LIBRARY_PATH entry) and of the binary, and every ONECAT_* variable of the step's environment;
#   * VRAM: nvidia-smi every 100 ms for the whole step (vram-100ms.csv), peak per GPU + time of the peak;
#     RSS: max VmHWM over the step's processes, and the last value seen before they exit;
#   * evalh's TERM (its guard) kills the step session too;
#   * never returns while a step process or any GPU compute app is still alive (evalh then releases the lock).
# optb/integ-hier only (m4 A/B arm, auditor CHECKPOINT-3 D + CHECKPOINT-4 C):
#   * OPTB_HIER_ARM= (unset: flat, ONECAT_HIER_TP4 unset) | p2p | host -> ONECAT_HIER_TP4; ONECAT_HIER_TP4_EXACT and
#     ONECAT_HIER_TP4_DENY are always unset (exact modes only);
#   * hier arms: the "[1cat-comm] TP=4 hierarchical switch-aware AR on" line must name the arm's level-2 path, "FP16
#     exact" and "<= 40960 bytes/call" within 180 s, else kill rc 97 (also on "hierarchical TP4 AR off"); any
#     "hier_status ... aborted=1" or "hierarchical TP4 all-reduce aborted" line -> kill, rc 95 (stops the A/B);
#     wall-time cap from the step's start: p2p 1,800 s, host 300 s (FT_HIER_CAP_S may only lower it) -> kill, rc 96;
#   * flat arm: a hierarchical "on" line kills the step (rc 97);
#   * FT_BENCH (default m3/first-token) = step/log root with pushed.sha; FT_PIN_FILE overrides the pin file; the pinned
#     tree is the one this script lives in (FT_WT overrides);
#   * the summary lists the hierarchical mode line, hier_status counts per kind, the last line per rank, aborts.
# optb/m4-gather only (pair-first TP4 all_gather / all_to_all A/B arm, m4 GATHER-PLAN.md 4b):
#   * OPTB_GATHER_ARM= (unset or flat: ONECAT_HIER_GATHER unset) | host | p2p -> ONECAT_HIER_GATHER=host|p2p; any
#     ONECAT_HIER_GATHER from the caller is dropped; a gather arm refuses (rc 2) while ONECAT_HIER_TP4_DENY is set
#     (the M1 deny list would turn the path off; it is never overridden here);
#   * gather arms: the "[1cat-comm] TP=4 hierarchical pair-first gather on:" line must name the arm's cross hop ("pinned
#     host RAM" | "direct cross-switch P2P") and "<= 20480 bytes/slice" within 180 s, else kill rc 97 (also at once on
#     "hierarchical TP4 gather off", or on a "hier_gather_status" line whose mode= is not the arm's);
#     any "hier_gather_status ... aborted=1" or "hierarchical TP4 gather aborted" line -> kill, rc 95 (stops the A/B);
#     wall-time cap from the step's start: host 300 s, p2p 1,800 s (FT_GATHER_CAP_S may only lower it) -> kill, rc 96;
#   * flat arm: a "pair-first gather on" or "hier_gather_status" line kills the step (rc 97);
#   * FT_BENCH (default m3/first-token) = step/log root with pushed.sha; FT_PIN_FILE overrides the pin file; the pinned
#     tree is the one this script lives in (FT_WT overrides, e.g. the 463039e71 pin tree for the G0 arm);
#   * the summary lists the gather mode line, hier_gather_status counts per kind, the last line per rank, aborts.
set -u
NAME=$1; shift; COMM=0; [ "${1:-}" = comm ] && { COMM=1; shift; }; [ "${1:-}" = -- ] && shift
B=${FT_BENCH:-$HOME/ai-lab/bench/2026-12-18-optb/m3/first-token}; W=${FT_WT:-$(cd "$(dirname "$0")/../../.." && pwd)}
O=${FT_STEPS_DIR:-$B/steps}/$NAME; mkdir -p $O; LOG=$O/step.log; : > $LOG
say(){ echo "[$(date -u +%FT%T.%2NZ)] $*" | tee -a $LOG; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1 NCCL_DEBUG=INFO
DENY0=${ONECAT_HIER_TP4_DENY:-}   # the caller's M1 deny list, read before it is unset (the gather arm refuses on it)
unset ONECAT_HIER_TP4_EXACT ONECAT_HIER_TP4_DENY
ARM=${OPTB_HIER_ARM:-flat}; CAP=0; WANT_L2=""
case $ARM in
  flat) unset ONECAT_HIER_TP4 ;;
  p2p)  export ONECAT_HIER_TP4=p2p; CAP=1800; WANT_L2="level 2 via direct cross-switch P2P" ;;
  host) export ONECAT_HIER_TP4=host; CAP=300; WANT_L2="level 2 via pinned host RAM" ;;
  *) say "REFUSED: OPTB_HIER_ARM=$ARM (p2p | host | unset)"; exit 2 ;;
esac
[ "$ARM" != flat ] && [ -n "${FT_HIER_CAP_S:-}" ] && [ "$FT_HIER_CAP_S" -lt "$CAP" ] && CAP=$FT_HIER_CAP_S
say "arm $ARM: ONECAT_HIER_TP4=${ONECAT_HIER_TP4:-unset}, EXACT/DENY unset, wall-time cap ${CAP}s (0 = none)"
GARM=${OPTB_GATHER_ARM:-flat}; GCAP=0; GWANT=""; unset ONECAT_HIER_GATHER
case $GARM in
  flat) ;;
  host) export ONECAT_HIER_GATHER=host; GCAP=300; GWANT="cross hop via pinned host RAM" ;;
  p2p)  export ONECAT_HIER_GATHER=p2p; GCAP=1800; GWANT="cross hop via direct cross-switch P2P" ;;
  *) say "REFUSED: OPTB_GATHER_ARM=$GARM (host | p2p | flat | unset)"; exit 2 ;;
esac
if [ "$GARM" != flat ]; then
  [ -n "$DENY0" ] && { say "REFUSED: gather arm $GARM with ONECAT_HIER_TP4_DENY=$DENY0 set (the M1 deny list turns the path off; not overridden here)"; exit 2; }
  if [ -n "${FT_GATHER_CAP_S:-}" ]; then
    [[ $FT_GATHER_CAP_S =~ ^[1-9][0-9]*$ ]] || { say "REFUSED: FT_GATHER_CAP_S=$FT_GATHER_CAP_S (positive integer seconds)"; exit 2; }
    [ "$FT_GATHER_CAP_S" -lt "$GCAP" ] && GCAP=$FT_GATHER_CAP_S
  fi
fi
say "gather arm $GARM: ONECAT_HIER_GATHER=${ONECAT_HIER_GATHER:-unset}, wall-time cap ${GCAP}s (0 = none)"
HEAD=$(git -C $W rev-parse HEAD); PUSHED=$(cat ${FT_PIN_FILE:-$B/pushed.sha} 2>/dev/null)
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

SN=$HOME/ai-lab/bench/2026-12-18-optb/m4/snaps; HIST=$SN/gate3-history.txt; EVT=$SN/switchB-events.txt; mkdir -p $SN
RUNID=m3-$NAME-$(date -u +%Y%m%dT%H%M%SZ)
[ -e $SN/BLOCKED ] && { say "REFUSED: $SN/BLOCKED exists (stop ALL GPU work until the coordinator clears it): $(tr '\n' ' ' < $SN/BLOCKED)"; exit 99; }
DEVS="0000:00:01.3 0000:02:00.0 0000:03:00.0 0000:03:08.0 0000:04:00.0 0000:05:00.0 0000:00:03.1 0000:08:00.0 0000:09:00.0 0000:09:08.0 0000:0a:00.0 0000:0b:00.0 0000:00:03.2 0000:0c:00.0"
FILES=$(for d in $DEVS; do for f in aer_dev_correctable aer_dev_nonfatal aer_dev_fatal; do echo /sys/bus/pci/devices/$d/$f; done; done)
# "dev file counter value", one awk for all 42 files
snap(){ awk '{n=split(FILENAME,p,"/"); d=p[n-1]; sub(/^0000:/,"",d); print d, p[n], $1, $2}' $FILES > "$1"; }
links(){ for d in $DEVS; do echo "${d#0000:} $(tr ' ' _ < /sys/bus/pci/devices/$d/current_link_speed 2>/dev/null) $(cat /sys/bus/pci/devices/$d/current_link_width 2>/dev/null)"; done; }
# counters for the rate windows: 02:00.0 cor, 00:01.3 Timeout, 08:00.0 cor, 00:03.1 cor
rates(){ awk '$3=="TOTAL_ERR_COR"&&$1=="02:00.0"{a=$4} $1=="00:01.3"&&$3=="Timeout"{b=$4}
  $3=="TOTAL_ERR_COR"&&$1=="08:00.0"{c=$4} $3=="TOTAL_ERR_COR"&&$1=="00:03.1"{d=$4} END{print a+0, b+0, c+0, d+0}' "$1"; }

L0=$(links); snap $O/w0; cp $O/w0 $O/wp; CUR=$(journalctl -k -b -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p')
# hist CURFILE: logs switch-B events since the newest history sample (any job), appends the sample, prints the
# window deltas "d02 d13 sb60 sb30 sec60 sec30" (m4/run.sh rules)
hist(){ local now a b c d lc ld; now=$(date +%s); read -r a b c d <<< "$(rates "$1")"
  if [ -s $HIST ]; then read -r _ _ _ lc ld < <(tail -1 $HIST)
    if [ $((c + d)) -gt $((lc + ld)) ]; then
      echo "$(date -u +%FT%TZ) run $RUNID: 08:00.0 +$((c - lc)) 00:03.1 +$((d - ld)) (08:00.0 total $c)" >> $EVT
      echo "[$(date -u +%FT%T.%2NZ)] SWITCHB event: 08:00.0 +$((c - lc)) 00:03.1 +$((d - ld)) (08:00.0 total $c)" >> $LOG; fi; fi
  echo "$now $a $b $c $d" >> $HIST
  awk -v now="$now" -v a="$a" -v b="$b" -v s=$((c + d)) '
    { t[NR]=$1; A[NR]=$2; B[NR]=$3; S[NR]=$4+$5 }
    function base(W, strict,   i, j) { j = 0
      for (i = NR; i >= 1; i--) if (t[i] <= now - W) { j = i; break }
      if (j == 0) return 1
      if (!strict && t[j] < now - W - 15) { for (i = j + 1; i <= NR; i++) if (t[i] > now - W) return i; return NR }
      return j }
    END { i = base(60, 0); j = base(1800, 1); printf "%d %d %d %d %d %d", a - A[i], b - B[i], s - S[i], s - S[j], now - t[i], now - t[j] }' $HIST; }
read -r d02 d13 sb60 sb30 s60 s30 <<< "$(hist $O/w0)"
say "AER baseline: 08:00.0 TOTAL_ERR_COR $(awk '$1=="08:00.0"&&$3=="TOTAL_ERR_COR"{print $4}' $O/w0) since boot; shared-history windows before start: 02:00.0 +$d02/${s60}s, 00:01.3 Timeout +$d13, switch B +$sb60/${s60}s, +$sb30/${s30}s"
pre=""; [ $d02 -gt 10500 ] && pre="$pre 02:00.0 $d02/60 s;"; [ $d13 -gt 180 ] && pre="$pre 00:01.3 Timeout $d13/60 s;"
[ $sb60 -ge 3 ] && pre="$pre switch B $sb60/60 s;"; [ $sb30 -ge 6 ] && pre="$pre switch B $sb30/30 min;"
[ -n "$pre" ] && { say "REFUSED by the pre-run gate (shared history):$pre"; exit 98; }
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.free --format=csv,noheader,nounits -lms 100 > $O/vram-100ms.csv 2>&1 &
SMI=$!
# gather arm checks (in the watch loop with the elapsed seconds, once more after the step exits with "exit")
GS='^\[1cat-comm\] hier_gather_status [a-z]+ rank=[0-9]+ '
gcheck(){ local h m ab
  if [ "$GARM" != flat ]; then
    if [ $g_ok = 0 ]; then
      h=$(grep -a -m1 '\[1cat-comm\] TP=4 hierarchical pair-first gather on:' $LOG)
      if [ -n "$h" ]; then
        if grep -qF "$GWANT," <<< "$h" && grep -qF '<= 20480 bytes/slice' <<< "$h"; then g_ok=1; say "gather OK: $h"
        else g_mode=1; why="$why wrong gather mode line: $h;"; fi
      elif grep -aq '\[1cat-comm\] hierarchical TP4 gather off' $LOG; then
        g_mode=1; why="$why gather path did not engage: $(grep -a -m1 '\[1cat-comm\] hierarchical TP4 gather off' $LOG);"
      elif [ "$1" = exit ]; then g_mode=1; why="$why no gather mode line before the step exited;"
      elif [ "$1" -gt 180 ]; then g_mode=1; why="$why no gather mode line after ${1}s;"; fi
    fi
    # judge well-formed status entries only: the engine's READY banner can interleave into a status line (s8
    # F8s-p01 / FP8-p19: "... rank=3 mode=p2p[1Cat-vLLM 2.0.0 READY] boot_s=..."); such a fragment carries no complete
    # mode and is counted as unjudged in the summary (aborts are still caught by the aborted=1 / "aborted" greps below)
    m=$(grep -aE "$GS" $LOG | grep -aE "$GS(.* )?mode=[a-z0-9_]+ position=[0-9]+" | grep -avE " mode=$GARM position=" | head -1)
    [ -n "$m" ] && { g_mode=1; why="$why hier_gather_status with a mode other than $GARM: $m;"; }
    ab=$(grep -aE "$GS.*aborted=1|hierarchical TP4 gather aborted" $LOG | grep -av 'WATCHER KILL' | head -1)
    [ -n "$ab" ] && { g_abort=1; why="$why GATHER ABORT: $ab;"; }
    [ "$1" != exit ] && [ "$1" -ge $GCAP ] && { g_cap=1; why="$why wall-time cap ${GCAP}s of gather arm $GARM reached;"; }
  else
    h=$(grep -aE -m1 "TP=4 hierarchical pair-first gather on|$GS" $LOG)
    [ -n "$h" ] && { g_mode=1; why="$why flat arm but the pair-first gather is on: $h;"; }
  fi
  return 0; }
# own session for the step, so the whole engine tree can be killed; evalh's killpg reaches only this wrapper,
# so a TERM from evalh (its AER/Xid guard) is turned into a kill of the step session here.
setsid "$@" >> $LOG 2>&1 < /dev/null &
PID=$!
t0=$(date +%s.%N); why=""; blocked=0; comm_ok=0; hier_ok=0; hier_abort=0; capkill=0; g_ok=0; g_abort=0; g_cap=0; g_mode=0; rss_peak=0; rss_last=""; flag20=0; nb=0; it=0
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
  read -r d02 d13 sb60 sb30 s60 s30 <<< "$(hist $O/wn)"
  [ $d02 -gt 10500 ] && why="$why 02:00.0 corrected $d02 in 60 s (> 10,500);"
  [ $d13 -gt 180 ] && why="$why 00:01.3 Timeout $d13 in 60 s (> 180);"
  [ $sb60 -ge 3 ] && why="$why switch B (08:00.0+00:03.1) corrected $sb60 in ${s60} s (>= 3 per 60 s);"
  [ $sb30 -ge 6 ] && why="$why switch B (08:00.0+00:03.1) corrected $sb30 in ${s30} s (>= 6 per 30 min);"
  # switch-B events with their time (and which counters moved), log-only devices
  ev=$(paste -d' ' $O/wp $O/wn | awk '$2=="aer_dev_correctable" && $1~/^(08:00\.0|00:03\.1)$/ && $8>$4 { printf "%s %s +%d; ",$1,$3,$8-$4 }')
  [ -n "$ev" ] && { nb=$((nb+1)); say "SWITCHB detail at t=${t}s: $ev(switch B 60 s: $sb60, 30 min: $sb30)"; }
  ev=$(paste -d' ' $O/wp $O/wn | awk '$2=="aer_dev_correctable" && $1~/^(00:03\.2|0c:00\.0)$/ && $3=="TOTAL_ERR_COR" && $8>$4 { printf "%s +%d; ",$1,$8-$4 }')
  [ -n "$ev" ] && echo "t=${t}s $ev" >> $O/logonly-events.txt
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
  if [ "$ARM" != flat ]; then
    if [ $hier_ok = 0 ]; then
      h=$(grep -a -m1 '\[1cat-comm\] TP=4 hierarchical switch-aware AR on:' $LOG)
      if [ -n "$h" ]; then
        if grep -qF "$WANT_L2" <<< "$h" && grep -qF 'FP16 exact' <<< "$h" && grep -qF '<= 40960 bytes/call' <<< "$h"; then
          hier_ok=1; say "hier OK: $h"; else why="$why wrong hierarchical mode line: $h;"; fi
      elif grep -aq 'hierarchical TP4 AR off' $LOG; then why="$why hierarchical path did not engage: $(grep -a -m1 'hierarchical TP4 AR off' $LOG);"
      elif [ ${t%.*} -gt 180 ]; then why="$why no hierarchical mode line after ${t}s;"; fi
    fi
    ab=$(grep -aE '^\[1cat-comm\] hier_status [a-z]+ rank=[0-9]+ .*aborted=1|hierarchical TP4 all-reduce aborted' $LOG | grep -av 'WATCHER KILL' | head -1)
    [ -n "$ab" ] && { hier_abort=1; why="$why HIER ABORT: $ab;"; }
    [ ${t%.*} -ge $CAP ] && { capkill=1; why="$why wall-time cap ${CAP}s of arm $ARM reached;"; }
  elif grep -aq 'TP=4 hierarchical switch-aware AR on' $LOG; then why="$why flat arm but the hierarchical path is on;"; fi
  gcheck ${t%.*}
  for p in $(ps -o pid= -s $PID 2>/dev/null); do
    [ -z "${libmap:-}" ] && libmap=$(grep -m1 -o '/[^ ]*lib1cat_sm70.so' /proc/$p/maps 2>/dev/null) && [ -n "$libmap" ] && say "loaded lib (pid $p maps): $libmap"
    h=$(awk '/^VmHWM/{print $2}' /proc/$p/status 2>/dev/null); [ -n "$h" ] && { [ "$h" -gt $rss_peak ] && rss_peak=$h; rss_last="pid $p VmHWM $h kB VmRSS $(awk '/^VmRSS/{print $2}' /proc/$p/status 2>/dev/null) kB at t=${t}s"; }; done
  if [ -n "$why" ]; then
    say "WATCHER KILL at ${t}s: $why"; kill -TERM -- -$PID 2>/dev/null; sleep 5; kill -KILL -- -$PID 2>/dev/null
    touch $O/killed; [ $blocked = 1 ] && { touch $O/blocked; { echo "m3 step $NAME at $(date -u +%FT%TZ), run $RUNID:"; echo "$why"; } >> $SN/BLOCKED; }; break
  fi
done
wait $PID; rc=$?
# lines printed in the last second before the exit (or a step that ended before its mode line) are checked here
if [ ! -e $O/killed ]; then w0=$why; gcheck exit; [ "$why" != "$w0" ] && say "GATHER CHECK at exit (rc $rc):${why#"$w0"}"; fi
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
say "SUMMARY aer increases over the step: ${AERD:-none}; switch-B events: $nb; 00:03.2/0c:00.0 (log only) samples with events: $(cat $O/logonly-events.txt 2>/dev/null | wc -l)"
grep " run $RUNID:" $EVT 2>/dev/null | while IFS= read -r l; do say "SUMMARY switch-B event $l"; done
say "SUMMARY kv: ${KV:-none}"
grep -aE 'DSV41 VRAM runtime' $LOG | grep -aE 'end of run' | while IFS= read -r l; do say "SUMMARY ${l:0:400}"; done
grep -aE '^(Prompt|Output|Tokens) +:' $LOG | while IFS= read -r l; do say "SUMMARY $l"; done
if [ "$ARM" != flat ]; then
  say "SUMMARY hier arm $ARM ok=$hier_ok abort=$hier_abort capkill=$capkill cap=${CAP}s mode: $(grep -a -m1 'TP=4 hierarchical switch-aware AR on' $LOG)"
  HS='^\[1cat-comm\] hier_status'
  say "SUMMARY hier_status lines: start $(grep -ac "$HS start" $LOG), alive $(grep -ac "$HS alive" $LOG), end $(grep -ac "$HS end" $LOG), aborted=1 $(grep -ac "$HS .*aborted=1" $LOG)"
  for r in 0 1 2 3; do l=$(grep -a "$HS [a-z]* rank=$r " $LOG | tail -1); say "SUMMARY hier_status last rank $r: ${l:-none}"; done
fi
say "SUMMARY gather arm $GARM ok=$g_ok abort=$g_abort capkill=$g_cap modekill=$g_mode cap=${GCAP}s mode: $(grep -a -m1 'TP=4 hierarchical pair-first gather on' $LOG)"
GSS='^\[1cat-comm\] hier_gather_status'
say "SUMMARY hier_gather_status lines: start $(grep -ac "$GSS start " $LOG), alive $(grep -ac "$GSS alive " $LOG), end $(grep -ac "$GSS end " $LOG), aborted=1 $(grep -aEc "$GSS .*aborted=1" $LOG)"
for r in 0 1 2 3; do l=$(grep -aE "$GSS [a-z]+ rank=$r " $LOG | tail -1); say "SUMMARY hier_gather_status last rank $r: ${l:-none}"; done
GWF='^\[1cat-comm\] hier_gather_status [a-z]+ rank=[0-9]+ (.* )?mode=[a-z0-9_]+ position=[0-9]+'
say "SUMMARY hier_gather_status well-formed ranks $(grep -aE "$GWF" $LOG | grep -aoE ' rank=[0-9]+ ' | sort -u | wc -l) of 4, unjudged fragments $(grep -aE "$GSS [a-z]+ rank=[0-9]+ " $LOG | grep -avEc "$GWF")"
grep -a SUMMARY $LOG > $O/summary.txt
[ -e $O/blocked ] && exit 99
[ $hier_abort = 1 ] && exit 95
[ $g_abort = 1 ] && exit 95
[ $capkill = 1 ] && exit 96
[ $g_cap = 1 ] && exit 96
[ $g_mode = 1 ] && exit 97
[ -e $O/killed ] && grep -q 'hierarchical mode line\|did not engage\|flat arm but' <<< "$why" && exit 97
[ -e $O/killed ] && { grep -q 'wrong comm\|no \[A\*\] Comm' <<< "$why" && exit 97; exit 98; }
[ $COMM = 1 ] && [ $comm_ok = 0 ] && [ $rc = 0 ] && { say "STOP: no pcie_host_mapped_ll [ACTIVE] line"; exit 97; }
exit $rc
