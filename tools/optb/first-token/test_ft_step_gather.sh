#!/bin/bash
# test_ft_step_gather.sh OUTDIR [CASE_REGEX]   CPU-only mock-log test of the ft-step.sh gather arm (optb/m4-gather).
# Runs ft-step.sh (the copy next to this script) on a mock engine that prints scripted log lines; no GPU process,
# no gpu.lock. Sandboxed: every case gets its own HOME under OUTDIR (so the GATE 3 shared history, switchB-events and
# BLOCKED file are fake ones, never m4/snaps), a stub nvidia-smi (no GPU query) and a stub journalctl (empty kernel
# log), a throw-away pinned git tree (FT_WT / FT_PIN_FILE) and a dummy lib dir. AER counters and link state are
# read from the real sysfs (read-only), so a real AER increase during the test would show up as rc 98/99.
# The "no mode line within 180 s" case takes ~3 min; all cases run in parallel. Exit 0 = all cases as expected.
set -u
SEL=${2:-.}
OUT=$(mkdir -p "$1" && cd "$1" && pwd); FT=$(cd "$(dirname "$0")" && pwd)/ft-step.sh
rm -rf "$OUT/cases"; mkdir -p "$OUT/stub" "$OUT/lib" "$OUT/cases"
cat > "$OUT/stub/nvidia-smi" <<'EOF'
#!/bin/bash
# stub: the VRAM sampler gets fake rows until killed; the compute-app query is empty (no GPU is touched)
case " $* " in *" -lms "*) while :; do echo "2026/12/19 00:00:00.000, 0, 100, 32000"; sleep 0.1; done ;; esac
exit 0
EOF
cat > "$OUT/stub/journalctl" <<'EOF'
#!/bin/bash
case " $* " in *" --show-cursor "*) echo "-- cursor: mock" ;; esac
exit 0
EOF
chmod +x "$OUT/stub/"*; : > "$OUT/lib/lib1cat_sm70.so"
TREE=$OUT/tree; rm -rf "$TREE"; mkdir -p "$TREE"
git -C "$TREE" init -q && echo pin > "$TREE/f" && git -C "$TREE" add f &&
  git -C "$TREE" -c user.name=mock -c user.email=mock@invalid commit -qm pin && git -C "$TREE" rev-parse HEAD > "$OUT/pin.sha"

# mock engine: SCENARIO -> scripted stderr lines (the real launcher appends engine output to step.log the same way)
cat > "$OUT/engine.sh" <<'EOF'
#!/bin/bash
S=$1   # $2 = case name (only so each case has its own process line)
on(){ echo "[1cat-comm] TP=4 hierarchical pair-first gather on: pairs (GPU0,GPU1) + (GPU2,GPU3), cross hop via $1, all_gather + all_to_all, <= ${2:-20480} bytes/slice (larger calls flat)" >&2; }
st(){ for r in 0 1 2 3; do echo "[1cat-comm] hier_gather_status $1 rank=$r mode=$2 position=$r aborted=${3:-0}" >&2; done; }
echo "[A4] Comm            : pcie_host_mapped_ll [ACTIVE]"
case $S in
  host_ok) on "pinned host RAM"; st start host; sleep 3; st alive host; sleep 1; st end host ;;
  p2p_ok)  on "direct cross-switch P2P"; st start p2p; sleep 3; st end p2p ;;
  flat_ok) sleep 3 ;;
  on_host_late) sleep 2; on "pinned host RAM"; st start host; st end host ;;  # exits right after its lines
  flat_but_on) on "pinned host RAM"; sleep 60 ;;
  flat_but_status) st start host; sleep 60 ;;
  host_gets_p2p) on "direct cross-switch P2P"; sleep 60 ;;
  wrong_cap) on "pinned host RAM" 40960; sleep 60 ;;
  off_line) echo "[1cat-comm] hierarchical TP4 gather off (cross-switch P2P not available); flat path kept" >&2; sleep 60 ;;
  mode_mismatch) on "direct cross-switch P2P"; st start host; sleep 60 ;;
  ready_split) on "direct cross-switch P2P"; for r in 0 1 2; do echo "[1cat-comm] hier_gather_status start rank=$r mode=p2p position=$r aborted=0" >&2; done
    echo "[1cat-comm] hier_gather_status start rank=3 mode=p2p[1Cat-vLLM 2.0.0 READY] boot_s=4.666 total_ready_s=149.931" >&2
    echo "[1cat-comm] hier_gather_status start rank=2 mode=[1Cat-vLLM 2.0.0 READY] boot_s=4.671" >&2; sleep 3; st end p2p ;;
  ready_split_wrong) on "direct cross-switch P2P"; echo "[1cat-comm] hier_gather_status start rank=3 mode=p2p[1Cat-vLLM 2.0.0 READY] boot_s=4.666" >&2
    st start host; sleep 60 ;;
  abort_status) on "direct cross-switch P2P"; st start p2p; sleep 2
    echo "[1cat-comm] hier_gather_status alive rank=2 mode=p2p position=2 aborted=1" >&2; sleep 60 ;;
  abort_error) on "pinned host RAM"; st start host; sleep 2
    echo "Error: rank 1: hierarchical TP4 gather aborted (spin timeout on a peer GPU); outputs since then are invalid, restart the engine" >&2; sleep 60 ;;
  abort_at_exit) on "pinned host RAM"; st start host; sleep 2
    echo "onecat: hierarchical TP4 gather aborted earlier (bounded spin timed out on a rank); restart" >&2; exit 1 ;;
  quick_exit) exit 0 ;;   # gather arm, but the step ends before any mode line
  long_quiet) sleep 400 ;;
  engine_rc3) on "pinned host RAM"; st start host; sleep 2; exit 3 ;;
esac
exit 0
EOF
chmod +x "$OUT/engine.sh"

# case NAME ARM SCENARIO EXPECTED_RC MAX_SECONDS [VAR=VALUE ...] -- [PATTERN that must be in step.log ...]
run_case(){ [[ $1 =~ $SEL ]] || return 0; local n=$1 arm=$2 sc=$3 want=$4 maxs=$5; shift 5; local envs=() pats=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done; [ "${1:-}" = -- ] && shift; pats=("$@")
  local C=$OUT/cases/$n; mkdir -p "$C/home"; local t0=$SECONDS
  env -u ONECAT_HIER_GATHER -u ONECAT_HIER_TP4_DENY -u FT_GATHER_CAP_S -u OPTB_GATHER_ARM \
    HOME="$C/home" PATH="$OUT/stub:$PATH" FT_BENCH="$C/bench" FT_WT="$TREE" FT_PIN_FILE="$OUT/pin.sha" \
    LD_LIBRARY_PATH="$OUT/lib" ${arm:+OPTB_GATHER_ARM=$arm} "${envs[@]}" \
    bash "$FT" "$n" comm -- bash "$OUT/engine.sh" "$sc" "$n" > "$C/stdout.txt" 2>&1
  local rc=$? dt=$((SECONDS - t0)) bad="" L=$C/bench/steps/$n/step.log
  [ "$rc" = "$want" ] || bad="$bad rc $rc (want $want);"
  [ $dt -le $maxs ] || bad="$bad took ${dt}s (max ${maxs}s);"
  for p in "${pats[@]}"; do grep -aqE -- "$p" "$L" 2>/dev/null || bad="$bad missing /$p/;"; done
  pgrep -f "$OUT/engine.sh $sc $n\$" > /dev/null && bad="$bad engine still alive;"
  [ -n "$(ls "$C/home/ai-lab/bench/2026-12-18-optb/m4/snaps/BLOCKED" 2>/dev/null)" ] && bad="$bad BLOCKED written;"
  if [ -z "$bad" ]; then echo "PASS $n (arm ${arm:-unset}, $sc): rc $rc in ${dt}s"; else echo "FAIL $n (arm ${arm:-unset}, $sc):$bad"; fi > "$C/verdict.txt"; }

run_case host_ok        host host_ok          0 20 -- 'gather OK: .*pinned host RAM' 'ONECAT_HIER_GATHER=host' 'comm OK' \
  'SUMMARY gather arm host ok=1 abort=0 capkill=0 modekill=0 cap=300s' 'start 4, alive 4, end 4, aborted=1 0' 'last rank 3: .*hier_gather_status end rank=3' &
run_case p2p_ok         p2p  p2p_ok           0 20 -- 'gather OK: .*direct cross-switch P2P' 'cap=1800s' 'start 4, alive 0, end 4' &
run_case flat_ok        ""   flat_ok          0 20 -- 'gather arm flat: ONECAT_HIER_GATHER=unset' 'SUMMARY gather arm flat ok=0 abort=0 capkill=0 modekill=0' &
run_case flat_explicit  flat flat_ok          0 20 -- 'gather arm flat: ONECAT_HIER_GATHER=unset' &
run_case flat_drops_env ""   flat_ok          0 20 ONECAT_HIER_GATHER=p2p -- 'gather arm flat: ONECAT_HIER_GATHER=unset' &
run_case on_late_exit   host on_host_late     0 20 -- 'gather OK' 'SUMMARY gather arm host ok=1' &
run_case flat_but_on    ""   flat_but_on     97 20 -- 'WATCHER KILL .*flat arm but the pair-first gather is on' &
run_case flat_but_stat  ""   flat_but_status 97 20 -- 'flat arm but the pair-first gather is on: \[1cat-comm\] hier_gather_status' &
run_case host_gets_p2p  host host_gets_p2p   97 20 -- 'wrong gather mode line: .*direct cross-switch P2P' &
run_case p2p_gets_host  p2p  host_ok         97 20 -- 'wrong gather mode line: .*pinned host RAM' &
run_case wrong_cap      host wrong_cap       97 20 -- 'wrong gather mode line: .*<= 40960 bytes/slice' &
run_case off_line       p2p  off_line        97 20 -- 'gather path did not engage: .*cross-switch P2P not available' &
run_case mode_mismatch  p2p  mode_mismatch   97 20 -- 'hier_gather_status with a mode other than p2p' &
run_case ready_split    p2p  ready_split      0 20 -- 'gather OK' 'unjudged fragments 2' 'well-formed ranks 4 of 4' &
run_case ready_split_wrong p2p ready_split_wrong 97 20 -- 'hier_gather_status with a mode other than p2p: .*mode=host position=' &
run_case abort_status   p2p  abort_status    95 20 -- 'WATCHER KILL .*GATHER ABORT: .*rank=2 .*aborted=1' 'abort=1' 'aborted=1 1' &
run_case abort_error    host abort_error     95 20 -- 'GATHER ABORT: Error: rank 1: hierarchical TP4 gather aborted' &
run_case abort_at_exit  host abort_at_exit   95 20 -- 'GATHER ABORT: onecat: hierarchical TP4 gather aborted earlier' &
run_case quick_exit     host quick_exit      97 20 -- 'GATHER CHECK at exit \(rc 0\): no gather mode line before the step exited' &
run_case engine_rc3     host engine_rc3       3 20 -- 'gather OK' 'SUMMARY gather arm host ok=1 abort=0' &
run_case cap_lower      host host_gets_p2p   97 20 FT_GATHER_CAP_S=4 -- 'cap=4s' &   # mode kill comes first
run_case cap_kill       host long_quiet      96 20 FT_GATHER_CAP_S=4 -- 'wall-time cap 4s of gather arm host reached' &
run_case cap_no_raise   host host_ok          0 20 FT_GATHER_CAP_S=5000 -- 'wall-time cap 300s' 'cap=300s' &
run_case cap_bad        host host_ok          2 10 FT_GATHER_CAP_S=abc -- 'REFUSED: FT_GATHER_CAP_S=abc' &
run_case deny           host host_ok          2 10 ONECAT_HIER_TP4_DENY=0000:08:00.0 -- 'REFUSED: gather arm host with ONECAT_HIER_TP4_DENY' &
run_case bad_arm        bogus host_ok         2 10 -- 'REFUSED: OPTB_GATHER_ARM=bogus' &
run_case no_line_180    host long_quiet      97 200 -- 'WATCHER KILL at 18[1-9]\.[0-9]s: .*no gather mode line after 18[1-9]s' &
wait
cat "$OUT"/cases/*/verdict.txt | sort -k2 | tee "$OUT/verdicts.txt"
P=$(grep -c '^PASS' "$OUT/verdicts.txt"); F=$(grep -c '^FAIL' "$OUT/verdicts.txt"); echo "TOTAL: $P PASS, $F FAIL"
[ "$F" = 0 ] && [ "$P" -gt 0 ]
