#!/bin/bash
# test_goal.sh [OUT]: the W11 goal-harness checks, CPU only (no GPU, no lock, a fake AER tree, never m4/snaps).
#  1. answer-checker selftest
#  2. reproduction: ingest the M3 run.json files and compare with the numbers M3 published
#     (m3/amend2/speed-gate.txt, M3-REPORT.md V4 / A2.2 / A2.4 / E3)
#  3. mock server runs: both suites, control-candidate-control, lossless PASS, lossy FAIL, environment refusal,
#     GATE 3 limit (rc 98), BLOCKED (rc 99) and the refusal after it, code-pin refusal
#  4. goal_summary.py on both test ledgers
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/ai-lab/scratch/maya-ds/.venv/bin/python}
B=$HOME/ai-lab/bench/2026-12-18-optb
R=$B/eval/runs
T=${1:-$B/goal/test}
F=$(mktemp -d /tmp/goal-g3fake.XXXXXX)
mkdir -p "$T"
rm -rf "$T/runs" "$T/ledger-mock.jsonl" "$T/ledger-repro.jsonl" "$T"/cmp-*
$PY -I gate3_fake.py init "$F" > /dev/null || exit 1
say() { echo; echo "##### $*"; }
fail=0
expect() { if [ "$1" = "$2" ]; then echo "OK   $3 (rc $1)"; else echo "FAIL $3: rc $1, expected $2"; fail=1; fi; }

say "1. selftest"
$PY -I goal.py selftest | tail -1; expect "${PIPESTATUS[0]}" 0 selftest

say "2. reproduction (ingest, ledger $T/ledger-repro.jsonl)"
L="--ledger $T/ledger-repro.jsonl"
$PY -I goal.py ingest $R/speed-old --config-name m3-eager-old-92422c80d --suite speed $L | grep -v "^\["
$PY -I goal.py ingest $R/speed-new --config-name m3-eager-463039e71 --suite speed $L | grep -v "^\["
echo "  published (m3/amend2/speed-gate.txt):"; sed 's/^/    /' $B/m3/amend2/speed-gate.txt | head -2
$PY -I goal.py ingest $R/v1b-r3 --config-name m3-eager-463039e71 --suite both $L | grep -v "^\["
echo "  published (M3-REPORT A2.4/A2.5): 66K TTFT 662.9 s, 99.52 tok/s, 3 of 3 passphrases; p19 TTFT 80.9 s"
$PY -I goal.py ingest $R/v4r-a --config-name m3-eager-463039e71 --suite quality $L | grep -v "^\["
$PY -I goal.py ingest $R/v4r-b --config-name m3-eager-463039e71 --suite quality --ref $R/v4r-a --lossless \
    --compare-out $T/cmp-v4r-b-vs-v4r-a $L | grep -v "^\["
echo "  published (M3-REPORT V4 (iii), A2.2): 1.172 1.284 1.492 1.186 8.756 12.804, all 2.586, top-20 0.920;"
echo "    4,481 of 4,481 rows identical, greedy 20/20, KL 0, top-1 1.000, needle 20 found"
$PY -I goal.py ingest $R/e3-ppl --config-name m3-eager-92422c80d-e3 --suite quality $L | grep -v "^\["
echo "  published (M3-REPORT E3): C3 1.341 / 0.988, C4 1.294 / 0.984"

say "3. mock runs (ledger $T/ledger-mock.jsonl, fake AER tree $F)"
X="--no-lock --gate3-root $F/devices --gate3-dir $F/snaps --max-load 100 --ledger $T/ledger-mock.jsonl --out-root $T/runs"
run() { local n=$1; shift; nice $PY -I goal.py "$@" > "$T/$n.out" 2>&1; local rc=$?; grep -E "^(==|   (vs|verdict|decode_c1@64K))|REFUSED|WATCHER KILL" "$T/$n.out" | head -12; return $rc; }
run mock-a-both run --config configs/test/mock-a.json --name mock-a-both --suite both --port 18201 $X
expect $? 0 "mock-a both suites"
run mock-ccc1 ccc --control configs/test/mock-a.json --candidate configs/test/mock-fast.json --name mock-ccc1 --port 18202 $X
expect $? 0 "CCC mock-a / mock-fast / mock-a"
grep -A6 "^== CCC" "$T/mock-ccc1.out"
run mock-fast-q run --config configs/test/mock-fast.json --name mock-fast-q --suite quality --ref $T/runs/mock-a-both --port 18203 $X
expect $? 0 "lossless candidate vs ref (expect PASS lossless)"
run mock-noisy-q run --config configs/test/mock-noisy.json --name mock-noisy-q --suite quality --ref $T/runs/mock-a-both --port 18204 $X
expect $? 0 "lossy candidate vs ref (expect FAIL lossy)"
run mock-refused run --config configs/test/mock-a.json --name mock-refused --suite speed --port 18205 ${X/--max-load 100/--max-load 0.01}
expect $? 96 "environment refusal (max load 0.01)"
SMALL="--decode 512:2,65536:3 --prefill 2048:1"
( sleep 25; $PY -I gate3_fake.py bump "$F" 08:00.0 aer_dev_correctable BadTLP 3 > /dev/null ) &
run mock-g3-limit run --config configs/test/mock-a.json --name mock-g3-limit --suite speed --port 18206 $X $SMALL
expect $? 98 "GATE 3 switch-B limit during a run"
wait; sleep 65
( sleep 25; $PY -I gate3_fake.py bump "$F" 02:00.0 aer_dev_nonfatal CmpltTO 1 > /dev/null ) &
run mock-g3-blocked run --config configs/test/mock-a.json --name mock-g3-blocked --suite speed --port 18207 $X $SMALL
expect $? 99 "GATE 3 uncorrectable during a run (BLOCKED marker in the fake tree)"
wait
run mock-g3-after run --config configs/test/mock-a.json --name mock-g3-after --suite speed --port 18208 $X $SMALL
expect $? 99 "next run refused while BLOCKED exists"
rm -f "$F/snaps/BLOCKED"
sed -e 's#"repo": null#"repo": "~/ai-lab/optb/wt-integ", "pin": "0000000000000000000000000000000000000000"#' \
    -e 's/"mock-a"/"mock-pinned"/' configs/test/mock-a.json > "$T/mock-pinned.json"
run mock-pin-refused run --config "$T/mock-pinned.json" --name mock-pin-refused --suite speed --port 18209 $X
expect $? 96 "code-pin refusal (HEAD != pin)"
[ -e $B/m4/snaps/BLOCKED ] && { echo "FAIL: the real m4/snaps/BLOCKED exists"; fail=1; } || echo "OK   real m4/snaps untouched by the tests"

say "4. summaries"
$PY -I goal_summary.py --ledger $T/ledger-repro.jsonl
$PY -I goal_summary.py --ledger $T/ledger-mock.jsonl | head -60
rm -rf "$F"
echo; [ $fail = 0 ] && echo "test_goal.sh: ALL CHECKS AS EXPECTED" || echo "test_goal.sh: SOME CHECKS FAILED"
exit $fail
