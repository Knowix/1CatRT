// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — 600-case scheduler simulation: the same traffic gives the same schedule in every run.
//
// Run it by hand; it needs no GPU and takes about a minute:
//   cargo run --manifest-path crates/Cargo.toml -p onecat-engine --example scheduler_sim
//
// Each case runs twice. Every map has its own hash seed, so runs in one process already differ when hash-map
// order leaks into the schedule. To compare two processes, diff their `SIMTRACE` lines.

mod sim;

use onecat_engine::scheduler::ScheduledWork;
use onecat_engine::{
    CancellationToken, ContinuousScheduler, FinishReason, GenerateRequest, SamplingParams,
    TokenOutput,
};
use sim::{FNV_OFFSET, FNV_PRIME, dummy_tokenizer, run};

const CASES: u64 = 600;

fn main() {
    let tokenizer = dummy_tokenizer();
    let (mut all, mut lines, mut evictions) = (FNV_OFFSET, 0, 0);
    let mut unstable = Vec::new();
    for case in 0..CASES {
        let (first, evicted) = run(case, &tokenizer);
        println!(
            "SIMTRACE {case} {:016x} lines {} point-evictions {evicted}",
            first.hash, first.lines
        );
        if run(case, &tokenizer).0.hash != first.hash {
            unstable.push(case);
        }
        all = (all ^ first.hash).wrapping_mul(FNV_PRIME);
        lines += first.lines;
        evictions += evicted;
    }
    println!("SIMTRACE-ALL {CASES} cases {all:016x} lines {lines} point-evictions {evictions}");
    assert!(evictions > 500, "too few evictions to test: {evictions}");
    assert!(
        unstable.is_empty(),
        "cases whose schedule differs between two runs: {unstable:?}"
    );
}
