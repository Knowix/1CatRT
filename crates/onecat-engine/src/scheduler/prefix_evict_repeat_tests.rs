// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — The scheduler simulation cases that meet a restore-point eviction tie repeat exactly.
// `examples/scheduler_sim` runs all 600 cases by hand.

use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenOutput,
};

#[path = "../../examples/scheduler_sim/sim.rs"]
mod sim;

/// The cases of the 600 whose schedule meets an eviction tie (both under the LRU policy).
const TIE_CASES: [u64; 2] = [377, 433];

#[test]
fn schedules_with_eviction_ties_repeat() {
    assert_eq!(
        sim::RETENTION_INTERVAL_TOKENS,
        super::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS
    );
    let tokenizer = sim::dummy_tokenizer();
    for case in TIE_CASES {
        let first = sim::run(case, &tokenizer).0.hash;
        for _ in 0..15 {
            assert_eq!(sim::run(case, &tokenizer).0.hash, first, "case {case}");
        }
    }
}
