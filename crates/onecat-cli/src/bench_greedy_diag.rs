//! Greedy run-to-run determinism diagnostics for `onecat bench`
//! (`--greedy-repeats`, `--greedy-logprobs`).
//!
//! Repeats the 48-token greedy check `repeats` times inside one engine and prints, per step,
//! the chosen token and the top-K logprobs as exact IEEE-754 bit patterns, so runs can be
//! compared bit for bit (within one process and across processes / layouts / builds).

use anyhow::{Context, Result};
use onecat_engine::{OnecatEngine, SamplingParams};

const DIAG_MAX_TOKENS: usize = 48;

fn greedy_params(seed: u64, top_logprobs: usize) -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: -1,
        max_tokens: DIAG_MAX_TOKENS,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        seed,
        logprobs: top_logprobs > 0,
        top_logprobs,
        ..SamplingParams::default()
    }
}

/// Runs `repeats` rounds; each round does one plain greedy pass (the bench's own fast path)
/// and, when `top_logprobs > 0`, one greedy pass with per-step top-K logprobs.
pub(crate) async fn run_greedy_diag(
    engine: &OnecatEngine,
    prompt: &str,
    seed: u64,
    repeats: usize,
    top_logprobs: usize,
) -> Result<()> {
    let top_logprobs = top_logprobs.min(onecat_engine::MAX_TOP_LOGPROBS);
    println!("\n=== Greedy Diagnostics (repeats={repeats}, top_logprobs={top_logprobs}) ===");
    for round in 0..repeats {
        let mut passes = vec![0usize];
        if top_logprobs > 0 {
            passes.push(top_logprobs);
        }
        for k in passes {
            let prompt_tokens = engine.encode(prompt)?;
            let mut handle = engine.submit(prompt_tokens, greedy_params(seed, k));
            let mut ids = Vec::with_capacity(DIAG_MAX_TOKENS);
            loop {
                let tok = handle
                    .next_token()
                    .await
                    .context("greedy diagnostic stream ended without a finish reason")?;
                if k > 0 {
                    let (lp, tops) = tok.logprob_info.as_ref().map_or_else(
                        || (f32::NAN, String::new()),
                        |info| {
                            let tops = info
                                .top_logprobs
                                .iter()
                                .map(|(id, v)| format!("{id}:{:08x}", v.to_bits()))
                                .collect::<Vec<_>>()
                                .join(",");
                            (info.logprob, tops)
                        },
                    );
                    println!(
                        "GREEDY_LP r={round} i={} id={} lp={:08x} ({lp:.6}) top={tops}",
                        ids.len(),
                        tok.token_id,
                        lp.to_bits()
                    );
                }
                ids.push(tok.token_id);
                if tok.finish_reason.is_some() {
                    break;
                }
            }
            println!("GREEDY_IDS r={round} k={k} n={} ids={ids:?}", ids.len());
        }
    }
    Ok(())
}
