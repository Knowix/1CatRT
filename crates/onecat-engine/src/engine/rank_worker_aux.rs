// SPDX-License-Identifier: Apache-2.0
use super::super::rank_worker_init::{ActiveRankState, RankCtx};
use super::super::submit::build_ngram_seed_step;
use super::super::types::StepDispatch;
use anyhow::Result;
use onecat_models::StepInput;
use onecat_models::deepseek_v41::spec_lookup_requested;
use onecat_ops::OnecatStream;
use onecat_plan::{AccelerationProfile, ModelFamily, SpecAccelPolicy};

/// The cached prompt prefixes of `seeds` as a host-only step, for a model that keeps each request's
/// token history (n-gram drafter). It clears what the slot's previous request left there.
fn history_seed_step(
    accel: Option<&AccelerationProfile>,
    family: ModelFamily,
    seeds: &[(i32, Vec<i32>)],
) -> Option<StepInput> {
    // DeepSeek V4.1 with prompt lookup drafts with DSpark, so its profile does not say "n-gram".
    let keeps_history = accel.is_some_and(|a| {
        (a.spec.policy == SpecAccelPolicy::NgramLookup && a.spec.active)
            || spec_lookup_requested(family)
    });
    (keeps_history && !seeds.is_empty())
        .then(|| build_ngram_seed_step(seeds))
        .filter(|s| s.num_seqs > 0)
}

pub(super) fn run_mtp_prefill_sync(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    step: &StepDispatch,
    sampled_tokens: &[i32],
    stream: OnecatStream,
) -> Result<()> {
    let seed_step = history_seed_step(
        st.runner.accel_profile(),
        ctx.model_cfg.family,
        &step.ngram_prefix_seeds,
    );
    if let Some(seed_step) = seed_step {
        st.runner
            .mtp_prefill_sync(&ctx.sess, ctx.comm.as_ref(), &seed_step, &[], stream)?;
    }
    st.runner
        .draft_prefix_sync(&step.input, &step.restore_gdn_copies, true, stream)?;
    st.runner.mtp_prefill_sync(
        &ctx.sess,
        ctx.comm.as_ref(),
        &step.input,
        sampled_tokens,
        stream,
    )?;
    st.runner
        .draft_prefix_sync(&step.input, &step.save_gdn_copies, false, stream)
}

#[cfg(test)]
#[path = "rank_worker_aux_tests.rs"]
mod tests;
