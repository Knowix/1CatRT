// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-prefill-share — the real scheduler against the step lists of the W20 simulator.
//
// `prefill_sim_cases.txt` is written by `prefill5_cases.py` (lab-notes, w20-spec/tools). Lines: `C` name and
// switches, `A` request (id, arrival us, group, shared tokens, prompt, answer), `S` expected step (its length in
// us, `D` ids or `P` id:rows and the layer cut), `E` end. Time is virtual: the step lengths come from the file.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokio::sync::mpsc;

use super::*;

struct Arrival {
    id: u64,
    at: u64,
    prompt: Vec<i32>,
    out: usize,
}

/// Prompts of one group share their first `shared` tokens; everything else differs from the first token on.
fn prompt(id: u64, group: i64, shared: usize, len: usize) -> Vec<i32> {
    let own = |i: usize| (((i as u64 + 7) * (id * 7919 + 13)) % 50_000) as i32 + 1_000 + id as i32;
    let common = |i: usize| ((i as i64 * 104_729 + group) % 50_000) as i32 + 60_000;
    let pick = |i: usize| match i {
        _ if group >= 0 && i < shared => common(i),
        _ if i == 0 || (group >= 0 && i == shared) => 200_000 + id as i32,
        _ => own(i),
    };
    (0..len).map(pick).collect()
}

fn scheduler(f: &[&str]) -> ContinuousScheduler {
    let n = |i: usize| f[i].parse::<usize>().unwrap();
    let dcp = if n(8) > 0 { 4 } else { 1 };
    let kv = PagedKvPool::new(60_000, 16, true).with_dcp_size(dcp);
    ContinuousScheduler::new(kv, 5, 5, 512, 262_144, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(5, 32)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
        .with_prefill_short_first(n(2))
        .with_prefill_decode_share(n(3))
        .with_prefill_shared_wait(n(4) == 1)
        .with_prefill_one_prompt(n(5) == 1)
        .with_prompt_skip_keep((n(6) == 1).then_some(0))
        .with_prompt_skip_layered(n(7) == 1)
        .with_prefill_fast_rows(n(8))
}

fn describe(step: &ScheduledStep) -> String {
    if step.input.is_pure_decode {
        let ids: Vec<String> = step.seqs.iter().map(|s| s.seq_id.to_string()).collect();
        return format!("D {}", ids.join(","));
    }
    let rows: Vec<String> = step
        .seqs
        .iter()
        .map(|s| format!("{}:{}", s.seq_id, s.chunk_tokens))
        .collect();
    format!("P {} {}", rows.join(","), step.input.prompt_skip.cut)
}

#[test]
fn real_scheduler_takes_the_steps_the_simulator_takes() {
    let (mut cases, mut steps) = (0, 0);
    let mut sched = None;
    let (mut arrivals, mut rx_keep) = (VecDeque::new(), Vec::new());
    let (mut now, mut at_step, mut name) = (0u64, 0usize, String::new());
    // `ONECAT_W20_SIM_CASES=<file>` runs a bigger set.
    let more = std::env::var("ONECAT_W20_SIM_CASES").ok();
    let text = more.map(|p| std::fs::read_to_string(p).unwrap());
    let text = text
        .as_deref()
        .unwrap_or(include_str!("prefill_sim_cases.txt"));
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "C" => {
                sched = Some(scheduler(&f));
                (now, at_step, name) = (0, 0, line.to_string());
                rx_keep.clear();
            }
            "A" => arrivals.push_back(Arrival {
                id: f[1].parse().unwrap(),
                at: f[2].parse().unwrap(),
                prompt: prompt(
                    f[1].parse().unwrap(),
                    f[3].parse().unwrap(),
                    f[4].parse().unwrap(),
                    f[5].parse().unwrap(),
                ),
                out: f[6].parse().unwrap(),
            }),
            "S" => {
                let s = sched.as_mut().unwrap();
                if !s.has_work() {
                    now = now.max(arrivals[0].at);
                }
                while arrivals.front().is_some_and(|a| a.at <= now) {
                    let a = arrivals.pop_front().unwrap();
                    let (tx, rx) = mpsc::unbounded_channel();
                    rx_keep.push(rx);
                    s.enqueue(GenerateRequest {
                        lora_adapter: None,
                        id: a.id,
                        prompt_tokens: a.prompt,
                        vision_images: Vec::new(),
                        mrope_positions: None,
                        mrope_position_delta: 0,
                        sampling: SamplingParams {
                            max_tokens: a.out,
                            ..SamplingParams::default()
                        },
                        token_mask: None,
                        prefix_leader_id: None,
                        cancel: CancellationToken::new(),
                        tx,
                    });
                }
                let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
                    panic!("{name}: no step {at_step}");
                };
                assert_eq!(describe(&step), f[2..].join(" "), "{name}: step {at_step}");
                let toks = vec![10; step.seqs.len()];
                s.commit_step_fast(&step, &toks);
                let us: u64 = f[1].parse().unwrap();
                s.observe_step_timing(step.input.is_pure_decode, us);
                now += us;
                (at_step, steps) = (at_step + 1, steps + 1);
            }
            _ => {
                let s = sched.take().unwrap();
                assert!(arrivals.is_empty() && !s.has_work(), "{name}: work left");
                assert!(s.shared_waits.is_empty(), "{name}: a wait is left");
                cases += 1;
            }
        }
    }
    println!("{cases} cases, {steps} steps equal");
    assert!(cases >= 30 && steps > 3_000, "{cases} cases, {steps} steps");
}
