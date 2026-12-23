// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w27-solo-spec — W27 wiring between the ranks, the engine start / wake and the scheduler
// (CP-50 ON-4: rank agreement stops the start on a fault; the wake rebuild keeps the switch).

use onecat_models::SpecSolo;
use onecat_plan::ModelFamily;

use super::super::single_node_control::apply_wake_reports;
use super::super::types::{RankInitReport, SchedulerRebuildConfig};
use super::agree_spec_solo;

const LEAN: Option<SpecSolo> = Some(SpecSolo {
    lean: true,
    max_kv: 16_384,
    multi: 1,
    widths: false,
    widths_pin: 0,
});

fn report(rank: usize, spec_solo: Option<SpecSolo>, mtp_max_batch: usize) -> RankInitReport {
    RankInitReport {
        accel: None,
        rank,
        timings: Default::default(),
        graph_s: 0.0,
        captured_buckets: vec![1, 2, 4],
        lazy_buckets: vec![1, 2, 4, 8],
        mtp_steps: 4,
        mtp_max_batch,
        mtp_captured_buckets: vec![1],
        mtp_lazy_buckets: vec![1],
        captured_spec_ks: vec![(1, vec![4])],
        spec_solo,
        drafter_loan: None,
        usable_kv_blocks: 4_096,
        usable_gdn_slots: 32,
        num_gdn_prefix_slots: 0,
        gdn_prefix_slot_start: 33,
        graph_max_kv_len: Default::default(),
        kv_host_bytes_per_block: 0,
        gdn_host_bytes_per_slot: 0,
        supports_embeddings: false,
        has_vision_tower: false,
    }
}

fn ranks(spec_solo: Option<SpecSolo>, mtp_max_batch: usize) -> Vec<RankInitReport> {
    (0..4)
        .map(|r| report(r, spec_solo, mtp_max_batch))
        .collect()
}

#[test]
fn ranks_must_agree_or_the_start_stops() {
    assert_eq!(agree_spec_solo(&ranks(LEAN, 1), 4).unwrap(), LEAN);
    assert_eq!(agree_spec_solo(&ranks(None, 5), 4).unwrap(), None);
    assert_eq!(agree_spec_solo(&[], 4).unwrap(), None);
    // Drafting not active on every rank: the switch is off (the scheduler would not draft either).
    assert_eq!(agree_spec_solo(&ranks(LEAN, 1), 0).unwrap(), None);
    let mut one_off = ranks(LEAN, 1);
    one_off[2].spec_solo = None;
    let mut other_kv = ranks(LEAN, 1);
    other_kv[3].spec_solo = Some(SpecSolo {
        lean: true,
        max_kv: 8_192,
        multi: 1,
        widths: false,
        widths_pin: 0,
    });
    let mut other_mode = ranks(LEAN, 1);
    other_mode[0].spec_solo = Some(SpecSolo {
        lean: false,
        max_kv: 16_384,
        multi: 1,
        widths: false,
        widths_pin: 0,
    });
    for (name, r) in [
        ("one off", one_off),
        ("max_kv", other_kv),
        ("mode", other_mode),
    ] {
        let e = agree_spec_solo(&r, 4).unwrap_err().to_string();
        assert!(e.contains("disagree"), "{name}: {e}");
    }
    // The switch on with a draft batch above 1 means the rank did not lower its draft batch (CP-50 M9).
    let e = agree_spec_solo(&ranks(LEAN, 5), 4).unwrap_err().to_string();
    assert!(e.contains("draft batch"), "{e}");
}

#[test]
fn wake_rebuild_keeps_the_switch_or_refuses_the_wake() {
    let cfg = SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 5,
        prefill_chunk: 512,
        max_context: 16_384,
        vocab_size: 65_536,
        hidden_size: 64,
        allow_prefix_reuse_base: true,
        has_gdn: true,
        model_family: ModelFamily::DeepseekV41,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: 4,
        dcp_size: 1,
        eos_token_ids: vec![1],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    };
    let mut s = cfg.build(4_096, 32, 0, 33, 4, 1, 0, 0);
    assert_eq!(s.spec_solo(), None);
    let (mut b, mut mb, mut k, mut len) = (vec![], vec![], 0, Default::default());
    apply_wake_reports(
        &ranks(LEAN, 1),
        &cfg,
        &mut s,
        &mut b,
        &mut mb,
        &mut k,
        &mut len,
    )
    .unwrap();
    assert_eq!((k, s.spec_solo()), (4, LEAN));
    let mut bad = ranks(LEAN, 1);
    bad[1].spec_solo = None;
    let r = apply_wake_reports(&bad, &cfg, &mut s, &mut b, &mut mb, &mut k, &mut len);
    assert!(r.is_err());
    assert_eq!(
        s.spec_solo(),
        LEAN,
        "a refused wake leaves the scheduler as it was"
    );
    apply_wake_reports(
        &ranks(None, 1),
        &cfg,
        &mut s,
        &mut b,
        &mut mb,
        &mut k,
        &mut len,
    )
    .unwrap();
    assert_eq!(s.spec_solo(), None);
}

#[test]
fn w30_multi_lets_the_draft_batch_reach_the_switch() {
    let m3 = Some(SpecSolo {
        lean: true,
        max_kv: 16_384,
        multi: 3,
        widths: false,
        widths_pin: 0,
    });
    assert_eq!(agree_spec_solo(&ranks(m3, 3), 4).unwrap(), m3);
    assert_eq!(agree_spec_solo(&ranks(m3, 2), 4).unwrap(), m3);
    let err = agree_spec_solo(&ranks(m3, 4), 4).unwrap_err().to_string();
    assert!(err.contains("not <= 3"), "{err}");
    // W27 alone (multi 1): still exactly the old rule and message.
    let err = agree_spec_solo(&ranks(LEAN, 2), 4).unwrap_err().to_string();
    assert!(err.contains("[2, 2, 2, 2], not 1:"), "{err}");
}
