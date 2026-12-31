// SPDX-License-Identifier: Apache-2.0
// Real-checkpoint check of the DSpark drafter load plan (skipped unless MIA_EXL3_DIR is set):
//   MIA_EXL3_DIR  the Mia-AiLab EXL3 dir holding mtp-adaptive{0,1,2}, mtp-dense, mtp-native
// Headers only: reads no tensor data. Expected per-rank MiB from optb/spec spec_vram.py (same
// rules, computed independently in Python from the same headers).

use std::path::PathBuf;

use onecat_exl3::dsv41::open_dsv41_text;
use onecat_exl3::mtp::{MainProjSplit, check_mtp_inventory, plan_mtp_rank};

const MIB: f64 = (1u64 << 20) as f64;

fn close(got: u64, want_mib: f64, tol_mib: f64, what: &str) {
    let g = got as f64 / MIB;
    assert!(
        (g - want_mib).abs() <= tol_mib,
        "{what}: {g:.3} MiB, want {want_mib} +- {tol_mib}"
    );
}

#[test]
fn mia_drafter_plan_matches_header_sizing() {
    let Some(dir) = std::env::var_os("MIA_EXL3_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("MIA_EXL3_DIR not set: skipped");
        return;
    };
    let st = open_dsv41_text(&dir).unwrap();
    check_mtp_inventory(&st).unwrap();
    let mut busiest = [0u64; 2];
    for (vi, split) in [MainProjSplit::Replicated, MainProjSplit::Col]
        .into_iter()
        .enumerate()
    {
        for rank in 0..4 {
            let p = plan_mtp_rank(&st, 4, rank, split).unwrap();
            let b = p.bytes;
            eprintln!(
                "{split:?} rank {rank}: routed {:.1} dense {:.1} main_proj {:.1} markov {:.1} raw {:.2} total {:.1} MiB; experts/layer {:?}",
                b.routed as f64 / MIB,
                b.dense_fp8 as f64 / MIB,
                b.main_proj_fp8 as f64 / MIB,
                b.markov as f64 / MIB,
                b.raw as f64 / MIB,
                b.total() as f64 / MIB,
                p.local_experts.iter().map(Vec::len).collect::<Vec<_>>()
            );
            assert!(p.local_experts.iter().all(|l| l.len() == 32));
            close(b.dense_fp8, 136.1, 0.06, "dense");
            close(b.markov, 78.9, 0.06, "markov");
            close(b.raw, 9.48, 0.02, "raw");
            close(
                b.main_proj_fp8,
                if split == MainProjSplit::Col {
                    18.8
                } else {
                    75.3
                },
                0.06,
                "main_proj",
            );
            busiest[vi] = busiest[vi].max(b.total());
        }
    }
    // spec_vram.py busiest totals minus its 5.3 MiB of buffers: 918.1 - 5.3, 861.6 - 5.3.
    close(busiest[0], 912.8, 0.15, "busiest replicated");
    close(busiest[1], 856.3, 0.15, "busiest col");
}
