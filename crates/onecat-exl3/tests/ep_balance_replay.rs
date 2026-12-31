// SPDX-License-Identifier: Apache-2.0
// Held-out replay of REAL router logs through `dsv41_ep_place --objective barrier` (#90), CPU
// only. Skipped unless both are set:
//   EP_REPLAY_EXL3_DIR   the EXL3 checkpoint the logs come from
//   EP_REPLAY_LOG_DIRS   ONECAT_DSV41_ROUTE_LOG_DIR directories, separated by ':'
//   EP_REPLAY_SAME_TEXT  optional --same-text value for these logs
// For 2, 3, 4 and 8 ranks: a map is written, every expert has one owner, every rank holds its LPT
// bytes. The predicted wait must drop by 10 % at every row count under both cost models (the
// floor of this test, not the 20 % goal of #90; the report has the figures).

use std::path::PathBuf;
use std::process::Command;

use anyhow::{Context, Result, ensure};
use onecat_exl3::exl3::collect_linears;
use onecat_exl3::placement::{PlacementMap, Sources, check_map, placement_bytes};

#[test]
fn real_logs_replay_at_every_rank_count() -> Result<()> {
    let (Some(dir), Ok(logs)) = (
        std::env::var_os("EP_REPLAY_EXL3_DIR").map(PathBuf::from),
        std::env::var("EP_REPLAY_LOG_DIRS"),
    ) else {
        eprintln!("EP_REPLAY_EXL3_DIR / EP_REPLAY_LOG_DIRS not set: skipped");
        return Ok(());
    };
    let st = onecat_exl3::dsv41::open_dsv41_text(&dir)?;
    let lins = collect_linears(&st)?;
    let src = Sources {
        main_st: &st,
        main_lins: &lins,
        packs: &[],
    };
    let out = std::env::temp_dir().join(format!("ep-balance-replay-{}", std::process::id()));
    std::fs::create_dir_all(&out)?;
    let run = |tp: usize, min_cut: &str, map: &PathBuf| -> Result<std::process::Output> {
        let mut c = Command::new(env!("CARGO_BIN_EXE_dsv41_ep_place"));
        c.arg("--exl3-dir").arg(&dir).arg("--out").arg(map);
        c.args(["--objective", "barrier", "--restarts", "12"]);
        c.args(["--threads", "16", "--min-cut-pct", min_cut]);
        c.args(["--tp", &tp.to_string()]);
        for l in logs.split(':') {
            c.args(["--log-dir", l]);
        }
        if let Ok(s) = std::env::var("EP_REPLAY_SAME_TEXT") {
            c.args(["--same-text", &s]);
        }
        c.output().context("dsv41_ep_place")
    };
    for tp in [2usize, 3, 4, 8] {
        let path = out.join(format!("tp{tp}.map"));
        let o = run(tp, "10", &path)?;
        println!("{}", String::from_utf8_lossy(&o.stdout));
        ensure!(
            o.status.success(),
            "tp {tp}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        let map = PlacementMap::parse(&std::fs::read_to_string(&path)?)?;
        check_map(&map, tp, 384, 40)?;
        let pb = placement_bytes(&src, &map, 0..40)?;
        ensure!(pb.map == pb.lpt, "tp {tp}: {:?} != {:?}", pb.map, pb.lpt);
        ensure!(pb.moved > 0, "tp {tp}: nothing moved");
        pb.check_budget(None)?;
    }
    // The gate refuses a map that does not reach the asked cut.
    let path = out.join("refused.map");
    ensure!(!run(4, "90", &path)?.status.success() && !path.exists());
    std::fs::remove_dir_all(&out)?;
    Ok(())
}
