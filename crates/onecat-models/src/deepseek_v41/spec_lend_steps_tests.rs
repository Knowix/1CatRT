// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — the steps of one hand-over (`hand_over_steps`) on a stand-in device that faults the
// way the card would (CP-73 F-m: the first head's CPU tests never ran the sequence; mutants "no sync before the
// remap", "no zeroing at the take-back" and "no weight restore at the lend-back" passed every test).
//
// The stand-in keeps, per movable chunk, its bytes and where it is mapped, the device work queued since the last
// sync, and the KV history of every block. It records a breach for: a map or unmap with device work queued, an
// unmap of a chunk that is not mapped there, a map of a chunk that is still mapped, zeroing or restoring a chunk
// that is not behind the KV or the region, and a block copy that reads a lent block whose chunk is not behind
// the KV.

use std::collections::HashMap;

use anyhow::{Result, bail};

use super::{HandOverDev, Home, LEND_MOVE_BATCH, check_moves, hand_over_steps};
use crate::LoanTo;
use crate::deepseek_v41::spec_lend::LendPlan;

const CHUNK_BYTES: usize = 32;
const DRAFTER: u8 = 0xD7;

struct Dev {
    /// The lent range starts at `lo`; lent block `b` lives in chunk `(b - lo) % chunks`.
    lo: i32,
    bytes: Vec<Vec<u8>>,
    at: Vec<Home>,
    image: Vec<Vec<u8>>,
    /// KV history per block id (the hash it holds).
    kv: HashMap<i32, u64>,
    queued: usize,
    breaches: Vec<String>,
    log: Vec<String>,
    fail_map_at: Option<usize>,
    maps: usize,
}

impl Dev {
    fn new(chunks: usize, at: Home) -> Self {
        let image: Vec<Vec<u8>> = (0..chunks)
            .map(|m| {
                (0..CHUNK_BYTES)
                    .map(|i| DRAFTER ^ (m * 7 + i) as u8)
                    .collect()
            })
            .collect();
        let bytes = match at {
            Home::Region => image.clone(),
            _ => vec![vec![0x5A; CHUNK_BYTES]; chunks],
        };
        Self {
            lo: 100,
            bytes,
            at: vec![at; chunks],
            image,
            kv: HashMap::new(),
            // The last step's kernels may still run when the hand-over starts.
            queued: 1,
            breaches: Vec::new(),
            log: Vec::new(),
            fail_map_at: None,
            maps: 0,
        }
    }

    fn chunk_of(&self, b: i32) -> Option<usize> {
        (b >= self.lo).then(|| (b - self.lo) as usize % self.at.len())
    }

    fn remap_ok(&mut self, what: &str) {
        if self.queued > 0 {
            self.breaches
                .push(format!("{what} with {} device jobs queued", self.queued));
        }
    }

    /// What the teardown does: unmap per the caller's `home`.
    fn teardown(&mut self, home: &[Home]) {
        for (m, &h) in home.iter().enumerate() {
            if h != Home::Unmapped {
                self.queued = 0;
                let _ = self.unmap(m, h);
            }
        }
        if self.at.iter().any(|&h| h != Home::Unmapped) {
            self.breaches
                .push(format!("teardown left mappings {:?}", self.at));
        }
    }
}

impl HandOverDev for Dev {
    fn sync(&mut self) -> Result<()> {
        self.queued = 0;
        self.log.push("sync".into());
        Ok(())
    }

    fn unmap(&mut self, m: usize, from: Home) -> Result<()> {
        self.remap_ok("unmap");
        if self.at[m] != from {
            self.breaches.push(format!(
                "unmap of chunk {m} from {from:?}, it is at {:?}",
                self.at[m]
            ));
            bail!("stand-in: unmap of an unmapped range");
        }
        if from == Home::Kv {
            // The KV history in this chunk is gone from the KV's view.
            let lo = self.lo;
            let n = self.at.len();
            self.kv.retain(|&b, _| b < lo || (b - lo) as usize % n != m);
        }
        self.at[m] = Home::Unmapped;
        self.log.push(format!("unmap {m} {from:?}"));
        Ok(())
    }

    fn map(&mut self, m: usize, to: Home) -> Result<()> {
        self.remap_ok("map");
        if self.fail_map_at == Some(self.maps) {
            self.maps += 1;
            bail!("stand-in: cuMemMap failed");
        }
        self.maps += 1;
        if self.at[m] != Home::Unmapped {
            self.breaches.push(format!(
                "map of chunk {m} that is mapped at {:?}",
                self.at[m]
            ));
            bail!("stand-in: chunk mapped twice");
        }
        self.at[m] = to;
        self.log.push(format!("map {m} {to:?}"));
        Ok(())
    }

    fn zero_kv_tail(&mut self) -> Result<()> {
        for m in 0..self.at.len() {
            if self.at[m] != Home::Kv {
                self.breaches
                    .push(format!("zeroing chunk {m} at {:?}", self.at[m]));
                continue;
            }
            self.bytes[m].fill(0);
        }
        self.queued += 1;
        self.log.push("zero".into());
        Ok(())
    }

    fn restore_drafter(&mut self) -> Result<()> {
        for m in 0..self.at.len() {
            if self.at[m] != Home::Region {
                self.breaches
                    .push(format!("restoring chunk {m} at {:?}", self.at[m]));
                continue;
            }
            self.bytes[m] = self.image[m].clone();
        }
        self.queued += 1;
        self.log.push("restore".into());
        Ok(())
    }

    fn copy_blocks(&mut self, moves: &[(i32, i32)]) -> Result<()> {
        for &(s, d) in moves {
            if let Some(m) = self.chunk_of(s)
                && self.at[m] != Home::Kv
            {
                self.breaches.push(format!(
                    "copy reads lent block {s} of chunk {m} at {:?}",
                    self.at[m]
                ));
                continue;
            }
            match self.kv.get(&s).copied() {
                Some(h) => {
                    self.kv.insert(d, h);
                }
                None => self
                    .breaches
                    .push(format!("copy of block {s} that holds no history")),
            }
        }
        self.queued += 1;
        self.log.push(format!("copy {}", moves.len()));
        Ok(())
    }
}

fn run(dev: &mut Dev, home: &mut [Home], to: LoanTo, moves: &[(i32, i32)]) -> Result<()> {
    hand_over_steps(dev, home, to, moves)
}

#[test]
fn take_back_waits_for_the_device_then_zeroes_the_kv_tail() {
    let mut dev = Dev::new(6, Home::Region);
    let mut home = vec![Home::Region; 6];
    run(&mut dev, &mut home, LoanTo::Pool, &[]).unwrap();
    assert!(dev.breaches.is_empty(), "{:?}", dev.breaches);
    assert_eq!(
        dev.log.first().map(String::as_str),
        Some("sync"),
        "sync before any remap"
    );
    assert!(
        dev.bytes.iter().all(|c| c.iter().all(|&b| b == 0)),
        "every KV tail byte is zero"
    );
    assert_eq!(home, vec![Home::Kv; 6]);
    assert_eq!(dev.at, home);
    assert_eq!(dev.queued, 0, "ends with a sync");
}

#[test]
fn lend_back_restores_the_drafter_bytes() {
    let mut dev = Dev::new(5, Home::Kv);
    let mut home = vec![Home::Kv; 5];
    run(&mut dev, &mut home, LoanTo::Drafter, &[]).unwrap();
    assert!(dev.breaches.is_empty(), "{:?}", dev.breaches);
    assert_eq!(dev.bytes, dev.image, "the drafter's weights are back");
    assert_eq!(home, vec![Home::Region; 5]);
    assert_eq!(dev.queued, 0);
}

#[test]
fn lend_back_copies_the_moves_before_the_tail_leaves_the_kv() {
    let mut dev = Dev::new(4, Home::Kv);
    let mut home = vec![Home::Kv; 4];
    let lo = dev.lo;
    for b in 0..lo + 8 {
        dev.kv.insert(b, 1000 + b as u64);
    }
    let moves: Vec<(i32, i32)> = (0..8).map(|i| (lo + i, 40 + i)).collect();
    run(&mut dev, &mut home, LoanTo::Drafter, &moves).unwrap();
    assert!(dev.breaches.is_empty(), "{:?}", dev.breaches);
    for &(s, d) in &moves {
        assert_eq!(
            dev.kv.get(&d),
            Some(&(1000 + s as u64)),
            "block {d} holds the history of {s}"
        );
        assert!(!dev.kv.contains_key(&s), "the lent block left the KV");
    }
    let copy = dev.log.iter().position(|x| x.starts_with("copy")).unwrap();
    let first_unmap = dev.log.iter().position(|x| x.starts_with("unmap")).unwrap();
    assert!(
        copy < first_unmap && dev.log[copy + 1] == "sync",
        "{:?}",
        dev.log
    );
}

#[test]
fn a_take_back_never_moves_blocks() {
    let mut dev = Dev::new(2, Home::Region);
    let mut home = vec![Home::Region; 2];
    assert!(run(&mut dev, &mut home, LoanTo::Pool, &[(100, 1)]).is_err());
    assert_eq!(home, vec![Home::Region; 2], "nothing moved");
    assert!(dev.log.is_empty());
}

#[test]
fn chunks_must_all_be_on_the_side_they_leave() {
    let mut dev = Dev::new(3, Home::Region);
    let mut home = vec![Home::Region, Home::Kv, Home::Region];
    assert!(run(&mut dev, &mut home, LoanTo::Pool, &[]).is_err());
    assert!(dev.log.is_empty());
}

/// CP-73 F-h: a failed map leaves `home` exact, and the teardown unmaps exactly what is mapped.
#[test]
fn a_failed_map_leaves_the_places_exact_for_the_teardown() {
    for fail_at in 0..4 {
        for to in [LoanTo::Pool, LoanTo::Drafter] {
            let from = if to == LoanTo::Pool {
                Home::Region
            } else {
                Home::Kv
            };
            let mut dev = Dev::new(4, from);
            dev.fail_map_at = Some(fail_at);
            let mut home = vec![from; 4];
            assert!(run(&mut dev, &mut home, to, &[]).is_err());
            assert_eq!(home, dev.at, "fail at map {fail_at}, to {to:?}");
            dev.teardown(&home);
            assert!(dev.breaches.is_empty(), "{:?}", dev.breaches);
        }
    }
}

#[test]
fn moves_are_checked_against_the_plan() {
    let plan = LendPlan::new(&[1 << 20, 1 << 18], 4096, 2 << 20, 3 << 20).unwrap();
    let lo = plan.lent_lo() as i32;
    let pool = plan.pool_blocks as i32;
    assert!(check_moves(&plan, &[(lo, 0), (pool - 1, lo - 1)]).is_ok());
    assert!(
        check_moves(&plan, &[(lo, lo)]).is_err(),
        "into the lent range"
    );
    assert!(check_moves(&plan, &[(pool, 0)]).is_err(), "the dummy block");
    assert!(check_moves(&plan, &[(-1, 0)]).is_err());
    assert!(
        check_moves(&plan, &[(lo, 0), (lo + 1, 0)]).is_err(),
        "one target twice"
    );
    assert!(
        check_moves(&plan, &[(lo, 0), (lo, 1)]).is_err(),
        "one source twice"
    );
    assert!(
        check_moves(&plan, &[(lo, 3), (3, 4)]).is_err(),
        "a target another move reads"
    );
    const { assert!(LEND_MOVE_BATCH >= 1024) };
}
