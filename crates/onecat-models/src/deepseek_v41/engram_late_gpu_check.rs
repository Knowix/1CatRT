// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-late — one-GPU check of the late-row wait + copy kernel inside a CUDA graph.
//
// Opt-in (does nothing otherwise): `ONECAT_ENGRAM_LATE_GPU=<device>`. On one device, with the
// host-mapped ring of the engine (`LateRing::new(.., mapped = true)`):
//   1. the kernel is captured into a graph (the stream reports capturing only inside the capture);
//   2. 64 steps of 1..8 tokens: arm, launch the graph, THEN fill + publish the slot from another
//      thread after 0..2 ms; the device rows must equal the bytes a plain H2D copy of the same
//      host rows gives, with no error; slots are reused 8 times;
//   3. a replay without a fresh arm record leaves the rows alone and reports 4;
//   4. a published fetch error reports 1 and copies nothing; seq 0 is a silent no-op;
//   5. a wait over the timeout (50 ms here) reports 2.
// Prints one TSV summary line per phase.

use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use onecat_ops::engram_late::{LATE_ARM_WORDS, engram_late_wait_copy, stream_is_capturing};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, GraphCache, PinnedBuf, Session};

use super::*;

const ROW_BYTES: usize = 176; // Q5_K Engram row

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn engram_late_wait_copy_in_a_graph() -> Result<()> {
    let Some(dev) = std::env::var("ONECAT_ENGRAM_LATE_GPU")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    else {
        eprintln!("skip: ONECAT_ENGRAM_LATE_GPU not set");
        return Ok(());
    };
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let ring = Arc::new(new_late_ring(ROW_BYTES, 1, true)?);
    let max_bytes = 8 * DSV41_ENGRAM_HEADS * ROW_BYTES;
    let dst = sess.alloc_zeroed(LATE_MAX_TOKENS * DSV41_ENGRAM_HEADS * ROW_BYTES, stream)?;
    let refb = sess.alloc_zeroed(max_bytes, stream)?;
    let arm_dev = sess.alloc_zeroed(LATE_ARM_WORDS * 8, stream)?;
    let mut arm_host = PinnedBuf::<i64>::filled(LATE_ARM_WORDS, 0)?;
    let timeout_ns = LATE_TIMEOUT.as_nanos() as i64;
    let args = ring.wait_args(0, DeviceMutPtr::from_buf(&arm_dev), timeout_ns);
    let set_arm = |arm_host: &mut PinnedBuf<i64>, rec: [i64; LATE_ARM_WORDS]| -> Result<()> {
        arm_host.as_mut_slice().copy_from_slice(&rec);
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&arm_dev),
            arm_host.as_slice(),
            stream,
        )
    };
    let read = |buf: &onecat_ops::DeviceBuffer, n: usize| -> Result<Vec<u8>> {
        let mut out = vec![0u8; n];
        buf.copy_to_host_slice(&mut out, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(out)
    };

    // 1. capture
    ensure!(
        !stream_is_capturing(stream)?,
        "capturing before begin_capture"
    );
    let graphs = GraphCache::new(&sess)?;
    graphs.begin_capture(stream)?;
    let inside = stream_is_capturing(stream);
    engram_late_wait_copy(&args, DeviceMutPtr::from_buf(&dst), stream)?;
    graphs.end_capture(1, stream)?;
    ensure!(inside?, "stream not capturing inside the capture");
    ensure!(!stream_is_capturing(stream)?, "capturing after end_capture");
    println!("phase\tcapture\tok");

    // 2. launch first, publish later
    let mut rng = Rng(0x5DEE_CE66_D1CE_4E5B);
    let (mut worst_us, mut sum_us) = (0f64, 0f64);
    let steps = 64u64;
    for seq in 1..=steps {
        let tokens = 1 + (rng.next() % 8) as usize;
        let bytes = tokens * DSV41_ENGRAM_HEADS * ROW_BYTES;
        let rows: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
        let delay = Duration::from_micros(rng.next() % 2000);
        let arm = ring
            .assign(seq, bytes)
            .ok_or_else(|| anyhow::anyhow!("no slot"))?;
        set_arm(&mut arm_host, arm.record())?;
        graphs.launch(1, stream)?;
        let (ring2, rows2) = (Arc::clone(&ring), rows.clone());
        let t_pub = std::thread::spawn(move || {
            std::thread::sleep(delay);
            ring2.fill(arm, |d| {
                d.copy_from_slice(&rows2);
                Ok(())
            })?;
            Ok::<Instant, anyhow::Error>(Instant::now())
        });
        refb.copy_from_host_slice(&rows, stream)?;
        ops_mem::stream_sync(stream)?;
        let done = Instant::now();
        let published = t_pub
            .join()
            .map_err(|_| anyhow::anyhow!("publisher panicked"))??;
        let lag = done.saturating_duration_since(published).as_secs_f64() * 1e6;
        worst_us = worst_us.max(lag);
        sum_us += lag;
        ensure!(ring.take_err(0) == 0, "step {seq}: kernel error");
        let (got, want) = (read(&dst, bytes)?, read(&refb, bytes)?);
        ensure!(
            got == want && got == rows,
            "step {seq}: rows differ ({tokens} tokens)"
        );
    }
    println!(
        "phase\tlate_publish\tsteps={steps}\tbit_identical=yes\tpublish_to_sync_us_mean={:.1}\tworst={:.1}",
        sum_us / steps as f64,
        worst_us
    );

    // 3. replay without a fresh arm record
    let before = read(&dst, max_bytes)?;
    graphs.launch(1, stream)?;
    ops_mem::stream_sync(stream)?;
    ensure!(ring.take_err(0) == 4, "unarmed replay not reported");
    ensure!(
        read(&dst, max_bytes)? == before,
        "unarmed replay changed the rows"
    );
    println!("phase\tunarmed_replay\terr=4\trows_unchanged");

    // 4. fetch error, then seq 0
    let arm = ring
        .assign(steps + 1, 4224)
        .ok_or_else(|| anyhow::anyhow!("no slot"))?;
    set_arm(&mut arm_host, arm.record())?;
    ensure!(ring.fill(arm, |_| anyhow::bail!("synthetic EIO")).is_err());
    graphs.launch(1, stream)?;
    ops_mem::stream_sync(stream)?;
    ensure!(ring.take_err(0) == 1, "fetch error not reported");
    ensure!(read(&dst, max_bytes)? == before, "fetch error copied rows");
    set_arm(&mut arm_host, [0; LATE_ARM_WORDS])?;
    graphs.launch(1, stream)?;
    ops_mem::stream_sync(stream)?;
    ensure!(ring.take_err(0) == 0, "seq 0 reported an error");
    ensure!(read(&dst, max_bytes)? == before, "seq 0 copied rows");
    println!("phase\tfetch_error\terr=1\tseq0_noop");

    // 5. timeout (eager launch with a 50 ms limit; never published)
    let arm = ring
        .assign(steps + 2, 4224)
        .ok_or_else(|| anyhow::anyhow!("no slot"))?;
    set_arm(&mut arm_host, arm.record())?;
    let mut short = args;
    short.timeout_ns = 50_000_000;
    let t0 = Instant::now();
    engram_late_wait_copy(&short, DeviceMutPtr::from_buf(&dst), stream)?;
    ops_mem::stream_sync(stream)?;
    let waited = t0.elapsed();
    ensure!(ring.take_err(0) == 2, "timeout not reported");
    ensure!(
        waited >= Duration::from_millis(45),
        "timed out early: {waited:?}"
    );
    println!(
        "phase\ttimeout\terr=2\twaited_ms={:.1}",
        waited.as_secs_f64() * 1e3
    );
    Ok(())
}
