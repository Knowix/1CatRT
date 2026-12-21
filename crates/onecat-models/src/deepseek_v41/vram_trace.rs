// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DeepSeek-V4.1 rank init VRAM trace (optb/integ, GATE 2 follow-up).
//
// `ONECAT_DSV41_VRAM_TRACE=1` logs one line per init stage and rank: `cudaMemGetInfo` free/used,
// the change since the previous mark, and the bytes held by live `DeviceBuffer`s on the device
// (`live_device_buffer_bytes`, requested sizes, all ranks of a device). `other` = used - live:
// CUDA context, cuBLAS/cuBLASLt handles and workspaces, allocation rounding and anything not
// allocated through `DeviceBuffer`. Off by default; a mark is one `cudaMemGetInfo` call.

use onecat_ops::{
    Session, device_query, live_device_buffer_bytes, peak_device_buffer_bytes,
    reset_peak_device_buffer_bytes,
};
use tracing::info;

const MIB: f64 = 1024.0 * 1024.0;

pub(super) struct VramTrace {
    on: bool,
    rank: usize,
    device_id: i32,
    prev_used: u64,
    prev_live: u64,
}

impl VramTrace {
    pub(super) fn new(sess: &Session, rank: usize) -> Self {
        let on = trace_on();
        let mut t = Self {
            on,
            rank,
            device_id: sess.device_id(),
            prev_used: 0,
            prev_live: 0,
        };
        t.mark("init_start (arena + CUDA context + comm)");
        t
    }

    pub(super) fn mark(&mut self, stage: &str) {
        if !self.on {
            return;
        }
        let Ok(info) = device_query(self.device_id) else {
            return;
        };
        let used = info.total_vram_bytes.saturating_sub(info.free_vram_bytes);
        let live = live_device_buffer_bytes(self.device_id);
        info!(
            target: "dsv41_vram",
            rank = self.rank,
            device = self.device_id,
            stage,
            free_mib = format!("{:.1}", info.free_vram_bytes as f64 / MIB),
            used_mib = format!("{:.1}", used as f64 / MIB),
            d_used_mib = format!("{:+.1}", (used as f64 - self.prev_used as f64) / MIB),
            live_buffers_mib = format!("{:.1}", live as f64 / MIB),
            d_live_mib = format!("{:+.1}", (live as f64 - self.prev_live as f64) / MIB),
            other_mib = format!("{:.1}", (used as f64 - live as f64) / MIB),
            "DSV41 VRAM"
        );
        self.prev_used = used;
        self.prev_live = live;
    }
}

/// `ONECAT_DSV41_VRAM_TRACE_SPARSE=1` (perf, default off): with the trace on, steady decode steps skip
/// the sample. A sample (`device_query`: cudaGetDeviceProperties + cudaMemGetInfo) costs ~2 ms on the
/// rank thread between the token read-back and the next graph launch (MEASURED, ECN nsys 2026-12-20).
/// Skipped: a step whose token count is the previous step's and at most `SPARSE_MAX_TOKENS` (graph
/// replays allocate nothing). Still sampled: steps 1-2, every 256th, every change of token count,
/// every step next to a larger (prefill) one, and the end of the run. Host only; GPU work unchanged.
const SPARSE_MAX_TOKENS: i32 = 32;

fn sparse_on() -> bool {
    std::env::var("ONECAT_DSV41_VRAM_TRACE_SPARSE").is_ok_and(|v| matches!(v.trim(), "1" | "on"))
}

/// Sparse mode: whether this step may skip its sample.
fn sparse_skip(steps: u64, prev_tokens: i32, num_tokens: i32) -> bool {
    steps > 2
        && !steps.is_multiple_of(256)
        && prev_tokens == num_tokens
        && num_tokens <= SPARSE_MAX_TOKENS
}

fn trace_on() -> bool {
    std::env::var("ONECAT_DSV41_VRAM_TRACE").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

/// Run-time half of the trace (auditor CHECKPOINT-3 C.1/C.3): the lowest `cudaMemGetInfo` free value
/// seen after load. Sampled host-side at every `prepare_step` (so step N's lazy allocations show up
/// at step N+1) and once more when the rank is dropped (end of the run, before any buffer is freed:
/// this is the struct's first field). Logs step 1 ("after load"), step 2 (after the first step,
/// i.e. the first prefill chunk), every new low by more than 1 MiB, every 256th step and the end.
/// `peak_buffers_mib` is the most our own buffers held at any moment since step 1, also inside a step.
pub(super) struct VramRuntime {
    on: bool,
    sparse: bool,
    rank: usize,
    device_id: i32,
    steps: u64,
    last_tokens: i32,
    min_free: u64,
}

impl VramRuntime {
    pub(super) fn new(sess: &Session, rank: usize) -> Self {
        Self {
            on: trace_on(),
            sparse: sparse_on(),
            rank,
            device_id: sess.device_id(),
            steps: 0,
            last_tokens: 0,
            min_free: u64::MAX,
        }
    }

    /// Call at the start of every step, with the token count of the step about to run.
    pub(super) fn before_step(&mut self, num_tokens: i32) {
        if !self.on {
            return;
        }
        self.steps += 1;
        if self.steps == 1 {
            reset_peak_device_buffer_bytes(self.device_id);
        }
        let prev_tokens = self.last_tokens;
        self.last_tokens = num_tokens;
        if self.sparse && sparse_skip(self.steps, prev_tokens, num_tokens) {
            return;
        }
        let why = match self.steps {
            1 => "after load (before step 1)",
            2 => "after step 1 (first prefill chunk)",
            n if n.is_multiple_of(256) => "periodic",
            _ => "new low",
        };
        self.sample(
            why,
            prev_tokens,
            self.steps <= 2 || self.steps.is_multiple_of(256),
        );
    }

    fn sample(&mut self, why: &str, prev_tokens: i32, force: bool) {
        let Ok(info) = device_query(self.device_id) else {
            return;
        };
        let free = info.free_vram_bytes;
        let new_low = self.min_free == u64::MAX || free + (1 << 20) < self.min_free;
        self.min_free = self.min_free.min(free);
        if !(force || new_low) {
            return;
        }
        info!(
            target: "dsv41_vram",
            rank = self.rank,
            device = self.device_id,
            stage = why,
            step = self.steps,
            prev_step_tokens = prev_tokens,
            free_mib = format!("{:.1}", free as f64 / MIB),
            min_free_mib = format!("{:.1}", self.min_free as f64 / MIB),
            used_mib = format!(
                "{:.1}",
                info.total_vram_bytes.saturating_sub(free) as f64 / MIB
            ),
            live_buffers_mib = format!("{:.1}", live_device_buffer_bytes(self.device_id) as f64 / MIB),
            peak_buffers_mib = format!("{:.1}", peak_device_buffer_bytes(self.device_id) as f64 / MIB),
            "DSV41 VRAM runtime"
        );
    }
}

impl Drop for VramRuntime {
    fn drop(&mut self) {
        if self.on {
            let t = self.last_tokens;
            self.sample("end of run (rank dropped)", t, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::sparse_skip;

    #[test]
    fn sparse_skips_only_steady_decode_steps() {
        assert!(
            !sparse_skip(1, 0, 1) && !sparse_skip(2, 512, 1),
            "first two steps"
        );
        assert!(
            !sparse_skip(256, 3, 3) && !sparse_skip(512, 1, 1),
            "periodic"
        );
        assert!(
            !sparse_skip(10, 2, 3) && !sparse_skip(10, 3, 2),
            "token count changed"
        );
        assert!(
            !sparse_skip(10, 512, 1) && !sparse_skip(10, 64, 64),
            "prefill next to it"
        );
        assert!(sparse_skip(10, 1, 1) && sparse_skip(300, 3, 3) && sparse_skip(11, 32, 32));
    }
}
