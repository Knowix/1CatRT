// SPDX-License-Identifier: Apache-2.0
//! `exempt` placement of arXiv:2611.24437, section V-A, for one sm_70 function body.
//!
//! From every barrier the walk goes forward. Fixed-latency arithmetic is skipped, instructions whose
//! opcode alone rules out a cross-warp conflict are marked, and the first other instruction ends the path.
//! A mark never depends on where an instruction sits, so an imprecise path costs speed, not correctness.

use std::collections::BTreeMap;

use crate::ctrl::Inst;

/// Which barriers start a walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Barriers {
    /// `BAR.SYNC.DEFER_BLOCKING` only: the paper's rule.
    Deferred,
    /// Every `BAR.SYNC`. `ptxas` 12.8 emits the plain form for almost every sm_70 `__syncthreads()`.
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    /// Fixed latency, never blocked by a pending barrier. Bits 124:122 may be reuse flags: never touched.
    Skip,
    Mark,
    /// Table I "Other": released only with the yield bit set too.
    MarkYield,
    Branch,
    /// Leaves the walk unless it is predicated.
    Exit,
    Stop,
}

const OP_LDG: u16 = 0x181;
const OP_BAR: u16 = 0x11d;
const OP_BRA: u16 = 0x147;

/// Mnemonic and action of an sm_70 opcode (bits 8:0). Bit 8 splits the fixed-latency pipelines
/// (ALU, FMA, FP64, MMA) from the rest: in `lib1cat_sm70.so` no opcode with bit 8 set ever carries `.reuse`.
fn classify(i: Inst) -> (&'static str, Action) {
    use Action::{Branch, Exit, Mark, MarkYield, Skip, Stop};
    match i.opcode() {
        0x000..=0x0ff => ("arith", Skip),
        0x100 => ("FLO", Mark),
        0x101 => ("BREV", Mark),
        0x102 => ("FCHK", Mark),
        0x104 | 0x110 => ("F2F", Mark),
        0x105 | 0x111 => ("F2I", Mark),
        0x106 | 0x112 => ("I2F", Mark),
        0x107 | 0x113 => ("FRND", Mark),
        0x108 => ("MUFU", Mark),
        0x109 => ("POPC", Mark),
        0x118 => ("NOP", MarkYield),
        0x119 => ("S2R", Mark),
        0x141 => ("BSYNC", Mark),
        0x142 => ("BREAK", Mark),
        0x145 => ("BSSY", Mark),
        OP_BRA => ("BRA", Branch),
        0x148 => ("WARPSYNC", Mark),
        0x14d => ("EXIT", Exit),
        0x155 => ("BMOV", Mark),
        // Memory order 0 (bits 80:79) is `.CONSTANT`: read-only for the life of the kernel.
        OP_LDG if (i.hi >> 15) & 3 == 0 => ("LDG.CONSTANT", Mark),
        0x182 => ("LDC", Mark),
        0x183 => ("LDL", Mark),
        0x187 => ("STL", Mark),
        0x189 => ("SHFL", Mark),
        // Shared and global memory, atomics, BAR, MEMBAR, DEPBAR, CALL, RET, BRX and anything unknown.
        _ => ("other", Stop),
    }
}

/// `BAR.SYNC` of the wanted form. Bits 79:64 select other BAR operations and must be 0.
fn starts_walk(i: Inst, which: Barriers) -> bool {
    let deferred = (i.hi >> 16) & 1 == 1;
    i.opcode() == OP_BAR && i.hi & 0xffff == 0 && (deferred || which == Barriers::All)
}

/// `BAR.SYNC` without `.DEFER_BLOCKING`.
pub fn is_plain_barrier(i: Inst) -> bool {
    starts_walk(i, Barriers::All) && !starts_walk(i, Barriers::Deferred)
}

/// Index of a relative branch target, or None when it leaves the function body.
fn branch_target(i: Inst, at: usize, len: usize) -> Option<usize> {
    // Signed byte offset from the next instruction in bits 81:34, in units of 4 bytes.
    let raw = (i.hi & 0x3ffff) << 32 | i.lo >> 32;
    let offset = ((raw << 14) as i64 >> 14) & !3;
    let byte = (at as i64 + 1) * 16 + offset;
    let idx = usize::try_from(byte).ok()? / 16;
    (byte % 16 == 0 && idx < len).then_some(idx)
}

/// A plain `BRA` with both predicates true. `.U`, `.DIV` and `.CONV` (bits 33:32) may fall through.
fn always_taken(i: Inst) -> bool {
    i.guard_is_true() && (i.hi >> 23) & 0xf == 7 && (i.lo >> 32) & 3 == 0
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Placement {
    /// Barriers that started a walk.
    pub barriers: usize,
    /// All `BAR.SYNC` instructions, of either form.
    pub barriers_total: usize,
    /// New marks by mnemonic.
    pub marks: BTreeMap<&'static str, usize>,
}

impl Placement {
    pub fn total(&self) -> usize {
        self.marks.values().sum()
    }
}

/// Marks `code` in place.
pub fn place_exempt(code: &mut [Inst], which: Barriers) -> Placement {
    let mut out = Placement::default();
    let mut seen = vec![usize::MAX; code.len()];
    let mut todo = Vec::new();
    for bar in 0..code.len() {
        out.barriers_total += usize::from(starts_walk(code[bar], Barriers::All));
        if !starts_walk(code[bar], which) {
            continue;
        }
        out.barriers += 1;
        todo.push(bar + 1);
        while let Some(at) = todo.pop() {
            if at >= code.len() || seen[at] == bar {
                continue;
            }
            seen[at] = bar;
            let inst = code[at];
            let (name, action) = classify(inst);
            let marked = match action {
                Action::Stop => continue,
                Action::Skip => inst,
                Action::Mark | Action::Exit => inst.with_exempt(false),
                Action::MarkYield | Action::Branch => inst.with_exempt(true),
            };
            if marked != inst {
                code[at] = marked;
                *out.marks.entry(name).or_default() += 1;
            }
            let falls_through = match action {
                Action::Branch => {
                    todo.extend(branch_target(inst, at, seen.len()));
                    !always_taken(inst)
                }
                Action::Exit => !inst.guard_is_true(),
                _ => true,
            };
            if falls_through {
                todo.push(at + 1);
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "place_tests.rs"]
mod tests;
