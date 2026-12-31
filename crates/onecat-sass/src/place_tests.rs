// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::ctrl::MARK_EXEMPT;

const fn i(lo: u64, hi: u64) -> Inst {
    Inst { lo, hi }
}
// Real sm_70 words from ptxas 12.8.93 output.
const BAR: Inst = i(0x7b1d, 0x000f_ea00_0000_0000);
const BAR_DEFER: Inst = i(0x7b1d, 0x000f_e200_0001_0000);
const IADD3: Inst = i(0x0000_0001_0203_7810, 0x000f_e200_07ff_e1ff);
const ISETP_REUSE: Inst = i(0xffff_ffff_0400_780c, 0x040f_e200_03f0_4270);
const SEL: Inst = i(0x0000_00ff_0303_7207, 0x000f_e400_0400_0000);
const S2R: Inst = i(0x7919, 0x000e_2400_0000_2500);
const MUFU: Inst = i(0x7308, 0x000e_2200_0000_1000);
const NOP: Inst = i(0x7918, 0x000f_e200_0000_0000);
const EXIT: Inst = i(0x794d, 0x000f_ea00_0380_0000);
const LDG_CONST: Inst = i(0x7381, 0x0006_a400_001e_6900);
const LDG_WEAK: Inst = i(0x7381, 0x0006_a200_001e_e900);
const LDG_STRONG: Inst = i(0x7381, 0x0006_a200_001f_6900);
const LDS: Inst = i(0x7984, 0x000e_2400_0000_1a00);
const STS: Inst = i(0x7388, 0x0003_e400_0000_0800);
const MEMBAR: Inst = i(0x7992, 0x000f_ea00_0000_a000);

/// `BRA` at `at` to `to`; `guard` 7 = PT, 8 = !P0.
fn bra(at: i64, to: i64, guard: u64) -> Inst {
    let off = (to - at - 1) * 16;
    i(
        (off as u64 & 0xffff_ffff) << 32 | guard << 12 | 0x947,
        0x000f_ea00_0380_0000 | (off >> 32) as u64 & 0x3ffff,
    )
}

fn marked(code: &[Inst]) -> Vec<usize> {
    let is = |c: &Inst| c.opcode() >= 0x100 && c.mark_field() == MARK_EXEMPT;
    (0..code.len()).filter(|&k| is(&code[k])).collect()
}

fn run(code: &[Inst], which: Barriers) -> (Vec<usize>, Placement) {
    let mut c = code.to_vec();
    let p = place_exempt(&mut c, which);
    for (a, b) in code.iter().zip(&c) {
        assert_eq!(a.lo, b.lo);
        assert_eq!((a.hi ^ b.hi) & !crate::ctrl::PATCHABLE_HI, 0);
        if a.opcode() < 0x100 {
            assert_eq!(a, b, "arithmetic must keep its reuse flags");
        }
    }
    (marked(&c), p)
}

#[test]
fn marks_safe_ops_and_stops_at_shared_memory() {
    let code = [
        S2R,
        BAR_DEFER,
        IADD3,
        S2R,
        ISETP_REUSE,
        SEL,
        MUFU,
        LDG_CONST,
        NOP,
        LDS,
        MUFU,
    ];
    let (m, p) = run(&code, Barriers::Deferred);
    assert_eq!(m, [3, 6, 7, 8]);
    assert_eq!((p.barriers, p.barriers_total, p.total()), (1, 1, 4));
}

#[test]
fn every_conflicting_or_sync_op_stops_the_walk() {
    for stop in [LDG_WEAK, LDG_STRONG, LDS, STS, MEMBAR, BAR, BAR_DEFER] {
        let (m, _) = run(&[BAR_DEFER, IADD3, stop, MUFU], Barriers::Deferred);
        let expect: &[usize] = if stop == BAR_DEFER { &[3] } else { &[] };
        assert_eq!(m, expect, "{stop:x?}");
    }
}

#[test]
fn plain_barriers_count_only_when_asked() {
    let code = [NOP, BAR, MUFU, STS];
    let (m, p) = run(&code, Barriers::Deferred);
    assert_eq!((m.len(), p.barriers, p.barriers_total), (0, 0, 1));
    assert_eq!(run(&code, Barriers::All).0, [2]);
}

#[test]
fn branches_follow_both_targets_and_set_yield() {
    // 0 BAR, 1 @!P0 BRA 4, 2 MUFU, 3 STS, 4 S2R, 5 BRA 1 (loop), 6 MUFU (dead)
    let mut code = [BAR_DEFER, bra(1, 4, 8), MUFU, STS, S2R, bra(5, 1, 7), MUFU];
    assert_eq!(run(&code, Barriers::Deferred).0, [1, 2, 4, 5]);
    place_exempt(&mut code, Barriers::Deferred);
    assert!(code[1].yields() && code[5].yields() && !code[2].yields());
    // Second pass finds nothing new: the patch is idempotent.
    assert_eq!(place_exempt(&mut code, Barriers::Deferred).total(), 0);
}

#[test]
fn decodes_real_branch_offsets() {
    // 0x36d0: @P2 BRA 0x3770 (cuBLASLt); 0x95c0: @!P0 BRA 0x39e0 (paged_attn_prefill_d256).
    let fwd = i(0x0000_0090_0000_2947, 0x140f_ca00_0380_0000);
    assert_eq!(branch_target(fwd, 0x36d, 0x4000), Some(0x377));
    let back = i(0xffff_a410_0000_8947, 0x017f_ea00_0383_ffff);
    assert_eq!(branch_target(back, 0x95c, 0x4000), Some(0x39e));
    assert_eq!(branch_target(fwd, 0x36d, 0x370), None);
}

#[test]
fn an_unconditional_exit_ends_the_path() {
    let guarded = i(0x094d, EXIT.hi);
    assert_eq!(
        run(&[BAR_DEFER, guarded, S2R, EXIT, MUFU], Barriers::Deferred).0,
        [1, 2, 3]
    );
}
