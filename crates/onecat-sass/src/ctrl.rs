// SPDX-License-Identifier: Apache-2.0
//! 128-bit Volta SASS instruction word and its 23-bit control code (bits 127:105).
//!
//! Bit layout checked against the hand-placed marks in the sm_70 cubins of cuBLAS / cuBLASLt 12.8:
//!
//! | bits    | field                                                                    |
//! | ------- | ------------------------------------------------------------------------ |
//! | 108:105 | stall count                                                              |
//! | 109     | yield, **active low**: 1 = keep issuing this warp, 0 = yield             |
//! | 115:110 | write and read scoreboard index (7 = none)                               |
//! | 121:116 | wait mask                                                                |
//! | 124:122 | operand-reuse flags (arithmetic with bit 109 = 1), else a scheduling mark |
//!
//! "Set the yield bit" in arXiv:2611.24437 therefore means *clearing* raw bit 109 on sm_70. All 12,788
//! exempt branches in the two libraries have it clear, and every other exempt instruction has it set.

/// Bytes per instruction.
pub const INST_BYTES: usize = 16;
/// First control-code bit of the whole word. Bits below it hold the opcode and operands.
pub const CTRL_LSB: u32 = 105;

const YIELD_N: u64 = 1 << (109 - 64);
const MARK_SHIFT: u32 = 122 - 64;
const MARK_MASK: u64 = 0b111 << MARK_SHIFT;
/// The only bits the patcher may change: the mark field and the yield bit, all in the high word.
pub const PATCHABLE_HI: u64 = MARK_MASK | YIELD_N;

/// `exempt` in bits 124:122.
pub const MARK_EXEMPT: u8 = 0b101;

/// One instruction. `lo` is bits 63:0 and `hi` is bits 127:64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inst {
    pub lo: u64,
    pub hi: u64,
}

impl Inst {
    pub fn decode(b: &[u8; INST_BYTES]) -> Self {
        let w = u128::from_le_bytes(*b);
        Self {
            lo: w as u64,
            hi: (w >> 64) as u64,
        }
    }

    pub fn encode(self) -> [u8; INST_BYTES] {
        (u128::from(self.hi) << 64 | u128::from(self.lo)).to_le_bytes()
    }

    /// Opcode without the operand-form bits 11:9.
    pub fn opcode(self) -> u16 {
        (self.lo & 0x1ff) as u16
    }

    /// Raw mark or reuse field, bits 124:122.
    #[cfg(test)]
    pub fn mark_field(self) -> u8 {
        ((self.hi & MARK_MASK) >> MARK_SHIFT) as u8
    }

    /// True when the scheduler may switch warps after this instruction (raw bit 109 is 0).
    #[cfg(test)]
    pub fn yields(self) -> bool {
        self.hi & YIELD_N == 0
    }

    #[cfg(test)]
    pub fn stall(self) -> u8 {
        ((self.hi >> (CTRL_LSB - 64)) & 0xf) as u8
    }

    /// Guard predicate `@P0`..`@!PT` is always-true `PT`.
    pub fn guard_is_true(self) -> bool {
        (self.lo >> 12) & 0xf == 7
    }

    #[must_use]
    pub fn with_exempt(self, set_yield: bool) -> Self {
        let mut hi = self.hi & !MARK_MASK | u64::from(MARK_EXEMPT) << MARK_SHIFT;
        if set_yield {
            hi &= !YIELD_N;
        }
        Self { lo: self.lo, hi }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Words from libcublasLt.so.12.8.5.5, volta_igemm_int8_128x128_ldg4_lower_nt (sm_70).
    const LDG_EXEMPT_HI: u64 = 0x1406_a400_001e_4900;
    const BRA_EXEMPT_HI: u64 = 0x140f_ca00_0380_0000;

    #[test]
    fn decodes_the_marks_nvidia_ships_for_volta() {
        let ldg = Inst {
            lo: 0x4e40_3381,
            hi: LDG_EXEMPT_HI,
        };
        assert_eq!(
            (ldg.mark_field(), ldg.yields(), ldg.stall()),
            (MARK_EXEMPT, false, 2)
        );
        let bra = Inst {
            lo: 0x90_0000_2947,
            hi: BRA_EXEMPT_HI,
        };
        assert_eq!(
            (bra.mark_field(), bra.yields(), bra.stall()),
            (MARK_EXEMPT, true, 5)
        );
    }

    #[test]
    fn encodes_the_same_words_nvidia_ships() {
        // The unmarked branch as nvcc emits it (stall 5, bit 109 set) becomes the cuBLASLt word.
        let bra = Inst {
            lo: 0x947,
            hi: 0x000f_ea00_0380_0000,
        };
        assert_eq!(bra.with_exempt(true).hi, BRA_EXEMPT_HI);
        let ldg = Inst {
            lo: 0x381,
            hi: 0x0006_a400_001e_4900,
        };
        assert_eq!(ldg.with_exempt(false).hi, LDG_EXEMPT_HI);
    }

    #[test]
    fn round_trips_and_only_touches_patchable_bits() {
        let raw: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let i = Inst::decode(&raw);
        assert_eq!(i.encode(), raw);
        for y in [false, true] {
            let p = i.with_exempt(y);
            assert_eq!(p.lo, i.lo);
            assert_eq!((p.hi ^ i.hi) & !PATCHABLE_HI, 0);
            assert_eq!(p.with_exempt(y), p);
        }
        const { assert!(PATCHABLE_HI.trailing_zeros() + 64 >= CTRL_LSB) };
    }
}
