// SPDX-License-Identifier: Apache-2.0
// CPU tests of the packed-KV start-up rules (issue #89): sizes, refusals, snapshot slots. No GPU.

use super::super::win_rings::{kv_bytes_per_phys_block, kv_floor_bytes, usable_kv_blocks_for};
use super::*;

const fn fmt(latent_fp4: bool, key_fp4: bool) -> Dsv41KvFormat {
    Dsv41KvFormat {
        latent_fp4,
        key_fp4,
    }
}

const INT8: Dsv41KvFormat = Dsv41KvFormat::INT8;
/// Compressed caches of the 40-layer model: 2.5 rows per token.
const RATIOS: [i32; 4] = [2, 2, 2, 1];
const BLOCK: usize = 16;
const CTX_786K: usize = 786_432;

/// The pool `init.rs` builds out of `avail` bytes.
fn pool(f: Dsv41KvFormat, avail: u64, dcp: usize, ctx: usize) -> PoolCapacity {
    let bpb = kv_bytes_per_phys_block(&RATIOS, BLOCK, f);
    PoolCapacity::new(bpb, BLOCK, dcp, usable_kv_blocks_for(avail, bpb, dcp), ctx)
}

fn floor(f: Dsv41KvFormat, dcp: usize, ctx: usize) -> u64 {
    kv_floor_bytes(ctx, BLOCK, dcp, kv_bytes_per_phys_block(&RATIOS, BLOCK, f))
}

#[test]
fn bytes_per_token_and_card() {
    let at = |f, dcp| pool(f, 1 << 30, dcp, CTX_786K).bytes_per_token;
    assert_eq!(at(INT8, 1), 1_700.0);
    assert_eq!(at(fmt(true, false), 1), 1_060.0);
    assert_eq!(at(fmt(true, true), 1), 890.0);
    assert_eq!(at(INT8, 4), 425.0);
    assert_eq!(at(fmt(true, false), 4), 265.0);
}

/// Several slots at 786K: the start depends on the pool bytes alone, for any slot count and any DCP width.
#[test]
fn a_pool_of_one_full_context_starts_and_one_block_less_is_refused() {
    for f in [fmt(true, false), fmt(false, true), fmt(true, true)] {
        for dcp in [1usize, 2, 4, 8] {
            let need = floor(f, dcp, CTX_786K);
            let bpb = kv_bytes_per_phys_block(&RATIOS, BLOCK, f) as u64;
            for slots in [1usize, 2, 4, 7, 16] {
                let ok = pool(f, need, dcp, CTX_786K);
                assert!(ok.tokens >= CTX_786K && ok.full_chats == 1);
                check_pool(0, f, ok, CTX_786K, slots).unwrap();

                let short = pool(f, need - bpb, dcp, CTX_786K);
                assert!(short.tokens < CTX_786K && short.full_chats == 0);
                let err = check_pool(0, f, short, CTX_786K, slots)
                    .unwrap_err()
                    .to_string();
                assert!(
                    err.contains("less than one chat of --max-context 786432"),
                    "{err}"
                );
                assert!(err.contains(&format!("{slots} chat slots")), "{err}");
            }
        }
    }
}

/// The same bytes hold 1.6 times the tokens with packed latents and 1.9 times with packed index keys too.
#[test]
fn freed_bytes_become_pool_tokens() {
    let avail = 1_300u64 << 20;
    let t = |f| pool(f, avail, 1, CTX_786K);
    assert_eq!(t(INT8).full_chats, 1);
    let (a, b, c) = (t(INT8), t(fmt(true, false)), t(fmt(true, true)));
    let ratio = |x: PoolCapacity| x.tokens as f64 / a.tokens as f64;
    assert!((ratio(b) - 680.0 / 424.0).abs() < 1e-3, "{}", ratio(b));
    assert!((ratio(c) - 680.0 / 356.0).abs() < 1e-3, "{}", ratio(c));
}

/// With the switches off nothing is refused here that started before.
#[test]
fn int8_never_refuses() {
    let short = pool(INT8, 1 << 20, 4, CTX_786K);
    assert_eq!(short.full_chats, 0);
    check_pool(0, INT8, short, CTX_786K, 4).unwrap();
}

#[test]
fn a_tp_split_without_a_kernel_is_refused_at_load() {
    for f in [fmt(true, false), fmt(false, true), fmt(true, true)] {
        assert!(check_query_heads(f, 16).is_ok());
        for heads in [8, 32, 64] {
            let e = check_query_heads(f, heads).unwrap_err().to_string();
            assert!(e.contains(&format!("{heads} query heads per card")), "{e}");
        }
    }
    assert!(check_query_heads(INT8, 32).is_ok());
}

#[test]
fn the_index_format_needs_all_32_heads() {
    for h in [8usize, 16, 64] {
        assert!(check_index_heads(fmt(false, true), Some(h)).is_err(), "{h}");
        assert!(check_index_heads(fmt(true, false), Some(h)).is_ok());
        assert!(check_index_heads(INT8, Some(h)).is_ok());
    }
    assert!(check_index_heads(fmt(true, true), Some(32)).is_ok());
    // A pipeline stage without an indexer scores nothing.
    assert!(check_index_heads(fmt(true, true), None).is_ok());
}

#[test]
fn packed_parts_are_not_rounded_twice() {
    for v in ["0", "1", "2", "3", "4", "5"] {
        let e = KvEmul::parse(Some(v)).unwrap();
        assert_eq!(effective_emul(e, INT8), e);
        let l = effective_emul(e, fmt(true, false));
        assert_eq!(
            (l.latent, l.key, l.ring, l.query),
            (false, e.key, e.ring, e.query)
        );
        let b = effective_emul(e, fmt(true, true));
        assert_eq!(
            (b.latent, b.key, b.ring, b.query),
            (false, false, e.ring, e.query)
        );
    }
}

#[test]
fn snapshot_slots_do_not_take_the_freed_bytes() {
    // A resolver that turns every 6 MiB left over the floor into a slot.
    let free = 3_000u64 << 20;
    let resolve = |fl: u64| (free.saturating_sub(fl) / (6 << 20)) as usize;
    let fl = |ctx: usize| move |f: Dsv41KvFormat| floor(f, 1, ctx);
    let int8 = prefix_slots(INT8, fl(CTX_786K), resolve);
    assert!(int8 > 0);
    assert_eq!(prefix_slots(fmt(true, true), fl(CTX_786K), resolve), int8);
    // INT8 cannot keep this context at all: the packed run still gets what its own context leaves.
    let big = 2 * 1_048_576;
    assert_eq!(prefix_slots(INT8, fl(big), resolve), 0);
    let packed = prefix_slots(fmt(true, true), fl(big), resolve);
    assert!(packed > 0);
    assert_eq!(packed, resolve(floor(fmt(true, true), 1, big)));
}
