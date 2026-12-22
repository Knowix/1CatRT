// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w17-fp16sum — CPU tests of the W17 switch and of the FP16-wire MoE sum numerics, plus an
// opt-in one-GPU check of the two cast kernels (`ONECAT_MOE_AR16_GPU=<device>`; skipped otherwise).
//
// CPU reference of the engine pipeline (moe_ar16.rs R1 -> R2 -> W) for one element over the ranks'
// FP32 partials, and of maya-volta-deepseek's ar_to16 / ar_sum16 (ds4_kernels.cu: sat4 + RN per partial,
// F32 sum in member order, sat4 + RN of the sum, widened back). The two must agree on every finite
// input (only the sign of an exact zero may differ: the one-shot kernel starts its sum at +0).

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_weights::gguf_dequant::{f16_to_f32, f32_to_f16};

use super::moe_ar16::{ENV_MOE_AR16, MOE_AR16_MIN_Q_LEN, MoeAr16, parse_switch, step_is_prefill};

/// Largest finite FP16 value; partials and sums saturate here (fp16_sat_cast.cu kFp16Max).
const FP16_MAX: f32 = 65_504.0;
const FP16_MAX_BITS: u16 = 0x7BFF;

/// R1: clamp to +-65,504, then RN to FP16 (NaN passes).
fn ref_narrow(x: f32) -> u16 {
    if x > FP16_MAX {
        FP16_MAX_BITS
    } else if x < -FP16_MAX {
        FP16_MAX_BITS | 0x8000
    } else {
        f32_to_f16(x)
    }
}

/// W: exact widen, +-inf -> +-65,504.
fn ref_widen(h: u16) -> f32 {
    let f = f16_to_f32(h);
    if f.is_infinite() {
        FP16_MAX.copysign(f)
    } else {
        f
    }
}

/// Engine: R1 per rank, R2 (FP32 sum in rank order, RN to FP16, no saturation), W.
fn engine_ar16(parts: &[f32]) -> f32 {
    let mut acc = f16_to_f32(ref_narrow(parts[0]));
    for &p in &parts[1..] {
        acc += f16_to_f32(ref_narrow(p));
    }
    ref_widen(f32_to_f16(acc))
}

/// Maya: sat4 + RN per partial, F32 sum in member order, sat4 + RN of the sum, widened back.
fn maya_ar16(parts: &[f32]) -> f32 {
    // fminf(fmaxf(v, -m), m) as in Maya's sat4 (f32::max / min ignore NaN the same way; clamp would not).
    #[allow(clippy::manual_clamp)]
    let sat = |v: f32| v.max(-FP16_MAX).min(FP16_MAX);
    let mut v = f16_to_f32(f32_to_f16(sat(parts[0])));
    for &p in &parts[1..] {
        v += f16_to_f32(f32_to_f16(sat(p)));
    }
    f16_to_f32(f32_to_f16(sat(v)))
}

/// Flag off: FP32 sum in rank order, no FP16 rounding.
fn fp32_wire(parts: &[f32]) -> f32 {
    parts[1..].iter().fold(parts[0], |a, &p| a + p)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Sign, exponent 2^lo..2^hi, 23 random mantissa bits.
    fn value(&mut self, lo: i32, hi: i32) -> f32 {
        let r = self.next();
        let span = (hi - lo + 1) as u64;
        let e = lo + ((r >> 24) % span) as i32;
        let m = 1.0 + ((r & 0x7F_FFFF) as f32) / 8_388_608.0;
        let s = if r >> 63 == 1 { -1.0 } else { 1.0 };
        s * m * 2f32.powi(e)
    }
}

#[test]
fn switch_parses_like_the_other_dsv41_flags() {
    for (v, want) in [
        (None, false),
        (Some(""), false),
        (Some("0"), false),
        (Some("off"), false),
    ] {
        assert_eq!(parse_switch(ENV_MOE_AR16, v).unwrap(), want, "{v:?}");
    }
    for v in ["1", "on", " 1 "] {
        assert!(parse_switch(ENV_MOE_AR16, Some(v)).unwrap(), "{v}");
    }
    for v in ["2", "true", "fp16"] {
        assert!(parse_switch(ENV_MOE_AR16, Some(v)).is_err(), "{v}");
    }
}

#[test]
fn only_prompt_reading_steps_of_17_rows_use_the_fp16_wire() {
    assert_eq!(MOE_AR16_MIN_Q_LEN, 16);
    let mut on = MoeAr16::for_test(true, 4);
    on.note(true, false); // a step built by build_prefill_step
    // prompt chunks of 16 rows or fewer (tails), and graph captures with decode / verify dims: FP32 sum unchanged.
    for q in [0, 1, 2, 3, 4, 5, 8, 16] {
        assert!(!step_is_prefill(q) && !on.on_for_step(q), "max_q_len {q}");
    }
    // prefill chunks: 17.., the 7,588-token tail chunk (420) and full 512 chunks.
    for q in [17, 64, 420, 512, 2048] {
        assert!(on.on_for_step(q), "max_q_len {q}");
    }
    // rule (a): a step that is not prompt rows only (decode, verify, jump-forward, Prefill Lane, PP) never, at any length.
    for (prompt_rows, pure_decode) in [(false, false), (false, true), (true, true)] {
        on.note(prompt_rows, pure_decode);
        for q in [1, 5, 17, 512] {
            assert!(
                !on.on_for_step(q),
                "rows {prompt_rows} decode {pure_decode} q {q}"
            );
        }
    }
    // flag off, or one rank (no all-reduce): never.
    for q in [1, 17, 512] {
        let (mut off, mut one) = (MoeAr16::for_test(false, 4), MoeAr16::for_test(true, 1));
        off.note(true, false);
        one.note(true, false);
        assert!(!off.on_for_step(q) && !one.on_for_step(q));
    }
}

#[test]
fn w17_all_is_not_part_of_the_port() {
    for v in ["all", "prefill", "ALL"] {
        assert!(parse_switch(ENV_MOE_AR16, Some(v)).is_err(), "{v}");
    }
}

/// The all-reduce path of an FP16 MoE sum (moe_ar16.rs header), checked against the C constants of this tree.
#[test]
fn fp16_moe_sums_never_take_the_hierarchical_paths() {
    let c = |src: &str, name: &str| -> usize {
        let at = src
            .find(&format!("{name} ="))
            .unwrap_or_else(|| panic!("{name} not found"));
        let rest = &src[at + name.len() + 2..];
        rest.trim_start()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
            .parse()
            .unwrap()
    };
    let hier = include_str!("../../../../csrc/sm70/comm/nvlink_hier_tp4.cuh");
    let chunk = include_str!("../../../../csrc/sm70/comm/nvlink_hier_chunk.cuh");
    let common = include_str!("../../../../csrc/sm70/comm/nvlink_comm_common.cuh");
    let (single, multi, oneshot) = (
        c(hier, "kHierMaxBytes"),
        c(chunk, "kHierArMultiRowMaxBytes"),
        c(common, "kOneShotMaxElems"),
    );
    assert_eq!((single, multi, oneshot), (40_960, 163_840, 131_072));
    const H: usize = 5_120;
    let rows = (MOE_AR16_MIN_Q_LEN + 1) as usize; // the smallest step with an FP16 MoE sum
    assert!(
        rows * H * 2 > multi && rows * H * 2 > single,
        "an FP16 MoE sum fits a hierarchical call"
    );
    // flat: one-shot up to 25 rows, RS+AG (write-once with ONECAT_FLAT_ONCE) from 26 rows.
    assert!((25 * H..26 * H).contains(&oneshot));
}

#[test]
fn narrow_saturates_rounds_to_even_and_keeps_nan() {
    assert_eq!(ref_narrow(65_504.0), FP16_MAX_BITS);
    assert_eq!(ref_narrow(65_519.996), FP16_MAX_BITS);
    // Plain RN overflows from 65,520 on; R1 saturates instead.
    assert_eq!(f32_to_f16(65_520.0), 0x7C00);
    assert_eq!(ref_narrow(65_520.0), FP16_MAX_BITS);
    assert_eq!(ref_narrow(1.0e9), FP16_MAX_BITS);
    assert_eq!(ref_narrow(f32::INFINITY), FP16_MAX_BITS);
    assert_eq!(ref_narrow(f32::NEG_INFINITY), FP16_MAX_BITS | 0x8000);
    assert_eq!(ref_narrow(-70_000.0), FP16_MAX_BITS | 0x8000);
    assert!(f16_to_f32(ref_narrow(f32::NAN)).is_nan());
    // Ties to even: 1 + 2^-11 -> 1.0; 1 + 3 * 2^-11 -> 1 + 2^-9 (0x3C02).
    assert_eq!(ref_narrow(1.0 + 2f32.powi(-11)), 0x3C00);
    assert_eq!(ref_narrow(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
    // Subnormal range: 2^-24 is the smallest FP16; 2^-25 ties to 0.
    assert_eq!(ref_narrow(2f32.powi(-24)), 0x0001);
    assert_eq!(ref_narrow(2f32.powi(-25)), 0x0000);
    assert_eq!(ref_narrow(-0.0), 0x8000);
}

#[test]
fn widen_is_exact_and_maps_inf_to_max() {
    let mut inf = 0;
    for h in 0..=u16::MAX {
        let f = ref_widen(h);
        let raw = f16_to_f32(h);
        if raw.is_nan() {
            assert!(f.is_nan(), "{h:#06x}");
        } else if raw.is_infinite() {
            inf += 1;
            assert_eq!(f, FP16_MAX.copysign(raw), "{h:#06x}");
        } else {
            assert_eq!(f.to_bits(), raw.to_bits(), "{h:#06x}");
            assert_eq!(f32_to_f16(f), h, "round trip {h:#06x}");
        }
    }
    assert_eq!(inf, 2);
}

#[test]
fn engine_pipeline_equals_maya_numerics_on_finite_inputs() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut overflow_sums = 0;
    let mut saturated_partials = 0;
    for i in 0..400_000 {
        // 3 regimes: typical activations, wide range incl. subnormals, near / past FP16 overflow.
        let (lo, hi) = match i % 3 {
            0 => (-12, 6),
            1 => (-30, 17),
            _ => (13, 17),
        };
        let parts: [f32; 4] = std::array::from_fn(|_| rng.value(lo, hi));
        saturated_partials += parts.iter().filter(|p| p.abs() > FP16_MAX).count();
        let e = engine_ar16(&parts);
        let m = maya_ar16(&parts);
        if f32_to_f16(fp32_wire(&parts.map(|p| f16_to_f32(ref_narrow(p))))) & 0x7FFF == 0x7C00 {
            overflow_sums += 1;
        }
        assert!(e.is_finite(), "{parts:?}");
        assert!(e == m, "{parts:?}: engine {e} vs maya {m}"); // == ignores only the sign of 0
    }
    assert!(overflow_sums > 1_000 && saturated_partials > 1_000);
}

#[test]
fn nan_partial_stays_nan() {
    assert!(engine_ar16(&[1.0, f32::NAN, 2.0, 3.0]).is_nan());
}

#[test]
fn rounding_error_vs_fp32_wire_is_within_five_half_ulps() {
    // 4 partial roundings + 1 sum rounding, each <= half an FP16 ulp (2^-11 relative, or 2^-25
    // absolute below the normal range); 0.1 % slack covers the FP32 adds of both paths.
    // THEORETICAL bound; the real KL / top-1 effect needs the GPU arm.
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut worst = 0f64;
    for _ in 0..200_000 {
        let parts: [f32; 4] = std::array::from_fn(|_| rng.value(-16, 8));
        let e = f64::from(engine_ar16(&parts));
        let f = f64::from(fp32_wire(&parts));
        let mag: f64 = parts.iter().map(|&p| f64::from(p).abs()).sum::<f64>() + f.abs();
        let bound = mag * 2f64.powi(-11) * 1.001 + 5.0 * 2f64.powi(-25);
        let err = (e - f).abs();
        assert!(err <= bound, "{parts:?}: |{e} - {f}| = {err} > {bound}");
        worst = worst.max(err / bound);
    }
    assert!(worst > 0.0);
}

/// One-GPU check of the cast kernels against the CPU reference (bit-exact), both launch paths. CP-54 K-1b: also the
/// 4-wide path at the engine's sizes, 512 rows (2,621,440 values: each thread runs two loop rounds at the grid cap of
/// 327,680 threads) and 17 rows (87,040), so eight `moe_ar16_gpu` lines in all.
#[test]
fn cast_kernels_match_cpu_reference_on_gpu() -> Result<()> {
    let Some(dev) = std::env::var("ONECAT_MOE_AR16_GPU")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    else {
        eprintln!("skip: ONECAT_MOE_AR16_GPU not set");
        return Ok(());
    };
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let n = 1usize << 20;
    let (rows512, rows17) = (512 * 5_120, 17 * 5_120);
    let nmax = rows512;
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    // The first 2^20 values are those of the K-1 run (same generator, same order).
    let mut src: Vec<f32> = (0..nmax)
        .map(|i| rng.value(-30, if i % 4 == 0 { 18 } else { 8 }))
        .collect();
    let edges = [
        0.0,
        -0.0,
        65_504.0,
        65_519.996,
        65_520.0,
        -65_520.0,
        1.0e9,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        2f32.powi(-24),
        2f32.powi(-25),
        1.0 + 2f32.powi(-11),
    ];
    src[..edges.len()].copy_from_slice(&edges);
    let d_src = sess.alloc_zeroed(nmax * 4 + 16, stream)?;
    let d_h = sess.alloc_zeroed(nmax * 2 + 16, stream)?;
    let d_w = sess.alloc_zeroed(nmax * 4 + 16, stream)?;
    let d_cnt = sess.alloc_zeroed(8, stream)?;
    // (byte offset, count): vec4 path, the scalar path (misaligned, odd count), then K-1b on the vec4 path.
    for (off, cnt) in [(0usize, n), (4usize, n - 1), (0, rows512), (0, rows17)] {
        ops_mem::memset_async(DeviceMutPtr::from_buf(&d_cnt), 0, 8, stream)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&d_src, off),
            &src[..cnt],
            stream,
        )?;
        ops_tensor::tensor_fp32_to_fp16_sat(
            DevicePtr::from_buf_offset(&d_src, off),
            DeviceMutPtr::from_buf_offset(&d_h, off / 2),
            cnt,
            DeviceMutPtr::from_buf(&d_cnt),
            stream,
        )?;
        let mut got = vec![0u16; cnt];
        let mut c = [0u32; 2];
        ops_mem::memcpy_d2h_slice_async(
            &mut got,
            DevicePtr::from_buf_offset(&d_h, off / 2),
            stream,
        )?;
        ops_mem::memcpy_d2h_slice_async(&mut c, DevicePtr::from_buf(&d_cnt), stream)?;
        ops_mem::stream_sync(stream)?;
        let mut bad = 0usize;
        for (i, (&x, &h)) in src[..cnt].iter().zip(&got).enumerate() {
            let want = ref_narrow(x);
            let same = h == want || (f16_to_f32(h).is_nan() && f16_to_f32(want).is_nan());
            if !same && bad < 8 {
                eprintln!("narrow off={off} i={i} x={x:e} got={h:#06x} want={want:#06x}");
            }
            bad += usize::from(!same);
        }
        let want_sat = src[..cnt].iter().filter(|x| x.abs() > FP16_MAX).count();
        println!(
            "moe_ar16_gpu\tnarrow\toff={off}\tcount={cnt}\tmismatch={bad}\tsat={}\twant_sat={want_sat}",
            c[0]
        );
        ensure!(
            bad == 0 && c[0] as usize == want_sat,
            "narrow kernel differs from the CPU reference"
        );
    }
    // Widen: every FP16 bit pattern, both paths; K-1b: the patterns repeated to the engine's sizes on the vec4 path.
    let all: Vec<u16> = (0..nmax).map(|i| i as u16).collect();
    let k = 1usize << 16;
    for (off, cnt) in [(0usize, k), (2usize, k - 1), (0, rows512), (0, rows17)] {
        ops_mem::memset_async(DeviceMutPtr::from_buf(&d_cnt), 0, 8, stream)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&d_h, off),
            &all[..cnt],
            stream,
        )?;
        ops_tensor::tensor_fp16_to_fp32_sat(
            DevicePtr::from_buf_offset(&d_h, off),
            DeviceMutPtr::from_buf_offset(&d_w, off * 2),
            cnt,
            DeviceMutPtr::from_buf_offset(&d_cnt, 4),
            stream,
        )?;
        let mut got = vec![0f32; cnt];
        let mut c = [0u32; 2];
        ops_mem::memcpy_d2h_slice_async(
            &mut got,
            DevicePtr::from_buf_offset(&d_w, off * 2),
            stream,
        )?;
        ops_mem::memcpy_d2h_slice_async(&mut c, DevicePtr::from_buf(&d_cnt), stream)?;
        ops_mem::stream_sync(stream)?;
        let bad = all[..cnt]
            .iter()
            .zip(&got)
            .filter(|&(&h, &g)| {
                let w = ref_widen(h);
                !(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()))
            })
            .count();
        let want_sat = all[..cnt]
            .iter()
            .filter(|&&h| f16_to_f32(h).is_infinite())
            .count();
        println!(
            "moe_ar16_gpu\twiden\toff={off}\tcount={cnt}\tmismatch={bad}\tsat={}\twant_sat={want_sat}",
            c[1]
        );
        ensure!(
            bad == 0 && c[1] as usize == want_sat,
            "widen kernel differs from the CPU reference"
        );
    }
    Ok(())
}
