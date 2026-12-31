// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 Engram wkv TP-split tests and the GPU Q5_K decode tests (moved out of
// engram_tests.rs unchanged; LOC cap). Same env gates as engram_tests.rs.

use std::fs;

use anyhow::Result;
use onecat_weights::{SafetensorsSource, WeightSource};

use super::engram_io::{EngramPreadPool, open_engram_rows};
use super::engram_tests::{Q5K, env_path};
use super::types::{DSV41_ENGRAM_HEADS, EngramRowCodec};

// ------------------------------------------------------------------------------------------
// engram.wkv and the gate vectors from engram_small.safetensors, split for tensor parallelism

const HIDDEN: usize = 5120;
const WKV_ROWS: usize = 5 * HIDDEN;

/// The TP split of the real Engram small weights: the ranks' wkv row slices and scale slices
/// put back together give exactly the TP1 tensors, for TP2 (12,800 rows per rank) and TP4.
#[test]
fn engram_wkv_tp_slices_cover_the_small_weights() -> Result<()> {
    use super::engram::{engram_wkv_scale_f32, read_engram_small_host};
    let Some(dir) = env_path("ONECAT_ENGRAM_DIR") else {
        eprintln!("ONECAT_ENGRAM_DIR not set: skipped");
        return Ok(());
    };
    let sf = SafetensorsSource::open(&dir.join("engram_small.safetensors"))?;
    for layer in [1usize, 14] {
        let full = read_engram_small_host(&sf, layer, 0, 0, 1, HIDDEN)?;
        assert_eq!(full.local_cols, WKV_ROWS);
        assert_eq!(full.wkv_codes.len(), WKV_ROWS * 6144);
        assert_eq!(full.wkv_scales.len(), WKV_ROWS / 32 * 192);
        assert_eq!(
            (full.q_f32.len(), full.k_f32.len()),
            (4 * HIDDEN, 4 * HIDDEN)
        );
        let finite = full.wkv_scales.iter().all(|s| s.is_finite() && *s > 0.0);
        assert!(finite, "layer {layer}: NaN or zero wkv scale");
        for tp in [2usize, 4] {
            let (mut codes, mut scales) = (Vec::new(), Vec::new());
            for rank in 0..tp {
                let h = read_engram_small_host(&sf, layer, 0, rank, tp, HIDDEN)?;
                assert_eq!(h.local_cols, WKV_ROWS / tp);
                assert_eq!((&h.q_f32, &h.k_f32), (&full.q_f32, &full.k_f32));
                codes.extend_from_slice(&h.wkv_codes);
                scales.extend(h.wkv_scales.iter().map(|s| s.to_bits()));
            }
            assert!(
                codes == full.wkv_codes,
                "layer {layer} TP{tp}: wkv codes differ"
            );
            let full_bits: Vec<u32> = full.wkv_scales.iter().map(|s| s.to_bits()).collect();
            assert!(
                scales == full_bits,
                "layer {layer} TP{tp}: wkv scales differ"
            );
            eprintln!(
                "layer {layer} TP{tp}: {} wkv rows per rank, slices == TP1 tensors",
                WKV_ROWS / tp
            );
        }
        // A 32-row scale block may not straddle two ranks.
        assert!(read_engram_small_host(&sf, layer, 0, 0, 3, HIDDEN).is_err());
        assert!(read_engram_small_host(&sf, layer, 0, 2, 2, HIDDEN).is_err());
        assert!(read_engram_small_host(&sf, layer, 0, 0, 1, 4096).is_err());
        // The row bias moves the wkv scale by exactly 2^-row_bias.
        let biased = read_engram_small_host(&sf, layer, 6, 1, 2, HIDDEN)?;
        let half = &full.wkv_scales[biased.wkv_scales.len()..];
        for (b, f) in biased.wkv_scales.iter().zip(half) {
            assert_eq!(b.to_bits(), (f / 64.0).to_bits());
        }
        let bytes = sf.read_tensor_vec(&format!("layers.{layer}.engram.wkv.scale"))?;
        let (lo, hi) = (bytes.iter().min().unwrap(), bytes.iter().max().unwrap());
        assert_eq!(engram_wkv_scale_f32(127, 0), 1.0);
        assert_eq!(engram_wkv_scale_f32(0, 0), f32::from_bits(0x0040_0000));
        eprintln!("layer {layer}: wkv E8M0 scale bytes {lo}..={hi}");
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------
// GPU checks (#[ignore]: run one at a time under the lab GPU gate, one visible GPU)

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn gpu_decode_q5k(
    sess: &onecat_ops::Session,
    raw: &[u8],
    stream: onecat_ops::OnecatStream,
) -> Result<Vec<u16>> {
    use onecat_ops::{DeviceMutPtr, DevicePtr, mhc};
    let n = raw.len() / Q5K;
    let d_raw = sess.alloc_buffer(raw.len())?;
    let d_out = sess.alloc_buffer(n * 512)?;
    d_raw.copy_from_host_slice(raw, stream)?;
    d_out.memset(0x7f, stream)?;
    mhc::ngram_embed_decode_rows_q5k_fp16(
        DevicePtr::from_buf(&d_raw),
        DeviceMutPtr::from_buf(&d_out),
        n as i32,
        stream,
    )?;
    let mut out = vec![0u16; n * 256];
    d_out.copy_to_host_slice(&mut out, stream)?;
    onecat_ops::mem::stream_sync(stream)?;
    Ok(out)
}

fn count_diff(a: &[u16], b: &[u16]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// The CUDA Q5_K row decode against the CPU decode (itself bit-exact to ggml) on real rows of
/// both Engram layers, the ggml fixture and random blocks, then its speed next to the FP8 decode.
/// Needs ONECAT_ENGRAM_DIR and ONECAT_ENGRAM_Q5K_FIXTURE.
#[test]
#[ignore]
fn q5k_gpu_decode_matches_cpu_gpu() -> Result<()> {
    use onecat_ops::{DeviceMutPtr, DevicePtr, Session, mhc};
    let (Some(dir), Some(fx_path)) = (
        env_path("ONECAT_ENGRAM_DIR"),
        env_path("ONECAT_ENGRAM_Q5K_FIXTURE"),
    ) else {
        anyhow::bail!("needs ONECAT_ENGRAM_DIR and ONECAT_ENGRAM_Q5K_FIXTURE");
    };
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let mut rng = SplitMix(20_261_219);

    // 1. ggml's own FP16 bits from the fixture.
    let fx = fs::read(&fx_path)?;
    let n_fx = u32::from_le_bytes(fx[4..8].try_into()?) as usize;
    let rec = 8 + Q5K + 256 * 4 + 256 * 2 + 256 * 4;
    let (mut raw, mut ggml16) = (Vec::new(), Vec::new());
    for r in 0..n_fx {
        let b = &fx[8 + r * rec..8 + (r + 1) * rec];
        raw.extend_from_slice(&b[8..8 + Q5K]);
        let w = &b[8 + Q5K + 1024..8 + Q5K + 1536];
        ggml16.extend(w.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)));
    }
    let gpu = gpu_decode_q5k(&sess, &raw, stream)?;
    let d = count_diff(&gpu, &ggml16);
    eprintln!(
        "fixture: {n_fx} rows, {} values; GPU vs ggml differing bits: {d}",
        n_fx * 256
    );
    assert_eq!(d, 0);

    // 2. Random real rows of each layer, a full 4096-token prefill batch (4096 x 24 rows) each,
    //    preaded through the generated jsons.
    let layer_rows = [384_006_168u64, 384_016_682];
    let pool = EngramPreadPool::new(32)?;
    for (ch, layer) in [(0usize, 1usize), (1, 14)] {
        let rows = open_engram_rows(
            &dir.join(format!("engram-{layer:02}.rows")),
            layer,
            layer_rows[ch],
        )?;
        let ids: Vec<u64> = (0..4096 * DSV41_ENGRAM_HEADS)
            .map(|_| rng.next() % layer_rows[ch])
            .collect();
        let mut raw = vec![0u8; ids.len() * Q5K];
        pool.read_rows(&rows, &ids, &mut raw)?;
        let mut cpu = vec![0u16; ids.len() * 256];
        rows.codec.decode_rows_f16(&raw, &mut cpu)?;
        let gpu = gpu_decode_q5k(&sess, &raw, stream)?;
        let d = count_diff(&gpu, &cpu);
        eprintln!(
            "layer {layer}: {} random real rows, {} values; GPU vs CPU differing bits: {d}",
            ids.len(),
            cpu.len()
        );
        assert_eq!(d, 0);
    }

    // 3. Random blocks: every scale/min/qh/qs bit pattern, finite positive d and dmin < 2.
    let n_syn = 65_536usize;
    let mut raw = vec![0u8; n_syn * Q5K];
    for blk in raw.as_chunks_mut::<Q5K>().0 {
        for b in blk.iter_mut() {
            *b = rng.next() as u8;
        }
        let (d, dmin) = (rng.next() as u16 & 0x3fff, rng.next() as u16 & 0x3fff);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
    }
    let mut cpu = vec![0u16; n_syn * 256];
    onecat_weights::dequant_q5_k_to_f16(&raw, &mut cpu)?;
    let d = count_diff(&gpu_decode_q5k(&sess, &raw, stream)?, &cpu);
    eprintln!("random blocks: {n_syn} rows; GPU vs CPU differing bits: {d}");
    assert_eq!(d, 0);

    // 4. Speed: back-to-back launches on one stream, host clock around `iters` launches + sync.
    let max_rows = 4096 * DSV41_ENGRAM_HEADS;
    let d_q5k = sess.alloc_buffer(max_rows * Q5K)?;
    let d_fp8 = sess.alloc_buffer(max_rows * 264)?;
    let d_out = sess.alloc_buffer(max_rows * 512)?;
    let mut q5k = vec![0u8; max_rows * Q5K];
    for (k, blk) in q5k.as_chunks_mut::<Q5K>().0.iter_mut().enumerate() {
        blk.copy_from_slice(&raw[(k % n_syn) * Q5K..(k % n_syn + 1) * Q5K]);
    }
    let mut fp8 = vec![0u8; max_rows * 264];
    for row in fp8.as_chunks_mut::<264>().0 {
        for b in &mut row[..256] {
            let v = rng.next() as u8;
            *b = if v & 0x7f == 0x7f { v ^ 1 } else { v }; // no E4M3 NaN codes
        }
        for b in &mut row[256..] {
            *b = 120 + (rng.next() % 8) as u8;
        }
    }
    d_q5k.copy_from_host_slice(&q5k, stream)?;
    d_fp8.copy_from_host_slice(&fp8, stream)?;
    onecat_ops::mem::stream_sync(stream)?;
    for tokens in [1usize, 2, 16, 128, 512, 2048, 4096] {
        let n = tokens * DSV41_ENGRAM_HEADS;
        let iters = (20_000_000 / n).clamp(20, 2000);
        let time = |q5: bool| -> Result<f64> {
            let run = || {
                if q5 {
                    mhc::ngram_embed_decode_rows_q5k_fp16(
                        DevicePtr::from_buf(&d_q5k),
                        DeviceMutPtr::from_buf(&d_out),
                        n as i32,
                        stream,
                    )
                } else {
                    mhc::ngram_embed_decode_rows_fp16(
                        DevicePtr::from_buf(&d_fp8),
                        DeviceMutPtr::from_buf(&d_out),
                        n as i32,
                        6,
                        stream,
                    )
                }
            };
            for _ in 0..10 {
                run()?;
            }
            onecat_ops::mem::stream_sync(stream)?;
            let t = std::time::Instant::now();
            for _ in 0..iters {
                run()?;
            }
            onecat_ops::mem::stream_sync(stream)?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / iters as f64)
        };
        let (us_q5, us_f8) = (time(true)?, time(false)?);
        let gbs = |us: f64, row: usize| (n * (row + 512)) as f64 / us / 1e3;
        eprintln!(
            "speed {tokens:>4} tokens ({n:>6} rows, {iters:>4} launches): Q5_K {us_q5:>8.2} us \
             ({:>6.1} GB/s in+out), FP8 {us_f8:>8.2} us ({:>6.1} GB/s)",
            gbs(us_q5, Q5K),
            gbs(us_f8, 264)
        );
    }
    Ok(())
}

/// engram.wkv, the scales and gate vectors as `load_engram_gpu_weights` uploads them for both
/// TP2 ranks of both layers, read back from the GPU and compared byte for byte with the host
/// copy. Needs ONECAT_ENGRAM_DIR.
#[test]
#[ignore]
fn engram_wkv_tp2_upload_roundtrips_gpu() -> Result<()> {
    use super::engram::{load_engram_gpu_weights, read_engram_small_host};
    use onecat_ops::Session;
    let Some(dir) = env_path("ONECAT_ENGRAM_DIR") else {
        anyhow::bail!("needs ONECAT_ENGRAM_DIR");
    };
    let small = dir.join("engram_small.safetensors");
    let sf = SafetensorsSource::open(&small)?;
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    for (ch, layer) in [(0usize, 1usize), (1, 14)] {
        for rank in 0..2 {
            let host = read_engram_small_host(&sf, layer, 0, rank, 2, HIDDEN)?;
            let gpu = load_engram_gpu_weights(
                &sess,
                &small,
                layer,
                ch,
                EngramRowCodec::Q5K176,
                0,
                rank,
                2,
                HIDDEN,
                stream,
            )?;
            assert_eq!(gpu.local_cols as usize, 12_800);
            let mut codes = vec![0u8; host.wkv_codes.len()];
            let mut scales = vec![0f32; host.wkv_scales.len()];
            let (mut q, mut k) = (vec![0f32; host.q_f32.len()], vec![0f32; host.k_f32.len()]);
            assert_eq!(gpu.wkv_codes_fp8.len(), codes.len());
            assert_eq!(gpu.wkv_scales_fp32.len(), scales.len() * 4);
            gpu.wkv_codes_fp8.copy_to_host_slice(&mut codes, stream)?;
            gpu.wkv_scales_fp32
                .copy_to_host_slice(&mut scales, stream)?;
            gpu.q_weight_fp32.copy_to_host_slice(&mut q, stream)?;
            gpu.k_weight_fp32.copy_to_host_slice(&mut k, stream)?;
            onecat_ops::mem::stream_sync(stream)?;
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert!(codes == host.wkv_codes);
            assert_eq!(bits(&scales), bits(&host.wkv_scales));
            assert_eq!((bits(&q), bits(&k)), (bits(&host.q_f32), bits(&host.k_f32)));
            eprintln!(
                "layer {layer} TP2 rank {rank}: {} wkv rows ({} B codes, {} scales) on the GPU == host",
                gpu.local_cols,
                codes.len(),
                scales.len()
            );
        }
    }
    Ok(())
}
