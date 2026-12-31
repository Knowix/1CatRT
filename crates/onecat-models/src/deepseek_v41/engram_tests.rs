// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 Engram Q5_K row codec, n-gram hash and wkv TP-split tests.
//
// The always-on tests use small synthetic files and a few real rows / hash vectors embedded
// below. The env-gated tests check the real 1214 Engram set:
//   ONECAT_ENGRAM_Q5K_FIXTURE  q5k_fixture.bin (rows of the unsloth Q5_K table decoded by ggml's
//                              dequantize_row_q5_K + ggml_fp32_to_fp16_row and by Maya-DS)
//   ONECAT_ENGRAM_HASH_FIXTURE hash_fixture.json (row ids from DeepSeek's engram.py hashing)
//   ONECAT_ENGRAM_DIR          the generated sidecar dir (engram_hash.safetensors, engram_small.safetensors,
//                              engram-XX.json)
// The #[ignore] *_gpu tests need one visible GPU; run them under the lab GPU gate.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use onecat_weights::{SafetensorsSource, WeightSource};

use super::engram_host::engram_row_ids;
use super::engram_io::{EngramPreadPool, EngramRowRamCache, open_engram_rows};
use super::types::{DSV41_ENGRAM_HEADS, EngramRowCodec};

pub(super) const Q5K: usize = 176;

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("onecat-engram-q5k-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A GGUF v3 file with one Q5_K tensor `[rows, 256]` (ggml ne = [256, rows]) whose row r is
/// 176 bytes of `r as u8 ^ byte_index`, behind `pad` unrelated bytes of header slack.
fn write_q5k_gguf(path: &Path, name: &str, rows: u64) -> Result<u64> {
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&1u64.to_le_bytes()); // tensors
    h.extend_from_slice(&0u64.to_le_bytes()); // kv
    h.extend_from_slice(&(name.len() as u64).to_le_bytes());
    h.extend_from_slice(name.as_bytes());
    h.extend_from_slice(&2u32.to_le_bytes());
    h.extend_from_slice(&256u64.to_le_bytes());
    h.extend_from_slice(&rows.to_le_bytes());
    h.extend_from_slice(&13u32.to_le_bytes()); // GGML_TYPE_Q5_K
    h.extend_from_slice(&0u64.to_le_bytes());
    while h.len() % 32 != 0 {
        h.push(0);
    }
    let base = h.len() as u64;
    for r in 0..rows {
        h.extend((0..Q5K).map(|i| (r as u8) ^ (i as u8)));
    }
    fs::write(path, h)?;
    Ok(base)
}

fn write_json(path: &Path, v: serde_json::Value) {
    fs::write(path, serde_json::to_vec(&v).unwrap()).unwrap();
}

#[test]
fn q5k_rows_are_read_in_place_from_the_gguf() -> Result<()> {
    let dir = temp_dir("inplace");
    let gguf = dir.join("table.gguf");
    let (l1, l14) = (40u64, 24u64);
    let base = write_q5k_gguf(&gguf, "per_layer_token_embd.weight", l1 + l14)?;
    let meta = |layer: usize, rows: u64, row0: u64| {
        serde_json::json!({
            "layer": layer, "codec": "q5_k", "rows": rows, "row_bytes": 176, "row_bias": 0,
            "file": "table.gguf", "offset": base + row0 * 176,
            "tensor": "per_layer_token_embd.weight", "tensor_row0": row0,
        })
    };
    // Layer 14's rows start after layer 1's; the json's relative `file` resolves next to it.
    let p1 = dir.join("engram-01.rows");
    let p14 = dir.join("engram-14.rows");
    write_json(&p1.with_extension("json"), meta(1, l1, 0));
    write_json(&p14.with_extension("json"), meta(14, l14, l1));
    let r1 = open_engram_rows(&p1, 1, l1)?;
    let r14 = open_engram_rows(&p14, 14, l14)?;
    assert_eq!(
        (r1.codec, r1.row_bias, r1.base),
        (EngramRowCodec::Q5K176, 0, base)
    );
    assert_eq!(r14.base, base + l1 * 176);
    assert_eq!(r14.path, gguf);

    let pool = EngramPreadPool::new(4)?;
    for (rows, n, row0) in [(&r1, l1, 0u64), (&r14, l14, l1)] {
        let ids: Vec<u64> = (0..n).rev().step_by(3).collect();
        let mut raw = vec![0u8; ids.len() * Q5K];
        pool.read_rows(rows, &ids, &mut raw)?;
        for (chunk, &id) in raw.chunks(Q5K).zip(&ids) {
            let want: Vec<u8> = (0..Q5K).map(|i| ((id + row0) as u8) ^ (i as u8)).collect();
            assert_eq!(chunk, &want[..], "row {id}");
        }
    }

    // Mismatches with the GGUF header are refused.
    for (bad, why) in [
        (
            serde_json::json!({"layer": 1, "codec": "q5_k", "rows": l1, "row_bytes": 176,
            "file": "table.gguf", "offset": base + 176, "tensor": "per_layer_token_embd.weight",
            "tensor_row0": 0}),
            "offset not row0",
        ),
        (
            serde_json::json!({"layer": 1, "codec": "q5_k", "rows": l1 + l14 + 1, "row_bytes": 176,
            "file": "table.gguf", "offset": base, "tensor": "per_layer_token_embd.weight"}),
            "rows",
        ),
        (
            serde_json::json!({"layer": 1, "codec": "q5_k", "rows": l1, "row_bytes": 264,
            "file": "table.gguf", "offset": base}),
            "row_bytes",
        ),
        (
            serde_json::json!({"layer": 1, "codec": "q5_k", "rows": l1, "row_bytes": 176,
            "file": "table.gguf", "offset": base, "tensor": "nope"}),
            "tensor",
        ),
        (
            serde_json::json!({"layer": 1, "codec": "q5_k", "rows": l1, "row_bytes": 176,
            "row_bias": 3, "file": "table.gguf", "offset": base}),
            "row_bias",
        ),
        (
            serde_json::json!({"layer": 1, "codec": "q6_k", "rows": l1, "row_bytes": 176,
            "file": "table.gguf", "offset": base}),
            "codec",
        ),
    ] {
        let rows = bad["rows"].as_u64().unwrap();
        write_json(&p1.with_extension("json"), bad);
        assert!(
            open_engram_rows(&p1, 1, rows).is_err(),
            "accepted bad json ({why})"
        );
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

/// A base-checkpoint-like shard: an unrelated tensor, then `layers.1.engram.embed.weight`
/// F8_E4M3 [rows, 256] and `.scale` F8_E8M0 [rows, 8]. Returns (codes, scales) offsets.
fn write_fp8_shard(path: &Path, rows: u64) -> Result<(u64, u64)> {
    let pre = 40u64;
    let (cw, sw) = (rows * 256, rows * 8);
    let header = format!(
        r#"{{"other":{{"dtype":"BF16","shape":[20],"data_offsets":[0,{pre}]}},"layers.1.engram.embed.weight":{{"dtype":"F8_E4M3","shape":[{rows},256],"data_offsets":[{pre},{}]}},"layers.1.engram.embed.scale":{{"dtype":"F8_E8M0","shape":[{rows},8],"data_offsets":[{},{}]}}}}"#,
        pre + cw,
        pre + cw,
        pre + cw + sw
    );
    let mut f = Vec::new();
    f.extend_from_slice(&(header.len() as u64).to_le_bytes());
    f.extend_from_slice(header.as_bytes());
    let data0 = f.len() as u64;
    f.extend(std::iter::repeat_n(0xEEu8, pre as usize));
    for r in 0..rows {
        f.extend((0..256u64).map(|i| (r * 7 + i) as u8));
    }
    for r in 0..rows {
        f.extend((0..8u64).map(|i| (120 + (r + i) % 5) as u8));
    }
    fs::write(path, f)?;
    Ok((data0 + pre, data0 + pre + cw))
}

#[test]
fn split_fp8_rows_are_joined_in_place_from_safetensors() -> Result<()> {
    let dir = temp_dir("fp8split");
    let shard = dir.join("model-00047-of-00048.safetensors");
    let rows = 50u64;
    let (codes, scales) = write_fp8_shard(&shard, rows)?;
    let p1 = dir.join("engram-01.rows");
    let meta = |codes_at: u64| {
        serde_json::json!({
            "layer": 1, "codec": "fp8", "layout": "split", "rows": rows, "row_bytes": 264,
            "row_bias": 12, "file": "model-00047-of-00048.safetensors", "offset": codes_at,
            "scale_offset": scales, "tensor": "layers.1.engram.embed.weight",
            "scale_tensor": "layers.1.engram.embed.scale",
        })
    };
    write_json(&p1.with_extension("json"), meta(codes));
    let r = open_engram_rows(&p1, 1, rows)?;
    assert_eq!(
        (r.codec, r.row_bias, r.scale_base),
        (EngramRowCodec::Fp8Rows264, 12, Some(scales))
    );
    assert!(!r.is_contiguous());
    let want = |id: u64| -> Vec<u8> {
        (0..256u64)
            .map(|i| (id * 7 + i) as u8)
            .chain((0..8u64).map(|i| (120 + (id + i) % 5) as u8))
            .collect()
    };
    let pool = EngramPreadPool::new(4)?;
    let ids: Vec<u64> = vec![49, 0, 17, 17, 3, 48, 1];
    let mut raw = vec![0u8; ids.len() * 264];
    pool.read_rows(&r, &ids, &mut raw)?;
    for (chunk, &id) in raw.chunks(264).zip(&ids) {
        assert_eq!(chunk, &want(id)[..], "row {id}");
    }
    // Scales held in RAM give the same rows.
    let ram: Vec<u8> = (0..rows).flat_map(|id| want(id)[256..].to_vec()).collect();
    let r_ram = super::engram_io::EngramRows {
        scales_ram: Some(std::sync::Arc::new(ram)),
        ..open_engram_rows(&p1, 1, rows)?
    };
    let mut raw2 = vec![0u8; ids.len() * 264];
    pool.read_rows(&r_ram, &ids, &mut raw2)?;
    assert_eq!(raw, raw2);
    // A json whose offsets disagree with the safetensors header is refused.
    write_json(&p1.with_extension("json"), meta(codes + 256));
    assert!(open_engram_rows(&p1, 1, rows).is_err());
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn ram_cache_holds_codec_sized_rows() {
    let mut c = EngramRowRamCache::new(Q5K, 10);
    let row: Vec<u8> = (0..Q5K as u8).collect();
    assert!(c.get(7).is_none());
    c.put(7, &row);
    assert_eq!(c.get(7), Some(&row[..]));
    assert!(c.get(8).is_none());
}

/// Two real rows of the unsloth DeepSeek-V4.1-Flash-1214 Q5_K Engram table
/// (`per_layer_token_embd.weight` rows 0 and 384006168 = layer 14's row 0) with FNV-1a hashes
/// of ggml's `dequantize_row_q5_K` FP32 bits and `ggml_fp32_to_fp16_row` FP16 bits of them.
const REAL_ROWS_HEX: &str = concat!(
    "43190229ffb3e5b7faf3e7ff333fa30dbcf7f6cc6c165404ee66ca074cea4618615cc85c38b06ef2656edba1",
    "e08e36de8cb279eeae9dc43bec8346050f271eac9f8e00fe0c8eb8e9e71f50d4ddcd394e32e6fc424561d1e7",
    "74d270fd789b572eee2f6f2b8fb9e5cde9b6f60ceac9d050056de4c5c6d3bc2ab82eacd0c92e08a82dbe78d0",
    "43511e454db8a4b7f27c404e593300e2d51d89f51b9612f678a0945c36009585fe6a997bd3a05f3d90302d13",
    "18190129fff9b6b2b3f9bff2d0003f2d79e0c23a97cc95ba280e9f36101137a7db18b71c3996f0936606ce16",
    "ad349a72d08d361b10efc56bd840c8b45c03110313bd60ccfe419c124b5e9bf2763f5bd725eb708e7465923d",
    "5e76b6c6d9c8aff84f2ff60d8de88ebadcb6a0bba4a1f70e543bdf3f5aefe4200fabf586f7888182c7b742e1",
    "f703268df0d0ccf27dc1227c320656996f6f1d9fefc626a350a3b6d005d54ef2ee171f0dfbadf6ab2a0835c4"
);
const REAL_ROWS_GGML_F32_FNV: u64 = 0x41c0465f39a15b3c;
const REAL_ROWS_GGML_F16_FNV: u64 = 0x2642c62730f2eb4a;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[test]
fn q5k_decode_matches_ggml_on_real_rows() -> Result<()> {
    let raw = unhex(REAL_ROWS_HEX);
    assert_eq!(raw.len(), 2 * Q5K);
    let mut f32s = vec![0f32; 512];
    onecat_weights::dequant_q5_k_to_f32(&raw, &mut f32s)?;
    assert_eq!(
        fnv1a(f32s.iter().flat_map(|v| v.to_bits().to_le_bytes())),
        REAL_ROWS_GGML_F32_FNV
    );
    let mut f16s = vec![0u16; 512];
    EngramRowCodec::Q5K176.decode_rows_f16(&raw, &mut f16s)?;
    assert_eq!(
        fnv1a(f16s.iter().flat_map(|v| v.to_le_bytes())),
        REAL_ROWS_GGML_F16_FNV
    );
    Ok(())
}

/// DeepSeek-V4.1-Flash-1214's hash parameters ([layer 1, layer 14]) as generated by
/// gen_engram_hash.py and cross-checked against the GGUF's `ple.*` metadata, Maya-DS and
/// DeepSeek's `inference/engram.py`, plus one tokenized sentence and its expected rows.
const MULTS: [[i64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];
const PRIMES: [[i64; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189,
        16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321, 16000339, 16000381,
        16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667,
        16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769, 16000781, 16000799,
        16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];
const OFFSETS: [[i64; 24]; 2] = [
    [
        0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697, 128000880,
        144001069, 160001276, 176001487, 192001740, 208002017, 224002306, 240002613, 256002934,
        272003273, 288003654, 304004047, 320004446, 336004849, 352005258, 368005705,
    ],
    [
        0, 16000477, 32000964, 48001463, 64001970, 80002481, 96003054, 112003663, 128004290,
        144004957, 160005626, 176006319, 192007016, 208007727, 224008456, 240009215, 256009984,
        272010765, 288011564, 304012377, 320013196, 336014037, 352014914, 368015793,
    ],
];
const PAD_C: i64 = 2;
/// Compressed ids of "The quick brown fox jumps over the lazy dog." (no BOS).
const COMP: &[i64] = &[237, 4015, 9933, 18307, 42368, 880, 237, 32356, 5327, 16];
/// FNV-1a of every expected row id (u64 LE), token-major then layer then head.
const ROWS_FNV: u64 = 0x7a99009c420afd9d;
/// Expected rows of the last token, layer 1.
const LAST_ROWS_L1: [u64; 24] = [
    3997493, 28747637, 35366364, 56346354, 71917354, 82468021, 111748608, 118037303, 129360974,
    154854604, 169817011, 183880938, 206121335, 211245011, 237435334, 247438726, 256981171,
    273391135, 290189495, 315083528, 331862686, 341305718, 366098664, 377124884,
];

fn hash_seq(comp: &[i64], layer: usize, chunks: &[usize]) -> Vec<u64> {
    // Feeds `comp` in chunks carrying the three-token history as the Engram host does
    // between steps (engram_host.rs new_hist).
    let mut out = vec![0u64; comp.len() * DSV41_ENGRAM_HEADS];
    let mut hist = [-1i64; 3];
    let mut start = 0;
    for &n in chunks.iter().chain(std::iter::once(&(comp.len()))) {
        let end = (start + n).min(comp.len());
        if end <= start {
            continue;
        }
        let c = &comp[start..end];
        engram_row_ids(
            c,
            hist,
            PAD_C,
            &MULTS[layer],
            &PRIMES[layer],
            &OFFSETS[layer],
            &mut out[start * DSV41_ENGRAM_HEADS..end * DSV41_ENGRAM_HEADS],
        );
        hist = std::array::from_fn(|col| {
            let at = c.len() as isize - 3 + col as isize;
            if at >= 0 {
                c[at as usize]
            } else {
                hist[(at + 3) as usize]
            }
        });
        start = end;
    }
    out
}

#[test]
fn engram_hash_matches_deepseek_reference() {
    let l1 = hash_seq(COMP, 0, &[]);
    let l14 = hash_seq(COMP, 1, &[]);
    let mut all = Vec::new();
    for t in 0..COMP.len() {
        for l in [&l1, &l14] {
            all.extend_from_slice(&l[t * 24..(t + 1) * 24]);
        }
    }
    assert_eq!(fnv1a(all.iter().flat_map(|v| v.to_le_bytes())), ROWS_FNV);
    assert_eq!(&l1[(COMP.len() - 1) * 24..], &LAST_ROWS_L1[..]);
    // Prefill split into chunks / single-token decode steps gives the same rows.
    for chunks in [&[1usize, 1, 1, 1][..], &[3, 2], &[2, 5, 1]] {
        assert_eq!(hash_seq(COMP, 0, chunks), l1, "chunks {chunks:?}");
        assert_eq!(hash_seq(COMP, 1, chunks), l14, "chunks {chunks:?}");
    }
    // Every row stays inside its head's bucket range of the layer's table.
    for (layer, rows) in [(0usize, &l1), (1, &l14)] {
        for (i, &r) in rows.iter().enumerate() {
            let h = i % 24;
            let lo = OFFSETS[layer][h] as u64;
            assert!(r >= lo && r < lo + PRIMES[layer][h] as u64);
        }
    }
}

pub(super) fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Every row of the fixture: the Rust decoders must give ggml's (and Maya-DS's) bits.
#[test]
fn q5k_decode_matches_ggml_fixture() -> Result<()> {
    let Some(path) = env_path("ONECAT_ENGRAM_Q5K_FIXTURE") else {
        eprintln!("ONECAT_ENGRAM_Q5K_FIXTURE not set: skipped");
        return Ok(());
    };
    let fx = fs::read(&path)?;
    assert_eq!(&fx[..4], b"Q5KF");
    let n = u32::from_le_bytes(fx[4..8].try_into()?) as usize;
    let rec = 8 + Q5K + 256 * 4 + 256 * 2 + 256 * 4;
    assert_eq!(fx.len(), 8 + n * rec);
    let (mut f32_diff, mut f16_diff, mut maya_diff) = (0usize, 0usize, 0usize);
    let mut got32 = vec![0f32; 256];
    let mut got16 = vec![0u16; 256];
    for r in 0..n {
        let b = &fx[8 + r * rec..8 + (r + 1) * rec];
        let raw = &b[8..8 + Q5K];
        let ggml32 = &b[8 + Q5K..8 + Q5K + 1024];
        let ggml16 = &b[8 + Q5K + 1024..8 + Q5K + 1536];
        let maya32 = &b[8 + Q5K + 1536..];
        onecat_weights::dequant_q5_k_to_f32(raw, &mut got32)?;
        EngramRowCodec::Q5K176.decode_rows_f16(raw, &mut got16)?;
        for i in 0..256 {
            let g = got32[i].to_bits().to_le_bytes();
            f32_diff += usize::from(g != ggml32[4 * i..4 * i + 4]);
            maya_diff += usize::from(g != maya32[4 * i..4 * i + 4]);
            f16_diff += usize::from(got16[i].to_le_bytes() != ggml16[2 * i..2 * i + 2]);
        }
    }
    eprintln!(
        "Q5_K fixture {}: {n} rows, {} values; differing bits: f32 vs ggml {f32_diff}, \
         f16 vs ggml {f16_diff}, f32 vs Maya-DS {maya_diff}",
        path.display(),
        n * 256
    );
    assert_eq!((f32_diff, f16_diff, maya_diff), (0, 0, 0));
    Ok(())
}

/// The generated sidecar set against the real table: hash tensors as the Engram host reads
/// them, then the fixture's rows preaded through the per-layer Q5_K json.
#[test]
fn generated_engram_set_reads_the_real_table() -> Result<()> {
    let (Some(dir), Some(fx_path)) = (
        env_path("ONECAT_ENGRAM_DIR"),
        env_path("ONECAT_ENGRAM_Q5K_FIXTURE"),
    ) else {
        eprintln!("ONECAT_ENGRAM_DIR / ONECAT_ENGRAM_Q5K_FIXTURE not set: skipped");
        return Ok(());
    };
    let hf = SafetensorsSource::open(&dir.join("engram_hash.safetensors"))?;
    let tm = hf.read_tensor_vec("model.engram_token_map")?;
    assert_eq!(tm.len(), 129_280 * 4);
    let pad = i32::from_le_bytes(tm[8..12].try_into()?) as i64;
    assert_eq!(pad, PAD_C);
    let i64s = |name: &str, ch: usize| -> Result<Vec<i64>> {
        let raw = hf.read_row_slice(name, ch, 1)?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    };
    let mut layer_rows = [0u64; 2];
    for ch in 0..2 {
        assert_eq!(i64s("model.engram_primes", ch)?, PRIMES[ch]);
        assert_eq!(i64s("model.engram_offsets", ch)?, OFFSETS[ch]);
        assert_eq!(i64s("model.engram_multipliers", ch)?, MULTS[ch]);
        layer_rows[ch] = (0..24)
            .map(|h| (OFFSETS[ch][h] + PRIMES[ch][h]) as u64)
            .max()
            .unwrap();
    }
    assert_eq!(layer_rows, [384_006_168, 384_016_682]);
    let rows = [
        open_engram_rows(&dir.join("engram-01.rows"), 1, layer_rows[0])?,
        open_engram_rows(&dir.join("engram-14.rows"), 14, layer_rows[1])?,
    ];
    let fx = fs::read(&fx_path)?;
    let n = u32::from_le_bytes(fx[4..8].try_into()?) as usize;
    let rec = 8 + Q5K + 256 * 4 + 256 * 2 + 256 * 4;
    let pool = EngramPreadPool::new(32)?;
    let mut ids = [Vec::new(), Vec::new()];
    let mut want = [Vec::new(), Vec::new()];
    for r in 0..n {
        let b = &fx[8 + r * rec..8 + (r + 1) * rec];
        let abs = u64::from_le_bytes(b[..8].try_into()?);
        let (ch, id) = if abs < layer_rows[0] {
            (0, abs)
        } else {
            (1, abs - layer_rows[0])
        };
        ids[ch].push(id);
        want[ch].extend_from_slice(&b[8..8 + Q5K + 1024 + 512]);
    }
    for ch in 0..2 {
        let mut raw = vec![0u8; ids[ch].len() * Q5K];
        pool.read_rows(&rows[ch], &ids[ch], &mut raw)
            .context("pread through the generated json")?;
        let mut f16s = vec![0u16; ids[ch].len() * 256];
        rows[ch].codec.decode_rows_f16(&raw, &mut f16s)?;
        for (k, row) in raw.chunks(Q5K).enumerate() {
            let w = &want[ch][k * (Q5K + 1536)..(k + 1) * (Q5K + 1536)];
            assert_eq!(row, &w[..Q5K], "layer ch {ch} row {}", ids[ch][k]);
            let w16 = &w[Q5K + 1024..];
            for i in 0..256 {
                assert_eq!(f16s[k * 256 + i].to_le_bytes(), w16[2 * i..2 * i + 2]);
            }
        }
        eprintln!(
            "layer channel {ch}: {} fixture rows read in place and decoded bit-exact",
            ids[ch].len()
        );
    }
    Ok(())
}

/// Every case of a hash fixture through `engram_row_ids`: hash_fixture_ref.json holds
/// DeepSeek's own `inference/engram.py` row ids (incl. image-masked spans), hash_fixture.json
/// the Python generator's.
#[test]
fn engram_hash_matches_fixture_cases() -> Result<()> {
    let Some(path) = env_path("ONECAT_ENGRAM_HASH_FIXTURE") else {
        eprintln!("ONECAT_ENGRAM_HASH_FIXTURE not set: skipped");
        return Ok(());
    };
    let fx: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    let tm = &fx["token_map_subset"];
    let mut checked = 0usize;
    for case in fx["cases"].as_array().context("cases")? {
        // hash_fixture_ref.json (DeepSeek's engram.py) gives compressed ids, -1 for masked
        // (image) positions; hash_fixture.json gives token ids and a token-map subset.
        let comp: Vec<i64> = if let Some(c) = case["comp"].as_array() {
            c.iter().map(|v| v.as_i64().unwrap()).collect()
        } else {
            case["tokens"]
                .as_array()
                .context("tokens")?
                .iter()
                .map(|t| tm[t.as_u64().unwrap().to_string()].as_i64().unwrap())
                .collect()
        };
        let want = case["row_ids"].as_array().context("row_ids")?;
        for layer in 0..2 {
            for chunks in [&[][..], &[1usize, 1, 1, 1, 1, 1, 1, 1][..], &[5, 3]] {
                let got = hash_seq(&comp, layer, chunks);
                for (t, w) in want.iter().enumerate() {
                    let w: Vec<u64> = w[layer]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap())
                        .collect();
                    assert_eq!(
                        &got[t * 24..(t + 1) * 24],
                        &w[..],
                        "token {t} layer {layer}"
                    );
                    checked += 24;
                }
            }
        }
    }
    eprintln!("hash fixture {}: {checked} row ids equal", path.display());
    Ok(())
}
