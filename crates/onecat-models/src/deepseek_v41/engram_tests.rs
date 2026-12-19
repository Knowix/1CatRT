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

const Q5K: usize = 176;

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

fn env_path(key: &str) -> Option<PathBuf> {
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
