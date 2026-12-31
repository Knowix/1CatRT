// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 option X: official dense tensors next to a lossy (Mia EXL3) checkpoint.
//
// The official checkpoint stores every dense projection as FP8 E4M3 + one E8M0 scale per 32x32 block, which is
// exactly V2's FP8_BLOCK32. Option X reads those bytes from safetensors (the full checkpoint, or the per-layer
// extract in `official-dense/`), slices them for one tensor-parallel rank without re-quantising, and hands them
// to the runtime's `DenseStore`. The few BF16 dense tensors (compressor.wkv / wgate, indexer.wk) are converted
// to FP16 exactly like `pack_dsv41` does. Routed experts, norms and every other tensor are not touched.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::dense_requant::{FP8_BLOCK, Fp8Block32, TpSplit, e4m3_to_f32, slice_fp8_block32};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{bytes_to_f32_raw, bytes_to_fp16_raw};

/// `mia` (default: dense weights come from the EXL3 checkpoint) or `official` (option X).
pub const ENV_DENSE_SOURCE: &str = "ONECAT_DSV41_DENSE_SOURCE";
/// Directory (or index json / single file) with the official dense tensors, required for `official`.
pub const ENV_OFFICIAL_DENSE_DIR: &str = "ONECAT_DSV41_OFFICIAL_DENSE_DIR";

/// Official FP8 dense projections: (official name, runtime canonical name, TP split). Same splits as
/// `pack_dsv41` (`prepare_v41_rep_layer` / `prepare_v41_non_expert_sharded_layer`).
pub const DSV41_OFFICIAL_FP8: &[(&str, &str, TpSplit)] = &[
    ("attn.wq_a", "attn.wq_a", TpSplit::Replicated),
    ("attn.wkv", "attn.wkv", TpSplit::Replicated),
    ("attn.wq_b", "attn.wq_b", TpSplit::Col),
    ("attn.wo_a", "attn.wo_a", TpSplit::Col),
    ("attn.wo_b", "attn.wo_b", TpSplit::Row),
    (
        "ffn.shared_experts.w2",
        "ffn.shared_experts.down_proj",
        TpSplit::Row,
    ),
];
/// Present on compressed-attention layers only (FP8 in the official checkpoint, column split).
pub const DSV41_OFFICIAL_FP8_OPT: &[(&str, &str, TpSplit)] =
    &[("attn.indexer.wq_b", "attn.indexer.wq_b", TpSplit::Col)];
/// BF16 in the official checkpoint, replicated, kept FP16 by the runtime (optional per layer).
pub const DSV41_OFFICIAL_BF16: &[&str] = &[
    "attn.compressor.wkv",
    "attn.compressor.wgate",
    "attn.indexer.wk",
];

/// Dense-source choice for an EXL3 (Mia) run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dsv41DenseSource {
    /// Dense weights from the EXL3 checkpoint (dequantised, then `ONECAT_DSV41_DENSE_FORMAT`).
    Mia,
    /// Option X: official FP8 bytes from this path.
    Official(PathBuf),
}

impl Dsv41DenseSource {
    /// Pure parser (tests): `source` = value of `ONECAT_DSV41_DENSE_SOURCE`, `dir` = `ONECAT_DSV41_OFFICIAL_DENSE_DIR`.
    pub fn select(source: Option<&str>, dir: Option<&str>) -> Result<Self> {
        match source.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("mia") | Some("exl3") => Ok(Self::Mia),
            Some("official") => match dir.map(str::trim) {
                Some(d) if !d.is_empty() => Ok(Self::Official(PathBuf::from(d))),
                _ => bail!("{ENV_DENSE_SOURCE}=official needs {ENV_OFFICIAL_DENSE_DIR}"),
            },
            Some(other) => bail!("{ENV_DENSE_SOURCE}='{other}': expected official | mia"),
        }
    }

    pub fn from_env() -> Result<Self> {
        let s = std::env::var(ENV_DENSE_SOURCE).ok();
        let d = std::env::var(ENV_OFFICIAL_DENSE_DIR).ok();
        Self::select(s.as_deref(), d.as_deref())
    }
}

/// One dense tensor of one rank, ready for `DenseStore`.
#[derive(Debug, Clone)]
pub enum OfficialDenseTensor {
    /// Official FP8_BLOCK32 bytes (scales already `2^(e - 127)` as f32), TP-sliced.
    Fp8 {
        prefix: String,
        split: TpSplit,
        w: Fp8Block32,
    },
    /// BF16 -> FP16 bits `[rows, cols]` (replicated).
    Fp16 {
        prefix: String,
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
}

impl OfficialDenseTensor {
    pub fn prefix(&self) -> &str {
        match self {
            Self::Fp8 { prefix, .. } | Self::Fp16 { prefix, .. } => prefix,
        }
    }

    /// Device bytes this tensor occupies (codes + f32 scales, or FP16).
    pub fn device_bytes(&self) -> usize {
        match self {
            Self::Fp8 { w, .. } => w.codes.len() + w.scales.len() * 4,
            Self::Fp16 { data, .. } => data.len() * 2,
        }
    }
}

/// `(runtime prefix, full [n, k], split, rank slice [n, k])`.
pub type TpPlanRow = (String, [usize; 2], TpSplit, [usize; 2]);

/// Read-only view of the official dense tensors.
pub struct OfficialDenseSource {
    store: RawSafetensorsStore,
    path: PathBuf,
}

impl OfficialDenseSource {
    /// `path`: a directory with `.safetensors` files (e.g. `official-dense/dense_L*.safetensors`), an index json,
    /// or one file. Only headers are read here.
    pub fn open(path: &Path) -> Result<Self> {
        let store = RawSafetensorsStore::open(path)
            .with_context(|| format!("official dense source '{}'", path.display()))?;
        Ok(Self {
            store,
            path: path.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn has_layer(&self, layer: usize) -> bool {
        self.store.has(&format!("layers.{layer}.attn.wq_a.weight"))
    }

    /// Shape `[n, k]` of an official tensor (`{name}.weight`), if present.
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.store
            .meta(&format!("{name}.weight"))
            .map(|m| m.shape.clone())
    }

    /// Full FP8_BLOCK32 tensor `{name}.weight` + `{name}.scale` (or `.weight_scale_inv`), scales as f32.
    pub fn read_fp8(&self, name: &str) -> Result<Fp8Block32> {
        let wk = format!("{name}.weight");
        let sk = [format!("{name}.scale"), format!("{name}.weight_scale_inv")]
            .into_iter()
            .find(|k| self.store.has(k))
            .with_context(|| format!("official '{name}': no .scale / .weight_scale_inv"))?;
        let wm = self
            .store
            .meta(&wk)
            .with_context(|| format!("official '{wk}' missing"))?;
        let sm = self.store.meta(&sk).context("scale meta")?;
        if wm.dtype != RawStDtype::Fp8E4m3 || wm.shape.len() != 2 {
            bail!(
                "official '{wk}': expected 2-D F8_E4M3, got {:?} {:?}",
                wm.dtype,
                wm.shape
            );
        }
        let (n, k) = (wm.shape[0], wm.shape[1]);
        if !n.is_multiple_of(FP8_BLOCK)
            || !k.is_multiple_of(FP8_BLOCK)
            || sm.shape != [n / FP8_BLOCK, k / FP8_BLOCK]
        {
            bail!(
                "official '{name}': weight {:?} / scale {:?} is not FP8_BLOCK32",
                wm.shape,
                sm.shape
            );
        }
        let codes = self.store.read_tensor(&wk)?;
        let sf = bytes_to_f32_raw(sm.dtype, &self.store.read_tensor(&sk)?)?;
        let scales = sf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Fp8Block32 {
            codes,
            scales,
            n,
            k,
        })
    }

    /// Full 2-D tensor `{name}.weight` as FP16 bits (BF16 / F32 / F16 source, same conversion as `pack_dsv41`).
    pub fn read_fp16(&self, name: &str) -> Result<(usize, usize, Vec<u16>)> {
        let wk = format!("{name}.weight");
        let m = self
            .store
            .meta(&wk)
            .with_context(|| format!("official '{wk}' missing"))?;
        if m.shape.len() != 2 {
            bail!("official '{wk}': expected 2-D, got {:?}", m.shape);
        }
        let b = bytes_to_fp16_raw(m.dtype, &self.store.read_tensor(&wk)?)?;
        let data = b
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok((m.shape[0], m.shape[1], data))
    }

    /// Every dense tensor of `layers.{layer}` for `rank` of `tp`, named by runtime prefix
    /// (`layers.{layer}.attn.wq_b`, `layers.{layer}.ffn.shared_experts.gate_up_proj`, ...).
    /// `gate_up_proj` of rank r = rows `[w1 rows of r; w3 rows of r]` (the `.1cw` layout).
    pub fn layer_rank(
        &self,
        layer: usize,
        tp: usize,
        rank: usize,
    ) -> Result<Vec<OfficialDenseTensor>> {
        if tp == 0 || rank >= tp {
            bail!("official dense: bad rank {rank} / tp {tp}");
        }
        let lp = format!("layers.{layer}");
        if !self.has_layer(layer) {
            bail!(
                "official dense source '{}' has no {lp}.attn.wq_a.weight",
                self.path.display()
            );
        }
        let mut out = Vec::with_capacity(12);
        let opt = DSV41_OFFICIAL_FP8_OPT
            .iter()
            .filter(|(src, _, _)| self.store.has(&format!("{lp}.{src}.weight")));
        for &(src, dst, split) in DSV41_OFFICIAL_FP8.iter().chain(opt) {
            let full = self.read_fp8(&format!("{lp}.{src}"))?;
            let w = slice_fp8_block32(&full.codes, &full.scales, full.n, full.k, split, rank, tp)
                .with_context(|| format!("{lp}.{src} [{}, {}] tp={tp}", full.n, full.k))?;
            out.push(OfficialDenseTensor::Fp8 {
                prefix: format!("{lp}.{dst}"),
                split,
                w,
            });
        }
        let w1 = self.read_fp8(&format!("{lp}.ffn.shared_experts.w1"))?;
        let w3 = self.read_fp8(&format!("{lp}.ffn.shared_experts.w3"))?;
        if (w1.n, w1.k) != (w3.n, w3.k) {
            bail!("{lp} shared w1 {:?} != w3 {:?}", (w1.n, w1.k), (w3.n, w3.k));
        }
        let a = slice_fp8_block32(&w1.codes, &w1.scales, w1.n, w1.k, TpSplit::Col, rank, tp)
            .with_context(|| format!("{lp} shared w1 [{}, {}] tp={tp}", w1.n, w1.k))?;
        let b = slice_fp8_block32(&w3.codes, &w3.scales, w3.n, w3.k, TpSplit::Col, rank, tp)?;
        out.push(OfficialDenseTensor::Fp8 {
            prefix: format!("{lp}.ffn.shared_experts.gate_up_proj"),
            split: TpSplit::Col,
            w: Fp8Block32 {
                codes: [a.codes, b.codes].concat(),
                scales: [a.scales, b.scales].concat(),
                n: a.n + b.n,
                k: a.k,
            },
        });
        for &name in DSV41_OFFICIAL_BF16 {
            let key = format!("{lp}.{name}");
            if !self.store.has(&format!("{key}.weight")) {
                continue;
            }
            let (rows, cols, data) = self.read_fp16(&key)?;
            out.push(OfficialDenseTensor::Fp16 {
                prefix: key,
                rows,
                cols,
                data,
            });
        }
        Ok(out)
    }

    /// TP shape check from headers only (no data read): every FP8 tensor of `layer` must split into 32-aligned
    /// rank slices. Returns `(prefix, [n, k], split, rank slice [n, k])` rows.
    pub fn tp_plan(&self, layer: usize, tp: usize) -> Result<Vec<TpPlanRow>> {
        let lp = format!("layers.{layer}");
        let mut rows = Vec::new();
        let gate_up = [
            (
                "ffn.shared_experts.w1",
                "ffn.shared_experts.gate_up_proj(w1)",
                TpSplit::Col,
            ),
            (
                "ffn.shared_experts.w3",
                "ffn.shared_experts.gate_up_proj(w3)",
                TpSplit::Col,
            ),
        ];
        for &(src, dst, split) in DSV41_OFFICIAL_FP8
            .iter()
            .chain(DSV41_OFFICIAL_FP8_OPT)
            .chain(gate_up.iter())
        {
            let Some(s) = self.shape(&format!("{lp}.{src}")) else {
                continue;
            };
            let (n, k) = (s[0], s[1]);
            let (sn, sk) = match split {
                TpSplit::Replicated => (n, k),
                TpSplit::Col => (n / tp, k),
                TpSplit::Row => (n, k / tp),
            };
            let exact = match split {
                TpSplit::Replicated => true,
                TpSplit::Col => n.is_multiple_of(tp),
                TpSplit::Row => k.is_multiple_of(tp),
            };
            if !exact || !sn.is_multiple_of(FP8_BLOCK) || !sk.is_multiple_of(FP8_BLOCK) {
                bail!("{lp}.{src} [{n}, {k}] {split:?} / tp {tp} is not 32-aligned");
            }
            rows.push((format!("{lp}.{dst}"), [n, k], split, [sn, sk]));
        }
        Ok(rows)
    }
}

/// Exact float64 dequantisation of an FP8_BLOCK32 tensor (row-major `[n, k]`).
pub fn dequant_fp8_block32_f64(w: &Fp8Block32) -> Vec<f64> {
    let kb = w.k / FP8_BLOCK;
    let mut out = Vec::with_capacity(w.n * w.k);
    for r in 0..w.n {
        for c in 0..w.k {
            let s = w.scales[(r / FP8_BLOCK) * kb + c / FP8_BLOCK];
            out.push(f64::from(e4m3_to_f32(w.codes[r * w.k + c])) * f64::from(s));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense_requant::e8m0_to_f32;
    use crate::pack_dsv41_layers::{
        Fp8Mode, prepare_rep_fp8_linear_entries, prepare_rep_fp16_entry,
        prepare_sharded_fp8_linear_entries, prepare_shared_expert_fp8_entries,
    };

    struct Lcg(u64);
    impl Lcg {
        fn u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn fp8(&mut self) -> u8 {
            // any finite E4M3 code (0x7F / 0xFF are NaN)
            loop {
                let b = self.u32() as u8;
                if b & 0x7F != 0x7F {
                    return b;
                }
            }
        }
    }

    /// Writes a safetensors file with the given (name, dtype, shape, bytes).
    fn write_st(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dt, shape, b) in tensors {
            hdr.insert(
                name.clone(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + b.len()]}),
            );
            off += b.len();
        }
        let mut h = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(&h);
        for (_, _, _, b) in tensors {
            f.extend_from_slice(b);
        }
        std::fs::write(path, f).unwrap();
    }

    fn fp8_tensor(
        rng: &mut Lcg,
        name: &str,
        n: usize,
        k: usize,
    ) -> [(String, &'static str, Vec<usize>, Vec<u8>); 2] {
        let codes: Vec<u8> = (0..n * k).map(|_| rng.fp8()).collect();
        // E8M0 exponents around 2^-8 .. 2^-4 (plus the 0 code once, which must map to 2^-127)
        let mut sc: Vec<u8> = (0..(n / 32) * (k / 32))
            .map(|_| 119 + (rng.u32() % 5) as u8)
            .collect();
        sc[0] = 0;
        [
            (format!("{name}.weight"), "F8_E4M3", vec![n, k], codes),
            (format!("{name}.scale"), "F8_E8M0", vec![n / 32, k / 32], sc),
        ]
    }

    /// One synthetic layer with the official names and TP4-compatible (but small) shapes.
    fn synth_layer(dir: &Path, layer: usize, with_indexer: bool) {
        let mut rng = Lcg(0x5eed + layer as u64);
        let lp = format!("layers.{layer}");
        let mut t = Vec::new();
        for (name, n, k) in [
            ("attn.wq_a", 64, 128),
            ("attn.wkv", 32, 128),
            ("attn.wq_b", 256, 64),
            ("attn.wo_a", 256, 128),
            ("attn.wo_b", 64, 256),
            ("ffn.shared_experts.w1", 128, 64),
            ("ffn.shared_experts.w3", 128, 64),
            ("ffn.shared_experts.w2", 64, 128),
        ] {
            t.extend(fp8_tensor(&mut rng, &format!("{lp}.{name}"), n, k));
        }
        if with_indexer {
            t.extend(fp8_tensor(
                &mut rng,
                &format!("{lp}.attn.indexer.wq_b"),
                128,
                64,
            ));
            for (name, n, k) in [
                ("attn.indexer.wk", 8, 64),
                ("attn.compressor.wkv", 16, 64),
                ("attn.compressor.wgate", 16, 64),
            ] {
                // BF16 values exactly representable in FP16 (small mantissa, moderate exponent)
                let b: Vec<u8> = (0..n * k)
                    .flat_map(|_| {
                        let v = ((rng.u32() % 255) as f32 - 127.0) / 64.0;
                        ((v.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect();
                t.push((format!("{lp}.{name}.weight"), "BF16", vec![n, k], b));
            }
        }
        write_st(&dir.join(format!("dense_L{layer}.safetensors")), &t);
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "onecat-official-dense-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Per-rank tensors equal the bytes `pack_dsv41` writes for that rank (`.1cw` parity), for tp 1 / 2 / 4.
    #[test]
    fn layer_rank_matches_pack_dsv41_bytes() {
        let dir = tmpdir("pack");
        synth_layer(&dir, 3, true);
        synth_layer(&dir, 4, false);
        let src = OfficialDenseSource::open(&dir).unwrap();
        let st = RawSafetensorsStore::open(&dir).unwrap();
        for layer in [3usize, 4] {
            let lp = format!("layers.{layer}");
            for tp in [1usize, 2, 4] {
                for rank in 0..tp {
                    let got = src.layer_rank(layer, tp, rank).unwrap();
                    let n_expect = if layer == 3 { 11 } else { 7 };
                    assert_eq!(got.len(), n_expect, "layer {layer} tensors");
                    for t in &got {
                        match t {
                            OfficialDenseTensor::Fp8 { prefix, split, w } => {
                                let name = prefix.strip_prefix(&format!("{lp}.")).unwrap();
                                let (codes, scales) = if name == "ffn.shared_experts.gate_up_proj"
                                    || name == "ffn.shared_experts.down_proj"
                                {
                                    let e = prepare_shared_expert_fp8_entries(&st, &lp, &lp, tp)
                                        .unwrap();
                                    let i = if name.ends_with("gate_up_proj") { 0 } else { 2 };
                                    (e[i].per_rank[rank].clone(), f32s(&e[i + 1].per_rank[rank]))
                                } else if *split == TpSplit::Replicated {
                                    let e = prepare_rep_fp8_linear_entries(&st, prefix, prefix)
                                        .unwrap();
                                    (e[0].bytes.clone(), f32s(&e[1].bytes))
                                } else {
                                    let mode = if *split == TpSplit::Col {
                                        Fp8Mode::Col
                                    } else {
                                        Fp8Mode::Row
                                    };
                                    let e = prepare_sharded_fp8_linear_entries(
                                        &st, prefix, prefix, mode, tp,
                                    )
                                    .unwrap();
                                    (e[0].per_rank[rank].clone(), f32s(&e[1].per_rank[rank]))
                                };
                                assert_eq!(w.codes, codes, "{prefix} tp{tp} r{rank} codes");
                                let sb: Vec<u32> = w.scales.iter().map(|s| s.to_bits()).collect();
                                let pb: Vec<u32> = scales.iter().map(|s| s.to_bits()).collect();
                                assert_eq!(sb, pb, "{prefix} tp{tp} r{rank} scales");
                            }
                            OfficialDenseTensor::Fp16 {
                                prefix,
                                rows,
                                cols,
                                data,
                            } => {
                                let e = prepare_rep_fp16_entry(
                                    &st,
                                    &format!("{prefix}.weight"),
                                    String::new(),
                                )
                                .unwrap();
                                let want: Vec<u16> = e
                                    .bytes
                                    .chunks_exact(2)
                                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                    .collect();
                                assert_eq!(*data, want, "{prefix}");
                                assert_eq!(vec![*rows as i64, *cols as i64], e.shape);
                            }
                        }
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Rank slices reassemble the float64 dequantisation of the full official tensor exactly: Col ranks
    /// concatenate rows, Row ranks concatenate columns (so their partial products sum to the full product),
    /// gate_up of rank r = [w1 rows of r; w3 rows of r]. tp 1 / 2 / 4.
    #[test]
    fn tp_slices_reassemble_float64_exactly() {
        let dir = tmpdir("f64");
        synth_layer(&dir, 7, true);
        let src = OfficialDenseSource::open(&dir).unwrap();
        check_layer_vs_f64(&src, 7, &[1, 2, 4]);
        // the E8M0 0 code reached the f32 scales as 2^-127
        let wq = src.read_fp8("layers.7.attn.wq_a").unwrap();
        assert_eq!(wq.scales[0].to_bits(), e8m0_to_f32(0).to_bits());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn check_layer_vs_f64(src: &OfficialDenseSource, layer: usize, tps: &[usize]) {
        let lp = format!("layers.{layer}");
        let full = |name: &str| {
            let w = src.read_fp8(&format!("{lp}.{name}")).unwrap();
            (w.n, w.k, dequant_fp8_block32_f64(&w))
        };
        for &tp in tps {
            let ranks: Vec<_> = (0..tp)
                .map(|r| src.layer_rank(layer, tp, r).unwrap())
                .collect();
            for (i, t0) in ranks[0].iter().enumerate() {
                let OfficialDenseTensor::Fp8 { prefix, split, .. } = t0 else {
                    continue;
                };
                let name = prefix.strip_prefix(&format!("{lp}.")).unwrap();
                let slices: Vec<Vec<f64>> = ranks
                    .iter()
                    .map(|rt| match &rt[i] {
                        OfficialDenseTensor::Fp8 { w, .. } => dequant_fp8_block32_f64(w),
                        _ => unreachable!(),
                    })
                    .collect();
                if name == "ffn.shared_experts.gate_up_proj" {
                    let (n1, k, w1) = full("ffn.shared_experts.w1");
                    let (_, _, w3) = full("ffn.shared_experts.w3");
                    let rows = n1 / tp;
                    for (r, s) in slices.iter().enumerate() {
                        let mut want = w1[r * rows * k..(r + 1) * rows * k].to_vec();
                        want.extend_from_slice(&w3[r * rows * k..(r + 1) * rows * k]);
                        assert!(*s == want, "{prefix} tp{tp} r{r}");
                    }
                    continue;
                }
                let src_name = if name == "ffn.shared_experts.down_proj" {
                    "ffn.shared_experts.w2"
                } else {
                    name
                };
                let (n, k, want) = full(src_name);
                let mut got = vec![f64::NAN; n * k];
                for (r, s) in slices.iter().enumerate() {
                    match split {
                        TpSplit::Replicated => {
                            assert!(*s == want, "{prefix} rep r{r}");
                            got.copy_from_slice(s);
                        }
                        TpSplit::Col => {
                            let rows = n / tp;
                            got[r * rows * k..(r + 1) * rows * k].copy_from_slice(s);
                        }
                        TpSplit::Row => {
                            let cols = k / tp;
                            for row in 0..n {
                                got[row * k + r * cols..row * k + (r + 1) * cols]
                                    .copy_from_slice(&s[row * cols..(row + 1) * cols]);
                            }
                        }
                    }
                }
                assert!(got == want, "{prefix} tp{tp} reassembly");
            }
        }
    }

    #[test]
    fn source_env_parse_and_tp_plan() {
        assert_eq!(
            Dsv41DenseSource::select(None, None).unwrap(),
            Dsv41DenseSource::Mia
        );
        assert_eq!(
            Dsv41DenseSource::select(Some(" MIA "), None).unwrap(),
            Dsv41DenseSource::Mia
        );
        assert_eq!(
            Dsv41DenseSource::select(Some("official"), Some("/x/official-dense")).unwrap(),
            Dsv41DenseSource::Official(PathBuf::from("/x/official-dense"))
        );
        assert!(Dsv41DenseSource::select(Some("official"), None).is_err());
        assert!(Dsv41DenseSource::select(Some("official"), Some(" ")).is_err());
        assert!(Dsv41DenseSource::select(Some("bf16"), Some("/x")).is_err());

        let dir = tmpdir("plan");
        synth_layer(&dir, 2, true);
        let src = OfficialDenseSource::open(&dir).unwrap();
        assert!(src.has_layer(2) && !src.has_layer(5));
        assert!(src.layer_rank(5, 4, 0).is_err());
        assert!(src.layer_rank(2, 4, 4).is_err());
        let plan = src.tp_plan(2, 4).unwrap();
        assert_eq!(plan.len(), 9);
        // tp 8: shared w1 rows 128 / 8 = 16 are not 32-aligned
        assert!(src.tp_plan(2, 8).is_err());
        assert_eq!(plan.iter().filter(|p| p.2 == TpSplit::Row).count(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Real official tensors (`ONECAT_DSV41_OFFICIAL_DENSE_DIR`, e.g. `official-dense/`): TP4 split plan of every
    /// layer found (headers), and bit-exact float64 reassembly of `ONECAT_DSV41_OFFICIAL_TEST_LAYERS`
    /// (default `20`) for tp 4 (+2).
    #[test]
    fn official_dense_real_tp4_vs_f64() {
        let Some(dir) = std::env::var_os(ENV_OFFICIAL_DENSE_DIR) else {
            eprintln!("skip: {ENV_OFFICIAL_DENSE_DIR} not set");
            return;
        };
        let src = OfficialDenseSource::open(Path::new(&dir)).unwrap();
        let mut found = 0;
        for layer in 0..64 {
            if !src.has_layer(layer) {
                continue;
            }
            found += 1;
            for (p, s, split, r) in src.tp_plan(layer, 4).unwrap() {
                println!(
                    "TP4PLAN\t{p}\t{}x{}\t{split:?}\t{}x{}",
                    s[0], s[1], r[0], r[1]
                );
            }
        }
        println!("TP4PLAN\tlayers_found={found}");
        let layers =
            std::env::var("ONECAT_DSV41_OFFICIAL_TEST_LAYERS").unwrap_or_else(|_| "20".into());
        for l in layers
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
        {
            let t0 = std::time::Instant::now();
            check_layer_vs_f64(&src, l, &[4, 2]);
            let r0 = src.layer_rank(l, 4, 0).unwrap();
            let bytes: usize = r0.iter().map(OfficialDenseTensor::device_bytes).sum();
            println!(
                "TP4F64\tlayer={l}\ttensors={}\trank0_device_bytes={bytes}\texact=true\tsecs={:.1}",
                r0.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
}
