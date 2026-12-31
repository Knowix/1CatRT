// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Engram row storage, concurrent pread and RAM cache.
// Rows are FP8 sidecar rows (`engram-XX.rows`) or GGML Q5_K rows read in place from an
// Engram `.gguf` (`EngramRowCodec`).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail, ensure};
use onecat_plan::model_config::ModelSources;
use onecat_weights::{GgufSource, SourceDtype, WeightSource};
use rayon::prelude::*;

use super::engram_peer::EngramRamPool;
use super::types::EngramRowCodec;

/// Default direct-mapped RAM cache: 2^20 slots per Engram layer.
pub(super) const DSV41_ENGRAM_CACHE_BITS: usize = 20;
const DSV41_ENGRAM_CACHE_BITS_RANGE: std::ops::RangeInclusive<usize> = 10..=28;

/// `ONECAT_ENGRAM_CACHE_BITS` (10..=28, default 20): log2 of the RAM cache slots per
/// Engram layer. One slot holds a row plus an 8-byte key (Q5_K: 184 B, FP8: 272 B).
pub(super) fn engram_cache_bits() -> usize {
    std::env::var("ONECAT_ENGRAM_CACHE_BITS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|b| DSV41_ENGRAM_CACHE_BITS_RANGE.contains(b))
        .unwrap_or(DSV41_ENGRAM_CACHE_BITS)
}

/// Locate Engram sidecars shipped with the pack or model (or their `engram/`
/// subdirectories), with an optional `ONECAT_ENGRAM_DIR` fallback.
pub(super) fn engram_paths(
    sources: &ModelSources,
    layer: usize,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let filename = format!("engram-{layer:02}.rows");
    let model = &sources.model_dir;
    let pack = &sources.pack_dir;
    let mut dirs = [pack, model]
        .into_iter()
        .filter(|p| !p.as_os_str().is_empty())
        .flat_map(|p| [p.to_owned(), p.join("engram")])
        .collect::<Vec<_>>();
    let env_dir = std::env::var_os("ONECAT_ENGRAM_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = env_dir {
        let sub = dir.join("engram");
        dirs.push(dir);
        dirs.push(sub);
    }
    let complete = |dir: &Path| {
        dir.join("engram_hash.safetensors").is_file()
            && dir.join("engram_small.safetensors").is_file()
    };
    let root = dirs
        .iter()
        .find(|p| complete(p.as_path()))
        .with_context(|| {
            format!(
                "DeepSeek layer {layer} requires engram_hash.safetensors and engram_small.safetensors together in {}, {}, or ONECAT_ENGRAM_DIR",
                model.display(),
                pack.display()
            )
        })?
        .clone();
    // A Q5_K set has no rows file: its json points into the Engram .gguf.
    let file = dirs
        .iter()
        .map(|dir| dir.join(&filename))
        .find(|p| p.is_file() || p.with_extension("json").is_file())
        .with_context(|| {
            format!(
                "DeepSeek layer {layer} requires {filename} and its .json metadata in {}, {}, or ONECAT_ENGRAM_DIR",
                model.display(),
                pack.display()
            )
        })?;
    Ok((
        root.join("engram_hash.safetensors"),
        root.join("engram_small.safetensors"),
        file,
    ))
}

/// One layer's Engram rows: the file they are read from, where row 0 starts in it and how
/// each row is stored. FP8 sidecars are a whole `engram-XX.rows` file; Q5_K rows are a
/// slice of a tensor inside the Engram `.gguf`, read in place; split FP8 rows are the base
/// checkpoint's `embed.weight` + `embed.scale` tensors, read in place and joined into the
/// same 264-byte rows.
pub(super) struct EngramRows {
    pub(super) file: Arc<File>,
    pub(super) path: PathBuf,
    pub(super) base: u64,
    pub(super) codec: EngramRowCodec,
    pub(super) row_bias: i32,
    /// Split FP8 layout: the `[rows, 8]` E8M0 scale tensor's offset (codes `[rows, 256]` at
    /// `base`). `None`: whole rows of `row_bytes` at `base`.
    pub(super) scale_base: Option<u64>,
    /// Split FP8 layout with `ONECAT_ENGRAM_FP8_SCALES_RAM=1`: the scale tensor held in RAM
    /// (8 B a row), so a row is one pread instead of two.
    pub(super) scales_ram: Option<Arc<Vec<u8>>>,
}

const FP8_CODE_BYTES: usize = 256;
const FP8_SCALE_BYTES: usize = 8;

impl EngramRows {
    #[inline]
    pub(super) fn row_bytes(&self) -> usize {
        self.codec.row_bytes()
    }

    /// Whole rows of `row_bytes` back to back from `base` (what the RAM slab streams).
    #[inline]
    pub(super) fn is_contiguous(&self) -> bool {
        self.scale_base.is_none()
    }

    /// Reads row `row_id` (`row_bytes` long) into `dst`.
    #[inline]
    pub(super) fn read_row(&self, row_id: u64, dst: &mut [u8]) -> std::io::Result<()> {
        let Some(scale_base) = self.scale_base else {
            return self
                .file
                .read_exact_at(dst, self.base + row_id * self.row_bytes() as u64);
        };
        let (codes, scales) = dst.split_at_mut(FP8_CODE_BYTES);
        self.file
            .read_exact_at(codes, self.base + row_id * FP8_CODE_BYTES as u64)?;
        match &self.scales_ram {
            Some(ram) => {
                let at = row_id as usize * FP8_SCALE_BYTES;
                scales.copy_from_slice(&ram[at..at + FP8_SCALE_BYTES]);
                Ok(())
            }
            None => self
                .file
                .read_exact_at(scales, scale_base + row_id * FP8_SCALE_BYTES as u64),
        }
    }
}

/// Opens the rows `engram-XX.json` (next to `path`) describes. Without `codec` it is an FP8
/// sidecar: `path` itself holds `rows` x 264 B. `codec: "q5_k"` points into an Engram
/// `.gguf`: `file` (absolute, or relative to the json), `offset` (absolute byte offset of
/// the layer's row 0), `rows`, `row_bytes: 176`, `row_bias: 0` (or absent), optionally
/// `tensor` + `tensor_row0` (its GGUF tensor and the layer's first row in it, checked
/// against the GGUF header).
pub(super) fn open_engram_rows(path: &Path, layer: usize, rows: u64) -> Result<EngramRows> {
    let metadata = path.with_extension("json");
    let raw = std::fs::read(&metadata)
        .with_context(|| format!("missing Engram row metadata {}", metadata.display()))?;
    let meta: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("invalid {}", metadata.display()))?;
    let codec = EngramRowCodec::from_meta(meta["codec"].as_str())
        .with_context(|| format!("invalid {}", metadata.display()))?;
    let row_bytes = codec.row_bytes();
    let split = meta["layout"].as_str() == Some("split");
    ensure!(
        !split || codec == EngramRowCodec::Fp8Rows264,
        "Engram layer {layer}: only FP8 rows come split, check {}",
        metadata.display()
    );
    let in_place = split || codec == EngramRowCodec::Q5K176;
    let (file_path, base) = match in_place {
        false => (path.to_path_buf(), 0),
        true => {
            let file = meta["file"]
                .as_str()
                .map(PathBuf::from)
                .with_context(|| format!("missing file in {}", metadata.display()))?;
            let file = match metadata.parent() {
                Some(dir) if file.is_relative() => dir.join(file),
                _ => file,
            };
            let offset = meta["offset"]
                .as_u64()
                .with_context(|| format!("missing or invalid offset in {}", metadata.display()))?;
            (file, offset)
        }
    };
    let file =
        File::open(&file_path).with_context(|| format!("cannot open {}", file_path.display()))?;
    let len = file.metadata()?.len();
    let end = rows
        .checked_mul(row_bytes as u64)
        .and_then(|n| n.checked_add(base));
    let scale_base = if split {
        Some(meta["scale_offset"].as_u64().with_context(|| {
            format!("missing or invalid scale_offset in {}", metadata.display())
        })?)
    } else {
        None
    };
    let fits = match scale_base {
        // codes [rows, 256] at base, scales [rows, 8] at scale_base, both inside the file
        Some(sb) => [(base, FP8_CODE_BYTES), (sb, FP8_SCALE_BYTES)]
            .iter()
            .all(|&(at, w)| {
                rows.checked_mul(w as u64)
                    .and_then(|n| n.checked_add(at))
                    .is_some_and(|e| e <= len)
            }),
        None if in_place => end.is_some_and(|e| e <= len),
        None => end == Some(len),
    };
    if meta["layer"] != layer || meta["row_bytes"] != row_bytes || meta["rows"] != rows || !fits {
        bail!(
            "Engram layer {layer} needs {rows} rows of {row_bytes} bytes, check {} and {}",
            file_path.display(),
            metadata.display()
        );
    }
    if let (Some(sb), Some(tensor), Some(scale)) = (
        scale_base,
        meta["tensor"].as_str(),
        meta["scale_tensor"].as_str(),
    ) {
        check_safetensors_rows(
            &file_path,
            [
                (tensor, base, "F8_E4M3", FP8_CODE_BYTES),
                (scale, sb, "F8_E8M0", FP8_SCALE_BYTES),
            ],
            rows,
        )
        .with_context(|| {
            format!(
                "{} does not match {}",
                metadata.display(),
                file_path.display()
            )
        })?;
    } else if let (None, Some(tensor)) = (scale_base, meta["tensor"].as_str()) {
        let row0 = meta["tensor_row0"].as_u64().unwrap_or(0);
        check_gguf_rows(&file_path, tensor, base, rows, row0).with_context(|| {
            format!(
                "{} does not match {}",
                metadata.display(),
                file_path.display()
            )
        })?;
    }
    let row_bias = match (codec, meta.get("row_bias")) {
        (EngramRowCodec::Q5K176, None) => 0,
        (_, bias) => bias
            .and_then(serde_json::Value::as_i64)
            .and_then(|n| i32::try_from(n).ok())
            .with_context(|| format!("missing or invalid row_bias in {}", metadata.display()))?,
    };
    // Q5_K rows decode to their true values (|v| < 6 on the 1214 table, well inside FP16).
    ensure!(
        codec == EngramRowCodec::Fp8Rows264 || row_bias == 0,
        "Engram layer {layer}: {codec:?} rows take no row_bias (got {row_bias}) in {}",
        metadata.display()
    );
    let scales_ram = match scale_base {
        Some(sb) if env_flag("ONECAT_ENGRAM_FP8_SCALES_RAM") => {
            let mut ram = vec![0u8; rows as usize * FP8_SCALE_BYTES];
            for (i, chunk) in ram.chunks_mut(64 << 20).enumerate() {
                file.read_exact_at(chunk, sb + (i as u64) * (64 << 20))?;
            }
            Some(Arc::new(ram))
        }
        _ => None,
    };
    Ok(EngramRows {
        file: Arc::new(file),
        path: file_path,
        base,
        codec,
        row_bias,
        scale_base,
        scales_ram,
    })
}

fn env_flag(key: &str) -> bool {
    std::env::var(key).is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
}

/// The safetensors tensors named in a split json: each `(name, offset, dtype, width)` must be
/// a `[rows, width]` tensor of that dtype whose data starts at that absolute file offset.
fn check_safetensors_rows(
    file: &Path,
    tensors: [(&str, u64, &str, usize); 2],
    rows: u64,
) -> Result<()> {
    let f = File::open(file)?;
    let mut len8 = [0u8; 8];
    f.read_exact_at(&mut len8, 0)?;
    let n = u64::from_le_bytes(len8);
    ensure!(n < (100 << 20), "implausible safetensors header length {n}");
    let mut raw = vec![0u8; n as usize];
    f.read_exact_at(&mut raw, 8)?;
    let header: serde_json::Value = serde_json::from_slice(&raw)?;
    for (name, at, dtype, width) in tensors {
        let t = &header[name];
        let start = t["data_offsets"][0].as_u64().map(|o| 8 + n + o);
        ensure!(
            t["dtype"] == dtype
                && t["shape"] == serde_json::json!([rows, width])
                && start == Some(at),
            "{name} is {} {} at {start:?}, expected {dtype} [{rows}, {width}] at byte {at}",
            t["dtype"],
            t["shape"]
        );
    }
    Ok(())
}

/// The GGUF tensor named in the json must be a Q5_K `[total, 256]` table whose row `row0`
/// starts at `base`, with `row0 + rows <= total`. Only the one file is opened (the Engram
/// table may be one shard of a split whose other shards are not on disk).
fn check_gguf_rows(file: &Path, tensor: &str, base: u64, rows: u64, row0: u64) -> Result<()> {
    let src = GgufSource::open_file(file)?;
    let meta = src
        .meta(tensor)
        .with_context(|| format!("no tensor {tensor}"))?;
    let (_, offset) = src
        .tensor_file_offset(tensor)
        .with_context(|| format!("no tensor {tensor}"))?;
    let row_bytes = EngramRowCodec::Q5K176.row_bytes() as u64;
    let total = meta.shape.first().copied().unwrap_or(0) as u64;
    ensure!(
        meta.dtype == SourceDtype::Q5_K
            && meta.shape.len() == 2
            && meta.shape[1] == 256
            && row0.checked_add(rows).is_some_and(|e| e <= total)
            && row0
                .checked_mul(row_bytes)
                .and_then(|b| b.checked_add(offset))
                == Some(base),
        "{tensor} is {} {:?} at byte {offset}, expected Q5_K [>= {row0} + {rows}, 256] with row {row0} at byte {base}",
        meta.dtype.as_str(),
        meta.shape
    );
    Ok(())
}

// Keep the CPU pool local to the stage. Each batch borrows its own buffers
// until all reads finish, including when another batch is submitted concurrently.
pub(super) struct EngramPreadPool(rayon::ThreadPool);

impl EngramPreadPool {
    pub(super) fn new(n_threads: usize) -> Result<Self> {
        Ok(Self(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .thread_name(|tid| format!("engram-pread-{tid}"))
                .build()?,
        ))
    }

    pub(super) fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        self.0.spawn(job);
    }

    pub(super) fn read_rows(
        &self,
        rows: &EngramRows,
        row_ids: &[u64],
        raw: &mut [u8],
    ) -> Result<()> {
        let rb = rows.row_bytes();
        let read = |(dst, &id): (&mut [u8], &u64)| rows.read_row(id, dst);
        if row_ids.len() <= 4 {
            raw.chunks_mut(rb).zip(row_ids).try_for_each(read)?;
        } else {
            self.0
                .install(|| raw.par_chunks_mut(rb).zip(row_ids).try_for_each(read))?;
        }
        Ok(())
    }
}

pub(super) struct EngramRowRamCache {
    keys: Vec<u64>,
    data: Vec<u8>, // [(1 << bits) * row_bytes]
    row_bytes: usize,
    bits: usize,
}

impl EngramRowRamCache {
    pub(super) fn new(row_bytes: usize, bits: usize) -> Self {
        let slots = 1usize << bits;
        Self {
            keys: vec![u64::MAX; slots],
            data: vec![0u8; slots * row_bytes],
            row_bytes,
            bits,
        }
    }

    #[inline]
    fn slot(&self, row_id: u64) -> usize {
        (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - self.bits)) as usize
    }

    #[inline]
    pub(super) fn get(&self, row_id: u64) -> Option<&[u8]> {
        let s = self.slot(row_id);
        if self.keys[s] == row_id {
            let off = s * self.row_bytes;
            Some(&self.data[off..off + self.row_bytes])
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn put(&mut self, row_id: u64, bytes: &[u8]) {
        let s = self.slot(row_id);
        self.keys[s] = row_id;
        let off = s * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(bytes);
    }
}

pub(super) fn fill_engram_rows_cached(
    pread_pool: &EngramPreadPool,
    ram_cache_mu: &Mutex<EngramRowRamCache>,
    ram_pool: &EngramRamPool,
    rows: &EngramRows,
    row_ids: &[u64],
    dst: &mut [u8],
) -> Result<()> {
    let rb = rows.row_bytes();
    let active_rows = row_ids.len();
    let active_bytes = active_rows * rb;
    if dst.len() > active_bytes {
        dst[active_bytes..].fill(0);
    }
    if active_rows == 0 {
        return Ok(());
    }

    let local_slab = ram_pool.local_slab.as_deref();

    // Fast path (steady-state 100% RAM + IB peer): overlap parallel 16-thread local RAM gather
    // directly into `dst` with 4-stripe parallel IB peer fetch for `rid >= split_row`!
    // Keep decode/verify batches (`active_rows < 4096`, incl. C=32 M=48 = 1152 rows) on the
    // 264 MB `ram_cache` path so hot peer rows avoid repeated IB RTT stalls.
    if active_rows >= 4096
        && let Some(slab) = local_slab
        && let Some(peer) = ram_pool.peer.as_deref()
        && slab.is_fully_loaded()
        && slab.covers_range(0, peer.split_row)
    {
        let split_row = peer.split_row;
        let dst_active = &mut dst[..active_bytes];
        let (_, (peer_ids, peer_refs, mut peer_raw, peer_misses)) = pread_pool.0.join(
            || {
                dst_active
                    .par_chunks_mut(rb)
                    .zip(row_ids.par_iter())
                    .for_each(|(out, &rid)| {
                        if rid < split_row
                            && let Some(hit) = slab.get_row(rid)
                        {
                            out.copy_from_slice(hit);
                        }
                    });
            },
            || {
                let mut peer_map: HashMap<u64, usize> = HashMap::with_capacity(active_rows / 2);
                let mut peer_ids: Vec<u64> = Vec::with_capacity(active_rows / 2);
                let mut peer_refs: Vec<(usize, usize)> = Vec::with_capacity(active_rows / 2);
                for (idx, &rid) in row_ids.iter().enumerate() {
                    if rid >= split_row {
                        let u_idx = match peer_map.entry(rid) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let id = peer_ids.len();
                                e.insert(id);
                                peer_ids.push(rid);
                                id
                            }
                        };
                        peer_refs.push((idx, u_idx));
                    }
                }
                let mut peer_raw = vec![0u8; peer_ids.len() * rb];
                let peer_misses = if peer_ids.is_empty() {
                    Vec::new()
                } else {
                    peer.fetch_rows(&peer_ids, &mut peer_raw)
                };
                (peer_ids, peer_refs, peer_raw, peer_misses)
            },
        );
        if !peer_misses.is_empty() {
            let mut disk_pos: Vec<(usize, u64)> = peer_misses
                .into_iter()
                .map(|p_idx| (p_idx, peer_ids[p_idx]))
                .collect();
            disk_pos.sort_unstable_by_key(|&(_, rid)| rid);
            let sorted_ids: Vec<u64> = disk_pos.iter().map(|&(_, rid)| rid).collect();
            let mut disk_raw = vec![0u8; sorted_ids.len() * rb];
            pread_pool.read_rows(rows, &sorted_ids, &mut disk_raw)?;
            for (d_idx, &(p_idx, _)) in disk_pos.iter().enumerate() {
                let src_off = d_idx * rb;
                let dst_off = p_idx * rb;
                peer_raw[dst_off..dst_off + rb].copy_from_slice(&disk_raw[src_off..src_off + rb]);
            }
        }
        for &(dst_idx, p_idx) in &peer_refs {
            let src_off = p_idx * rb;
            let dst_off = dst_idx * rb;
            dst_active[dst_off..dst_off + rb].copy_from_slice(&peer_raw[src_off..src_off + rb]);
        }
        return Ok(());
    }

    // 1. Tier 0 (wait-free local 44 GiB RAM slab) -> Tier 1 (1M direct-mapped gap cache),
    //    deduplicating remaining unique misses.
    let mut miss_positions: Vec<(usize, u64)> = Vec::new();
    let mut unique_map: HashMap<u64, usize> = HashMap::new();
    let mut unique_ids: Vec<u64> = Vec::new();
    {
        let cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (idx, &rid) in row_ids.iter().enumerate() {
            if let Some(slab) = local_slab
                && let Some(hit) = slab.get_row(rid)
            {
                let off = idx * rb;
                dst[off..off + rb].copy_from_slice(hit);
            } else if let Some(hit) = cache.get(rid) {
                let off = idx * rb;
                dst[off..off + rb].copy_from_slice(hit);
            } else {
                miss_positions.push((idx, rid));
                if let std::collections::hash_map::Entry::Vacant(e) = unique_map.entry(rid) {
                    e.insert(unique_ids.len());
                    unique_ids.push(rid);
                }
            }
        }
    }

    if unique_ids.is_empty() {
        return Ok(());
    }

    // 2. Split unique misses into Tier 2 (remote IB peer RAM slab) and Tier 3 (disk pread).
    let mut miss_raw = vec![0u8; unique_ids.len() * rb];
    let mut disk_pos: Vec<(usize, u64)> = Vec::new();
    let mut peer_pos: Vec<usize> = Vec::new();
    let mut peer_ids: Vec<u64> = Vec::new();

    if let Some(peer) = ram_pool.peer.as_deref() {
        for (u_idx, &rid) in unique_ids.iter().enumerate() {
            if rid >= peer.split_row {
                peer_pos.push(u_idx);
                peer_ids.push(rid);
            } else {
                disk_pos.push((u_idx, rid));
            }
        }
        if !peer_ids.is_empty() {
            let mut peer_raw = vec![0u8; peer_ids.len() * rb];
            let peer_misses = peer.fetch_rows(&peer_ids, &mut peer_raw);
            let mut miss_iter = peer_misses.iter().copied().peekable();
            let mut cache = ram_cache_mu
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
            for (p_idx, &u_idx) in peer_pos.iter().enumerate() {
                if miss_iter.peek().copied() == Some(p_idx) {
                    miss_iter.next();
                    disk_pos.push((u_idx, peer_ids[p_idx]));
                } else {
                    let src_off = p_idx * rb;
                    let row_bytes = &peer_raw[src_off..src_off + rb];
                    cache.put(peer_ids[p_idx], row_bytes);
                    let dst_off = u_idx * rb;
                    miss_raw[dst_off..dst_off + rb].copy_from_slice(row_bytes);
                }
            }
        }
    } else {
        disk_pos.reserve(unique_ids.len());
        for (u_idx, &rid) in unique_ids.iter().enumerate() {
            disk_pos.push((u_idx, rid));
        }
    }

    // 3. Tier 3: Sort remaining disk misses ascending for optimal OS/SSD read-ahead, then
    //    populate Tier 1 RAM cache ONLY with disk-read rows (reserving it for the ~6% gap!).
    if !disk_pos.is_empty() {
        disk_pos.sort_unstable_by_key(|&(_, rid)| rid);
        let sorted_ids: Vec<u64> = disk_pos.iter().map(|&(_, rid)| rid).collect();
        let mut disk_raw = vec![0u8; sorted_ids.len() * rb];
        pread_pool.read_rows(rows, &sorted_ids, &mut disk_raw)?;
        let mut cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (d_idx, &(u_idx, rid)) in disk_pos.iter().enumerate() {
            let src_off = d_idx * rb;
            let row_bytes = &disk_raw[src_off..src_off + rb];
            cache.put(rid, row_bytes);
            let dst_off = u_idx * rb;
            miss_raw[dst_off..dst_off + rb].copy_from_slice(row_bytes);
        }
    }

    // 4. Scatter resolved rows into destination buffer.
    for &(dst_idx, rid) in &miss_positions {
        let u_idx = unique_map[&rid];
        let src_off = u_idx * rb;
        let dst_off = dst_idx * rb;
        dst[dst_off..dst_off + rb].copy_from_slice(&miss_raw[src_off..src_off + rb]);
    }
    Ok(())
}
