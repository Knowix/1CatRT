// SPDX-License-Identifier: Apache-2.0
// 1CatRT — sharded safetensors reader for EXL3 checkpoints: index + header parsing, completeness
// checks (never touches a partially downloaded shard) and bounded `pread` access.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

/// Largest safetensors header we accept (Mia's routed shards carry ~0.45 MiB headers).
pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StDtype {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    I16,
    U16,
    F16,
    Bf16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl StDtype {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "BOOL" => Self::Bool,
            "U8" => Self::U8,
            "I8" => Self::I8,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            "F8_E8M0" => Self::F8E8M0,
            "I16" => Self::I16,
            "U16" => Self::U16,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "I32" => Self::I32,
            "U32" => Self::U32,
            "F32" => Self::F32,
            "I64" => Self::I64,
            "U64" => Self::U64,
            "F64" => Self::F64,
            other => bail!("unsupported safetensors dtype '{other}'"),
        })
    }

    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 | Self::F8E8M0 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

/// One tensor of a sharded checkpoint. `offset` is the absolute byte offset inside the shard file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StTensor {
    pub name: String,
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub offset: u64,
    pub nbytes: u64,
}

impl StTensor {
    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }
}

/// A parsed shard header: tensors with offsets relative to the data section, plus the size the
/// complete file must have (`8 + header_len + max(data end)`).
#[derive(Debug, Clone)]
pub struct ParsedHeader {
    pub header_len: u64,
    pub tensors: Vec<(String, StDtype, Vec<usize>, u64, u64)>,
    pub metadata: BTreeMap<String, String>,
    pub data_len: u64,
}

impl ParsedHeader {
    pub fn expected_file_len(&self) -> u64 {
        8 + self.header_len + self.data_len
    }
}

/// Parses the JSON header of a safetensors file (the bytes after the 8-byte length prefix).
/// Checks dtype x shape == byte length, no overlaps, and that the data section is gap-free.
pub fn parse_header(header: &[u8]) -> Result<ParsedHeader> {
    let root: Value = serde_json::from_slice(header).context("invalid safetensors header JSON")?;
    let obj = root
        .as_object()
        .context("safetensors header must be a JSON object")?;
    let mut tensors = Vec::with_capacity(obj.len());
    let mut metadata = BTreeMap::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            if let Some(m) = v.as_object() {
                for (k, mv) in m {
                    metadata.insert(k.clone(), mv.as_str().unwrap_or_default().to_string());
                }
            }
            continue;
        }
        let dtype = StDtype::parse(
            v.get("dtype")
                .and_then(Value::as_str)
                .with_context(|| format!("'{name}': missing dtype"))?,
        )?;
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .with_context(|| format!("'{name}': missing shape"))?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize))
            .collect::<Option<_>>()
            .with_context(|| format!("'{name}': bad shape"))?;
        let offs = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .with_context(|| format!("'{name}': missing data_offsets"))?;
        ensure!(
            offs.len() == 2,
            "'{name}': data_offsets must have 2 entries"
        );
        let (a, b) = (
            offs[0].as_u64().context("bad offset")?,
            offs[1].as_u64().context("bad offset")?,
        );
        ensure!(b >= a, "'{name}': negative extent");
        let numel = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .with_context(|| format!("'{name}': shape overflow"))?;
        let want = numel
            .checked_mul(dtype.elem_bytes())
            .with_context(|| format!("'{name}': size overflow"))?;
        ensure!(
            b - a == want,
            "'{name}': {dtype:?} {shape:?} needs {want} B but data_offsets span {} B",
            b - a
        );
        tensors.push((name.clone(), dtype, shape, a, b));
    }
    let mut spans: Vec<(u64, u64)> = tensors.iter().map(|t| (t.3, t.4)).collect();
    spans.sort_unstable();
    let mut cursor = 0u64;
    for (a, b) in &spans {
        ensure!(
            *a == cursor,
            "safetensors data section has a gap/overlap at byte {cursor} (next tensor at {a})"
        );
        cursor = *b;
    }
    Ok(ParsedHeader {
        header_len: header.len() as u64,
        tensors,
        metadata,
        data_len: cursor,
    })
}

/// Reads the 8-byte length and the header of a shard file.
pub fn read_header_from_file(file: &File) -> Result<ParsedHeader> {
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)?;
    let n = u64::from_le_bytes(len_buf);
    ensure!(
        n > 1 && n <= MAX_HEADER_BYTES,
        "implausible safetensors header length {n}"
    );
    let mut hdr = vec![0u8; n as usize];
    file.read_exact_at(&mut hdr, 8)?;
    parse_header(&hdr)
}

#[derive(Debug)]
pub struct Shard {
    pub name: String,
    pub path: PathBuf,
    pub file: Option<File>,
    pub file_len: u64,
    pub header_len: u64,
}

/// Why a shard listed in the index was not opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardSkip {
    Missing,
    /// Present but shorter/longer than its header says: still downloading or corrupt.
    Incomplete {
        have: u64,
        want: u64,
    },
}

/// All tensors of an index-described safetensors checkpoint.
#[derive(Debug)]
pub struct ShardedSafetensors {
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    pub tensors: HashMap<String, StTensor>,
    pub order: Vec<String>,
    /// Index entries whose shard was skipped (missing or incomplete).
    pub skipped: BTreeMap<String, ShardSkip>,
    /// Tensor name -> shard, for index entries that live in a skipped shard.
    pub skipped_tensors: BTreeMap<String, String>,
    pub index_total_size: Option<u64>,
}

impl ShardedSafetensors {
    /// Opens `dir/model.safetensors.index.json` and every shard it names. Fails if any shard is
    /// missing or incomplete (the size check uses the shard's own header, so a file still being
    /// written by `curl -C -` is rejected without reading its data).
    pub fn open(dir: &Path) -> Result<Self> {
        let me = Self::open_partial(dir)?;
        if let Some((name, why)) = me.skipped.iter().next() {
            bail!(
                "{}: shard '{name}' is not usable yet ({why:?}); {} of {} shards skipped",
                dir.display(),
                me.skipped.len(),
                me.skipped.len() + me.shards.len()
            );
        }
        Ok(me)
    }

    /// Like [`Self::open`] but keeps going when shards are missing/incomplete (download in
    /// progress); their tensors are absent and listed in `skipped`.
    pub fn open_partial(dir: &Path) -> Result<Self> {
        let idx_path = dir.join("model.safetensors.index.json");
        let raw = std::fs::read(&idx_path)
            .with_context(|| format!("cannot read {}", idx_path.display()))?;
        let idx: Value = serde_json::from_slice(&raw).context("invalid index json")?;
        let wm = idx
            .get("weight_map")
            .and_then(Value::as_object)
            .context("index has no weight_map")?;
        let total = idx
            .get("metadata")
            .and_then(|m| m.get("total_size"))
            .and_then(Value::as_u64);
        let mut shard_names: Vec<String> = wm
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shard_names.sort();
        shard_names.dedup();
        let mut shards = Vec::new();
        let mut skipped = BTreeMap::new();
        let mut headers = Vec::new();
        for name in shard_names {
            let path = dir.join(&name);
            let Ok(file) = File::open(&path) else {
                skipped.insert(name, ShardSkip::Missing);
                continue;
            };
            let file_len = file.metadata()?.len();
            // A file shorter than 8 bytes or with a truncated header is "incomplete".
            let hdr = match read_header_from_file(&file) {
                Ok(h) => h,
                Err(_) => {
                    skipped.insert(
                        name,
                        ShardSkip::Incomplete {
                            have: file_len,
                            want: 0,
                        },
                    );
                    continue;
                }
            };
            if hdr.expected_file_len() != file_len {
                skipped.insert(
                    name,
                    ShardSkip::Incomplete {
                        have: file_len,
                        want: hdr.expected_file_len(),
                    },
                );
                continue;
            }
            headers.push((name.clone(), hdr.clone(), file_len));
            shards.push(Shard {
                name,
                path,
                file: Some(file),
                file_len,
                header_len: hdr.header_len,
            });
        }
        let mut me = Self::assemble(dir, shards, headers, total)?;
        me.skipped_tensors = wm
            .iter()
            .filter_map(|(t, sh)| {
                let sh = sh.as_str()?;
                skipped
                    .contains_key(sh)
                    .then(|| (t.clone(), sh.to_string()))
            })
            .collect();
        me.skipped = skipped;
        me.check_index(wm)?;
        Ok(me)
    }

    /// Builds the inventory from header dumps alone (`(shard name, header JSON, file length)`),
    /// e.g. fetched with HTTP range requests. `read` is unavailable on such an inventory.
    pub fn from_header_dumps(
        dir: &Path,
        dumps: Vec<(String, Vec<u8>, u64)>,
        index_json: Option<&[u8]>,
    ) -> Result<Self> {
        let mut shards = Vec::new();
        let mut headers = Vec::new();
        for (name, bytes, file_len) in dumps {
            let hdr = parse_header(&bytes).with_context(|| format!("shard {name}"))?;
            ensure!(
                hdr.expected_file_len() == file_len,
                "shard {name}: header implies {} B but the file is {file_len} B",
                hdr.expected_file_len()
            );
            shards.push(Shard {
                name: name.clone(),
                path: dir.join(&name),
                file: None,
                file_len,
                header_len: hdr.header_len,
            });
            headers.push((name, hdr, file_len));
        }
        let (wm, total) = match index_json {
            Some(b) => {
                let v: Value = serde_json::from_slice(b)?;
                let total = v
                    .get("metadata")
                    .and_then(|m| m.get("total_size"))
                    .and_then(Value::as_u64);
                (v.get("weight_map").cloned(), total)
            }
            None => (None, None),
        };
        let me = Self::assemble(dir, shards, headers, total)?;
        if let Some(Value::Object(wm)) = wm {
            me.check_index(&wm)?;
        }
        Ok(me)
    }

    fn assemble(
        dir: &Path,
        mut shards: Vec<Shard>,
        mut headers: Vec<(String, ParsedHeader, u64)>,
        total: Option<u64>,
    ) -> Result<Self> {
        shards.sort_by(|a, b| a.name.cmp(&b.name));
        headers.sort_by(|a, b| a.0.cmp(&b.0));
        let mut tensors = HashMap::new();
        let mut order = Vec::new();
        for (si, (name, hdr, _)) in headers.into_iter().enumerate() {
            debug_assert_eq!(shards[si].name, name);
            let base = 8 + hdr.header_len;
            for (tn, dtype, shape, a, b) in hdr.tensors {
                let t = StTensor {
                    name: tn.clone(),
                    dtype,
                    shape,
                    shard: si,
                    offset: base + a,
                    nbytes: b - a,
                };
                if tensors.insert(tn.clone(), t).is_some() {
                    bail!("tensor '{tn}' appears in more than one shard");
                }
                order.push(tn);
            }
        }
        order.sort();
        Ok(Self {
            dir: dir.to_path_buf(),
            shards,
            tensors,
            order,
            skipped: BTreeMap::new(),
            skipped_tensors: BTreeMap::new(),
            index_total_size: total,
        })
    }

    fn check_index(&self, wm: &serde_json::Map<String, Value>) -> Result<()> {
        for (name, shard) in wm {
            let shard = shard.as_str().unwrap_or_default();
            if self.skipped.contains_key(shard) {
                continue;
            }
            let t = self.tensors.get(name).with_context(|| {
                format!("index names '{name}' in {shard} but its header lacks it")
            })?;
            ensure!(
                self.shards[t.shard].name == shard,
                "'{name}': index says {shard}, header found it in {}",
                self.shards[t.shard].name
            );
        }
        ensure!(
            self.tensors.len() <= wm.len(),
            "headers hold {} tensors, index only {}",
            self.tensors.len(),
            wm.len()
        );
        if self.skipped.is_empty()
            && let Some(total) = self.index_total_size
        {
            let sum = self.total_tensor_bytes();
            ensure!(
                sum == total,
                "tensor bytes {sum} != index total_size {total}"
            );
        }
        Ok(())
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.nbytes).sum()
    }

    pub fn get(&self, name: &str) -> Option<&StTensor> {
        self.tensors.get(name)
    }

    pub fn require(&self, name: &str) -> Result<&StTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("tensor '{name}' not found"))
    }

    /// `pread`s `buf.len()` bytes of tensor `t` starting at byte `start` within the tensor.
    pub fn read_at(&self, t: &StTensor, start: u64, buf: &mut [u8]) -> Result<()> {
        ensure!(
            start + buf.len() as u64 <= t.nbytes,
            "read past the end of '{}'",
            t.name
        );
        let f = self.shards[t.shard].file.as_ref().with_context(|| {
            format!(
                "'{}': inventory built from header dumps, shard not open",
                t.name
            )
        })?;
        f.read_exact_at(buf, t.offset + start)
            .with_context(|| format!("pread of '{}' failed", t.name))
    }

    pub fn read_vec(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.require(name)?;
        let mut v = vec![0u8; t.nbytes as usize];
        self.read_at(t, 0, &mut v)?;
        Ok(v)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Serialises a synthetic safetensors file: `(name, dtype, shape, bytes)`.
    pub(crate) fn make_safetensors(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut hdr = serde_json::Map::new();
        let mut off = 0u64;
        for (n, d, s, b) in tensors {
            hdr.insert(
                n.to_string(),
                serde_json::json!({"dtype": d, "shape": s, "data_offsets": [off, off + b.len() as u64]}),
            );
            off += b.len() as u64;
        }
        let h = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        for (_, _, _, b) in tensors {
            out.extend_from_slice(b);
        }
        out
    }

    #[test]
    fn header_parse_checks_sizes_and_gaps() {
        let f = make_safetensors(&[
            ("a", "I16", vec![2, 3], vec![1; 12]),
            ("b", "F16", vec![4], vec![2; 8]),
        ]);
        let n = u64::from_le_bytes(f[..8].try_into().unwrap()) as usize;
        let h = parse_header(&f[8..8 + n]).unwrap();
        assert_eq!(h.data_len, 20);
        assert_eq!(h.expected_file_len(), f.len() as u64);
        // dtype x shape mismatch
        let bad = br#"{"x":{"dtype":"F16","shape":[3],"data_offsets":[0,4]}}"#;
        assert!(parse_header(bad).is_err());
        // gap
        let gap = br#"{"x":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#;
        assert!(parse_header(gap).is_err());
    }

    #[test]
    fn open_rejects_incomplete_shard_without_reading_data() {
        let dir = std::env::temp_dir().join(format!("onecat_exl3_st_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = make_safetensors(&[("t.a", "U8", vec![16], (0..16).collect())]);
        let b = make_safetensors(&[("t.b", "I32", vec![4], vec![7; 16])]);
        std::fs::write(dir.join("s0.safetensors"), &a).unwrap();
        // shard 1 truncated: still "downloading"
        std::fs::write(dir.join("s1.safetensors"), &b[..b.len() - 3]).unwrap();
        let idx = serde_json::json!({"metadata": {"total_size": 32},
            "weight_map": {"t.a": "s0.safetensors", "t.b": "s1.safetensors"}});
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();
        assert!(ShardedSafetensors::open(&dir).is_err());
        let p = ShardedSafetensors::open_partial(&dir).unwrap();
        assert!(matches!(
            p.skipped.get("s1.safetensors"),
            Some(ShardSkip::Incomplete { .. })
        ));
        assert_eq!(p.read_vec("t.a").unwrap(), (0..16).collect::<Vec<u8>>());
        assert!(p.get("t.b").is_none());
        std::fs::write(dir.join("s1.safetensors"), &b).unwrap();
        let full = ShardedSafetensors::open(&dir).unwrap();
        assert_eq!(full.total_tensor_bytes(), 32);
        assert_eq!(full.read_vec("t.b").unwrap(), vec![7; 16]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
