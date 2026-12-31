// SPDX-License-Identifier: Apache-2.0
//! Finds the sm_70 function bodies inside a cubin, or inside the `.nv_fatbin` of a host ELF file.
//!
//! Everything is patched in place, so anything that would make the driver run other code (PTX, a second
//! architecture) or that cannot be edited in place (compression) is an error, not a skip.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};

const EM_CUDA: u16 = 190;
const FATBIN_MAGIC: u32 = 0xba55_ed50;
const KIND_PTX: u16 = 1;
const KIND_ELF: u16 = 2;
const SHT_NOBITS: u32 = 8;
const SHF_EXECINSTR: u64 = 4;

/// Header fields of a cubin that identify the encoding it was assembled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubinVersion {
    pub abi: u8,
    /// `e_version`: CUDA toolkit, 0x80 = 12.8.
    pub toolkit: u32,
    pub flags: u32,
}

/// Toolchains whose sm_70 encoding was checked by hand. A new entry needs the evidence listed in
/// `docs/design/sm70-sass-exempt.md`.
const ALLOWED: &[(&str, CubinVersion)] = &[(
    "V12.8.93",
    CubinVersion {
        abi: 7,
        toolkit: 0x80,
        flags: 0x46_0546,
    },
)];

/// Fails unless this `ptxas` and this cubin header are an allowlisted pair.
pub fn check_allowed(ptxas: &str, v: CubinVersion) -> Result<()> {
    if ALLOWED.contains(&(ptxas, v)) {
        return Ok(());
    }
    let known: Vec<_> = ALLOWED
        .iter()
        .map(|(p, v)| format!("ptxas {p} with {v:x?}"))
        .collect();
    bail!(
        "refusing to patch: ptxas {ptxas} with {v:x?} is not on the allowlist ({})",
        known.join(", ")
    )
}

/// One function body, as a byte range of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub code: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cubin {
    pub version: CubinVersion,
    pub functions: Vec<Function>,
}

fn bytes<const N: usize>(b: &[u8], at: usize) -> Result<[u8; N]> {
    let end = at.checked_add(N).context("offset overflow")?;
    let s = b.get(at..end).context("file is truncated")?;
    Ok(s.try_into()?)
}
fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    bytes(b, at).map(u16::from_le_bytes)
}
fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    bytes(b, at).map(u32::from_le_bytes)
}
fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    bytes(b, at).map(u64::from_le_bytes)
}
fn usize_at(b: &[u8], at: usize) -> Result<usize> {
    Ok(usize::try_from(u64_at(b, at)?)?)
}

struct Section {
    name: String,
    flags: u64,
    data: Range<usize>,
}

fn sections(elf: &[u8]) -> Result<Vec<Section>> {
    ensure!(
        elf.starts_with(b"\x7fELF\x02\x01"),
        "not a little-endian ELF64 file"
    );
    let table = usize_at(elf, 0x28)?;
    let entry = usize::from(u16_at(elf, 0x3a)?);
    let count = usize::from(u16_at(elf, 0x3c)?);
    let strings = usize::from(u16_at(elf, 0x3e)?);
    let header = |i: usize| -> Result<usize> {
        i.checked_mul(entry)
            .and_then(|o| o.checked_add(table))
            .context("bad section table")
    };
    let names = usize_at(elf, header(strings)? + 0x18)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let h = header(i)?;
        let start = usize_at(elf, h + 0x18)?;
        let size = if u32_at(elf, h + 4)? == SHT_NOBITS {
            0
        } else {
            usize_at(elf, h + 0x20)?
        };
        let end = start
            .checked_add(size)
            .filter(|&e| size == 0 || e <= elf.len());
        let name = names
            .checked_add(u32_at(elf, h)? as usize)
            .and_then(|n| elf.get(n..));
        let name = name
            .and_then(|n| n.split(|&c| c == 0).next())
            .context("bad section name")?;
        out.push(Section {
            name: String::from_utf8_lossy(name).into_owned(),
            flags: u64_at(elf, h + 8)?,
            data: start..end.context("section leaves the file")?,
        });
    }
    Ok(out)
}

fn cubin(file: &[u8], at: Range<usize>) -> Result<Cubin> {
    let elf = &file[at.clone()];
    ensure!(u16_at(elf, 0x12)? == EM_CUDA, "embedded ELF is not a cubin");
    let mut functions = Vec::new();
    for s in sections(elf)? {
        let Some(name) = s.name.strip_prefix(".text.") else {
            continue;
        };
        if s.flags & SHF_EXECINSTR == 0 {
            continue;
        }
        ensure!(
            s.data.len().is_multiple_of(16),
            "{name}: code size is not a multiple of 16"
        );
        functions.push(Function {
            name: name.to_owned(),
            code: at.start + s.data.start..at.start + s.data.end,
        });
    }
    Ok(Cubin {
        version: CubinVersion {
            abi: elf[8],
            toolkit: u32_at(elf, 0x14)?,
            flags: u32_at(elf, 0x30)?,
        },
        functions,
    })
}

/// All cubins of `file` in file order.
pub fn cubins(file: &[u8]) -> Result<Vec<Cubin>> {
    if u16_at(file, 0x12)? == EM_CUDA {
        return Ok(vec![cubin(file, 0..file.len())?]);
    }
    let mut out = Vec::new();
    for s in sections(file)?.iter().filter(|s| s.name == ".nv_fatbin") {
        let mut at = s.data.start;
        while at < s.data.end {
            if u32_at(file, at)? == 0 {
                at += 4; // alignment padding between images
                continue;
            }
            ensure!(
                u32_at(file, at)? == FATBIN_MAGIC,
                "bad fatbin magic at {at:#x}"
            );
            let mut entry = at + usize::from(u16_at(file, at + 6)?);
            let end = entry.checked_add(usize_at(file, at + 8)?);
            let end = end
                .filter(|&e| e <= s.data.end)
                .context("fatbin leaves its section")?;
            while entry < end {
                entry = fatbin_entry(file, entry, end, &mut out)?;
            }
            at = end;
        }
    }
    ensure!(!out.is_empty(), "no cubin found");
    Ok(out)
}

/// Parses the entry at `at` and returns the offset of the next one.
fn fatbin_entry(file: &[u8], at: usize, end: usize, out: &mut Vec<Cubin>) -> Result<usize> {
    let start = at
        .checked_add(u32_at(file, at + 4)? as usize)
        .context("bad fatbin entry")?;
    let next = start.checked_add(usize_at(file, at + 8)?);
    let next = next
        .filter(|&n| n > at && n <= end)
        .context("fatbin entry leaves its image")?;
    let compressed = u32_at(file, at + 16)?;
    let arch = u32_at(file, at + 28)?;
    match u16_at(file, at)? {
        KIND_PTX => bail!(
            "file embeds PTX, which the driver may compile instead of the patched code; build for `70-real`"
        ),
        KIND_ELF => {}
        k => bail!("unknown fatbin entry kind {k}"),
    }
    ensure!(
        arch == 70,
        "file embeds an sm_{arch} cubin; only sm_70 is supported"
    );
    ensure!(
        compressed == 0,
        "cubin is compressed; build with `nvcc -no-compress`"
    );
    out.push(cubin(file, start..next)?);
    Ok(next)
}

#[cfg(test)]
#[path = "container_tests.rs"]
mod tests;
