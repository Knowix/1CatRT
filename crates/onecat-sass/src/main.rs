// SPDX-License-Identifier: Apache-2.0
//! `onecat-sass` — opt-in patcher for sm_70 SASS control codes. See `docs/design/sm70-sass-exempt.md`.

mod container;
mod ctrl;
mod place;
#[cfg(test)]
mod testdata;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use serde_json::{Value, json};

use container::{check_allowed, cubins};
use ctrl::{CTRL_LSB, INST_BYTES, Inst, PATCHABLE_HI};
use place::{Barriers, place_exempt};

#[derive(Parser)]
#[command(name = "onecat-sass", version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Write a copy of INPUT (host library, executable or cubin) with `exempt` marks after barriers.
    Exempt {
        input: PathBuf,
        output: PathBuf,
        /// The `ptxas` that assembled INPUT. Its version must be on the allowlist.
        #[arg(long)]
        ptxas: PathBuf,
        #[arg(long, value_enum, default_value = "deferred")]
        barriers: Barriers,
        /// Per-kernel report.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Fail unless PATCHED differs from ORIGINAL only in the mark and yield bits of instructions.
    Diff { original: PathBuf, patched: PathBuf },
    /// Hardware probe only: turn `BAR.SYNC` into `BAR.SYNC.DEFER_BLOCKING`. Changes an opcode bit, so
    /// `diff` rejects the result, and refuses any file with a function not named `sass_probe_*`.
    DeferProbe { input: PathBuf, output: PathBuf },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Exempt {
            input,
            output,
            ptxas,
            barriers,
            json,
        } => {
            let version = ptxas_version(&ptxas)?;
            let mut file = read(&input)?;
            let report = exempt(&mut file, &version, barriers)?;
            write_like(&input, &output, &file)?;
            println!(
                "[onecat-sass] {}: functions={} patched={} barriers={}/{} exempt={} {}",
                output.display(),
                report["functions"],
                report["patched_functions"],
                report["barriers_walked"],
                report["barriers_total"],
                report["exempt_total"],
                report["exempt_by_opcode"],
            );
            if let Some(p) = json {
                fs::write(&p, serde_json::to_string_pretty(&report)? + "\n")
                    .with_context(|| format!("writing {}", p.display()))?;
            }
        }
        Cmd::Diff { original, patched } => {
            let n = diff(&read(&original)?, &read(&patched)?)?;
            println!(
                "[onecat-sass] diff: {n} instructions differ, all only in bits 124:122 and 109"
            );
        }
        Cmd::DeferProbe { input, output } => {
            let mut file = read(&input)?;
            let n = defer_probe(&mut file)?;
            write_like(&input, &output, &file)?;
            println!("[onecat-sass] defer-probe: {n} barriers rewritten");
        }
    }
    Ok(())
}

fn read(p: &Path) -> Result<Vec<u8>> {
    fs::read(p).with_context(|| format!("reading {}", p.display()))
}

/// Writes `data` with the permissions of `input`. Replaces the file, never truncates one in use.
fn write_like(input: &Path, output: &Path, data: &[u8]) -> Result<()> {
    let tmp = output.with_extension("sass-tmp");
    fs::write(&tmp, data).with_context(|| format!("writing {}", tmp.display()))?;
    fs::set_permissions(&tmp, fs::metadata(input)?.permissions())?;
    fs::rename(&tmp, output).with_context(|| format!("writing {}", output.display()))
}

/// `V12.8.93` out of `ptxas --version`.
fn ptxas_version(ptxas: &Path) -> Result<String> {
    let out = Command::new(ptxas).arg("--version").output();
    let out = out.with_context(|| format!("running {}", ptxas.display()))?;
    ensure!(out.status.success(), "{} --version failed", ptxas.display());
    parse_ptxas_version(&String::from_utf8_lossy(&out.stdout))
}

fn parse_ptxas_version(text: &str) -> Result<String> {
    let v = text
        .split([',', '\n'])
        .map(str::trim)
        .find(|w| w.starts_with('V'));
    Ok(v.context("no version in the ptxas output")?.to_owned())
}

fn load(b: &[u8]) -> Vec<Inst> {
    b.as_chunks::<INST_BYTES>()
        .0
        .iter()
        .map(Inst::decode)
        .collect()
}

fn store(b: &mut [u8], code: &[Inst]) {
    for (d, i) in b.as_chunks_mut::<INST_BYTES>().0.iter_mut().zip(code) {
        *d = i.encode();
    }
}

/// Patches `file` in place. Nothing is written unless every cubin passes the allowlist.
fn exempt(file: &mut [u8], ptxas: &str, which: Barriers) -> Result<Value> {
    let found = cubins(file)?;
    for c in &found {
        check_allowed(ptxas, c.version)?;
    }
    let mut kernels = Vec::new();
    let mut by_opcode: BTreeMap<&str, usize> = BTreeMap::new();
    let (mut functions, mut walked, mut total) = (0, 0, 0);
    for f in found.iter().flat_map(|c| &c.functions) {
        let mut code = load(&file[f.code.clone()]);
        let p = place_exempt(&mut code, which);
        functions += 1;
        walked += p.barriers;
        total += p.barriers_total;
        if p.total() == 0 {
            continue;
        }
        store(&mut file[f.code.clone()], &code);
        for (op, n) in &p.marks {
            *by_opcode.entry(op).or_default() += n;
        }
        kernels.push(json!({
            "name": f.name, "instructions": code.len(), "barriers": p.barriers,
            "exempt": p.total(), "by_opcode": p.marks,
        }));
    }
    Ok(json!({
        "ptxas": ptxas,
        "cubins": found.len(),
        "functions": functions,
        "patched_functions": kernels.len(),
        "barriers_total": total,
        "barriers_walked": walked,
        "exempt_total": by_opcode.values().sum::<usize>(),
        "exempt_by_opcode": by_opcode,
        "kernels": kernels,
    }))
}

/// Number of changed instructions. Any byte that differs outside the patchable bits is an error.
fn diff(a: &[u8], b: &[u8]) -> Result<usize> {
    ensure!(
        a.len() == b.len(),
        "file sizes differ: {} and {}",
        a.len(),
        b.len()
    );
    let found = cubins(a)?;
    ensure!(
        found == cubins(b)?,
        "the files hold different cubins or functions"
    );
    let mut rest = b.to_vec();
    let mut changed = 0;
    for f in found.iter().flat_map(|c| &c.functions) {
        let (x, y) = (load(&a[f.code.clone()]), load(&b[f.code.clone()]));
        for (n, (i, j)) in x.iter().zip(&y).enumerate() {
            if i.lo != j.lo || (i.hi ^ j.hi) & !PATCHABLE_HI != 0 {
                bail!(
                    "{} at {:#x}: bits below {CTRL_LSB} or other control bits changed",
                    f.name,
                    n * INST_BYTES
                );
            }
            changed += usize::from(i != j);
        }
        rest[f.code.clone()].copy_from_slice(&a[f.code.clone()]);
    }
    ensure!(rest == a, "bytes outside the function bodies differ");
    Ok(changed)
}

fn defer_probe(file: &mut [u8]) -> Result<usize> {
    let found = cubins(file)?;
    let all = || found.iter().flat_map(|c| &c.functions);
    if let Some(f) = all().find(|f| !f.name.contains("sass_probe_")) {
        bail!("{} is not a probe kernel", f.name);
    }
    let mut n = 0;
    for f in all() {
        let mut code = load(&file[f.code.clone()]);
        for i in &mut code {
            if place::is_plain_barrier(*i) {
                i.hi |= 1 << 16;
                n += 1;
            }
        }
        store(&mut file[f.code.clone()], &code);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testdata::{ELF_FLAGS, fatbin_host, make_cubin};

    fn library(name: &str, toolkit: u32) -> Vec<u8> {
        // BAR.SYNC.DEFER_BLOCKING, S2R, LDS, BAR.SYNC, MUFU, STS
        let words: [(u64, u64); 6] = [
            (0x7b1d, 0x000f_e200_0001_0000),
            (0x7919, 0x000e_2400_0000_2500),
            (0x7984, 0x000e_2400_0000_1a00),
            (0x7b1d, 0x000f_ea00_0000_0000),
            (0x7308, 0x000e_2200_0000_1000),
            (0x7388, 0x0003_e400_0000_0800),
        ];
        let code: Vec<u8> = words
            .iter()
            .flat_map(|&(lo, hi)| Inst { lo, hi }.encode())
            .collect();
        let c = make_cubin(toolkit, ELF_FLAGS, &[(name, &code)]);
        fatbin_host(&[(2, 70, 0, &c)])
    }

    #[test]
    fn patching_is_deterministic_and_passes_the_diff() {
        let base = library("k", 0x80);
        let (mut a, mut b) = (base.clone(), base.clone());
        let r = exempt(&mut a, "V12.8.93", Barriers::Deferred).unwrap();
        assert_eq!(r, exempt(&mut b, "V12.8.93", Barriers::Deferred).unwrap());
        assert_eq!(a, b);
        assert_eq!(r["exempt_by_opcode"], json!({"S2R": 1}));
        assert_eq!(
            (&r["barriers_walked"], &r["barriers_total"]),
            (&json!(1), &json!(2))
        );
        assert_eq!(diff(&base, &a).unwrap(), 1);
        let once = a.clone();
        exempt(&mut a, "V12.8.93", Barriers::Deferred).unwrap();
        assert_eq!(a, once);
    }

    #[test]
    fn unknown_versions_leave_the_file_untouched() {
        for (toolkit, ptxas) in [(0x82, "V12.8.93"), (0x80, "V13.0.48")] {
            let base = library("k", toolkit);
            let mut f = base.clone();
            assert!(exempt(&mut f, ptxas, Barriers::All).is_err());
            assert_eq!(f, base);
        }
    }

    #[test]
    fn diff_rejects_any_other_change() {
        let base = library("k", 0x80);
        for at in 0..base.len() {
            let mut f = base.clone();
            f[at] ^= 1; // bit 0 of a byte is never a patchable bit
            assert!(diff(&base, &f).is_err(), "byte {at:#x}");
        }
    }

    #[test]
    fn the_defer_rewrite_is_for_probe_kernels_only() {
        assert!(defer_probe(&mut library("k", 0x80)).is_err());
        let base = library("_Z14sass_probe_alu", 0x80);
        let mut f = base.clone();
        assert_eq!(defer_probe(&mut f).unwrap(), 1);
        assert!(diff(&base, &f).is_err());
    }

    #[test]
    fn reads_the_ptxas_version_line() {
        let t = "ptxas: NVIDIA (R) Ptx optimizing assembler\nCuda compilation tools, release 12.8, V12.8.93\nBuild cuda_12.8.r12.8/compiler.35583870_0\n";
        assert_eq!(parse_ptxas_version(t).unwrap(), "V12.8.93");
        assert!(parse_ptxas_version("nothing").is_err());
    }
}
