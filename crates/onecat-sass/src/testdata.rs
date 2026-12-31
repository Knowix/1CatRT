// SPDX-License-Identifier: Apache-2.0
//! Minimal synthetic cubins and host libraries for the unit tests.

/// `e_flags` of an sm_70 cubin from ptxas 12.8.93.
pub const ELF_FLAGS: u32 = 0x46_0546;

/// ELF64 with the given sections `(name, flags, data)` behind a null section and before `.shstrtab`.
fn elf(machine: u16, version: u32, flags: u32, sections: &[(String, u64, &[u8])]) -> Vec<u8> {
    let mut b = vec![0u8; 64];
    b[..9].copy_from_slice(b"\x7fELF\x02\x01\x01\x33\x07");
    b[0x12..0x14].copy_from_slice(&machine.to_le_bytes());
    b[0x14..0x18].copy_from_slice(&version.to_le_bytes());
    b[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
    let mut names = vec![0u8];
    let mut heads = vec![[0u8; 64]];
    let mut add = |name: &str, flags: u64, data: Option<&[u8]>, b: &mut Vec<u8>| {
        let mut h = [0u8; 64];
        h[..4].copy_from_slice(&(names.len() as u32).to_le_bytes());
        names.extend(name.as_bytes());
        names.push(0);
        let data = data.unwrap_or(&names);
        h[4..8].copy_from_slice(&1u32.to_le_bytes());
        h[8..16].copy_from_slice(&flags.to_le_bytes());
        h[0x18..0x20].copy_from_slice(&(b.len() as u64).to_le_bytes());
        h[0x20..0x28].copy_from_slice(&(data.len() as u64).to_le_bytes());
        b.extend(data);
        b.resize(b.len().next_multiple_of(8), 0);
        heads.push(h);
    };
    for (n, f, d) in sections {
        add(n, *f, Some(d), &mut b);
    }
    add(".shstrtab", 0, None, &mut b);
    let table = b.len() as u64;
    b[0x28..0x30].copy_from_slice(&table.to_le_bytes());
    b[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
    b[0x3c..0x3e].copy_from_slice(&(heads.len() as u16).to_le_bytes());
    b[0x3e..0x40].copy_from_slice(&(heads.len() as u16 - 1).to_le_bytes());
    b.extend(heads.concat());
    b
}

pub fn make_cubin(version: u32, flags: u32, functions: &[(&str, &[u8])]) -> Vec<u8> {
    let s: Vec<_> = functions
        .iter()
        .map(|(n, c)| (format!(".text.{n}"), 6, *c))
        .collect();
    elf(190, version, flags, &s)
}

/// Host library with one fatbin image of entries `(kind, arch, compressed size, payload)`.
pub fn fatbin_host(entries: &[(u16, u32, u32, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (kind, arch, compressed, data) in entries {
        let mut h = [0u8; 64];
        h[..2].copy_from_slice(&kind.to_le_bytes());
        h[4..8].copy_from_slice(&64u32.to_le_bytes());
        h[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
        h[16..20].copy_from_slice(&compressed.to_le_bytes());
        h[28..32].copy_from_slice(&arch.to_le_bytes());
        body.extend(h);
        body.extend(*data);
    }
    let mut fat = 0xba55_ed50u32.to_le_bytes().to_vec();
    fat.extend([1, 0, 16, 0]);
    fat.extend((body.len() as u64).to_le_bytes());
    fat.extend(body);
    elf(62, 1, 0, &[(".nv_fatbin".to_owned(), 2, &fat)])
}
