// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::testdata::{ELF_FLAGS, fatbin_host, make_cubin};

const CODE: [u8; 32] = [0x5a; 32];

#[test]
fn finds_functions_in_a_bare_cubin_and_in_a_host_library() {
    let c = make_cubin(0x80, ELF_FLAGS, &[("k1", &CODE), ("k2", &CODE[..16])]);
    let bare = cubins(&c).unwrap();
    assert_eq!(bare.len(), 1);
    assert_eq!(bare[0].version, ALLOWED[0].1);
    let host = fatbin_host(&[(2, 70, 0, &c), (2, 70, 0, &c)]);
    let found = cubins(&host).unwrap();
    assert_eq!(found.len(), 2);
    for f in found.iter().flat_map(|c| &c.functions) {
        assert!(host[f.code.clone()].iter().all(|&b| b == 0x5a));
    }
    let names: Vec<_> = found[1]
        .functions
        .iter()
        .map(|f| (&*f.name, f.code.len()))
        .collect();
    assert_eq!(names, [("k1", 32), ("k2", 16)]);
}

#[test]
fn refuses_ptx_compression_and_other_architectures() {
    let c = make_cubin(0x80, ELF_FLAGS, &[("k", &CODE)]);
    for (entry, want) in [
        ((1, 70, 0, &c[..]), "embeds PTX"),
        ((2, 70, 9, &c[..]), "compressed"),
        ((2, 80, 0, &c[..]), "sm_80"),
        ((7, 70, 0, &c[..]), "entry kind 7"),
    ] {
        let e = cubins(&fatbin_host(&[(2, 70, 0, &c), entry]))
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "{e}");
    }
}

#[test]
fn allowlist_refuses_unknown_versions() {
    let ok = ALLOWED[0].1;
    assert!(check_allowed("V12.8.93", ok).is_ok());
    for (p, v) in [
        ("V12.8.90", ok),
        ("V12.9.86", ok),
        ("", ok),
        (
            "V12.8.93",
            CubinVersion {
                toolkit: 0x81,
                ..ok
            },
        ),
        ("V12.8.93", CubinVersion { abi: 8, ..ok }),
        (
            "V12.8.93",
            CubinVersion {
                flags: 0x50_0550,
                ..ok
            },
        ),
    ] {
        let e = check_allowed(p, v).unwrap_err().to_string();
        assert!(e.contains("not on the allowlist"), "{e}");
    }
}

#[test]
fn truncated_files_are_errors() {
    let host = fatbin_host(&[(2, 70, 0, &make_cubin(0x80, ELF_FLAGS, &[("k", &CODE)]))]);
    // The last header fields are never read, so only the final bytes may be missing without an error.
    for n in 0..host.len() - 24 {
        assert!(cubins(&host[..n]).is_err(), "prefix of {n} bytes");
    }
}
