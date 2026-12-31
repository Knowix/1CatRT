// SPDX-License-Identifier: Apache-2.0

use super::*;

fn t(name: &str, offset: u64, nbytes: u64, replicated: bool) -> OnecwTensorMeta {
    serde_json::from_value(serde_json::json!({
        "name": name, "offset": offset, "nbytes": nbytes, "dtype": "FP16", "layout": "ROW_MAJOR",
        "shape": [nbytes / 2], "replicated": replicated
    }))
    .unwrap()
}

/// Replicated prefix 1,024, then the VP table (1,000 bytes, 24 of padding), then two more tensors.
fn manifest(file_off: u64) -> OnecwManifest {
    let mut m: OnecwManifest = serde_json::from_value(serde_json::json!({
        "format": "1cw", "model_arch": "x", "rank": 0, "world_size": 4, "tp_size": 4, "pp_size": 1,
        "arena_bytes": 3072, "replicated_bytes": 1024, "file_data_offset_in_arena": file_off,
        "data_bytes": 3072 - file_off, "tensors": []
    }))
    .unwrap();
    m.tensors = vec![
        t("norm.weight", 0, 512, true),
        t("gate", 512, 512, true),
        t(EMBED_VP_TENSOR, 1024, 1000, false),
        t("a", 2048, 512, false),
        t("b", 2560, 512, false),
    ];
    m
}

#[test]
fn cut_shortens_the_arena_and_moves_later_tensors() {
    let mut m = manifest(0);
    let c = HostCut::plan(&m, EMBED_VP_TENSOR).unwrap().unwrap();
    assert_eq!((c.start, c.len), (1024, 1024));
    c.apply(&mut m);
    assert_eq!(m.arena_bytes, 2048);
    let at: Vec<(&str, u64)> = m
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.offset))
        .collect();
    assert_eq!(
        at,
        [("norm.weight", 0), ("gate", 512), ("a", 1024), ("b", 1536)]
    );
}

/// Every payload byte lands where its tensor's new offset says, for any chunk size, with and
/// without the replicated prefix in the file; the host tensor gets exactly its own bytes.
#[test]
fn every_byte_lands_at_its_new_place() {
    for file_off in [0u64, 1024] {
        for chunk in [1usize, 7, 256, 1000, 1024, 4096] {
            let old = manifest(file_off);
            let mut new = old.clone();
            let c = HostCut::plan(&old, EMBED_VP_TENSOR).unwrap().unwrap();
            c.apply(&mut new);
            let payload: Vec<u16> = (file_off as u16..3072).collect(); // value = packed arena offset
            let mut arena = vec![u16::MAX; new.arena_bytes as usize];
            let mut host = vec![u16::MAX; c.len];
            let mut done = 0;
            while done < payload.len() {
                let want = (payload.len() - done).min(chunk);
                let (n, p) = c.place(file_off as usize + done, want);
                assert!(n >= 1 && n <= want);
                let src = &payload[done..done + n];
                match p {
                    Place::Arena(o) => arena[o..o + n].copy_from_slice(src),
                    Place::Host(o) => host[o..o + n].copy_from_slice(src),
                }
                done += n;
            }
            assert_eq!(host, (1024..2048).collect::<Vec<u16>>());
            for tm in &new.tensors {
                let o = old.tensors.iter().find(|x| x.name == tm.name).unwrap();
                if o.offset < file_off {
                    continue; // broadcast from rank 0, not in this file
                }
                let got = &arena[tm.offset as usize..(tm.offset + tm.nbytes) as usize];
                let want: Vec<u16> = (o.offset as u16..(o.offset + o.nbytes) as u16).collect();
                assert_eq!(got, want, "{} chunk {chunk}", tm.name);
            }
        }
    }
}

#[test]
fn absent_replicated_or_unaligned_tensors() {
    assert_eq!(HostCut::plan(&manifest(0), "missing").unwrap(), None);
    assert!(HostCut::plan(&manifest(0), "gate").is_err());
    let mut m = manifest(0);
    m.tensors[3].offset = 2040; // the next tensor starts inside a 256-byte line
    assert!(HostCut::plan(&m, EMBED_VP_TENSOR).is_err());
    // Last tensor of the pack: the cut ends at the arena's end.
    let c = HostCut::plan(&manifest(0), "b").unwrap().unwrap();
    assert_eq!((c.start, c.len), (2560, 512));
}

#[test]
fn switch_is_strict_and_off_by_default() {
    for v in [None, Some(""), Some("0")] {
        assert!(!parse_switch("X", v).unwrap());
    }
    assert!(parse_switch("X", Some("1")).unwrap());
    assert!(parse_switch("X", Some("on")).is_err());
}
