// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::LinearWeight;
use crate::deepseek_v41::dense_fmt::{DenseStore, Dsv41DenseFormat};
use crate::deepseek_v41::moe_exl3::{Exl3MoeExperts, load_exl3_layer_experts_placed};
use onecat_exl3::expert_pack::{PACK_PARTS, RankSlice};
use onecat_exl3::plan::ExpertSplit;

const MIB: usize = 1 << 20;

#[test]
fn switch_values() {
    for off in [None, Some(""), Some("0"), Some(" 0 ")] {
        assert_eq!(parse(off).unwrap(), None);
    }
    assert_eq!(parse(Some("1")).unwrap(), Some(false));
    assert_eq!(parse(Some("check")).unwrap(), Some(true));
    for bad in ["2", "on", "true", "CHECK"] {
        assert!(parse(Some(bad)).is_err(), "{bad}");
    }
}

/// Runs groups through `place` the way `carve` does and returns the blocks and every tensor's range.
fn pack(groups: &[Vec<usize>]) -> (Vec<(usize, usize)>, Vec<[usize; 3]>) {
    let (mut blocks, mut all) = (Vec::<(usize, usize)>::new(), Vec::new());
    for sizes in groups {
        let (at, new_bytes) = place(&blocks, sizes);
        if new_bytes > 0 {
            blocks.push((0, new_bytes.next_multiple_of(PAGE)));
        }
        for (&(b, off), &n) in at.iter().zip(sizes) {
            blocks[b].0 = blocks[b].0.max(off + n);
            all.push([b, off, n]);
        }
    }
    (blocks, all)
}

#[test]
fn tensors_never_overlap_and_stay_inside_their_block() {
    let mut s = 0x9E37_79B9u64;
    let mut rnd = |n: usize| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 7) as usize % n
    };
    for _ in 0..200 {
        let groups: Vec<Vec<usize>> = (0..1 + rnd(12))
            .map(|_| {
                (0..1 + rnd(20))
                    .map(|_| {
                        let most = [300, 9_000, 3 * MIB, 40 * MIB][rnd(4)];
                        1 + rnd(most)
                    })
                    .collect()
            })
            .collect();
        let (blocks, mut all) = pack(&groups);
        assert_eq!(all.len(), groups.iter().map(Vec::len).sum::<usize>());
        all.sort_unstable();
        for w in all.windows(2) {
            assert!(w[0][0] != w[1][0] || w[0][1] + w[0][2] <= w[1][1], "{w:?}");
        }
        for [b, off, n] in all {
            assert!(off.is_multiple_of(ALIGN) && off + n <= blocks[b].1);
        }
        assert!(blocks.iter().all(|b| b.1.is_multiple_of(PAGE)));
    }
}

#[test]
fn small_tensors_fill_earlier_blocks() {
    // 3.5 MiB leaves 0.5 MiB of its block; the 0.4 MiB tensor of the next group goes there.
    let (blocks, all) = pack(&[vec![3 * MIB + MIB / 2], vec![2 * MIB, 4 * MIB / 10]]);
    assert_eq!(all[2][0], 0);
    let len: Vec<usize> = blocks.iter().map(|b| b.1 / MIB).collect();
    assert_eq!(len, [4, 2]);
}

#[test]
fn separate_allocations_cost_whole_pages() {
    let mut s = Separate::default();
    for n in [MIB + 1, 2 * MIB, 2 * MIB + 1, MIB, MIB, 1] {
        s.add(n);
    }
    // 1 + 1 + 2 pages, and 2 MiB + 1 byte of small ones in 2 shared pages.
    assert_eq!(s.bytes(), 6 * PAGE);
}

#[test]
fn checksum_does_not_depend_on_the_pieces() {
    let v: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
    let whole = fnv1a(FNV_START, &v);
    assert_eq!(whole, onecat_weights::fnv1a_64(&v));
    assert_eq!(whole, fnv1a(fnv1a(FNV_START, &v[..333]), &v[333..]));
}

fn bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n).map(|i| ((i * 31) ^ (i >> 8) ^ seed) as u8).collect()
}

/// Needs a card (`ONECAT_INTEG_GPU`, default 0) or a library whose memory calls work on host RAM.
#[test]
#[ignore = "device memory: blocks, moved tensors and the check mode"]
fn moved_bytes_and_check_mode() -> Result<()> {
    let dev = std::env::var("ONECAT_INTEG_GPU").map_or(0, |v| v.parse().unwrap());
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let before = onecat_ops::live_device_buffer_bytes(dev);
    let mut blocks = WeightBlocks::new(true);
    let sizes = [3 * MIB + 5, 700, 0, 2 * MIB, 70 * MIB + 1, 9];
    let mut kept = Vec::new();
    // Two groups of moved buffers, then one written in place like the experts.
    for g in 0..2 {
        let mut old = Vec::new();
        for (i, &n) in sizes.iter().enumerate().filter(|(_, n)| **n > 0) {
            let buf = sess.alloc_buffer(n)?;
            buf.copy_from_host_slice(&bytes(n, g * 10 + i), stream)?;
            ops_mem::stream_sync(stream)?;
            old.push(buf);
        }
        let names = vec!["moved"; old.len()];
        kept.extend(blocks.move_in(&sess, &names, old, stream)?);
    }
    for (i, buf) in blocks.carve(&sess, &sizes)?.into_iter().enumerate() {
        assert_eq!(buf.len(), sizes[i]);
        if sizes[i] == 0 {
            assert!(buf.as_ptr().is_null());
            continue;
        }
        let v = bytes(sizes[i], 90 + i);
        buf.copy_from_host_slice(&v, stream)?;
        ops_mem::stream_sync(stream)?;
        blocks.expect_sum(format!("direct {i}"), &buf, fnv1a(FNV_START, &v));
        kept.push(buf);
    }
    blocks.verify_all(0, stream)?;
    assert!(blocks.saved_bytes() > 0);
    // Only the blocks are counted, not their parts.
    let held: usize = blocks.blocks.iter().map(|(b, _)| b.len()).sum();
    assert_eq!(
        onecat_ops::live_device_buffer_bytes(dev) - before,
        held as u64
    );

    // One wrong byte in the last tensor is found and named.
    let last = &kept[kept.len() - 1];
    let mut v = vec![0u8; last.len()];
    last.copy_to_host_slice(&mut v, stream)?;
    ops_mem::stream_sync(stream)?;
    v[4] ^= 1;
    last.copy_from_host_slice(&v, stream)?;
    ops_mem::stream_sync(stream)?;
    let err = blocks.verify_all(0, stream).unwrap_err().to_string();
    assert!(err.contains("1 of 15") && err.contains("direct 5"), "{err}");

    // The parts keep their blocks alive after the allocator is gone; the memory goes with the last part.
    drop(blocks);
    last.copy_to_host_slice(&mut v, stream)?;
    ops_mem::stream_sync(stream)?;
    assert!(onecat_ops::live_device_buffer_bytes(dev) > before);
    drop(kept);
    assert_eq!(onecat_ops::live_device_buffer_bytes(dev), before);
    Ok(())
}

fn read(ptr: DevicePtr, n: usize, stream: OnecatStream) -> Result<Vec<u8>> {
    let mut v = vec![0u8; n];
    ops_mem::memcpy_d2h_slice_async(&mut v, ptr, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(v)
}

/// The dense store with the block holds the bytes it holds without, also when the weights move in portions.
#[test]
#[ignore = "device memory: dense weights with and without the block"]
fn dense_weights_equal_without_the_block() -> Result<()> {
    let dev = std::env::var("ONECAT_INTEG_GPU").map_or(0, |v| v.parse().unwrap());
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    // Kept FP16, FP8 above and below a page, and the head.
    let shapes = [
        ("layers.0.attn.wq_a", 1024, 5120),
        ("layers.0.attn.wo_b", 256, 512),
        ("layers.0.attn.indexer.wk", 128, 512),
        ("layers.1.attn.wq_a", 1024, 5120),
        ("layers.1.attn.compressor.wkv", 512, 5120),
        ("lm_head", 640, 5120),
    ];
    for fmt in [Dsv41DenseFormat::Fp8Block32, Dsv41DenseFormat::Fp16] {
        let load = |mut blocks: Option<&mut WeightBlocks>| -> Result<DenseStore> {
            let mut store = DenseStore::new(fmt, 1024);
            for (i, (name, rows, cols)) in shapes.into_iter().enumerate() {
                let fp16: Vec<u16> = (0..rows * cols)
                    .map(|x| 0x3000 + ((x * 37 + i * 911) % 0x0C00) as u16)
                    .collect();
                let buf = sess.alloc_buffer(rows * cols * 2)?;
                buf.copy_from_host_slice(&fp16, stream)?;
                ops_mem::stream_sync(stream)?;
                store.insert_fp16(&sess, name, rows, cols, buf, stream)?;
                if i % 2 == 1 {
                    store.move_to_block(&sess, blocks.as_deref_mut(), true, stream)?;
                }
            }
            store.move_to_block(&sess, blocks, true, stream)?;
            store.finish(0);
            Ok(store)
        };
        let mut blocks = WeightBlocks::new(true);
        let (plain, packed) = (load(None)?, load(Some(&mut blocks))?);
        blocks.verify_all(0, stream)?;
        assert!(blocks.blocks.len() > 1, "moved in portions");
        for (name, rows, cols) in shapes {
            let (Some(a), Some(b)) = (plain.get(name), packed.get(name)) else {
                bail!("{name} missing");
            };
            let pairs = match (*a, *b) {
                (LinearWeight::Fp16 { weight: x, .. }, LinearWeight::Fp16 { weight: y, .. }) => {
                    vec![(x, y, rows * cols * 2)]
                }
                (
                    LinearWeight::Fp8 {
                        codes: x,
                        scales: xs,
                        layout: lx,
                        ..
                    },
                    LinearWeight::Fp8 {
                        codes: y,
                        scales: ys,
                        layout: ly,
                        ..
                    },
                ) => {
                    assert_eq!(lx, ly);
                    vec![(x, y, rows * cols), (xs, ys, rows * cols / 256)]
                }
                other => bail!("{name}: {other:?}"),
            };
            for (x, y, n) in pairs {
                assert_ne!(x.as_u64(), y.as_u64());
                assert!(read(x, n, stream)? == read(y, n, stream)?, "{name}");
            }
        }
    }
    Ok(())
}

/// A checkpoint with `kx2.len()` experts of hidden = inter = 256 per layer.
fn synth(dir: &std::path::Path, layers: usize, kx2: &[usize]) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let (mut hdr, mut map) = (serde_json::Map::new(), serde_json::Map::new());
    let mut data = Vec::new();
    let mut add = |name: String, dtype: &str, shape: &[usize], v: Vec<u8>| {
        let at = [data.len(), data.len() + v.len()];
        data.extend(v);
        let t = serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": at});
        hdr.insert(name.clone(), t);
        map.insert(name, "routed-00.safetensors".into());
    };
    for l in 0..layers {
        for (e, &k2) in kx2.iter().enumerate() {
            for (i, w) in ["w1", "w2", "w3"].into_iter().enumerate() {
                let b = format!("layers.{l}.ffn.experts.{e}.{w}");
                let seed = l * 100 + e * 10 + i;
                let words = 8 * k2;
                let trellis = bytes(256 * words * 2, seed);
                add(format!("{b}.trellis"), "I16", &[16, 16, words], trellis);
                add(format!("{b}.suh"), "F16", &[256], bytes(512, seed + 1));
                add(format!("{b}.svh"), "F16", &[256], bytes(512, seed + 2));
                let mul1 = 0x83DC_D12Du32.to_le_bytes().to_vec();
                add(format!("{b}.mul1"), "I32", &[], mul1);
            }
        }
    }
    let hdr = serde_json::to_vec(&hdr)?;
    let mut file = (hdr.len() as u64).to_le_bytes().to_vec();
    file.extend(hdr);
    file.extend(data);
    std::fs::write(dir.join("routed-00.safetensors"), file)?;
    let index = serde_json::to_vec(&serde_json::json!({ "weight_map": map }))?;
    std::fs::write(dir.join("model.safetensors.index.json"), index)?;
    Ok(())
}

/// Every part of every layer and rank equals the load without the block, and the check mode agrees.
#[test]
#[ignore = "device memory: expert parts with and without the block"]
fn expert_parts_equal_without_the_block() -> Result<()> {
    let dev = std::env::var("ONECAT_INTEG_GPU").map_or(0, |v| v.parse().unwrap());
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let dir = std::env::temp_dir().join(format!("onecat_weight_block_{}", std::process::id()));
    let kx2 = [3, 2, 5, 4, 3, 3, 2, 4];
    synth(&dir, 2, &kx2)?;
    let st = onecat_exl3::st::ShardedSafetensors::open(&dir)?;
    let lins = onecat_exl3::exl3::collect_linears(&st)?;
    for rank in 0..4 {
        let slice = RankSlice {
            tp: 4,
            rank,
            split: ExpertSplit::ExpertParallel,
        };
        let load = |mut blocks: Option<&mut WeightBlocks>| -> Result<Vec<Exl3MoeExperts>> {
            (0..2)
                .map(|l| {
                    let b = blocks.as_deref_mut();
                    let n = kx2.len();
                    load_exl3_layer_experts_placed(&sess, &st, &lins, l, n, slice, None, b, stream)
                })
                .collect()
        };
        let mut blocks = WeightBlocks::new(true);
        let (plain, packed) = (load(None)?, load(Some(&mut blocks))?);
        assert_eq!(blocks.expected.len(), 2 * PACK_PARTS.len());
        blocks.verify_all(rank, stream)?;
        for (a, b) in plain.iter().zip(&packed) {
            assert_eq!(a.device_bytes(), b.device_bytes());
            for p in PACK_PARTS {
                let (x, y) = (&a.parts[&p], &b.parts[&p]);
                assert_eq!(x.len(), y.len());
                let (vx, vy) = (
                    read(DevicePtr::from_buf(x), x.len(), stream)?,
                    read(DevicePtr::from_buf(y), y.len(), stream)?,
                );
                assert!(vx == vy, "rank {rank} {p:?}");
            }
        }
    }
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
