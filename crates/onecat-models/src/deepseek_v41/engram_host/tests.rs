// SPDX-License-Identifier: Apache-2.0
// Unit tests of engram_host.rs (moved out of the file unchanged; LOC cap).

use super::*;

pub(super) struct TempFileGuard(pub(super) PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(super) fn make_single_token_step(token_id: i32, pos: i32, slot: i32) -> StepInput {
    StepInput {
        token_ids: vec![token_id],
        positions: vec![pos],
        slot_mapping: vec![0],
        block_table: vec![0],
        max_blocks_per_seq: 1,
        seq_lens: vec![pos + 1],
        query_start_loc: vec![0, 1],
        state_slots: vec![slot],
        reset_state_slots: Vec::new(),
        logit_token_indices: vec![0],
        num_seqs: 1,
        num_tokens: 1,
        max_q_len: 1,
        max_kv_len: pos + 1,
        is_pure_decode: pos > 0,
        prompt_skip: Default::default(),
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

pub(super) fn make_synthetic_host(tag: &str) -> (SharedEngramHost, TempFileGuard) {
    let num_rows = 64usize;
    let codec = EngramRowCodec::Fp8Rows264;
    let mut raw = vec![0u8; num_rows * codec.row_bytes()];
    for r in 0..num_rows {
        let off = r * codec.row_bytes();
        raw[off..off + 8].copy_from_slice(&(r as u64).to_le_bytes());
        raw[off + 8] = (r as u8) ^ 0xA5;
    }
    let path = std::env::temp_dir().join(format!(
        "onecat_engram_fifo_test_{}_{tag}.rows",
        std::process::id()
    ));
    std::fs::write(&path, &raw).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let host = SharedEngramHost {
        token_map: (0..16).collect(),
        primes: [31; DSV41_ENGRAM_HEADS],
        offsets: [0; DSV41_ENGRAM_HEADS],
        multipliers: [1, 3, 5, 7],
        pad_compressed: 2,
        sources: Arc::new(ModelSources {
            model_dir: PathBuf::new(),
            pack_dir: PathBuf::new(),
        }),
        channel: 0,
        rows: Arc::new(EngramRows {
            file: Arc::new(file),
            path: path.clone(),
            base: 0,
            codec,
            row_bias: 0,
            scale_base: None,
            scales_ram: None,
        }),
        codec,
        row_bias: 0,
        small_path: PathBuf::new(),
        pread_pool: Arc::new(EngramPreadPool::new(2).unwrap()),
        ram_cache: Arc::new(Mutex::new(EngramRowRamCache::new(codec.row_bytes(), 10))),
        ram_pool: Arc::new(EngramRamPool {
            local_slab: None,
            peer: None,
        }),
        cache: Mutex::new(EngramChannelCache {
            base_seq: 0,
            rank_seq: [0u64; 8],
            commit_seq: 0,
            rank_commit_seq: [0u64; 8],
            pending: VecDeque::new(),
            histories: vec![[-1i64; 3]; 16],
            verify_prev_hist: vec![[-1i64; 3]; 16],
            verify_comp: vec![[-1i64; 8]; 16],
            verify_len: vec![0usize; 16],
            next_pinned_slot: 0,
            pinned_slots: Vec::new(),
        }),
        late: Mutex::new(None),
        readahead: Mutex::new(None),
    };
    (host, TempFileGuard(path))
}

pub(super) fn read_ticket_bytes(ticket: &EngramTicket) -> Vec<u8> {
    let (mu, cv) = &**ticket;
    let mut st = mu.lock().unwrap();
    loop {
        match &*st {
            EngramTicketState::Pending => st = cv.wait(st).unwrap(),
            EngramTicketState::Ready(p) => return p.as_slice().to_vec(),
            EngramTicketState::Err(e) => panic!("unexpected Engram ticket error: {e}"),
        }
    }
}

#[test]
fn fifo_queue_prevents_tp_desync_when_rank0_runs_next_microbatch_before_rank3() {
    let (host, _guard) = make_synthetic_host("ooo_tp4");
    let tp = 4usize;

    let step0 = make_single_token_step(4, 0, 0);
    let step1 = make_single_token_step(9, 1, 0);
    let step2 = make_single_token_step(13, 2, 0);

    // Micro-batch N (seq 0): ranks 0, 1, 2 arrive first.
    let t0_r0 = host.start_fetch_for_step(0, tp, &step0, 1, false).unwrap();
    let t0_r1 = host.start_fetch_for_step(1, tp, &step0, 1, false).unwrap();
    let t0_r2 = host.start_fetch_for_step(2, tp, &step0, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t0_r0, &t0_r1));
    assert!(Arc::ptr_eq(&t0_r0, &t0_r2));

    // Out-of-order skew: Rank 0 already starts micro-batch N+1 (and N+2!) BEFORE Rank 3
    // arrives for micro-batch N. Previously, single-slot `seen_ranks_mask` returned stale t0!
    let t1_r0 = host.start_fetch_for_step(0, tp, &step1, 1, false).unwrap();
    let t2_r0 = host.start_fetch_for_step(0, tp, &step2, 1, false).unwrap();
    assert!(!Arc::ptr_eq(&t1_r0, &t0_r0));
    assert!(!Arc::ptr_eq(&t2_r0, &t1_r0));
    {
        let st = host.cache.lock().unwrap();
        assert_eq!(st.base_seq, 0);
        assert_eq!(st.pending.len(), 3);
        assert_eq!(st.rank_seq[0], 3);
        assert_eq!(st.rank_seq[3], 0);
    }

    // Rank 3 finally arrives for micro-batch N: MUST receive exact t0 and pop front.
    let t0_r3 = host.start_fetch_for_step(3, tp, &step0, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t0_r3, &t0_r0));
    {
        let st = host.cache.lock().unwrap();
        assert_eq!(st.base_seq, 1);
        assert_eq!(st.pending.len(), 2);
    }

    // Ranks 1, 2, 3 complete micro-batch N+1 and N+2; all ranks share exact tickets & payloads.
    let t1_r1 = host.start_fetch_for_step(1, tp, &step1, 1, false).unwrap();
    let t1_r2 = host.start_fetch_for_step(2, tp, &step1, 1, false).unwrap();
    let t1_r3 = host.start_fetch_for_step(3, tp, &step1, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t1_r0, &t1_r1));
    assert!(Arc::ptr_eq(&t1_r0, &t1_r2));
    assert!(Arc::ptr_eq(&t1_r0, &t1_r3));

    let t2_r1 = host.start_fetch_for_step(1, tp, &step2, 1, false).unwrap();
    let t2_r2 = host.start_fetch_for_step(2, tp, &step2, 1, false).unwrap();
    let t2_r3 = host.start_fetch_for_step(3, tp, &step2, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t2_r0, &t2_r1));
    assert!(Arc::ptr_eq(&t2_r0, &t2_r2));
    assert!(Arc::ptr_eq(&t2_r0, &t2_r3));

    let b0 = read_ticket_bytes(&t0_r0);
    let b1 = read_ticket_bytes(&t1_r0);
    let b2 = read_ticket_bytes(&t2_r0);
    assert_ne!(b0, b1);
    assert_ne!(b1, b2);

    let st = host.cache.lock().unwrap();
    assert_eq!(st.base_seq, 3);
    assert!(st.pending.is_empty());
    assert_eq!(&st.rank_seq[..tp], [3, 3, 3, 3].as_slice());
}

pub(super) fn verify_step(tokens: &[i32], pos: i32, slot: i32) -> StepInput {
    let n = tokens.len() as i32;
    let mut s = make_single_token_step(tokens[0], pos, slot);
    s.token_ids = tokens.to_vec();
    s.positions = (pos..pos + n).collect();
    s.slot_mapping = vec![0; tokens.len()];
    s.seq_lens = vec![pos + n];
    s.query_start_loc = vec![0, n];
    s.logit_token_indices = (0..n).collect();
    s.num_tokens = n;
    s.max_q_len = n;
    s.max_kv_len = pos + n;
    s
}

#[test]
fn prewarm_rows_are_the_verify_steps_first_rows() {
    let (host, _g) = make_synthetic_host("prewarm_ids");
    let rb = host.codec.row_bytes();
    // Two plain steps build slot 2's history, then a verify step [7, 9, 11] follows.
    for (tok, pos) in [(3, 4), (5, 5)] {
        let t = host
            .start_fetch_for_step(0, 1, &make_single_token_step(tok, pos, 2), 1, false)
            .unwrap();
        read_ticket_bytes(&t);
    }
    let hist_before = host.cache.lock().unwrap().histories.clone();
    let ids = host.first_row_ids(&[2], &[7]);
    assert_eq!(ids.len(), DSV41_ENGRAM_HEADS);
    // Read-only: histories and the ticket queue are untouched.
    assert_eq!(host.cache.lock().unwrap().histories, hist_before);
    let mut warm = vec![0u8; ids.len() * rb];
    fill_engram_rows_cached(
        &host.pread_pool,
        &host.ram_cache,
        &host.ram_pool,
        &host.rows,
        &ids,
        &mut warm,
    )
    .unwrap();
    let t = host
        .start_fetch_for_step(0, 1, &verify_step(&[7, 9, 11], 6, 2), 3, false)
        .unwrap();
    let step_rows = read_ticket_bytes(&t);
    assert_eq!(&step_rows[..DSV41_ENGRAM_HEADS * rb], &warm[..]);
    // Out-of-range slots are skipped; an unknown token hashes as the pad id, as in a step.
    assert!(host.first_row_ids(&[-1, 99], &[7, 7]).is_empty());
    assert_eq!(host.first_row_ids(&[2], &[1000]).len(), DSV41_ENGRAM_HEADS);
}

#[test]
fn warm_rows_fill_the_ram_cache_only() {
    let (host, _g) = make_synthetic_host("prewarm_cache");
    let ids = host.first_row_ids(&[4], &[6]);
    assert!(
        ids.iter()
            .all(|&r| host.ram_cache.lock().unwrap().get(r).is_none())
    );
    warm_engram_rows(
        &host.pread_pool,
        &host.ram_cache,
        &host.ram_pool,
        &host.rows,
        &ids,
    )
    .unwrap();
    let cache = host.ram_cache.lock().unwrap();
    for &r in &ids {
        let row = cache.get(r).unwrap();
        assert_eq!(&row[..8], &r.to_le_bytes());
    }
    drop(cache);
    let guard = host.cache.lock().unwrap();
    assert!(guard.pending.is_empty());
    assert_eq!(guard.rank_seq, [0u64; 8]);
}

/// Waits until the ticket left `Pending`; panics on a fetch error.
fn wait_ticket(ticket: &EngramTicket) {
    let (mu, cv) = &**ticket;
    let mut st = mu.lock().unwrap();
    while matches!(&*st, EngramTicketState::Pending) {
        st = cv.wait(st).unwrap();
    }
    if let EngramTicketState::Err(e) = &*st {
        panic!("unexpected Engram ticket error: {e}");
    }
}

/// ONECAT_DSV41_ENGRAM_LATE=1: every rank of a step gets the same arm, and the late slot holds the
/// bytes the ticket's payload holds without the flag (11 steps: the 8 slots are reused).
#[test]
fn late_rows_are_the_ticket_rows_and_ranks_share_one_arm() {
    let tp = 4;
    let (base, _g0) = make_synthetic_host("late_base");
    let (late, _g1) = make_synthetic_host("late_ring");
    let ring = Arc::new(new_late_ring(late.codec.row_bytes(), tp, false).unwrap());
    *late.late.lock().unwrap() = Some(Arc::clone(&ring));
    for (i, tok) in [3, 5, 7, 9, 11, 2, 4, 6, 8, 10, 12].into_iter().enumerate() {
        let step = make_single_token_step(tok, i as i32, 1);
        let want = read_ticket_bytes(&base.start_fetch_for_step(0, 1, &step, 2, false).unwrap());
        let mut arms = Vec::new();
        for r in 0..tp {
            let (ticket, arm) = late.start_fetch(r, tp, &step, 2, true, true, None).unwrap();
            wait_ticket(&ticket);
            arms.push(arm.expect("late arm"));
        }
        assert!(arms.iter().all(|a| *a == arms[0]), "{arms:?}");
        assert_eq!((arms[0].seq, arms[0].slot), (i as u64 + 1, i % 8));
        assert_eq!(arms[0].bytes, want.len());
        for r in 0..tp {
            assert_eq!(
                ring.host_consume(r, arms[0]).as_deref(),
                Some(&want[..]),
                "step {i}"
            );
        }
    }
    // Too big for a slot (65 tokens): no arm, the rows come with the ticket as before.
    let step = make_single_token_step(13, 11, 1);
    let want = read_ticket_bytes(&base.start_fetch_for_step(0, 1, &step, 65, false).unwrap());
    for r in 0..tp {
        let (ticket, arm) = late
            .start_fetch(r, tp, &step, 65, false, true, None)
            .unwrap();
        assert!(arm.is_none());
        assert_eq!(read_ticket_bytes(&ticket), want);
    }
}
