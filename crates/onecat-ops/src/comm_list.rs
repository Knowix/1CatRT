// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — per-thread record of the collectives a forward issues (diagnostic, W13 OV-1b).
//
// A model arms the record around one forward on its rank thread; `all_reduce`, `all_gather`, `all_to_all` and
// `broadcast` then append (op, dtype, elements). Unarmed (the default) every call costs one thread-local flag read.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use onecat_sys::ffi::OnecatDtype;

/// One collective call: op name, dtype, elements per rank (`count` / `send_count` / `slice_count`; bytes for
/// `broadcast`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommRec {
    pub op: &'static str,
    pub dtype: Option<OnecatDtype>,
    pub elems: usize,
}

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static LIST: RefCell<Vec<CommRec>> = const { RefCell::new(Vec::new()) };
}

/// Starts a fresh record on this thread.
pub fn arm() {
    LIST.with_borrow_mut(Vec::clear);
    ARMED.set(true);
}

/// Stops recording on this thread and returns the calls since `arm`.
pub fn take() -> Vec<CommRec> {
    ARMED.set(false);
    LIST.with_borrow_mut(std::mem::take)
}

#[inline]
pub(crate) fn note(op: &'static str, dtype: Option<OnecatDtype>, elems: usize) {
    if ARMED.get() {
        LIST.with_borrow_mut(|l| l.push(CommRec { op, dtype, elems }));
    }
}

/// `(op, dtype)` -> (calls, total elements), in a stable order.
pub fn summarize(list: &[CommRec]) -> BTreeMap<(&'static str, String), (usize, usize)> {
    let mut m = BTreeMap::new();
    for r in list {
        let dt = r.dtype.map_or_else(
            || "bytes".to_string(),
            |d| format!("{d:?}").replace("ONECAT_DTYPE_", ""),
        );
        let e = m.entry((r.op, dt)).or_insert((0usize, 0usize));
        e.0 += 1;
        e.1 += r.elems;
    }
    m
}

/// One-line text of `summarize`: `op:dtype=calls/elements,...`.
pub fn summary_text(list: &[CommRec]) -> String {
    summarize(list)
        .iter()
        .map(|((op, dt), (n, e))| format!("{op}:{dt}={n}/{e}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_only_while_armed() {
        note("all_reduce", Some(OnecatDtype::ONECAT_DTYPE_FP32), 7);
        arm();
        note("all_reduce", Some(OnecatDtype::ONECAT_DTYPE_FP32), 10);
        note("all_reduce", Some(OnecatDtype::ONECAT_DTYPE_FP32), 6);
        note("broadcast", None, 4);
        let l = take();
        note("all_gather", Some(OnecatDtype::ONECAT_DTYPE_FP16), 1);
        assert_eq!(l.len(), 3);
        assert_eq!(summary_text(&l), "all_reduce:FP32=2/16,broadcast:bytes=1/4");
        assert!(take().is_empty());
    }
}
