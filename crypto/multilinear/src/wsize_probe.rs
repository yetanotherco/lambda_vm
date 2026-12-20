//! Tool branch only (zf/designB-wsize, never merged): the openings a native verify authenticated,
//! in check order, so a measurement can price another encoding of the same Merkle paths.

use std::sync::Mutex;

use crypto::merkle_tree::cap::CappedRoot;

use crate::whir_commit::Commitment;

/// One authenticated opening: its tree (the address of the tree's held cap, distinct while the
/// proof is alive), the tree's depth and cap, the leaf's index and the siblings under the cap.
pub struct Opening {
    pub tree: usize,
    pub depth: usize,
    pub cap: Vec<Commitment>,
    pub index: usize,
    pub siblings: Vec<Commitment>,
}

static LOG: Mutex<Vec<Opening>> = Mutex::new(Vec::new());

pub(crate) fn record(check: &CappedRoot<'_, Commitment>, index: usize, siblings: &[Commitment]) {
    LOG.lock().expect("probe log").push(Opening {
        tree: check.cap().as_ptr() as usize,
        depth: check.depth(),
        cap: check.cap().to_vec(),
        index,
        siblings: siblings.to_vec(),
    });
}

/// The openings recorded since the last call.
pub fn take() -> Vec<Opening> {
    std::mem::take(&mut *LOG.lock().expect("probe log"))
}
