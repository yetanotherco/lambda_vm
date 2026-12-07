use alloc::vec::Vec;

use super::traits::IsMerkleTreeBackend;

/// Stores a merkle path to some leaf.
/// Internally, the necessary hashes are stored from root to leaf in the
/// `merkle_path` field, in such a way that, if the merkle tree is of height `n`, the
/// `i`-th element of `merkle_path` is the sibling node in the `n - 1 - i`-th check
/// when verifying.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)
)]
pub struct Proof<T: PartialEq + Eq> {
    pub merkle_path: Vec<T>,
}

/// The root-recomputation fold, UNCHECKED: it folds whatever path it is given
/// and reads only the low `merkle_path.len()` bits of `index`, so a short path
/// starting at an internal node, or an index past the tree, can land on the
/// root. Crate-private on purpose: the capped check
/// ([`super::cap::verify_merkle_path_to_cap_from_leaf_hash`]) calls it after
/// holding the path to its exact length and the index to the tree, and the
/// checked entries below do the same for a plain root.
pub(crate) fn fold_merkle_path<B>(
    merkle_path: &[B::Node],
    root_hash: &B::Node,
    mut index: usize,
    mut hashed_value: B::Node,
) -> bool
where
    B: IsMerkleTreeBackend,
{
    for sibling_node in merkle_path.iter() {
        if index.is_multiple_of(2) {
            hashed_value = B::hash_new_parent(&hashed_value, sibling_node);
        } else {
            hashed_value = B::hash_new_parent(sibling_node, &hashed_value);
        }

        index >>= 1;
    }

    root_hash == &hashed_value
}

/// Whether a path of `path_len` siblings and `index` are exactly the shape of
/// one opening of a tree of `depth` levels: `path_len == depth` and
/// `index < 2^depth`.
fn plain_shape_ok(path_len: usize, depth: usize, index: usize) -> bool {
    path_len == depth && index.checked_shr(depth as u32).unwrap_or(0) == 0
}

/// Verifies a Merkle inclusion proof given the leaf's *already-hashed* value,
/// for a tree of `depth` levels (a verifier constant, never read from the
/// proof): refused unless the path holds exactly `depth` siblings and
/// `index < 2^depth`, then folded ([`fold_merkle_path`]).
pub fn verify_merkle_path_from_leaf_hash<B>(
    merkle_path: &[B::Node],
    root_hash: &B::Node,
    depth: usize,
    index: usize,
    hashed_value: B::Node,
) -> bool
where
    B: IsMerkleTreeBackend,
{
    plain_shape_ok(merkle_path.len(), depth, index)
        && fold_merkle_path::<B>(merkle_path, root_hash, index, hashed_value)
}

/// [`verify_merkle_path_from_leaf_hash`] with the leaf's value hashed here.
pub fn verify_merkle_path<B>(
    merkle_path: &[B::Node],
    root_hash: &B::Node,
    depth: usize,
    index: usize,
    value: &B::Data,
) -> bool
where
    B: IsMerkleTreeBackend,
{
    verify_merkle_path_from_leaf_hash::<B>(
        merkle_path,
        root_hash,
        depth,
        index,
        B::hash_data(value),
    )
}

impl<T: PartialEq + Eq> Proof<T> {
    /// Verifies a Merkle inclusion proof for the value contained at leaf index
    /// of a tree of `depth` levels ([`verify_merkle_path`]).
    pub fn verify<B>(
        &self,
        root_hash: &B::Node,
        depth: usize,
        index: usize,
        value: &B::Data,
    ) -> bool
    where
        B: IsMerkleTreeBackend<Node = T>,
    {
        verify_merkle_path::<B>(&self.merkle_path, root_hash, depth, index, value)
    }
}
