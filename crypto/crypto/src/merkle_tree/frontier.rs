//! The canonical Merkle frontier: one tree's opened leaves authenticated together.
//!
//! The paths of a tree's openings share most of their nodes. The frontier is what is left once
//! every node that the opened leaves give is taken out: walking the tree from the leaves up, the
//! sibling of each known node whose sibling is not known itself.
//!
//! **One encoding a set of positions.** The nodes come level by level from the leaves, left to
//! right within a level ([`climb`], the one walk both sides run), so their count and their order
//! follow from the positions and the depth alone. No count is sent: the verifier takes the nodes
//! it needs from the front of the list it is given, and its caller refuses whatever is left.
//!
//! **The statement is the full paths'.** The walk climbs exactly `depth` levels, a verifier
//! constant, from positions under `2^depth`, and the one node it ends on must be the root. So an
//! accepted frontier gives each opening a full path to that root: its sibling at each level is
//! either a node sent or the hash of nodes below it. Positions may repeat (queries are drawn with
//! replacement); a repeated one must carry the same leaf hash.
//!
//! There is no cap ([`super::cap`]): the levels near the root are known from the openings almost
//! always, and the walk goes to the root itself.

use alloc::vec::Vec;

use super::traits::IsMerkleTreeBackend;

/// Walks `nodes` (distinct positions of one level, sorted) up `depth` levels to the root: `pair`
/// gives the parent of two known siblings, `lone` the parent of a node (its level from the leaves
/// and its position) whose sibling is not known. `None` with no node to start from, or when `lone`
/// gives none.
fn climb<T>(
    depth: usize,
    mut nodes: Vec<(usize, T)>,
    mut pair: impl FnMut(&T, &T) -> T,
    mut lone: impl FnMut(usize, usize, &T) -> Option<T>,
) -> Option<T> {
    for level in 0..depth {
        let mut parents = Vec::with_capacity(nodes.len());
        let mut rest = nodes.as_slice();
        while let Some(((at, node), after)) = rest.split_first() {
            let parent = match after.split_first() {
                Some(((next, right), after)) if at & 1 == 0 && *next == at + 1 => {
                    rest = after;
                    pair(node, right)
                }
                _ => {
                    rest = after;
                    lone(level, *at, node)?
                }
            };
            parents.push((at >> 1, parent));
        }
        nodes = parents;
    }
    let mut top = nodes.into_iter();
    let (_, root) = top.next()?;
    top.next().is_none().then_some(root)
}

/// Whether every position is a leaf of a tree of `depth` levels.
fn in_tree(depth: usize, mut positions: impl Iterator<Item = usize>) -> bool {
    depth < usize::BITS as usize && positions.all(|at| at >> depth == 0)
}

/// Prover side: the frontier of the openings at `positions` (any order, repeats allowed), from
/// their full paths in a tree of `depth` levels. `None` with no opening, or when a position or a
/// path is not one of that tree.
pub fn frontier_of_paths<N: Clone>(
    depth: usize,
    positions: &[usize],
    paths: &[Vec<N>],
) -> Option<Vec<N>> {
    if positions.len() != paths.len()
        || paths.iter().any(|path| path.len() != depth)
        || !in_tree(depth, positions.iter().copied())
    {
        return None;
    }
    // Each known node as one opening below it, whose path holds the node's sibling.
    let mut known: Vec<(usize, usize)> = positions.iter().copied().zip(0..).collect();
    known.sort_unstable();
    known.dedup_by_key(|(at, _)| *at);
    let mut sent = Vec::new();
    climb(
        depth,
        known,
        |&opening, _| opening,
        |level, _, &opening| {
            sent.push(paths[opening][level].clone());
            Some(opening)
        },
    )?;
    Some(sent)
}

/// Whether the openings `(position, leaf hash)` (any order, repeats allowed) of a tree of `depth`
/// levels hash up to `root` with the frontier at the front of `nodes`, which is then taken off it.
///
/// Refused: no opening, a position outside the tree, a repeated position with two leaf hashes, too
/// few nodes, a root that differs. Nodes left in `nodes` are the caller's to refuse: they belong to
/// the next tree, or to nothing.
pub fn verify_frontier<B>(
    root: &B::Node,
    depth: usize,
    mut openings: Vec<(usize, B::Node)>,
    nodes: &mut &[B::Node],
) -> bool
where
    B: IsMerkleTreeBackend,
{
    if !in_tree(depth, openings.iter().map(|(at, _)| *at)) {
        return false;
    }
    openings.sort_by_key(|(at, _)| *at);
    if openings
        .windows(2)
        .any(|two| two[0].0 == two[1].0 && two[0].1 != two[1].1)
    {
        return false;
    }
    openings.dedup_by_key(|(at, _)| *at);
    let mut unread = *nodes;
    let top = climb(
        depth,
        openings,
        |left, right| B::hash_new_parent(left, right),
        |_, at, known| {
            let (sibling, rest) = unread.split_first()?;
            unread = rest;
            Some(if at & 1 == 0 {
                B::hash_new_parent(known, sibling)
            } else {
                B::hash_new_parent(sibling, known)
            })
        },
    );
    let accepted = top.is_some_and(|top| top == *root);
    if accepted {
        *nodes = unread;
    }
    accepted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merkle_tree::backends::types::BatchKeccak256Backend;
    use crate::merkle_tree::merkle::MerkleTree;
    use crate::merkle_tree::proof::verify_merkle_path_from_leaf_hash;
    use alloc::collections::BTreeSet;
    use alloc::vec;
    use math::field::{element::FieldElement, goldilocks::GoldilocksField};

    type B = BatchKeccak256Backend<GoldilocksField>;
    type Node = [u8; 32];

    /// A fixed sequence of draws (splitmix64).
    struct Draws(u64);

    impl Draws {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = self.0;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((x ^ (x >> 31)) % bound as u64) as usize
        }
    }

    /// A tree of `2^depth` distinct leaves: its root, each leaf's hash and each leaf's full path.
    struct Tree {
        depth: usize,
        root: Node,
        leaves: Vec<Node>,
        paths: Vec<Vec<Node>>,
    }

    impl Tree {
        fn new(depth: usize) -> Self {
            let data: Vec<Vec<FieldElement<GoldilocksField>>> = (0..1u64 << depth)
                .map(|i| vec![(i * 7 + 3).into(), (i ^ 0x55).into()])
                .collect();
            let tree = MerkleTree::<B>::build(&data).unwrap();
            Self {
                depth,
                root: tree.root,
                leaves: data.iter().map(B::hash_data).collect(),
                paths: (0..data.len())
                    .map(|at| tree.get_proof_by_pos(at).unwrap().merkle_path)
                    .collect(),
            }
        }

        fn openings(&self, at: &[usize]) -> Vec<(usize, Node)> {
            at.iter().map(|&at| (at, self.leaves[at])).collect()
        }

        fn frontier(&self, at: &[usize]) -> Vec<Node> {
            let paths: Vec<_> = at.iter().map(|&at| self.paths[at].clone()).collect();
            frontier_of_paths(self.depth, at, &paths).expect("openings of the tree")
        }

        /// The full paths' verifier over the same openings.
        fn by_paths(&self, openings: &[(usize, Node)]) -> bool {
            openings.iter().all(|&(at, leaf)| {
                let path = &self.paths[at];
                verify_merkle_path_from_leaf_hash::<B>(path, &self.root, self.depth, at, leaf)
            })
        }

        /// The verdict, and the nodes left over.
        fn verify(&self, openings: Vec<(usize, Node)>, nodes: &[Node]) -> (bool, usize) {
            let mut left = nodes;
            let ok = verify_frontier::<B>(&self.root, self.depth, openings, &mut left);
            (ok, left.len())
        }
    }

    /// The siblings no opening gives, counted from the definition: level by level, the known
    /// nodes whose sibling is not known.
    fn count_by_definition(depth: usize, at: &[usize]) -> usize {
        let mut known: BTreeSet<usize> = at.iter().copied().collect();
        let mut count = 0;
        for _ in 0..depth {
            count += known.iter().filter(|&&i| !known.contains(&(i ^ 1))).count();
            known = known.iter().map(|i| i >> 1).collect();
        }
        count
    }

    /// One leaf, all leaves, neighbours, repeats and random draws with replacement, in the order
    /// given: the same verdict as full paths, and exactly the nodes the definition counts.
    fn position_sets(depth: usize, draws: &mut Draws) -> Vec<Vec<usize>> {
        let n = 1usize << depth;
        let mut sets = vec![
            vec![0],
            vec![n - 1],
            (0..n).collect(),
            (0..n).rev().collect(),
            vec![n / 2; 5],
            (0..n).step_by(2).collect(),
            vec![0, n - 1, 0],
        ];
        if n >= 4 {
            sets.extend([vec![1, 2], vec![2, 3], vec![3, 2, 3, 2], vec![0, 1, 2]]);
        }
        for _ in 0..40 {
            let queries = 1 + draws.below(2 * n.min(40));
            sets.push((0..queries).map(|_| draws.below(n)).collect());
        }
        sets
    }

    #[test]
    fn a_frontier_gives_the_full_paths_verdict_with_the_fewest_nodes() {
        let mut draws = Draws(7);
        for depth in 0..=9 {
            let tree = Tree::new(depth);
            for at in position_sets(depth, &mut draws) {
                let nodes = tree.frontier(&at);
                assert_eq!(
                    nodes.len(),
                    count_by_definition(depth, &at),
                    "{depth} {at:?}"
                );
                assert!(tree.by_paths(&tree.openings(&at)));
                assert_eq!(tree.verify(tree.openings(&at), &nodes), (true, 0), "{at:?}");
                // The order of the openings is no part of the encoding.
                let mut sorted = at.clone();
                sorted.sort_unstable();
                assert_eq!(tree.frontier(&sorted), nodes);
                // Nodes past the tree's own are left for the caller.
                let mut more = nodes.clone();
                more.extend([tree.root; 3]);
                assert_eq!(tree.verify(tree.openings(&at), &more), (true, 3));
            }
        }
    }

    #[test]
    fn a_changed_frontier_or_leaf_is_refused() {
        let mut draws = Draws(11);
        let tree = Tree::new(8);
        let other = [0xa5; 32];
        for at in position_sets(8, &mut draws) {
            let (openings, nodes) = (tree.openings(&at), tree.frontier(&at));
            for i in 0..nodes.len() {
                let mut bad = nodes.clone();
                bad[i][i % 32] ^= 1;
                assert!(!tree.verify(openings.clone(), &bad).0, "node {i} changed");
                let mut bad = nodes.clone();
                bad.remove(i);
                assert!(!tree.verify(openings.clone(), &bad).0, "node {i} missing");
                let mut bad = nodes.clone();
                bad.insert(i, other);
                assert!(
                    !tree.verify(openings.clone(), &bad).0,
                    "a node put in at {i}"
                );
                if i > 0 {
                    let mut bad = nodes.clone();
                    bad.swap(i - 1, i);
                    assert!(!tree.verify(openings.clone(), &bad).0, "nodes {i} swapped");
                }
            }
            for i in 0..openings.len() {
                let mut bad = openings.clone();
                bad[i].1 = other;
                assert!(!tree.by_paths(&bad));
                assert!(!tree.verify(bad, &nodes).0, "leaf {i} changed");
            }
        }
    }

    /// A repeated position with another leaf is refused wherever the honest one stands, so no
    /// opening goes unchecked because its position was seen before.
    #[test]
    fn a_repeated_position_carries_one_leaf() {
        let tree = Tree::new(5);
        let at = [9, 4, 9, 30, 9];
        let nodes = tree.frontier(&at);
        assert_eq!(tree.verify(tree.openings(&at), &nodes), (true, 0));
        for i in [0, 2, 4] {
            let mut bad = tree.openings(&at);
            bad[i].1 = tree.leaves[10];
            assert!(!tree.verify(bad, &nodes).0, "repeat {i}");
        }
    }

    #[test]
    fn positions_and_paths_outside_the_tree_are_refused() {
        let tree = Tree::new(4);
        let nodes = tree.frontier(&[3]);
        let leaf = tree.leaves[3];
        assert!(!tree.verify(Vec::new(), &[]).0, "no opening");
        assert!(
            !tree.verify(vec![(3 + 16, leaf)], &nodes).0,
            "past the last leaf"
        );
        let mut left = nodes.as_slice();
        let deep = usize::BITS as usize;
        assert!(!verify_frontier::<B>(
            &tree.root,
            deep,
            vec![(3, leaf)],
            &mut left
        ));
        assert_eq!(left.len(), nodes.len(), "a refusal takes no node");
        // A node of the tree offered as a leaf one level up: the depth is the verifier's.
        let parent = B::hash_new_parent(&tree.leaves[2], &leaf);
        assert!(!tree.verify(vec![(1, parent)], &nodes[1..]).0);
        let path = tree.paths[3].clone();
        assert!(frontier_of_paths(4, &[], &[] as &[Vec<Node>]).is_none());
        assert!(frontier_of_paths(4, &[3, 4], core::slice::from_ref(&path)).is_none());
        assert!(frontier_of_paths(4, &[16], core::slice::from_ref(&path)).is_none());
        assert!(frontier_of_paths(5, &[3], &[path]).is_none());
    }
}
