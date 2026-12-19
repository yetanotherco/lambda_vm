//! The stacked opening's weight (the prover's `lfm::whir_stacked`), over a decided plan.

use alloc::vec;
use alloc::vec::Vec;

use crate::{Code, KcBuild};

/// One column's claim: its point (on its own cube) and its weight.
#[derive(Clone, Copy, Debug)]
pub struct ColumnClaim<'a, E> {
    pub point: &'a [E],
    pub weight: E,
}

/// A polynomial's weight, decided from its layout and from which columns share a claimed point:
/// the corner-indicator prefix tree (`parents[k]`, `k >= 1`: the depth-`k − 1` nodes whose two
/// children are formed, increasing), then the groups of columns sharing a point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPlan {
    pub parents: Vec<Vec<usize>>,
    pub groups: Vec<WeightGroup>,
}

/// Columns sharing one claimed point: the leader's column and prefix length (its `eq` reads the
/// point against the stacked point past the prefix), then every member's column, its depth and
/// its node index in the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightGroup {
    pub leader: usize,
    pub prefix: usize,
    pub members: Vec<(usize, usize, usize)>,
}

/// `Σ_groups eq(point, at[prefix..]) · Σ_members indicator · weight`; no column of the
/// polynomial (`None`) is one pooled zero.
pub fn emit_weight_at<B: KcBuild>(
    b: &mut B,
    plan: Option<&WeightPlan>,
    claims: &[ColumnClaim<'_, B::Ext>],
    at: &[B::Ext],
) -> B::Ext {
    b.enter("emit_weight_at");
    let Some(plan) = plan else {
        let zero = b.ext_code(Code::Zero);
        b.leave("emit_weight_at");
        return zero;
    };
    let one = b.ext_code(Code::One);
    let parents = &plan.parents;
    // `nodes[k]`: the formed depth-`k` nodes as (index, value), in increasing index order.
    let mut nodes: Vec<Vec<(usize, B::Ext)>> = Vec::with_capacity(parents.len());
    nodes.push(vec![(0, one)]);
    for k in 1..parents.len() {
        b.enter("weight_not_at");
        let not_at = b.esub(one, at[k - 1]);
        b.leave("weight_not_at");
        let above = &nodes[k - 1];
        let mut level = Vec::with_capacity(2 * parents[k].len());
        let mut at_above = 0usize;
        for &parent in &parents[k] {
            b.enter("weight_pair");
            while above[at_above].0 != parent {
                at_above += 1;
            }
            let value = above[at_above].1;
            let low = b.emul(value, not_at);
            let high = b.esub(value, low);
            level.push((2 * parent, low));
            level.push((2 * parent + 1, high));
            b.leave("weight_pair");
        }
        nodes.push(level);
    }
    let node = |depth: usize, index: usize| -> B::Ext {
        let level = &nodes[depth];
        match level.binary_search_by_key(&index, |&(i, _)| i) {
            Ok(at) => level[at].1,
            Err(_) => panic!("every column's prefix is a formed node"),
        }
    };
    let mut total: Option<B::Ext> = None;
    for group in &plan.groups {
        b.enter("weight_group");
        let eq_low = crate::poly::emit_eq_eval(b, claims[group.leader].point, &at[group.prefix..]);
        let mut inner: Option<B::Ext> = None;
        for &(column, depth, index) in &group.members {
            b.enter("weight_column");
            let indicator = node(depth, index);
            let weight = claims[column].weight;
            inner = Some(match inner {
                None => b.emul(indicator, weight),
                Some(acc) => b.emul_add(indicator, weight, acc),
            });
            b.leave("weight_column");
        }
        let inner = match inner {
            Some(v) => v,
            None => panic!("a group holds at least one column"),
        };
        total = Some(match total {
            None => b.emul(eq_low, inner),
            Some(acc) => b.emul_add(eq_low, inner, acc),
        });
        b.leave("weight_group");
    }
    let out = match total {
        Some(v) => v,
        None => panic!("a non-empty polynomial has at least one group"),
    };
    b.leave("emit_weight_at");
    out
}
