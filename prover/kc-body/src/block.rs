//! A block leaf group's own pieces (the prover's `lfm::whir_block`): a table's bus share, the
//! group's commit-time out-of-domain point, its local transcript's absorbs, its local balance and
//! its fork's index.

use alloc::vec::Vec;

use crate::tr::Transcript;
use crate::{Code, KcBuild};

/// One table's share `p/q` of the bus sum as `p · ediv(1, q)`: `q · inv = 1` has no assignment
/// at `q = 0`, whatever `p` is.
pub fn emit_share<B: KcBuild>(b: &mut B, p: B::Ext, q: B::Ext) -> B::Ext {
    let one = b.ext_code(Code::One);
    let inv = b.ediv(one, q);
    b.emul(p, inv)
}

/// The commit-time out-of-domain point on a fresh sponge `t`: the group's prefix (one constant
/// run), its roots (two words each), one draw `z0` refused inside the group's `2^log_size`
/// domain; the point is `z0^(2^j)`, `j < n_stack`, from one squaring chain.
pub fn emit_commit_ood<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    prefix: &[B::LitByte],
    roots: &[B::Cell],
    n_stack: usize,
    log_size: usize,
) -> Vec<B::Ext> {
    assert!(n_stack <= log_size, "the stack lies inside its domain");
    t.absorb_const_bytes(b, prefix);
    for root in roots.chunks(2) {
        assert_eq!(root.len(), 2, "a BLAKE3 root is two words");
        let d = b.digest_of([root[0], root[1]]);
        t.absorb_root(b, &d);
    }
    let z0 = t.sample_ext(b);
    let mut powers = Vec::with_capacity(log_size + 1);
    powers.push(z0);
    for j in 0..log_size {
        let squared = b.emul(powers[j], powers[j]);
        powers.push(squared);
    }
    let one = b.ext_code(Code::One);
    crate::chain::emit_require_out_of_domain(b, powers[log_size], one);
    powers.truncate(n_stack);
    powers
}

/// A local group's transcript after its commit-time point: its answers, the local LogUp label,
/// then each table's digest (constant runs).
pub fn emit_local_absorbs<B: KcBuild, T: Transcript<B>, D: AsRef<[B::LitByte]>>(
    b: &mut B,
    t: &mut T,
    answers: &[B::Ext],
    label: &[B::LitByte],
    digests: &[D],
) {
    for answer in answers {
        t.absorb_ext(b, *answer);
    }
    t.absorb_const_bytes(b, label);
    for digest in digests {
        t.absorb_const_bytes(b, digest.as_ref());
    }
}

/// The local balance: every local tree's share ([`emit_share`]) summed in order, asserted zero.
pub fn emit_local_balance<B: KcBuild>(b: &mut B, outputs: &[(B::Ext, B::Ext)]) {
    let mut sum: Option<B::Ext> = None;
    for (p, q) in outputs {
        b.enter("local_share");
        let share = emit_share(b, *p, *q);
        sum = Some(match sum {
            None => share,
            Some(running) => b.eadd(running, share),
        });
        b.leave("local_share");
    }
    let Some(sum) = sum else {
        panic!("a local balance over no local tree");
    };
    let zero = b.ext_code(Code::Zero);
    b.assert_eq_ext(sum, zero);
}

/// A group's fork absorbs its native index: eight little-endian bytes.
pub fn absorb_fork_index<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    fork: &mut T,
    index: &[B::LitByte; 8],
) {
    fork.absorb_const_bytes(b, index);
}
