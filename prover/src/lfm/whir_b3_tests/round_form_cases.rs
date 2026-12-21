//! The round-form chain cases (`whir_b3_tests::round_form`'s) as plain parameters, built in
//! every test build (the `ported_` chain tests read them under BLAKE2b-320 too, where the BLAKE3
//! round-form suite is not built).

use multilinear::whir_chain::{
    CapPolicy, ChainConfig, FinalPoly, FirstFold, GrindBits, LeafOrder, WhirFolds,
};

/// One small chain's parameters: the security target the counts are sized
/// for is small, so the chains open tens of positions, not hundreds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    pub(crate) n: usize,
    pub(crate) lb: usize,
    pub(crate) first: Option<usize>,
    pub(crate) k: usize,
    /// `None`: today's form; `Some(s)`: the round form at shrink `s`.
    pub(crate) shrink: Option<usize>,
    pub(crate) bits: u8,
    pub(crate) grind: u8,
    pub(crate) cap: CapPolicy,
    pub(crate) leaves: LeafOrder,
    pub(crate) final_vars: Option<u8>,
    /// Under the round form: each tree's cap held to what its own openings
    /// pay for (`WhirRounds::caps_by_queries`), the policy's the ceiling.
    pub(crate) caps_by_q: bool,
}

impl Case {
    /// The same chain under today's form.
    pub(crate) fn fri(self) -> Self {
        Self {
            shrink: None,
            caps_by_q: false,
            ..self
        }
    }
}

/// The config the host proves and verifies `c` under: the counts sized by
/// `with_security_folds`, then the round form's target (which
/// `check_round_form` holds to round 0's count).
pub(crate) fn config(c: &Case) -> ChainConfig {
    let folds = c.first.map_or(WhirFolds::Uniform, |k| {
        WhirFolds::First(FirstFold::new(k).expect("a tested first fold"))
    });
    let mut cfg = ChainConfig::with_security_folds(
        c.lb,
        c.k,
        folds,
        c.n,
        c.bits,
        GrindBits::uniform(c.grind),
    );
    cfg.format.cap = c.cap;
    cfg.format.leaves = c.leaves;
    if let Some(v) = c.final_vars {
        cfg.format.final_poly = FinalPoly::vars(v).expect("a tested final width");
    }
    match c.shrink {
        Some(s) => {
            let cfg = cfg
                .with_whir_rounds(s, c.bits, c.n)
                .expect("a tested shrink");
            if c.caps_by_q {
                cfg.with_caps_by_queries().expect("a round-form config")
            } else {
                cfg
            }
        }
        None => cfg,
    }
}

/// The round-form chains every gate runs: a shrink below the fold (the rate
/// rising), equal to it (the rate fixed), the schedule the base is to run
/// (rate 1/2, first fold 4, four a round, shrink 3) at a small size, a first fold of 6,
/// natural and coset leaves, uncapped, a fixed and the automatic cap, grind
/// off and on, and a final polynomial.
pub(crate) fn cases() -> Vec<Case> {
    let c = |n, lb, first, k, shrink, grind, cap, leaves, final_vars| Case {
        n,
        lb,
        first,
        k,
        shrink: Some(shrink),
        bits: 20,
        grind,
        cap,
        leaves,
        final_vars,
        caps_by_q: false,
    };
    // Caps by Q under a cap the later trees' counts do not pay for, so the
    // rule moves a cap: natural and coset, a final polynomial, the automatic
    // policy.
    let q = |n, grind, cap, leaves, final_vars| Case {
        caps_by_q: true,
        ..c(n, 1, Some(4), 4, 3, grind, cap, leaves, final_vars)
    };
    vec![
        q(12, 4, CapPolicy::Fixed(6), LeafOrder::Coset, None),
        q(14, 0, CapPolicy::Fixed(8), LeafOrder::Natural, None),
        q(14, 4, CapPolicy::Fixed(8), LeafOrder::Coset, Some(2)),
        q(14, 0, CapPolicy::Auto, LeafOrder::Coset, None),
        // A rate rising 3 bits a round at a tiny target: the last round's
        // one query pays for no cap (height 0, the tree checked against its
        // root) where the policy's cap is 4.
        Case {
            shrink: Some(1),
            bits: 2,
            ..q(14, 0, CapPolicy::Fixed(4), LeafOrder::Natural, None)
        },
        c(
            9,
            2,
            None,
            2,
            1,
            0,
            CapPolicy::Off,
            LeafOrder::Natural,
            None,
        ),
        c(9, 2, None, 2, 2, 0, CapPolicy::Off, LeafOrder::Coset, None),
        c(
            10,
            1,
            Some(4),
            3,
            2,
            4,
            CapPolicy::Fixed(2),
            LeafOrder::Coset,
            None,
        ),
        c(
            12,
            1,
            Some(4),
            4,
            3,
            4,
            CapPolicy::Auto,
            LeafOrder::Coset,
            None,
        ),
        c(
            11,
            2,
            Some(6),
            4,
            3,
            0,
            CapPolicy::Fixed(2),
            LeafOrder::Natural,
            None,
        ),
        c(
            12,
            1,
            Some(4),
            4,
            3,
            4,
            CapPolicy::Fixed(2),
            LeafOrder::Coset,
            Some(2),
        ),
    ]
}
