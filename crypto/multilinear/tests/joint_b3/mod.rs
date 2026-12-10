//! The setup the two joint-tree device suites share
//! (`whir_joint_streamed_device_b3`, `whir_joint_tree_device_b3`): the
//! BLAKE3 chain configuration, the test columns, the three stack shapes, the
//! verifier call and the host-only reference. Each suite keeps its own
//! `Stack::try_prove` (one commits to retire and may stream, the other
//! commits whole and retires after), its own lock and its own counters: this
//! module is compiled into each binary separately.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::element::FieldElement;
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
use math::field::goldilocks::GoldilocksField as F;
use multilinear::gpu;
use multilinear::mle::Mle;
use multilinear::stacked_eval::{Claimed, StackedProof, verify};
use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;
use multilinear::whir_chain::{
    ChainConfig, ChainFormat, FirstFold, GrindBits, GroupFold, LeafOrder, Round0Trees, WhirFolds,
};

pub type FE = FieldElement<F>;
pub type EE = FieldElement<Ext>;

pub fn sponge() -> multilinear::whir_hash::WhirSponge {
    let mut t = multilinear::whir_hash::whir_sponge();
    t.append_bytes(b"whir-joint-tree-device-b3");
    t
}

/// First6 then uniform4, one chain and one round-0 tree per run of up to
/// four, the coset order, no grind (its nonce is not reproducible across two
/// searches).
pub fn config(round0: Round0Trees) -> ChainConfig {
    // Under the WHIR round form (rounds became mandatory), at the 8-bit test
    // target over the tallest stack here.
    ChainConfig {
        log_blowup: 2,
        log_folding: 4,
        num_queries: 33,
        grind: GrindBits::default(),
        format: ChainFormat {
            folds: WhirFolds::First(FirstFold::new(6).unwrap()),
            group: GroupFold::Indexed,
            leaves: LeafOrder::Coset,
            round0,
            ..ChainFormat::DEFAULT
        },
    }
    .with_test_round_form(27)
}

pub fn column(num_vars: usize, seed: u64) -> Mle<F> {
    Mle::new(
        (0..(1u64 << num_vars))
            .map(|i| {
                FE::from(
                    i.wrapping_add(seed)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(17)
                        >> 11,
                )
            })
            .collect(),
    )
    .unwrap()
}

pub fn bytes(proof: &StackedProof<F, Ext>) -> Vec<u8> {
    rkyv::to_bytes::<rkyv::rancor::Error>(proof)
        .unwrap()
        .to_vec()
}

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The roots and the proof.
pub type Proved = (Vec<[u8; 32]>, StackedProof<F, Ext>);

pub struct Stack {
    pub name: &'static str,
    pub layout: StackedLayout,
    pub columns: Vec<Mle<F>>,
    pub points: Vec<Vec<EE>>,
    pub values: Vec<EE>,
}

impl Stack {
    pub fn new(name: &'static str, heights: &[usize], n_stack: usize) -> Self {
        let columns: Vec<Mle<F>> = heights
            .iter()
            .enumerate()
            .map(|(i, &h)| column(h, 41 + 5 * i as u64))
            .collect();
        let points: Vec<Vec<EE>> = heights
            .iter()
            .enumerate()
            .map(|(i, &h)| {
                (0..h)
                    .map(|j| EE::from(7 + 11 * i as u64 + 3 * j as u64))
                    .collect()
            })
            .collect();
        let values = columns
            .iter()
            .zip(&points)
            .map(|(c, p)| c.evaluate_in(p).unwrap())
            .collect();
        let layout = StackedLayout::build(heights, n_stack).unwrap();
        Self {
            name,
            layout,
            columns,
            points,
            values,
        }
    }

    /// One run of three polynomials over `2^18`: one joint tree, 1,536-byte
    /// leaves.
    pub fn run_of_three() -> Self {
        let stack = Self::new("a run of three", &[18, 17, 17, 16, 15], 18);
        assert_eq!(stack.layout.num_polys(), 3, "one run of three");
        stack
    }

    /// Six polynomials over `2^18`: a run of four (2,048-byte leaves) and a
    /// run of two (1,024 bytes).
    pub fn runs_of_four_and_two() -> Self {
        let stack = Self::new("runs [4, 2]", &[18; 6], 18);
        assert_eq!(stack.layout.num_polys(), 6, "six polynomials");
        stack
    }

    /// Five polynomials: a run of four and a polynomial alone (its own tree).
    pub fn runs_of_four_and_one() -> Self {
        let stack = Self::new("runs [4, 1]", &[18; 5], 18);
        assert_eq!(stack.layout.num_polys(), 5, "five polynomials");
        stack
    }

    pub fn verify(
        &self,
        roots: &[[u8; 32]],
        proof: &StackedProof<F, Ext>,
        cfg: &ChainConfig,
        label: &str,
    ) {
        let domain = Domain::<F>::new(self.layout.n_stack() + cfg.log_blowup).unwrap();
        verify::<F, Ext, _>(
            proof,
            &self.layout,
            roots,
            &Claimed::PerColumn(&self.points),
            &self.values,
            &domain,
            cfg,
            &mut sponge(),
        )
        .unwrap_or_else(|e| panic!("{label}: the verifier refused: {e:?}"));
    }

    /// The same group proved on the host alone.
    pub fn on_the_host(&self, cfg: &ChainConfig) -> Proved {
        gpu::force_host_whir_commit(true);
        gpu::force_shared_open_declined(true);
        let host = self.try_prove(cfg, None);
        gpu::force_shared_open_declined(false);
        gpu::force_host_whir_commit(false);
        host.unwrap_or_else(|e| panic!("{}: the host run: {e:?}", self.name))
    }
}
