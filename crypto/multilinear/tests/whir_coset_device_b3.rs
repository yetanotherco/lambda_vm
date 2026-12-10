#![cfg(feature = "test-faults")]

//! The coset leaf order on the card under the 7-round BLAKE3 base's binary
//! trees (`whir_hash`): a round-0 tree the card commits in the coset order is
//! the host's, and a stack retired and revived over its resident columns
//! proves the whole tree's bytes whether its openings are evaluated coset by
//! coset from the stack or read from a re-encoded codeword.
//!
//! ```text
//! cargo test --release -p multilinear --features cuda,parallel,test-faults --test whir_coset_device_b3
//! ```
//!
//! (`--features cuda,test-faults` also runs this test.) Needs a GPU. The device
//! paths are asserted TAKEN, as there.
#![cfg(feature = "cuda")]

use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::merkle_tree::cap::CapPolicy;
use math::field::element::FieldElement;
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
use math::field::goldilocks::GoldilocksField as F;
use multilinear::mle::Mle;
use multilinear::stacked_eval::{Claimed, StackedCommitment, StackedProof, prove, verify};
use multilinear::stacking::{StackedLayout, borrow};
use multilinear::whir::{Domain, encode, lift_coefficients};
use multilinear::whir_chain::{
    self, ChainConfig, ChainFormat, FirstFold, GrindBits, LeafOrder, WhirFolds,
};
use multilinear::whir_commit::{CodewordCommitment, TreeDrop};

type FE = FieldElement<F>;
type EE = FieldElement<Ext>;

fn sponge() -> multilinear::whir_hash::WhirSponge {
    let mut t = multilinear::whir_hash::whir_sponge();
    t.append_bytes(b"whir-coset-device");
    t
}

fn config(leaves: LeafOrder, cap: CapPolicy) -> ChainConfig {
    config_at(leaves, cap, 2)
}

/// [`config`] at blowup `2^log_blowup` (`LAMBDA_VM_ZF_WHIR_BLOWUP=2` is 1).
///
/// The grind is 12 bits, the smallest factor the card searches
/// (`math_cuda::grinding::GRIND_MIN_FACTOR`). Every test here compares the
/// bytes of two proves. The card's search returns the smallest valid nonce,
/// so the two proves absorb the same nonce whatever the build. Below 12 bits
/// the host searches instead, and under the `parallel` feature that search
/// returns any valid nonce (rayon's `find_any`), so two proves of one chain
/// differ from the first nonce on.
fn config_at(leaves: LeafOrder, cap: CapPolicy, log_blowup: usize) -> ChainConfig {
    // Under the WHIR round form (rounds became mandatory), at the 8-bit test
    // target over the tallest stack here.
    ChainConfig {
        log_blowup,
        log_folding: 4,
        num_queries: 33,
        grind: GrindBits::uniform(math_cuda::grinding::GRIND_MIN_FACTOR),
        format: ChainFormat {
            folds: WhirFolds::First(FirstFold::new(6).unwrap()),
            cap,
            leaves,
            ..ChainFormat::DEFAULT
        },
    }
    .with_test_round_form(20)
}

fn column(num_vars: usize, seed: u64) -> Mle<F> {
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

macro_rules! bytes {
    ($proof:expr) => {
        rkyv::to_bytes::<rkyv::rancor::Error>($proof)
            .unwrap()
            .to_vec()
    };
}

/// The tests flip process-wide knobs (the stack-held openings, the encoded
/// successor), so they run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// ★ A coset-ordered chain committed on the card proves the bytes of the
/// same chain over a host tree in the coset order, and the host verifier
/// accepts it; its root is not the natural tree's.
#[test]
fn a_coset_chain_on_the_card_proves_the_host_chains_bytes() {
    let _serial = serial();
    coset_chain_on_the_card(2);
}

/// ★ Blowup 2: the same, every tree a level shallower (its depth parity
/// flipped), at a 2^18 codeword as at blowup 4.
#[test]
fn a_coset_chain_at_blowup_two_on_the_card_proves_the_host_chains_bytes() {
    let _serial = serial();
    coset_chain_on_the_card(1);
}

/// [`a_coset_chain_on_the_card_proves_the_host_chains_bytes`] at blowup
/// `2^log_blowup`, over a `2^18` codeword (above the card's commit threshold).
fn coset_chain_on_the_card(log_blowup: usize) {
    for cap in [CapPolicy::Off, CapPolicy::Fixed(2), CapPolicy::Auto] {
        let num_vars = 18 - log_blowup;
        let cfg = config_at(LeafOrder::Coset, cap, log_blowup);
        let f = column(num_vars, 3);
        let z: Vec<EE> = (0..num_vars).map(|i| EE::from(301 + i as u64)).collect();
        let y = f.evaluate_in(&z).unwrap();
        let (device, domain) = whir_chain::commit::<F>(&f, &cfg, true).unwrap();
        assert!(
            device.codeword().device().is_some(),
            "{cap}: the commit must have stayed on the card"
        );
        let host_domain = Domain::<F>::new(num_vars + cfg.log_blowup).unwrap();
        let host = CodewordCommitment::<F>::from_codeword_on_host_in(
            encode::<F, F>(&lift_coefficients(&f), &host_domain).unwrap(),
            cfg.schedule(num_vars)[0],
            LeafOrder::Coset,
        )
        .unwrap();
        assert_eq!(host.root(), device.root(), "{cap}: roots");
        let (natural, _) =
            whir_chain::commit::<F>(&f, &config_at(LeafOrder::Natural, cap, log_blowup), true)
                .unwrap();
        assert_ne!(
            natural.root(),
            device.root(),
            "{cap}: the order moves the root"
        );
        let device_proof =
            whir_chain::prove::<F, Ext, _>(&f, &z, &device, &domain, &cfg, &mut sponge()).unwrap();
        let host_proof =
            whir_chain::prove::<F, Ext, _>(&f, &z, &host, &host_domain, &cfg, &mut sponge())
                .unwrap();
        assert_eq!(
            bytes!(&device_proof),
            bytes!(&host_proof),
            "{cap}: proof bytes"
        );
        whir_chain::verify::<F, Ext, _>(
            &device_proof,
            &device.root(),
            &z,
            y,
            &domain,
            &cfg,
            &mut sponge(),
        )
        .unwrap_or_else(|e| panic!("{cap}: the verifier refused the card's proof: {e:?}"));
    }
}

/// A stack's roots and its proof.
type Proved = (Vec<[u8; 32]>, StackedProof<F, Ext>);

/// A stack committed over resident columns and opened: the whole tree's
/// proof, then the same stack retired to `drop` binary levels and revived.
struct Stack {
    layout: StackedLayout,
    columns: Vec<Mle<F>>,
    points: Vec<Vec<EE>>,
    values: Vec<EE>,
}

impl Stack {
    fn new(n_stack: usize) -> Self {
        Self::with_heights(
            n_stack,
            &[n_stack, n_stack - 1, n_stack - 1, n_stack - 2, n_stack - 3],
        )
    }

    /// Columns of `2^h` values for each `h` of `heights`, stacked in that
    /// order.
    fn with_heights(n_stack: usize, heights: &[usize]) -> Self {
        let columns: Vec<Mle<F>> = heights
            .iter()
            .enumerate()
            .map(|(i, &h)| column(h, 11 + 7 * i as u64))
            .collect();
        let points: Vec<Vec<EE>> = heights
            .iter()
            .enumerate()
            .map(|(i, &h)| {
                (0..h)
                    .map(|j| EE::from(5 + 13 * i as u64 + 3 * j as u64))
                    .collect()
            })
            .collect();
        let values = columns
            .iter()
            .zip(&points)
            .map(|(c, p)| c.evaluate_in(p).unwrap())
            .collect();
        Self {
            layout: StackedLayout::build(heights, n_stack).unwrap(),
            columns,
            points,
            values,
        }
    }

    /// The proof, whole (`drop` None) or retired and revived, under `cfg`.
    fn prove(
        &self,
        cfg: &ChainConfig,
        drop: Option<usize>,
    ) -> (Vec<[u8; 32]>, StackedProof<F, Ext>) {
        self.try_prove(cfg, drop).unwrap()
    }

    /// [`Self::prove`], its refusal returned.
    fn try_prove(
        &self,
        cfg: &ChainConfig,
        drop: Option<usize>,
    ) -> Result<Proved, multilinear::Error> {
        let refs: Vec<&Mle<F>> = self.columns.iter().collect();
        let store = multilinear::gpu::upload_columns(&refs).expect("resident columns (a GPU)");
        let committed = StackedCommitment::<F>::commit(
            self.layout.clone(),
            &borrow(&self.columns),
            Some((&store, 0)),
            cfg,
        )?;
        let roots = committed.roots();
        let stacked = match drop {
            None => committed,
            Some(drop) => committed.retire(TreeDrop::uniform(drop), cfg)?.revive(
                &borrow(&self.columns),
                Some((&store, multilinear::stacked_eval::ColumnsAt::From(0))),
                cfg,
            )?,
        };
        let proof = prove::<F, Ext, _, _>(
            &stacked,
            &borrow(&self.columns),
            Some((&store, 0)),
            &Claimed::PerColumn(&self.points),
            &self.values,
            cfg,
            &mut sponge(),
        )?;
        Ok((roots, proof))
    }

    fn verify(&self, roots: &[[u8; 32]], proof: &StackedProof<F, Ext>, cfg: &ChainConfig) {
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
        .unwrap_or_else(|e| panic!("the verifier refused a stack's proof: {e:?}"));
    }
}

/// ★ THE LEVER'S PARITY. A coset-ordered stack retired to a kept top of 16 or
/// 256 leaves and revived over its resident columns proves the whole tree's
/// bytes: with its openings evaluated coset by coset from the stack (served
/// from the stack, none fallen back; the stack assembled, and read where it
/// lies) and with them read from a re-encoded codeword. At stacks whose cosets fold 4 and 6 bits, uncapped and under the
/// production cap.
#[test]
fn a_revived_coset_stack_proves_the_whole_trees_bytes_from_the_stack_or_a_reencode() {
    let _serial = serial();
    revived_coset_stack(2);
}

/// ★ Blowup 2: the lever's parity at the rate's shapes — the kept top's cosets
/// are still `2^(k0 + 2·drop)` points, the codeword half as long.
#[test]
fn a_revived_coset_stack_at_blowup_two_proves_the_whole_trees_bytes_from_the_stack_or_a_reencode() {
    let _serial = serial();
    revived_coset_stack(1);
}

/// [`a_revived_coset_stack_proves_the_whole_trees_bytes_from_the_stack_or_a_reencode`]
/// at blowup `2^log_blowup`.
fn revived_coset_stack(log_blowup: usize) {
    // Short columns among the tall: tiles that hold several columns, or a
    // column and zeros, which the stack read in place reads value by value
    // (a tall column last, so no tile reaches past the store's end).
    let short = |n: usize| {
        vec![
            n,
            n - 1,
            3,
            5,
            4,
            7,
            6,
            3,
            8,
            n - 2,
            3,
            3,
            6,
            n - 3,
            5,
            n - 3,
        ]
    };
    for (n_stack, cap, short_columns) in [
        (18usize, CapPolicy::Auto, false),
        (18, CapPolicy::Off, false),
        (20, CapPolicy::Auto, false),
        (18, CapPolicy::Auto, true),
    ] {
        let cfg = config_at(LeafOrder::Coset, cap, log_blowup);
        let stack = if short_columns {
            Stack::with_heights(n_stack, &short(n_stack))
        } else {
            Stack::new(n_stack)
        };
        let (roots, whole) = stack.prove(&cfg, None);
        stack.verify(&roots, &whole, &cfg);
        for drop in [2usize, 4] {
            let label = format!(
                "2^{n_stack} {cap} drop {drop} blowup 2^{log_blowup} short columns {short_columns}"
            );
            // From the stack assembled, then from the stack read where it
            // lies (the third polynomial's zero tail folded unread).
            for in_place in [false, true] {
                let label = format!("{label} in place {in_place}");
                multilinear::gpu::force_coset_openings(Some(true));
                multilinear::gpu::force_coset_inplace(Some(in_place));
                let served = multilinear::gpu::coset_openings();
                let fell_back = multilinear::gpu::coset_fallbacks();
                let read_in_place = multilinear::gpu::coset_inplace_opens();
                let assembled = multilinear::gpu::coset_inplace_assembled();
                let (zero, _) = multilinear::gpu::coset_inplace_tiles();
                let (again, from_stack) = stack.prove(&cfg, Some(drop));
                assert_eq!(again, roots, "{label}: roots");
                let opened = multilinear::gpu::coset_openings() - served;
                assert!(
                    opened > 0,
                    "{label}: the openings must have been served from the stack"
                );
                assert_eq!(
                    multilinear::gpu::coset_fallbacks(),
                    fell_back,
                    "{label}: nothing re-encoded"
                );
                assert_eq!(
                    multilinear::gpu::coset_inplace_opens() - read_in_place,
                    if in_place { opened } else { 0 },
                    "{label}: every opening read the stack in place, or none"
                );
                assert_eq!(
                    multilinear::gpu::coset_inplace_assembled(),
                    assembled,
                    "{label}: no stack assembled after all"
                );
                assert_eq!(
                    multilinear::gpu::coset_inplace_tiles().0 > zero,
                    in_place,
                    "{label}: zero tiles folded unread only in place"
                );
                assert_eq!(
                    bytes!(&from_stack),
                    bytes!(&whole),
                    "{label}: from the stack"
                );
            }
            multilinear::gpu::force_coset_inplace(None);
            multilinear::gpu::force_coset_openings(Some(false));
            let served = multilinear::gpu::coset_openings();
            let (_, reencoded) = stack.prove(&cfg, Some(drop));
            assert_eq!(
                multilinear::gpu::coset_openings(),
                served,
                "{label}: off is off"
            );
            assert_eq!(
                bytes!(&reencoded),
                bytes!(&whole),
                "{label}: from a re-encode"
            );
            multilinear::gpu::force_coset_openings(None);
        }
    }
}

/// ★ Under the coset order a round-0 codeword on the card is never folded,
/// and under the WHIR round form no successor is: each is the bound message
/// encoded. So a successor the card does not encode no longer refuses the
/// prove (`Error::CosetSuccessorNotEncoded`, which a chain of two rounds or
/// more cannot reach): with the knob off the card encodes it all the same,
/// and with the card declining the encode the host encodes it from the
/// message read back — for a stack committed on the card and one revived over
/// its columns, each path shown taken by its counters, each proving the whole
/// tree's bytes. The natural order under the same forcing does the same.
///
/// And the two fallbacks of the opening, each passing with the whole tree's
/// bytes and the host fallback counted: the factors kept on the host (the card
/// declined the opening: the shared one and the uploaded one both), whose
/// successors are encoded on the host from the message they bound; and only
/// the shared opening declined, whose host tables are uploaded to the card, so
/// the card encodes.
#[test]
fn a_coset_successor_the_card_does_not_encode_is_encoded_on_the_host_never_folded() {
    let _serial = serial();
    let coset = config(LeafOrder::Coset, CapPolicy::Auto);
    let natural = config(LeafOrder::Natural, CapPolicy::Auto);
    let stack = Stack::new(18);
    let (_, natural_whole) = stack.prove(&natural, None);
    let (_, whole) = stack.prove(&coset, None);
    let chains = stack.layout.num_polys() as u64;
    // A chain commits a successor in every round but its last: three at this
    // stack, whose schedule is [6, 4, 4, 4] (First(6), then folds of 4).
    assert_eq!(coset.schedule(18), [6, 4, 4, 4]);
    let successors = chains * (coset.rounds(18) as u64 - 1);
    /// Successors the card encoded, encodes it declined, round-form
    /// successors encoded on the host, openings built on the host, and coset
    /// successors encoded on the host outside the round form.
    fn counters() -> [u64; 5] {
        [
            multilinear::gpu::encoded_successors(),
            multilinear::gpu::encode_declines(),
            multilinear::gpu::round_form_host_encodes(),
            multilinear::gpu::open_host_fallbacks(),
            multilinear::gpu::coset_host_encodes(),
        ]
    }
    fn moved(before: [u64; 5]) -> [u64; 5] {
        let now = counters();
        std::array::from_fn(|i| now[i] - before[i])
    }
    type Force = fn(bool);
    // What a prove moves under each forcing: with the knob off every
    // successor is encoded on the card; with the card declining, each chain's
    // round-0 encode is asked for and declined, and the host encodes it and
    // every later one (their codewords are then the host's, so the card is
    // not asked again).
    let paths: [(&str, Force, [u64; 5]); 2] = [
        (
            "the knob off",
            |on| multilinear::gpu::force_encode_successor(on.then_some(false)),
            [successors, 0, 0, 0, 0],
        ),
        (
            "the card declining the encode",
            multilinear::gpu::force_encode_decline,
            [0, chains, successors, 0, 0],
        ),
    ];
    for (name, force, expected) in paths {
        for drop in [None, Some(4)] {
            let label = format!("{name}, drop {drop:?}");
            force(true);
            let before = counters();
            let coset_proof = stack.try_prove(&coset, drop);
            let coset_moved = moved(before);
            let before = counters();
            let natural_proof = stack.try_prove(&natural, drop);
            let natural_moved = moved(before);
            force(false);
            let (_, coset_proof) =
                coset_proof.unwrap_or_else(|e| panic!("{label}: the coset order encodes: {e:?}"));
            assert_eq!(bytes!(&coset_proof), bytes!(&whole), "{label}: coset bytes");
            let (_, natural_proof) = natural_proof
                .unwrap_or_else(|e| panic!("{label}: the natural order encodes: {e:?}"));
            assert_eq!(
                bytes!(&natural_proof),
                bytes!(&natural_whole),
                "{label}: natural bytes"
            );
            assert_eq!(coset_moved, expected, "{label}: the coset order's counters");
            assert_eq!(
                natural_moved, expected,
                "{label}: the natural order's counters"
            );
        }
    }
    // Every forcing undone: the coset stack proves again, retired as whole.
    let (_, again) = stack.prove(&coset, Some(4));
    assert_eq!(bytes!(&again), bytes!(&whole));
    // The factors kept on the host: the successor is encoded there, from the
    // message they bound, and the coset prove passes with the same bytes.
    for drop in [None, Some(4)] {
        let label = format!("the factors kept on the host, drop {drop:?}");
        let (host, encodes) = (
            multilinear::gpu::open_host_fallbacks(),
            multilinear::gpu::round_form_host_encodes(),
        );
        multilinear::gpu::force_shared_open_declined(true);
        multilinear::gpu::force_device_open_declined(true);
        let encoded = stack.try_prove(&coset, drop);
        multilinear::gpu::force_device_open_declined(false);
        multilinear::gpu::force_shared_open_declined(false);
        let (_, encoded) =
            encoded.unwrap_or_else(|e| panic!("{label}: the host encodes the successor: {e:?}"));
        assert!(
            multilinear::gpu::open_host_fallbacks() > host,
            "{label}: the host fallback counted"
        );
        assert_eq!(
            multilinear::gpu::round_form_host_encodes() - encodes,
            successors,
            "{label}: every successor encoded on the host"
        );
        assert_eq!(
            bytes!(&encoded),
            bytes!(&whole),
            "{label}: the whole tree's bytes"
        );
    }
    // Only the shared opening declined: the host's tables go to the card, the
    // successor is encoded, and the coset prove passes with the same bytes.
    for drop in [None, Some(4)] {
        let host = multilinear::gpu::open_host_fallbacks();
        multilinear::gpu::force_shared_open_declined(true);
        let uploaded = stack.try_prove(&coset, drop);
        multilinear::gpu::force_shared_open_declined(false);
        let (_, uploaded) = uploaded
            .unwrap_or_else(|e| panic!("drop {drop:?}: the uploaded factors encode: {e:?}"));
        assert!(
            multilinear::gpu::open_host_fallbacks() > host,
            "drop {drop:?}: the host's tables were built (counted)"
        );
        assert_eq!(
            bytes!(&uploaded),
            bytes!(&whole),
            "drop {drop:?}: the same bytes"
        );
    }
}

/// The natural order on the card is untouched: a retired natural stack still
/// proves its whole tree's bytes, and nothing is served from a stack.
#[test]
fn a_revived_natural_stack_is_untouched() {
    let _serial = serial();
    let cfg = config(LeafOrder::Natural, CapPolicy::Auto);
    let stack = Stack::new(18);
    let (roots, whole) = stack.prove(&cfg, None);
    let served = multilinear::gpu::coset_openings();
    let (again, revived) = stack.prove(&cfg, Some(4));
    assert_eq!(again, roots);
    assert_eq!(multilinear::gpu::coset_openings(), served);
    assert_eq!(bytes!(&revived), bytes!(&whole));
    stack.verify(&roots, &whole, &cfg);
}
