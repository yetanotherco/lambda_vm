//! PoC (zf/blake2b-hash): width adapters between the WHIR node
//! ([`multilinear::whir_commit::Commitment`], 40 bytes under `blake2b-320`)
//! and the recursion's 32-byte BLAKE3 words. At the default width both are
//! the identity. Under `blake2b-320` the recursion does not verify a base
//! proof (its in-circuit hash is BLAKE3); these only keep it compiling.
//!
//! [`BindHash`] is the hash of the host's binding digests (a block's id, a
//! cluster leaf's or join's bound, a level's program id and its column
//! digests): one node wide, so a 160-bit build binds at 160 bits.

use multilinear::whir_commit::Commitment;

/// The hash of a binding digest, one node wide. At 32-byte nodes (the
/// default and `blake2b-256`) Keccak-256: today's bytes. Under `blake2b-320`
/// BLAKE2b-320 (RFC 7693 with a 40-byte digest, the build's own hash): a
/// 32-byte digest caps collisions at 128 bits, and BLAKE2b-320 is the one
/// 40-byte hash the build already runs, so no second wide hash joins it.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) type BindHash = crypto::hash::platform_keccak::PlatformKeccak256;
/// See the default's docs.
#[cfg(feature = "blake2b-320")]
pub(crate) type BindHash = crypto::hash::blake2b::Blake2b320;

// The binding digest fills a node exactly.
const _: () = assert!(
    <<BindHash as digest::OutputSizeUser>::OutputSize as digest::typenum::Unsigned>::USIZE
        == multilinear::whir_hash::WHIR_DIGEST_BYTES
);

/// A finished [`BindHash`] as a node.
pub(crate) fn bind_node(h: BindHash) -> Commitment {
    digest::Digest::finalize(h).into()
}

/// [`BindHash`] of `bytes`: a block's id over its statement bytes.
pub(crate) fn bind_digest(bytes: &[u8]) -> Commitment {
    let mut h = <BindHash as digest::Digest>::new();
    digest::Digest::update(&mut h, bytes);
    bind_node(h)
}

/// The first 32 bytes of a node.
pub(crate) fn to32(x: impl AsRef<[u8]>) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&x.as_ref()[..32]);
    out
}

/// A 32-byte digest as a node, zero-padded.
pub(crate) fn from32(x: impl AsRef<[u8]>) -> Commitment {
    let mut out = [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
    out[..32].copy_from_slice(&x.as_ref()[..32]);
    out
}

/// Under `blake2b-320` every identity this module hashes is 40 bytes, and a
/// change in its last 8 bytes (past a 32-byte digest) is refused where the
/// identity is checked. At 32-byte nodes the same tests pin today's bytes.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::block_node::{BlockLayout, ID_WORDS};
    use crate::lfm::whir_block::{claims_block, id_words, out_halves};
    use crate::lfm::word::{LfmWord, base_word};
    use crate::tables::types::FE;
    use multilinear::whir_hash::WHIR_DIGEST_BYTES;

    /// A top's published words for the block `id` and `output` in `layout`
    /// (the state zero).
    fn top_words(layout: &BlockLayout, id: &Commitment, output: &[u8]) -> Vec<(u32, LfmWord)> {
        let mut words = id_words(id).to_vec();
        words.resize(layout.state(layout.state_words), base_word(FE::zero()));
        words.extend(out_halves(output).into_iter().map(base_word));
        words
            .into_iter()
            .enumerate()
            .map(|(i, w)| (i as u32, w))
            .collect()
    }

    #[test]
    fn a_binding_digest_is_keccak_at_32_bytes_and_blake2b_320_under_320() {
        let id = bind_digest(b"statement");
        assert_eq!(id.len(), WHIR_DIGEST_BYTES);
        assert_eq!(ID_WORDS, crate::lfm::edsl::NODE_WORDS);
        #[cfg(not(feature = "blake2b-320"))]
        {
            // Today's bytes: Keccak-256, two id words.
            use digest::Digest;
            let want: [u8; 32] =
                crypto::hash::platform_keccak::PlatformKeccak256::digest(b"statement").into();
            assert_eq!(id, want);
            assert_eq!(ID_WORDS, 2);
        }
        #[cfg(feature = "blake2b-320")]
        {
            use digest::Digest;
            let want: [u8; 40] = crypto::hash::blake2b::Blake2b320::digest(b"statement").into();
            assert_eq!(id, want);
            assert_eq!(ID_WORDS, 3);
            // The tail is hash output, not padding.
            assert_ne!(id[32..], [0u8; 8]);
            assert_ne!(bind_digest(b"statemenu")[32..], id[32..]);
        }
    }

    /// The block id: every byte, the BLAKE2b-320 tail included, moves its
    /// published words, and [`claims_block`] (the verifier's `top_claims`)
    /// refuses a top that publishes another id.
    #[test]
    fn a_block_id_binds_its_every_byte_where_the_top_is_claimed() {
        let id = bind_digest(b"statement");
        let output = b"block output".to_vec();
        let layout = BlockLayout::top(2, out_halves(&output).len());
        let words_of = |id: &Commitment| top_words(&layout, id, &output);
        assert!(claims_block(&layout, &id, &output, &words_of(&id)));
        #[cfg(feature = "blake2b-320")]
        assert_ne!(id_words(&id)[2], [FE::zero(); 4], "the third id word");
        for k in 0..WHIR_DIGEST_BYTES {
            let mut other = id;
            other[k] ^= 1;
            assert_ne!(id_words(&other), id_words(&id), "id byte {k} is published");
            assert!(
                !claims_block(&layout, &id, &output, &words_of(&other)),
                "a top publishing id byte {k} changed is refused"
            );
        }
    }

    /// A range cluster's bound: every byte of the block id it binds moves it,
    /// and under `blake2b-320` its tail is hash output. It is checked through
    /// the leaf's program id (`LeafArtifacts::into_artifacts` derives the id
    /// under the coordinator's bound; see `wlfm`'s `program_id_width_tests`).
    #[test]
    fn a_range_bound_binds_every_byte_of_the_block_id() {
        use crate::lfm::cluster_levels::range_bound;
        let id = bind_digest(b"statement");
        let map = [0u8, 1, 1, 0];
        let bound = range_bound(b"tag", &id, 4, &map, Some(1));
        assert_eq!(bound.len(), WHIR_DIGEST_BYTES);
        #[cfg(feature = "blake2b-320")]
        assert_ne!(bound[32..], [0u8; 8], "the bound's tail is hash output");
        for k in 0..WHIR_DIGEST_BYTES {
            let mut other = id;
            other[k] ^= 1;
            let moved = range_bound(b"tag", &other, 4, &map, Some(1));
            assert_ne!(moved, bound, "id byte {k} moves the bound");
            #[cfg(feature = "blake2b-320")]
            assert_ne!(
                moved[32..],
                bound[32..],
                "id byte {k} moves the bound's tail"
            );
        }
    }

    /// The ELF digest: one node wide, whole in the statement bytes the block
    /// id hashes, so an ELF digest with any byte changed (its BLAKE2b-320
    /// tail included) gives another id, which `claims_block` refuses.
    #[test]
    fn an_elf_digest_binds_its_every_byte_into_the_block_id() {
        let digest = crate::statement::elf_digest(b"an elf");
        assert_eq!(digest, bind_digest(b"an elf"));
        #[cfg(feature = "blake2b-320")]
        assert_ne!(
            digest[32..],
            [0u8; 8],
            "the ELF digest's tail is hash output"
        );
        let counts = crate::TableCounts {
            cpu: 1,
            lt: 1,
            memw: 0,
            memw_aligned: 0,
            load: 0,
            mul: 0,
            dvrm: 0,
            shift: 0,
            branch: 0,
            memw_register: 0,
            eq: 0,
            bytewise: 0,
            store: 0,
            cpu32: 0,
            keccak: 0,
            keccak_rnd: 0,
            ecsm: 0,
            ecdas: 0,
            hint: 0,
            copy: 0,
            blake3: 0,
            is_wh: 0,
            ecrec: 0,
        };
        let output = b"block output".to_vec();
        let statement = crate::block_whir::BlockStatement {
            table_num_vars: &[4],
            runtime_page_ranges: &[],
            table_counts: &counts,
            public_output: &output,
            num_private_input_pages: 0,
            groups: &[],
            fused_memory: [0; 2],
            word_memory: [0; 7],
            call_tables: &[],
        };
        let config = crate::lfm::wlfm::wlfm_config(crate::lfm::wlfm::WlfmRate::Two, &[(4, 1)]);
        let tag = b"tag";
        let bytes =
            |d: &Commitment| crate::block_whir::block_statement_bytes(statement, tag, d, &config);
        let honest = bytes(&digest);
        assert_eq!(
            &honest[tag.len()..tag.len() + WHIR_DIGEST_BYTES],
            &digest[..]
        );
        let id = bind_digest(&honest);
        let layout = BlockLayout::top(2, out_halves(&output).len());
        assert!(claims_block(
            &layout,
            &id,
            &output,
            &top_words(&layout, &id, &output)
        ));
        for k in 0..WHIR_DIGEST_BYTES {
            let mut other = digest;
            other[k] ^= 1;
            let other_id = bind_digest(&bytes(&other));
            assert_ne!(other_id, id, "ELF digest byte {k} moves the id");
            assert!(
                !claims_block(
                    &layout,
                    &id,
                    &output,
                    &top_words(&layout, &other_id, &output)
                ),
                "a top for ELF digest byte {k} changed is refused"
            );
        }
    }

    /// A small local group for the table-digest tests: its layout, its
    /// round-0 roots (40 bytes with nonzero tails under `blake2b-320`), its
    /// answers and a chain config.
    fn local_group() -> (
        multilinear::stacking::StackedLayout,
        Vec<Commitment>,
        Vec<crate::tables::types::FEE>,
        multilinear::whir_chain::ChainConfig,
    ) {
        use crate::tables::types::FEE;
        use multilinear::whir_chain::{ChainConfig, ChainFormat, GrindBits};
        let layout = multilinear::stacking::StackedLayout::build(&[4, 4, 4], 5).unwrap();
        let config = ChainConfig {
            log_blowup: 2,
            log_folding: 2,
            num_queries: 3,
            grind: GrindBits::default(),
            format: ChainFormat::DEFAULT,
        }
        .with_test_round_form(24);
        let trees = multilinear::stacked_eval::round0_trees(layout.num_polys(), &config).len();
        let roots: Vec<Commitment> = (0..trees).map(|k| bind_digest(&[b'r', k as u8])).collect();
        let answers: Vec<FEE> = (0..layout.num_polys())
            .map(|k| FEE::from(3 + 2 * k as u64))
            .collect();
        (layout, roots, answers, config)
    }

    /// Two real table digests ([`stark::multilinear_block::table_digest`]).
    fn table_digests() -> Vec<stark::multilinear_block::TableDigest> {
        use stark::multilinear_block::table_digest;
        type T = multilinear::whir_hash::WhirSponge;
        vec![
            table_digest::<crate::tables::types::GoldilocksExtension, T>(4, 7, 0, &[]),
            table_digest::<crate::tables::types::GoldilocksExtension, T>(5, 9, 2, &[]),
        ]
    }

    /// ★ A table's digest is the block transcript hash's binding state over
    /// [`stark::multilinear_block::TABLE_DIGEST_LABEL`] and its words,
    /// serialized here by hand: one node wide. At 32-byte nodes (the default
    /// and `blake2b-256`) it is `state()`, today's (03aee4d98's) digest byte
    /// for byte, so a class key and every local transcript keep their bytes;
    /// under `blake2b-320` it is the whole BLAKE2b-320 output, whose first
    /// 32 bytes are the old digest and whose 8-byte tail is hash output.
    #[test]
    fn a_table_digest_is_the_binding_state_one_node_wide() {
        use crypto::fiat_shamir::is_transcript::IsTranscript;
        use stark::multilinear_block::{TABLE_DIGEST_LABEL, table_digest};
        type T = multilinear::whir_hash::WhirSponge;
        let digest = table_digest::<crate::tables::types::GoldilocksExtension, T>(4, 7, 2, &[]);
        assert_eq!(digest.len(), WHIR_DIGEST_BYTES);
        // The words by hand: height, width, preprocessed count, no interaction.
        let mut bytes = TABLE_DIGEST_LABEL.to_vec();
        for word in [4u64, 7, 2, 0] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let mut by_hand = multilinear::whir_hash::whir_sponge();
        by_hand.append_bytes(&bytes);
        assert_eq!(
            digest.to_vec(),
            by_hand.binding_state(),
            "the binding state"
        );
        assert_eq!(digest[..32], by_hand.state(), "the squeeze is its head");
        #[cfg(not(feature = "blake2b-320"))]
        assert_eq!(
            digest.to_vec(),
            by_hand.state().to_vec(),
            "at 32-byte nodes the digest is today's `state()`"
        );
        #[cfg(feature = "blake2b-320")]
        {
            use digest::Digest;
            assert_eq!(WHIR_DIGEST_BYTES, 40);
            assert_ne!(digest[32..], [0u8; 8], "the tail is hash output");
            // An independent BLAKE2b-320 of the same bytes.
            let want: [u8; 40] = crypto::hash::blake2b::Blake2b320::digest(&bytes).into();
            assert_eq!(digest, want, "BLAKE2b-320 of the label and the words");
        }
    }

    /// ★ Every byte of every table digest, its BLAKE2b-320 tail (bytes 32..40)
    /// included, moves a local group's `(z_g, α_g)`
    /// ([`stark::multilinear_block::local_challenges`]).
    #[test]
    fn every_byte_of_a_table_digest_moves_the_local_challenges() {
        use stark::multilinear_block::local_challenges;
        use stark::multilinear_table::batched::LocalBinding;
        type T = multilinear::whir_hash::WhirSponge;
        let (layout, roots, answers, config) = local_group();
        let digests = table_digests();
        let at = |digests: &[stark::multilinear_block::TableDigest]| {
            let (z, alpha, _) = local_challenges::<crate::tables::types::GoldilocksExtension, T>(
                2,
                &layout,
                &roots,
                &answers,
                digests,
                &config,
                LocalBinding::ALL,
            )
            .expect("the local challenges");
            (z, alpha)
        };
        let base = at(&digests);
        for t in 0..digests.len() {
            for k in 0..WHIR_DIGEST_BYTES {
                let mut moved = digests.clone();
                moved[t][k] ^= 1;
                let (z, alpha) = at(&moved);
                assert_ne!(z, base.0, "digest {t} byte {k} moves z_g");
                assert_ne!(alpha, base.1, "digest {t} byte {k} moves alpha_g");
            }
        }
    }
}
