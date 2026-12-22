//! Test-only helpers of the parent module, kept out of its shipped code.

use super::*;

thread_local! {
    /// Test only: on this thread, a block statement is the one before the call
    /// tables: the tag `LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V2` and, under the
    /// word memory format, no call-table words after the word counts. A block
    /// that states no call table then absorbs what a build before them
    /// absorbs, so it proves that build's bytes (the check across builds that
    /// the call tables changed nothing else).
    pub(crate) static STATEMENT_BEFORE_CALL_TABLES: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

thread_local! {
    /// Test only: on this thread, a statement's tag leaves its GKR ladder's
    /// word out (the tag's mutation). Thread-local, so a test that sets it
    /// moves no other test's statement.
    pub(crate) static LADDER_TAG_OMITTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl BlockFormat {
    /// Tests only: the process's WHIR format ([`ZfFormat::global`]) on
    /// [`pinned`](Self::pinned)'s fields.
    pub fn production() -> Self {
        Self {
            zf: *ZfFormat::global(),
            ..Self::pinned()
        }
    }

    /// Tests only: [`production`](Self::production) on the BLAKE3 base's
    /// group size, round form, ladder and KECCAK_RND form.
    pub(crate) fn base_production() -> Self {
        Self {
            group_polys: B3_BASE_GROUP_POLYS,
            b3_rounds: B3Rounds::WHIR3,
            argue: ArgueFormat::BATCHED.with_ladder(B3_BASE_GKR_DEFAULT),
            keccak_rnd: B3_BASE_KECCAK_RND,
            ..Self::production()
        }
    }

    /// Tests only: the fixtures' format before the BLAKE3 base's family:
    /// [`ZfFormat::DEFAULT`],
    /// [`LeafQuery::Lean`](crate::lfm::whir_chain::LeafQuery::Lean), three
    /// polynomials a group, the one-layer ladder and the WHIR round form.
    /// [`DEFAULT`](Self::DEFAULT) is the product's.
    pub fn pinned() -> Self {
        Self {
            zf: ZfFormat::DEFAULT,
            group_polys: BLOCK_GROUP_POLYS,
            b3_rounds: B3Rounds::WHIR3,
            max_groups: BLOCK_MAX_GROUPS,
            prepared: true,

            leaf_query: crate::lfm::whir_chain::LeafQuery::Lean,
            argue: ArgueFormat::BATCHED,
            group: GroupFold::Indexed,
            keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Lean,
            ecdas: crate::tables::ecdas::EcdasForm::Halves,
            page_run_log2: BLOCK_PAGE_RUN_LOG2,
        }
    }

    /// [`pinned`](Self::pinned) with each group's stacked polynomials opened
    /// per `group`, the verifier's named choice.
    pub fn pinned_with(group: GroupFold) -> Self {
        Self {
            group,
            ..Self::pinned()
        }
    }

    /// This format with KECCAK_RND's byte checks as `keccak_rnd` sends them:
    /// a named constant the prover and
    /// the verifier of one block both take, never read from a proof.
    pub fn with_keccak_rnd(self, keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm) -> Self {
        Self { keccak_rnd, ..self }
    }

    /// This format with its page tables at runs of up to `2^page_run_log2`
    /// pages ([`Self::page_run_log2`]): a named constant the prover and the
    /// verifier of one block both take, never read from a proof.
    pub fn with_page_run(self, page_run_log2: u8) -> Self {
        Self {
            page_run_log2,
            ..self
        }
    }

    /// This format with its batched argue's GKR trees laid out per `pack`:
    /// a named constant the prover and the
    /// verifier of one block both take, never read from a proof. Production
    /// is [`GkrPack::PRODUCTION`](multilinear::whir_chain::GkrPack::PRODUCTION);
    /// [`GkrPack::Off`](multilinear::whir_chain::GkrPack::Off) is one tree a
    /// table. A per-table argue has no trees to pack and is returned as it is.
    pub fn with_pack(self, pack: multilinear::whir_chain::GkrPack) -> Self {
        let argue = match self.argue {
            ArgueFormat::Batched {
                bin_log_cells,
                ladder,
                ..
            } => ArgueFormat::Batched {
                bin_log_cells,
                pack,
                ladder,
            },
            ArgueFormat::PerTable => ArgueFormat::PerTable,
        };
        Self { argue, ..self }
    }
}
