//! LFM proof verification rejects out-of-range trace lengths.

/// An LFM machine proof (`TrivialV0`) under either family: the honest proof
/// verifies, and each sub-proof's length patched out of range is refused.
#[test]
fn an_out_of_range_trace_length_in_an_lfm_proof_is_refused() {
    use crate::hash_pin::{LegacyFamily, ProofFamily};
    use crate::lfm::proof::{LfmProof, lfm_prove_under, verify_against_artifacts_under};
    use crate::lfm::registry::{LfmProgramKind, build_artifacts, build_artifacts_under};
    use crate::tables::types::FE;

    fn under<Fam: ProofFamily>(name: &str) {
        let o = stark::proof::options::GoldilocksCubicProofOptions::with_blowup(4).unwrap();
        let program = LfmProgramKind::TrivialV0.program();
        let hasher = build_artifacts(&program, &o).hasher;
        let artifacts = build_artifacts_under::<Fam::Stark>(&program, &o, hasher);
        let arenas: Vec<Vec<crate::lfm::word::LfmWord>> = vec![
            (0..4u64)
                .map(|i| core::array::from_fn(|j| FE::from(1_000 * (i + 1) + j as u64)))
                .collect(),
        ];
        let mut proved: LfmProof = lfm_prove_under::<Fam>(&program, &artifacts, &arenas, &o)
            .unwrap_or_else(|e| panic!("{name}: proves: {e:?}"));
        let verify = |p: &LfmProof| {
            verify_against_artifacts_under::<Fam>(&artifacts, &p.proof, &p.public_words, &o)
        };
        assert!(verify(&proved), "{name}: the control: the honest proof");
        for table in 0..proved.proof.proofs.len() {
            let honest = proved.proof.proofs[table].trace_length;
            for claimed in [0, 24, 1 << 31, (1 << 62) + honest, 1 << 63, usize::MAX] {
                proved.proof.proofs[table].trace_length = claimed;
                let accepted = verify(&proved);
                proved.proof.proofs[table].trace_length = honest;
                assert!(
                    !accepted,
                    "{name}: table {table} at length {claimed} was accepted"
                );
            }
        }
    }
    under::<LegacyFamily>("legacy");
}
