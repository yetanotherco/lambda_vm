use math::field::{
    element::FieldElement,
    traits::{IsField, IsSubFieldOf},
};

/// The functionality of a transcript to be used in the STARK Prove and Verify protocols.
pub trait IsTranscript<F: IsField> {
    /// Appends a field element to the transcript.
    fn append_field_element(&mut self, element: &FieldElement<F>);
    /// Appends a bytes to the transcript.
    fn append_bytes(&mut self, new_bytes: &[u8]);
    /// Start measuring absorb alignment after the statement. This is a no-op
    /// without `hash-metrics`.
    ///
    /// Do not reset the window offset here. The metric checks that the statement
    /// padding aligned the next absorb, and a reset would hide bad padding.
    fn mark_statement_end(&mut self) {}

    /// Digest of the sponge state. It does not include unused squeeze bytes.
    /// Prover and verifier must replay the same absorb and sample schedule,
    /// since equal states can have different buffered challenges.
    fn state(&self) -> [u8; 32];
    /// The state a statement binds to (a fork absorbing another transcript, a
    /// published state): the hash's whole output, of which [`Self::state`] is
    /// the 32-byte squeeze. The same bytes as [`Self::state`] for every
    /// 32-byte hash; BLAKE2b-320's 40 under the 160-bit build, where a 32-byte
    /// binding would cap collisions at 128 bits.
    fn binding_state(&self) -> alloc::vec::Vec<u8> {
        self.state().to_vec()
    }
    /// Returns a random field element.
    fn sample_field_element(&mut self) -> FieldElement<F>;
    /// Returns a random index in [0, `upper_bound`).
    fn sample_u64(&mut self, upper_bound: u64) -> u64;
}

pub trait IsStarkTranscript<F: IsField, S: IsField + IsSubFieldOf<F>>: IsTranscript<F> {
    /// Sample outside the trace subgroup and the LDE coset. Membership tests
    /// compare `z^n` with 1 for the subgroup or with the coset offset to power `n`.
    ///
    /// The caller must supply a positive trace length dividing the LDE length.
    /// The reuse of `z^trace_length` to compute `z^lde_length` assumes that
    /// divisibility. With the wrong exponent the check can accept an in-domain point.
    fn sample_z_ood_with_domain_params(
        &mut self,
        trace_length: usize,
        lde_length: usize,
        coset_offset: &FieldElement<S>,
    ) -> FieldElement<F> {
        debug_assert!(
            trace_length > 0 && lde_length.is_multiple_of(trace_length),
            "sample_z_ood_with_domain_params: lde_length ({lde_length}) must be a positive multiple of trace_length ({trace_length})",
        );
        // Coset membership reference value, precomputed once. The power map runs
        // in the base field S (cheap) and the scalar result is lifted to F — we
        // never lift `coset_offset` into F before exponentiating.
        let coset_offset_pow_lde: FieldElement<F> = coset_offset.pow(lde_length).to_extension();
        // lde_length = trace_length * blowup_factor, so z^lde = (z^trace)^blowup.
        let blowup_factor = lde_length / trace_length;

        loop {
            let z: FieldElement<F> = self.sample_field_element();

            // z is in the trace domain (trace_length-th roots of unity) iff z^trace_length == 1.
            let z_pow_trace = z.pow(trace_length);
            let in_trace_domain = z_pow_trace == FieldElement::one();

            // z is in the LDE coset (coset_offset * <lde root>) iff z^lde == coset_offset^lde.
            let in_lde_coset = z_pow_trace.pow(blowup_factor) == coset_offset_pow_lde;

            if !in_trace_domain && !in_lde_coset {
                return z;
            }
        }
    }

    /// Returns a field element not contained in `lde_roots_of_unity_coset` or `trace_roots_of_unity`.
    /// This is a convenience method that extracts parameters and calls `sample_z_ood_with_domain_params`.
    fn sample_z_ood(
        &mut self,
        lde_roots_of_unity_coset: &[FieldElement<S>],
        trace_roots_of_unity: &[FieldElement<S>],
    ) -> FieldElement<F> {
        let trace_length = trace_roots_of_unity.len();
        let lde_length = lde_roots_of_unity_coset.len();
        // First element of coset is: coset_offset * primitive_root^0 = coset_offset
        let coset_offset = &lde_roots_of_unity_coset[0];
        self.sample_z_ood_with_domain_params(trace_length, lde_length, coset_offset)
    }
}
