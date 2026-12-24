//! Test-only items of the WHIR transcript.

use super::*;

impl WhirTranscript {
    /// Route 2, B2: `append_field_element` of the first `count` of `values`, `count` a cell equal
    /// to one of `reachable` (distinct counts), as one bounded tail of the segment
    /// ([`TranscriptReplay::append_bounded_halves`] over `24·count` bytes). The tail ends the
    /// segment: the next operation draws or reads the state. A value past the count that shares
    /// the final block with live bytes must be zero (the circuit refuses it otherwise); the caller
    /// binds `count`.
    pub fn absorb_exts_bounded(
        &mut self,
        b: &mut LfmBuilder,
        values: &[Ext],
        count: Felt,
        reachable: &[usize],
    ) {
        let mut halves = Vec::with_capacity(2 * COORDINATES_PER_EXT * values.len());
        for v in values {
            let lanes = b.unpack(v.as_cell());
            for c in &lanes[..COORDINATES_PER_EXT] {
                halves.extend(super::super::transcript_replay::felt_be_halves(b, *c));
            }
        }
        let per = BYTES_PER_FELT * COORDINATES_PER_EXT;
        let per_cell = b.felt_const(crate::tables::types::FE::from(per as u64));
        let len = b.mul(count, per_cell);
        let bytes: Vec<usize> = reachable.iter().map(|c| per * c).collect();
        self.t.append_bounded_halves(&halves, len, &bytes);
    }

    /// Route 2, the front at data shape: absorb the first `len` bytes of `halves` (four a half,
    /// the stream's bytes little-endian in each), `len` a cell equal to one of `reachable`, as one
    /// bounded tail of the segment ([`TranscriptReplay::append_bounded_halves`]). The tail ends
    /// the segment; the caller binds `len`.
    pub(crate) fn absorb_halves_bounded(
        &mut self,
        halves: &[Felt],
        len: Felt,
        reachable: &[usize],
    ) {
        self.t.append_bounded_halves(halves, len, reachable);
    }

    /// Route-2 cost lever B: `append_field_element` of the first `short` or `long` of `values`,
    /// the long count iff the boolean cell `long_bit` is one (the caller binds it), as one tail of
    /// the segment ([`TranscriptReplay::append_two_case_halves`]). The tail ends the segment.
    ///
    /// The values past the short count are not hashed when `long_bit = 0`; they are dead data,
    /// and dead data is canonical zeros (the route-2 rule): `(1 − long_bit)·v = 0` is asserted for
    /// each (two `LFM_XALU` rows a value), so a witness with junk there has no execution.
    pub(crate) fn absorb_exts_two_case(
        &mut self,
        b: &mut LfmBuilder,
        values: &[Ext],
        long_bit: Felt,
        short: usize,
        long: usize,
        mutation: super::super::l1_sponge::TwoCaseMutation,
    ) {
        assert!(
            short < long && long <= values.len(),
            "two counts within the values"
        );
        if !mutation.drops_dead_zero() {
            let one = b.felt_const(crate::tables::types::FE::one());
            let zero_e = b.ext_const(&crate::tables::types::FEE::zero());
            let short_bit =
                if mutation == super::super::l1_sponge::TwoCaseMutation::DeadZeroUsesWrongDegree {
                    long_bit
                } else {
                    b.sub(one, long_bit)
                };
            for v in &values[short..long] {
                let gated = b.emul_base(*v, short_bit);
                let _ = b.ediv(gated, zero_e);
            }
        }
        let mut halves = Vec::with_capacity(2 * COORDINATES_PER_EXT * long);
        for v in &values[..long] {
            let lanes = b.unpack(v.as_cell());
            for c in &lanes[..COORDINATES_PER_EXT] {
                halves.extend(super::super::transcript_replay::felt_be_halves(b, *c));
            }
        }
        let per = BYTES_PER_FELT * COORDINATES_PER_EXT;
        self.t
            .append_two_case_halves(&halves, long_bit, per * short, per * long, mutation);
    }

    /// Route 2, B2c: `append_field_element` of every value in `values` if `present` (a boolean
    /// cell the caller binds), else nothing ([`TranscriptReplay::append_halves_if`]).
    pub fn absorb_exts_if(&mut self, b: &mut LfmBuilder, present: Felt, values: &[Ext]) {
        let mut halves = Vec::with_capacity(2 * COORDINATES_PER_EXT * values.len());
        for v in values {
            let lanes = b.unpack(v.as_cell());
            for c in &lanes[..COORDINATES_PER_EXT] {
                halves.extend(super::super::transcript_replay::felt_be_halves(b, *c));
            }
        }
        self.t.append_halves_if(present, &halves);
    }

    /// Runtime halves as they stand: each half a `u32` whose four little-endian bytes enter the
    /// stream (a small value's little-endian `u64` is `[v, 0]`). The caller bounds each half below
    /// `2^32`.
    pub(crate) fn absorb_runtime_halves(&mut self, halves: &[Felt]) {
        append_runtime_halves(&mut self.t, halves);
    }

    /// Every later field draw live under `live` ([`TranscriptReplay::set_live`]).
    pub(crate) fn set_live(&mut self, live: Option<Felt>) {
        self.t.set_live(live);
    }
}
