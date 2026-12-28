//! Test-only items of the transcript replay.

use super::*;

/// `2^32 − 1` — the only `hi` half that can put a candidate at or above `p`.
pub(super) const HI_MAX: u64 = 0xFFFF_FFFF;

impl TranscriptReplay {
    /// Route 2, B2: absorb the first `L` bytes of `halves` (four a half, little-endian), `L` the
    /// cell `len`, one of `reachable` (distinct byte counts, each within `halves`). The tail ends
    /// the segment: the next squeeze or state read hashes the fixed bytes before it followed by
    /// exactly `L` live bytes ([`super::super::l1_sponge::bounded_hash_inner`]), refusing a length
    /// outside the set and a nonzero byte of the final block past `L`. The cell `len` must be bound
    /// by the caller. Test only (route 2's leaf left the shipped build).
    pub fn append_bounded_halves(&mut self, halves: &[Felt], len: Felt, reachable: &[usize]) {
        self.assert_no_bounded_tail();
        self.assert_appendable();
        assert!(
            !self.has_conditional(),
            "a bounded tail after a conditional piece is not built"
        );
        assert!(
            reachable
                .iter()
                .all(|&l| l <= BYTES_PER_HALF * halves.len()),
            "every reachable length fits the tail's halves"
        );
        self.bounded = Some(BoundedTail {
            halves: halves.to_vec(),
            len: TailLen::Cell {
                len,
                reachable: reachable.to_vec(),
            },
        });
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Route-2 cost lever B: absorb the first `short_len` or `long_len` bytes of `halves` (whole
    /// halves), the long count iff the boolean cell `long` is one. The caller holds `long` boolean
    /// and binds it. Like [`Self::append_bounded_halves`] it ends the segment; the next squeeze or
    /// state read hashes the fixed bytes before it and the tail through
    /// [`super::super::l1_sponge::two_case_hash_inner`] (shared blocks once, each arm's final block
    /// with constant zeros past its length, digests selected by `long`).
    pub(crate) fn append_two_case_halves(
        &mut self,
        halves: &[Felt],
        long: Felt,
        short_len: usize,
        long_len: usize,
        mutation: super::super::l1_sponge::TwoCaseMutation,
    ) {
        self.assert_no_bounded_tail();
        self.assert_appendable();
        assert!(
            !self.has_conditional(),
            "a bounded tail after a conditional piece is not built"
        );
        assert!(
            short_len < long_len && long_len <= BYTES_PER_HALF * halves.len(),
            "two lengths within the tail's halves"
        );
        self.bounded = Some(BoundedTail {
            halves: halves.to_vec(),
            len: TailLen::TwoCase {
                long,
                short_len,
                long_len,
                mutation,
            },
        });
        if mutation != super::super::l1_sponge::TwoCaseMutation::KeepBufferedCandidatesOnAbsorb {
            self.out_pos = SQUEEZE_LEN;
            self.buf = None;
        }
    }

    /// Route 2, B2c: absorb `halves` only if `present` (a cell, held boolean by the hash) is one.
    /// The segment is then hashed at a runtime cursor ([`super::super::l1_sponge::CursorSponge`]):
    /// every piece before and after stays in its own cells, so a consumer reads what the sponge
    /// hashed. Fixed appends around it must keep the segment on whole halves. The caller binds
    /// `present` (the descriptor's presence cell).
    pub fn append_halves_if(&mut self, present: Felt, halves: &[Felt]) {
        self.assert_no_bounded_tail();
        self.assert_appendable();
        self.segment.push(Append::Cond {
            halves: halves.to_vec(),
            present,
        });
        self.segment_len += BYTES_PER_HALF * halves.len();
        self.out_pos = SQUEEZE_LEN;
        self.buf = None;
    }

    /// Mark every later field draw live under `live` (a boolean cell), or always (`None`): see
    /// the field's doc. Route 2's inert-capable bodies set it for their own draws only.
    pub(crate) fn set_live(&mut self, live: Option<Felt>) {
        self.live = live;
    }
}
