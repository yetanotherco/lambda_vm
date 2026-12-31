//! Test-only items of the transcript replay.

use super::*;

/// `2^32 − 1` — the only `hi` half that can put a candidate at or above `p`.
pub(super) const HI_MAX: u64 = 0xFFFF_FFFF;

impl TranscriptReplay {
    /// Mark every later field draw live under `live` (a boolean cell), or always (`None`): see
    /// the field's doc. Route 2's inert-capable bodies set it for their own draws only.
    pub(crate) fn set_live(&mut self, live: Option<Felt>) {
        self.live = live;
    }
}
