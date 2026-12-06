//! The hash socket tag a W-LFM program's identity binds.
//!
//! No W-LFM program has a hash row: the machine's `LFM_HASH` socket is gone,
//! and every in-machine hash is BLAKE3 on the lean tables. What stays is the
//! socket's tag byte, which `wlfm_program_id` folds into every level's
//! identity ([`crate::hash_pin::LEVELS_HASH_SOCKET`]), so no id moves.

/// The `LFM_HASH` socket a program was derived under — its tag only.
///
/// The discriminant is written out and `#[repr(u8)]` because [`as_tag`] feeds
/// `wlfm_program_id`'s preimage: the wire value must never follow declaration
/// order. Values 0–4 belonged to retired sockets (the test permutation,
/// Poseidon-original, BLAKE3, RPO and RPX) and are never reused.
///
/// [`as_tag`]: HasherKind::as_tag
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(u8)]
pub enum HasherKind {
    /// ZisK's Poseidon1 at width 16: the levels' socket. No instruction emits a
    /// row for it; its tag remains part of the BLAKE3 levels program identity.
    #[default]
    Poseidon1W16 = 5,
}

impl HasherKind {
    /// The stable one-byte tag bound into `wlfm_program_id`.
    pub const fn as_tag(self) -> u8 {
        self as u8
    }
}
