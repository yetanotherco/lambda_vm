//! The BLAKE3 base and the fixed W-LFM hash socket.

pub type BlockWhirHash = multilinear::whir_hash::Blake3Whir;
pub const BLOCK_BASE: stark::proof::options::BaseFormat =
    stark::proof::options::BaseFormat::B3_WHIR;

/// The socket geometry and tag are part of every W-LFM program identity.
pub const LEVELS_HASH_SOCKET: crate::lfm::hash::HasherKind =
    crate::lfm::hash::HasherKind::Poseidon1W16;
