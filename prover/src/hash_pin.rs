//! The BLAKE3 base, and the W-LFM ids' retired hash-socket tag.

pub type BlockWhirHash = multilinear::whir_hash::Blake3Whir;
pub const BLOCK_BASE: stark::proof::options::BaseFormat =
    stark::proof::options::BaseFormat::B3_WHIR;

/// Tag of the retired levels hash socket; hashed into the program id so ids
/// don't move. No W-LFM program hashes with it.
pub const LEVELS_HASH_SOCKET: crate::lfm::hash::HasherKind =
    crate::lfm::hash::HasherKind::Poseidon1W16;
