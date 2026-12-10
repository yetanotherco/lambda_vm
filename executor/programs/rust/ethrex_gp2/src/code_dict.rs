//! Known contract codes held in the program image, each under its Keccak-256 hash.
//!
//! A witness code is bound to an account by its Keccak-256, the account's code hash: one
//! permutation per 136 bytes, and codes are about 30 % of a block's permutations. Contract
//! code never changes and a block's codes are mostly ones seen before, so the most used
//! ones are held here. tooling/gp2-input leaves a code this dictionary holds out of the
//! witness, and the witness index (GP2's `WitnessIndex::code`) asks
//! [`crate::crypto::LambdaCrypto`]'s `known_code` for it by the account's code hash:
//! nothing hashes it at run time. A code the dictionary does not hold is in the witness
//! and hashed as before, so an outdated dictionary costs time, never correctness.
//!
//! The binding of each code to its hash is a constant of this program, as the chain
//! configuration is: the build script hashes every code with Keccak-256 and builds the
//! index from those hashes, refusing any code that is not its line's hash in the named
//! list `code_dict.list` (`code_dict_build.rs`). The dictionary is program image, so it
//! is part of the verifier id, and anyone can re-check it from the ELF.

/// `keccak256(code) || offset (u32 LE) || length (u32 LE)`, sorted by the hash's first eight
/// bytes read as a little-endian word.
static INDEX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/code_dict.idx"));
/// The codes, each 8-aligned and followed by zero padding.
static CODES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/code_dict.codes"));
const ENTRY: usize = 40;

#[inline(always)]
fn prefix(entry: &[u8]) -> u64 {
    u64::from_le_bytes(entry[..8].try_into().unwrap())
}

/// The code whose Keccak-256 hash is `hash`, if the dictionary holds it.
pub fn code_of(hash: &[u8; 32]) -> Option<&'static [u8]> {
    let entries = INDEX.len() / ENTRY;
    let key = prefix(hash);
    let (mut low, mut high) = (0usize, entries);
    while low < high {
        let middle = (low + high) / 2;
        if prefix(&INDEX[middle * ENTRY..]) < key {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    // Entries of one prefix lie together, in hash order.
    while low < entries {
        let entry: &[u8; ENTRY] = INDEX[low * ENTRY..(low + 1) * ENTRY].try_into().unwrap();
        if prefix(entry) != key {
            return None;
        }
        if entry[..32] == hash[..] {
            let offset = u32::from_le_bytes(entry[32..36].try_into().unwrap()) as usize;
            let length = u32::from_le_bytes(entry[36..40].try_into().unwrap()) as usize;
            return Some(&CODES[offset..offset + length]);
        }
        low += 1;
    }
    None
}
