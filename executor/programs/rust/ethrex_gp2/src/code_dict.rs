//! Known contract codes held in the program image (measure-only prototype).
//!
//! A witness code is authenticated by its Keccak-256, the account's code hash: one permutation
//! per 136 bytes, the dearest rows of a block's proof, and codes are about 30 % of a block's
//! permutations. Contract code never changes, and a block's codes are mostly ones seen before.
//! This dictionary holds the codes that a training set of mainnet blocks used most, each under
//! its Keccak-256 hash. A code the dictionary holds is not in the witness (the input writer
//! leaves it out) and is never hashed: the account's code hash finds it here.
//!
//! The dictionary is part of the ELF, so of the verifier id: its pages are program image pages
//! the verifier derives from the ELF. Anyone can check it by hashing each code. The two files
//! are written by the lab's `mk-code-dict.py`.

/// The index: `keccak256(code) || offset (u32 LE) || length (u32 LE)`, sorted by the hash's
/// first eight bytes read as a little-endian word.
static INDEX: &[u8] = include_bytes!("code_dict.idx");
/// The codes, back to back.
static CODES: &[u8] = include_bytes!("code_dict.bin");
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
    // Entries of one prefix lie together.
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
