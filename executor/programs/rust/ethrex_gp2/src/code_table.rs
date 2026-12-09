//! Known contract codes: a pinned table that binds a code to its Keccak-256 hash by its
//! SHA-256 digest (measure-only prototype).
//!
//! A witness code is authenticated by its Keccak-256, the account's code hash: one
//! permutation per 136 bytes, the dearest rows of the proof. Contract code never changes, and
//! a block's codes are mostly ones seen before. For each code of a training set of mainnet
//! blocks this table holds `SHA-256(code)` and `Keccak-256(code)`, 64 bytes an entry. A
//! witness code whose SHA-256 digest is in the table takes the table's Keccak hash as its
//! key, with no Keccak call: SHA-256 is second-preimage resistant, so the code is the one the
//! table's builder hashed, and its Keccak hash is the entry's. Any other code is hashed with
//! Keccak as before.
//!
//! The table is part of the ELF, so of the verifier id; anyone can check it by hashing the
//! codes themselves. `code_table.bin` is written by the lab's `mk-code-table.py`.

/// The entries: `sha256(code) || keccak256(code)`, sorted by the digest's first eight bytes
/// read as a little-endian word.
static TABLE: &[u8] = include_bytes!("code_table.bin");
const ENTRY: usize = 64;

/// A shorter code is one Keccak permutation: no dearer than the SHA-256 blocks and the lookup.
pub const MIN_CODE_LEN: usize = 136;

#[inline(always)]
fn prefix(entry: &[u8]) -> u64 {
    u64::from_le_bytes(entry[..8].try_into().unwrap())
}

/// The Keccak-256 hash of the code whose SHA-256 digest is `digest`, if the table has it.
pub fn keccak_of(digest: &[u8; 32]) -> Option<&'static [u8; 32]> {
    let entries = TABLE.len() / ENTRY;
    let key = prefix(digest);
    let (mut low, mut high) = (0usize, entries);
    while low < high {
        let middle = (low + high) / 2;
        if prefix(&TABLE[middle * ENTRY..]) < key {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    // Entries of one prefix lie together.
    while low < entries {
        let entry: &[u8; ENTRY] = TABLE[low * ENTRY..(low + 1) * ENTRY].try_into().unwrap();
        if prefix(entry) != key {
            return None;
        }
        if entry[..32] == digest[..] {
            return Some(entry[32..].try_into().unwrap());
        }
        low += 1;
    }
    None
}

/// SHA-256 of a code: one aligned copy of the padded message on the heap, then one compression
/// call a block, in place. The compression call takes 8-aligned operands below one `2^32`
/// boundary, which a code in the private input is not; the provider's `sha256` copies each
/// block to a scratch window of its own (about 60 instructions and 14 copy rows a block),
/// where this pays the one copy (8 rows a block) and a few instructions a block. The heap
/// ends below `0xC000_0000`, so no boundary cuts a block or the state.
pub fn sha256(code: &[u8]) -> [u8; 32] {
    use lambda_vm_syscalls::sha256::{IV, compress_addresses_ok};
    let blocks = (code.len() + 9).div_ceil(64);
    let mut padded = vec![0u64; blocks * 8];
    // SAFETY: the words' own bytes, `64 * blocks` of them.
    let bytes =
        unsafe { core::slice::from_raw_parts_mut(padded.as_mut_ptr().cast::<u8>(), blocks * 64) };
    bytes[..code.len()].copy_from_slice(code);
    bytes[code.len()] = 0x80;
    bytes[blocks * 64 - 8..].copy_from_slice(&(code.len() as u64 * 8).to_be_bytes());
    let mut state = Box::new([0u64; 4]);
    // SAFETY: the state's own 32 bytes.
    let state_bytes =
        unsafe { core::slice::from_raw_parts_mut(state.as_mut_ptr().cast::<u8>(), 32) };
    state_bytes.copy_from_slice(&IV);
    let state_at = state_bytes.as_mut_ptr();
    let first = bytes.as_ptr();
    assert!(
        compress_addresses_ok(state_at as u64, first as u64)
            && compress_addresses_ok(state_at as u64, first as u64 + 64 * (blocks as u64 - 1))
    );
    for block in 0..blocks {
        // SAFETY: the compression call (ECALL -1) reads the 32 bytes at a0 and the 64 at a1 and
        // writes the 32 at a0; both lie in the two live buffers above, aligned and below one
        // 2^32 boundary (asserted).
        unsafe {
            core::arch::asm!(
                "ecall",
                in("a0") state_at,
                in("a1") first.add(64 * block),
                in("a7") usize::MAX,
                options(nostack),
            );
        }
    }
    let mut digest = [0u8; 32];
    // SAFETY: the state's own 32 bytes, read after the calls wrote them.
    digest.copy_from_slice(unsafe { core::slice::from_raw_parts(state_at, 32) });
    digest
}
