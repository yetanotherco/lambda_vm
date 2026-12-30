//! A public output of any length as one digest slot of 48 bytes.
//!
//! A program in digest mode commits one slot and nothing else: the slot's version, the id of the hash,
//! six zero bytes and a 40-byte digest field, a shorter digest followed by zeros. The digest is of
//! `tag || length as a u64, little endian || output`. The guest's side is
//! `lambda_vm_syscalls::output::commit_output`.
//!
//! The proof binds the 48 bytes as it binds any public output, the hash's id among them, so a digest
//! made under one hash is never read as another's. The output's own bytes travel beside the proof:
//! [`holds`] hashes them here and compares. The hash's collision resistance over the framed preimage
//! is what binds them to the slot, and the length in the preimage tells an output from the same
//! bytes with zeros after them. No recursion level computes the hash.
//!
//! Another hash is a row of [`HASHES`]; the slot's width never follows the hash.

use crypto::hash::platform_keccak::PlatformKeccak256;
use digest::Digest;
use executor::elf::Elf;
use executor::vm::execution::InstructionCache;
use executor::vm::fast::FastExecutor;
use executor::vm::instruction::decoding::Instruction;
use executor::vm::instruction::execution::{
    KECCAK256_SYSCALL_NUMBER, SyscallNumbers, keccak256_blocks,
};

/// The bytes a slot takes, whatever the hash.
pub const SLOT_BYTES: usize = 48;
const VERSION: u8 = 1;
/// Where the digest field starts: after the version, the hash's id and the zero bytes.
const DIGEST_AT: usize = 8;
/// What every output's preimage starts with.
const TAG: &[u8; 16] = b"LAMBDAVM-OUTPUT1";

/// A hash a slot can name. Ids are never used again for another hash; 0 is never one.
struct Hash {
    id: u8,
    name: &'static str,
    digest: usize,
    /// The bytes of the shortest ideal digest whose collisions are no harder to find: never more than
    /// the digest, nor than the hash's chaining value (a sponge: its capacity, halved), however long
    /// an output it can be asked for.
    counts_as: usize,
    of: fn(&[&[u8]]) -> Vec<u8>,
}

const HASHES: [Hash; 1] = [Hash {
    id: 1,
    name: "Keccak-256",
    digest: 32,
    counts_as: 32,
    of: |parts| {
        let mut hash = PlatformKeccak256::new();
        parts.iter().for_each(|part| hash.update(part));
        hash.finalize().to_vec()
    },
}];

/// The least [`Hash::counts_as`] this build takes: the width of its own commitments.
const LEAST: usize = if cfg!(feature = "blake2b-320") {
    40
} else {
    32
};

/// What a slot says: the hash by name and id, and the output's digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputDigest {
    pub hash: &'static str,
    pub id: u8,
    pub digest: Vec<u8>,
}

fn read(slot: &[u8]) -> Result<(&'static Hash, &[u8]), String> {
    if slot.len() != SLOT_BYTES {
        return Err(format!(
            "an output digest slot of {} bytes, not {SLOT_BYTES}: refused",
            slot.len()
        ));
    }
    if slot[0] != VERSION {
        return Err(format!(
            "an output digest slot of version {}, this verifier reads {VERSION}: refused",
            slot[0]
        ));
    }
    let hash = HASHES
        .iter()
        .find(|hash| hash.id == slot[1])
        .ok_or_else(|| format!("an output digest slot of unknown hash {}: refused", slot[1]))?;
    if hash.counts_as < LEAST {
        return Err(format!(
            "an output digest slot under {}, too narrow for this build: refused",
            hash.name
        ));
    }
    let (digest, pad) = slot[DIGEST_AT..].split_at(hash.digest);
    if slot[2..DIGEST_AT].iter().chain(pad).any(|&b| b != 0) {
        return Err("an output digest slot with a byte set outside its fields: refused".into());
    }
    Ok((hash, digest))
}

/// The digest a proven slot states, for a caller that does not have the output.
pub fn digest_of(slot: &[u8]) -> Result<OutputDigest, String> {
    let (hash, digest) = read(slot)?;
    Ok(OutputDigest {
        hash: hash.name,
        id: hash.id,
        digest: digest.to_vec(),
    })
}

/// Holds `output` to a proven slot: hashed here, under the hash the slot names.
pub fn holds(slot: &[u8], output: &[u8]) -> Result<(), String> {
    let (hash, digest) = read(slot)?;
    let length = (output.len() as u64).to_le_bytes();
    if (hash.of)(&[TAG, &length, output]) != digest {
        return Err(format!(
            "the output given ({} bytes) is not the one the proof states by its {} digest: refused",
            output.len(),
            hash.name
        ));
    }
    Ok(())
}

/// The output `program` hashes into its slot on `input`, for whoever proves to hand on with the proof.
/// It is read where the program hashed it: one run finds its last hash call before it commits, and a
/// second one stops right after that call, before the program can free the buffer or write over it.
pub fn output_of_run(program: &Elf, input: Vec<u8>) -> Result<Vec<u8>, String> {
    const WINDOW: usize = 1 << 20;
    const NONE: &str = "the program's slot is not of what it hashed last before its commit, so its \
                        output is not known: refused";
    let failed = |e: executor::vm::execution::ExecutorError| format!("the program's run: {e}");
    let code = InstructionCache::new(&program.data).map_err(|e| format!("the program: {e}"))?;
    let mut vm = FastExecutor::new(program, input.clone()).map_err(failed)?;
    // The last hash call, and the last one before the first commit: the cycles up to and with it, its
    // blocks and its input's address.
    let (mut last, mut hashed, mut cycles) = (None, None, 0usize);
    while let Some(logs) = vm.resume_with_limit(WINDOW).map_err(failed)? {
        for log in logs {
            cycles += 1;
            // Another instruction's log can hold a call's number.
            let called = |number| {
                log.src1_val == number
                    && matches!(code.get(log.current_pc), Some(Instruction::EcallEbreak))
            };
            if called(KECCAK256_SYSCALL_NUMBER) {
                last = Some((cycles, log.src2_val, log.dst_val));
            } else if called(SyscallNumbers::Commit as u64) {
                hashed = hashed.or(last);
            }
        }
    }
    let slot = vm.memory().public_output_bytes().to_vec();
    read(&slot)?;
    drop(vm);
    let (at, blocks, address) = hashed.ok_or(NONE)?;
    let mut vm = FastExecutor::new(program, input).map_err(failed)?;
    let mut left = at;
    while left > 0 {
        let ran = vm.resume_with_limit(left.min(WINDOW)).map_err(failed)?;
        left -= ran.ok_or("the program's second run ended early")?.len();
    }
    // The call took these bytes, so its range does not wrap, and its own length bounds the one the
    // program wrote.
    let memory = vm.snapshot();
    let mut head = [0u8; 24];
    memory.read(address, &mut head);
    let length = u64::from_le_bytes(head[16..].try_into().expect("8 bytes"));
    if head[..16] != TAG[..] || length.checked_add(24).map(keccak256_blocks) != Some(blocks) {
        return Err(NONE.into());
    }
    let mut output = vec![0u8; usize::try_from(length).map_err(|e| e.to_string())?];
    memory.read(address + 24, &mut output);
    holds(&slot, &output).map_err(|_| NONE.to_string())?;
    Ok(output)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The guest that commits its private input in digest mode, with the SDK's call.
    pub(crate) fn digest_guest() -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../executor/program_artifacts/rust/output_digest.elf");
        std::fs::read(path).expect("the guest ELFs are built")
    }

    /// A build whose own commitments are wider than the hash's refuses the slot of any output.
    fn too_narrow(slot: &[u8]) -> bool {
        let narrow = HASHES[0].counts_as < LEAST;
        if narrow {
            let e = digest_of(slot).unwrap_err();
            assert!(e.contains("too narrow for this build"), "{e}");
        }
        narrow
    }

    /// The guest's side of the format is this one's: the SDK's call, run in the VM, commits the slot
    /// the verifier reads, at lengths around a word and around the hash's block.
    #[test]
    fn the_sdks_call_commits_the_slot_read_here() {
        let elf = Elf::load(&digest_guest()).unwrap();
        for n in [0usize, 1, 7, 8, 111, 112, 135, 136, 5000] {
            let input: Vec<u8> = (0..n).map(|i| (i * 7 + 1) as u8).collect();
            let mut vm = FastExecutor::new(&elf, input.clone()).unwrap();
            while vm.resume_with_limit(1 << 20).unwrap().is_some() {}
            let slot_of_run = vm.memory().public_output_bytes().to_vec();
            assert_eq!(slot_of_run, slot(&input), "{n} bytes");
            if !too_narrow(&slot_of_run) {
                assert_eq!(output_of_run(&elf, input.clone()), Ok(input), "{n} bytes");
            }
        }
    }

    fn slot(output: &[u8]) -> Vec<u8> {
        let length = (output.len() as u64).to_le_bytes();
        let mut slot = vec![VERSION, 1, 0, 0, 0, 0, 0, 0];
        slot.extend((HASHES[0].of)(&[TAG, &length, output]));
        slot.resize(SLOT_BYTES, 0);
        slot
    }

    /// Keccak-256 with Ethereum's padding, not SHA3-256 (the empty string's digests differ).
    #[test]
    fn the_first_hash_is_ethereums_keccak() {
        let hex: String = (HASHES[0].of)(&[])
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hex,
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
        );
    }

    /// An output is held to its own slot only: not one with zeros after it, nor a shorter one.
    #[test]
    fn a_slot_takes_its_own_output_alone() {
        for output in [&b""[..], b"ab", &[7; 32], &[0; 64], &[5; 5000]] {
            let slot = slot(output);
            if too_narrow(&slot) {
                continue;
            }
            holds(&slot, output).expect("its output");
            assert_eq!(digest_of(&slot).unwrap().hash, "Keccak-256");
            let longer = [output, &[0]].concat();
            holds(&slot, &longer).expect_err("a zero after it");
            if let Some((_, shorter)) = output.split_last() {
                holds(&slot, shorter).expect_err("cut by a byte");
            }
        }
    }

    /// Every byte of a slot is checked: the version, the hash, the zero bytes, the digest and the
    /// zeros after it.
    #[test]
    fn a_slot_with_any_byte_changed_is_refused() {
        let good = slot(b"output");
        if too_narrow(&good) {
            return;
        }
        for at in 0..SLOT_BYTES {
            let mut bad = good.clone();
            bad[at] ^= 0x80;
            let e = holds(&bad, b"output").unwrap_err();
            let word = match at {
                0 => "version",
                1 => "unknown hash",
                2..8 | 40.. => "outside its fields",
                _ => "is not the one the proof states",
            };
            assert!(e.contains(word), "byte {at}: {e}");
        }
        let mut none = good.clone();
        none[1] = 0;
        assert!(digest_of(&none).unwrap_err().contains("unknown hash 0"));
        digest_of(&good[1..]).expect_err("47 bytes");
        digest_of(&[&good[..], &[0]].concat()).expect_err("49 bytes");
    }

    #[test]
    fn every_hash_has_its_own_id_and_fits_the_field() {
        for (i, hash) in HASHES.iter().enumerate() {
            assert!(hash.id != 0 && HASHES[..i].iter().all(|h| h.id != hash.id));
            assert!(hash.counts_as <= hash.digest && hash.digest <= SLOT_BYTES - DIGEST_AT);
            assert_eq!((hash.of)(&[b"x"]).len(), hash.digest);
        }
    }
}
