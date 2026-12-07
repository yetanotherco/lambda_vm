//! SHA-256 through the guest's crypto provider: the `sha256_cases` guest
//! (`executor/programs/rust/sha256_cases`) hashes NIST's byte-oriented
//! SHA-256 test vectors (`SHA256ShortMsg.rsp`, `SHA256LongMsg.rsp`, CAVS 11.0,
//! from the CAVP `shabytetestvectors.zip`) and an alignment sweep (13 lengths
//! at eight byte offsets each, its digests from Python's `hashlib`), every
//! 64-byte block one compression call; each committed digest is the file's.
//! The run makes exactly one call a block and no software SHA-256: the
//! cycles a block stay far below the software compression's ~4,000.

use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::instruction::decoding::Instruction;
use executor::vm::instruction::execution::SHA256_SYSCALL_NUMBER;

const ELF: &str = "./program_artifacts/rust/sha256_cases.elf";

/// `(message, digest)` pairs of a CAVP `.rsp` file (`Len` in bits, a
/// multiple of 8; `Len = 0` lists one placeholder byte).
fn rsp(text: &str) -> Vec<(Vec<u8>, [u8; 32])> {
    let hex = |s: &str| -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    };
    let mut out = Vec::new();
    let (mut len, mut msg) = (None, None);
    for line in text.lines().map(str::trim) {
        if let Some(v) = line.strip_prefix("Len = ") {
            len = Some(v.parse::<usize>().unwrap() / 8);
        } else if let Some(v) = line.strip_prefix("Msg = ") {
            msg = Some(hex(v));
        } else if let Some(v) = line.strip_prefix("MD = ") {
            let mut m: Vec<u8> = msg.take().expect("Msg before MD");
            m.truncate(len.take().expect("Len before MD"));
            out.push((m, hex(v).try_into().unwrap()));
        }
    }
    out
}

/// The alignment sweep: `data[o..o + n]` for the 13 lengths and eight offsets
/// of `upstream_104.bin`, `data[i] = 17i + 3 mod 256`.
fn sweep() -> Vec<(Vec<u8>, u8, [u8; 32])> {
    let digests = include_bytes!("sha256/upstream_104.bin");
    let data: Vec<u8> = (0..1032usize).map(|i| (i * 17 + 3) as u8).collect();
    let mut out = Vec::new();
    for len in [0, 1, 31, 32, 55, 56, 63, 64, 65, 127, 128, 129, 1024] {
        for offset in 0..8usize {
            let k = out.len();
            out.push((
                data[offset..offset + len].to_vec(),
                offset as u8,
                digests[32 * k..32 * k + 32].try_into().unwrap(),
            ));
        }
    }
    out
}

/// SHA-256's blocks for a message of `len` bytes.
fn blocks(len: usize) -> u64 {
    (len as u64 + 9).div_ceil(64)
}

/// The guest's digests of `cases` (each `(message, shift)`), its cycle count
/// and its SHA-256 calls.
fn run(cases: &[(Vec<u8>, u8)]) -> (Vec<u8>, u64, u64) {
    let mut input = Vec::new();
    for (m, shift) in cases {
        input.extend_from_slice(&(m.len() as u32).to_le_bytes());
        input.push(*shift);
        input.extend_from_slice(m);
    }
    let elf = Elf::load(&std::fs::read(ELF).expect("the sha256_cases guest is built")).unwrap();
    let mut executor = Executor::new(&elf, input).unwrap();
    let (mut cycles, mut calls) = (0u64, 0u64);
    let mut candidates = Vec::new();
    while let Some(logs) = executor.resume().unwrap() {
        cycles += logs.len() as u64;
        candidates.extend(
            logs.iter()
                .filter(|l| l.src1_val == SHA256_SYSCALL_NUMBER)
                .map(|l| l.current_pc),
        );
        calls += candidates
            .drain(..)
            .filter(|&pc| {
                matches!(
                    executor.instructions.get(pc),
                    Some(Instruction::EcallEbreak)
                )
            })
            .count() as u64;
    }
    (executor.finish().unwrap().memory_values, cycles, calls)
}

fn check(name: &str, cases: Vec<(Vec<u8>, u8, [u8; 32])>) {
    let inputs: Vec<(Vec<u8>, u8)> = cases.iter().map(|(m, s, _)| (m.clone(), *s)).collect();
    let (output, cycles, calls) = run(&inputs);
    assert_eq!(output.len(), 32 * cases.len(), "{name}: one digest a case");
    for (k, (m, shift, digest)) in cases.iter().enumerate() {
        assert_eq!(
            &output[32 * k..32 * k + 32],
            digest,
            "{name}: case {k} ({} bytes at shift {shift})",
            m.len()
        );
    }
    let expected: u64 = cases.iter().map(|(m, ..)| blocks(m.len())).sum();
    assert_eq!(calls, expected, "{name}: one call a block");
    let per_block = cycles / expected.max(1);
    println!(
        "{name}: {} cases, {expected} blocks, {cycles} cycles, {per_block} a block",
        cases.len()
    );
    assert!(per_block < 1_000, "{name}: {per_block} cycles a block");
}

#[test]
fn sha256_nist_short_messages_through_the_provider() {
    let cases = rsp(include_str!("sha256/SHA256ShortMsg.rsp"));
    assert_eq!(cases.len(), 65);
    // Each message at two shifts: aligned and three bytes past.
    let cases: Vec<_> = cases
        .into_iter()
        .flat_map(|(m, d)| [(m.clone(), 0, d), (m, 3, d)])
        .collect();
    check("ShortMsg", cases);
}

#[test]
fn sha256_nist_long_messages_through_the_provider() {
    let cases = rsp(include_str!("sha256/SHA256LongMsg.rsp"));
    assert_eq!(cases.len(), 64);
    let cases: Vec<_> = cases
        .into_iter()
        .enumerate()
        .map(|(k, (m, d))| (m, (k % 8) as u8, d))
        .collect();
    check("LongMsg", cases);
}

#[test]
fn sha256_alignment_sweep_through_the_provider() {
    check("sweep", sweep());
}
