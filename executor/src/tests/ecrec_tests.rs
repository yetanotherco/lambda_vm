//! Tests for the ECREC (ECDSA public-key recovery) syscall.

use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::ops::Reduce;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::{ProjectivePoint, Scalar, U256};

use crate::vm::instruction::decoding::Instruction;
use crate::vm::instruction::execution::{ECREC_SYSCALL_NUMBER, ExecutionError};
use crate::vm::memory::Memory;
use crate::vm::registers::Registers;

fn store(memory: &mut Memory, addr: u64, bytes: &[u8]) {
    for (i, chunk) in bytes.chunks_exact(8).enumerate() {
        let dw = u64::from_le_bytes(chunk.try_into().unwrap());
        memory.store_doubleword(addr + 8 * i as u64, dw).unwrap();
    }
}

fn load(memory: &Memory, addr: u64, len: usize) -> Vec<u8> {
    (0..len / 8)
        .flat_map(|i| {
            memory
                .load_doubleword(addr + 8 * i as u64)
                .unwrap()
                .to_le_bytes()
        })
        .collect()
}

/// Runs the call with `sig` at `addr_sig`, `msg` at `addr_msg`, the output at
/// `addr_out` and `parity` in x13; returns the 72 bytes written.
fn run_at(
    sig: &[u8; 64],
    msg: &[u8; 32],
    parity: u64,
    addr_out: u64,
    addr_sig: u64,
    addr_msg: u64,
) -> Result<Vec<u8>, ExecutionError> {
    let mut pc = 0;
    let mut registers = Registers::default();
    let mut memory = Memory::default();
    store(&mut memory, addr_sig, sig);
    store(&mut memory, addr_msg, msg);
    registers.write(17, ECREC_SYSCALL_NUMBER).unwrap();
    registers.write(10, addr_out).unwrap();
    registers.write(11, addr_sig).unwrap();
    registers.write(12, addr_msg).unwrap();
    registers.write(13, parity).unwrap();
    Instruction::EcallEbreak.run(&mut pc, &mut registers, &mut memory)?;
    Ok(load(&memory, addr_out, 72))
}

fn run(sig: &[u8; 64], msg: &[u8; 32], parity: u64) -> Result<Vec<u8>, ExecutionError> {
    run_at(sig, msg, parity, 0x1000, 0x2000, 0x3000)
}

/// A k256 signature by `d` with nonce `k` on hash `msg`, its R parity and the key.
fn sign(d: u64, k: u64, msg: &[u8; 32]) -> ([u8; 64], u64, Vec<u8>) {
    let (d, k) = (
        Scalar::from(d) * Scalar::from(d),
        Scalar::from(k) * Scalar::from(k),
    );
    let r_pt = (ProjectivePoint::GENERATOR * k)
        .to_affine()
        .to_encoded_point(false);
    let r = Option::<Scalar>::from(Scalar::from_repr(*r_pt.x().unwrap())).unwrap();
    let z = <Scalar as Reduce<U256>>::reduce_bytes(&(*msg).into());
    let s = k.invert().unwrap() * (z + r * d);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r.to_bytes());
    sig[32..].copy_from_slice(&s.to_bytes());
    let q = (ProjectivePoint::GENERATOR * d)
        .to_affine()
        .to_encoded_point(false);
    (
        sig,
        u64::from(r_pt.y().unwrap()[31] & 1),
        q.as_bytes()[1..65].to_vec(),
    )
}

#[test]
fn ecrec_syscall_bails_on_what_it_cannot_compute() {
    let msg = [0x11u8; 32];
    let (sig, parity, _) = sign(9, 13, &msg);
    let mut n_be = ecsm::N_BYTES;
    n_be.reverse();
    let mut cases = vec![];
    for (lo, hi, value) in [
        (0, 32, [0u8; 32]),
        (0, 32, n_be),
        (32, 64, [0u8; 32]),
        (32, 64, n_be),
    ] {
        let mut s = sig;
        s[lo..hi].copy_from_slice(&value);
        cases.push((s, msg));
    }
    for (sig, msg) in cases {
        let out = run(&sig, &msg, parity).unwrap();
        assert_eq!(&out[..64], &[0u8; 64]);
        assert_eq!(out[64], 1, "status 1");
        assert_eq!(&out[65..], &[0u8; 7]);
    }
}

/// No key exists, and the call says so (status 2, a zero key): `u1·G = −u2·R`
/// (the key at infinity; with R = t·G, z = s·t) and an `r` that is no curve
/// point's x (`r = 5`), for both parities.
#[test]
fn ecrec_syscall_answers_no_key() {
    let (t, s) = (
        Scalar::from(13u64) * Scalar::from(13u64),
        Scalar::from(0x51u64),
    );
    let r_pt = (ProjectivePoint::GENERATOR * t)
        .to_affine()
        .to_encoded_point(false);
    let mut opposite = [0u8; 64];
    opposite[..32].copy_from_slice(r_pt.x().unwrap());
    opposite[32..].copy_from_slice(&s.to_bytes());
    let opposite_parity = u64::from(r_pt.y().unwrap()[31] & 1);
    let opposite_msg: [u8; 32] = (s * t).to_bytes().into();
    let mut five = [0u8; 64];
    five[31] = 5;
    five[63] = 1;
    for (sig, msg, parity) in [
        (opposite, opposite_msg, opposite_parity),
        (five, [0x42u8; 32], 0),
        (five, [0x42u8; 32], 1),
    ] {
        let out = run(&sig, &msg, parity).unwrap();
        assert_eq!(&out[..64], &[0u8; 64]);
        assert_eq!(out[64], 2, "status 2");
        assert_eq!(&out[65..], &[0u8; 7]);
    }
}

#[test]
fn ecrec_syscall_rejects_a_parity_above_one() {
    let msg = [0x22u8; 32];
    let (sig, _, _) = sign(5, 7, &msg);
    for parity in [2u64, 3, u64::MAX] {
        assert!(matches!(
            run(&sig, &msg, parity),
            Err(ExecutionError::EcrecParityOutOfRange(p)) if p == parity
        ));
    }
}

/// ★ A hash overlapping the signature runs, with the natural answer: the call
/// reads the signature and the hash as memory holds them (the AIR reads the
/// signature at T and the hash at T + 1, both before the output's write), so
/// it equals the call on the same bytes at disjoint addresses.
#[test]
fn ecrec_syscall_reads_overlapping_operands_as_memory_holds_them() {
    let msg = [0x33u8; 32];
    let (sig, parity, _) = sign(5, 7, &msg);
    // The hash overlapping the signature (64 bytes at 0x2000); `run_at`
    // stores the hash last.
    for addr_msg in [0x2000u64, 0x2020, 0x2038, 0x1FE8] {
        let mut image = [0u8; 0x100];
        let at = |addr: u64| (addr - 0x1FE0) as usize;
        image[at(0x2000)..at(0x2040)].copy_from_slice(&sig);
        image[at(addr_msg)..at(addr_msg + 32)].copy_from_slice(&msg);
        let held: [u8; 64] = image[at(0x2000)..at(0x2040)].try_into().unwrap();
        let overlapping = run_at(&sig, &msg, parity, 0x1000, 0x2000, addr_msg)
            .unwrap_or_else(|e| panic!("hash at {addr_msg:#x}: {e}"));
        let apart = run_at(&held, &msg, parity, 0x1000, 0x2000, 0x3000).expect("disjoint");
        assert_eq!(overlapping, apart, "hash at {addr_msg:#x}");
    }
}

#[test]
fn ecrec_syscall_rejects_address_overflow() {
    let msg = [0x33u8; 32];
    let (sig, parity, _) = sign(5, 7, &msg);
    run_at(&sig, &msg, parity, 0x1000, 0x2000, 0x2040).expect("hash right after the signature");
    run_at(&sig, &msg, parity, 0x1000, 0x2000, 0x1FE0).expect("hash right before it");
    run_at(&sig, &msg, parity, 0x2000, 0x2000, 0x3000).expect("output aliasing the signature");
    // Each operand's last byte stays in the low limb: +71 out, +63 sig, +31 msg.
    for (out, s, m) in [
        (0xFFFF_FFB9, 0x2000, 0x3000),
        (0x1000, 0xFFFF_FFC1, 0x3000),
        (0x1000, 0x2000, 0xFFFF_FFE1),
    ] {
        assert!(matches!(
            run_at(&sig, &msg, parity, out, s, m),
            Err(ExecutionError::EcrecAddressOverflow)
        ));
    }
    run_at(&sig, &msg, parity, 0xFFFF_FFB8, 0x2000, 0x3000).expect("output ending at the limb top");
}

#[test]
fn ecrec_syscall_rejects_an_unaligned_operand() {
    let msg = [0x44u8; 32];
    let (sig, parity, _) = sign(5, 7, &msg);
    for (out, s, m) in [
        (0x1004, 0x2000, 0x3000),
        (0x1000, 0x2001, 0x3000),
        (0x1000, 0x2000, 0x3007),
    ] {
        assert!(matches!(
            run_at(&sig, &msg, parity, out, s, m),
            Err(ExecutionError::EcrecMisaligned)
        ));
    }
    run_at(&sig, &msg, parity, 0x1008, 0x2010, 0x3018).expect("aligned operands");
}

/// One input case of the `ecrecover_cases` guest: the operands' offset from an
/// 8-aligned address, the recovery id, `r ‖ s` and the hash.
fn ecrecover_case(shift: u8, recid: u8, sig: &[u8; 64], msg: &[u8; 32]) -> Vec<u8> {
    let mut case = vec![shift, recid];
    case.extend_from_slice(sig);
    case.extend_from_slice(msg);
    case
}

/// The `ecrecover_cases` guest (the ethrex guest's crypto provider) run on
/// `input`: its public output and its ECREC calls.
fn run_ecrecover_cases(input: &[u8]) -> (Vec<u8>, usize) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("program_artifacts/rust/ecrecover_cases.elf");
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{} (make compile-programs-rust): {e}", path.display()));
    let program = crate::elf::Elf::load(&bytes).unwrap();
    let result = crate::vm::execution::Executor::new(&program, input.to_vec())
        .unwrap()
        .run()
        .unwrap();
    let ecrec = result
        .logs
        .iter()
        .filter(|log| {
            log.src1_val == ECREC_SYSCALL_NUMBER
                && matches!(
                    result.instructions.get(&log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
        })
        .count();
    (result.return_values.memory_values, ecrec)
}

/// ★ A prover that chooses to bail cannot change an answer: the ethrex guest's
/// crypto provider (through the `ecrecover_cases` guest), run once against the
/// honest ECREC call and once with every call bailing (status 1 on every call, as
/// a prover may answer: a bail proves nothing), commits the same output byte for
/// byte, on valid signatures at aligned and unaligned operands, with the wrong
/// parity, at a high `s`, and on inputs the honest call bails on too. Every case
/// still makes its one ECREC call; on a bail the provider recovers the key in
/// software.
#[test]
fn a_chosen_bail_changes_no_recovered_key() {
    use crate::vm::instruction::execution::ECREC_ALWAYS_BAILS;
    let msg = [0x5Au8; 32];
    let (sig, parity, _) = sign(0xC0FF_EE11, 0x0BAD_F00D, &msg);
    let parity = parity as u8;
    let (sig2, parity2, _) = sign(77, 99, &[0x3Cu8; 32]);
    let mut high = sig2;
    let s_be: [u8; 32] = sig2[32..].try_into().unwrap();
    let s = Option::<Scalar>::from(Scalar::from_repr(s_be.into())).unwrap();
    high[32..].copy_from_slice(&(-s).to_bytes());
    let mut not_a_curve_x = [0u8; 64];
    not_a_curve_x[31] = 5;
    not_a_curve_x[63] = 1;
    let cases = [
        ecrecover_case(0, parity, &sig, &msg),
        ecrecover_case(3, parity, &sig, &msg),
        ecrecover_case(5, parity ^ 1, &sig, &msg),
        ecrecover_case(0, parity2 as u8, &sig2, &[0x3C; 32]),
        ecrecover_case(0, parity2 as u8 ^ 1, &high, &[0x3C; 32]),
        ecrecover_case(0, parity, &sig, &[0u8; 32]),
        ecrecover_case(0, 0, &not_a_curve_x, &msg),
    ];
    let input = cases.concat();
    let (honest, honest_calls) = run_ecrecover_cases(&input);
    ECREC_ALWAYS_BAILS.with(|bails| bails.set(true));
    let bailed = std::panic::catch_unwind(|| run_ecrecover_cases(&input));
    ECREC_ALWAYS_BAILS.with(|bails| bails.set(false));
    let (bailed, bailed_calls) = bailed.expect("the run with every call bailing");
    assert_eq!(
        (honest_calls, bailed_calls),
        (7, 7),
        "one ECREC call a case"
    );
    assert_eq!(bailed, honest, "the same answers with every call bailing");
    let tags: Vec<u8> = honest.chunks(33).map(|answer| answer[0]).collect();
    assert_eq!(
        tags,
        [0, 0, 0, 0, 0, 0, 2],
        "keys, then the bad r's failure"
    );
    assert_eq!(
        honest[..33],
        honest[33..66],
        "unaligned operands, the same key"
    );
    assert_eq!(
        honest[99..132],
        honest[132..165],
        "a high s recovers the low s's key with the other parity"
    );
}
