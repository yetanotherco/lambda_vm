//! The bn254 call (`crate::bn254`) through the instruction: its result, its
//! aliasing, every refusal (named, nothing written), and the address rule
//! swept at every start near a `2^32` boundary of the low address word.

use crate::bn254::{
    BN254_SYSCALL_NUMBER, Bn254Refusal, InputError, OP_MUL, POINT_BYTES, SCALAR_BYTES,
    words_of_point,
};
use crate::vm::instruction::decoding::Instruction;
use crate::vm::instruction::execution::ExecutionError;
use crate::vm::memory::Memory;
use crate::vm::registers::Registers;
use ecsm::bn254::{Affine, R, U256, mul};

const G: Affine = Affine {
    x: [1, 0, 0, 0],
    y: [2, 0, 0, 0],
};

/// The word every byte a call may write starts as.
const SENTINEL: u64 = 0x5A5A_A5A5_0F0F_F0F0;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn scalar(&mut self) -> U256 {
        std::array::from_fn(|_| self.next())
    }
}

fn point(rng: &mut Rng) -> Affine {
    mul(&G, &rng.scalar()).expect("a random multiple of G")
}

/// Writes `words` at `address`.
fn put(memory: &mut Memory, address: u64, words: &[u64]) {
    for (i, w) in words.iter().enumerate() {
        memory.store_doubleword(address + 8 * i as u64, *w).unwrap();
    }
}

fn get(memory: &Memory, address: u64, n: usize) -> Vec<u64> {
    (0..n)
        .map(|i| memory.load_doubleword(address + 8 * i as u64).unwrap())
        .collect()
}

/// The call with `x10..x13` = `[dst, p, k, op]` on `memory`; the registers
/// and the pc after it are checked unchanged (but the pc's step).
fn call(memory: &mut Memory, [dst, p, k, op]: [u64; 4]) -> Result<(), ExecutionError> {
    let mut pc = 0;
    let mut registers = Registers::default();
    registers.write(17, BN254_SYSCALL_NUMBER).unwrap();
    for (reg, v) in [(10, dst), (11, p), (12, k), (13, op)] {
        registers.write(reg, v).unwrap();
    }
    let log = Instruction::EcallEbreak.run(&mut pc, &mut registers, memory)?;
    assert_eq!(pc, 4, "the call falls through");
    for (reg, v) in [
        (10, dst),
        (11, p),
        (12, k),
        (13, op),
        (17, BN254_SYSCALL_NUMBER),
    ] {
        assert_eq!(registers.read(reg).unwrap(), v, "x{reg} unchanged");
    }
    assert_eq!((log.src1_val, log.src2_val), (BN254_SYSCALL_NUMBER, p));
    assert_eq!(log.dst_val, k);
    Ok(())
}

fn refusal(e: ExecutionError) -> Bn254Refusal {
    match e {
        ExecutionError::Bn254(r) => r,
        other => panic!("expected a bn254 refusal, got {other:?}"),
    }
}

const DATA: u64 = 0x10_000;

#[test]
fn the_call_writes_k_times_p() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for _ in 0..20 {
        let (p, k) = (point(&mut rng), rng.scalar());
        let mut memory = Memory::default();
        put(&mut memory, DATA, &words_of_point(&p));
        put(&mut memory, DATA + 0x100, &k);
        put(&mut memory, DATA + 0x200, &[SENTINEL; 8]);
        call(&mut memory, [DATA + 0x200, DATA, DATA + 0x100, OP_MUL]).unwrap();
        assert_eq!(
            get(&memory, DATA + 0x200, 8),
            words_of_point(&mul(&p, &k).unwrap())
        );
        // The inputs are untouched.
        assert_eq!(get(&memory, DATA, 8), words_of_point(&p));
        assert_eq!(get(&memory, DATA + 0x100, 4), k);
    }
}

/// ★ The inputs are read before the result is written: the result over the
/// point, over the scalar (and the word past it), the scalar inside the
/// point (it is the point's x), all three at one place, and partial overlaps
/// in either direction.
#[test]
fn bn_aliases_read_before_write() {
    let mut rng = Rng(99);
    let p = point(&mut rng);
    let k = rng.scalar();
    let pw = words_of_point(&p);
    let cases: &[(u64, u64, u64)] = &[
        // (dst, p, k) offsets from DATA.
        (0, 0, 0x100),
        (0x100, 0, 0x100),
        (0x0f8, 0, 0x100),
        (0x108, 0, 0x100),
        (0x200, 0, 0),
        (0x200, 0, 0x20),
        (0, 0, 0),
        (0x28, 0, 0x100),
        (0, 0x18, 0x100),
    ];
    for &(d, pa, ka) in cases {
        let mut memory = Memory::default();
        put(&mut memory, DATA, &[SENTINEL; 96]);
        // The scalar first, then the point over it where they share bytes:
        // what the call reads is what memory holds after both.
        put(&mut memory, DATA + ka, &k);
        put(&mut memory, DATA + pa, &pw);
        let read_p = crate::bn254::point_of_words(&get(&memory, DATA + pa, 8).try_into().unwrap());
        let read_k: U256 = get(&memory, DATA + ka, 4).try_into().unwrap();
        let want = mul(&read_p, &read_k);
        let before = get(&memory, DATA, 96);
        match call(&mut memory, [DATA + d, DATA + pa, DATA + ka, OP_MUL]) {
            Ok(()) => {
                let want = want.expect("the executor took it");
                let mut expect = before.clone();
                for (i, w) in words_of_point(&want).into_iter().enumerate() {
                    expect[(d / 8) as usize + i] = w;
                }
                assert_eq!(
                    get(&memory, DATA, 96),
                    expect,
                    "dst {d:#x} p {pa:#x} k {ka:#x}"
                );
            }
            Err(e) => {
                assert_eq!(refusal(e), Bn254Refusal::Input(want.unwrap_err()));
                assert_eq!(get(&memory, DATA, 96), before, "nothing written");
            }
        }
    }
}

/// ★ Every refusal is named, and nothing is written: the operation (0, 2,
/// one with high bits), each operand misaligned, a coordinate at or above
/// `p`, a point off the curve (infinity's `(0, 0)` among them), and each
/// zero residue `q·r` (`q = 0…5`).
#[test]
fn bn_raw_refusals_are_named_and_write_nothing() {
    let (dst, pa, ka) = (DATA + 0x200, DATA, DATA + 0x100);
    let run = |p: &[u64; 8], k: &U256, regs: [u64; 4]| {
        let mut memory = Memory::default();
        put(&mut memory, pa, p);
        put(&mut memory, ka, k);
        put(&mut memory, dst, &[SENTINEL; 8]);
        let r = call(&mut memory, regs).map_err(refusal);
        if r.is_err() {
            assert_eq!(get(&memory, dst, 8), vec![SENTINEL; 8], "nothing written");
        }
        r
    };
    let gw = words_of_point(&G);
    let five = [5, 0, 0, 0];
    for op in [0, 2, 3, u64::MAX, (1 << 32) | 1] {
        assert_eq!(
            run(&gw, &five, [dst, pa, ka, op]),
            Err(Bn254Refusal::UnknownOp(op))
        );
    }
    for (regs, at) in [
        ([dst + 4, pa, ka, OP_MUL], dst + 4),
        ([dst, pa + 1, ka, OP_MUL], pa + 1),
        ([dst, pa, ka + 2, OP_MUL], ka + 2),
    ] {
        assert_eq!(run(&gw, &five, regs), Err(Bn254Refusal::Misaligned(at)));
    }
    let regs = [dst, pa, ka, OP_MUL];
    let p = ecsm::bn254::P;
    for bad in [p, [p[0] + 1, p[1], p[2], p[3]], [u64::MAX; 4]] {
        let mut w = gw;
        w[..4].copy_from_slice(&bad);
        assert_eq!(
            run(&w, &five, regs),
            Err(Bn254Refusal::Input(InputError::CoordinateNotBelowP))
        );
        let mut w = gw;
        w[4..].copy_from_slice(&bad);
        assert_eq!(
            run(&w, &five, regs),
            Err(Bn254Refusal::Input(InputError::CoordinateNotBelowP))
        );
    }
    for w in [
        [0u64; 8],
        [1, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0],
    ] {
        assert_eq!(
            run(&w, &five, regs),
            Err(Bn254Refusal::Input(InputError::OffCurve))
        );
    }
    let mut multiple = [0u64; 4];
    for _ in 0..6 {
        assert_eq!(
            run(&gw, &multiple, regs),
            Err(Bn254Refusal::Input(InputError::ZeroResidue))
        );
        let mut carry = false;
        for (m, r) in multiple.iter_mut().zip(R) {
            let (s, c1) = m.overflowing_add(r);
            let (s, c2) = s.overflowing_add(u64::from(carry));
            *m = s;
            carry = c1 || c2;
        }
    }
    // One past a multiple is taken.
    assert!(run(&gw, &[1, 0, 0, 0], regs).is_ok());
    let mut r_plus_one = R;
    r_plus_one[0] += 1;
    assert!(run(&gw, &r_plus_one, regs).is_ok());
}

/// ★ The address rule at every 8-aligned start in the last `size + 8`
/// bytes below a `2^32` boundary of the low address word, for each operand
/// alone, at high words 0, 1 and near the top of the space: a start is taken
/// exactly when the operand's last byte stays below the boundary (the word
/// memory mints a word only at a low address word below `2^32`).
#[test]
fn bn_operands_cross_no_low_word_boundary() {
    let gw = words_of_point(&G);
    let five = [5u64, 0, 0, 0];
    for high in [0u64, 1, 0xFFFF_FFFE] {
        let boundary = (high + 1) << 32;
        for (which, size) in [(0usize, POINT_BYTES), (1, POINT_BYTES), (2, SCALAR_BYTES)] {
            let mut start = boundary - size - 8;
            while start < boundary {
                // The other two operands sit well inside the window below.
                let mut regs = [boundary - 0x400, boundary - 0x300, boundary - 0x200, OP_MUL];
                regs[which] = start;
                let mut memory = Memory::default();
                put(&mut memory, regs[1], &gw);
                put(&mut memory, regs[2], &five);
                let fits = start + size <= boundary;
                let got = call(&mut memory, regs).map_err(refusal);
                if fits {
                    assert_eq!(got, Ok(()), "start {start:#x} operand {which}");
                } else {
                    assert_eq!(
                        got,
                        Err(Bn254Refusal::CrossesBoundary(start)),
                        "start {start:#x} operand {which}"
                    );
                }
                start += 8;
            }
        }
    }
}
