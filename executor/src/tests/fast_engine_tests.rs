//! The fast engine ([`FastExecutor`]) against the reference [`Executor`]:
//! random programs over every op and register/immediate edge, every ecall
//! and its refusals, accesses on and across the flat regions' edges. Each
//! window's logs, the state after it (pc, registers, the published memory)
//! and every error must be the reference's.
use crate::elf::{Elf, Segment};
use crate::vm::engine::{Engine, EngineKind};
use crate::vm::execution::{Executor, ExecutorError};
use crate::vm::fast::FastExecutor;
use crate::vm::flat_memory::{FlatLayout, FlatMemory};
use crate::vm::history::NO_ACCESS;
use crate::vm::instruction::execution::{
    BLAKE2B_SYSCALL_NUMBER, BN254_SYSCALL_NUMBER, BSWAP64_SYSCALL_NUMBER,
    DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_SYSCALL_NUMBER, ECREC_SYSCALL_NUMBER,
    JUMPDEST_SYSCALL_NUMBER, KECCAK256_SYSCALL_NUMBER, SHA256_SYSCALL_NUMBER,
};
use crate::vm::logs::Log;
use crate::vm::memory::{GuestMemory, Memory, MemoryError, PRIVATE_INPUT_START_INDEX};
use proptest::prelude::*;

/// A small layout: the low region's end at 1 MiB and the high region the top
/// 1 MiB, so accesses on and across both edges are cheap to reach.
const SMALL: FlatLayout = FlatLayout {
    low_end: 1 << 20,
    high_base: 0u64.wrapping_sub(1 << 20),
};

const LAYOUTS: [FlatLayout; 2] = [SMALL, FlatLayout::GUEST];

/// Where the registers' initial values (and some data) sit: reachable by a
/// load at a 12-bit offset from `x0`.
const DATA_BASE: u64 = 0x100;

/// Addresses near where an access can go wrong: page and chunk edges, both
/// layouts' region edges, the private input, the paged store's directories,
/// the top of the space.
fn edges() -> Vec<u64> {
    let mut edges = vec![
        0,
        DATA_BASE,
        0x1000,
        0xFFFF,
        0x1_0000,
        0xFF00_0000,
        1 << 33,
        1 << 40,
        u64::MAX,
        u64::MAX - 7,
        u64::MAX - 0x800,
        0u64.wrapping_sub(0x1000),
        0u64.wrapping_sub(16),
    ];
    for layout in LAYOUTS {
        edges.extend([
            layout.low_end,
            layout.low_end - 4,
            layout.low_end - 0x800,
            layout.high_base,
            layout.high_base - 3,
            layout.high_base + 0x7FC,
            // A chunk's and a page's edge inside the high region.
            layout.high_base + 0x1000,
            layout.high_base + 0x1_0000,
        ]);
    }
    edges
}

/// A register value: an edge plus a small offset, a small number, a syscall
/// number, or anything.
fn value() -> impl Strategy<Value = u64> {
    let edges = edges();
    let n = edges.len();
    prop_oneof![
        4 => (0..n, -24i64..24).prop_map(move |(i, d)| edges[i].wrapping_add_signed(d)),
        2 => 0u64..300,
        1 => prop::sample::select(SYSCALLS.to_vec()),
        1 => Just(i64::MIN as u64),
        1 => Just(u64::MAX),
        2 => any::<u64>(),
    ]
}

/// Every syscall number the executor knows, and some it does not.
const SYSCALLS: [u64; 18] = [
    1,
    2,
    64,
    93,
    // The retired calls' numbers (the Keccak permutation, BLAKE3's two, ECSM,
    // HINT): both engines must refuse them alike.
    u64::MAX - 1,
    KECCAK256_SYSCALL_NUMBER,
    u64::MAX - 2,
    u64::MAX - 3,
    u64::MAX - 10,
    ECREC_SYSCALL_NUMBER,
    DMA_MEMCPY_SYSCALL_NUMBER,
    DMA_MEMSET_SYSCALL_NUMBER,
    u64::MAX - 31,
    BN254_SYSCALL_NUMBER,
    JUMPDEST_SYSCALL_NUMBER,
    0,
    77,
    u64::MAX - 40,
];

// --- RV64IM encoders ---------------------------------------------------------

fn r(opcode: u32, f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32) -> u32 {
    f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | opcode
}

fn i(opcode: u32, imm: i32, rs1: u32, f3: u32, rd: u32) -> u32 {
    ((imm as u32) & 0xFFF) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | opcode
}

fn s(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
    let imm = imm as u32;
    ((imm >> 5) & 0x7F) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | (imm & 0x1F) << 7 | 0x23
}

fn b(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
    let imm = imm as u32;
    ((imm >> 12) & 1) << 31
        | ((imm >> 5) & 0x3F) << 25
        | rs2 << 20
        | rs1 << 15
        | f3 << 12
        | ((imm >> 1) & 0xF) << 8
        | ((imm >> 11) & 1) << 7
        | 0x63
}

fn j(imm: i32, rd: u32) -> u32 {
    let imm = imm as u32;
    ((imm >> 20) & 1) << 31
        | ((imm >> 1) & 0x3FF) << 21
        | ((imm >> 11) & 1) << 20
        | ((imm >> 12) & 0xFF) << 12
        | rd << 7
        | 0x6F
}

/// `(f3, f7)` of the 64-bit register-register ops.
const R_OPS: [(u32, u32); 18] = [
    (0, 0x00),
    (0, 0x20),
    (4, 0),
    (6, 0),
    (7, 0),
    (1, 0),
    (5, 0),
    (5, 0x20),
    (2, 0),
    (3, 0),
    (0, 1),
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 1),
];

/// `(f3, f7)` of the 32-bit register-register ops.
const RW_OPS: [(u32, u32); 10] = [
    (0, 0x00),
    (0, 0x20),
    (1, 0),
    (5, 0),
    (5, 0x20),
    (0, 1),
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 1),
];

/// `ld x, (DATA_BASE + 8k)(x0)`.
fn ld_data(rd: u32, k: u64) -> u32 {
    i(0x03, (DATA_BASE + 8 * k) as i32, 0, 3, rd)
}

fn imm12() -> impl Strategy<Value = i32> {
    prop_oneof![
        3 => -2048i32..2048,
        1 => prop::sample::select(vec![0, -1, 1, 2047, -2048, 7, -8, 4, -4]),
    ]
}

fn reg() -> impl Strategy<Value = u32> {
    prop_oneof![5 => 0u32..32, 1 => Just(0u32)]
}

/// The ecalls a random program makes, by number: every one whose operands
/// cannot ask the host for a buffer of an arbitrary length (print, panic and
/// Keccak-256 can: `ecalls_run_alike` bounds their lengths).
const RANDOM_ECALLS: [i32; 14] = [
    64, 93, -2, -3, -4, -6, -11, -12, -17, -23, -24, -30, -31, -32,
];

/// Any instruction word the decoder accepts, its fields at their edges; an
/// ecall comes with the `addi a7, x0, n` that picks it.
fn word() -> impl Strategy<Value = Vec<u32>> {
    prop_oneof![
        40 => one_word().prop_map(|w| vec![w]),
        1 => prop::sample::select(RANDOM_ECALLS.to_vec())
            .prop_map(|n| vec![i(0x13, n, 0, 0, 17), 0x73]),
    ]
}

fn one_word() -> impl Strategy<Value = u32> {
    // Jump and branch offsets: mostly a few instructions away, rarely 2
    // bytes off (a misaligned pc) or far (out of the code).
    let offset = prop_oneof![
        20 => (-12i32..12).prop_map(|k| 4 * k),
        1 => (-12i32..12).prop_map(|k| 4 * k + 2),
        1 => (-2048i32..2048).prop_map(|k| 2 * k),
    ];
    prop_oneof![
        16 => (0..R_OPS.len(), reg(), reg(), reg()).prop_map(|(k, rd, rs1, rs2)| {
            let (f3, f7) = R_OPS[k];
            r(0x33, f7, rs2, rs1, f3, rd)
        }),
        8 => (0..RW_OPS.len(), reg(), reg(), reg()).prop_map(|(k, rd, rs1, rs2)| {
            let (f3, f7) = RW_OPS[k];
            r(0x3B, f7, rs2, rs1, f3, rd)
        }),
        // addi, slti, sltiu, xori, ori, andi
        12 => (prop::sample::select(vec![0u32, 2, 3, 4, 6, 7]), reg(), reg(), imm12())
            .prop_map(|(f3, rd, rs1, imm)| i(0x13, imm, rs1, f3, rd)),
        // slli, srli, srai
        4 => (prop::sample::select(vec![(1u32, 0i32), (5, 0), (5, 0x400)]), reg(), reg(), 0i32..64)
            .prop_map(|((f3, tag), rd, rs1, sh)| i(0x13, tag | sh, rs1, f3, rd)),
        4 => (reg(), reg(), imm12()).prop_map(|(rd, rs1, imm)| i(0x1B, imm, rs1, 0, rd)),
        // slliw, srliw, sraiw
        4 => (prop::sample::select(vec![(1u32, 0i32), (5, 0), (5, 0x400)]), reg(), reg(), 0i32..32)
            .prop_map(|((f3, tag), rd, rs1, sh)| i(0x1B, tag | sh, rs1, f3, rd)),
        16 => (0u32..7, reg(), reg(), imm12()).prop_map(|(f3, rd, rs1, imm)| i(0x03, imm, rs1, f3, rd)),
        12 => (0u32..4, reg(), reg(), imm12()).prop_map(|(f3, rs2, rs1, imm)| s(imm, rs2, rs1, f3)),
        8 => (prop::sample::select(vec![0u32, 1, 4, 5, 6, 7]), reg(), reg(), offset.clone())
            .prop_map(|(f3, rs1, rs2, off)| b(off, rs2, rs1, f3)),
        2 => (reg(), offset).prop_map(|(rd, off)| j(off, rd)),
        1 => (reg(), reg(), imm12()).prop_map(|(rd, rs1, imm)| i(0x67, imm, rs1, 0, rd)),
        3 => (reg(), any::<u32>()).prop_map(|(rd, imm)| (imm & 0xFFFF_F000) | rd << 7 | 0x37),
        3 => (reg(), any::<u32>()).prop_map(|(rd, imm)| (imm & 0xFFFF_F000) | rd << 7 | 0x17),
        1 => Just(0x0000_000Fu32),
        // csrrw / csrrs: trap words, which stop the run
        1 => (prop::sample::select(vec![1u32, 2]), reg(), reg(), 0i32..4096)
            .prop_map(|(f3, rd, rs1, csr)| i(0x73, csr, rs1, f3, rd)),
    ]
}

/// A program: its registers loaded from the data segment, then `body`, then
/// a halt; the code at `code_base`.
fn program(code_base: u64, regs: &[u64], extra: &[u8], body: &[u32]) -> Elf {
    let mut code: Vec<u32> = (1..32).map(|rd| ld_data(rd, rd as u64 - 1)).collect();
    code.extend_from_slice(body);
    code.push(i(0x13, 93, 0, 0, 17)); // addi a7, x0, 93
    code.push(0x73); // ecall: halt
    let mut data: Vec<u32> = regs
        .iter()
        .flat_map(|&v| [v as u32, (v >> 32) as u32])
        .collect();
    data.extend(
        extra
            .chunks(4)
            .map(|c| c.iter().rev().fold(0u32, |w, &b| w << 8 | b as u32)),
    );
    Elf {
        entry_point: code_base,
        data: vec![
            Segment {
                base_addr: DATA_BASE,
                values: data,
                is_executable: false,
            },
            Segment {
                base_addr: code_base,
                values: code,
                is_executable: true,
            },
        ],
    }
}

fn record(log: &Log) -> [u64; 5] {
    [
        log.current_pc,
        log.next_pc,
        log.src1_val,
        log.src2_val,
        log.dst_val,
    ]
}

fn error(e: &ExecutorError) -> String {
    format!("{e:?}")
}

/// What a window of either engine came to.
type Window = Result<Option<Vec<[u64; 5]>>, String>;

/// Runs `program` on the reference and on the fast engine with `layout`,
/// window by window (sizes cycling through `windows`, at most `cycles` in
/// all), and checks every window's logs and error, and the pc, registers
/// and published memory after it, are the reference's. Every other window
/// is taken with `resume_owned`.
pub(crate) fn same_run(
    program: &Elf,
    input: Vec<u8>,
    layout: FlatLayout,
    windows: &[usize],
    cycles: usize,
) -> Result<(), TestCaseError> {
    let reference = Executor::new(program, input.clone());
    let fast = FastExecutor::with_layout(program, input, layout);
    let (mut reference, mut fast) = match (reference, fast) {
        (Ok(r), Ok(f)) => (r, f),
        (Err(r), Err(f)) => {
            prop_assert_eq!(error(&r), error(&f));
            return Ok(());
        }
        (r, f) => {
            return Err(TestCaseError::fail(format!(
                "setup: reference {:?}, fast {:?}",
                r.err().map(|e| error(&e)),
                f.err().map(|e| error(&e))
            )));
        }
    };
    let first = fast.snapshot();
    let first_digest = first.content_digest();
    prop_assert_eq!(reference.memory().snapshot().content_digest(), first_digest);
    let mut done = 0;
    for (n, &window) in windows.iter().cycle().enumerate() {
        if done >= cycles {
            break;
        }
        let (want, got): (Window, Window) = if n % 2 == 0 {
            (
                reference
                    .resume_with_limit(window)
                    .map(|l| l.map(|l| l.iter().map(record).collect()))
                    .map_err(|e| error(&e)),
                fast.resume_with_limit(window)
                    .map(|l| l.map(|l| l.iter().map(record).collect()))
                    .map_err(|e| error(&e)),
            )
        } else {
            (
                reference
                    .resume_owned(window)
                    .map(|l| l.map(|l| l.iter().map(record).collect()))
                    .map_err(|e| error(&e)),
                fast.resume_owned(window)
                    .map(|l| l.map(|l| l.iter().map(record).collect()))
                    .map_err(|e| error(&e)),
            )
        };
        prop_assert_eq!(&want, &got, "window {} at cycle {}", n, done);
        prop_assert_eq!(reference.pc(), fast.pc());
        prop_assert_eq!(
            reference.registers().to_array(),
            fast.registers().to_array()
        );
        prop_assert_eq!(
            reference.memory().snapshot().content_digest(),
            fast.snapshot().content_digest(),
            "memory after window {}",
            n
        );
        match want {
            Ok(Some(logs)) => done += logs.len(),
            _ => break,
        }
    }
    // A published snapshot keeps reading its moment.
    prop_assert_eq!(first.content_digest(), first_digest);
    prop_assert_eq!(
        GuestMemory::public_output(reference.memory()),
        fast.memory().public_output_bytes()
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    // Random programs over every op, register and immediate edge: x0 as a
    // source and a destination, the W ops, division by zero and overflow,
    // loads and stores on and across the flat regions' edges, jumps and
    // branches to misaligned or undecoded addresses, ecalls with whatever
    // the registers hold.
    #[test]
    fn random_programs_run_alike(
        regs in prop::collection::vec(value(), 31),
        // x17 never starts as print, panic or Keccak-256 (see `RANDOM_ECALLS`).
        a7 in prop::sample::select(RANDOM_ECALLS.to_vec()),
        extra in prop::collection::vec(any::<u8>(), 0..256),
        body in prop::collection::vec(word(), 1..80).prop_map(|w| w.concat()),
        code in prop::sample::select(vec![0x1000u64, 0x4_0000, (1 << 20) - 0x100, 0xFF00_0000]),
        windows in prop::collection::vec(1usize..64, 1..4),
    ) {
        let mut regs = regs;
        regs[16] = a7 as i64 as u64;
        for layout in LAYOUTS {
            let elf = program(code, &regs, &extra, &body);
            same_run(&elf, vec![], layout, &windows, 4_000)?;
        }
    }

    // The ecalls, each with operands drawn from where they are accepted and
    // where they are refused: unaligned, overlapping, past a 2^32 limb or the
    // end of the space, across the flat regions' edges, over-long.
    #[test]
    fn ecalls_run_alike(
        calls in prop::collection::vec(
            (
                prop::sample::select(SYSCALLS.to_vec()),
                prop::collection::vec(ecall_operand(), 4),
            ),
            1..5,
        ),
        extra in prop::collection::vec(any::<u8>(), 0..512),
        input in prop::collection::vec(any::<u8>(), 0..64),
    ) {
        // Each call: x10..x13 and x17 loaded from its data, then ecall.
        let mut regs = Vec::new();
        let mut body = Vec::new();
        for (number, operands) in &calls {
            let mut operands = operands.clone();
            // Print, panic and Keccak-256 read a buffer of x11 bytes into a
            // host allocation: at most 4 KiB here.
            if [1, 2, KECCAK256_SYSCALL_NUMBER].contains(number) {
                operands[1] %= 4097;
            }
            let operands = &operands;
            let k = 31 + regs.len() as u64;
            for (j, rd) in [10u32, 11, 12, 13].into_iter().enumerate() {
                body.push(ld_data(rd, k + j as u64));
            }
            body.push(ld_data(17, k + 4));
            body.push(0x73);
            regs.extend_from_slice(operands);
            regs.push(*number);
        }
        // The first 31 values are the prologue's registers: x1 = 1 for the
        // commit fd, the rest small numbers.
        let mut all: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
        all.extend(regs);
        for layout in LAYOUTS {
            let elf = program(0x1000, &all, &extra, &body);
            same_run(&elf, input.clone(), layout, &[1, 2, 3], 1_000)?;
        }
    }
}

/// ★ bn254 calls (`crate::bn254`) that the executor takes, run alike on both
/// engines: random points and scalars, the result over the point, over the
/// scalar and all three at one place, then one refused call (the zero
/// residue) that stops both runs with the same error.
#[test]
fn bn254_calls_run_alike() {
    use crate::bn254::{OP_MUL, words_of_point};
    use ecsm::bn254::{Affine, mul};
    let g = Affine {
        x: [1, 0, 0, 0],
        y: [2, 0, 0, 0],
    };
    let mut seed = 0x0bad_5eed_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Six calls: (dst, p, k) as offsets into the extra data, whose point and
    // scalar slots are filled below.
    let shape: [(u64, u64, u64); 6] = [
        (0x300, 0x000, 0x200),
        (0x340, 0x040, 0x220),
        (0x080, 0x080, 0x240),
        (0x260, 0x0c0, 0x260),
        (0x100, 0x100, 0x100),
        (0x380, 0x140, 0x2a0),
    ];
    let mut extra = vec![0u8; 0x400];
    let mut fill = |at: u64, words: &[u64]| {
        for (i, w) in words.iter().enumerate() {
            let o = at as usize + 8 * i;
            extra[o..o + 8].copy_from_slice(&w.to_le_bytes());
        }
    };
    for &(_, p, k) in &shape {
        let s: [u64; 4] = std::array::from_fn(|_| next());
        let point = mul(&g, &s).expect("a multiple of G");
        let scalar: [u64; 4] = std::array::from_fn(|_| next());
        fill(p, &words_of_point(&point));
        if k != p {
            fill(k, &scalar);
        }
    }
    // The last call's scalar is r: refused.
    fill(0x2a0, &ecsm::bn254::R);
    let prologue: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
    let regs_len = prologue.len() + 5 * shape.len();
    let extra_base = DATA_BASE + 8 * regs_len as u64;
    let mut regs = prologue;
    let mut body = Vec::new();
    for (n, &(d, p, k)) in shape.iter().enumerate() {
        let at = 31 + 5 * n as u64;
        for (j, rd) in [10u32, 11, 12, 13, 17].into_iter().enumerate() {
            body.push(ld_data(rd, at + j as u64));
        }
        body.push(0x73);
        regs.extend([
            extra_base + d,
            extra_base + p,
            extra_base + k,
            OP_MUL,
            BN254_SYSCALL_NUMBER,
        ]);
    }
    for layout in LAYOUTS {
        let elf = program(0x1000, &regs, &extra, &body);
        same_run(&elf, vec![], layout, &[1, 2, 3, 7], 1_000).unwrap();
    }
}

/// Four calls of `[5]G` (three steps each, twelve in all), each result to
/// its own place: the program, `G`, and the last result's address.
fn four_bn254_calls() -> (Elf, ecsm::bn254::Affine, u64) {
    use crate::bn254::{OP_MUL, words_of_point};
    let g = ecsm::bn254::Affine {
        x: [1, 0, 0, 0],
        y: [2, 0, 0, 0],
    };
    // G at 0, K = 5 at 0x40, four results from 0x80.
    let mut extra = vec![0u8; 0x180];
    for (i, w) in words_of_point(&g).iter().enumerate() {
        extra[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
    }
    extra[0x40] = 5;
    let prologue: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
    let calls = 4;
    let extra_base = DATA_BASE + 8 * (prologue.len() + 5 * calls) as u64;
    let mut regs = prologue;
    let mut body = Vec::new();
    for n in 0..calls {
        let at = 31 + 5 * n as u64;
        for (j, rd) in [10u32, 11, 12, 13, 17].into_iter().enumerate() {
            body.push(ld_data(rd, at + j as u64));
        }
        body.push(0x73);
        regs.extend([
            extra_base + 0x80 + 0x40 * n as u64,
            extra_base,
            extra_base + 0x40,
            OP_MUL,
            BN254_SYSCALL_NUMBER,
        ]);
    }
    let elf = program(0x1000, &regs, &extra, &body);
    let last = extra_base + 0x80 + 0x40 * (calls as u64 - 1);
    (elf, g, last)
}

/// ★ The run's bn254 budget (`bn_last_call_under_the_cap_and_first_over`),
/// on both engines alike: four calls of `[5]G` (three steps each, twelve in
/// all) run to the end under caps of four calls and twelve steps; under
/// three calls, or eleven steps, the fourth call is refused by name before
/// it writes, and both engines stop with the same error at the same cycle.
#[test]
fn the_bn254_budget_takes_the_last_call_and_refuses_the_first_over() {
    let (elf, g, last) = four_bn254_calls();
    let run = |caps: (u64, u64)| -> [Result<u64, String>; 2] {
        let mut reference = Executor::new(&elf, vec![]).expect("the executor");
        reference.set_bn254_caps(caps.0, caps.1);
        let mut fast = FastExecutor::new(&elf, vec![]).expect("the fast engine");
        fast.set_bn254_caps(caps.0, caps.1);
        let a = (|| {
            while reference.resume_with_limit(1 << 10)?.is_some() {}
            Ok::<_, ExecutorError>(())
        })()
        .map(|()| reference.memory().load_doubleword(last).unwrap())
        .map_err(|e| error(&e));
        let b = (|| {
            while fast.resume_with_limit(1 << 10)?.is_some() {}
            Ok::<_, ExecutorError>(())
        })()
        .map(|()| GuestMemory::load_doubleword(fast.memory(), last).unwrap())
        .map_err(|e| error(&e));
        [a, b]
    };
    let five = ecsm::bn254::mul(&g, &[5, 0, 0, 0]).unwrap();
    for result in run((4, 12)) {
        assert_eq!(result, Ok(five.x[0]), "at the caps");
    }
    for (caps, refusal) in [
        (
            (3, 100),
            "OverBudget { calls: 4, steps: 12, max_calls: 3, max_steps: 100 }",
        ),
        (
            (100, 11),
            "OverBudget { calls: 4, steps: 12, max_calls: 100, max_steps: 11 }",
        ),
    ] {
        let [a, b] = run(caps);
        assert_eq!(a, b, "{caps:?}: both engines alike");
        let why = a.expect_err("the fourth call is refused");
        assert!(why.contains(refusal), "{caps:?}: {why}");
    }
}

/// The same budget on the fast engine's other loops: the word history and
/// the lean stream (the prover's run) and the translated engine's state-only
/// run (the cluster's count pass). Each takes the four calls at the caps and
/// stops with the same refusal at the same cycle as the plain loop over them.
#[test]
fn the_bn254_budget_stops_every_fast_loop_alike() {
    let (elf, g, last) = four_bn254_calls();
    type Stop = (Result<(), String>, u64);
    let runs = |caps: (u64, u64)| -> Vec<(&'static str, Stop, u64)> {
        let fresh = || {
            let mut f = FastExecutor::new(&elf, vec![]).expect("the fast engine");
            f.set_bn254_caps(caps.0, caps.1);
            f
        };
        let stop = |f: &FastExecutor, r: Result<(), ExecutorError>| -> (Stop, u64) {
            let result = GuestMemory::load_doubleword(f.memory(), last).unwrap();
            ((r.map_err(|e| error(&e)), f.cycles()), result)
        };
        let mut out = Vec::new();
        let mut plain = fresh();
        let r = (|| {
            while plain.resume_with_limit(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&plain, r);
        out.push(("plain", s, v));
        let mut words = fresh();
        words.enable_word_history().unwrap();
        let r = (|| {
            while words.resume_word_history(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&words, r);
        out.push(("word history", s, v));
        let mut lean = fresh();
        lean.enable_word_history().unwrap();
        lean.enable_lean_stream().unwrap();
        let r = (|| {
            while lean.resume_word_lean(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&lean, r);
        out.push(("lean", s, v));
        // The translated engine is Linux x86-64's alone.
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let mut translated = FastExecutor::new_translated_plain(&elf, vec![]).unwrap();
            translated.set_bn254_caps(caps.0, caps.1);
            let r = (|| {
                while translated.pc() != 0 {
                    translated.advance_state(1 << 10)?;
                }
                Ok(())
            })();
            let (s, v) = stop(&translated, r);
            out.push(("translated", s, v));
        }
        out
    };
    let five = ecsm::bn254::mul(&g, &[5, 0, 0, 0]).unwrap();
    for caps in [(4, 12), (3, 100), (100, 11)] {
        let runs = runs(caps);
        let (_, first, _) = &runs[0];
        for (name, stop, value) in &runs {
            assert_eq!(stop, first, "{caps:?}: {name} against the plain loop");
            if caps == (4, 12) {
                assert_eq!(stop.0, Ok(()), "{name} at the caps");
                assert_eq!(*value, five.x[0], "{name} at the caps");
            } else {
                let why = stop.0.as_ref().expect_err("the fourth call is refused");
                assert!(
                    why.contains("OverBudget { calls: 4, steps: 12"),
                    "{name}: {why}"
                );
                assert_eq!(*value, 0, "{name}: the refused call wrote nothing");
            }
        }
    }
}

/// Three JUMPDEST calls of 65 bytes (two rows each, six in all), each
/// bitmap to its own place: the program and the last bitmap's address.
fn three_jumpdest_calls() -> (Elf, u64) {
    // The code (65 JUMPDESTs) at 0, three bitmaps of two words from 0x60.
    let mut extra = vec![0x5bu8; 0x48];
    extra.extend([0u8; 0x30]);
    let prologue: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
    let calls = 3;
    let extra_base = DATA_BASE + 8 * (prologue.len() + 4 * calls) as u64;
    let mut regs = prologue;
    let mut body = Vec::new();
    for n in 0..calls {
        let at = 31 + 4 * n as u64;
        for (j, rd) in [10u32, 11, 12, 17].into_iter().enumerate() {
            body.push(ld_data(rd, at + j as u64));
        }
        body.push(0x73);
        regs.extend([
            extra_base + 0x48 + 0x10 * n as u64,
            extra_base,
            65,
            JUMPDEST_SYSCALL_NUMBER,
        ]);
    }
    let elf = program(0x1000, &regs, &extra, &body);
    (elf, extra_base + 0x48 + 0x10 * (calls as u64 - 1))
}

/// ★ The run's JUMPDEST budget on every engine loop alike: the reference,
/// the fast engine's plain loop, its word history and lean stream (the
/// prover's run) and the translated engine's state-only run (the cluster's
/// count pass). Three calls of two rows run to the end under a cap of six
/// rows; under five, the third is refused by name before it writes, every
/// loop at the same cycle.
#[test]
fn the_jumpdest_budget_stops_every_loop_alike() {
    let (elf, last) = three_jumpdest_calls();
    type Stop = (Result<(), String>, u64);
    let runs = |cap: u64| -> Vec<(&'static str, Stop, u64)> {
        let fresh = || {
            let mut f = FastExecutor::new(&elf, vec![]).expect("the fast engine");
            f.set_jumpdest_cap(cap);
            f
        };
        let stop = |f: &FastExecutor, r: Result<(), ExecutorError>| -> (Stop, u64) {
            let result = GuestMemory::load_doubleword(f.memory(), last).unwrap();
            ((r.map_err(|e| error(&e)), f.cycles()), result)
        };
        let mut out = Vec::new();
        let mut reference = Executor::new(&elf, vec![]).expect("the executor");
        reference.set_jumpdest_cap(cap);
        let r = (|| {
            while reference.resume_with_limit(1 << 10)?.is_some() {}
            Ok(())
        })();
        let value = reference.memory().load_doubleword(last).unwrap();
        // The reference counts no cycles; its stop is compared by its error.
        out.push(("reference", (r.map_err(|e| error(&e)), 0), value));
        let mut plain = fresh();
        let r = (|| {
            while plain.resume_with_limit(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&plain, r);
        out.push(("plain", s, v));
        let mut words = fresh();
        words.enable_word_history().unwrap();
        let r = (|| {
            while words.resume_word_history(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&words, r);
        out.push(("word history", s, v));
        let mut lean = fresh();
        lean.enable_word_history().unwrap();
        lean.enable_lean_stream().unwrap();
        let r = (|| {
            while lean.resume_word_lean(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&lean, r);
        out.push(("lean", s, v));
        // The translated engine is Linux x86-64's alone.
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let mut translated = FastExecutor::new_translated_plain(&elf, vec![]).unwrap();
            translated.set_jumpdest_cap(cap);
            let r = (|| {
                while translated.pc() != 0 {
                    translated.advance_state(1 << 10)?;
                }
                Ok(())
            })();
            let (s, v) = stop(&translated, r);
            out.push(("translated", s, v));
        }
        out
    };
    for cap in [6, 5] {
        let runs = runs(cap);
        let (_, first, _) = &runs[1];
        for (name, (result, cycles), value) in &runs {
            assert_eq!(result, &first.0, "cap {cap}: {name} against the plain loop");
            if *name != "reference" {
                assert_eq!(
                    *cycles, first.1,
                    "cap {cap}: {name} stops at the plain loop's cycle"
                );
            }
            if cap == 6 {
                assert_eq!(result, &Ok(()), "{name} at the cap");
                assert_eq!(*value, u64::MAX, "{name} at the cap");
            } else {
                let why = result.as_ref().expect_err("the third call is refused");
                assert!(
                    why.contains("OverBudget { rows: 6, max_rows: 5 }"),
                    "{name}: {why}"
                );
                assert_eq!(*value, 0, "{name}: the refused call wrote nothing");
            }
        }
    }
}

/// Three BLAKE2b calls on three copies of EIP-152's vector 5 (12 rounds,
/// f = 1), each block in its own place: the program and the blocks' address.
fn three_blake2_calls() -> (Elf, [u64; 3]) {
    let block = crate::tests::blake2_tests::vector_block(12, true);
    let extra: Vec<u8> = (0..3)
        .flat_map(|_| block.words())
        .flat_map(u64::to_le_bytes)
        .collect();
    let prologue: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
    let calls = 3;
    let extra_base = DATA_BASE + 8 * (prologue.len() + 2 * calls) as u64;
    assert!(extra_base.is_multiple_of(8));
    let blocks = std::array::from_fn(|n| extra_base + crate::blake2::BLOCK_BYTES * n as u64);
    let mut regs = prologue;
    let mut body = Vec::new();
    for (n, &at) in blocks.iter().enumerate() {
        let k = 31 + 2 * n as u64;
        body.push(ld_data(10, k));
        body.push(ld_data(17, k + 1));
        body.push(0x73);
        regs.extend([at, BLAKE2B_SYSCALL_NUMBER]);
    }
    (program(0x1000, &regs, &extra, &body), blocks)
}

/// ★ BLAKE2b calls on every engine loop alike: the reference, the fast
/// engine's plain loop, its word history and lean stream (the prover's run)
/// and, on Linux x86-64, the translated engine's state-only run (the
/// cluster's count pass). Three calls of 12 rounds run to the end under caps
/// of 3 calls and 36 rounds, each block's h the vector's answer; under 35
/// rounds or 2 calls the third is refused by name before it writes or runs,
/// every loop at the same cycle.
#[test]
fn the_blake2_budget_and_calls_run_on_every_loop_alike() {
    let (elf, blocks) = three_blake2_calls();
    let (want, _) = crate::tests::blake2_tests::eip152_cases()[1];
    let want = want.result();
    let old = crate::tests::blake2_tests::vector_block(12, true).h;
    type Stop = (Result<(), String>, u64);
    let h =
        |m: &dyn Fn(u64) -> u64, at: u64| -> Vec<u64> { (0..8).map(|i| m(at + 8 * i)).collect() };
    let runs = |caps: (u64, u64)| -> Vec<(&'static str, Stop, [Vec<u64>; 3])> {
        let fresh = || {
            let mut f = FastExecutor::new(&elf, vec![]).expect("the fast engine");
            f.set_blake2_caps(caps.0, caps.1);
            f
        };
        let stop = |f: &FastExecutor, r: Result<(), ExecutorError>| -> (Stop, [Vec<u64>; 3]) {
            let read = |a: u64| GuestMemory::load_doubleword(f.memory(), a).unwrap();
            (
                (r.map_err(|e| error(&e)), f.cycles()),
                blocks.map(|at| h(&read, at)),
            )
        };
        let mut out = Vec::new();
        let mut reference = Executor::new(&elf, vec![]).expect("the executor");
        reference.set_blake2_caps(caps.0, caps.1);
        let r = (|| {
            while reference.resume_with_limit(1 << 10)?.is_some() {}
            Ok(())
        })();
        let read = |a: u64| reference.memory().load_doubleword(a).unwrap();
        let values = blocks.map(|at| h(&read, at));
        out.push(("reference", (r.map_err(|e| error(&e)), 0), values));
        let mut plain = fresh();
        let r = (|| {
            while plain.resume_with_limit(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&plain, r);
        out.push(("plain", s, v));
        let mut words = fresh();
        words.enable_word_history().unwrap();
        let r = (|| {
            while words.resume_word_history(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&words, r);
        out.push(("word history", s, v));
        let mut lean = fresh();
        lean.enable_word_history().unwrap();
        lean.enable_lean_stream().unwrap();
        let r = (|| {
            while lean.resume_word_lean(1 << 10)?.is_some() {}
            Ok(())
        })();
        let (s, v) = stop(&lean, r);
        out.push(("lean", s, v));
        // The translated engine is Linux x86-64's alone.
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let mut translated = FastExecutor::new_translated_plain(&elf, vec![]).unwrap();
            translated.set_blake2_caps(caps.0, caps.1);
            let r = (|| {
                while translated.pc() != 0 {
                    translated.advance_state(1 << 10)?;
                }
                Ok(())
            })();
            let (s, v) = stop(&translated, r);
            out.push(("translated", s, v));
        }
        out
    };
    for caps in [(3, 36), (3, 35), (2, 100)] {
        let runs = runs(caps);
        let (_, first, _) = &runs[1];
        for (name, (result, cycles), values) in &runs {
            assert_eq!(result, &first.0, "{caps:?}: {name} against the plain loop");
            if *name != "reference" {
                assert_eq!(
                    *cycles, first.1,
                    "{caps:?}: {name} stops at the plain loop's cycle"
                );
            }
            assert_eq!(values[0], want, "{caps:?}: {name}: the first call's answer");
            assert_eq!(
                values[1], want,
                "{caps:?}: {name}: the second call's answer"
            );
            if caps == (3, 36) {
                assert_eq!(result, &Ok(()), "{name} at the caps");
                assert_eq!(values[2], want, "{name} at the caps");
            } else {
                let why = result.as_ref().expect_err("the third call is refused");
                assert!(
                    why.contains("OverBudget { calls: 3, rounds: 36"),
                    "{name}: {why}"
                );
                assert_eq!(values[2], old, "{name}: the refused call wrote nothing");
            }
        }
    }
}

/// An ecall operand: an address near an edge (aligned or not), a buffer in
/// the data segment, a length or a count, a selector, a flag word.
fn ecall_operand() -> impl Strategy<Value = u64> {
    let data_end = DATA_BASE + 8 * 64;
    prop_oneof![
        3 => value(),
        3 => (DATA_BASE..data_end + 512).prop_map(|a| a & !7),
        2 => DATA_BASE..data_end + 512,
        2 => 0u64..300,
        1 => 0u64..4,
        1 => Just(1u64),
        1 => (0..LAYOUTS.len(), 0u64..400).prop_map(|(l, d)| LAYOUTS[l].low_end - d),
        1 => (0..LAYOUTS.len(), 0u64..400).prop_map(|(l, d)| LAYOUTS[l].high_base.wrapping_sub(200) + d),
    ]
}

/// One access on any guest memory: a load's value, or `None` for a store;
/// an access past the end of the space is its error.
fn access(
    memory: &mut impl GuestMemory,
    store: bool,
    width: u8,
    at: u64,
    value: u64,
) -> Result<Option<u64>, String> {
    let e = |e: MemoryError| e.to_string();
    Ok(if store {
        match width {
            1 => memory.store_byte(at, value as u8),
            2 => memory.store_half(at, value as u16).map_err(e)?,
            4 => memory.store_word(at, value as u32).map_err(e)?,
            _ => memory.store_doubleword(at, value).map_err(e)?,
        }
        None
    } else {
        Some(match width {
            1 => memory.load_byte(at) as u64,
            2 => memory.load_half(at).map_err(e)? as u64,
            4 => memory.load_word(at).map_err(e)? as u64,
            _ => memory.load_doubleword(at).map_err(e)?,
        })
    })
}

proptest! {
    // The flat memory answers every access as the paged memory does, and
    // publishes the same bytes at every snapshot, while earlier snapshots
    // keep their moment: on and across both regions' edges, chunk and page
    // edges, and the top of the space; ranges too (as the DMA ecalls and
    // commits move them).
    #[test]
    fn flat_memory_reads_and_writes_as_the_paged_one(
        steps in prop::collection::vec(
            (0u8..6, prop::sample::select(vec![1u8, 2, 4, 8]), value(), any::<u64>(), 0usize..300),
            1..300,
        ),
    ) {
        let mut reference = Memory::default();
        let mut flat = FlatMemory::new(SMALL).unwrap();
        let mut kept = Vec::new();
        for (kind, width, at, value, len) in steps {
            match kind {
                0 | 1 => prop_assert_eq!(
                    access(&mut reference, kind == 1, width, at, value),
                    access(&mut flat, kind == 1, width, at, value),
                    "{} {} at {:#x}", kind, width, at
                ),
                2 => {
                    // A range that does not wrap.
                    let at = at.min(u64::MAX - len as u64);
                    let bytes: Vec<u8> = (0..len).map(|i| (value >> (i % 8 * 8)) as u8 ^ i as u8).collect();
                    GuestMemory::write_range(&mut reference, at, &bytes);
                    GuestMemory::write_range(&mut flat, at, &bytes);
                }
                3 => {
                    let at = at.min(u64::MAX - len as u64);
                    let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
                    GuestMemory::read_range(&reference, at, &mut a);
                    GuestMemory::read_range(&flat, at, &mut b);
                    prop_assert_eq!(a, b, "range at {:#x}", at);
                }
                _ => {
                    let (r, f) = (reference.snapshot(), flat.snapshot());
                    prop_assert_eq!(r.content_digest(), f.content_digest());
                    let digest = f.content_digest();
                    kept.push((f, digest));
                }
            }
        }
        for (snapshot, digest) in &kept {
            prop_assert_eq!(snapshot.content_digest(), *digest);
        }
        prop_assert_eq!(reference.snapshot().content_digest(), flat.snapshot().content_digest());
    }
}

// A program the decoder refuses is refused by both engines alike, before any
// cycle runs.
#[test]
fn an_undecodable_program_is_refused_alike() {
    let elf = program(0x1000, &[0; 31], &[], &[0xFFFF_FFFF]);
    let reference = Executor::new(&elf, vec![]).err().map(|e| error(&e));
    let fast = FastExecutor::new(&elf, vec![]).err().map(|e| error(&e));
    assert!(reference.is_some());
    assert_eq!(reference, fast);
}

// The engine knob: unset or empty is the reference, `fast` the fast engine,
// anything else refused.
#[test]
fn the_engine_knob_names_an_engine() {
    assert_eq!(EngineKind::from_value(None), Ok(EngineKind::Reference));
    assert_eq!(EngineKind::from_value(Some("")), Ok(EngineKind::Reference));
    assert_eq!(
        EngineKind::from_value(Some("reference")),
        Ok(EngineKind::Reference)
    );
    assert_eq!(EngineKind::from_value(Some(" fast ")), Ok(EngineKind::Fast));
    assert!(EngineKind::from_value(Some("tight")).is_err());
    for kind in [EngineKind::Reference, EngineKind::Fast] {
        assert_eq!(EngineKind::from_value(Some(kind.name())), Ok(kind));
    }
}

// Either engine through [`Engine`]: the same logs, state and memory.
#[test]
fn the_engine_wrapper_runs_either_engine_alike() {
    // A loop that stores 0..40 in an array and loads the last one back.
    let body = [
        i(0x13, 0, 0, 0, 5),   // addi t0, x0, 0
        i(0x13, 40, 0, 0, 6),  // addi t1, x0, 40
        s(0, 5, 3, 3),         // sd t0, 0(gp)
        i(0x13, 8, 3, 0, 3),   // addi gp, gp, 8
        i(0x13, 1, 5, 0, 5),   // addi t0, t0, 1
        b(-12, 6, 5, 4),       // blt t0, t1, -12
        i(0x03, -8, 3, 3, 10), // ld a0, -8(gp)
    ];
    let mut regs = vec![0u64; 31];
    regs[2] = 0x2_0000; // gp
    let elf = program(0x1000, &regs, &[], &body);
    let mut runs: Vec<_> = [EngineKind::Reference, EngineKind::Fast]
        .into_iter()
        .map(|kind| Engine::new(kind, &elf, vec![]).unwrap())
        .collect();
    loop {
        let windows: Vec<_> = runs
            .iter_mut()
            .map(|e| {
                e.resume_owned(17)
                    .unwrap()
                    .map(|l| l.iter().map(record).collect::<Vec<_>>())
            })
            .collect();
        assert_eq!(windows[0], windows[1]);
        assert_eq!(runs[0].pc(), runs[1].pc());
        assert_eq!(
            runs[0].registers().to_array(),
            runs[1].registers().to_array()
        );
        let digests: Vec<_> = runs
            .iter_mut()
            .map(|e| e.snapshot().content_digest())
            .collect();
        assert_eq!(digests[0], digests[1]);
        if windows[0].is_none() {
            break;
        }
    }
    assert_eq!(runs[0].registers().to_array()[10], 39);
    let outputs: Vec<_> = runs
        .into_iter()
        .map(|e| e.finish().unwrap().register_values)
        .collect();
    assert_eq!(outputs[0], outputs[1]);
}

/// A program long enough for a few windows: a store-and-load loop.
fn looping_program() -> Elf {
    let body = [
        i(0x13, 0, 0, 0, 5),   // addi t0, x0, 0
        i(0x13, 500, 0, 0, 6), // addi t1, x0, 500
        s(0, 5, 3, 3),         // sd t0, 0(gp)
        i(0x03, 0, 3, 3, 7),   // ld t2, 0(gp)
        i(0x13, 8, 3, 0, 3),   // addi gp, gp, 8
        i(0x13, 1, 5, 0, 5),   // addi t0, t0, 1
        b(-16, 6, 5, 4),       // blt t0, t1, -16
    ];
    let mut regs = vec![0u64; 31];
    regs[2] = 0x2_0000; // gp
    program(0x1000, &regs, &[], &body)
}

/// Runs `elf` on the fast engine in windows of `window`, handing every
/// sampled window to `shadow` with its logs passed through `tamper`.
fn shadowed_run(
    elf: &Elf,
    window: usize,
    shadow: &mut crate::vm::shadow::ShadowCheck,
    mut tamper: impl FnMut(usize, &mut Vec<Log>, &mut [u64; 32]),
) -> usize {
    let mut fast = FastExecutor::new(elf, vec![]).unwrap();
    let (mut n, mut cycles) = (0, 0u64);
    loop {
        let start = crate::vm::shadow::WindowStart {
            window: n,
            first_cycle: cycles,
            pc: fast.pc(),
            registers: fast.registers(),
            memory: fast.snapshot(),
            public_output: fast.memory().public_output_bytes().to_vec(),
        };
        let Some(mut logs) = fast.resume_owned(window).unwrap() else {
            break;
        };
        cycles += logs.len() as u64;
        if shadow.samples(n) {
            let mut regs = fast.registers().to_array();
            tamper(n, &mut logs, &mut regs);
            shadow.submit(
                start,
                &logs,
                fast.pc(),
                crate::vm::registers::Registers::from_array(&regs),
            );
        }
        n += 1;
    }
    n
}

// The shadow check finds an honest run equal, window after window.
#[test]
fn the_shadow_check_passes_an_honest_run() {
    use crate::vm::shadow::ShadowCheck;
    let elf = looping_program();
    let mut shadow = ShadowCheck::new(&elf, 2).unwrap();
    let windows = shadowed_run(&elf, 300, &mut shadow, |_, _, _| {});
    assert!(windows >= 8, "{windows} windows");
    let counts = shadow.finish().unwrap();
    assert!(counts.checked >= 1);
    assert_eq!(counts.checked + counts.skipped, windows.div_ceil(2));
}

// The shadow check catches one value changed in one log, and a register
// changed after the window, naming the cycle.
#[test]
fn the_shadow_check_catches_a_changed_log_or_register() {
    use crate::vm::shadow::ShadowCheck;
    let elf = looping_program();
    for field in 0..6 {
        let mut shadow = ShadowCheck::new(&elf, 1_000).unwrap();
        // Sample window 0 only: the tampered one.
        shadowed_run(&elf, 300, &mut shadow, |n, logs, regs| {
            if n != 0 {
                return;
            }
            match field {
                0 => logs[17].current_pc ^= 4,
                1 => logs[17].next_pc ^= 1,
                2 => logs[17].src1_val ^= 1 << 40,
                3 => logs[17].src2_val ^= 1,
                4 => logs[17].dst_val ^= 1,
                _ => regs[7] ^= 1,
            }
        });
        let failure = shadow
            .finish()
            .expect_err("the check passed a changed window");
        let cycle = if field < 5 { "cycle 17)" } else { "cycle 300)" };
        assert!(failure.contains(cycle), "field {field}: {failure}");
    }
}

// The shadow knob: unset, empty or 0 is off, a count is a period, anything
// else refused.
#[test]
fn the_shadow_knob_names_a_period() {
    use crate::vm::shadow::ShadowCheck;
    assert_eq!(ShadowCheck::every_from_value(None), Ok(None));
    assert_eq!(ShadowCheck::every_from_value(Some("")), Ok(None));
    assert_eq!(ShadowCheck::every_from_value(Some("0")), Ok(None));
    assert_eq!(ShadowCheck::every_from_value(Some("16")), Ok(Some(16)));
    assert!(ShadowCheck::every_from_value(Some("often")).is_err());
}

// A window's buffer given back is written into again two windows later
// (the next window's buffer is set aside when a window is handed out), on
// both engines, and the logs are those of a run that never recycles.
#[test]
fn a_recycled_buffer_takes_the_next_window() {
    let elf = looping_program();
    let window = 300;
    for kind in [EngineKind::Reference, EngineKind::Fast] {
        let mut plain = Engine::new(kind, &elf, vec![]).unwrap();
        let mut recycling = Engine::new(kind, &elf, vec![]).unwrap();
        let (mut windows, mut reused) = (0, 0);
        let mut given_back: std::collections::VecDeque<*const Log> = Default::default();
        loop {
            let want = plain.resume_owned(window).unwrap();
            let got = recycling.resume_owned(window).unwrap();
            let (Some(want), Some(got)) = (want, got) else {
                break;
            };
            windows += 1;
            assert_eq!(
                want.iter().map(record).collect::<Vec<_>>(),
                got.iter().map(record).collect::<Vec<_>>(),
                "{kind:?} window {windows}"
            );
            if given_back.len() == 2 && given_back.pop_front() == Some(got.as_ptr()) {
                reused += 1;
            }
            if got.len() == window {
                given_back.push_back(got.as_ptr());
                recycling.recycle(got);
            }
        }
        assert!(windows >= 8, "{kind:?}: {windows} windows");
        // Every window from the third on but the last (shorter, its buffer
        // new) is written into a buffer given back.
        assert!(
            reused >= windows - 3,
            "{kind:?}: {reused} of {windows} windows reused"
        );
    }
}

// A fresh buffer of the window's capacity given before each window (as the
// prover hands the executor buffers from its page-locked pool) is written
// into from the second window on, and the word history's logs and histories
// are byte for byte those of a run that is given nothing.
#[test]
fn a_fresh_buffer_given_before_each_window_holds_the_same_word_history() {
    use crate::vm::fast::log_window_capacity;
    let elf = looping_program();
    let window = 300;
    let cap = log_window_capacity(window);
    assert_eq!(cap, window);
    assert_eq!(log_window_capacity(1 << 30), 1 << 22, "capped");
    let mut plain = FastExecutor::new(&elf, vec![]).unwrap();
    let mut given = FastExecutor::new(&elf, vec![]).unwrap();
    plain.enable_word_history().unwrap();
    given.enable_word_history().unwrap();
    let (mut windows, mut taken) = (0, 0);
    let mut last_given: Option<*const Log> = None;
    loop {
        let buffer: Vec<Log> = Vec::with_capacity(cap);
        let at = buffer.as_ptr();
        given.recycle(buffer);
        let want = plain.resume_word_history(window).unwrap();
        let got = given.resume_word_history(window).unwrap();
        let (Some((want, want_h)), Some((got, got_h))) = (want, got) else {
            break;
        };
        windows += 1;
        assert_eq!(
            want.iter().map(record).collect::<Vec<_>>(),
            got.iter().map(record).collect::<Vec<_>>(),
            "window {windows}: the logs"
        );
        assert_eq!(
            format!("{want_h:?}"),
            format!("{got_h:?}"),
            "window {windows}: the history"
        );
        // The buffer given before window k is the one window k + 1 is written
        // into (window k's own was set aside when k - 1 was handed out).
        if last_given == Some(got.as_ptr()) {
            taken += 1;
        }
        last_given = Some(at);
    }
    assert!(windows >= 8, "{windows} windows");
    assert!(
        taken >= windows - 2,
        "{taken} of {windows} windows in a given buffer"
    );
}

// History mode writes a window's extras into a buffer given back (or
// prepared pre-faulted) when it holds exactly one window.
#[test]
fn a_prepared_extras_buffer_takes_a_window() {
    use crate::vm::history::HistExtra;
    use crate::vm::logs::{prefaulted, prefaulted_logs};
    let elf = looping_program();
    let window = 300;
    let mut fast = FastExecutor::new(&elf, vec![]).unwrap();
    fast.enable_history().unwrap();
    let (mut windows, mut reused) = (0, 0);
    loop {
        let extras = prefaulted(window, HistExtra::default());
        let at = extras.as_ptr();
        assert_eq!((extras.len(), extras.capacity()), (0, window));
        fast.recycle_extras(extras);
        fast.recycle(prefaulted_logs(window));
        let Some((_, history)) = fast.resume_history(window).unwrap() else {
            break;
        };
        windows += 1;
        reused += usize::from(history.extras.as_ptr() == at);
    }
    assert!(windows >= 8);
    assert_eq!(reused, windows);
}

// History mode's u32 timestamps refuse, never wrap: a run reaching the cycle
// whose accesses would pass 2^32 stops with an error (whatever the prover's
// clock override says: the executor refuses before any record is written).
#[test]
fn history_mode_refuses_past_its_clock() {
    use crate::vm::history::HISTORY_MAX_CYCLES;
    let elf = looping_program();
    let mut fast = FastExecutor::new(&elf, vec![]).unwrap();
    fast.enable_history().unwrap();
    fast.set_cycles(HISTORY_MAX_CYCLES - 2);
    let refused = fast
        .resume_history(10)
        .map(|w| w.map(|(logs, _)| logs.len()));
    assert!(
        matches!(&refused, Err(ExecutorError::History(m)) if m.contains("past the")),
        "{refused:?}"
    );
    // Below the limit, the same run goes on.
    let mut fast = FastExecutor::new(&elf, vec![]).unwrap();
    fast.enable_history().unwrap();
    fast.set_cycles(HISTORY_MAX_CYCLES - 20);
    assert_eq!(
        fast.resume_history(10).unwrap().map(|(logs, _)| logs.len()),
        Some(10)
    );
}

// History mode's last cycle is `HISTORY_MAX_CYCLES` (counted from 0), so a run
// holds `2^30 − 1` cycles: that cycle runs, its accesses' timestamps (up to two
// past its own) fit a `u32`, and the next cycle, whose own timestamp would not,
// is refused.
#[test]
fn history_mode_runs_its_last_cycle_and_refuses_the_next() {
    use crate::vm::history::{HISTORY_MAX_CYCLES, cycle_timestamp};
    assert_eq!(HISTORY_MAX_CYCLES + 1, (1 << 30) - 1);
    assert!(cycle_timestamp(HISTORY_MAX_CYCLES) + 2 <= u64::from(u32::MAX));
    assert!(cycle_timestamp(HISTORY_MAX_CYCLES + 1) > u64::from(u32::MAX));
    let elf = looping_program();
    let mut fast = FastExecutor::new(&elf, vec![]).unwrap();
    fast.enable_history().unwrap();
    fast.set_cycles(HISTORY_MAX_CYCLES);
    let last = fast.resume_history(1).unwrap();
    let (logs, history) = last.expect("the last cycle runs");
    assert_eq!((logs.len(), history.extras.len()), (1, 1));
    assert_eq!(history.first, HISTORY_MAX_CYCLES);
    let next = fast
        .resume_history(1)
        .map(|w| w.map(|(logs, _)| logs.len()));
    assert!(
        matches!(&next, Err(ExecutorError::History(m)) if m.contains("past the")),
        "{next:?}"
    );
}

// The shadow's range stamps and reads are the byte-by-byte ones: ranges on
// and across page edges, the flat regions' edges, the paged store between
// them and the top of the space (wrapping); every page a stamp reaches is
// listed among the stamped pages, and no other.
#[test]
fn the_shadows_ranges_are_its_bytes() {
    use crate::vm::history::TsShadow;
    use crate::vm::memory::PAGE_SIZE;
    use std::collections::{BTreeMap, BTreeSet};
    let page = PAGE_SIZE as u64;
    for layout in LAYOUTS {
        let mut shadow = TsShadow::new(layout).unwrap();
        let mut model: BTreeMap<u64, u32> = BTreeMap::new();
        let starts = [
            0,
            page - 3,
            3 * page - 1,
            layout.low_end - 5,
            layout.low_end - 1,
            layout.high_base - 2,
            layout.high_base,
            layout.high_base + page - 4,
            u64::MAX - 6,
            u64::MAX,
        ];
        let mut ts = 10u32;
        for &start in &starts {
            for len in [1u64, 2, 7, 8, 200] {
                // A read first: the bytes before the stamp, as the model has them.
                let mut got = Vec::new();
                shadow.extend_into(start, len, &mut got);
                let want: Vec<u32> = (0..len)
                    .map(|k| model.get(&start.wrapping_add(k)).copied().unwrap_or(0))
                    .collect();
                assert_eq!(got, want, "{layout:?}: read {start:#x}+{len}");
                shadow.fill(start, len, ts);
                for k in 0..len {
                    model.insert(start.wrapping_add(k), ts);
                }
                ts += 4;
            }
        }
        for (&address, &want) in &model {
            assert_eq!(shadow.get(address), want, "{layout:?}: {address:#x}");
            for k in [1u64, 2, 9] {
                let near = address.wrapping_add(k);
                assert_eq!(
                    shadow.get(near),
                    model.get(&near).copied().unwrap_or(0),
                    "{layout:?}: {near:#x}"
                );
            }
        }
        let listed: BTreeSet<u64> = shadow.pages().into_iter().map(|(base, _)| base).collect();
        let reached: BTreeSet<u64> = model.keys().map(|a| a & !(page - 1)).collect();
        assert_eq!(listed, reached, "{layout:?}: the stamped pages");
    }
}

// The word shadow's stamps and reads are word by word: ranges on and across
// word and page edges, the flat regions' edges, the paged store between them
// and the top of the space (wrapping); a range stamps every word holding one
// of its bytes, and the stamped pages are those it reached.
#[test]
fn the_word_shadows_ranges_are_its_words() {
    use crate::vm::history::{WORD_BYTES, WordShadow, covering_words};
    use crate::vm::memory::PAGE_SIZE;
    use std::collections::{BTreeMap, BTreeSet};
    let page = PAGE_SIZE as u64;
    assert_eq!(covering_words(5, 0), (0, 0));
    assert_eq!(covering_words(5, 3), (0, 1));
    assert_eq!(covering_words(5, 4), (0, 2));
    assert_eq!(covering_words(u64::MAX - 1, 4), (u64::MAX - 7, 2));
    for layout in LAYOUTS {
        let mut shadow = WordShadow::new(layout).unwrap();
        let mut model: BTreeMap<u64, u32> = BTreeMap::new();
        let starts = [
            0,
            5,
            page - 3,
            3 * page - 1,
            layout.low_end - 5,
            layout.low_end - 1,
            layout.high_base - 2,
            layout.high_base,
            layout.high_base + page - 4,
            u64::MAX - 6,
            u64::MAX,
        ];
        let mut ts = 10u32;
        for &start in &starts {
            for len in [1u64, 2, 7, 8, 9, 200] {
                let (first, count) = covering_words(start, len);
                for k in 0..count {
                    let word = first.wrapping_add(k * WORD_BYTES);
                    // Every byte of a word reads the word's stamp.
                    for byte in [word, word + 3, word + 7] {
                        assert_eq!(
                            shadow.get(byte),
                            model.get(&word).copied().unwrap_or(0),
                            "{layout:?}: read {byte:#x} before {start:#x}+{len}"
                        );
                    }
                }
                shadow.fill(start, len, ts);
                for k in 0..count {
                    model.insert(first.wrapping_add(k * WORD_BYTES), ts);
                }
                ts += 4;
            }
        }
        for (&word, &want) in &model {
            assert_eq!(shadow.get(word), want, "{layout:?}: {word:#x}");
            let next = word.wrapping_add(WORD_BYTES);
            assert_eq!(
                shadow.get(next),
                model.get(&next).copied().unwrap_or(0),
                "{layout:?}: {next:#x}"
            );
        }
        let listed: BTreeSet<u64> = shadow.pages().into_iter().map(|(base, _)| base).collect();
        let reached: BTreeSet<u64> = model.keys().map(|a| a & !(page - 1)).collect();
        assert_eq!(listed, reached, "{layout:?}: the stamped pages");
        for (base, cells) in shadow.pages() {
            for (k, &ts) in cells.iter().enumerate() {
                let word = base + k as u64 * WORD_BYTES;
                assert_eq!(ts, model.get(&word).copied().unwrap_or(0), "{word:#x}");
            }
        }
    }
}

/// The largest byte stamp of the word holding `address` in `bytes`: the
/// word's stamp, as a run's words were last touched.
fn word_of_bytes_stamp(bytes: &crate::vm::history::TsShadow, address: u64) -> u32 {
    let word = address & !(crate::vm::history::WORD_BYTES - 1);
    (0..crate::vm::history::WORD_BYTES)
        .map(|k| bytes.get(word + k))
        .max()
        .expect("eight bytes")
}

/// Runs `program` with the byte history and with the word history, a cycle
/// at a time (at most `cycles`), and checks that the word history is the
/// byte history read by word: each cycle's logs, register stamps and ECALL
/// register cells are the byte history's; each byte of every word the word
/// history records holds, before the cycle, the memory's value and its word's
/// largest byte stamp; and at the end every word's stamp is its bytes'
/// largest, in every page either history stamped.
pub(crate) fn same_words(
    program: &Elf,
    input: Vec<u8>,
    layout: FlatLayout,
    cycles: usize,
) -> Result<usize, TestCaseError> {
    use crate::vm::history::WORD_BYTES;
    let (Ok(mut bytes), Ok(mut words)) = (
        FastExecutor::with_layout(program, input.clone(), layout),
        FastExecutor::with_layout(program, input, layout),
    ) else {
        return Ok(0);
    };
    bytes.enable_history().unwrap();
    words.enable_word_history().unwrap();
    prop_assert!(words.enable_history().is_err(), "one history a run");
    let mut ran = 0;
    while ran < cycles {
        let got = words.resume_word_history(1);
        // Before the byte engine runs the cycle: its memory and stamps are
        // the state the word history read.
        if let Ok(Some((_, w))) = &got {
            prop_assert!(w.words && w.accesses.is_empty() && w.ranges.is_empty());
            let stamps = bytes.byte_stamps().expect("the byte history");
            let mut failed = None;
            w.cycle_cells(0, |address, value, ts| {
                let memory = GuestMemory::load_byte(bytes.memory(), address);
                let want = word_of_bytes_stamp(stamps, address);
                if failed.is_none() && (value != memory || ts != want) {
                    failed = Some(format!(
                        "{address:#x}: ({value}, {ts}), the bytes say ({memory}, {want})"
                    ));
                }
            });
            if let Some(why) = failed {
                return Err(TestCaseError::fail(format!("cycle {ran}: {why}")));
            }
        }
        let want = bytes.resume_history(1);
        match (got, want) {
            (Ok(Some((wl, w))), Ok(Some((bl, b)))) => {
                prop_assert_eq!(
                    wl.iter().map(record).collect::<Vec<_>>(),
                    bl.iter().map(record).collect::<Vec<_>>()
                );
                let (we, be) = (w.extras[0], b.extras[0]);
                prop_assert_eq!(we.regs_ts, be.regs_ts, "cycle {}", ran);
                prop_assert_eq!(we.side == NO_ACCESS, be.side == NO_ACCESS, "cycle {}", ran);
                prop_assert_eq!(w.cycle_registers(0), b.cycle_registers(0));
                // After it, each word it recorded carries its bytes' largest
                // stamp.
                let (bs, ws) = (bytes.byte_stamps().unwrap(), words.word_stamps().unwrap());
                let mut bad = None;
                w.cycle_cells(0, |address, _, _| {
                    let want = word_of_bytes_stamp(bs, address);
                    if bad.is_none() && ws.get(address) != want {
                        bad = Some(address);
                    }
                });
                prop_assert_eq!(bad, None, "cycle {}", ran);
            }
            (Ok(None), Ok(None)) => break,
            (Err(w), Err(b)) => {
                prop_assert_eq!(error(&w), error(&b));
                break;
            }
            (w, b) => {
                return Err(TestCaseError::fail(format!(
                    "cycle {ran}: word history {:?}, byte history {:?}",
                    w.map(|o| o.is_some()).map_err(|e| error(&e)),
                    b.map(|o| o.is_some()).map_err(|e| error(&e)),
                )));
            }
        }
        ran += 1;
    }
    let (bs, ws) = (bytes.byte_stamps().unwrap(), words.word_stamps().unwrap());
    let mut pages: Vec<u64> = ws.pages().into_iter().map(|(b, _)| b).collect();
    pages.extend(bs.pages().into_iter().map(|(b, _)| b));
    pages.sort_unstable();
    pages.dedup();
    for base in pages {
        for k in 0..(crate::vm::memory::PAGE_SIZE as u64 / WORD_BYTES) {
            let word = base + k * WORD_BYTES;
            prop_assert_eq!(ws.get(word), word_of_bytes_stamp(bs, word), "{:#x}", word);
        }
    }
    Ok(ran)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(160))]

    // The word history on random programs: loads and stores of every width,
    // aligned or not, on and across the flat regions' edges.
    #[test]
    fn the_word_history_is_the_byte_history_by_word(
        regs in prop::collection::vec(value(), 31),
        a7 in prop::sample::select(RANDOM_ECALLS.to_vec()),
        extra in prop::collection::vec(any::<u8>(), 0..256),
        body in prop::collection::vec(word(), 1..80).prop_map(|w| w.concat()),
        code in prop::sample::select(vec![0x1000u64, 0x4_0000, (1 << 20) - 0x100, 0xFF00_0000]),
    ) {
        let mut regs = regs;
        regs[16] = a7 as i64 as u64;
        for layout in LAYOUTS {
            let elf = program(code, &regs, &extra, &body);
            same_words(&elf, vec![], layout, 2_000)?;
        }
    }

    // The word history over every ecall's memory, with operands where they
    // are accepted and where they are refused (`ecalls_run_alike`'s).
    #[test]
    fn the_word_history_holds_every_ecalls_words(
        calls in prop::collection::vec(
            (
                prop::sample::select(SYSCALLS.to_vec()),
                prop::collection::vec(ecall_operand(), 4),
            ),
            1..5,
        ),
        extra in prop::collection::vec(any::<u8>(), 0..512),
        input in prop::collection::vec(any::<u8>(), 0..64),
    ) {
        let mut regs = Vec::new();
        let mut body = Vec::new();
        for (number, operands) in &calls {
            let mut operands = operands.clone();
            if [1, 2, KECCAK256_SYSCALL_NUMBER].contains(number) {
                operands[1] %= 4097;
            }
            let k = 31 + regs.len() as u64;
            for (j, rd) in [10u32, 11, 12, 13].into_iter().enumerate() {
                body.push(ld_data(rd, k + j as u64));
            }
            body.push(ld_data(17, k + 4));
            body.push(0x73);
            regs.extend_from_slice(&operands);
            regs.push(*number);
        }
        let mut all: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
        all.extend(regs);
        for layout in LAYOUTS {
            let elf = program(0x1000, &all, &extra, &body);
            same_words(&elf, input.clone(), layout, 1_000)?;
        }
    }
}

// --- The lean stream and its replay ------------------------------------------

/// Runs `program` under the word history and under the lean stream, window by
/// window (sizes cycling through `windows`, at most `cycles` in all), and
/// checks every lean window: its history is the word history's less its
/// per-cycle records, each ECALL placed at its cycle after the loads and
/// stores before it; the replay of it from its starting cells, a few cycles
/// at a time (`step`), writes the word history's logs, takes every record and
/// ends at the engine's pc and registers. A run the lean stream refuses for an
/// instruction fetched from memory must fetch one there. Returns the cycles
/// replayed and the ECALL logs among them.
pub(crate) fn same_lean(
    program: &Elf,
    input: Vec<u8>,
    layout: FlatLayout,
    windows: &[usize],
    cycles: usize,
    step: usize,
) -> Result<(usize, usize), TestCaseError> {
    use crate::vm::execution::InstructionCache;
    use crate::vm::fast::Replay;
    use crate::vm::history::ECALL;
    let (Ok(mut full), Ok(mut lean)) = (
        FastExecutor::with_layout(program, input.clone(), layout),
        FastExecutor::with_layout(program, input, layout),
    ) else {
        return Ok((0, 0));
    };
    full.enable_word_history().unwrap();
    prop_assert!(lean.enable_lean_stream().is_err(), "needs the word history");
    lean.enable_word_history().unwrap();
    lean.enable_lean_stream().unwrap();
    let replay = Replay::new(program).expect("the replay");
    // The replay's op table is the engine's, decoded the same way.
    prop_assert!(
        replay.same_table(&lean),
        "the replay's op table is not the engine's"
    );
    let decoded = InstructionCache::new(&program.data).expect("the program decodes");
    let (mut done, mut ecalls) = (0usize, 0usize);
    for (n, &window) in windows.iter().cycle().enumerate() {
        if done >= cycles {
            break;
        }
        let want = full.resume_word_history(window);
        let got = lean.resume_word_lean(window);
        let (logs, h, cycles_run, l) = match (want, got) {
            (Ok(Some((logs, h))), Ok(Some((cycles_run, l)))) => (logs, h, cycles_run, l),
            (Ok(None), Ok(None)) => break,
            (Err(w), Err(g)) if error(&w) == error(&g) => break,
            (want, Err(g)) if error(&g).contains("outside the program's decoded segments") => {
                // The full engine fetched (or failed to fetch) an instruction
                // the program does not decode, in this window.
                if let Ok(Some((logs, _))) = &want {
                    prop_assert!(
                        logs.iter().any(|log| decoded.get(log.current_pc).is_none()),
                        "window {}: refused, but every pc decodes",
                        n
                    );
                }
                break;
            }
            (w, g) => {
                return Err(TestCaseError::fail(format!(
                    "window {n}: word history {:?}, lean stream {:?}",
                    w.map(|o| o.map(|(l, _)| l.len())).map_err(|e| error(&e)),
                    g.map(|o| o.map(|(c, _)| c)).map_err(|e| error(&e)),
                )));
            }
        };
        // The history: the word history's, less its extras.
        prop_assert!(l.lean && l.words && l.extras.is_empty());
        prop_assert_eq!(cycles_run, logs.len());
        prop_assert_eq!(l.cycles, logs.len());
        prop_assert_eq!(l.cycle_count(), h.cycle_count());
        prop_assert_eq!(l.first, h.first);
        prop_assert_eq!(&l.registers, &h.registers);
        prop_assert_eq!(&l.word_accesses, &h.word_accesses);
        prop_assert_eq!(&l.next_words, &h.next_words);
        prop_assert_eq!(&l.groups, &h.groups);
        prop_assert_eq!(&l.word_ranges, &h.word_ranges);
        prop_assert_eq!(&l.word_values, &h.word_values);
        prop_assert_eq!(&l.word_ts, &h.word_ts);
        prop_assert_eq!(&l.reg_groups, &h.reg_groups);
        prop_assert_eq!(&l.reg_cells, &h.reg_cells);
        let (mut at, mut before) = (Vec::new(), Vec::new());
        let mut accesses = 0u32;
        for (i, extra) in h.extras.iter().enumerate() {
            if extra.side == NO_ACCESS {
                continue;
            }
            if extra.side & ECALL != 0 {
                at.push(i as u32);
                before.push(accesses);
            } else {
                accesses += 1;
            }
        }
        prop_assert_eq!(&l.ecall_at, &at);
        prop_assert_eq!(&l.accesses_before, &before);
        prop_assert_eq!(l.first_touches(), h.first_touches());
        // The replay: the engine's logs, every record taken.
        let mut cursor = Replay::start(&l).expect("a lean window");
        let mut out = Vec::new();
        while cursor.cycle < l.cycles {
            let k = step.min(l.cycles - cursor.cycle);
            replay
                .run(&l, &mut cursor, k, &mut out)
                .map_err(|e| TestCaseError::fail(format!("window {n}: {e}")))?;
        }
        prop_assert!(Replay::finish(&l, &cursor).is_ok());
        prop_assert_eq!(
            out.iter().map(record).collect::<Vec<_>>(),
            logs.iter().map(record).collect::<Vec<_>>(),
            "window {}",
            n
        );
        prop_assert_eq!(cursor.pc, full.pc());
        prop_assert_eq!(cursor.regs, full.registers().to_array());
        prop_assert_eq!(lean.pc(), full.pc());
        prop_assert_eq!(lean.registers().to_array(), full.registers().to_array());
        ecalls += at.len();
        done += logs.len();
    }
    Ok((done, ecalls))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    // The lean stream on random programs: every op, loads and stores of every
    // width on and across words and the flat regions' edges, jumps to
    // undecoded addresses, windows of 1 to 63 cycles replayed a few cycles
    // at a time.
    #[test]
    fn a_lean_window_replays_to_the_engines_logs(
        regs in prop::collection::vec(value(), 31),
        a7 in prop::sample::select(RANDOM_ECALLS.to_vec()),
        extra in prop::collection::vec(any::<u8>(), 0..256),
        body in prop::collection::vec(word(), 1..80).prop_map(|w| w.concat()),
        code in prop::sample::select(vec![0x1000u64, 0x4_0000, (1 << 20) - 0x100, 0xFF00_0000]),
        windows in prop::collection::vec(1usize..64, 1..4),
        step in 1usize..9,
    ) {
        let mut regs = regs;
        regs[16] = a7 as i64 as u64;
        for layout in LAYOUTS {
            let elf = program(code, &regs, &extra, &body);
            same_lean(&elf, vec![], layout, &windows, 2_000, step)?;
        }
    }

    // The lean stream over every ecall, operands where they are accepted and
    // where they are refused (`ecalls_run_alike`'s): each ECALL's log made
    // from the registers is the one its arm writes.
    #[test]
    fn a_lean_windows_ecalls_replay_to_their_logs(
        calls in prop::collection::vec(
            (
                prop::sample::select(SYSCALLS.to_vec()),
                prop::collection::vec(ecall_operand(), 4),
            ),
            1..5,
        ),
        extra in prop::collection::vec(any::<u8>(), 0..512),
        input in prop::collection::vec(any::<u8>(), 0..64),
        windows in prop::collection::vec(1usize..12, 1..3),
    ) {
        let mut regs = Vec::new();
        let mut body = Vec::new();
        for (number, operands) in &calls {
            let mut operands = operands.clone();
            if [1, 2, KECCAK256_SYSCALL_NUMBER].contains(number) {
                operands[1] %= 4097;
            }
            let k = 31 + regs.len() as u64;
            for (j, rd) in [10u32, 11, 12, 13].into_iter().enumerate() {
                body.push(ld_data(rd, k + j as u64));
            }
            body.push(ld_data(17, k + 4));
            body.push(0x73);
            regs.extend_from_slice(&operands);
            regs.push(*number);
        }
        let mut all: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
        all.extend(regs);
        for layout in LAYOUTS {
            let elf = program(0x1000, &all, &extra, &body);
            same_lean(&elf, input.clone(), layout, &windows, 1_000, 2)?;
        }
    }
}

/// A program making every ECALL the executor accepts once, each with
/// operands it accepts, then a halt: (number, x10, x11, x12, x13) a call.
fn every_ecall_program() -> Elf {
    let calls: [(u64, [u64; 4]); 9] = [
        (64, [1, 0x2000, 24, 0]),
        (KECCAK256_SYSCALL_NUMBER, [0x2003, 150, 0x4000, 0]),
        (DMA_MEMCPY_SYSCALL_NUMBER, [0x7005, 0x2001, 77, 0]),
        (DMA_MEMSET_SYSCALL_NUMBER, [0x7108, 0x7100, 40, 0]),
        (ECREC_SYSCALL_NUMBER, [0x9000, 0x9100, 0x9200, 1]),
        (BSWAP64_SYSCALL_NUMBER, [0x0123_4567_89ab_cdef, 0, 0, 0]),
        // A zero block: 0 rounds, f = 0.
        (BLAKE2B_SYSCALL_NUMBER, [0xa000, 0, 0, 0]),
        (1, [0x2000, 0, 0, 0]),
        (64, [1, 0x7005, 9, 0]),
    ];
    let mut regs: Vec<u64> = (1..32).map(|r| if r == 1 { 1 } else { r }).collect();
    let mut body = Vec::new();
    for (number, operands) in calls {
        let k = regs.len() as u64;
        for (j, rd) in [10u32, 11, 12, 13].into_iter().enumerate() {
            body.push(ld_data(rd, k + j as u64));
        }
        body.push(ld_data(17, k + 4));
        body.push(0x73);
        // A load of x10 after each call: a commit's count must be in it.
        body.push(r(0x33, 0, 10, 10, 0, 5)); // add x5, x10, x10
        regs.extend_from_slice(&operands);
        regs.push(number);
    }
    program(0x1000, &regs, &[0x41; 64], &body)
}

// Every ECALL the executor accepts, each once with accepted operands: the
// run succeeds and every one of them is replayed to its arm's log, at windows
// of 1, 2, 3 and 7 cycles.
#[test]
fn every_accepted_ecall_replays_to_its_log() {
    let elf = every_ecall_program();
    for windows in [[1usize], [2], [3], [7]] {
        let (cycles, ecalls) = same_lean(&elf, vec![], FlatLayout::GUEST, &windows, 10_000, 3)
            .unwrap_or_else(|e| panic!("windows {windows:?}: {e}"));
        // The prologue, five loads, the call and the add a call, the halt.
        assert_eq!(ecalls, 10, "windows {windows:?}: every call and the halt");
        assert_eq!(cycles, 31 + 9 * 7 + 2, "windows {windows:?}");
    }
}

// The replay decodes its own op table from the program; it is the engine's
// (ops, base and register uses), and a table that differs is told apart.
#[test]
fn the_replays_op_table_is_the_engines() {
    use crate::vm::fast::Replay;
    for elf in [every_ecall_program(), looping_program()] {
        let mut engine = FastExecutor::new(&elf, vec![]).unwrap();
        engine.enable_word_history().unwrap();
        let replay = Replay::new(&elf).unwrap();
        assert!(replay.same_table(&engine));
        // Without the history the engine has no register uses: told apart.
        let plain = FastExecutor::new(&elf, vec![]).unwrap();
        assert!(!replay.same_table(&plain));
    }
}

/// The lean windows of `program` at `window` cycles, to the end.
fn lean_windows(program: &Elf, window: usize) -> Vec<crate::vm::history::WindowHistory> {
    let mut lean = FastExecutor::new(program, vec![]).unwrap();
    lean.enable_word_history().unwrap();
    lean.enable_lean_stream().unwrap();
    let mut out = Vec::new();
    while let Some((_, h)) = lean.resume_word_lean(window).unwrap() {
        out.push(h);
    }
    out
}

/// The replay of a whole lean window: its logs, or the refusal.
fn replay_window(
    program: &Elf,
    history: &crate::vm::history::WindowHistory,
) -> Result<Vec<Log>, String> {
    use crate::vm::fast::Replay;
    let replay = Replay::new(program).map_err(|e| error(&e))?;
    let mut at = Replay::start(history).map_err(|e| error(&e))?;
    let mut out = Vec::new();
    replay
        .run(history, &mut at, history.cycles, &mut out)
        .map_err(|e| error(&e))?;
    Replay::finish(history, &at).map_err(|e| error(&e))?;
    Ok(out)
}

// The replay refuses a window whose records are not the ones its cycles
// make: an access record naming another address, one record too few, an
// ECALL placed at another cycle or after another count of accesses, a
// record or an ECALL left over; and a window that is not a lean one. A
// changed word changes the loaded value it re-runs (the walker's end check
// and the memory argument see it).
#[test]
fn a_replay_refuses_records_out_of_step() {
    let elf = every_ecall_program();
    let windows = lean_windows(&elf, 1 << 10);
    assert_eq!(windows.len(), 1);
    let h = &windows[0];
    assert!(h.word_accesses.len() > 10 && h.groups.len() == 10);
    replay_window(&elf, h).expect("the honest window replays");
    let refused = |what: &str, h: &crate::vm::history::WindowHistory| {
        let got = replay_window(&elf, h);
        assert!(got.is_err(), "{what}: replayed {:?}", got.map(|l| l.len()));
    };
    let mut moved = h.clone();
    moved.word_accesses[3].addr ^= 8;
    refused("an access at another address", &moved);
    let mut fewer = h.clone();
    fewer.word_accesses.pop();
    refused("one access record too few", &fewer);
    let mut more = h.clone();
    more.word_accesses.push(more.word_accesses[0]);
    refused("an access record left over", &more);
    let mut later = h.clone();
    later.ecall_at[2] += 1;
    refused("an ECALL at another cycle", &later);
    let mut counted = h.clone();
    counted.accesses_before[2] -= 1;
    refused("an ECALL after another count of accesses", &counted);
    let mut extra_call = h.clone();
    extra_call.groups.push(extra_call.groups[0]);
    refused("an ECALL left over", &extra_call);
    let mut full = h.clone();
    full.lean = false;
    refused("a window that is not lean", &full);
    // A changed word on a live load (record 3 is the prologue's `ld x4`, and
    // no later cycle writes x4): the replay re-runs the load from it, so its
    // log and the register it fills differ; the replay alone cannot tell. The walker refuses it only when the bent
    // value reaches the window's end registers or a later address; otherwise
    // the proof's memory argument rejects it (the old word is not the one
    // stored): completeness only, never a wrong proof accepted.
    let honest = replay_window(&elf, h).unwrap();
    let mut changed = h.clone();
    changed.word_accesses[3].word ^= 0xFF;
    let bent = replay_window(&elf, &changed).expect("a changed word replays");
    assert_ne!(
        bent.iter().map(record).collect::<Vec<_>>(),
        honest.iter().map(record).collect::<Vec<_>>()
    );
}

// The lean stream refuses an instruction the engine would fetch from memory
// (a jump into the data segment): the replay has no memory to fetch it from
// and the prover's DECODE table, the program's decoded segments, holds none.
// The word history runs it.
#[test]
fn the_lean_stream_refuses_an_instruction_fetched_from_memory() {
    // x5 = DATA_BASE + 8 * 31 (the word after the registers); jalr there; the
    // data holds `addi x6, x0, 7` then a halt.
    let addi = i(0x13, 7, 0, 0, 6);
    let a7 = i(0x13, 93, 0, 0, 17);
    let target = DATA_BASE + 8 * 31;
    let mut regs = vec![0u64; 31];
    regs[4] = target;
    let extra: Vec<u8> = [addi, a7, 0x73]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let body = [i(0x67, 0, 5, 0, 0)]; // jalr x0, 0(x5)
    let elf = program(0x1000, &regs, &extra, &body);
    let mut full = FastExecutor::new(&elf, vec![]).unwrap();
    full.enable_word_history().unwrap();
    let mut ran = 0;
    while let Some((logs, _)) = full.resume_word_history(16).unwrap() {
        ran += logs.len();
    }
    assert_eq!(full.registers().to_array()[6], 7, "the fetched addi ran");
    assert!(ran > 31);
    let mut lean = FastExecutor::new(&elf, vec![]).unwrap();
    lean.enable_word_history().unwrap();
    lean.enable_lean_stream().unwrap();
    let refused = loop {
        match lean.resume_word_lean(16) {
            Ok(Some(_)) => continue,
            other => break other.map(|o| o.map(|(c, _)| c)),
        }
    };
    assert!(
        matches!(&refused, Err(ExecutorError::History(m)) if m.contains("outside the program's decoded segments")),
        "{refused:?}"
    );
}

// The lean stream turns on once, over the word history, before the first
// cycle; a window under the plain word history is no lean one.
#[test]
fn the_lean_stream_turns_on_over_the_word_history_before_the_first_cycle() {
    let elf = looping_program();
    let mut fast = FastExecutor::new(&elf, vec![]).unwrap();
    assert!(fast.enable_lean_stream().is_err(), "no word history");
    assert!(fast.resume_word_lean(4).is_err(), "not on");
    fast.enable_word_history().unwrap();
    assert!(fast.resume_word_lean(4).is_err(), "not on");
    let (_, h) = fast.resume_word_history(4).unwrap().unwrap();
    assert!(!h.lean && h.extras.len() == 4);
    assert!(fast.enable_lean_stream().is_err(), "after the first cycle");
    let mut engine = Engine::new(EngineKind::Reference, &elf, vec![]).unwrap();
    assert!(engine.enable_lean_stream().is_err());
    assert!(engine.resume_word_lean(4).is_err());
}

// --- the checkpoint pass ------------------------------------------------------------

/// A program for the checkpoint pass: `rounds` rounds of a loop over every
/// load and store width, aligned, across a word, across a 4 KiB chunk and
/// across a 64 KiB page, with reads of the private input, a JALR and an
/// inner loop whose branch is taken in native code (the register stamps
/// written before it leaves the block); then a commit, a copy, Keccak-256,
/// SHA-256 and ECREC call, and the halt.
fn pass_program(rounds: u64) -> Elf {
    let mut regs: Vec<u64> = (1..32).collect();
    regs[4] = crate::vm::memory::PRIVATE_INPUT_START_INDEX; // x5
    regs[5] = 0x2000; // x6: a buffer, 24 bytes on a round
    regs[6] = 0x3000; // x7: a chunk's edge
    regs[7] = 0; // x8: the round
    regs[8] = rounds; // x9
    regs[25] = 0x1_0000; // x26: a page's edge
    let mut body = vec![
        i(0x03, 0, 5, 3, 10),      // ld x10, 0(x5): the input's length and first bytes
        i(0x03, 4, 5, 2, 11),      // lw x11, 4(x5)
        i(0x03, 9, 5, 4, 12),      // lbu x12, 9(x5)
        s(0, 10, 6, 0),            // sb x10, 0(x6)
        s(2, 11, 6, 1),            // sh x11, 2(x6)
        s(4, 12, 6, 2),            // sw x12, 4(x6)
        s(8, 10, 6, 3),            // sd x10, 8(x6)
        s(13, 11, 6, 3),           // sd x11, 13(x6): across a word
        i(0x03, 7, 6, 1, 13),      // lh x13, 7(x6): across a word
        i(0x03, 6, 6, 2, 14),      // lw x14, 6(x6): across a word
        i(0x03, 1, 6, 0, 15),      // lb x15, 1(x6)
        i(0x03, 3, 6, 5, 16),      // lhu x16, 3(x6)
        i(0x03, 12, 6, 6, 18),     // lwu x18, 12(x6)
        i(0x03, 9, 6, 3, 19),      // ld x19, 9(x6): across a word
        s(-2, 13, 7, 2),           // sw x13, -2(x7): across a chunk
        i(0x03, -2, 7, 2, 20),     // lw x20, -2(x7)
        s(-4, 19, 7, 3),           // sd x19, -4(x7): across a chunk
        i(0x03, -4, 7, 3, 21),     // ld x21, -4(x7)
        s(-1, 14, 26, 1),          // sh x14, -1(x26): across a page
        i(0x03, -1, 26, 5, 27),    // lhu x27, -1(x26)
        0x0000_0b17,               // auipc x22, 0
        i(0x67, 12, 22, 0, 23),    // jalr x23, 12(x22): over the next word
        i(0x13, 1, 24, 0, 24),     // addi x24, x24, 1 (jumped over)
        r(0x33, 0, 21, 10, 0, 25), // add x25, x10, x21
        i(0x13, 20, 0, 0, 28),     // addi x28, x0, 20
        i(0x13, 1, 29, 0, 29),     // addi x29, x29, 1: a native block of its own
        i(0x13, -1, 28, 0, 28),    // addi x28, x28, -1
        b(-8, 0, 28, 1),           // bne x28, x0, -8: taken natively 19 times
        i(0x13, 24, 6, 0, 6),      // addi x6, x6, 24
        i(0x13, 1, 8, 0, 8),       // addi x8, x8, 1
    ];
    body.push(b(-4 * body.len() as i32, 9, 8, 4)); // blt x8, x9: the next round
    let calls: [(u64, [u64; 4]); 5] = [
        (64, [1, 0x2000, 24, 0]),
        (DMA_MEMCPY_SYSCALL_NUMBER, [0x7005, 0x2001, 77, 0]),
        (KECCAK256_SYSCALL_NUMBER, [0x2003, 150, 0x4000, 0]),
        (SHA256_SYSCALL_NUMBER, [0x9400, 0x2000, 0, 0]),
        (ECREC_SYSCALL_NUMBER, [0x9000, 0x9100, 0x9200, 1]),
    ];
    for (number, operands) in calls {
        let k = regs.len() as u64;
        for (j, rd) in [10u32, 11, 12, 13].into_iter().enumerate() {
            body.push(ld_data(rd, k + j as u64));
        }
        body.push(ld_data(17, k + 4));
        body.push(0x73);
        regs.extend_from_slice(&operands);
        regs.push(number);
    }
    program(0x1000, &regs, &[0x41; 64], &body)
}

/// The private input [`pass_program`] reads.
fn pass_input() -> Vec<u8> {
    (0..64u8).map(|b| b ^ 0x5a).collect()
}

/// A run under the word history and the lean stream; on Linux x86-64 with
/// `translated`, the checkpoint pass translated.
fn lean_run(elf: &Elf, input: &[u8], translated: bool) -> FastExecutor {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let mut vm = if translated {
        FastExecutor::with_translated_stamps(elf, input.to_vec()).unwrap()
    } else {
        FastExecutor::new(elf, input.to_vec()).unwrap()
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let mut vm = {
        assert!(!translated, "no translation off Linux x86-64");
        FastExecutor::new(elf, input.to_vec()).unwrap()
    };
    vm.enable_word_history().unwrap();
    vm.enable_lean_stream().unwrap();
    vm
}

/// The checkpoint pass for `pass` windows of `window` cycles, then the lean
/// stream, against the lean stream from cycle 0: the same cycles and state
/// (pc, registers, register cells, memory, every stamped page) after every
/// pass window, the same records in every later window, and the same end
/// (register cells, memory, the stamped pages in the order they were first
/// stamped). The windows run, or what differed.
fn same_after_the_pass(
    elf: &Elf,
    input: &[u8],
    window: usize,
    pass: usize,
    translated: bool,
) -> Result<usize, String> {
    let mut control = lean_run(elf, input, false);
    let mut run = lean_run(elf, input, translated);
    let mut windows = 0;
    while windows < pass {
        let want = control.resume_word_lean(window).map_err(|e| error(&e))?;
        let got = run.advance_stamps(window).map_err(|e| error(&e))?;
        let want = want.map_or(0, |(n, _)| n);
        if got != want {
            return Err(format!(
                "pass window {windows}: {got} cycles, the lean stream {want}"
            ));
        }
        if !control
            .checkpoint()
            .unwrap()
            .same(&run.checkpoint().unwrap())
        {
            return Err(format!("the state after pass window {windows}"));
        }
        windows += 1;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if translated && pass > 0 && run.translated_code_bytes() == 0 {
        return Err("the pass ran on the interpreter: no image".into());
    }
    loop {
        let want = control.resume_word_lean(window).map_err(|e| error(&e))?;
        let got = run.resume_word_lean(window).map_err(|e| error(&e))?;
        if want != got {
            return Err(format!("lean window {windows} after the pass"));
        }
        if want.is_none() {
            break;
        }
        windows += 1;
    }
    let (want, got) = (
        control.take_word_history_final().unwrap(),
        run.take_word_history_final().unwrap(),
    );
    if want.registers != got.registers {
        return Err("the final register cells".into());
    }
    if !want.memory.same_bytes(&got.memory) {
        return Err("the final memory".into());
    }
    if want.shadow.pages() != got.shadow.pages() {
        return Err("the final stamped pages or their order".into());
    }
    Ok(windows)
}

/// ★ The checkpoint pass leaves the state the lean stream leaves: on the
/// interpreter and (Linux x86-64) translated, for no window, one, half and
/// all but the last, at windows of 7, 64 and 1024 cycles (cuts inside
/// translated blocks), on a program with every access width, accesses
/// across a word, a chunk and a page, private-input reads, a JALR and the
/// commit, copy, Keccak-256, SHA-256 and ECREC calls.
#[test]
fn the_checkpoint_pass_leaves_the_lean_streams_state() {
    let elf = pass_program(40);
    let input = pass_input();
    let engines: &[bool] = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[false, true]
    } else {
        &[false]
    };
    for window in [7, 64, 1024] {
        let total = same_after_the_pass(&elf, &input, window, 0, false).unwrap();
        assert!(total >= 2, "window {window}: {total} windows");
        let mut passes = vec![1, total / 2, total - 1];
        passes.dedup();
        for pass in passes {
            for &translated in engines {
                let windows = same_after_the_pass(&elf, &input, window, pass, translated)
                    .unwrap_or_else(|e| {
                        panic!("window {window}, pass {pass}, translated {translated}: {e}")
                    });
                assert_eq!(windows, total);
            }
        }
    }
}

// --- a run in segments, the clock restarted at each cut ---------------------------

/// Whether this build translates the checkpoint pass.
const TRANSLATES: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// What one segment left at its end.
#[derive(Debug)]
struct SegmentEnd {
    cycles: u64,
    /// The 64 KiB pages stamped in this segment.
    stamped: Vec<u64>,
    /// The pages the history lists, stamped in this segment or before.
    listed: usize,
    output: usize,
}

/// The stamped pages of a checkpoint, without the ones holding no timestamp
/// (a restarted history lists the pages of the segments before).
fn stamped_only(mut state: crate::vm::fast::Checkpoint) -> crate::vm::fast::Checkpoint {
    state
        .shadow
        .retain(|(_, cells)| cells.iter().any(|&ts| ts != 0));
    state
}

/// The run's state is the reference's: pc, registers, every byte of memory
/// and the public output.
fn same_machine(plain: &Executor, state: &crate::vm::fast::Checkpoint, at: &str) {
    assert_eq!(plain.pc(), state.pc, "{at}: pc");
    assert_eq!(plain.registers().to_array(), state.regs, "{at}: registers");
    assert_eq!(
        plain.memory().public_output(),
        state.public_output,
        "{at}: output"
    );
    assert!(
        plain.memory().snapshot().same_bytes(&state.memory),
        "{at}: memory"
    );
}

/// `elf` run to its halt in segments of `length(k)` cycles, three engines in
/// step: the reference executor, which has no clock and is never cut; the
/// checkpoint pass (translated where asked) whose clock is restarted in place
/// at each cut; and an interpreted run given a new history at each cut. Each
/// segment's windows `lean(k, w)` picks (its last window too) are lean ones,
/// with equal records in both runs. `ended` sees each segment as it ends, with
/// the state there and the seconds its cut took. The segments, the exit code and the output.
fn run_in_segments(
    elf: &Elf,
    input: &[u8],
    window: u64,
    translated: bool,
    length: impl Fn(usize) -> u64,
    lean: impl Fn(usize, u64) -> bool,
    mut ended: impl FnMut(usize, &SegmentEnd, &crate::vm::fast::Checkpoint, f64),
) -> (Vec<SegmentEnd>, u64, Vec<u8>) {
    let mut plain = Executor::new(elf, input.to_vec()).unwrap();
    let mut run = lean_run(elf, input, translated);
    let mut control = lean_run(elf, input, false);
    let mut segments = Vec::new();
    loop {
        let k = segments.len();
        let (length, mut cycles) = (length(k), 0u64);
        while cycles < length && plain.pc() != 0 {
            let left = length - cycles;
            let limit = left.min(window) as usize;
            let want = plain
                .resume_with_limit(limit)
                .unwrap()
                .map_or(0, |logs| logs.len());
            let at = format!("segment {k}, cycle {cycles}");
            let got = if left <= window || lean(k, cycles / window) {
                let a = run.resume_word_lean(limit).unwrap();
                let b = control.resume_word_lean(limit).unwrap();
                assert!(a == b, "{at}: the lean windows differ");
                a.map_or(0, |(n, _)| n)
            } else {
                let n = run.advance_stamps(limit).unwrap();
                assert_eq!(n, control.advance_stamps(limit).unwrap(), "{at}");
                n
            };
            assert_eq!(got, want, "{at}: cycles");
            assert_eq!(run.pc(), plain.pc(), "{at}: pc");
            assert_eq!(
                run.registers().to_array(),
                plain.registers().to_array(),
                "{at}: registers"
            );
            cycles += got as u64;
            assert_eq!((run.cycles(), control.cycles()), (cycles, cycles), "{at}");
        }
        let at = format!("the end of segment {k}");
        let before = run.checkpoint().unwrap();
        same_machine(&plain, &before, &at);
        let listed = before.shadow.len();
        let before = stamped_only(before);
        assert!(
            before.same(&stamped_only(control.checkpoint().unwrap())),
            "{at}: not the state of a run started at the cut before"
        );
        let mut end = SegmentEnd {
            cycles,
            stamped: before.shadow.iter().map(|(base, _)| *base).collect(),
            listed,
            output: before.public_output.len(),
        };
        if plain.pc() == 0 {
            assert!(run.restart_clock(false).is_err(), "a halted run restarted");
            ended(k, &end, &before, 0.0);
            segments.push(end);
            break;
        }
        let start = std::time::Instant::now();
        let stamped = run.restart_clock(false).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(stamped, end.stamped, "{at}");
        assert_eq!(control.restart_clock(true).unwrap(), end.stamped, "{at}");
        end.stamped = stamped;

        // After the cut: the same machine, no timestamp left.
        let after = stamped_only(run.checkpoint().unwrap());
        same_machine(&plain, &after, "after the cut");
        assert_eq!((after.cycles, after.shadow.len()), (0, 0));
        assert_eq!(after.budget, before.budget);
        assert_eq!(after.cells.regs, before.regs.map(|value| (value, 1)));
        assert_eq!(after.cells.index, (end.output as u32, 1));
        assert_eq!(after.cells.pc, (before.pc, 1));
        assert!(after.same(&stamped_only(control.checkpoint().unwrap())));
        ended(k, &end, &before, seconds);
        segments.push(end);
    }
    let end = plain.finish().unwrap();
    assert_eq!(
        end.memory_values,
        run.finish().unwrap().memory_values,
        "the output"
    );
    (segments, end.register_values.0 as u64, end.memory_values)
}

/// Three stretches: a store to pages 0x2_0000 and 0x3_0000 and a commit of 5
/// bytes; then page 0x2_0000 alone, with a store across its lower edge; then
/// page 0x3_0000's word read back, changed and committed (9 bytes).
fn dormant_page_program() -> Elf {
    let mut regs: Vec<u64> = (1..32).map(|r| r * 0x0101_0101).collect();
    regs[2] = 0x2_0000; // x3
    regs[3] = 0x3_0000; // x4
    regs.extend([1, 0x2_0000, 5, 64, 0x3_0000, 9]); // the calls' operands, from 31
    program(
        0x1000,
        &regs,
        &[],
        &[
            s(0, 5, 3, 3), // sd x5, 0(x3)
            s(0, 6, 4, 3), // sd x6, 0(x4)
            ld_data(10, 31),
            ld_data(11, 32),
            ld_data(12, 33),
            ld_data(17, 34),
            0x73, // commit 5 bytes: body word 6
            i(0x03, 0, 3, 3, 7),
            i(0x13, 1, 7, 0, 7),
            s(8, 7, 3, 3),
            s(-4, 7, 3, 3), // across the page's edge: body word 10
            i(0x03, -4, 3, 3, 8),
            i(0x03, 0, 4, 3, 9), // page 0x3_0000 again: body word 12
            r(0x33, 0, 7, 9, 0, 9),
            s(0, 9, 4, 3),
            ld_data(10, 31),
            ld_data(11, 35),
            ld_data(12, 36),
            0x73, // commit 9 bytes: body word 18
        ],
    )
}

/// The segments a run is cut in: `first`, `second`, then the rest.
fn three(first: u64, second: u64) -> impl Fn(usize) -> u64 {
    move |k| [first, second].get(k).copied().unwrap_or(u64::MAX)
}

// ★ A run in three segments, each with its clock from 0, is the reference's
// uncut run: a page left untouched by the middle segment, a store across a
// page edge as a segment's last cycle, the output in two parts with a cut
// between them, and a halt on a segment's last cycle.
#[test]
fn a_run_cut_in_three_is_the_uncut_run() {
    let elf = dormant_page_program();
    let engines: &[bool] = if TRANSLATES { &[false, true] } else { &[false] };
    for &translated in engines {
        // The prologue is 31 cycles: cuts after body words 6 and 10.
        let (segments, exit, output) = run_in_segments(
            &elf,
            &[],
            4,
            translated,
            three(38, 4),
            |_, w| w % 2 == 1,
            |_, _, _, _| {},
        );
        assert_eq!(segments.len(), 3);
        assert_eq!((segments[0].cycles, segments[1].cycles), (38, 4));
        let total: u64 = segments.iter().map(|s| s.cycles).sum();
        assert_eq!(total, 31 + 19 + 2);
        let holds = |k: usize, base: u64| segments[k].stamped.contains(&base);
        assert!(holds(0, 0x3_0000) && !holds(1, 0x3_0000) && holds(2, 0x3_0000));
        assert!(
            holds(1, 0x1_0000) && holds(1, 0x2_0000),
            "both sides of the edge"
        );
        let outputs: Vec<usize> = segments.iter().map(|s| s.output).collect();
        assert_eq!(outputs, [5, 5, 14]);
        // The exit code is x10: the last commit's count.
        assert_eq!((exit, output.len()), (9, 14));

        // A halt on the third segment's last cycle: no fourth segment.
        let exact = |k: usize| [38, 4, total - 42].get(k).copied().unwrap_or(1);
        let (segments, ..) = run_in_segments(
            &elf,
            &[],
            4,
            translated,
            exact,
            |_, _| false,
            |_, _, _, _| {},
        );
        assert_eq!(segments.len(), 3);
    }
}

// Every pair of cuts of that program, and every single cut of a program making
// each ECALL the executor accepts: before, at and after each access and call.
#[test]
fn a_run_may_be_cut_after_any_cycle() {
    let elf = dormant_page_program();
    for first in 31..51 {
        for second in 1..52 - first {
            let (segments, _, output) = run_in_segments(
                &elf,
                &[],
                3,
                TRANSLATES,
                three(first, second),
                |k, w| (k as u64 + w).is_multiple_of(2),
                |_, _, _, _| {},
            );
            assert_eq!(segments.iter().map(|s| s.cycles).sum::<u64>(), 52);
            assert_eq!(output.len(), 14);
        }
    }
    let elf = every_ecall_program();
    for first in 31..95 {
        let (segments, _, output) = run_in_segments(
            &elf,
            &[],
            5,
            TRANSLATES,
            three(first, u64::MAX),
            |_, w| w.is_multiple_of(2),
            |_, _, _, _| {},
        );
        assert_eq!(segments.iter().map(|s| s.cycles).sum::<u64>(), 96);
        assert_eq!(output.len(), 33);
    }
}

// The call budgets are a run's, not a segment's: the call over the cap is
// refused at the same cycle whether or not the clock restarted before it, and
// a refused window's history is not restarted.
#[test]
fn a_clock_restart_gives_no_call_budget_back() {
    // Six rows in all: under a cap of five the third call is refused.
    let (elf, _) = three_jumpdest_calls();
    let engines: &[bool] = if TRANSLATES { &[false, true] } else { &[false] };
    for &translated in engines {
        let stop = |cut_every: u64| {
            let mut run = lean_run(&elf, &[], translated);
            run.set_jumpdest_cap(5);
            let mut total = 0;
            let refusal = loop {
                match run.resume_word_lean(1) {
                    Ok(Some((n, _))) => total += n as u64,
                    Ok(None) => panic!("the run halted over its cap"),
                    Err(e) => break error(&e),
                }
                if run.cycles() == cut_every {
                    run.restart_clock(false).unwrap();
                }
            };
            assert!(run.restart_clock(false).is_err(), "restarted in a window");
            (refusal, total, run.pc(), run.checkpoint().unwrap().budget)
        };
        let uncut = stop(u64::MAX);
        for cut_every in [1, 2, 7, 20] {
            assert_eq!(stop(cut_every), uncut, "cut every {cut_every}");
        }
    }
}

// What a restart refuses.
#[test]
fn a_clock_restart_needs_a_history_and_a_cycle() {
    let elf = looping_program();
    let mut run = FastExecutor::new(&elf, vec![]).unwrap();
    run.resume_with_limit(4).unwrap();
    assert!(run.restart_clock(false).is_err(), "no history");
    let mut run = lean_run(&elf, &[], false);
    assert!(run.restart_clock(false).is_err(), "no cycle yet");
    run.advance_stamps(5).unwrap();
    run.restart_clock(false).unwrap();
    assert!(run.restart_clock(false).is_err(), "an empty segment");
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let mut run = lean_run(&elf, &[], true);
        run.advance_stamps(5).unwrap();
        assert!(run.restart_clock(true).is_err(), "the old pages' addresses");
    }
}

/// Cycles of one segment of a long run: 128 CPU chunks of 2^21 rows, 256
/// windows of 2^20 cycles.
const SEGMENT_CYCLES: u64 = 1 << 28;

/// The guest and input the long runs take, from `SEGMENTS_ELF` and
/// `SEGMENTS_INPUT`.
fn long_run_files() -> (Elf, Vec<u8>) {
    let read = |name: &str| {
        let path = std::env::var(name).unwrap_or_else(|_| panic!("{name} names no file"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    };
    (
        Elf::load(&read("SEGMENTS_ELF")).unwrap(),
        read("SEGMENTS_INPUT"),
    )
}

/// This process's memory now and at its peak, in MiB (zero off Linux).
fn resident_mib() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find_map(|line| {
                line.strip_prefix(name)?
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
            .unwrap_or(0u64)
            / 1024
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// The 256 KiB pages (the prover's) holding these 64 KiB ones (the
/// executor's), by page number.
fn proof_pages(bases: impl IntoIterator<Item = u64>) -> std::collections::BTreeSet<u64> {
    bases.into_iter().map(|base| base >> 18).collect()
}

/// Words of 8 bytes in a 256 KiB page.
const PROOF_PAGE_WORDS: usize = 1 << 15;

/// The 64 KiB pages a cut carries to the next segment, from the ones carried
/// into this segment and the ones touched in it: every page touched so far.
/// The one place that says which pages cross a cut.
fn carried_pages(
    carried: &std::collections::BTreeSet<u64>,
    touched: &[u64],
) -> std::collections::BTreeSet<u64> {
    carried.iter().chain(touched).copied().collect()
}

/// The long run in segments of `length` cycles against the uncut reference
/// ([`run_in_segments`]): the first two windows and the last of each segment
/// lean, the rest the checkpoint pass. Prints, for each segment, the pages and
/// words touched in it and the pages carried at its end. An instruction fetch
/// touches no page: the prover reads the program from its decode table.
/// Returns the run's cycles.
fn long_run_census(length: u64) -> u64 {
    let (elf, input) = long_run_files();
    let begin = std::time::Instant::now();
    // The program's data and the private input, touched or not.
    let start = PRIVATE_INPUT_START_INDEX;
    let mut image = proof_pages((start..start + 4 + input.len() as u64).step_by(1 << 16));
    image.insert((start + 3 + input.len() as u64) >> 18);
    for segment in &elf.data {
        let end = segment.base_addr + 4 * segment.values.len() as u64;
        image.extend(segment.base_addr >> 18..end.div_ceil(1 << 18));
    }
    println!("CENSUS program_and_input_pages_256k={}", image.len());
    let mut carried = std::collections::BTreeSet::new();
    // Every word touched so far: a bit a word, by 64 KiB page.
    let mut words = std::collections::BTreeMap::<u64, Vec<u64>>::new();
    let mut total = 0u64;
    let (segments, exit, output) = run_in_segments(
        &elf,
        &input,
        1 << 20,
        TRANSLATES,
        |_| length,
        |_, w| w < 2,
        |k, s, state, seconds| {
            total = total.checked_add(s.cycles).unwrap();
            let mut touched_words = 0;
            for (base, stamps) in &state.shadow {
                let seen = words
                    .entry(*base)
                    .or_insert_with(|| vec![0; stamps.len() / 64]);
                for (i, _) in stamps.iter().enumerate().filter(|(_, ts)| **ts != 0) {
                    seen[i / 64] |= 1 << (i % 64);
                    touched_words += 1;
                }
            }
            let words_so_far: u32 = words.values().flatten().map(|w| w.count_ones()).sum();
            carried = carried_pages(&carried, &s.stamped);
            let live = proof_pages(carried.iter().copied());
            let (now, peak) = resident_mib();
            println!(
                "CUT {k} cycles={} total={total} touched_64k={} touched_256k={} touched_words={touched_words} live_64k={} live_256k={} live_image_words={} words_touched_so_far={words_so_far} output={} cut_ms={:.3} rss_mib={now} peak_mib={peak}",
                s.cycles,
                s.stamped.len(),
                proof_pages(s.stamped.iter().copied()).len(),
                carried.len(),
                live.len(),
                live.len() * PROOF_PAGE_WORDS,
                s.output,
                seconds * 1e3,
            );
            assert_eq!(carried.len(), s.listed, "the pages the history lists");
        },
    );
    let live = proof_pages(carried);
    let hex: String = output.iter().map(|b| format!("{b:02x}")).collect();
    println!(
        "SEGMENTS EQUAL cycles={total} segments={} exit={exit} never_touched_256k={} seconds={:.1} output={hex}",
        segments.len(),
        image.difference(&live).count(),
        begin.elapsed().as_secs_f64()
    );
    total
}

// ★ A run past one clock's cycles, cut every 2^28 cycles, is the uncut run.
#[test]
#[ignore = "a long run: SEGMENTS_ELF and SEGMENTS_INPUT name its files"]
fn a_long_run_in_segments_is_the_uncut_run() {
    let total = long_run_census(SEGMENT_CYCLES);
    assert!(total > crate::vm::history::HISTORY_MAX_CYCLES + 1);
}

// Any run cut every 2^28 cycles, then every 2^26.
#[test]
#[ignore = "a long run: SEGMENTS_ELF and SEGMENTS_INPUT name its files"]
fn a_runs_pages_by_segment() {
    for length in [SEGMENT_CYCLES, 1 << 26] {
        println!("CENSUS cut_every={length}");
        long_run_census(length);
    }
}

// The same run on the checkpoint pass alone, timed: each segment and each cut.
#[test]
#[ignore = "a long run: SEGMENTS_ELF and SEGMENTS_INPUT name its files"]
fn a_long_run_in_segments_timed() {
    let (elf, input) = long_run_files();
    let mut run = lean_run(&elf, &input, TRANSLATES);
    let (mut total, mut k) = (0u64, 0);
    let (mut running, mut cutting) = (0.0, 0.0);
    while run.pc() != 0 {
        let start = std::time::Instant::now();
        while run.cycles() < SEGMENT_CYCLES && run.advance_stamps(1 << 20).unwrap() > 0 {}
        let ran = start.elapsed().as_secs_f64();
        let cycles = run.cycles();
        total = total.checked_add(cycles).unwrap();
        let start = std::time::Instant::now();
        let stamped = if run.pc() == 0 {
            Vec::new()
        } else {
            run.restart_clock(false).unwrap()
        };
        let cut = start.elapsed().as_secs_f64();
        let (now, peak) = resident_mib();
        println!(
            "TIMED {k} cycles={cycles} run_s={ran:.3} mhz={:.0} cut_ms={:.3} stamped={} rss_mib={now} peak_mib={peak}",
            cycles as f64 / ran / 1e6,
            cut * 1e3,
            stamped.len(),
        );
        running += ran;
        cutting += cut;
        k += 1;
    }
    println!(
        "TIMED TOTAL cycles={total} segments={k} run_s={running:.3} cuts_ms={:.3} output={}",
        cutting * 1e3,
        run.memory().public_output_bytes().len()
    );
}

// --- trap words and the way out of a run ----------------------------------------

/// Where a run stopped: its error (or `Ok` once halted), pc and registers.
type Stop = (Result<(), String>, u64, [u64; 32]);

/// Where each engine's run of `elf` stopped, by engine. Every loop of the fast
/// engine: the plain one, both histories, the lean stream, and on Linux
/// x86-64 the translated engine's state-only and lean runs.
fn stops(elf: &Elf) -> Vec<(&'static str, Stop)> {
    type Run = Result<(), ExecutorError>;
    let mut out = Vec::new();
    let mut reference = Executor::new(elf, vec![]).unwrap();
    let r: Run = (|| {
        while reference.resume_with_limit(7)?.is_some() {}
        Ok(())
    })();
    out.push((
        "reference",
        (
            r.map_err(|e| error(&e)),
            reference.pc(),
            reference.registers().to_array(),
        ),
    ));
    let mut push = |name, r: Run, f: &FastExecutor| {
        out.push((
            name,
            (r.map_err(|e| error(&e)), f.pc(), f.registers().to_array()),
        ));
    };
    let mut plain = FastExecutor::new(elf, vec![]).unwrap();
    let r = (|| {
        while plain.resume_with_limit(7)?.is_some() {}
        Ok(())
    })();
    push("plain", r, &plain);
    let mut bytes = FastExecutor::new(elf, vec![]).unwrap();
    bytes.enable_history().unwrap();
    let r = (|| {
        while bytes.resume_history(7)?.is_some() {}
        Ok(())
    })();
    push("history", r, &bytes);
    let mut words = FastExecutor::new(elf, vec![]).unwrap();
    words.enable_word_history().unwrap();
    let r = (|| {
        while words.resume_word_history(7)?.is_some() {}
        Ok(())
    })();
    push("word history", r, &words);
    let mut lean = FastExecutor::new(elf, vec![]).unwrap();
    lean.enable_word_history().unwrap();
    lean.enable_lean_stream().unwrap();
    let r = (|| {
        while lean.resume_word_lean(7)?.is_some() {}
        Ok(())
    })();
    push("lean", r, &lean);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let mut native = FastExecutor::new_translated_plain(elf, vec![]).unwrap();
        let r = (|| {
            while native.pc() != 0 {
                native.advance_state(1 << 10)?;
            }
            Ok(())
        })();
        push("translated", r, &native);
        let mut native_lean = FastExecutor::with_translation(elf, vec![]).unwrap();
        native_lean.enable_word_history().unwrap();
        native_lean.enable_lean_stream().unwrap();
        let r = (|| {
            while native_lean.resume_word_lean(1 << 10)?.is_some() {}
            Ok(())
        })();
        push("translated lean", r, &native_lean);
    }
    out
}

/// `stops(elf)`, every engine's stop the reference's, which is returned.
fn the_same_stop(elf: &Elf, what: &str) -> Stop {
    let all = stops(elf);
    let (_, (want, pc, regs)) = all[0].clone();
    for (name, (got, got_pc, got_regs)) in &all[1..] {
        assert_eq!(got, &want, "{what}: {name} against the reference");
        assert_eq!(*got_pc, pc, "{what}: {name}'s pc");
        assert_eq!(*got_regs, regs, "{what}: {name}'s registers");
    }
    (want, pc, regs)
}

/// The pc of `body[k]` in [`program`]'s code at `code`: after the 31 loads.
fn body_pc(code: u64, k: usize) -> u64 {
    code + 4 * (31 + k as u64)
}

/// ★ A trap word stops the run where a RISC-V machine would, in every engine:
/// LLVM's `unimp` (`csrrw x0, cycle, x0`, what Rust's abort compiles to),
/// `rdcycle`, the CSR forms the decoder used to refuse outright, and the
/// SYSTEM words with funct3 = 0 other than ECALL. Each word sits after a
/// commit call's setup (a7 = 64, a0 = 1, an empty buffer), so a word run as
/// a no-op or as ECALL would go on to the halt and end the run as a success.
/// The trap changes nothing: the pc stays on it and no register moves.
#[test]
fn a_trap_word_stops_every_engine() {
    let traps: [(&str, u32); 9] = [
        ("unimp", 0xC000_1073),
        ("rdcycle a0", 0xC000_2573),
        ("csrrc", 0x3000_3073),
        ("csrrwi", 0x3000_D073),
        ("csrrsi", 0x3000_E073),
        ("csrrci", 0x3000_F073),
        ("ebreak", 0x0010_0073),
        ("wfi", 0x1050_0073),
        ("mret", 0x3020_0073),
    ];
    let code = 0x1000;
    for (name, word) in traps {
        let body = [
            i(0x13, 1, 0, 0, 10),                // a0 = 1 (stdout)
            i(0x13, DATA_BASE as i32, 0, 0, 11), // a1 = a buffer
            i(0x13, 0, 0, 0, 12),                // a2 = 0 bytes
            i(0x13, 64, 0, 0, 17),               // a7 = 64 (commit)
            word,
        ];
        let elf = program(code, &[0; 31], &[], &body);
        let (stop, pc, regs) = the_same_stop(&elf, name);
        let why = stop.expect_err(name);
        assert!(
            why.contains("Trap") && why.contains(&format!("word: {word}")),
            "{name}: {why}"
        );
        assert_eq!(pc, body_pc(code, 4), "{name}: the pc stays on the trap");
        assert_eq!((regs[10], regs[17]), (1, 64), "{name}: no register moved");
    }
}

/// ★ ECALL is the one SYSTEM word that runs: the control of the above, the
/// same setup with `0x00000073` commits nothing and halts.
#[test]
fn ecall_alone_runs_among_the_system_words() {
    let body = [
        i(0x13, 1, 0, 0, 10),
        i(0x13, DATA_BASE as i32, 0, 0, 11),
        i(0x13, 0, 0, 0, 12),
        i(0x13, 64, 0, 0, 17),
        0x0000_0073,
    ];
    let (stop, pc, _) = the_same_stop(&program(0x1000, &[0; 31], &[], &body), "ecall");
    assert_eq!((stop, pc), (Ok(()), 0), "the commit runs, then the halt");
}

/// ★ pc 0 is the halted state, and only the halt call enters it: a return
/// with ra = 0, a JALR, JAL or taken branch to 0, all refused in every engine
/// before they write anything (the pc stays on the jump, the link register
/// is not written). Each would otherwise end the run there as a success. A
/// branch to 0 not taken runs on to the halt.
#[test]
fn only_the_halt_call_reaches_pc_zero() {
    // Code low enough for a branch from the body to reach 0.
    let code = 0x400;
    let mut regs = vec![0u64; 31];
    regs[0] = 0; // ra
    regs[4] = 0; // x5
    regs[5] = 0x55; // x6, written by the jumps' link below if they ran
    let from = |k: usize| -(body_pc(code, k) as i32);
    let cases: [(&str, u32); 5] = [
        ("ret with ra = 0", i(0x67, 0, 1, 0, 0)),
        ("jalr x0, 0(x0)", i(0x67, 0, 0, 0, 0)),
        ("jalr x6, 0(x5)", i(0x67, 0, 5, 0, 6)),
        ("jal x6 to 0", j(from(0), 6)),
        ("beq taken to 0", b(from(0), 0, 0, 0)),
    ];
    for (name, word) in cases {
        let elf = program(code, &regs, &[], &[word]);
        let (stop, pc, after) = the_same_stop(&elf, name);
        let why = stop.expect_err(name);
        assert!(why.contains("ExitWithoutHalt"), "{name}: {why}");
        assert_eq!(pc, body_pc(code, 0), "{name}: the pc stays on the jump");
        assert_eq!(after[6], 0x55, "{name}: no link written");
    }
    let not_taken = program(code, &regs, &[], &[b(from(0), 0, 0, 1)]); // bne x0, x0
    let (stop, pc, _) = the_same_stop(&not_taken, "bne not taken");
    assert_eq!((stop, pc), (Ok(()), 0), "a branch to 0 not taken runs on");
}

/// ★ The fall-through from the last word of the space would be pc 0: nothing
/// runs there. The program stores a `nop` at `2^64 − 4` (the stack's top) and
/// jumps to it; every engine refuses it before it runs (the lean streams
/// refuse any instruction fetched from memory first).
#[test]
fn nothing_runs_at_the_last_word_of_the_space() {
    let last = 0u64.wrapping_sub(4);
    let mut regs = vec![0u64; 31];
    regs[4] = last; // x5
    regs[5] = 0x0000_0013; // x6 = nop
    let body = [s(0, 6, 5, 2), i(0x67, 0, 5, 0, 0)]; // sw x6, 0(x5); jalr x0, 0(x5)
    for (name, (stop, pc, _)) in stops(&program(0x1000, &regs, &[], &body)) {
        let why = stop.expect_err(name);
        if name.contains("lean") {
            assert!(
                why.contains("outside the program's decoded segments"),
                "{name}: {why}"
            );
        } else {
            assert!(why.contains("ExitWithoutHalt"), "{name}: {why}");
        }
        assert_eq!(pc, last, "{name}");
    }
}
