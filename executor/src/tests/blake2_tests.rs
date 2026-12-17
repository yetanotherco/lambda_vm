//! The BLAKE2b compression call (`crate::blake2`): EIP-152's known answers
//! natively, the round-by-round split the round table uses, the budget, and
//! the call on guest memory with every refusal named before anything is
//! written.

use crate::blake2::{
    BLAKE2B_SYSCALL_NUMBER, BLOCK_BYTES, BLOCK_WORDS, Blake2Budget, Blake2Refusal, Block, IV,
    MAX_CALLS, MAX_ROUNDS, compress, init, pointer_ok, rounds_from, run_call,
};
use crate::vm::instruction::decoding::Instruction;
use crate::vm::instruction::execution::ExecutionError;
use crate::vm::memory::Memory;
use crate::vm::registers::Registers;

/// EIP-152's vectors 4 to 7 share `h`, `m` and `t` (RFC 7693's "abc"); they
/// differ in the rounds and `f`.
const BODY: &str = "48c9bdf267e6096a3ba7ca8485ae67bb2bf894fe72f36e3cf1361d5f3af54fa5d182e6ad7f520e511f6c3e2b8c68059b6bbd41fbabd9831f79217e1319cde05b616263000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000003000000000000000000000000000000";

/// `(vector, rounds, f, output)`: EIP-152's vectors 4 to 7, as vendored in
/// ext/ethrex-gp2-lambda/.../crypto/tests/data/blake2f.tsv (the execution
/// spec's answers).
const VECTORS: [(u32, u32, bool, &str); 4] = [
    (
        4,
        0,
        true,
        "08c9bcf367e6096a3ba7ca8485ae67bb2bf894fe72f36e3cf1361d5f3af54fa5d282e6ad7f520e511f6c3e2b8c68059b9442be0454267ce079217e1319cde05b",
    ),
    (
        5,
        12,
        true,
        "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923",
    ),
    (
        6,
        12,
        false,
        "75ab69d3190a562c51aef8d88f1c2775876944407270c42c9844252c26d2875298743e7f6d5ea2f2d3e8d226039cd31b4e426ac4f2d3d666a610c2116fde4735",
    ),
    (
        7,
        1,
        true,
        "b63a380cb2897d521994a85234ee2c181b5f844d2c624c002677e9703449d2fba551b3a8333bcdf5f2f7e08993d53923de3d64fcc68c034e717b9293fed7a421",
    ),
];

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn le_words<const N: usize>(bytes: &[u8]) -> [u64; N] {
    std::array::from_fn(|i| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()))
}

/// The vectors' common `h`, `m`, `t`.
fn body() -> ([u64; 8], [u64; 16], [u64; 2]) {
    let b = hex(BODY);
    assert_eq!(b.len(), 208);
    (
        le_words(&b[..64]),
        le_words(&b[64..192]),
        le_words(&b[192..]),
    )
}

/// A block of the vectors' body with these rounds and flag.
pub fn vector_block(rounds: u32, f: bool) -> Block {
    let (h, m, t) = body();
    Block {
        h,
        m,
        t,
        rounds,
        f: u32::from(f),
    }
}

/// The expected `h` of vector `(rounds, f)`.
pub fn vector_output(out: &str) -> [u64; 8] {
    le_words(&hex(out))
}

/// The answer of each vector, as `(rounds, f, h after)`, for other tests.
pub fn eip152_cases() -> Vec<(Block, [u64; 8])> {
    VECTORS
        .iter()
        .map(|&(_, rounds, f, out)| (vector_block(rounds, f), vector_output(out)))
        .collect()
}

/// ★ EIP-152's vectors 4 (0 rounds), 5 (12, f = 1), 6 (12, f = 0) and 7 (1),
/// by `compress` and by the block's `result`.
#[test]
fn eip152_vectors_4_to_7_natively() {
    for &(n, rounds, f, out) in &VECTORS {
        let (mut h, m, t) = body();
        compress(rounds, &mut h, &m, t, f);
        assert_eq!(h, vector_output(out), "vector {n}");
        assert_eq!(
            vector_block(rounds, f).result(),
            vector_output(out),
            "vector {n} by block"
        );
    }
}

/// EIP-152's vector 8: `2^32 - 1` rounds (about half a minute natively).
/// The output is EIP-152's, copied from the EIP's text.
#[test]
#[ignore = "2^32 - 1 rounds: about 30 s natively"]
fn eip152_vector_8_natively() {
    let (mut h, m, t) = body();
    compress(u32::MAX, &mut h, &m, t, true);
    assert_eq!(
        h,
        vector_output(
            "fc59093aafa9ab43daae0e914c57635c5402d8e3d2130eb9b3cc181de7f0ecf9b22bf99a7815ce16419e200e01846e6b5df8cc7703041bbceb571de6631d2615"
        )
    );
}

/// ★ The work vector before round 0: h, the IV, t into v12 / v13, v14
/// inverted exactly when f.
#[test]
fn init_places_h_iv_t_and_f() {
    let (h, _, t) = body();
    for f in [false, true] {
        let v = init(&h, t, f);
        assert_eq!(v[..8], h);
        assert_eq!(v[8..12], IV[..4]);
        assert_eq!(v[12], IV[4] ^ t[0]);
        assert_eq!(v[13], IV[5] ^ t[1]);
        assert_eq!(v[14], if f { !IV[6] } else { IV[6] });
        assert_eq!(v[15], IV[7]);
    }
}

/// ★ A run of rounds split anywhere (across the SIGMA wrap at 10 and at a
/// table cut) gives the run's state: what a round table started from a
/// checkpoint relies on.
#[test]
fn rounds_split_anywhere_give_the_whole_run() {
    let (h, m, t) = body();
    let v0 = init(&h, t, true);
    for total in [1u64, 9, 10, 11, 19, 20, 21, 70] {
        let whole = rounds_from(v0, &m, 0, total);
        for cut in 0..=total {
            let first = rounds_from(v0, &m, 0, cut);
            assert_eq!(
                rounds_from(first, &m, cut, total - cut),
                whole,
                "{total} rounds cut at {cut}"
            );
        }
    }
}

/// ★ The block's words and its operands, both ways; `f` in the high half of
/// word 26.
#[test]
fn the_block_layout_round_trips() {
    let block = vector_block(0x1234_5678, true);
    let w = block.words();
    assert_eq!(w.len(), BLOCK_WORDS);
    assert_eq!(w[26], 0x1_1234_5678);
    assert_eq!(Block::from_words(&w), block);
}

const PTR: u64 = 0x2_0000;

fn store_block(memory: &mut Memory, at: u64, block: &Block) {
    for (i, w) in block.words().iter().enumerate() {
        memory.store_doubleword(at + 8 * i as u64, *w).unwrap();
    }
}

fn load_words(memory: &Memory, at: u64, n: usize) -> Vec<u64> {
    (0..n)
        .map(|i| memory.load_doubleword(at + 8 * i as u64).unwrap())
        .collect()
}

/// ★ On guest memory: h replaced by the answer, words 8..26 and the words
/// around the block untouched.
#[test]
fn the_call_replaces_h_and_nothing_else() {
    for (block, want) in eip152_cases() {
        let mut memory = Memory::default();
        memory.store_doubleword(PTR - 8, 0xdead).unwrap();
        memory.store_doubleword(PTR + BLOCK_BYTES, 0xbeef).unwrap();
        store_block(&mut memory, PTR, &block);
        run_call(&mut memory, PTR).unwrap();
        let after = load_words(&memory, PTR, BLOCK_WORDS);
        assert_eq!(after[..8], want);
        assert_eq!(after[8..], block.words()[8..]);
        assert_eq!(memory.load_doubleword(PTR - 8).unwrap(), 0xdead);
        assert_eq!(memory.load_doubleword(PTR + BLOCK_BYTES).unwrap(), 0xbeef);
    }
}

/// ★ Every refusal by name, before anything is written; the last block below
/// a boundary is taken.
#[test]
fn every_refusal_is_named_and_writes_nothing() {
    const TOP: u64 = 1 << 32;
    let block = vector_block(12, true);
    let flagged = Block { f: 2, ..block };
    let cases: [(u64, Block, Blake2Refusal); 5] = [
        (PTR + 4, block, Blake2Refusal::Misaligned(PTR + 4)),
        (PTR + 1, block, Blake2Refusal::Misaligned(PTR + 1)),
        (TOP - 208, block, Blake2Refusal::CrossesBoundary(TOP - 208)),
        (
            3 * TOP - 8,
            block,
            Blake2Refusal::CrossesBoundary(3 * TOP - 8),
        ),
        (PTR, flagged, Blake2Refusal::Flag(2)),
    ];
    for (ptr, block, why) in cases {
        let mut memory = Memory::default();
        // Word-aligned stores of the block from the pointer rounded down.
        let at = ptr & !7;
        store_block(&mut memory, at, &block);
        let before = memory.snapshot().content_digest();
        assert_eq!(run_call(&mut memory, ptr), Err(why), "{ptr:#x}");
        assert_eq!(memory.snapshot().content_digest(), before, "{ptr:#x}");
    }
    assert_eq!(pointer_ok(TOP - 216), Ok(()));
    let mut memory = Memory::default();
    store_block(&mut memory, TOP - 216, &block);
    run_call(&mut memory, TOP - 216).unwrap();
}

/// ★ The budget counts calls and rounds before the call runs, refuses the
/// call that would pass either cap with nothing counted, and leaves a call
/// the executor refuses itself uncounted.
#[test]
fn the_budget_takes_calls_and_rounds_before_they_run() {
    assert_eq!(MAX_ROUNDS, 4096 << 16);
    assert_eq!(MAX_CALLS, 64 << 16);
    assert_eq!(BLAKE2B_SYSCALL_NUMBER, (-6i64) as u64);
    let mut memory = Memory::default();
    store_block(&mut memory, PTR, &vector_block(100, true));
    let mut budget = Blake2Budget::with_caps(3, 250);
    budget.take(&memory, PTR).unwrap();
    budget.take(&memory, PTR).unwrap();
    assert_eq!(budget.taken(), (2, 200));
    assert_eq!(
        budget.take(&memory, PTR),
        Err(Blake2Refusal::OverBudget {
            calls: 3,
            rounds: 300,
            max_calls: 3,
            max_rounds: 250
        })
    );
    assert_eq!(budget.taken(), (2, 200), "nothing counted on a refusal");
    // Zero rounds still count a call.
    store_block(&mut memory, PTR + 0x1000, &vector_block(0, false));
    budget.take(&memory, PTR + 0x1000).unwrap();
    assert_eq!(budget.taken(), (3, 200));
    assert!(matches!(
        budget.take(&memory, PTR + 0x1000),
        Err(Blake2Refusal::OverBudget { calls: 4, .. })
    ));
    // A misaligned pointer or a flag above 1: the call refuses itself.
    let mut budget = Blake2Budget::with_caps(1, 1);
    budget.take(&memory, PTR + 4).unwrap();
    store_block(
        &mut memory,
        PTR + 0x2000,
        &Block {
            f: 2,
            ..vector_block(5, true)
        },
    );
    budget.take(&memory, PTR + 0x2000).unwrap();
    assert_eq!(budget.taken(), (0, 0));
    // u32::MAX rounds: refused by a block's caps.
    let mut budget = Blake2Budget::default();
    store_block(&mut memory, PTR + 0x3000, &vector_block(u32::MAX, true));
    assert!(matches!(
        budget.take(&memory, PTR + 0x3000),
        Err(Blake2Refusal::OverBudget { .. })
    ));
}

/// The call through the instruction with `x10 = ptr`; every register and the
/// pc's step checked, and its log `[number, x10, 0]`.
fn call(memory: &mut Memory, ptr: u64) -> Result<(), ExecutionError> {
    let mut pc = 0;
    let mut registers = Registers::default();
    for reg in 1..32u32 {
        registers.write(reg, 0x1000 + u64::from(reg)).unwrap();
    }
    registers.write(17, BLAKE2B_SYSCALL_NUMBER).unwrap();
    registers.write(10, ptr).unwrap();
    let before: Vec<u64> = (0..32u32).map(|r| registers.read(r).unwrap()).collect();
    let log = Instruction::EcallEbreak.run(&mut pc, &mut registers, memory)?;
    assert_eq!(pc, 4, "the call falls through");
    let after: Vec<u64> = (0..32u32).map(|r| registers.read(r).unwrap()).collect();
    assert_eq!(after, before, "no register changed");
    assert_eq!(
        [log.src1_val, log.src2_val, log.dst_val],
        [BLAKE2B_SYSCALL_NUMBER, ptr, 0]
    );
    Ok(())
}

/// ★ Through the instruction: EIP-152's vectors 4 to 7 and the rounds around
/// the SIGMA wrap, h replaced, nothing else written, no register changed;
/// every refusal by name before anything is written.
#[test]
fn the_vectors_through_the_instruction() {
    for (block, want) in eip152_cases() {
        let mut memory = Memory::default();
        store_block(&mut memory, PTR, &block);
        call(&mut memory, PTR).unwrap();
        let after = load_words(&memory, PTR, BLOCK_WORDS);
        assert_eq!(after[..8], want);
        assert_eq!(after[8..], block.words()[8..]);
    }
    for rounds in [2u32, 9, 10, 11, 19, 20, 21] {
        let block = vector_block(rounds, rounds % 2 == 0);
        let mut memory = Memory::default();
        store_block(&mut memory, PTR, &block);
        call(&mut memory, PTR).unwrap();
        assert_eq!(load_words(&memory, PTR, 8), block.result(), "{rounds}");
    }
    const TOP: u64 = 1 << 32;
    for (ptr, f, why) in [
        (PTR + 4, 1, Blake2Refusal::Misaligned(PTR + 4)),
        (TOP - 208, 1, Blake2Refusal::CrossesBoundary(TOP - 208)),
        (PTR, 2, Blake2Refusal::Flag(2)),
        (PTR, u32::MAX, Blake2Refusal::Flag(u32::MAX)),
    ] {
        let mut memory = Memory::default();
        store_block(
            &mut memory,
            ptr & !7,
            &Block {
                f,
                ..vector_block(12, true)
            },
        );
        let before = memory.snapshot().content_digest();
        match call(&mut memory, ptr) {
            Err(ExecutionError::Blake2b(got)) => assert_eq!(got, why, "{ptr:#x}"),
            other => panic!("{ptr:#x}: {other:?}"),
        }
        assert_eq!(memory.snapshot().content_digest(), before, "{ptr:#x}");
    }
}

/// One `blake2f_cases` case: `reps`, then the block's operands.
fn guest_case(reps: u8, block: &Block) -> Vec<u8> {
    let mut case = vec![reps];
    case.extend_from_slice(&block.rounds.to_le_bytes());
    case.push(block.f as u8);
    for word in block.h.iter().chain(&block.m).chain(&block.t) {
        case.extend_from_slice(&word.to_le_bytes());
    }
    case
}

/// The `blake2f_cases` guest (the ethrex guest's crypto provider) run on
/// `input`: its public output, its cycles and its BLAKE2B calls.
fn run_blake2f_cases(input: &[u8]) -> (Vec<u8>, usize, usize) {
    run_guest("blake2f_cases", input)
}

/// The guest `name` (under program_artifacts/rust) run on `input`: its public
/// output, its cycles and its BLAKE2B calls.
fn run_guest(name: &str, input: &[u8]) -> (Vec<u8>, usize, usize) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("program_artifacts/rust/{name}.elf"));
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{} (make compile-programs-rust): {e}", path.display()));
    let program = crate::elf::Elf::load(&bytes).unwrap();
    let result = crate::vm::execution::Executor::new(&program, input.to_vec())
        .unwrap()
        .run()
        .unwrap();
    let calls = result
        .logs
        .iter()
        .filter(|log| {
            log.src1_val == BLAKE2B_SYSCALL_NUMBER
                && matches!(
                    result.instructions.get(&log.current_pc),
                    Some(Instruction::EcallEbreak)
                )
        })
        .count();
    (result.return_values.memory_values, result.logs.len(), calls)
}

/// ★ The guest's provider (`LambdaVmEcsmCrypto::blake2_compress`, through the
/// `blake2f_cases` guest) answers EIP-152's vectors 4 to 7 and chained calls
/// as the software does, one BLAKE2B call a compression; and a call costs the
/// guest the same cycles at 0, 12 and 100,000 rounds, at most 200 (the cycles
/// of two compressions in a row less those of one).
#[test]
fn the_providers_blake2f_is_one_call_of_bounded_cycles() {
    let mut input = Vec::new();
    let mut want = Vec::new();
    let mut cases = 0;
    for (block, answer) in eip152_cases() {
        input.extend(guest_case(1, &block));
        want.extend(answer.iter().flat_map(|w| w.to_le_bytes()));
        cases += 1;
    }
    // Three compressions in a row, each on the h the last left.
    let block = vector_block(21, false);
    input.extend(guest_case(3, &block));
    let mut h = block.h;
    for _ in 0..3 {
        compress(21, &mut h, &block.m, block.t, false);
    }
    want.extend(h.iter().flat_map(|w| w.to_le_bytes()));
    let (output, _, calls) = run_blake2f_cases(&input);
    assert_eq!(output, want, "the software's answers");
    assert_eq!(calls, cases + 3, "one call a compression");

    let mut per_call = Vec::new();
    for rounds in [0u32, 12, 100_000] {
        let block = vector_block(rounds, true);
        let (_, one, c1) = run_blake2f_cases(&guest_case(1, &block));
        let (_, two, c2) = run_blake2f_cases(&guest_case(2, &block));
        assert_eq!((c1, c2), (1, 2), "{rounds} rounds");
        per_call.push(two - one);
    }
    eprintln!("guest cycles a BLAKE2F call at 0, 12, 100000 rounds: {per_call:?}");
    assert!(
        per_call.iter().all(|&c| c == per_call[0]),
        "independent of the rounds: {per_call:?}"
    );
    assert!(
        per_call[0] <= 200,
        "at most 200 cycles a call: {per_call:?}"
    );
}

/// EIP-152's raw precompile input: the rounds big-endian, `h`, `m` and `t` as
/// little-endian words, then the flag byte.
fn eip152_raw(rounds: [u8; 4], h: &[u64; 8], m: &[u64; 16], t: [u64; 2], flag: u8) -> Vec<u8> {
    let mut raw = rounds.to_vec();
    for word in h.iter().chain(m).chain(&t) {
        raw.extend_from_slice(&word.to_le_bytes());
    }
    raw.push(flag);
    raw
}

/// The `blake2f_evm_cases` guest's input: each raw input as `len (2 LE) ‖ bytes`.
fn evm_cases_input(raws: &[Vec<u8>]) -> Vec<u8> {
    let mut input = Vec::new();
    for raw in raws {
        input.extend_from_slice(&u16::try_from(raw.len()).unwrap().to_le_bytes());
        input.extend_from_slice(raw);
    }
    input
}

/// ★ BLAKE2F through GP2's own precompile entry (EIP-152's parser) and the
/// block guest's `Crypto` adapter, in the `blake2f_evm_cases` guest: EIP-152's
/// vectors 0 to 3 (empty, 212 bytes, 214 bytes, flag 2) halt without a single
/// BLAKE2B call; vectors 4 to 7 give the vectors' answers, one call each; and a
/// call whose rounds read differently big- and little-endian (258), with two
/// distinct nonzero `t` words, gives the software's answer, so the rounds' byte
/// order and the counter's word order reach the call as the parser read them.
#[test]
fn the_gp2_precompile_parses_eip152_and_calls_once() {
    let (h, m, _) = body();
    let v5 = eip152_raw(12u32.to_be_bytes(), &h, &m, [3, 0], 1);
    let mut long = vec![0u8];
    long.extend_from_slice(&v5);
    let mut flag2 = v5.clone();
    *flag2.last_mut().unwrap() = 2;
    let invalid = [Vec::new(), v5[1..].to_vec(), long, flag2];
    assert_eq!(
        invalid.iter().map(Vec::len).collect::<Vec<_>>(),
        [0, 212, 214, 213]
    );
    let (output, _, calls) = run_guest("blake2f_evm_cases", &evm_cases_input(&invalid));
    assert_eq!(output, [1, 1, 1, 1], "vectors 0 to 3 halt");
    assert_eq!(calls, 0, "no BLAKE2B call for an input the parser refuses");

    let mut raws = Vec::new();
    let mut want = Vec::new();
    for (block, answer) in eip152_cases() {
        raws.push(eip152_raw(
            block.rounds.to_be_bytes(),
            &block.h,
            &block.m,
            block.t,
            u8::try_from(block.f).unwrap(),
        ));
        want.push(0);
        want.extend(answer.iter().flat_map(|w| w.to_le_bytes()));
    }
    let t = [0x0123_4567_89ab_cdef, 0x0fed_cba9_8765_4321];
    raws.push(eip152_raw(258u32.to_be_bytes(), &h, &m, t, 0));
    let mut answer = h;
    compress(258, &mut answer, &m, t, false);
    want.push(0);
    want.extend(answer.iter().flat_map(|w| w.to_le_bytes()));
    let (output, _, calls) = run_guest("blake2f_evm_cases", &evm_cases_input(&raws));
    assert_eq!(output, want, "the vectors' and the software's answers");
    assert_eq!(calls, raws.len(), "one BLAKE2B call a valid input");
}
