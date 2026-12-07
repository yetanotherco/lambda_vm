//! An authenticated cap read at a computed index ([`Instr::CapTable`],
//! [`Instr::CapRead`]) and its two lean tables, `LEAN_CAP` and
//! `LEAN_CAP_READ`: a read is looked up as `(tag, index, word)` on
//! `BusId::CapLookup` against the table's rows, each of whose words is bound
//! to its node's cell on `LfmMem`. Round trip, then the forgeries: a word at
//! a wrong index, a table word not bound to its cell (and the mutation that
//! drops the binding), a read through one tree's handle answered from
//! another's, a dropped multiplicity, a padding row's offer (and the mutation
//! that drops its gate).

use crate::tables::types::FE;

use super::builder::{B3Block, B3Cv, Cell, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::edsl::WrapHash;
use super::executor::execute;
use super::word::LfmWord;

/// Tree A's eight nodes, tree B's four.
const A: [u64; 8] = [100, 101, 102, 103, 104, 105, 106, 107];
const B: [u64; 4] = [200, 201, 202, 203];

/// The reads, in program order: `(tree, index)`. Index 5 of A twice (a count
/// of two), index 0 of A (the row a padding row would imitate).
const READS: [(usize, u64); 5] = [(0, 5), (0, 3), (0, 5), (1, 2), (0, 0)];

fn word(v: u64) -> LfmWord {
    [FE::from(v); 4]
}

fn cell(b: &mut LfmBuilder, v: u64) -> Cell {
    b.digest_const(word(v)).as_cell()
}

fn lean_builder() -> LfmBuilder {
    LfmBuilder::new()
        .with_wrap_hash(WrapHash::Blake3)
        .with_b3_lean(true)
}

/// One compression (so the program has lean tables), the two cap tables,
/// and [`READS`], each index from its bits (low first), each read published.
fn program() -> LfmProgram {
    let mut b = lean_builder();
    let block: [Cell; 4] = core::array::from_fn(|i| cell(&mut b, i as u64 + 1));
    b.b3_compress(B3Cv::Iv, B3Block::Lanes(block), 64, 11);
    let a: Vec<Cell> = A.iter().map(|&v| cell(&mut b, v)).collect();
    let bt: Vec<Cell> = B.iter().map(|&v| cell(&mut b, v)).collect();
    let ha = b.cap_table(&a);
    let hb = b.cap_table(&bt);
    for (tree, index) in READS {
        let (handle, nbits) = if tree == 0 { (ha, 3) } else { (hb, 2) };
        let x = b.felt_const(FE::from(index));
        let bits = b.bit_dec(x, nbits);
        let out = b.cap_read(handle, &bits);
        b.public(out);
    }
    compile(b.finish())
}

/// An index past a table's last node has no row: the executor refuses it
/// (and the lookup could not match it).
#[test]
fn a_read_past_the_table_does_not_execute() {
    use super::executor::LfmExecError;
    let mut b = lean_builder();
    let block: [Cell; 4] = core::array::from_fn(|i| cell(&mut b, i as u64 + 1));
    b.b3_compress(B3Cv::Iv, B3Block::Lanes(block), 64, 11);
    let nodes: Vec<Cell> = A[..4].iter().map(|&v| cell(&mut b, v)).collect();
    let h = b.cap_table(&nodes);
    let past = b.felt_const(FE::from(4u64));
    let out = b.cap_read_at(h, past);
    b.public(out);
    let program = compile(b.finish());
    assert!(matches!(
        execute(&program, &[]),
        Err(LfmExecError::CapIndexOutOfRange { tag: 0, index: 4 })
    ));
}

/// The admission validator refuses a cap table in a program with no lean
/// compression (no lean table would prove it), and a cap row whose tag is
/// not its table's ordinal.
#[test]
fn the_validator_refuses_cap_rows_out_of_shape() {
    use super::validator::{LfmViolation, validate};
    let mut b = lean_builder();
    let nodes: Vec<Cell> = A[..2].iter().map(|&v| cell(&mut b, v)).collect();
    let h = b.cap_table(&nodes);
    let x = b.felt_const(FE::one());
    let bits = b.bit_dec(x, 1);
    let out = b.cap_read(h, &bits);
    b.public(out);
    let no_lean = compile(b.finish());
    assert!(matches!(
        validate(&no_lean),
        Err(LfmViolation::CapWithoutLeanTables)
    ));

    let mut program = program();
    validate(&program).expect("admissible");
    // Tree B's first row retagged as tree A's: (0, 0) on two rows.
    program
        .groups
        .cap
        .set(A.len(), super::layout::cap::TAG, FE::zero());
    assert!(matches!(
        validate(&program),
        Err(LfmViolation::MalformedCapRow { row }) if row == A.len()
    ));
}

/// Cap tables are lean rows only: a builder that is not lean refuses one.
#[test]
#[should_panic(expected = "a cap table is a lean table")]
fn a_cap_table_outside_a_lean_program_is_refused_at_emission() {
    let mut b = LfmBuilder::new().with_wrap_hash(WrapHash::Blake3);
    let nodes: Vec<Cell> = A[..2].iter().map(|&v| cell(&mut b, v)).collect();
    b.cap_table(&nodes);
}
