//! Replay the arithmetic calls and collect their word rows.

use executor::arith::{self, ArithmeticCall};

use super::super::{
    arith256::{self, Arith256Operation},
    arith256_div::{self, Arith256DivOperation},
    arith256_wide::{self, Arith256WideOperation},
    bitwise::BitwiseOperation,
    memw_w::{MemwWordRow, MessageKind},
};
use super::{MemoryState, WordRows, vec_heap_bytes};
use crate::Error;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ArithmeticRows {
    pub(super) modular: Vec<Arith256Operation>,
    pub(super) wide: Vec<Arith256WideOperation>,
    pub(super) divide: Vec<Arith256DivOperation>,
    /// The byte swaps (BSWAP64's rows): no memory, one register update each.
    pub(super) bswap: Vec<crate::tables::bswap64::Bswap64Operation>,
}

impl ArithmeticRows {
    pub(super) fn append(&mut self, mut other: Self) {
        self.modular.append(&mut other.modular);
        self.wide.append(&mut other.wide);
        self.divide.append(&mut other.divide);
        self.bswap.append(&mut other.bswap);
    }

    pub(super) fn heap_bytes(&self) -> usize {
        vec_heap_bytes(&self.modular)
            + vec_heap_bytes(&self.wide)
            + vec_heap_bytes(&self.divide)
            + vec_heap_bytes(&self.bswap)
    }
}

/// Read all inputs before replacing any output, as the executor does. When
/// operands alias, each word's token still advances in timestamp order.
pub(super) fn replay(
    kind: ArithmeticCall,
    args: [u64; 4],
    timestamp: u64,
    memory: &mut MemoryState,
    rows: &mut WordRows,
    rest: bool,
    lookups: Option<&mut Vec<BitwiseOperation>>,
) -> Result<(), Error> {
    let name = match kind {
        ArithmeticCall::Modular => arith256::NAME,
        ArithmeticCall::Wide => arith256_wide::NAME,
        ArithmeticCall::Divide => arith256_div::NAME,
    };
    let refuse = |why: &dyn std::fmt::Debug| {
        Error::Prover(format!("{name} at timestamp {timestamp}: {why:?}"))
    };
    let addr = |reg: u8| args[usize::from(reg - 10)];
    let [a0, a1, a2, a3] = args;
    arith::operands_ok([a0, a1, a2]).map_err(|why| refuse(&why))?;
    if kind == ArithmeticCall::Wide {
        arith::operands_ok([a3; 3]).map_err(|why| refuse(&why))?;
    }
    if kind != ArithmeticCall::Modular && a0.abs_diff(a1) < arith::OPERAND_BYTES {
        return Err(refuse(&arith::ArithRefusal::OutputsOverlap(a0, a1)));
    }
    let mut input = [[0; 4]; 4];
    for &(reg, _) in kind.word_operands() {
        input[usize::from(reg - 10)] = std::array::from_fn(|i| {
            super::word_walk::read_word(memory, addr(reg) + 8 * i as u64).0
        });
    }
    if memory.is_missing() {
        return Ok(());
    }
    let emit = |accesses: &[(u64, u64, u64, u64)]| -> Result<(), Error> {
        let mut lookups = lookups;
        for &(address, at, old, new) in accesses {
            let (_, old_ts) = super::word_walk::read_word(memory, address);
            let row = MemwWordRow::new(MessageKind::Access, address, at, old_ts, old, new)
                .map_err(|why| Error::Prover(format!("{name} at timestamp {timestamp}: {why}")))?;
            memory.write_bytes(address, new, 8, at);
            if let Some(out) = lookups.as_deref_mut() {
                out.extend(row.bitwise_ops());
            }
            rows.memw.push(row);
        }
        Ok(())
    };
    match kind {
        ArithmeticCall::Modular => {
            let [x, y, m, _] = input;
            let op = arith::ArithOp::from_register(a3)
                .ok_or_else(|| refuse(&arith::ArithRefusal::UnknownOp(a3)))?;
            let answer = arith::arith256(op, &x, &y, &m).map_err(|why| refuse(&why))?;
            let record = Arith256Operation {
                timestamp,
                addr_x: a0,
                addr_y: a1,
                addr_m: a2,
                call: arith::ArithCall {
                    op,
                    x,
                    y,
                    m,
                    answer,
                },
            };
            emit(&arith256::word_accesses(&record))?;
            if rest {
                rows.arithmetic.modular.push(record);
            }
        }
        ArithmeticCall::Wide => {
            let [c, e, x, y] = input;
            let (lo, hi) = arith::muladd256(&x, &y, &c, &e);
            let record = Arith256WideOperation {
                timestamp,
                addr_c: a0,
                addr_e: a1,
                addr_x: a2,
                addr_y: a3,
                call: arith::WideCall { x, y, c, e, lo, hi },
            };
            emit(&arith256_wide::word_accesses(&record))?;
            if rest {
                rows.arithmetic.wide.push(record);
            }
        }
        ArithmeticCall::Divide => {
            let [hi, lo, m, _] = input;
            let (q, d) = arith::div512(&hi, &lo, &m).map_err(|why| refuse(&why))?;
            let record = Arith256DivOperation {
                timestamp,
                addr_hi: a0,
                addr_lo: a1,
                addr_m: a2,
                call: arith::DivCall { hi, lo, m, q, d },
            };
            emit(&arith256_div::word_accesses(&record))?;
            if rest {
                rows.arithmetic.divide.push(record);
            }
        }
    }
    Ok(())
}
