//! Trace generation from execution logs.
//!
//! This module uses a phased collection approach where each table's operations
//! are collected in explicit phases based on their dependencies.
//!
//! ## Architecture
//!
//! The trace generation follows this dependency graph:
//!
//! ```text
//! PHASE 0: ELF → DECODE, MEMORY_INIT (preprocessed tables)
//! PHASE 1: Logs → CPU ops
//! PHASE 2: CPU ops → MEMW, MEMW_A, MEMW_R, LOAD, LT, Bitwise, KECCAK (with state tracking for MEMW/LOAD/ECALL)
//! PHASE 3: MEMW/MEMW_A → LT ops (timestamp ordering); MEMW_R uses IS_HALFWORD instead
//! PHASE 4: LT, MEMW_A, MEMW_R, KECCAK → Bitwise lookups
//! PHASE 5: Generate all traces (including KECCAK core, KECCAK_RND, KECCAK_RC)
//! ```
//!
//! ## Usage
//!
//! ```ignore
//! use lambda_vm_prover::tables::trace_builder::Traces;
//!
//! let traces = Traces::from_elf_and_logs(&elf, &logs)?;
//! // Use traces.cpus, traces.bitwise, traces.lts, traces.memws, traces.loads
//! ```

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use executor::elf::Elf;
use executor::vm::instruction::decoding::Instruction;
use executor::vm::logs::Log;
use executor::vm::memory::U64HashMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use stark::trace::TraceTable;

use super::bitwise::{self, BitwiseOperation, BitwiseOperationType};
use super::blake3::{self, Blake3Operation};
use super::branch::{self, BranchOperation};
use super::bytewise;
use super::copy;
use super::cpu::{self, CpuOp, CpuOperation};
use super::cpu32;
use super::decode;
use super::decode::DecodeTable;
use super::dvrm::{self, DvrmOperation};
use super::ecdas;
use super::ecrec;
use super::ecsm;
use super::eq;
use super::gpack::TraceForm;
use super::halt;
use super::hint;
use super::is_wh;
use super::keccak::{self, KeccakOperation};
use super::keccak_rc;
use super::keccak_rnd::{self, KeccakRndForm, KeccakRoundOperation};
use super::load::{self, LoadOperation};
use super::local_to_global;
use super::lt::{self, LtOperation};
use super::memw::{self, MemwOperation};
use super::memw_aligned::{self, MemwAlignedOrder};
use super::memw_register::{self, RegRow};
use super::mul::{self, MulOperation};
use super::page::{self, PageConfig};
use super::register::{self, FinalRegisterStateMap, FinalRegisterWordState};
use super::shift::{self, ShiftOperation};
use super::store;
use super::types::{
    GoldilocksExtension, GoldilocksField, dedup_rows, dedup_rows_of, merge_rows_into,
};
use crate::Error;
use crate::paged_mem::{ImageSource, PagedMem};

mod arith_calls;
mod blocks;
#[cfg(test)]
mod bus_net_tests;
mod clock;
mod compact_branch;
mod compact_bytewise;
mod compact_eq;
#[cfg(test)]
mod fused_memory_tests;
#[cfg(test)]
pub(crate) mod in_row_forgery_tests;
#[cfg(test)]
mod keccak256_tests;
pub(crate) mod register_words;
mod word_walk;
#[cfg(test)]
mod word_walk_tests;
pub(crate) use word_walk::WordRows;
#[cfg(test)]
mod direct_count_tests {
    //! The direct counts of LT's and KECCAK's lookups against the lists the
    //! finish built before them, kept here word for word as the reference.
    use super::*;

    fn reference_lt_ops(lt_ops: &[LtOperation]) -> Vec<BitwiseOperation> {
        let mut bitwise_ops = Vec::with_capacity(lt_ops.len() * 8);

        for op in lt_ops {
            // MSB16 lookups for lhs[2] and rhs[2]
            let lhs_2 = ((op.lhs >> 48) & 0xFFFF) as u16;
            let rhs_2 = ((op.rhs >> 48) & 0xFFFF) as u16;

            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::Msb16,
                (lhs_2 & 0xFF) as u8,
                (lhs_2 >> 8) as u8,
            ));
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::Msb16,
                (rhs_2 & 0xFF) as u8,
                (rhs_2 >> 8) as u8,
            ));

            // IS_HALFWORD lookups for lhs_sub_rhs[0..4]
            let lhs_sub_rhs = op.lhs.wrapping_sub(op.rhs);
            for shift in [0, 16, 32, 48] {
                let half = ((lhs_sub_rhs >> shift) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    (half & 0xFF) as u8,
                    (half >> 8) as u8,
                ));
            }

            // IS_HALFWORD lookups for lhs[1] and rhs[1]
            let lhs_1 = ((op.lhs >> 32) & 0xFFFF) as u16;
            let rhs_1 = ((op.rhs >> 32) & 0xFFFF) as u16;
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (lhs_1 & 0xFF) as u8,
                (lhs_1 >> 8) as u8,
            ));
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (rhs_1 & 0xFF) as u8,
                (rhs_1 >> 8) as u8,
            ));
        }

        bitwise_ops
    }

    #[allow(clippy::needless_range_loop)]
    fn reference_keccak(keccak_ops: &[KeccakOperation]) -> Vec<BitwiseOperation> {
        use executor::vm::instruction::execution::{KECCAK_RC, KECCAK_RHO};

        let mut ops = Vec::new();

        for kop in keccak_ops {
            let state_addr = kop.state_addr;

            ops.push(BitwiseOperation::byte_op(
                BitwiseOperationType::ByteAluAnd,
                (state_addr & 0xFF) as u8,
                7,
            ));

            // Range-check addr bytes (paired with the ARE_BYTES sends in
            // keccak::bus_interactions): without this the field-element value of
            // the addr_lo / addr_hi linear combinations is unconstrained per byte.
            // 4 paired ops matching the (addr[2i], addr[2i+1]) sender pairing.
            for i in 0..4 {
                let lo = ((state_addr >> (2 * i * 8)) & 0xFF) as u8;
                let hi = ((state_addr >> ((2 * i + 1) * 8)) & 0xFF) as u8;
                ops.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::AreBytes,
                    lo,
                    hi,
                ));
            }

            // IS_HALF for state_ptr half_lo (25 per call). The top 48 bits go to
            // IS_WH through `IS_WHH`; that table counts its own checks.
            for lane_idx in 0..25 {
                let ptr = state_addr
                    .checked_add(lane_idx as u64 * 8)
                    .expect("keccak state address range must be validated by the executor");
                let half = (ptr & 0xFFFF) as u16;
                ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    (half & 0xFF) as u8,
                    ((half >> 8) & 0xFF) as u8,
                ));
            }

            // Replay keccak round computation to extract bitwise lookups
            let mut state = kop.input;
            for round in 0..24 {
                // --- theta: Cxz chain BYTE_ALU[XOR] (160) ---
                let mut cxz = [[[0u8; 8]; 4]; 5];
                for x in 0..5 {
                    for b in 0..8 {
                        let v0 = ((state[x] >> (b * 8)) & 0xFF) as u8;
                        let v1 = ((state[x + 5] >> (b * 8)) & 0xFF) as u8;
                        cxz[x][0][b] = v0 ^ v1;
                        ops.push(BitwiseOperation::byte_op(
                            BitwiseOperationType::ByteAluXor,
                            v0,
                            v1,
                        ));
                    }
                    for stage in 1..4usize {
                        let y = stage + 1;
                        for b in 0..8 {
                            let prev = cxz[x][stage - 1][b];
                            let sv = ((state[x + 5 * y] >> (b * 8)) & 0xFF) as u8;
                            cxz[x][stage][b] = prev ^ sv;
                            ops.push(BitwiseOperation::byte_op(
                                BitwiseOperationType::ByteAluXor,
                                prev,
                                sv,
                            ));
                        }
                    }
                }

                // theta: ARE_BYTES on Cxz_left (20 pairs). The rotate-by-1 shift is
                // enforced by the keccak_rnd inline μ-gated identity, so no HWSL
                // lookup is emitted here. Cxz_right is range-checked via IS_BIT
                // polynomial constraints on the keccak_rnd chip (spec d75944ee).
                let mut rotated_c = [[0u8; 8]; 5];
                for x in 0..5 {
                    let c = cxz[x][3];
                    for hw in 0..4 {
                        let halfword = (c[hw * 2] as u16) | ((c[hw * 2 + 1] as u16) << 8);
                        let shifted = halfword << 1; // u16 wraps
                        // ARE_BYTES for cxz_left bytes: paired (low, high) of the halfword,
                        // matching `(cxz_left[x][2i], cxz_left[x][2i+1])` sender pairing.
                        ops.push(BitwiseOperation::byte_op(
                            BitwiseOperationType::AreBytes,
                            (shifted & 0xFF) as u8,
                            ((shifted >> 8) & 0xFF) as u8,
                        ));
                    }
                    // Reconstruct rotated_c using the bit-typed Cxz_right.
                    let mut left_bytes = [0u8; 8];
                    let mut right_bits = [0u8; 4];
                    for hw in 0..4 {
                        let halfword = (c[hw * 2] as u16) | ((c[hw * 2 + 1] as u16) << 8);
                        let shifted = halfword << 1;
                        left_bytes[hw * 2] = (shifted & 0xFF) as u8;
                        left_bytes[hw * 2 + 1] = ((shifted >> 8) & 0xFF) as u8;
                        right_bits[hw] = (halfword >> 15) as u8;
                    }
                    for b in 0usize..8 {
                        let right_contribution = if b.is_multiple_of(2) {
                            right_bits[(b / 2 + 3) % 4]
                        } else {
                            0
                        };
                        rotated_c[x][b] = left_bytes[b].wrapping_add(right_contribution);
                    }
                }

                // theta: Dxz BYTE_ALU[XOR] (40)
                let mut d_bytes = [[0u8; 8]; 5];
                for x in 0..5 {
                    for b in 0..8 {
                        let a = cxz[(x + 4) % 5][3][b];
                        let rb = rotated_c[(x + 1) % 5][b];
                        d_bytes[x][b] = a ^ rb;
                        ops.push(BitwiseOperation::byte_op(
                            BitwiseOperationType::ByteAluXor,
                            a,
                            rb,
                        ));
                    }
                }

                // theta final: BYTE_ALU[XOR] (200)
                let mut theta_lanes = [0u64; 25];
                for x in 0..5 {
                    for y in 0..5 {
                        let lane = state[x + 5 * y];
                        let mut d_lane = 0u64;
                        for b in 0..8 {
                            d_lane |= (d_bytes[x][b] as u64) << (b * 8);
                        }
                        theta_lanes[x + 5 * y] = lane ^ d_lane;
                        for b in 0..8 {
                            let s = ((lane >> (b * 8)) & 0xFF) as u8;
                            ops.push(BitwiseOperation::byte_op(
                                BitwiseOperationType::ByteAluXor,
                                s,
                                d_bytes[x][b],
                            ));
                        }
                    }
                }

                // rho: ARE_BYTES (200 pairs). The per-lane shift is enforced by the
                // keccak_rnd inline μ-gated identities, so no HWSL lookup is emitted.
                for x in 0..5 {
                    for y in 0..5 {
                        let rho_offset = KECCAK_RHO[x][y] as usize;
                        let rnc_val = (rho_offset % 16) as u8;
                        let theta_lane = theta_lanes[x + 5 * y];
                        for hw in 0..4 {
                            let halfword = ((theta_lane >> (hw * 16)) & 0xFFFF) as u16;
                            let (shifted, carry) = if rnc_val == 0 {
                                (halfword, 0u16)
                            } else {
                                (halfword << rnc_val, halfword >> (16 - rnc_val))
                            };
                            // ARE_BYTES paired as (rot_left[b], rot_right[b]) for
                            // each byte of the halfword, matching the sender pairing
                            // in keccak_rnd::bus_interactions.
                            ops.push(BitwiseOperation::byte_op(
                                BitwiseOperationType::AreBytes,
                                (shifted & 0xFF) as u8,
                                (carry & 0xFF) as u8,
                            ));
                            ops.push(BitwiseOperation::byte_op(
                                BitwiseOperationType::AreBytes,
                                ((shifted >> 8) & 0xFF) as u8,
                                ((carry >> 8) & 0xFF) as u8,
                            ));
                        }
                    }
                }

                // pi: compute pi_lanes
                let mut pi_lanes = [0u64; 25];
                for x in 0..5 {
                    for y in 0..5 {
                        let rotated = theta_lanes[x + 5 * y].rotate_left(KECCAK_RHO[x][y]);
                        let dst_x = y;
                        let dst_y = (2 * x + 3 * y) % 5;
                        pi_lanes[dst_x + 5 * dst_y] = rotated;
                    }
                }

                // chi: BYTE_ALU[AND] (200) + BYTE_ALU[XOR] (200)
                let mut chi_lanes = [0u64; 25];
                for x in 0..5 {
                    for y in 0..5 {
                        let not_next = !pi_lanes[(x + 1) % 5 + 5 * y];
                        let next2 = pi_lanes[(x + 2) % 5 + 5 * y];
                        let and_val = not_next & next2;
                        chi_lanes[x + 5 * y] = pi_lanes[x + 5 * y] ^ and_val;
                        for b in 0..8 {
                            let not_byte = ((not_next >> (b * 8)) & 0xFF) as u8;
                            let n2_byte = ((next2 >> (b * 8)) & 0xFF) as u8;
                            ops.push(BitwiseOperation::byte_op(
                                BitwiseOperationType::ByteAluAnd,
                                not_byte,
                                n2_byte,
                            ));
                            let pi_byte = ((pi_lanes[x + 5 * y] >> (b * 8)) & 0xFF) as u8;
                            let and_byte = ((and_val >> (b * 8)) & 0xFF) as u8;
                            ops.push(BitwiseOperation::byte_op(
                                BitwiseOperationType::ByteAluXor,
                                pi_byte,
                                and_byte,
                            ));
                        }
                    }
                }

                // iota: BYTE_ALU[XOR] (8)
                let rc_val = KECCAK_RC[round];
                for b in 0..8 {
                    let chi_byte = ((chi_lanes[0] >> (b * 8)) & 0xFF) as u8;
                    let rc_byte = ((rc_val >> (b * 8)) & 0xFF) as u8;
                    ops.push(BitwiseOperation::byte_op(
                        BitwiseOperationType::ByteAluXor,
                        chi_byte,
                        rc_byte,
                    ));
                }

                // Update state
                chi_lanes[0] ^= rc_val;
                state = chi_lanes;
            }
        }

        ops
    }

    /// A splitmix stream for the inputs.
    fn mix(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// ★ At the finish's slice (2^20 ops), LT's lookups counted straight into
    /// the histogram are the reference lists', and so are the lists the
    /// finish still builds on the rollback.
    #[test]
    fn lt_lookups_counted_directly_are_the_lists() {
        let mut x = 7u64;
        let edge = [
            0u64,
            1,
            0xFFFF,
            0x1_0000,
            u64::MAX,
            1 << 63,
            0xFFFF_0000_FFFF_0000,
        ];
        let ops: Vec<LtOperation> = (0..1usize << 20)
            .map(|k| {
                let (a, b) = if k < edge.len() * edge.len() {
                    (edge[k % edge.len()], edge[k / edge.len()])
                } else {
                    (mix(&mut x), mix(&mut x) >> (k % 64))
                };
                LtOperation::new_with_invert(a, b, k % 3 == 0, k % 5 == 0)
            })
            .collect();
        let mut want = bitwise::BitwiseHistogram::new();
        want.add_ops(&reference_lt_ops(&ops));
        let mut direct = bitwise::BitwiseHistogram::new();
        count_bitwise_from_lt_ops(&ops, &mut direct);
        assert!(direct == want, "LT counted directly");
        let mut lists = bitwise::BitwiseHistogram::new();
        lists.add_ops(&collect_bitwise_from_lt_ops(&ops));
        assert!(lists == want, "LT's lists");
    }

    /// ★ At the finish's slice (2^11 permutations), KECCAK's lookups counted
    /// straight into the histogram are the reference lists' (every round of
    /// every permutation replayed), and so are the rollback's lists.
    #[test]
    fn keccak_lookups_counted_directly_are_the_lists() {
        let mut x = 11u64;
        let ops: Vec<KeccakOperation> = (0..1usize << 11)
            .map(|k| {
                let mut input = [0u64; 25];
                for lane in input.iter_mut() {
                    *lane = if k == 0 { 0 } else { mix(&mut x) };
                }
                KeccakOperation {
                    timestamp: k as u64,
                    state_addr: (mix(&mut x) >> 2) & !7,
                    input,
                    output: [0; 25],
                    sponge: None,
                }
            })
            .collect();
        let mut want = bitwise::BitwiseHistogram::new();
        want.add_ops(&reference_keccak(&ops));
        let mut direct = bitwise::BitwiseHistogram::new();
        count_bitwise_from_keccak(&ops, &mut direct);
        assert!(direct == want, "KECCAK counted directly");
        let mut lists = bitwise::BitwiseHistogram::new();
        lists.add_ops(&collect_bitwise_from_keccak(&ops));
        assert!(lists == want, "KECCAK's lists");
    }
}

#[cfg(test)]
mod row_count_tests {
    use super::*;
    use crate::tables::types::{MU_MAX, alu_op};

    /// A list as the finish keeps it: one block of `ops`.
    fn one_block<T>(ops: &[T]) -> Segmented<'_, T> {
        Segmented {
            parts: vec![Part::Ops(ops)],
        }
    }

    /// `n` ops from `make(i)` over a few hundred distinct values, each repeated
    /// so that counts land on and around [`MU_MAX`] and its multiples.
    fn skewed<T>(n: usize, mut make: impl FnMut(u64) -> T) -> Vec<T> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut out = Vec::with_capacity(n);
        let repeats = [1usize, 2, 254, 255, 256, 509, 510, 511, 600];
        let mut k = 0u64;
        while out.len() < n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let times = repeats[(x % repeats.len() as u64) as usize];
            for _ in 0..times.min(n - out.len()) {
                out.push(make(k));
            }
            k += 1;
        }
        // Interleave so a chunk's repeats are not all adjacent.
        let len = out.len();
        for i in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.swap(i, (x % len as u64) as usize);
        }
        out
    }

    /// ★ Counted on the pool, chunk by chunk with no lists, the per-row
    /// lookups of LT, BRANCH and BYTEWISE are the multiplicities the lists
    /// fold into the histogram: counts on, below and past μ's split at
    /// 255 (several rows of one op), every chunk's padding rows, BRANCH's next
    /// pc byte, at chunk sizes that leave a short last chunk.
    #[test]
    fn the_per_row_lookups_counted_on_the_pool_are_the_lists() {
        assert_eq!(MU_MAX, 255);
        for (n, rows) in [
            (0usize, 64usize),
            (5, 64),
            (3_000, 64),
            (40_000, 1 << 12),
            (70_000, 1 << 15),
        ] {
            let lt = skewed(n, |k| {
                LtOperation::new_with_invert(k.wrapping_mul(3), k ^ 0x55, k % 3 == 0, k % 5 == 0)
            });
            let branch = skewed(n, |k| {
                BranchOperation::new(
                    0x1000 + 4 * (k % 97),
                    k.wrapping_mul(0x1_0004),
                    k << 9,
                    k % 2 == 1,
                )
            });
            let ops = [alu_op::AND, alu_op::OR, alu_op::XOR];
            let bytewise = skewed(n, |k| {
                bytewise::BytewiseOperation::new(k & 0xFF, (k >> 3) & 0xFF, ops[(k % 3) as usize])
            });
            let max_rows = crate::tables::MaxRowsConfig::uniform(rows);
            let (lt_s, branch_s, bytewise_s) =
                (one_block(&lt), one_block(&branch), one_block(&bytewise));
            let mut lists = bitwise::BitwiseHistogram::new();
            for (start, end) in list_chunks(lt.len(), max_rows.lt) {
                lists.add_ops(&lt_row_lookups(lt_s.range(start, end).iter()));
            }
            for (start, end) in list_chunks(branch.len(), max_rows.branch) {
                lists.add_ops(&branch_row_lookups(&branch_s.range(start, end)));
            }
            for (start, end) in list_chunks(bytewise.len(), max_rows.bytewise) {
                lists.add_ops(&bytewise_row_lookups(&bytewise_s.range(start, end)));
            }
            for by in [RowCount::Map, RowCount::Parts] {
                let mut counted = bitwise::BitwiseHistogram::new();
                count_row_lookups(&lt_s, &None, &branch_s, &bytewise_s, &max_rows, by)
                    .bump_into(&mut counted);
                assert!(counted == lists, "{n} ops, {rows} a chunk, {by:?}");
            }
        }
    }

    /// The same over lists the finish keeps in several segments, LT's middle
    /// one compact: chunks within a segment, across segments and inside the
    /// compact one are counted from slices, never copied whole, and still give
    /// the lists' multiplicities. Each map is reserved for the chunk's distinct
    /// ops, never more than for its length, and LT's chunks note the copies
    /// `range` would have made.
    #[test]
    fn the_per_row_lookups_over_split_and_compact_lists_are_the_lists() {
        for (n, rows) in [(3_000usize, 64usize), (40_000, 1 << 12), (70_000, 1 << 15)] {
            // Compact LT ops are unsigned and not inverted (MEMW's checks).
            let lt = skewed(n, |k| LtOperation::new(k.wrapping_mul(3), k ^ 0x55, false));
            let branch = skewed(n, |k| {
                BranchOperation::new(
                    0x1000 + 4 * (k % 97),
                    k.wrapping_mul(0x1_0004),
                    k << 9,
                    k % 2 == 1,
                )
            });
            let ops = [alu_op::AND, alu_op::OR, alu_op::XOR];
            let bytewise = skewed(n, |k| {
                bytewise::BytewiseOperation::new(k & 0xFF, (k >> 3) & 0xFF, ops[(k % 3) as usize])
            });
            let (a, b) = (n / 3, 2 * n / 3 + 17);
            let mut compact = CompactLt::default();
            compact.extend(&lt[a..b]);
            let lt_s = Segmented {
                parts: vec![
                    Part::Ops(&lt[..a]),
                    Part::Compact(&compact),
                    Part::Ops(&lt[b..]),
                ],
            };
            let branch_s = Segmented {
                parts: vec![Part::Ops(&branch[..a]), Part::Ops(&branch[a..])],
            };
            let bytewise_s = Segmented {
                parts: vec![Part::Ops(&bytewise[..b]), Part::Ops(&bytewise[b..])],
            };
            let max_rows = crate::tables::MaxRowsConfig::uniform(rows);
            let mut lists = bitwise::BitwiseHistogram::new();
            for (start, end) in list_chunks(lt.len(), max_rows.lt) {
                lists.add_ops(&lt_row_lookups(lt_s.range(start, end).iter()));
            }
            for (start, end) in list_chunks(branch.len(), max_rows.branch) {
                lists.add_ops(&branch_row_lookups(&branch_s.range(start, end)));
            }
            for (start, end) in list_chunks(bytewise.len(), max_rows.bytewise) {
                lists.add_ops(&bytewise_row_lookups(&bytewise_s.range(start, end)));
            }
            let counts = count_row_lookups(
                &lt_s,
                &None,
                &branch_s,
                &bytewise_s,
                &max_rows,
                RowCount::Map,
            );
            let mut counted = bitwise::BitwiseHistogram::new();
            counts.bump_into(&mut counted);
            assert!(counted == lists, "{n} ops, {rows} a chunk");
            for (k, scan) in counts.scans.iter().enumerate() {
                assert_eq!(scan.ops, n, "kind {k}");
                assert!(
                    scan.reserved <= scan.by_length,
                    "kind {k}: reserved {} by length {} ({} chunks, {} distinct)",
                    scan.reserved,
                    scan.by_length,
                    scan.chunks,
                    scan.distinct
                );
                assert!(scan.distinct <= scan.ops, "kind {k}");
                // Chunks of a few dozen ops hold a handful of distinct ones, where
                // one op is many percent; read the estimate's miss on larger ones.
                if rows >= 1 << 12 {
                    assert!(scan.miss <= 0.05, "kind {k}: missed by {:.3}", scan.miss);
                    // A few hundred repeats an op: the maps hold a sliver of
                    // what reserving whole chunks would.
                    assert!(
                        scan.reserved * 4 <= scan.by_length,
                        "kind {k}: reserved {} against {} by length",
                        scan.reserved,
                        scan.by_length
                    );
                }
            }
            assert!(
                counts.scans[0].copies > 0,
                "LT's compact chunks would have been copied"
            );
            assert!(counts.line().starts_with("BLOCK P4 ROWS: LT "));
            // By parts: the same multiplicities and distinct ops, never more
            // bytes than a whole chunk's map.
            let parts = count_row_lookups(
                &lt_s,
                &None,
                &branch_s,
                &bytewise_s,
                &max_rows,
                RowCount::Parts,
            );
            let mut by_parts = bitwise::BitwiseHistogram::new();
            parts.bump_into(&mut by_parts);
            assert!(by_parts == lists, "{n} ops, {rows} a chunk, by parts");
            for (k, (map, part)) in counts.scans.iter().zip(&parts.scans).enumerate() {
                assert_eq!(
                    (part.ops, part.distinct, part.parted, map.parted),
                    (map.ops, map.distinct, part.chunks, 0),
                    "kind {k}"
                );
                assert!(part.reserved <= part.by_length, "kind {k}");
            }
            assert!(parts.line().contains("counted by 64 parts a chunk"));
        }
    }

    /// ★ At a block's chunk size (2^21 ops a chunk, LT's about half of them
    /// distinct as on a block), counting by parts gives each family the one
    /// map's multiplicities and distinct ops, and the parts share the ops
    /// evenly: no part holds twice its share.
    #[test]
    fn counted_by_parts_a_real_sized_chunk_is_the_one_maps() {
        let n = 1usize << 21;
        let pick =
            |k: usize, distinct: usize| (k as u64).wrapping_mul(0x9e37_79b9) % distinct as u64;
        let lt: Vec<LtOperation> = (0..n)
            .map(|k| {
                let v = pick(k, n * 47 / 100);
                LtOperation::new_with_invert(
                    v.wrapping_mul(0x1_0001),
                    v >> 3,
                    v % 3 == 0,
                    v % 7 == 0,
                )
            })
            .collect();
        let branch: Vec<BranchOperation> = (0..n)
            .map(|k| {
                let v = pick(k, n / 20);
                BranchOperation::new(
                    0x1000 + 4 * (v % 4099),
                    v.wrapping_mul(0x1_0004),
                    v << 9,
                    v % 2 == 1,
                )
            })
            .collect();
        let ops = [alu_op::AND, alu_op::OR, alu_op::XOR];
        let bytewise: Vec<bytewise::BytewiseOperation> = (0..n)
            .map(|k| {
                let v = pick(k, n / 5);
                bytewise::BytewiseOperation::new(v & 0xFF, (v >> 8) & 0xFF, ops[(v % 3) as usize])
            })
            .collect();
        let max_rows = crate::tables::MaxRowsConfig::uniform(n);
        let (lt_s, branch_s, bytewise_s) =
            (one_block(&lt), one_block(&branch), one_block(&bytewise));
        let map = count_row_lookups(
            &lt_s,
            &None,
            &branch_s,
            &bytewise_s,
            &max_rows,
            RowCount::Map,
        );
        let parts = count_row_lookups(
            &lt_s,
            &None,
            &branch_s,
            &bytewise_s,
            &max_rows,
            RowCount::Parts,
        );
        let (mut a, mut b) = (
            bitwise::BitwiseHistogram::new(),
            bitwise::BitwiseHistogram::new(),
        );
        map.bump_into(&mut a);
        parts.bump_into(&mut b);
        assert!(a == b, "by parts the multiplicities moved");
        for (k, (m, p)) in map.scans.iter().zip(&parts.scans).enumerate() {
            assert_eq!(
                (p.chunks, p.ops, p.distinct),
                (m.chunks, m.ops, m.distinct),
                "kind {k}"
            );
        }
        // Each count ran the way it was asked to, and by parts LT's chunk
        // held less than its one map (every op copied once, a small map).
        for (k, (m, p)) in map.scans.iter().zip(&parts.scans).enumerate() {
            assert_eq!((m.parted, p.parted), (0, p.chunks), "kind {k}");
        }
        assert!(parts.scans[0].reserved < map.scans[0].reserved);
        assert!(parts.line().contains("counted by 64 parts a chunk"));
        assert!(map.line().contains("counted by one map a chunk"));
        assert!(
            map.scans[0].distinct * 2 > n * 9 / 10,
            "LT about half distinct"
        );
        let mut sizes = vec![0usize; 1 << ROW_PARTS_LOG2];
        for op in &lt {
            sizes[row_part(op)] += 1;
        }
        let share = n >> ROW_PARTS_LOG2;
        assert!(
            sizes.iter().all(|&s| s < 2 * share && s > share / 2),
            "parts uneven: {:?} to {:?}",
            sizes.iter().min(),
            sizes.iter().max()
        );
    }

    /// A list's ops handed over a slice at a time are the ops `range` gives,
    /// over in-memory and compact segments, within and across them, at any
    /// block size; the flag says when `range` copies (a range that spans
    /// segments or lies in a compact one).
    #[test]
    fn a_chunk_read_a_slice_at_a_time_is_its_range() {
        let lt: Vec<LtOperation> = (0..10_000u64)
            .map(|k| LtOperation::new(k.wrapping_mul(7), k ^ 0x3c, false))
            .collect();
        let mut compact = CompactLt::default();
        compact.extend(&lt[3_000..7_000]);
        let list = Segmented {
            parts: vec![
                Part::Ops(&lt[..3_000]),
                Part::Compact(&compact),
                Part::Ops(&lt[7_000..]),
            ],
        };
        for (start, end) in [
            (0usize, 0usize),
            (10, 2_000),
            (2_500, 3_500),
            (3_100, 6_900),
            (6_000, 9_000),
            (0, 10_000),
            (7_000, 10_000),
        ] {
            for block in [1usize, 7, 4_096, 1 << 16] {
                let mut got = Vec::new();
                let copied =
                    list.for_each_slice(start, end, block, &mut |ops| got.extend_from_slice(ops));
                let want = list.range(start, end);
                assert!(got == want.as_ref(), "{start}..{end} at {block}");
                assert_eq!(
                    copied,
                    matches!(want, std::borrow::Cow::Owned(_)),
                    "{start}..{end} at {block}"
                );
            }
        }
    }

    /// The distinct-op estimate stays within 2 % (or 2 ops) of the count, and
    /// never above the ops, from all-equal to all-distinct chunks.
    #[test]
    fn the_distinct_estimate_is_close_and_never_above_the_ops() {
        for (n, d) in [
            (0usize, 1usize),
            (1, 1),
            (100, 1),
            (1_000, 10),
            (5_000, 3_000),
            (1 << 16, 1 << 12),
            (1 << 16, 1 << 16),
            (100_000, 99_000),
        ] {
            let ops: Vec<u64> = (0..n)
                .map(|i| ((i % d) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .collect();
            let visit = |f: &mut Slices<'_, u64>| f(&ops);
            let estimate = distinct_estimate(&visit, n);
            let truth = d.min(n);
            assert!(estimate <= n, "{n} ops: {estimate}");
            let off = estimate.abs_diff(truth);
            assert!(
                off <= 2 || off as f64 <= 0.02 * truth as f64,
                "{n} ops, {truth} distinct: estimated {estimate}"
            );
        }
    }
}

/// ★ BITWISE's lookups from a table's rows ([`count_lt_table_lookups`] and
/// its BRANCH and BYTEWISE twins) are the lookups of the table's ops: per op
/// and per row, padding included, cell by cell, for chunks with no op, one op,
/// rows exactly a power of two, rows padded, ops repeated past [`MU_MAX`]
/// (split rows), and a block's chunk size.
#[cfg(test)]
mod table_count_tests {
    use super::*;
    use crate::tables::types::{MU_MAX, alu_op, dedup_rows};

    /// The histogram of what `count` puts in a plane.
    fn from_plane(count: impl FnOnce(&mut bitwise::BitwisePlane)) -> bitwise::BitwiseHistogram {
        let mut plane = bitwise::BitwisePlane::new();
        count(&mut plane);
        let mut h = bitwise::BitwiseHistogram::new();
        h.merge_plane(&plane);
        h
    }

    /// Chunks of ops from `op(v)`: none, one, four distinct values (four
    /// rows, no padding), five (padded to eight), one value 300 and 600
    /// times (rows split at `MU_MAX`), and 5,000 ops over 37 values.
    fn chunks<T: Clone>(op: impl Fn(u64) -> T) -> Vec<(String, Vec<T>)> {
        let repeat = |v: u64, n: usize| std::iter::repeat_n(op(v), n).collect::<Vec<_>>();
        vec![
            ("none".into(), Vec::new()),
            ("one".into(), vec![op(3)]),
            ("four rows".into(), (0..4).map(&op).collect()),
            ("five rows".into(), (0..5).map(&op).collect()),
            ("300 of one".into(), repeat(9, 300)),
            ("600 of one, two more".into(), {
                let mut ops = repeat(11, 600);
                ops.extend([op(1), op(2)]);
                ops
            }),
            (
                "5000 over 37".into(),
                (0..5000u64)
                    .map(|k| op(k.wrapping_mul(0x9e37) % 37))
                    .collect(),
            ),
        ]
    }

    fn lt_op(v: u64) -> LtOperation {
        LtOperation::new_with_invert(
            v.wrapping_mul(0x1_0001_0003),
            (v << 47) ^ 0xFFFF_0000_0000,
            v.is_multiple_of(3),
            v.is_multiple_of(5),
        )
    }

    fn branch_op(v: u64) -> BranchOperation {
        BranchOperation::new(
            0x1000 + 4 * v,
            v.wrapping_mul(0x1_0004),
            v << 33,
            v % 2 == 1,
        )
    }

    fn bytewise_op(v: u64) -> bytewise::BytewiseOperation {
        let ops = [alu_op::AND, alu_op::OR, alu_op::XOR];
        bytewise::BytewiseOperation::new(v.wrapping_mul(0x0101_0307), !v, ops[(v % 3) as usize])
    }

    fn lt_want(ops: &[LtOperation]) -> bitwise::BitwiseHistogram {
        let mut h = bitwise::BitwiseHistogram::new();
        h.add_ops(&collect_bitwise_from_lt_ops(ops));
        h.add_ops(&lt_row_lookups(ops.iter()));
        h
    }

    fn branch_want(ops: &[BranchOperation]) -> bitwise::BitwiseHistogram {
        let mut h = bitwise::BitwiseHistogram::new();
        h.add_ops(&collect_bitwise_from_branch_ops(ops));
        h.add_ops(&branch_row_lookups(ops));
        h
    }

    fn bytewise_want(ops: &[bytewise::BytewiseOperation]) -> bitwise::BitwiseHistogram {
        let mut h = bitwise::BitwiseHistogram::new();
        for op in ops {
            h.add_ops(&op.collect_bitwise_ops());
        }
        h.add_ops(&bytewise_row_lookups(ops));
        h
    }

    #[test]
    fn the_lookups_from_a_tables_rows_are_its_ops() {
        const { assert!(MU_MAX < 300, "a value 300 times spans rows") };
        for (what, ops) in chunks(lt_op) {
            let got = from_plane(|p| count_lt_table_lookups(&dedup_rows(&ops), p));
            assert!(got == lt_want(&ops), "LT, {what}");
        }
        for (what, ops) in chunks(branch_op) {
            let got = from_plane(|p| count_branch_table_lookups(&dedup_rows(&ops), p));
            assert!(got == branch_want(&ops), "BRANCH, {what}");
        }
        for (what, ops) in chunks(bytewise_op) {
            let got = from_plane(|p| count_bytewise_table_lookups(&dedup_rows(&ops), p));
            assert!(got == bytewise_want(&ops), "BYTEWISE, {what}");
        }
    }

    /// At a block's chunk size (2^21 ops, LT's about half distinct as on a
    /// block, BRANCH's a twentieth, BYTEWISE's a fifth).
    #[test]
    fn the_lookups_from_a_real_sized_tables_rows_are_its_ops() {
        let n = 1usize << 21;
        let pick =
            |k: usize, distinct: usize| (k as u64).wrapping_mul(0x9e37_79b9) % distinct as u64;
        let lt: Vec<LtOperation> = (0..n).map(|k| lt_op(pick(k, n * 47 / 100))).collect();
        let got = from_plane(|p| count_lt_table_lookups(&dedup_rows(&lt), p));
        assert!(got == lt_want(&lt), "LT");
        drop(lt);
        let branch: Vec<BranchOperation> = (0..n).map(|k| branch_op(pick(k, n / 20))).collect();
        let got = from_plane(|p| count_branch_table_lookups(&dedup_rows(&branch), p));
        assert!(got == branch_want(&branch), "BRANCH");
        drop(branch);
        let bytewise: Vec<bytewise::BytewiseOperation> =
            (0..n).map(|k| bytewise_op(pick(k, n / 5))).collect();
        let got = from_plane(|p| count_bytewise_table_lookups(&dedup_rows(&bytewise), p));
        assert!(got == bytewise_want(&bytewise), "BYTEWISE");
    }

    /// A plane keeps a lookup off its `z = 0` cells aside, and adds it as the
    /// histogram would.
    #[test]
    fn a_plane_keeps_the_lookups_past_z_0() {
        let shift = BitwiseOperation::shift_op(BitwiseOperationType::Hwsl, 7, 9, 5);
        let byte = BitwiseOperation::byte_op(BitwiseOperationType::ByteAluXor, 7, 9);
        let got = from_plane(|p| {
            p.bump_n(shift, 3);
            p.bump_n(byte, 2);
        });
        let mut want = bitwise::BitwiseHistogram::new();
        want.bump_n(shift, 3);
        want.bump_n(byte, 2);
        assert!(got == want);
    }
}

#[cfg(test)]
mod cut_padding_tests;
mod delta;
#[cfg(feature = "parallel")]
pub mod estimate;
mod finish;
pub mod finish_early;
#[cfg(test)]
mod finish_oracle;
#[cfg(test)]
mod finish_tests;
pub(crate) mod gate;
pub mod host_hoist;
#[cfg(test)]
mod host_hoist_tests;
#[cfg(test)]
mod lean_walk_tests;
#[cfg(test)]
mod lt_merge_tests;
pub mod walk_cuts;
mod windowed;
use blocks::{BlockVec, block_len};
use compact_branch::CompactBranch;
use compact_bytewise::CompactBytewise;
use compact_eq::CompactEq;
#[cfg(feature = "parallel")]
pub(crate) use finish::BitwiseWitness;
#[cfg(feature = "parallel")]
pub(crate) use finish::hand_on_order_first;
pub(crate) use finish::{
    BitwiseSlot, Emitted, RegenFamily, RegenJob, RestHeader, RestRegen, RowsNote, UnitRows,
    rows_misses,
};
pub use finish_early::FinishEarly;
pub use host_hoist::HostHoist;
pub use walk_cuts::WalkCuts;
#[cfg(test)]
pub(crate) use windowed::DECODE_TRACE_DELAY;
pub use windowed::{
    Accumulator, CardFillStamps, ChunkJob, CountThreadStamps, RecordsRoom, RegenBuilder,
    RowFamilies, SetupStamps, StreamTable, StreamedChunk, WalkedWindow, Walker, WindowStamps,
    WindowedTraceBuilder, exec_pad_probe, pad_write,
};
#[cfg(feature = "parallel")]
pub(crate) use windowed::{DeferredChunk, head_log, keccak_rnd_arrivals, parallel};
#[cfg(feature = "parallel")]
pub(crate) use windowed::{RestSink, RowsSink};

// =============================================================================
// Memory and Register State Tracking
// =============================================================================

/// Memory cell state: (value_byte, last_write_timestamp)
type MemoryCell = (u8, u64);

/// Register state: (value, last_write_timestamp)
type RegisterCell = (u64, u64);

/// Memory state tracker for generating MEMW/LOAD traces.
struct MemoryState {
    /// Per byte-address `(value, timestamp)`, as a dense per-page store. This is
    /// the hot structure — `read_byte`/`write_byte` hit it on every memory access
    /// during the replay, and it's rebuilt each epoch — so a per-page array (small
    /// page-map lookup + dense indexing, no per-cell hashing or rehash-on-grow)
    /// is both lighter and faster than a per-cell `HashMap`.
    cells: PagedMem<MemoryCell>,
    /// Lean accesses ([`WalkLean::memory`]): a multi-byte access inside one
    /// page finds the page once, and the last page found is remembered (`hot`).
    /// The cells read and written are the same.
    lean: bool,
    /// `(page base, page index)` of the last page a lean access found, or
    /// [`NO_PAGE`]. While `lean`, every page allocation goes through
    /// [`Self::page_or_insert`], which leaves the page it allocated here, so an
    /// index here is never one an allocation moved.
    hot: (u64, usize),
    /// Set when a read finds an [`ABSENT`] timestamp. Only a window's state
    /// holds such cells (the bytes its entries did not seed), so a run walked
    /// whole never sets it.
    missing: AtomicBool,
    /// Record mode ([`HistoryOverlay`]): every access goes to the cycle's
    /// cells the executor's history gives, none to `cells`.
    overlay: Option<Box<HistoryOverlay>>,
}

/// A load's or store's words as the word history records them
/// ([`HistoryOverlay::word_access`]): its address, the word holding its first
/// byte (`(value, timestamp)` before the cycle) and, when it crosses, the
/// next word's.
pub(crate) type WordAccessRecord = (u64, (u64, u64), Option<(u64, u64)>);

/// A window walked from the executor's history (record mode): the cells each
/// cycle reads before it, as the executor wrote them
/// ([`executor::vm::history::WindowHistory`]). The walk starts each cycle
/// with exactly those cells ([`HistoryOverlay::begin`]); its writes change
/// them for the rest of the cycle and are then dropped, as the next cycle's
/// cells already hold their effect. A byte the cycle's cells do not hold is
/// missing, as a byte a window's entries do not hold.
pub(crate) struct HistoryOverlay {
    history: Arc<executor::vm::history::WindowHistory>,
    /// The cycle's cells: `(address, length, first index)` ranges over
    /// `values` and `timestamps`.
    ranges: Vec<(u64, u64, usize)>,
    values: Vec<u8>,
    timestamps: Vec<u64>,
    /// The cycle being walked, its index in the window.
    cycle: Option<usize>,
    /// The cycle's record ([`executor::vm::history::HistExtra::side`]).
    side: u32,
    /// The light record walk ([`Self::light`]): a cycle that is no ECALL is
    /// walked without its cells, its load or store read from its access
    /// record.
    light: bool,
    /// Under the lean stream ([`executor::vm::history::WindowHistory::lean`])
    /// the records are found by counting: the access records and the ECALLs
    /// taken so far, and whether an ECALL came where the window does not
    /// place one.
    access: usize,
    ecall: usize,
    out_of_step: bool,
}

impl HistoryOverlay {
    pub(crate) fn new(history: Arc<executor::vm::history::WindowHistory>) -> Self {
        Self {
            history,
            ranges: Vec::new(),
            values: Vec::new(),
            timestamps: Vec::new(),
            cycle: None,
            side: executor::vm::history::NO_ACCESS,
            light: false,
            access: 0,
            ecall: 0,
            out_of_step: false,
        }
    }

    /// The window's cycle at `timestamp`, if it is one of its cycles.
    fn cycle_at(&self, timestamp: u64) -> Option<usize> {
        (timestamp / 4)
            .checked_sub(1 + self.history.first)
            .map(|i| i as usize)
            .filter(|&i| i < self.history.cycle_count() && timestamp.is_multiple_of(4))
    }

    /// Cycle `cycle`'s record: its history's, or under the lean stream the
    /// next by count — the next access record for a load or store
    /// (`memory`), the next ECALL's for an ECALL, which the window must place
    /// at this cycle after the access records taken.
    fn take_side(&mut self, cycle: Option<usize>, memory: bool, ecall: bool) -> u32 {
        use executor::vm::history::{ECALL, NO_ACCESS};
        let Some(i) = cycle else {
            return NO_ACCESS;
        };
        if !self.history.lean {
            return self.history.side(i);
        }
        if ecall {
            let k = self.ecall;
            let placed = self.history.ecall_at.get(k).map(|&c| c as usize) == Some(i)
                && self.history.accesses_before.get(k).map(|&a| a as usize) == Some(self.access)
                && k < self.history.groups.len();
            if !placed {
                self.out_of_step = true;
                return NO_ACCESS;
            }
            self.ecall += 1;
            return ECALL | k as u32;
        }
        if memory {
            let a = self.access;
            self.access += 1;
            if a < self.history.word_accesses.len() {
                return a as u32;
            }
        }
        NO_ACCESS
    }

    /// Under the lean stream, whether the walk took every record of its
    /// window, each where the window places it; always for any other window.
    pub(crate) fn took_every_record(&self) -> bool {
        !self.history.lean
            || (!self.out_of_step
                && self.access == self.history.word_accesses.len()
                && self.ecall == self.history.groups.len())
    }

    /// The light record walk: each cycle that is no ECALL is walked without
    /// expanding its cells ([`Self::begin_light`]); its register stamps are
    /// checked against its record as every cycle's are, and its load or
    /// store takes its old bytes and their stamps from its access record
    /// ([`Self::access`]), the bytes the cells would hold. ECALL cycles are
    /// walked from their cells as without it.
    pub(crate) fn light(mut self, on: bool) -> Self {
        self.light = on;
        self
    }

    /// [`Self::begin`] with no cell made: the cycle at `timestamp` for
    /// [`Self::registers_match`] and [`Self::access`]; a byte read finds none.
    /// `memory`: the cycle is a load or store (an ECALL is never walked
    /// light).
    fn begin_light(&mut self, timestamp: u64, memory: bool) {
        self.ranges.clear();
        self.values.clear();
        self.timestamps.clear();
        self.cycle = self.cycle_at(timestamp);
        self.side = self.take_side(self.cycle, memory, false);
    }

    /// The cycle's load or store as its access record holds it: the address,
    /// the eight bytes from it before the cycle and their stamps; `None` when
    /// the cycle has no record or none of a load or store.
    fn access(&self) -> Option<(u64, u64, [u64; 8])> {
        use executor::vm::history::{ECALL, NO_ACCESS};
        self.cycle?;
        let side = self.side;
        if side == NO_ACCESS || side & ECALL != 0 {
            return None;
        }
        let a = self.history.accesses.get(side as usize)?;
        let ts = if a.mixed == NO_ACCESS {
            [u64::from(a.ts); 8]
        } else {
            self.history.mixed.get(a.mixed as usize)?.map(u64::from)
        };
        Some((a.addr, a.old, ts))
    }

    /// Under the word history, the cycle's load or store as its record holds
    /// it: its address, the word holding its first byte (that word's value
    /// and timestamp before the cycle) and, when it crosses, the next word's;
    /// `None` when the cycle has no record or none of a load or store, or the
    /// history is not the word history.
    fn word_access(&self) -> Option<WordAccessRecord> {
        use executor::vm::history::{ECALL, NO_ACCESS};
        if !self.history.words {
            return None;
        }
        self.cycle?;
        let side = self.side;
        if side == NO_ACCESS || side & ECALL != 0 {
            return None;
        }
        let a = self.history.word_accesses.get(side as usize)?;
        let next = match a.next {
            NO_ACCESS => None,
            n => {
                let cell = self.history.next_words.get(n as usize)?;
                Some((cell.word, u64::from(cell.ts)))
            }
        };
        Some((a.addr, (a.word, u64::from(a.ts)), next))
    }

    /// Whether the cycle's register accesses find, in the walk's register
    /// cells, the old timestamps its history gives: `rs1`, `rs2` and `rd` in
    /// the walk's order (each finds the stamps of the ones before it in the
    /// cycle), and an ECALL chip's accesses (x10 to x13, the commit index),
    /// cells and all. Checked before the cycle's own accesses.
    fn registers_match(&self, op: &CpuOp<'_>, registers: &RegisterState) -> bool {
        let Some(i) = self.cycle else {
            return false;
        };
        // Under the lean stream there is no per-cycle record: the walk's
        // register stamps are checked at the window's end against the next
        // window's starting cells; an ECALL's chip cells still here.
        if self.history.lean {
            return !self.out_of_step && self.ecall_cells_match(registers);
        }
        let extra = self.history.extras[i];
        let f = &op.decode.fields;
        let ts = op.timestamp;
        let before = |r: u8| {
            if r == 255 {
                registers.pc_register.1
            } else {
                registers.regs[usize::from(r & 31)].1
            }
        };
        let r1 = (f.read_register1 && f.rs1 != 0).then_some(f.rs1);
        let r2 = (f.read_register2 && f.rs2 != 0).then_some(f.rs2);
        let rd = (f.write_register && f.rd != 0).then_some(f.rd);
        let want = [
            r1.map_or(0, before),
            r2.map_or(0, |r| if r1 == Some(r) { ts } else { before(r) }),
            rd.map_or(0, |r| {
                if r2 == Some(r) {
                    ts + 1
                } else if r1 == Some(r) {
                    ts
                } else {
                    before(r)
                }
            }),
        ];
        if want.iter().any(|&t| t > u64::from(u32::MAX)) || want.map(|t| t as u32) != extra.regs_ts
        {
            return false;
        }
        self.ecall_cells_match(registers)
    }

    /// Whether the cycle's ECALL chip cells (x10 to x13, the commit index)
    /// are the walk's, values and stamps.
    fn ecall_cells_match(&self, registers: &RegisterState) -> bool {
        self.history.side_registers(self.side).iter().all(|c| {
            let (value, at) = if c.reg == 254 {
                (
                    u64::from(registers.index_register.0),
                    registers.index_register.1,
                )
            } else {
                registers.regs[usize::from(c.reg & 31)]
            };
            (value, at) == (c.value, u64::from(c.ts))
        })
    }

    /// The cells of the cycle at `timestamp`: none for a timestamp outside
    /// the window. `memory`, `ecall`: the cycle is a load or store, an ECALL
    /// (how the lean stream finds its record).
    fn begin(&mut self, timestamp: u64, memory: bool, ecall: bool) {
        self.ranges.clear();
        self.values.clear();
        self.timestamps.clear();
        self.cycle = self.cycle_at(timestamp);
        self.side = self.take_side(self.cycle, memory, ecall);
        if self.cycle.is_none() {
            return;
        }
        let (ranges, values, timestamps) =
            (&mut self.ranges, &mut self.values, &mut self.timestamps);
        let mut last: Option<u64> = None;
        self.history.side_cells(self.side, |address, value, ts| {
            // Consecutive bytes extend the range; a jump starts one.
            if last.is_some_and(|a| a.wrapping_add(1) == address)
                && let Some(r) = ranges.last_mut()
            {
                r.1 += 1;
            } else {
                ranges.push((address, 1, values.len()));
            }
            last = Some(address);
            values.push(value);
            timestamps.push(u64::from(ts));
        });
    }

    /// The index of `address`'s cell, the first range holding it.
    #[inline]
    fn find(&self, address: u64) -> Option<usize> {
        self.ranges
            .iter()
            .find(|&&(base, len, _)| address.wrapping_sub(base) < len)
            .map(|&(base, _, at)| at + address.wrapping_sub(base) as usize)
    }
}

/// No page: page bases are multiples of the page size, so never odd.
const NO_PAGE: (u64, usize) = (1, 0);

/// The timestamp of a byte a window's state does not hold: a window walked
/// from its entries reads one only if the entries miss a byte it touches.
const ABSENT: u64 = u64::MAX;

impl MemoryState {
    fn new() -> Self {
        Self {
            cells: PagedMem::new((0, 0)),
            lean: false,
            hot: NO_PAGE,
            missing: AtomicBool::new(false),
            overlay: None,
        }
    }

    /// Initialize memory state from a pre-built initial-memory image.
    ///
    /// Pre-populates all starting bytes with timestamp=0 so that when MEMW first
    /// accesses an address, it gets the correct initial value for `old_value`.
    /// This is required for the Memory bus to balance (MEMW-M1 must match PAGE-C3).
    fn from_image<I: ImageSource>(image: &I) -> Self {
        let mut cells = PagedMem::new((0, 0));
        for (addr, value) in image.image_iter() {
            cells.set(addr, (value, 0));
        }
        Self {
            cells,
            lean: false,
            hot: NO_PAGE,
            missing: AtomicBool::new(false),
            overlay: None,
        }
    }

    /// [`Self::from_image`] of an image held as pages, seeded page by page: the
    /// same pages, cells and set cells as seeding it byte by byte.
    fn from_pages(image: &PagedMem<u8>) -> Self {
        Self {
            cells: image.map((0, 0), |value| (value, 0)),
            lean: false,
            hot: NO_PAGE,
            missing: AtomicBool::new(false),
            overlay: None,
        }
    }

    /// [`Self::from_pages`] with the pages mapped on the pool, a page a job
    /// (`LAMBDA_VM_HOST_HOIST=image`): the same state. Without the
    /// `parallel` feature, [`Self::from_pages`].
    fn from_pages_on_pool(image: &PagedMem<u8>) -> Self {
        #[cfg(feature = "parallel")]
        let cells = image.par_map((0, 0), |value| (value, 0));
        #[cfg(not(feature = "parallel"))]
        let cells = image.map((0, 0), |value| (value, 0));
        Self {
            cells,
            lean: false,
            hot: NO_PAGE,
            missing: AtomicBool::new(false),
            overlay: None,
        }
    }

    /// The bytes its pages take on the heap.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.cells.heap_bytes()
    }

    /// Read a byte from memory. Returns (value, timestamp) or (0, 0) if never written.
    fn read_byte(&self, address: u64) -> MemoryCell {
        if let Some(overlay) = &self.overlay {
            return match overlay.find(address) {
                Some(i) => (overlay.values[i], overlay.timestamps[i]),
                None => {
                    self.missing.store(true, Relaxed);
                    (0, ABSENT)
                }
            };
        }
        let cell = self.cells.get(address);
        if cell.1 == ABSENT {
            self.missing.store(true, Relaxed);
        }
        cell
    }

    /// Whether a read found a byte the state does not hold, since the last
    /// call; clears the mark.
    #[cfg(feature = "parallel")]
    fn take_missing(&self) -> bool {
        self.missing.swap(false, Relaxed)
    }

    /// Whether a read found a byte the state does not hold (the mark kept).
    fn is_missing(&self) -> bool {
        self.missing.load(Relaxed)
    }

    /// Write a byte to memory with the given timestamp.
    fn write_byte(&mut self, address: u64, value: u8, timestamp: u64) {
        if let Some(overlay) = &mut self.overlay {
            match overlay.find(address) {
                Some(i) => {
                    overlay.values[i] = value;
                    overlay.timestamps[i] = timestamp;
                }
                None => self.missing.store(true, Relaxed),
            }
            return;
        }
        if self.lean {
            let (base, off) = PagedMem::<MemoryCell>::page_of(address);
            let index = self.page_or_insert(base);
            self.cells.page_set(index, off, (value, timestamp));
        } else {
            self.cells.set(address, (value, timestamp));
        }
    }

    /// The index of the allocated page at `base`, through `hot` (lean only).
    #[inline]
    fn page(&mut self, base: u64) -> Option<usize> {
        if self.hot.0 == base {
            return Some(self.hot.1);
        }
        let index = self.cells.page_index(base)?;
        self.hot = (base, index);
        Some(index)
    }

    /// The index of the page at `base`, allocated on first touch, through `hot`
    /// (lean only).
    #[inline]
    fn page_or_insert(&mut self, base: u64) -> usize {
        if self.hot.0 == base {
            return self.hot.1;
        }
        let index = self.cells.page_index_or_insert(base);
        self.hot = (base, index);
        index
    }

    /// `count` (≤ 8) bytes from `base_address` within one page: the access a
    /// lean walk makes in one page lookup. `None` when it is not lean or the
    /// bytes cross a page (or wrap past `u64::MAX`).
    #[inline]
    fn one_page(&self, base_address: u64, count: usize) -> Option<(u64, usize)> {
        let (base, off) = PagedMem::<MemoryCell>::page_of(base_address);
        (self.lean && count > 0 && off + count <= page::DEFAULT_PAGE_SIZE).then_some((base, off))
    }

    /// Read multiple bytes. Returns arrays of values and timestamps.
    fn read_bytes(&mut self, base_address: u64, count: usize) -> ([u32; 8], [u64; 8]) {
        let mut values = [0u32; 8];
        let mut timestamps = [0u64; 8];
        if self.overlay.is_some() {
            for i in 0..count {
                let (val, ts) = self.read_byte(base_address.wrapping_add(i as u64));
                values[i] = val as u32;
                timestamps[i] = ts;
            }
            return (values, timestamps);
        }
        if let Some((base, off)) = self.one_page(base_address, count) {
            // A page never allocated reads the fill throughout, as `read_byte`.
            if let Some(index) = self.page(base) {
                for i in 0..count {
                    let (val, ts) = self.cells.page_get(index, off + i);
                    values[i] = val as u32;
                    timestamps[i] = ts;
                }
            } else {
                let (val, ts) = self.cells.fill();
                values[..count].fill(val as u32);
                timestamps[..count].fill(ts);
            }
            if timestamps[..count].contains(&ABSENT) {
                self.missing.store(true, Relaxed);
            }
            return (values, timestamps);
        }
        for i in 0..count {
            let (val, ts) = self.read_byte(base_address.wrapping_add(i as u64));
            values[i] = val as u32;
            timestamps[i] = ts;
        }
        (values, timestamps)
    }

    /// Write multiple bytes from a value.
    fn write_bytes(&mut self, base_address: u64, value: u64, count: usize, timestamp: u64) {
        if self.overlay.is_some() {
            for i in 0..count {
                let byte = ((value >> (i * 8)) & 0xFF) as u8;
                self.write_byte(base_address.wrapping_add(i as u64), byte, timestamp);
            }
            return;
        }
        if let Some((base, off)) = self.one_page(base_address, count) {
            let index = self.page_or_insert(base);
            for i in 0..count {
                let byte = ((value >> (i * 8)) & 0xFF) as u8;
                self.cells.page_set(index, off + i, (byte, timestamp));
            }
            return;
        }
        for i in 0..count {
            let byte = ((value >> (i * 8)) & 0xFF) as u8;
            self.write_byte(base_address.wrapping_add(i as u64), byte, timestamp);
        }
    }
}

/// Register state tracker for generating MEMW register traces.
#[derive(Clone)]
struct RegisterState {
    /// Register file: (value, last_write_timestamp)
    regs: [RegisterCell; 32],
    /// Synthetic x254 commit index register: (value, last_write_timestamp)
    index_register: (u32, u64),
    /// PC register x255: (value, last_write_timestamp)
    pc_register: RegisterCell,
}

impl RegisterState {
    fn new(entry_point: u64) -> Self {
        // Per spec/memory.typ: "register initialization happens at timestamp 1"
        // to enable loading of the PC via the CPU memory argument.
        let mut regs = [(0u64, 1u64); 32];
        // SP (x2) starts at STACK_TOP
        regs[2] = (page::STACK_TOP, 1);
        Self {
            regs,
            index_register: (0, 1),
            // PC register (x255) starts at entry_point, timestamp 1
            pc_register: (entry_point, 1),
        }
    }

    /// Seed register state from a register init vector (one value per row, in
    /// `register_word_address_list` order), so the first access in a continuation
    /// epoch reads the epoch's boundary register values as `old_value`. All initial
    /// timestamps are 1, matching the REGISTER table's init token. Mirrors
    /// `MemoryState::from_image`.
    fn from_init(init: &[u32]) -> Self {
        let word = |pos: usize| init.get(pos).copied().unwrap_or(0) as u64;
        let mut regs = [(0u64, 1u64); 32];
        for (reg, slot) in regs.iter_mut().enumerate() {
            let base = reg * 2;
            *slot = (word(base) | (word(base + 1) << 32), 1);
        }
        Self {
            regs,
            index_register: (init.get(register::X254_INDEX).copied().unwrap_or(0), 1),
            pc_register: (
                word(register::PC_LO_INDEX) | (word(register::PC_HI_INDEX) << 32),
                1,
            ),
        }
    }

    /// Read a register. Returns (value, last_write_timestamp).
    fn read(&self, reg: u8) -> RegisterCell {
        self.regs[reg as usize]
    }

    /// Write a register with the given timestamp.
    fn write(&mut self, reg: u8, value: u64, timestamp: u64) {
        if reg != 0 {
            // x0 is always 0 and never written
            self.regs[reg as usize] = (value, timestamp);
        }
    }

    /// Read the PC register (x255). Returns (value, last_write_timestamp).
    fn read_pc(&self) -> RegisterCell {
        self.pc_register
    }

    /// Write the PC register (x255) with the given timestamp.
    fn write_pc(&mut self, value: u64, timestamp: u64) {
        self.pc_register = (value, timestamp);
    }

    /// Read the synthetic x254 commit index register.
    fn read_index(&self) -> (u32, u64) {
        self.index_register
    }

    /// Write the synthetic x254 commit index register.
    fn write_index(&mut self, value: u32, timestamp: u64) {
        self.index_register = (value, timestamp);
    }

    /// Generate the final register state map for the REGISTER table.
    ///
    /// Returns a map from register Word address to final (timestamp, value).
    /// Each register uses 2 Word addresses (reg_addr = 2 * reg_idx, then +0, +1).
    fn to_final_state_map(&self) -> FinalRegisterStateMap {
        let mut map = FinalRegisterStateMap::new();

        for reg_idx in 0..32u8 {
            let (value, timestamp) = self.regs[reg_idx as usize];
            let base_addr = register::register_base_address(reg_idx);

            // Each register is stored as 2 Words (32-bit each) in little-endian order
            let value_lo = (value & 0xFFFF_FFFF) as u32;
            let value_hi = (value >> 32) as u32;

            map.insert(
                base_addr,
                FinalRegisterWordState {
                    timestamp,
                    value: value_lo,
                },
            );
            map.insert(
                base_addr + 1,
                FinalRegisterWordState {
                    timestamp,
                    value: value_hi,
                },
            );
        }

        // Synthetic x254 commit index at addresses 508..509. COPY reads it through
        // the same `REG` template as x10, so it is a two-word register like any
        // other; the index itself never exceeds 32 bits, so the high word is zero.
        {
            let (value, timestamp) = self.index_register;
            let base_addr = register::register_base_address(254);
            map.insert(base_addr, FinalRegisterWordState { timestamp, value });
            map.insert(
                base_addr + 1,
                FinalRegisterWordState {
                    timestamp,
                    value: 0,
                },
            );
        }

        // PC register (x255) at addresses 510, 511
        {
            let (value, timestamp) = self.pc_register;
            let base_addr = register::register_base_address(255);
            let value_lo = (value & 0xFFFF_FFFF) as u32;
            let value_hi = (value >> 32) as u32;

            map.insert(
                base_addr,
                FinalRegisterWordState {
                    timestamp,
                    value: value_lo,
                },
            );
            map.insert(
                base_addr + 1,
                FinalRegisterWordState {
                    timestamp,
                    value: value_hi,
                },
            );
        }

        map
    }
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Get byte count and signed flag from CpuOperation memory flags.
fn cpu_op_to_bytes_and_signed(op: CpuOp<'_>) -> (usize, bool) {
    let f = &op.decode.fields;
    (f.mem_bytes(), f.mem_signed())
}

/// Pack a 64-bit register value into the MEMW value format.
///
/// For register operations, values are packed as [lo32, hi32, 0, 0, 0, 0, 0, 0].
fn pack_register_value(value: u64) -> [u32; 8] {
    [
        (value & 0xFFFF_FFFF) as u32,
        (value >> 32) as u32,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
}

// =============================================================================
// Phase 1: Logs → CPU ops
// =============================================================================

/// Collects CPU operations from execution logs, each holding its DECODE row
/// in `decode`.
///
/// Returns a vector of CpuOperation, one per log entry.
fn collect_cpu_ops(logs: &[Log], decode: &DecodeTable) -> Result<Vec<CpuOperation>, Error> {
    collect_cpu_ops_from(logs, decode, 0)
}

/// [`collect_cpu_ops`] for logs that start at cycle `first` of the run: the
/// timestamps are the run's, so a run collected window by window gets the ops a
/// whole-run collect would.
fn collect_cpu_ops_from(
    logs: &[Log],
    decode: &DecodeTable,
    first: usize,
) -> Result<Vec<CpuOperation>, Error> {
    let mut cpu_ops = Vec::with_capacity(logs.len());
    collect_cpu_ops_into(logs, decode, first, &mut cpu_ops)?;
    Ok(cpu_ops)
}

/// [`collect_cpu_ops_from`], appending to `cpu_ops`.
fn collect_cpu_ops_into(
    logs: &[Log],
    decode: &DecodeTable,
    first: usize,
    cpu_ops: &mut Vec<CpuOperation>,
) -> Result<(), Error> {
    collect_cpu_ops_checked_into::<false>(logs, decode, first, cpu_ops)
}

/// [`collect_cpu_ops_into`]; with `REFUSE_HALT` a halting cycle
/// (`next_pc == 0`) is refused as its log is read
/// ([`Error::HaltInNonFinalEpoch`]): a window that is not the run's last
/// checked without a pass of its own (`LAMBDA_VM_WALK_CUTS=prescan`).
fn collect_cpu_ops_checked_into<const REFUSE_HALT: bool>(
    logs: &[Log],
    decode: &DecodeTable,
    first: usize,
    cpu_ops: &mut Vec<CpuOperation>,
) -> Result<(), Error> {
    clock::check_clock(
        clock::window_max_timestamp(first, logs.len()),
        "the run's walk",
    )?;
    // Timestamps start at 4 (not 0) to ensure old_timestamp < timestamp holds
    // for the first access to any register/memory location. The +4 stride reserves
    // per-cycle slots for M1/M3/M5 register accesses and the inline PC read.
    // Exactly 4 so that inline PC's prev_ts = timestamp - 3 = 1 on the first row,
    // matching the REGISTER table's initial PC token at timestamp 1 (per spec/memory.typ).
    for (i, log) in logs.iter().enumerate() {
        if REFUSE_HALT && log.next_pc == 0 {
            return Err(Error::HaltInNonFinalEpoch);
        }
        let timestamp = ((first + i) as u64) * 4 + 4;
        let row = decode
            .row(log.current_pc)
            .ok_or(Error::MissingInstruction(log.current_pc))?;
        cpu_ops.push(CpuOperation::from_log(
            log,
            timestamp,
            decode.entry(row),
            row,
        ));
    }
    Ok(())
}

/// The parts of the lean walk a windowed build uses (D-EXEC E1). The tables are
/// the same with any of them; the whole-run build uses none. (Each cycle's
/// decode is always read from the [`DecodeTable`]: a CPU op holds its DECODE
/// row.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WalkLean {
    /// Memory accesses through [`MemoryState`]'s page-found paths.
    pub(crate) memory: bool,
    /// The in-walk BITWISE lookups counted by the accumulator from the CPU and
    /// LOAD ops instead of listed by the walk.
    pub(crate) lookups: bool,
    /// The routing in one pass over a window's CPU ops ([`route_ops_one_pass`]).
    pub(crate) route: bool,
}

impl WalkLean {
    pub(crate) const ALL: Self = Self {
        memory: true,
        lookups: true,
        route: true,
    };
    #[cfg(test)]
    pub(crate) const NONE: Self = Self {
        memory: false,
        lookups: false,
        route: false,
    };
}

// =============================================================================
// Phase 2: CPU ops → MEMW, LOAD, LT, Bitwise
// =============================================================================

/// Destination table for a `MemwOperation`.
///
/// The order of the checks matters and must never change: register ops would
/// also pass `is_aligned_op`, so MEMW_R is decided first, then MEMW_A, and the
/// rest goes to the general MEMW table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemwRoute {
    Register,
    Aligned,
    General,
}

/// The single classification used everywhere a `MemwOperation` is routed to a
/// table, so the routing cannot drift between them. Under
/// [`MemwAlignedOrder::Limbs`] an aligned access goes to MEMW_A only when its
/// step is two 16-bit limbs on one high word
/// ([`memw_aligned::step_fits_limbs`]); any other goes to MEMW, which keeps the
/// full comparison.
#[inline]
fn classify_memw(op: &MemwOperation, order: MemwAlignedOrder) -> MemwRoute {
    if is_register_op(op) {
        MemwRoute::Register
    } else if is_aligned_op(op)
        && (order == MemwAlignedOrder::Lt
            || memw_aligned::step_fits_limbs(op.old_timestamp[0], op.timestamp))
    {
        MemwRoute::Aligned
    } else {
        MemwRoute::General
    }
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread the walk takes the word memory format under
    /// the 32-bit register tokens (its refusal taken out, as a forger's
    /// prover would), so a test can show what the verifier says of it.
    pub(crate) static WORDS_UNDER_TOKENS32: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Whether this thread's walk takes the word format under the 32-bit register
/// tokens: never outside tests ([`WORDS_UNDER_TOKENS32`]).
#[inline]
fn words_under_tokens32() -> bool {
    #[cfg(test)]
    {
        WORDS_UNDER_TOKENS32.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Routes each `MemwOperation` into its destination table bucket at CREATION time
/// (register fast-path / aligned / general), so the walk fills the three buckets directly
/// and no separate routing pass is needed downstream. Classification order is register
/// first, then aligned (see [`classify_memw`]), and push order within each bucket is the
/// walk's insertion order — the buckets are fully deterministic, which the per-cell
/// multiplicity counts rely on.
///
/// ## Direct-to-column register fill
///
/// For the register fast path we do NOT materialize a `Vec<MemwOperation>`. Ops that route
/// to MEMW_R are stored as compact [`RegRow`]s (`register_rows`) and later filled directly
/// into the MEMW_R columns. The `aligned` / `general` buckets hold `MemwOperation`s — an op
/// that FAILS `is_register_op` is routed there (aligned if `is_aligned_op`, else general).
#[derive(Default)]
struct MemwBuckets {
    /// Compact register rows (filled directly into the MEMW_R columns).
    register_rows: Vec<RegRow>,
    aligned: Vec<memw_aligned::AlignedRow>,
    general: Vec<MemwOperation>,
    /// Words mode (`LAMBDA_VM_CARD_ROWS=words`): the register rows as words
    /// and whole rows instead of `register_rows`, which then stays empty.
    words: Option<Box<register_words::WordState>>,
    /// The run's MEMW_A form: what [`classify_memw`] routes by and how each
    /// aligned row is laid out (the block format's; the per-table STARK's
    /// [`MemwAlignedOrder::Lt`] by default).
    order: MemwAlignedOrder,
    /// The run's register format: under
    /// [`RegisterFormat::InRow`](super::register::RegisterFormat::InRow)
    /// every register access that reaches a bucket is a residual register row (word
    /// instructions', the chips', HALT's and keep-alives), whatever its step.
    registers: super::register::RegisterFormat,
    /// The run's memory format: under
    /// [`MemoryFormat::Fused`](super::fused_memory::MemoryFormat::Fused) a CPU
    /// load or store this bucket would route to MEMW_A is a fused row of the
    /// walk's ([`walk_cpu_ops`]) and never reaches it.
    memory: super::fused_memory::MemoryFormat,
    /// The first aligned access [`memw_aligned::AlignedRow::from_memw`]
    /// refused (none today: the routing admits only what it takes), returned by
    /// the walk as an error ([`Self::refusal`]) instead of a wrapped row.
    refused: Option<String>,
}

impl MemwBuckets {
    fn with_register_capacity(n: usize, order: MemwAlignedOrder) -> Self {
        Self {
            register_rows: Vec::with_capacity(n),
            aligned: Vec::new(),
            general: Vec::new(),
            words: None,
            order,
            registers: super::register::RegisterFormat::Tokens32,
            memory: super::fused_memory::MemoryFormat::Split,
            refused: None,
        }
    }

    /// Whether the CPU's aligned loads and stores are fused rows (the fused
    /// memory format).
    #[inline]
    fn fused(&self) -> bool {
        match self.memory {
            super::fused_memory::MemoryFormat::Fused => true,
            super::fused_memory::MemoryFormat::Split | super::fused_memory::MemoryFormat::Words => {
                false
            }
        }
    }

    /// Whether every CPU load and store is a word table's row (the word
    /// memory format).
    #[inline]
    fn words(&self) -> bool {
        match self.memory {
            super::fused_memory::MemoryFormat::Words => true,
            super::fused_memory::MemoryFormat::Split | super::fused_memory::MemoryFormat::Fused => {
                false
            }
        }
    }

    /// Whether register accesses are residual register rows (the in-row register format).
    #[inline]
    fn in_row(&self) -> bool {
        self.registers == super::register::RegisterFormat::InRow
    }

    /// A register access's residual register row, or the refusal kept for the walk (an
    /// access the residual register table cannot take: not two words with one old timestamp, or its
    /// timestamps past 32 bits or out of order).
    #[inline]
    fn push_residual(&mut self, op: &MemwOperation) {
        let fits = op.width == 2
            && op.old_timestamp[0] == op.old_timestamp[1]
            && op.timestamp <= u64::from(u32::MAX)
            && op.old_timestamp[0] < op.timestamp;
        if fits {
            self.register_rows.push(RegRow::residual(
                op.base_address,
                op.timestamp,
                [op.value[0], op.value[1]],
                [op.old[0], op.old[1]],
                op.old_timestamp[0],
                op.is_read,
            ));
        } else {
            self.refused.get_or_insert(format!(
                "the residual register table cannot take the register access {op:?}"
            ));
        }
    }

    /// MEMW_A's one creation site: `op`'s row in the run's form, or, if
    /// [`memw_aligned::AlignedRow::from_memw`] refuses it, no row and the
    /// refusal kept for the walk to return ([`Self::refusal`]).
    #[inline]
    fn push_aligned(&mut self, op: &MemwOperation) {
        match memw_aligned::AlignedRow::from_memw(op, self.order) {
            Ok(row) => self.aligned.push(row),
            Err(why) => {
                self.refused.get_or_insert(why);
            }
        }
    }

    /// The walk's error if a MEMW_A row was refused ([`Self::refused`]).
    fn refusal(&self) -> Result<(), Error> {
        match &self.refused {
            Some(why) => Err(Error::Prover(format!("MEMW_A: {why}"))),
            None => Ok(()),
        }
    }

    /// Words mode from here: `capacity` words, the window `window`.
    fn set_words(&mut self, window: register_words::WordWindow, capacity: usize) {
        self.register_rows = Vec::new();
        self.words = Some(Box::new(register_words::WordState::new(window, capacity)));
    }

    /// The register rows made, in either form.
    fn register_len(&self) -> usize {
        self.register_rows.len() + self.words.as_ref().map_or(0, |w| w.words.len())
    }

    fn heap_bytes(&self) -> usize {
        vec_heap_bytes(&self.register_rows)
            + vec_heap_bytes(&self.aligned)
            + vec_heap_bytes(&self.general)
    }

    #[inline]
    fn push(&mut self, op: MemwOperation) {
        if op.is_register && self.in_row() {
            self.push_residual(&op);
            return;
        }
        match classify_memw(&op, self.order) {
            MemwRoute::Register => match self.words.as_deref_mut() {
                Some(words) => words.push(RegRow::from_memw(&op)),
                None => self.register_rows.push(RegRow::from_memw(&op)),
            },
            MemwRoute::Aligned => self.push_aligned(&op),
            MemwRoute::General => self.general.push(op),
        }
    }
    fn extend_ops(&mut self, ops: impl IntoIterator<Item = MemwOperation>) {
        for op in ops {
            self.push(op);
        }
    }
}

/// Sink for `MemwOperation`s so `collect_register_ops_from_cpu` can feed either a plain
/// `Vec` or the classifying [`MemwBuckets`] (the walk).
trait MemwSink {
    fn push_op(&mut self, op: MemwOperation);

    /// Fast path for a 2-word register access (M1/M3/M5 and precompile register I/O).
    ///
    /// The caller passes the compact, pre-decomposed fields. The sink decides routing
    /// (via the same predicate as `is_register_op`): if the timestamp delta admits the
    /// op into MEMW_R it fills a compact [`RegRow`] DIRECTLY — no `MemwOperation` is
    /// built. Only on the (rare) fallback (delta out of IS_HALF range, or upper-limb
    /// mismatch) does it build the `MemwOperation` (via [`build_reg_fallback`]) and
    /// route it to the aligned/general bucket exactly as before.
    ///
    /// `reg_addr` is `2 * reg_index`; `val`/`old` are the two 32-bit halves of the new
    /// and previous register words; `old_ts` is the (shared) old_timestamp of both words.
    #[inline]
    fn push_reg_access(
        &mut self,
        reg_addr: u64,
        val: [u32; 2],
        old: [u32; 2],
        timestamp: u64,
        old_ts: u64,
        is_read: bool,
    ) {
        // Default impl (plain Vec): register accesses are still ordinary MemwOperations.
        self.push_op(build_reg_fallback(
            reg_addr, val, old, timestamp, old_ts, is_read,
        ));
    }
}
impl MemwSink for Vec<MemwOperation> {
    #[inline]
    fn push_op(&mut self, op: MemwOperation) {
        self.push(op);
    }
}
impl MemwSink for MemwBuckets {
    #[inline]
    fn push_op(&mut self, op: MemwOperation) {
        self.push(op);
    }

    #[inline]
    fn push_reg_access(
        &mut self,
        reg_addr: u64,
        val: [u32; 2],
        old: [u32; 2],
        timestamp: u64,
        old_ts: u64,
        is_read: bool,
    ) {
        // Under the in-row register format every such access is a residual register row.
        if self.in_row() {
            self.push_residual(&build_reg_fallback(
                reg_addr, val, old, timestamp, old_ts, is_read,
            ));
            return;
        }
        // Mirror `is_register_op` for a width-2 register access whose two words share
        // `old_ts` (always true here by construction). If it passes, fill a RegRow
        // directly; otherwise fall back to the general/aligned MemwOperation path.
        if reg_ts_delta_in_range(timestamp, old_ts) {
            let row = RegRow::new(
                reg_addr, timestamp, val[0], val[1], old[0], old[1], old_ts, is_read,
            );
            match self.words.as_deref_mut() {
                Some(words) => words.push(row),
                None => self.register_rows.push(row),
            }
        } else {
            let op = build_reg_fallback(reg_addr, val, old, timestamp, old_ts, is_read);
            debug_assert!(!is_register_op(&op), "reg fallback must not be MEMW_R");
            self.push(op);
        }
    }
}

/// Materialize the aligned/general `MemwOperation` for a register access that does
/// NOT fit the MEMW_R fast path. Register values pack as `[lo, hi, 0, …]` (see
/// [`pack_register_value`]) and both words share `old_ts`, so this rebuilds exactly
/// the op the fast-path callers would otherwise have routed to the buckets.
fn build_reg_fallback(
    reg_addr: u64,
    val: [u32; 2],
    old: [u32; 2],
    timestamp: u64,
    old_ts: u64,
    is_read: bool,
) -> MemwOperation {
    let value = [val[0], val[1], 0, 0, 0, 0, 0, 0];
    let old_value = [old[0], old[1], 0, 0, 0, 0, 0, 0];
    let old_timestamps = [old_ts, old_ts, 0, 0, 0, 0, 0, 0];
    MemwOperation::new(true, reg_addr, value, timestamp, 2, is_read)
        .with_old(old_value, old_timestamps)
}

/// Collects all derived operations from CPU operations in a single pass.
///
/// This includes:
/// - MEMW ops (register reads/writes M1/M3/M5, memory loads/stores M6/M7),
///   already routed into their MEMW_R / MEMW_A / MEMW buckets (see [`MemwBuckets`])
/// - LOAD ops (memory loads with sign/zero extension)
/// - LT ops (from SLT/BLT instructions)
/// - Bitwise lookups (from CPU operations)
///
/// MEMW and LOAD collection requires sequential processing with state tracking.
///
/// Returns: (memw_buckets, load_ops, lt_ops, shift_ops, bitwise_ops,
/// keccak_ops, cpu32_ops, ecsm_ops, ecdas_ops)
#[allow(clippy::type_complexity)]
fn collect_ops_from_cpu(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> Result<
    (
        MemwBuckets,
        Vec<LoadOperation>,
        Vec<LtOperation>,
        Vec<ShiftOperation>,
        Vec<BitwiseOperation>,
        Vec<KeccakOperation>,
        Vec<Blake3Operation>,
        Vec<blake3::Blake3AbsorbOperation>,
        Vec<cpu32::Cpu32Operation>,
        Vec<ecsm::EcsmOperation>,
        Vec<ecdas::EcdasOperation>,
        Vec<copy::CopyOperation>,
        Vec<hint::HintOperation>,
        Vec<ecrec::EcrecOperation>,
    ),
    Error,
> {
    // The per-table STARK's and the whole-run build's MEMW_A form.
    let mut out = WalkOutputs::with_capacity(cpu_ops.len(), MemwAlignedOrder::Lt);
    collect_ops_from_cpu_into(
        cpu_ops,
        decode,
        memory_state,
        register_state,
        &mut out,
        true,
    )?;
    let WalkOutputs {
        memw,
        load_ops,
        lt_ops,
        shift_ops,
        bitwise_ops,
        keccak_ops,
        blake3_ops,
        blake3_absorb_ops,
        cpu32_ops,
        ecsm_ops,
        ecdas_ops,
        copy_ops,
        hint_ops,
        ecrec_ops,
        // The whole-run build is the per-table STARK's (today's register and
        // memory formats).
        cpu_side: _,
        mem_load_rows: _,
        mem_store_rows: _,
        store_ops: _,
        word_rows: _,
        word_access_counts: _,
        field_call_counts: _,
        bn254_counts: _,
    } = out;
    Ok((
        memw,
        load_ops,
        lt_ops,
        shift_ops,
        bitwise_ops,
        keccak_ops,
        blake3_ops,
        blake3_absorb_ops,
        cpu32_ops,
        ecsm_ops,
        ecdas_ops,
        copy_ops,
        hint_ops,
        ecrec_ops,
    ))
}

/// `LAMBDA_VM_INROW_SIDES_PINNED`'s reading: unset, empty or `1` takes each
/// walked window's in-row side records from the page-locked pool
/// ([`WalkOutputs::side_records_for_the_card`], the default); `0` keeps them
/// on the heap (the rollback). Any other word is refused. A prover-side
/// choice: the tables are the same either way.
pub(crate) fn inrow_sides_pinned_setting(word: Option<&str>) -> Result<bool, String> {
    match word.map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(format!(
            "LAMBDA_VM_INROW_SIDES_PINNED={v}: 1 / unset (page-locked, the default) or 0 (the heap)"
        )),
    }
}

/// [`inrow_sides_pinned_setting`] of the process's environment, read once (a
/// refused word reads as the default here; the block prove refuses it first).
pub(crate) fn inrow_sides_pinned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        inrow_sides_pinned_setting(
            std::env::var("LAMBDA_VM_INROW_SIDES_PINNED")
                .ok()
                .as_deref(),
        )
        .unwrap_or(true)
    })
}

/// MEASUREMENT PROBE, never for landing: `LAMBDA_VM_PROBE_SKIP_REG_CHECK=1`
/// skips the record walk's register check ([`HistoryOverlay::registers_match`])
/// on every cycle that is no ECALL, to bound what a cheaper check can give.
/// The check is a guard only (it never changes a row), so the tables and the
/// proof are the same; an executor history the walk disagrees with is then
/// not refused on those cycles. Unset or any other word: today's check.
#[cfg(test)]
const PROBE_SKIP_REG_CHECK_ENV: &str = "LAMBDA_VM_PROBE_SKIP_REG_CHECK";

/// [`PROBE_SKIP_REG_CHECK_ENV`] of the knob's value: on for `1` alone.
#[cfg(test)]
fn probe_skip_reg_check_word(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// [`PROBE_SKIP_REG_CHECK_ENV`] of the process's environment, read once.
#[cfg(test)]
fn probe_skip_reg_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = probe_skip_reg_check_word(std::env::var(PROBE_SKIP_REG_CHECK_ENV).ok().as_deref());
        if on {
            eprintln!(
                "★ PROBE REG CHECK: skipped on every cycle that is no ECALL ({PROBE_SKIP_REG_CHECK_ENV}=1; a measurement, \
                 the tables are the same)"
            );
        }
        on
    })
}

#[cfg(test)]
mod probe_skip_reg_check_tests {
    use super::probe_skip_reg_check_word;

    /// On for `1` alone; unset or any other word is today's check.
    #[test]
    fn the_reg_check_probe_is_on_for_1_alone() {
        assert!(probe_skip_reg_check_word(Some("1")) && probe_skip_reg_check_word(Some(" 1 ")));
        for value in [None, Some(""), Some("0"), Some("true"), Some("on")] {
            assert!(!probe_skip_reg_check_word(value), "{value:?}");
        }
    }
}

#[cfg(test)]
mod inrow_sides_pinned_tests {
    use super::inrow_sides_pinned_setting as setting;

    /// `LAMBDA_VM_INROW_SIDES_PINNED` takes `1`, empty or unset (page-locked,
    /// the default) and `0` (the heap, the rollback), and refuses any other
    /// word, naming it.
    #[test]
    fn the_side_records_word_takes_one_or_zero_and_refuses_the_rest() {
        assert_eq!(setting(None), Ok(true));
        assert_eq!(setting(Some("")), Ok(true));
        assert_eq!(setting(Some(" 1 ")), Ok(true));
        assert_eq!(setting(Some("0")), Ok(false));
        for bad in ["2", "on", "true", "yes"] {
            let e = setting(Some(bad)).expect_err(bad);
            assert!(e.contains(bad), "{e}");
        }
    }
}

/// A list of `n` items the card fills a table from: from the page-locked pool
/// when it is on, as a group's upload reads it.
fn for_the_card<T>(n: usize) -> Vec<T> {
    multilinear::pinned::with_pinned(n * std::mem::size_of::<T>(), || Vec::with_capacity(n))
}

/// Everything the walk emits. [`collect_ops_from_cpu_into`] APPENDS to one of
/// these, so a run walked a window at a time into the same accumulator gets the
/// lists a single walk over the run gets: the walk is a left fold over the CPU
/// ops that reads and advances only the state its caller carries.
pub(crate) struct WalkOutputs {
    memw: MemwBuckets,
    load_ops: Vec<LoadOperation>,
    lt_ops: Vec<LtOperation>,
    shift_ops: Vec<ShiftOperation>,
    bitwise_ops: Vec<BitwiseOperation>,
    keccak_ops: Vec<KeccakOperation>,
    blake3_ops: Vec<Blake3Operation>,
    blake3_absorb_ops: Vec<blake3::Blake3AbsorbOperation>,
    cpu32_ops: Vec<cpu32::Cpu32Operation>,
    ecsm_ops: Vec<ecsm::EcsmOperation>,
    ecdas_ops: Vec<ecdas::EcdasOperation>,
    copy_ops: Vec<copy::CopyOperation>,
    hint_ops: Vec<hint::HintOperation>,
    ecrec_ops: Vec<ecrec::EcrecOperation>,
    /// Under the in-row register format, one record a CPU op (its register
    /// slots' previous timestamps and `rd`'s old value), in the ops' order;
    /// empty otherwise.
    cpu_side: Vec<super::cpu::CpuSide>,
    /// Under the fused memory format, the CPU loads and stores checked in one
    /// row with their memory tokens, in the ops' order; empty otherwise.
    mem_load_rows: Vec<super::mem_load::MemLoadRow>,
    mem_store_rows: Vec<super::mem_store::MemStoreRow>,
    /// Under the fused memory format, the CPU's other stores' STORE ops, in
    /// the ops' order (the walk routes every store there, the routing none);
    /// empty otherwise.
    store_ops: Vec<store::StoreOperation>,
    /// Under the word memory format, every CPU load and store as its word
    /// table's row, in the ops' order; empty otherwise.
    word_rows: WordRows,
    /// Under the shape walk, the six ordinary word load/store tables have
    /// counts in place of witness records.
    word_access_counts: [usize; 6],
    /// Field calls counted without allocating their field and RAM witnesses.
    field_call_counts: [usize; executor::fp381::Field::ALL.len()],
    /// The shape walk's bn254 multiplications and their steps, counted.
    bn254_counts: [usize; 2],
}

impl WalkOutputs {
    /// Sized for a walk over `cpu_ops` CPU ops, as the one-call walk sizes it,
    /// its MEMW_A rows in `order`.
    fn with_capacity(cpu_ops: usize, order: MemwAlignedOrder) -> Self {
        Self::for_walk(cpu_ops, true, order)
    }

    /// [`Self::with_capacity`], with no room for the in-walk lookups when the
    /// walk leaves them out (`lookups` false, see [`collect_ops_from_cpu_into`]).
    fn for_walk(cpu_ops: usize, lookups: bool, order: MemwAlignedOrder) -> Self {
        Self {
            memw: MemwBuckets::with_register_capacity(cpu_ops * 3, order),
            load_ops: Vec::with_capacity(cpu_ops / 8 + 1),
            lt_ops: Vec::with_capacity(cpu_ops / 10 + 1),
            shift_ops: Vec::with_capacity(cpu_ops / 10 + 1),
            bitwise_ops: Vec::with_capacity(if lookups { cpu_ops * 4 } else { 0 }),
            keccak_ops: Vec::new(),
            blake3_ops: Vec::new(),
            blake3_absorb_ops: Vec::new(),
            cpu32_ops: Vec::new(),
            ecsm_ops: Vec::new(),
            ecdas_ops: Vec::new(),
            copy_ops: Vec::new(),
            hint_ops: Vec::new(),
            ecrec_ops: Vec::new(),
            cpu_side: Vec::new(),
            mem_load_rows: Vec::new(),
            mem_store_rows: Vec::new(),
            store_ops: Vec::new(),
            word_rows: WordRows::default(),
            word_access_counts: [0; 6],
            field_call_counts: [0; executor::fp381::Field::ALL.len()],
            bn254_counts: [0; 2],
        }
    }

    /// A window's side records under the in-row register format (one a CPU
    /// op, `cpu_ops` of them): from the page-locked pool when it is on, as the
    /// card's CPU fill uploads them with the chunk's logs.
    pub(crate) fn side_records_for_the_card(&mut self, cpu_ops: usize) {
        self.cpu_side = for_the_card(cpu_ops);
    }

    /// [`Self::for_walk`] with the streamed lists sized from an earlier walk's
    /// lengths per cycle (`sizes`, an eighth over), so a window's lists are
    /// allocated once instead of grown from empty or from a fixed guess.
    pub(crate) fn for_walk_sized(
        cpu_ops: usize,
        lookups: bool,
        sizes: &WalkSizes,
        rows_sized: bool,
        order: MemwAlignedOrder,
    ) -> Self {
        let mut out = Self::for_walk(cpu_ops, lookups, order);
        if sizes.cycles == 0 {
            return out;
        }
        let size = |len: usize| {
            let scaled = (len as u128 * cpu_ops as u128 / sizes.cycles as u128) as usize;
            scaled + scaled / 8 + 16
        };
        // The lists the card fills its tables from (MEMW_R, MEMW_A, MEMW, LOAD,
        // SHIFT): from the page-locked pool when it is on, as a group's upload
        // reads them.
        out.memw.register_rows = for_the_card(size(sizes.register_rows));
        out.memw.aligned = for_the_card(size(sizes.aligned));
        out.memw.general = for_the_card(size(sizes.general));
        out.load_ops = for_the_card(size(sizes.load));
        out.lt_ops = Vec::with_capacity(size(sizes.lt));
        out.shift_ops = for_the_card(size(sizes.shift));
        if rows_sized {
            let mut capacity = sizes.word_rows.map(size);
            capacity[word_walk::WORD_ROW_LISTS - 1] = 0; // COPY_W
            out.word_rows = WordRows::with_capacities(capacity);
        }
        // The fused rows, under the fused memory format (none else).
        if sizes.mem_load > 0 || sizes.mem_store > 0 {
            out.mem_load_rows = for_the_card(size(sizes.mem_load));
            out.mem_store_rows = for_the_card(size(sizes.mem_store));
        }
        out
    }

    /// [`Self::for_walk_sized`]'s lists in the page-locked pool, walked: each
    /// gives its capacity past its length back to the pool
    /// ([`multilinear::pinned::shrink`]), as nothing grows it after its window.
    /// Lists outside the pool keep theirs.
    pub(crate) fn give_back_tails(&mut self) {
        multilinear::pinned::shrink(&mut self.cpu_side);
        multilinear::pinned::shrink(&mut self.memw.register_rows);
        multilinear::pinned::shrink(&mut self.memw.aligned);
        multilinear::pinned::shrink(&mut self.memw.general);
        multilinear::pinned::shrink(&mut self.load_ops);
        multilinear::pinned::shrink(&mut self.shift_ops);
        multilinear::pinned::shrink(&mut self.mem_load_rows);
        multilinear::pinned::shrink(&mut self.mem_store_rows);
    }

    /// The bytes its lists take on the heap (capacities, not lengths).
    pub(crate) fn heap_bytes(&self) -> usize {
        self.memw.heap_bytes()
            + vec_heap_bytes(&self.load_ops)
            + vec_heap_bytes(&self.lt_ops)
            + vec_heap_bytes(&self.shift_ops)
            + vec_heap_bytes(&self.mem_load_rows)
            + vec_heap_bytes(&self.mem_store_rows)
            + vec_heap_bytes(&self.store_ops)
            + self.word_rows.heap_bytes()
            + vec_heap_bytes(&self.bitwise_ops)
            + vec_heap_bytes(&self.keccak_ops)
            + vec_heap_bytes(&self.blake3_ops)
            + vec_heap_bytes(&self.blake3_absorb_ops)
            + vec_heap_bytes(&self.cpu32_ops)
            + vec_heap_bytes(&self.ecsm_ops)
            + self
                .ecsm_ops
                .iter()
                .map(ecsm::EcsmOperation::steps_heap_bytes)
                .sum::<usize>()
            + vec_heap_bytes(&self.ecdas_ops)
            + vec_heap_bytes(&self.copy_ops)
            + vec_heap_bytes(&self.hint_ops)
            + vec_heap_bytes(&self.ecrec_ops)
            + self
                .ecrec_ops
                .iter()
                .map(ecrec::EcrecOperation::steps_heap_bytes)
                .sum::<usize>()
    }
}

/// The lengths of a walk's streamed lists and the cycles it walked: what
/// [`WalkOutputs::for_walk_sized`] sizes the next window's lists from.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WalkSizes {
    cycles: usize,
    register_rows: usize,
    aligned: usize,
    general: usize,
    load: usize,
    lt: usize,
    shift: usize,
    mem_load: usize,
    mem_store: usize,
    word_rows: [usize; word_walk::WORD_ROW_LISTS],
    /// The six segments the CPU ops route to (BRANCH, MUL, DVRM, EQ,
    /// BYTEWISE, STORE), where the walker routes its window.
    routed: [usize; 6],
}

impl WalkSizes {
    /// `walk`'s lengths over `cycles` cycles.
    pub(crate) fn of(walk: &WalkOutputs, cycles: usize) -> Self {
        Self {
            cycles,
            register_rows: walk.memw.register_rows.len(),
            aligned: walk.memw.aligned.len(),
            general: walk.memw.general.len(),
            load: walk.load_ops.len(),
            lt: walk.lt_ops.len(),
            shift: walk.shift_ops.len(),
            mem_load: walk.mem_load_rows.len(),
            mem_store: walk.mem_store_rows.len(),
            word_rows: walk.word_rows.lens(),
            routed: [0; 6],
        }
    }

    /// Room for a window of `cycles` cycles in each routed segment: the
    /// walker's last window's lengths per cycle, an eighth over.
    fn routed_for(&self, cycles: usize) -> [usize; 6] {
        if self.cycles == 0 {
            return [0; 6];
        }
        self.routed.map(|len| {
            let scaled = (len as u128 * cycles as u128 / self.cycles as u128) as usize;
            scaled + scaled / 8 + 16
        })
    }

    /// The routed segments' lengths of a window routed into `segments`.
    fn set_routed(&mut self, segments: &RoutedSegments) {
        self.routed = [
            segments.branch_ops.len(),
            segments.mul_filter.len(),
            segments.dvrm_filter.len(),
            segments.eq_ops.len(),
            segments.bytewise_ops.len(),
            segments.store_ops.len(),
        ];
    }
}

/// The bytes `list`'s buffer takes on the heap: its capacity, not its length.
/// Elements that own heap memory of their own are counted at their inline size.
pub(crate) fn vec_heap_bytes<T>(list: &Vec<T>) -> usize {
    list.capacity() * std::mem::size_of::<T>()
}

/// The walk over `cpu_ops` (read with `decode`), appended to `out` (see
/// [`WalkOutputs`]). Without `lookups` the walk leaves out the in-walk BITWISE
/// lookups (each CPU op's and each LOAD op's), which are a function of the CPU
/// and LOAD ops it emits: the caller counts them from those
/// ([`CpuOp::count_bitwise_into`], [`LoadOperation::count_bitwise_into`]).
#[inline]
fn collect_ops_from_cpu_into(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
    out: &mut WalkOutputs,
    lookups: bool,
) -> Result<(), Error> {
    walk_cpu_ops::<true, false>(
        cpu_ops,
        decode,
        memory_state,
        register_state,
        out,
        lookups,
        ecrec::EcrecDefer::default(),
        None,
    )
}

/// [`collect_ops_from_cpu_into`] for a window of a windowed build: with
/// `defer_ecrec` on each ECREC call's witness is computed off the walk
/// ([`collect_ecrec_ops`]), and the run's lists hold it pending until the
/// finish ([`resolve_deferred_ecrec`]); its ECDAS rows' lookups counted
/// there too with its `count`. With `slot_counts` (the walk's cut
/// `slots`) each in-row register slot's lookup is counted there instead of
/// listed.
#[inline]
#[allow(clippy::too_many_arguments)]
fn collect_window_ops_into(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
    out: &mut WalkOutputs,
    lookups: bool,
    defer_ecrec: ecrec::EcrecDefer<'_>,
    slot_counts: Option<&mut bitwise::BitwiseHistogram>,
) -> Result<(), Error> {
    walk_cpu_ops::<true, false>(
        cpu_ops,
        decode,
        memory_state,
        register_state,
        out,
        lookups,
        defer_ecrec,
        slot_counts,
    )
}

/// The regeneration walk (D-REGEN §2.5): [`collect_ops_from_cpu_into`] without
/// the in-walk lookups, reading and advancing the same state through the same
/// code, but emitting only the lists of the tables a windowed build streams
/// (MEMW_R, MEMW_A, MEMW, LOAD, LT, SHIFT). Everything only the finish reads
/// (CPU32, COPY, KECCAK, BLAKE3, ECSM, ECDAS and HINT ops) is left out, and
/// those lists stay empty.
fn collect_streamed_ops_from_cpu_into(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
    out: &mut WalkOutputs,
) -> Result<(), Error> {
    walk_cpu_ops::<false, false>(
        cpu_ops,
        decode,
        memory_state,
        register_state,
        out,
        false,
        ecrec::EcrecDefer::default(),
        None,
    )
}

/// The walk's one body: with `REST` every list ([`collect_ops_from_cpu_into`]),
/// without it only the streamed tables' ([`collect_streamed_ops_from_cpu_into`]).
/// The state advances the same either way. With `slot_counts` the in-row
/// register slots' lookups are counted there, not listed.
#[allow(clippy::too_many_arguments)]
fn walk_cpu_ops<const REST: bool, const SHAPES_ONLY: bool>(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
    out: &mut WalkOutputs,
    lookups: bool,
    defer_ecrec: ecrec::EcrecDefer<'_>,
    mut slot_counts: Option<&mut bitwise::BitwiseHistogram>,
) -> Result<(), Error> {
    let WalkOutputs {
        memw,
        load_ops,
        lt_ops,
        shift_ops,
        bitwise_ops,
        keccak_ops,
        blake3_ops,
        blake3_absorb_ops,
        cpu32_ops,
        ecsm_ops,
        ecdas_ops,
        copy_ops,
        hint_ops,
        ecrec_ops,
        cpu_side,
        mem_load_rows,
        mem_store_rows,
        store_ops,
        word_rows,
        word_access_counts,
        field_call_counts,
        bn254_counts,
    } = out;
    let in_row = memw.in_row();
    let fused = memw.fused();
    let words = memw.words();
    // The word memory format retires MEMW and MEMW_A, which take the register
    // accesses MEMW_R cannot under the 32-bit token format: it needs the
    // in-row register format, where every other register access is a residual
    // register row.
    if words && !in_row && !words_under_tokens32() {
        return Err(Error::Prover(
            "the word memory format needs the in-row register format".to_string(),
        ));
    }
    // This call's COPY rows start here; earlier calls' are already in the list.
    // Under the word memory format COPY_W's rows move the bytes instead.
    let copy_ops_before = copy_ops.len();
    let copy_w_before = word_rows.copy.len();
    // Seed from the carried x254 (0 for a monolithic run or the first epoch) so a
    // continuation epoch indexes its commits globally, matching the x254 the
    // register binding transports across epochs. Resetting to 0 here would drift
    // from x254 and break the COPY chip's Memw token (see the drift assert below).
    let start_commit_index = register_state.read_index().0;
    let mut current_commit_index = start_commit_index;

    // The register check's measurement probe, read once a batch.
    #[cfg(test)]
    let skip_reg_check = memory_state.overlay.is_some() && probe_skip_reg_check();
    for op in cpu_ops {
        let op = decode.op(op);
        // Record mode: the cycle's cells from the executor's history, its
        // register accesses checked against the walk's cells. The light
        // record walk makes no cell for a cycle that is no ECALL: its load
        // or store reads its access record (under the word memory format, its
        // words' record).
        let mut light = false;
        // Under the word memory format the format takes no syscall but the
        // halt and the COPY chip's: any other is refused before it touches
        // anything.
        if words {
            word_walk::refuse_syscall(op)?;
        }
        if let Some(overlay) = memory_state.overlay.as_deref_mut() {
            let f = &op.decode.fields;
            let memory = f.is_load() || f.is_store();
            light = overlay.light && !f.ecall;
            if light {
                overlay.begin_light(op.timestamp, memory);
            } else {
                overlay.begin(op.timestamp, memory, f.ecall);
            }
            // The test probe skips the comparison on a light cycle.
            #[cfg(test)]
            let skip = light && skip_reg_check;
            #[cfg(not(test))]
            let skip = false;
            if !skip && !overlay.registers_match(&op, register_state) {
                memory_state.missing.store(true, Relaxed);
            }
        }
        // Word (`*W`) instructions delegate to the CPU32 table (built in program
        // order; its register accesses are still emitted via the shared register
        // collector below so the MEMW table balances).
        if REST && op.decode.fields.word_instr {
            cpu32_ops.push(build_cpu32_op(op));
        }

        // --- MEMW and LOAD (require state tracking, order matters) ---

        // Collect memory operations for Load/Store instructions. Under the
        // word memory format each is one word table's row.
        if SHAPES_ONLY && words && (op.decode.fields.is_load() || op.decode.fields.is_store()) {
            word_walk::count_cpu_access(op, memory_state, word_access_counts)?;
        } else if words && op.decode.fields.is_load() {
            word_walk::word_load(
                op,
                memory_state,
                light,
                word_rows,
                lookups.then_some(&mut *bitwise_ops),
            )?;
        } else if words && op.decode.fields.is_store() {
            word_walk::word_store(
                op,
                memory_state,
                light,
                word_rows,
                lookups.then_some(&mut *bitwise_ops),
            )?;
        } else if op.decode.fields.is_load() {
            let (memw_op, load_op) = if light {
                collect_load_op_from_access(op, memory_state)
            } else {
                collect_load_op_from_cpu(op, memory_state)
            };
            // Under the fused memory format, a load MEMW_A would take is one
            // MEM_LOAD row, its lookups the row's.
            match fused
                .then(|| fused_load(&memw_op, &load_op, memw))
                .flatten()
            {
                Some(row) => {
                    if lookups {
                        bitwise_ops.extend(row.bitwise_ops());
                    }
                    mem_load_rows.push(row);
                }
                None => {
                    memw.push(memw_op);
                    if lookups {
                        // MSB8 lookups for the sign bit extraction.
                        bitwise_ops.extend(load_op.collect_bitwise_ops());
                    }
                    load_ops.push(load_op);
                }
            }
        } else if op.decode.fields.is_store() {
            let memw_op = if light {
                collect_store_op_from_access(op, memory_state)
            } else {
                collect_store_op_from_cpu(op, memory_state)
            };
            // Under the fused memory format the walk routes every store: one
            // MEMW_A would take is one MEM_STORE row, its lookups the row's;
            // any other a STORE op beside its MEMW write.
            if fused {
                match fused_store(&memw_op, op.rv2, memw) {
                    Some(row) => {
                        if lookups {
                            bitwise_ops.extend(row.bitwise_ops());
                        }
                        mem_store_rows.push(row);
                    }
                    None => {
                        memw.push(memw_op);
                        store_ops.push(route_store(op));
                    }
                }
            } else {
                memw.push(memw_op);
            }
        }

        // Collect register operations (M1, M3, M5). Under the in-row register
        // format a non-word row checks its own: its slots' record, and any
        // keep-alive its steps need, as residual register rows; a word row's go to the residual register table.
        if in_row {
            let side = if op.decode.fields.word_instr {
                collect_register_ops_from_cpu(op, register_state, memw);
                super::cpu::CpuSide::default()
            } else if SHAPES_ONLY {
                collect_register_ops_in_row(op, register_state, memw, &mut IgnoreLookups);
                super::cpu::CpuSide::default()
            } else {
                match slot_counts.as_deref_mut() {
                    Some(histogram) => {
                        collect_register_ops_in_row(op, register_state, memw, histogram)
                    }
                    None => collect_register_ops_in_row(op, register_state, memw, bitwise_ops),
                }
            };
            if !SHAPES_ONLY {
                cpu_side.push(side);
            }
        } else {
            collect_register_ops_from_cpu(op, register_state, memw);
        }

        // The commit syscall (ecall 64): the COPY chip receives the ECALL, reads the operand
        // registers, advances x254 and moves the bytes into the COMMIT domain.
        if op.ecall_commit() {
            let index = u64::from(current_commit_index);
            memw.extend_ops(collect_copy_register_ops(
                copy::Functionality::Write,
                op.timestamp,
                op.commit_buf_addr(),
                index,
                op.commit_count(),
                register_state,
            )?);
            if words {
                word_walk::copy_call(
                    copy::Functionality::Write,
                    op.timestamp,
                    op.commit_buf_addr(),
                    index,
                    op.commit_count(),
                    memory_state,
                    word_rows,
                    REST,
                    lookups.then_some(&mut *bitwise_ops),
                )?;
            } else {
                let (write_memw, rows) = collect_copy_ops(
                    copy::Functionality::Write,
                    op.timestamp,
                    op.commit_buf_addr(),
                    index,
                    op.commit_count(),
                    memory_state,
                );
                memw.extend_ops(write_memw);
                if REST {
                    copy_ops.extend(rows);
                }
            }
            let count = u32::try_from(op.commit_count()).map_err(|_| {
                Error::Prover(format!(
                    "commit_count {} exceeds u32 range",
                    op.commit_count()
                ))
            })?;
            current_commit_index = current_commit_index
                .checked_add(count)
                .ok_or_else(|| Error::Prover("commit index exceeds u32 range".to_string()))?;
            debug_assert_eq!(
                current_commit_index,
                register_state.read_index().0,
                "commit index drift: current_commit_index and register_state.index_register must stay in sync"
            );
        }

        // Collect KeccakPermute ECALL operations
        if op.ecall_keccak() {
            let state_addr = op.keccak_state_addr();
            let mut input = [0u64; 25];
            for (i, lane) in input.iter_mut().enumerate() {
                let addr = state_addr
                    .checked_add(i as u64 * 8)
                    .expect("keccak state address range must be validated by the executor");
                let mut val = 0u64;
                for b in 0..8 {
                    let byte_addr = addr
                        .checked_add(b as u64)
                        .expect("keccak state address range must be validated by the executor");
                    let (byte_val, _ts) = memory_state.read_byte(byte_addr);
                    val |= (byte_val as u64) << (b * 8);
                }
                *lane = val;
            }
            let mut output = input;
            executor::vm::instruction::execution::keccak_f1600(&mut output);
            // collect_keccak_memw_ops handles memory_state + register_state updates
            let keccak_memw_ops =
                collect_keccak_memw_ops(op, &input, &output, memory_state, register_state);
            memw.extend_ops(keccak_memw_ops);
            if REST {
                keccak_ops.push(KeccakOperation {
                    timestamp: op.timestamp,
                    state_addr,
                    input,
                    output,
                    sponge: None,
                });
            }
        }

        // Keccak256 ECALL: one KECCAK row per block of the input (under the
        // word memory format a KECCAK_W row, its memory as words).
        if op.ecall_keccak256() {
            if words {
                let (register_memw, rows) = collect_keccak256_word_ops(
                    op,
                    memory_state,
                    register_state,
                    word_rows,
                    lookups.then_some(&mut *bitwise_ops),
                )?;
                memw.extend_ops(register_memw);
                if REST {
                    keccak_ops.extend(rows);
                }
            } else {
                let (sponge_memw, rows) = collect_keccak256_ops(op, memory_state, register_state);
                memw.extend_ops(sponge_memw);
                if REST {
                    keccak_ops.extend(rows);
                }
            }
        }

        // Collect Blake3Compress ECALL operations
        if op.ecall_blake3() {
            let state_addr = op.blake3_state_addr();
            // 14 input dwords: h | m | t | (block_len, flags), LE words.
            let mut words = [0u32; 28];
            for k in 0..14usize {
                let dword_addr = state_addr
                    .checked_add(k as u64 * 8)
                    .expect("blake3 state address range must be validated by the executor");
                let mut dw = 0u64;
                for b in 0..8 {
                    let byte_addr = dword_addr
                        .checked_add(b as u64)
                        .expect("blake3 state address range must be validated by the executor");
                    let (byte_val, _ts) = memory_state.read_byte(byte_addr);
                    dw |= (byte_val as u64) << (b * 8);
                }
                words[2 * k] = dw as u32;
                words[2 * k + 1] = (dw >> 32) as u32;
            }
            let h: [u32; 8] = words[0..8].try_into().unwrap();
            let m: [u32; 16] = words[8..24].try_into().unwrap();
            let t = (words[24] as u64) | ((words[25] as u64) << 32);
            let block_len = words[26];
            let flags = words[27];
            let out = executor::vm::instruction::execution::blake3_compress_6round(
                &h, &m, t, block_len, flags,
            );
            // Previous content of the out region, read BEFORE the write ops
            // below advance memory_state (only the BLAKE3 op holds it).
            let mut old_out = [0u8; 64];
            if REST {
                for (b, byte) in old_out.iter_mut().enumerate() {
                    let byte_addr = state_addr
                        .checked_add(112 + b as u64)
                        .expect("blake3 state address range must be validated by the executor");
                    let (v, _ts) = memory_state.read_byte(byte_addr);
                    *byte = v;
                }
            }
            let blake3_memw_ops =
                collect_blake3_memw_ops(op, &words, &out, memory_state, register_state);
            if !strip_blake3_side_effects() {
                memw.extend_ops(blake3_memw_ops);
            }
            if REST {
                blake3_ops.push(Blake3Operation {
                    timestamp: op.timestamp,
                    state_addr,
                    h,
                    m,
                    t,
                    block_len,
                    flags,
                    old_out,
                    out,
                });
            }
        }

        // Collect Blake3Absorb ECALL operations. One ecall becomes a whole GROUP
        // of `num_blocks + 1` BLAKE3 rows, so unlike every other accelerator the
        // chip op collected here is a group rather than a row.
        if op.ecall_blake3_absorb() {
            let (absorb_memw, absorb_op) =
                collect_blake3_absorb_ops(op, memory_state, register_state);
            // Same strip gate as the single-compression MEMW above: the switch
            // promises "MEMW and BITWISE left out" for BOTH modes, and an
            // ungated arm here would silently reintroduce a MEMW imbalance the
            // moment the omission forgery is retargeted at an absorb workload.
            if !strip_blake3_side_effects() {
                memw.extend_ops(absorb_memw);
            }
            if REST {
                blake3_absorb_ops.push(absorb_op);
            }
        }

        // Collect ECSM ecall operations (memory I/O + the two table row sets)
        if op.ecall_ecsm()
            && let Some((ecsm_memw, ecsm_op, ecdas_rows)) =
                collect_ecsm_ops(op, memory_state, register_state)
        {
            memw.extend_ops(ecsm_memw);
            if REST {
                ecsm_ops.push(ecsm_op);
                ecdas_ops.extend(ecdas_rows);
            }
        }

        // DMA memcpy: authenticate x10/x11/x12, snapshot all source bytes at
        // T, then write all destination bytes at T+1.
        if op.ecall_dma_memcpy() {
            let dst = register_state.read(10).0;
            let src = register_state.read(11).0;
            let count = register_state.read(12).0;
            memw.extend_ops(collect_copy_register_ops(
                copy::Functionality::Copy,
                op.timestamp,
                src,
                dst,
                count,
                register_state,
            )?);
            if words {
                word_walk::copy_call(
                    copy::Functionality::Copy,
                    op.timestamp,
                    src,
                    dst,
                    count,
                    memory_state,
                    word_rows,
                    REST,
                    lookups.then_some(&mut *bitwise_ops),
                )?;
            } else {
                let (mm_memw, rows) = collect_copy_ops(
                    copy::Functionality::Copy,
                    op.timestamp,
                    src,
                    dst,
                    count,
                    memory_state,
                );
                memw.extend_ops(mm_memw);
                if REST {
                    copy_ops.extend(rows);
                }
            }
        }

        // DMA memset: authenticate x10/x11/x12, then run the copy primitive with the
        // read/write order inverted — write at T, read at T+1. There IS a source
        // phase, and the self-overlap is the point: the stub seeds eight bytes and
        // calls with `dst = src + 8`, so each row's read observes the write eight
        // bytes back and the seed propagates. That is what `copy:c:set_gap` pins.
        if op.ecall_dma_memset() {
            // memset is a copy call whose only distinguishing feature is the
            // inverted timestamp order; the stub already seeded the first eight
            // bytes and passed dst = seed_end, src = seed_start, count = n - 8.
            let dst = register_state.read(10).0;
            let src = register_state.read(11).0;
            let count = register_state.read(12).0;
            memw.extend_ops(collect_copy_register_ops(
                copy::Functionality::Set,
                op.timestamp,
                src,
                dst,
                count,
                register_state,
            )?);
            if words {
                word_walk::copy_call(
                    copy::Functionality::Set,
                    op.timestamp,
                    src,
                    dst,
                    count,
                    memory_state,
                    word_rows,
                    REST,
                    lookups.then_some(&mut *bitwise_ops),
                )?;
            } else {
                let (memset_memw, rows) = collect_copy_ops(
                    copy::Functionality::Set,
                    op.timestamp,
                    src,
                    dst,
                    count,
                    memory_state,
                );
                memw.extend_ops(memset_memw);
                if REST {
                    copy_ops.extend(rows);
                }
            }
        }

        // Collect ECREC ecall operations (memory I/O, the ECREC row, and the ECDAS rows of its
        // two chains and its final addition).
        // Under the word memory format its memory is word rows (an ECREC_W
        // row's), its register accesses as before.
        if op.ecall_ecrec()
            && let Some((ecrec_memw, mut ecrec_op, ecrec_ecdas)) = collect_ecrec_ops(
                op,
                memory_state,
                register_state,
                if REST {
                    defer_ecrec
                } else {
                    ecrec::EcrecDefer::default()
                },
            )
        {
            if words {
                let (registers, ram): (Vec<_>, Vec<_>) =
                    ecrec_memw.into_iter().partition(|m| m.is_register);
                memw.extend_ops(registers);
                word_walk::chip_words(
                    "ECREC_W",
                    &ram,
                    word_rows,
                    lookups.then_some(&mut *bitwise_ops),
                )?;
                ecrec_op.words = true;
            } else {
                memw.extend_ops(ecrec_memw);
            }
            if REST {
                ecrec_ops.push(ecrec_op);
                ecdas_ops.extend(ecrec_ecdas);
            }
        }

        // SHA-256 compression: x10 and x11 read back at T; under the word
        // memory format the block's words read at T and the state's replaced at
        // T + 1 (MEMW_W rows) and one SHA256 record. No other format has its
        // tables: refused there.
        if op.ecall_sha256() {
            if !words {
                return Err(Error::Prover(format!(
                    "the SHA-256 call at timestamp {} is proven under the word memory \
                     format only",
                    op.timestamp
                )));
            }
            let (state, block) = (register_state.read(10).0, register_state.read(11).0);
            memw.extend_ops(collect_sha256_register_ops(op.timestamp, register_state));
            word_walk::sha256_call(
                op.timestamp,
                state,
                block,
                memory_state,
                word_rows,
                REST,
                lookups.then_some(&mut *bitwise_ops),
            )?;
        }

        if let Some(kind) = op.arithmetic_call() {
            if !words {
                return Err(Error::Prover(format!(
                    "arithmetic syscall {:#x} at timestamp {} requires word memory",
                    op.rv1, op.timestamp
                )));
            }
            let args = std::array::from_fn(|i| register_state.read(10 + i as u8).0);
            for &(reg, offset) in kind.register_reads() {
                let (val, old_ts) = register_state.read(reg);
                let at = op.timestamp + offset;
                let value = pack_register_value(val);
                memw.push_op(
                    MemwOperation::new(true, 2 * u64::from(reg), value, at, 2, true)
                        .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
                );
                register_state.write(reg, val, at);
            }
            arith_calls::replay(
                kind,
                args,
                op.timestamp,
                memory_state,
                word_rows,
                REST,
                lookups.then_some(&mut *bitwise_ops),
            )?;
        }

        // Collect the field calls: each call's
        // register reads, its word accesses as MEMW_W rows, and its row. Only
        // the word memory format proves them.
        if let Some(field) = op.ecall_field() {
            if !words {
                return Err(Error::Prover(format!(
                    "the {} call at timestamp {} proves under the word memory format only",
                    super::fp381::name(field),
                    op.timestamp
                )));
            }
            if let Some((registers, ram, call)) =
                collect_field_call_ops::<SHAPES_ONLY>(field, op, memory_state, register_state)?
            {
                memw.extend_ops(registers);
                if SHAPES_ONLY {
                    field_call_counts[field.index()] += 1;
                } else {
                    word_walk::chip_words(
                        super::fp381::name(field),
                        &ram,
                        word_rows,
                        lookups.then_some(&mut *bitwise_ops),
                    )?;
                    if REST {
                        word_rows.field_calls[field.index()].push(call);
                    }
                }
            }
        }

        // The bn254 multiplications: each call's register reads, its word
        // accesses as MEMW_W rows, and its row (the finish makes its steps).
        // Only the word memory format proves them.
        if op.ecall_bn254() {
            if !words {
                return Err(Error::Prover(format!(
                    "the {} call at timestamp {} proves under the word memory format only",
                    super::bn254::NAME,
                    op.timestamp
                )));
            }
            if let Some((registers, ram, call)) =
                collect_bn254_ops::<SHAPES_ONLY>(op, memory_state, register_state)?
            {
                memw.extend_ops(registers);
                if SHAPES_ONLY {
                    let (_, k) = ::ecsm::bn254::reduce_scalar(&call.call.k);
                    bn254_counts[0] += 1;
                    bn254_counts[1] += ::ecsm::bn254::step_count(&k);
                } else {
                    word_walk::chip_words(
                        super::bn254::NAME,
                        &ram,
                        word_rows,
                        lookups.then_some(&mut *bitwise_ops),
                    )?;
                    if REST {
                        word_rows.bn254.push(call);
                    }
                }
            }
        }

        // Collect Hint ecall operations (the 32-byte output write).
        if op.ecall_hint() {
            let (hint_memw, hint_op) = collect_hint_ops(op, memory_state, register_state);
            memw.extend_ops(hint_memw);
            if REST {
                hint_ops.push(hint_op);
            }
        }

        // --- ALU chip dispatch (no state tracking) ---
        // Word (`*W`) instructions are delegated to CPU32 (which itself drives
        // the ALU chips); the main CPU does not send the ALU bus for them, so we
        // must not emit chip ops here. CPU32 op-generation is B5b.
        let f = op.decode.fields;
        if !f.word_instr {
            // LT: SLT / BLT / BGE, dispatched on the unified ALU bus. `invert`
            // (BGE/BGEU) is applied inside the LT chip (`out = lt XOR invert`).
            if f.is_lt() {
                lt_ops.push(LtOperation::new_with_invert(
                    op.rv1,
                    op.arg2(),
                    f.alu_signed(),
                    f.alu_signed2_or_invert(),
                ));
            }
            // SHIFT: SLL/SRL/SRA. direction = invert bit (0 = left, 1 = right).
            // The full arg2 goes on the ALU bus as in2; the chip uses its low
            // byte for the (mod 32/64) computation.
            if f.is_shift() {
                shift_ops.push(ShiftOperation::new(
                    op.rv1,
                    op.arg2(),
                    f.alu_signed2_or_invert(),
                    f.alu_signed(),
                    f.word_instr,
                ));
            }
        }

        // Collect CPU range-check bitwise lookups (ARE_BYTES + IS_HALF). Kept serial here:
        // it's only ~110 ms (a serial `.extend` into one growing Vec), and moving it to a
        // rayon `flat_map`-collect over 6.8 M per-op Vecs regressed p4 ~4× (alloc + merge).
        if lookups {
            bitwise_ops.extend(op.collect_bitwise_ops());
        }
    }

    // There is no COMMIT table any more: COPY receives the `write` ECALL itself. The
    // committed length is checked against the rows that actually move the bytes, and
    // a zero-length `write` contributes a single row that moves none. Only this call's
    // rows count, so the carried start index is subtracted. Under the word memory
    // format the rows are COPY_W's, each moving its window's bytes; a window whose
    // state lacks a word makes none and is refused (its state marked missing), so it
    // is not checked.
    debug_assert!(
        !REST || (words && memory_state.is_missing()) || {
            let copied: u64 = copy_ops[copy_ops_before..]
                .iter()
                .filter(|op| op.functionality == copy::Functionality::Write && op.count != 0)
                .map(|op| op.width as u64)
                .sum();
            let copied_words: u64 = word_rows.copy[copy_w_before..]
                .iter()
                .filter(|row| row.functionality() == copy::Functionality::Write)
                .filter_map(|row| row.window())
                .map(|(start, last)| u64::from(last - start) + 1)
                .sum();
            copied + copied_words == u64::from(current_commit_index - start_commit_index)
        },
        "COPY should move exactly the committed byte count"
    );
    memw.refusal()
}

/// Collects a LOAD operation and corresponding MEMW read from CpuOperation.
///
/// Returns: (memw_op, load_op); the LOAD op's BITWISE lookups are
/// [`LoadOperation::collect_bitwise_ops`].
fn collect_load_op_from_cpu(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
) -> (MemwOperation, LoadOperation) {
    // res contains the effective address (base + offset)
    let base_address = op.res;
    let (byte_count, _) = cpu_op_to_bytes_and_signed(op);
    // Read old timestamps from memory state
    let (_old_values, old_timestamps) = memory_state.read_bytes(base_address, 8);
    let ops = load_ops_with_old(op, old_timestamps);
    // Update memory state
    memory_state.write_bytes(base_address, op.rvd, byte_count, op.timestamp);
    ops
}

/// The light record walk's load ([`HistoryOverlay::light`]): the old stamps
/// of the eight bytes from its address are its access record's, which are the
/// cycle's cells; a cycle with no record of this access reads none (the
/// window is refused, as a byte the cells lack refuses it). Nothing reads
/// the state after it in its cycle, so it writes none.
fn collect_load_op_from_access(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
) -> (MemwOperation, LoadOperation) {
    let (_, old_timestamps) = access_or_missing(op, memory_state);
    load_ops_with_old(op, old_timestamps)
}

/// The cycle's access record of the load or store at `op.res`, from the
/// light record walk's overlay: its old bytes and their stamps; zeros and
/// [`ABSENT`] stamps, the state marked missing, without one.
fn access_or_missing(op: CpuOp<'_>, memory_state: &mut MemoryState) -> ([u32; 8], [u64; 8]) {
    let found = memory_state
        .overlay
        .as_deref()
        .and_then(HistoryOverlay::access)
        .filter(|&(address, _, _)| address == op.res);
    match found {
        Some((_, old, ts)) => (old.to_le_bytes().map(u32::from), ts),
        None => {
            memory_state.missing.store(true, Relaxed);
            ([0; 8], [ABSENT; 8])
        }
    }
}

/// A load's MEMW read and LOAD op, the eight bytes from its address last
/// touched at `old_timestamps`.
fn load_ops_with_old(op: CpuOp<'_>, old_timestamps: [u64; 8]) -> (MemwOperation, LoadOperation) {
    let base_address = op.res;
    let (byte_count, signed) = cpu_op_to_bytes_and_signed(op);
    // rvd contains the loaded value
    let loaded_value = op.rvd;

    // Extract individual bytes from loaded value
    let mut value_bytes = [0u32; 8];
    for (j, byte) in value_bytes.iter_mut().take(byte_count).enumerate() {
        *byte = ((loaded_value >> (j * 8)) & 0xFF) as u32;
    }

    // Sign/zero extend the upper bytes
    let mut res_bytes = value_bytes;
    if byte_count < 8 {
        let msb = value_bytes[byte_count - 1];
        let sign_bit = (msb >> 7) & 1;
        let fill = if signed && sign_bit == 1 { 0xFF } else { 0 };
        for byte in res_bytes.iter_mut().skip(byte_count) {
            *byte = fill;
        }
    }

    // Create MEMW operation (read)
    let memw_op = MemwOperation::new(
        false, // is_register = false
        base_address,
        res_bytes,
        op.timestamp,
        byte_count as u8,
        true, // is_read = true
    )
    .with_old(res_bytes, old_timestamps);

    // Create LOAD operation
    let load_op = LoadOperation::new(
        base_address,
        op.timestamp,
        byte_count as u8,
        signed,
        // Bytes: each `& 0xFF` or the 0/0xFF fill.
        res_bytes.map(|byte| byte as u8),
    );

    (memw_op, load_op)
}

/// A CPU load's MEM_LOAD row (the fused memory format): `Some` when its MEMW
/// read is one [`classify_memw`] routes to MEMW_A, the row laid out from it
/// and its LOAD op; `None` for any other, which stays a LOAD op and a MEMW
/// read. A row the routing admits but its record refuses is kept as the
/// bucket's refusal (the walk returns it as an error), never laid out wrong.
#[inline]
fn fused_load(
    memw_op: &MemwOperation,
    load_op: &LoadOperation,
    memw: &mut MemwBuckets,
) -> Option<super::mem_load::MemLoadRow> {
    if classify_memw(memw_op, memw.order) != MemwRoute::Aligned {
        return None;
    }
    match super::mem_load::MemLoadRow::new(
        load_op.base_address,
        load_op.timestamp,
        memw_op.old_timestamp[0],
        load_op.width,
        load_op.signed,
        load_op.res,
    ) {
        Ok(row) => Some(row),
        Err(why) => {
            memw.refused.get_or_insert(format!("MEM_LOAD: {why}"));
            None
        }
    }
}

/// A CPU store's MEM_STORE row (the fused memory format): `Some` when its
/// MEMW write is one [`classify_memw`] routes to MEMW_A, the row laid out from
/// it and the register's value `value`; `None` for any other ([`fused_load`]'s
/// rule).
#[inline]
fn fused_store(
    memw_op: &MemwOperation,
    value: u64,
    memw: &mut MemwBuckets,
) -> Option<super::mem_store::MemStoreRow> {
    if classify_memw(memw_op, memw.order) != MemwRoute::Aligned {
        return None;
    }
    let old = memw_op
        .old
        .iter()
        .enumerate()
        .fold(0u64, |packed, (i, &byte)| {
            packed | (u64::from(byte) & 0xFF) << (8 * i)
        });
    match super::mem_store::MemStoreRow::new(
        memw_op.base_address,
        memw_op.timestamp,
        memw_op.old_timestamp[0],
        memw_op.width,
        value,
        old,
    ) {
        Ok(row) => Some(row),
        Err(why) => {
            memw.refused.get_or_insert(format!("MEM_STORE: {why}"));
            None
        }
    }
}

/// Collects a STORE operation as a MEMW write from CpuOperation.
///
/// Returns: memw_op
fn collect_store_op_from_cpu(op: CpuOp<'_>, memory_state: &mut MemoryState) -> MemwOperation {
    let base_address = op.res;
    let (byte_count, _) = cpu_op_to_bytes_and_signed(op);
    // Read old values and timestamps
    let (old_values, old_timestamps) = memory_state.read_bytes(base_address, 8);
    let memw_op = store_op_with_old(op, old_values, old_timestamps);
    // Update memory state at the base timestamp (matches the STORE MEMW write).
    memory_state.write_bytes(base_address, op.rv2, byte_count, op.timestamp);
    memw_op
}

/// The light record walk's store ([`collect_load_op_from_access`]'s rule).
fn collect_store_op_from_access(op: CpuOp<'_>, memory_state: &mut MemoryState) -> MemwOperation {
    let (old_values, old_timestamps) = access_or_missing(op, memory_state);
    store_op_with_old(op, old_values, old_timestamps)
}

/// A store's MEMW write, the eight bytes from its address `old_values`
/// before it, last touched at `old_timestamps`.
fn store_op_with_old(
    op: CpuOp<'_>,
    old_values: [u32; 8],
    old_timestamps: [u64; 8],
) -> MemwOperation {
    // res contains the effective address (base + offset)
    let base_address = op.res;
    let (byte_count, _) = cpu_op_to_bytes_and_signed(op);
    // rv2 contains the store value
    let store_value = op.rv2;

    // Pack ALL 8 bytes of store_value into value_bytes.
    // Bus 14: the MEMW Memory Write receiver reconstructs lo32/hi32 via a linear
    //   combination of all 8 bytes, so it must match the store value the CPU sends
    //   as [lo32, hi32] on the MEMORY bus (MEMOP) and that this STORE chip forwards
    //   as the MEMW write (the CPU no longer emits an inline store MEMW — see below).
    // Bus 16: only positions 0..byte_count participate (controlled by w2/w4/write8
    //   multiplicities), so extra bytes don't affect memory consistency.
    let mut value_bytes = [0u32; 8];
    for (j, byte) in value_bytes.iter_mut().enumerate() {
        *byte = ((store_value >> (j * 8)) & 0xFF) as u32;
    }

    // The STORE chip now owns this MEMW write (the CPU sends MEMORY instead of
    // the old inline M7). It uses the base timestamp — the same the CPU sends on
    // the MEMORY bus — per spec store.toml.
    MemwOperation::new(
        false, // is_register = false
        base_address,
        value_bytes,
        op.timestamp,
        byte_count as u8,
        false, // is_read = false (write)
    )
    .with_old(old_values, old_timestamps)
}

/// Collects all MEMW ops and the ECSM / ECDAS table ops for one ECSM ecall;
/// `None`, with nothing collected, when an operand byte is one the memory state
/// does not hold (a window walked from entries that miss it: the window is
/// refused, and its witness is not computed from operands that are not the
/// run's).
///
/// Timestamp scheme: `x11` register read and `xG` memory reads at `T`;
/// `x12` register read and `k` memory reads at `T + 1`; `x10` register read and
/// `xR` memory writes at `T + 2`. Every read advances
/// `memory_state` / `register_state` (the offline read-old + write-new model), so later
/// accesses always observe a strictly smaller old timestamp.
#[allow(clippy::needless_range_loop)]
fn collect_ecsm_ops(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> Option<(
    Vec<MemwOperation>,
    ecsm::EcsmOperation,
    Vec<ecdas::EcdasOperation>,
)> {
    let t = op.timestamp;
    let addr_xr = register_state.read(10).0;
    let addr_xg = register_state.read(11).0;
    let addr_k = register_state.read(12).0;

    // Read the xG and k operands (32 little-endian bytes each) from memory.
    let mut xg = [0u8; 32];
    let mut k = [0u8; 32];
    for i in 0..32 {
        xg[i] = memory_state.read_byte(addr_xg.wrapping_add(i as u64)).0;
        k[i] = memory_state.read_byte(addr_k.wrapping_add(i as u64)).0;
    }
    if memory_state.is_missing() {
        return None;
    }

    let mut witness = ::ecsm::compute_witness(&k, &xg)
        .expect("ECSM witness: executor validates 0 < k < N and xG on curve");

    let mut memw_ops = Vec::with_capacity(15);

    // x11 -> addr_xG (register read at T), x12 -> addr_k (register read at T+1).
    {
        let (val, old_ts) = register_state.read(11);
        let value = pack_register_value(val);
        memw_ops.push(
            MemwOperation::new(true, 2 * 11, value, t, 2, true)
                .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(11, val, t);
    }

    // xG: 4 doubleword reads at T.
    for i in 0..4 {
        let addr = addr_xg.wrapping_add((8 * i) as u64);
        let mut value = [0u32; 8];
        let mut dword = 0u64;
        for j in 0..8 {
            value[j] = witness.x_g[8 * i + j] as u32;
            dword |= (witness.x_g[8 * i + j] as u64) << (8 * j);
        }
        let (_old, old_ts) = memory_state.read_bytes(addr, 8);
        memw_ops.push(MemwOperation::new(false, addr, value, t, 8, true).with_old(value, old_ts));
        memory_state.write_bytes(addr, dword, 8, t);
    }

    // x12 -> addr_k (register read at T+1).
    {
        let (val, old_ts) = register_state.read(12);
        let value = pack_register_value(val);
        memw_ops.push(
            MemwOperation::new(true, 2 * 12, value, t + 1, 2, true)
                .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(12, val, t + 1);
    }

    // k: 4 doubleword reads at T+1.
    for i in 0..4 {
        let addr = addr_k.wrapping_add((8 * i) as u64);
        let mut value = [0u32; 8];
        let mut dword = 0u64;
        for j in 0..8 {
            value[j] = witness.k[8 * i + j] as u32;
            dword |= (witness.k[8 * i + j] as u64) << (8 * j);
        }
        let (_old, old_ts) = memory_state.read_bytes(addr, 8);
        memw_ops
            .push(MemwOperation::new(false, addr, value, t + 1, 8, true).with_old(value, old_ts));
        memory_state.write_bytes(addr, dword, 8, t + 1);
    }

    // x10 -> addr_xR (register read at T + 2, grouped with xR writes per spec ecsm.toml:658).
    {
        let (val, old_ts) = register_state.read(10);
        let value = pack_register_value(val);
        memw_ops.push(
            MemwOperation::new(true, 2 * 10, value, t + 2, 2, true)
                .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(10, val, t + 2);
    }

    // xR writes at T + 2 (4 doublewords).
    for i in 0..4 {
        let addr = addr_xr.wrapping_add((8 * i) as u64);
        let mut value = [0u32; 8];
        let mut dword = 0u64;
        for j in 0..8 {
            value[j] = witness.x_r[8 * i + j] as u32;
            dword |= (witness.x_r[8 * i + j] as u64) << (8 * j);
        }
        let (old_vals, old_ts) = memory_state.read_bytes(addr, 8);
        memw_ops.push(
            MemwOperation::new(false, addr, value, t + 2, 8, false).with_old(old_vals, old_ts),
        );
        memory_state.write_bytes(addr, dword, 8, t + 2);
    }

    // The steps become the ECDAS ops; the ECSM op keeps none (its table and
    // its lookups read the witness's other fields alone).
    let ecdas_ops = std::mem::take(&mut witness.steps)
        .into_iter()
        .map(|step| ecdas::EcdasOperation { timestamp: t, step })
        .collect();
    let ecsm_op = ecsm::EcsmOperation {
        timestamp: t,
        addr_xg,
        addr_k,
        addr_xr,
        witness,
    };

    Some((memw_ops, ecsm_op, ecdas_ops))
}

/// Test-only forgery switch: while set, the ECREC call whose `r` is
/// [`FORGED_ECREC_R`] runs its two chains with their scalars swapped — the first
/// chain `u2·G`, the second `u1·R` — and writes the key `u2·G + u1·R` that gives.
/// The row's scalar columns, relations and `LEN` swap stay consistent, so the only
/// thing that refuses it is the second chain's key `TS + 1`: with both chains keyed
/// at `TS`, the `Bit` messages of the two are one multiset and balance either way.
/// Keyed on `test_ecrec`'s first `r`: a test that runs another program never
/// sees it, but one that runs `test_ecrec` while it is set builds the forged
/// call. So the forging test holds [`ECREC_FORGE_TEST_LOCK`] to write while the
/// switch is set, and every other test that runs `test_ecrec` holds it to read
/// ([`ecrec_forge_free`]).
#[cfg(test)]
pub(crate) static FORGE_ECREC_SWAPPED_CHAINS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Keeps the test that sets [`FORGE_ECREC_SWAPPED_CHAINS`] (the writer) apart
/// from the tests that run `test_ecrec` honestly (the readers), which run
/// beside one another.
#[cfg(test)]
pub(crate) static ECREC_FORGE_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// For a test that runs `test_ecrec`: [`ECREC_FORGE_TEST_LOCK`] to read, so the
/// forgery switch stays off while it holds it. Taken through a poisoned lock.
#[cfg(test)]
pub(crate) fn ecrec_forge_free() -> std::sync::RwLockReadGuard<'static, ()> {
    ECREC_FORGE_TEST_LOCK
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

/// `r` of `test_ecrec`'s first call, little-endian.
#[cfg(test)]
pub(crate) const FORGED_ECREC_R: [u8; 32] = {
    let be: [u8; 32] = [
        0x32, 0x84, 0xba, 0xe4, 0xa1, 0xb6, 0x93, 0xdf, 0xbe, 0x8a, 0xc6, 0x74, 0x00, 0xe4, 0x89,
        0x1f, 0x3b, 0x53, 0x68, 0x1c, 0x51, 0x59, 0xa3, 0x15, 0x56, 0x10, 0x51, 0xf3, 0xd2, 0xc5,
        0x71, 0x39,
    ];
    let mut le = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        le[i] = be[31 - i];
        i += 1;
    }
    le
};

/// Whether [`FORGE_ECREC_SWAPPED_CHAINS`] forges the call on `sig` (its
/// witness is then computed in the walk, so the forgery reaches the key).
#[cfg(test)]
fn forges_ecrec(sig: &[u8; 64]) -> bool {
    let r: [u8; 32] = std::array::from_fn(|i| sig[31 - i]);
    FORGE_ECREC_SWAPPED_CHAINS.load(std::sync::atomic::Ordering::SeqCst) && r == FORGED_ECREC_R
}

/// Applies [`FORGE_ECREC_SWAPPED_CHAINS`] to a computed witness.
#[cfg(test)]
fn forge_ecrec_swapped_chains(w: &mut ::ecsm::EcrecWitness) {
    use std::sync::atomic::Ordering;
    if !FORGE_ECREC_SWAPPED_CHAINS.load(Ordering::SeqCst) || !w.ok || w.r != FORGED_ECREC_R {
        return;
    }
    swap_ecrec_chains(w);
}

/// The forgery of [`FORGE_ECREC_SWAPPED_CHAINS`] on a computed witness, unconditionally.
#[cfg(test)]
pub(crate) fn swap_ecrec_chains(w: &mut ::ecsm::EcrecWitness) {
    let sub_p = |v: &[u8; 32]| {
        let mut out = [0u8; 32];
        let mut borrow = 0i16;
        for i in 0..32 {
            let d = v[i] as i16 - ::ecsm::P_BYTES[i] as i16 - borrow;
            borrow = i16::from(d < 0);
            out[i] = d.rem_euclid(256) as u8;
        }
        out
    };
    let (gx, gy) = ::ecsm::generator_le();
    let (c1, xa, ya) = ::ecsm::ecdas_chain(&w.u2, &gx, &gy).expect("u2·G");
    let (c2, xb, yb) = ::ecsm::ecdas_chain(&w.u1, &w.r, &w.y_r).expect("u1·R");
    let add = ::ecsm::ecdas_add_step(&xa, &ya, &xb, &yb).expect("A ≠ ±B");
    (w.x_a, w.y_a, w.x_b, w.y_b) = (xa, ya, xb, yb);
    (w.x_q, w.y_q) = (add.x_r, add.y_r);
    w.x_a_sub_p = sub_p(&xa);
    w.x_b_sub_p = sub_p(&xb);
    w.x_q_sub_p = sub_p(&add.x_r);
    w.y_q_sub_p = sub_p(&add.y_r);
    (w.len1, w.len2) = (w.len2, w.len1);
    (w.chain1, w.chain2, w.add) = (c1, c2, Some(add));
}

/// The SHA-256 call's register reads: x10 (the state) and x11 (the block)
/// at the call's timestamp `t`, read back unchanged.
fn collect_sha256_register_ops(t: u64, register_state: &mut RegisterState) -> [MemwOperation; 2] {
    [10u8, 11].map(|reg| {
        let (val, old_ts) = register_state.read(reg);
        let value = pack_register_value(val);
        register_state.write(reg, val, t);
        MemwOperation::new(true, 2 * reg as u64, value, t, 2, true)
            .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0])
    })
}

/// One field call (`executor::fp381`): its register reads (`x11` at
/// `T`, `x12` and `x13` at `T + 1`, `x10` at `T + 2`), its word accesses as
/// aligned doubleword MEMW operations (`X`'s words read at `T`, `Y`'s at
/// `T + 1`, the result's written at `T + 2`, the state stamped in that order,
/// so any aliasing reads the stamps the table's messages name), and the
/// call's row. The count walk stamps the same bytes but skips RAM records;
/// the address and operand rules imply exactly three spans of aligned words.
/// `None` when the state lacks an operand (marked missing). A call the
/// executor refuses is an error: no run holds one.
#[allow(clippy::type_complexity)]
fn collect_field_call_ops<const SHAPES_ONLY: bool>(
    field: executor::fp381::Field,
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> Result<
    Option<(
        Vec<MemwOperation>,
        Vec<MemwOperation>,
        super::fp381::Fp381Operation,
    )>,
    Error,
> {
    use executor::fp381::{FieldCall, FieldOp, operands_ok};
    let t = op.timestamp;
    let name = super::fp381::name(field);
    let refused = |why: String| Error::Prover(format!("the {name} call at timestamp {t}: {why}"));
    let addr_d = register_state.read(10).0;
    let addr_x = register_state.read(11).0;
    let addr_y = register_state.read(12).0;
    let operation = register_state.read(13).0;
    operands_ok(field, [addr_d, addr_x, addr_y]).map_err(|e| refused(e.to_string()))?;
    let field_op = FieldOp::from_register(operation)
        .ok_or_else(|| refused(format!("operation {operation}")))?;
    let width = field.words();
    let words = width * field.components();
    let word_of = |bytes: &[u32; 8]| {
        bytes
            .iter()
            .enumerate()
            .fold(0u64, |w, (i, &b)| w | (u64::from(b) & 0xFF) << (8 * i))
    };
    let mut load = |base: u64| {
        let mut value = [[0u64; 6]; 2];
        for i in 0..words {
            let (bytes, _) = memory_state.read_bytes(base + 8 * i as u64, 8);
            value[i / width][i % width] = word_of(&bytes);
        }
        value
    };
    let (x, y) = (load(addr_x), load(addr_y));
    // The result's words too, before any register or memory stamp: a state
    // that lacks one is left as it was.
    if !SHAPES_ONLY {
        for i in 0..words {
            memory_state.read_bytes(addr_d + 8 * i as u64, 8);
        }
    }
    if memory_state.is_missing() {
        return Ok(None);
    }
    let call = FieldCall::new(field, field_op, x, y).map_err(|e| refused(e.to_string()))?;

    let mut registers = Vec::with_capacity(4);
    let mut reg_read = |reg: u8, at: u64, out: &mut Vec<MemwOperation>| {
        let (val, old_ts) = register_state.read(reg);
        let value = pack_register_value(val);
        out.push(
            MemwOperation::new(true, 2 * reg as u64, value, at, 2, true)
                .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(reg, val, at);
    };
    let mut ram = Vec::with_capacity(if SHAPES_ONLY { 0 } else { 3 * words });
    let bytes_of = |word: u64| -> [u32; 8] { word.to_le_bytes().map(u32::from) };
    reg_read(11, t, &mut registers);
    reg_read(12, t + 1, &mut registers);
    reg_read(13, t + 1, &mut registers);
    reg_read(10, t + 2, &mut registers);
    for (base, at, value) in [(addr_x, t, &x), (addr_y, t + 1, &y)] {
        for i in 0..words {
            let addr = base + 8 * i as u64;
            let word = value[i / width][i % width];
            if !SHAPES_ONLY {
                let (_, old_ts) = memory_state.read_bytes(addr, 8);
                ram.push(
                    MemwOperation::new(false, addr, bytes_of(word), at, 8, true)
                        .with_old(bytes_of(word), old_ts),
                );
            }
            memory_state.write_bytes(addr, word, 8, at);
        }
    }
    for i in 0..words {
        let addr = addr_d + 8 * i as u64;
        let word = call.answer.d[i / width][i % width];
        if !SHAPES_ONLY {
            let (old, old_ts) = memory_state.read_bytes(addr, 8);
            ram.push(
                MemwOperation::new(false, addr, bytes_of(word), t + 2, 8, false)
                    .with_old(old, old_ts),
            );
        }
        memory_state.write_bytes(addr, word, 8, t + 2);
    }
    if memory_state.is_missing() {
        return Ok(None);
    }
    let row = super::fp381::Fp381Operation {
        timestamp: t,
        addr_d,
        addr_x,
        addr_y,
        call,
    };
    Ok(Some((registers, ram, row)))
}

/// One bn254 multiplication (`executor::bn254`): its register reads (`x11`
/// at `T`, `x12` and `x13` at `T + 1`, `x10` at `T + 2`), its word accesses
/// as aligned doubleword MEMW operations (`P`'s eight words read at `T`,
/// `K`'s four at `T + 1`, the result's eight written at `T + 2`, the state
/// stamped in that order, so any aliasing reads the stamps the table's
/// messages name), and the call's row with its result (the fast product,
/// `ecsm::bn254::mul`; the finish makes the steps). The shape walk stamps
/// the same bytes but skips RAM records. `None` when the state lacks an
/// operand (marked missing). A call the executor refuses is an error: no run
/// holds one.
#[allow(clippy::type_complexity)]
fn collect_bn254_ops<const SHAPES_ONLY: bool>(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> Result<
    Option<(
        Vec<MemwOperation>,
        Vec<MemwOperation>,
        super::bn254::Bn254Operation,
    )>,
    Error,
> {
    use executor::bn254::{Bn254Call, OP_MUL, operands_ok, point_of_words, words_of_point};
    let t = op.timestamp;
    let name = super::bn254::NAME;
    let refused = |why: String| Error::Prover(format!("the {name} call at timestamp {t}: {why}"));
    let addr_r = register_state.read(10).0;
    let addr_p = register_state.read(11).0;
    let addr_k = register_state.read(12).0;
    let operation = register_state.read(13).0;
    operands_ok([addr_r, addr_p, addr_k]).map_err(|e| refused(e.to_string()))?;
    if operation != OP_MUL {
        return Err(refused(format!("operation {operation}")));
    }
    let word_of = |bytes: &[u32; 8]| {
        bytes
            .iter()
            .enumerate()
            .fold(0u64, |w, (i, &b)| w | (u64::from(b) & 0xFF) << (8 * i))
    };
    let mut load = |base: u64, words: &mut [u64]| {
        for (i, w) in words.iter_mut().enumerate() {
            let (bytes, _) = memory_state.read_bytes(base + 8 * i as u64, 8);
            *w = word_of(&bytes);
        }
    };
    let (mut p, mut k) = ([0u64; 8], [0u64; 4]);
    load(addr_p, &mut p);
    load(addr_k, &mut k);
    // The result's words too, before any register or memory stamp: a state
    // that lacks one is left as it was.
    if !SHAPES_ONLY {
        for i in 0..8 {
            memory_state.read_bytes(addr_r + 8 * i as u64, 8);
        }
    }
    if memory_state.is_missing() {
        return Ok(None);
    }
    let point = point_of_words(&p);
    let r = ::ecsm::bn254::mul(&point, &k).map_err(|e| refused(e.to_string()))?;
    let r_words = words_of_point(&r);

    let mut registers = Vec::with_capacity(4);
    let mut reg_read = |reg: u8, at: u64, out: &mut Vec<MemwOperation>| {
        let (val, old_ts) = register_state.read(reg);
        let value = pack_register_value(val);
        out.push(
            MemwOperation::new(true, 2 * reg as u64, value, at, 2, true)
                .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(reg, val, at);
    };
    let mut ram = Vec::with_capacity(if SHAPES_ONLY { 0 } else { 20 });
    let bytes_of = |word: u64| -> [u32; 8] { word.to_le_bytes().map(u32::from) };
    reg_read(11, t, &mut registers);
    reg_read(12, t + 1, &mut registers);
    reg_read(13, t + 1, &mut registers);
    reg_read(10, t + 2, &mut registers);
    for (base, at, value) in [(addr_p, t, &p[..]), (addr_k, t + 1, &k[..])] {
        for (i, &word) in value.iter().enumerate() {
            let addr = base + 8 * i as u64;
            if !SHAPES_ONLY {
                let (_, old_ts) = memory_state.read_bytes(addr, 8);
                ram.push(
                    MemwOperation::new(false, addr, bytes_of(word), at, 8, true)
                        .with_old(bytes_of(word), old_ts),
                );
            }
            memory_state.write_bytes(addr, word, 8, at);
        }
    }
    for (i, &word) in r_words.iter().enumerate() {
        let addr = addr_r + 8 * i as u64;
        if !SHAPES_ONLY {
            let (old, old_ts) = memory_state.read_bytes(addr, 8);
            ram.push(
                MemwOperation::new(false, addr, bytes_of(word), t + 2, 8, false)
                    .with_old(old, old_ts),
            );
        }
        memory_state.write_bytes(addr, word, 8, t + 2);
    }
    if memory_state.is_missing() {
        return Ok(None);
    }
    let row = super::bn254::Bn254Operation {
        timestamp: t,
        addr_r,
        addr_p,
        addr_k,
        call: Bn254Call { p: point, k, r },
    };
    Ok(Some((registers, ram, row)))
}

/// Call tables as [`Traces::call_tables`] holds them: a kind with its tables.
pub(crate) type CallTableTraces = Vec<(
    crate::call_tables::CallTable,
    Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
)>;

/// The field calls' tables as a block states them: each field's
/// calls in call order, in tables of at most `2^FIELD_CALL_MAX_VARS` rows,
/// in ascending kind order.
pub(crate) fn field_call_tables(
    calls: &[Vec<super::fp381::Fp381Operation>; executor::fp381::Field::ALL.len()],
    pack: bool,
    form: TraceForm,
) -> Result<CallTableTraces, Error> {
    use crate::call_tables::{CallTable, FIELD_CALL_MAX_ROWS};
    let mut out = Vec::new();
    for (field, of) in executor::fp381::Field::ALL.into_iter().zip(calls) {
        if of.is_empty() {
            continue;
        }
        let tables = of
            .chunks(FIELD_CALL_MAX_ROWS)
            .map(|chunk| {
                let rows = chunk.len().next_power_of_two().max(4);
                super::fp381::try_generate_fp381_trace_as(field, chunk, rows, form)
                    .map(|table| packed_if(pack, table))
                    .map_err(Error::Prover)
            })
            .collect::<Result<Vec<_>, _>>()?;
        out.push((CallTable::of_field(field), tables));
    }
    Ok(out)
}

/// The bn254 multiplications' tables as a block states them: their steps in
/// call order, in tables of `cut` rows ([`StreamSkip::bn254_steps_cut`];
/// none when every call has `k = 1`), then the calls in tables of
/// [`crate::call_tables::BN254_CALL_ROWS`] rows; none for no call.
pub(crate) fn bn254_call_tables(
    ops: &[super::bn254::Bn254Operation],
    cut: usize,
    pack: bool,
    form: TraceForm,
) -> Result<CallTableTraces, Error> {
    use crate::call_tables::{BN254_CALL_ROWS, CallTable};
    if ops.is_empty() {
        return Ok(Vec::new());
    }
    let starts = super::bn254_steps::step_starts(ops);
    let total = *starts.last().expect("a start a call and one more");
    let mut out = Vec::new();
    if total > 0 {
        let cuts: Vec<(usize, usize)> = (0..total)
            .step_by(cut)
            .map(|start| (start, (start + cut).min(total)))
            .collect();
        let make = |&(start, end): &(usize, usize)| {
            let rows = (end - start).next_power_of_two().max(4);
            super::bn254_steps::try_generate_steps_trace_as(ops, &starts, (start, end), rows, form)
                .map(|table| packed_if(pack, table))
                .map_err(Error::Prover)
        };
        #[cfg(feature = "parallel")]
        let tables = {
            use rayon::prelude::*;
            cuts.par_iter().map(make).collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let tables = cuts.iter().map(make).collect::<Result<Vec<_>, _>>()?;
        out.push((CallTable::Bn254Steps, tables));
    }
    let calls = ops
        .chunks(BN254_CALL_ROWS)
        .map(|chunk| {
            let rows = chunk.len().next_power_of_two().max(4);
            super::bn254::try_generate_bn254_trace_as(chunk, rows, form)
                .map(|table| packed_if(pack, table))
                .map_err(Error::Prover)
        })
        .collect::<Result<Vec<_>, _>>()?;
    out.push((CallTable::Bn254, calls));
    Ok(out)
}

/// Collects all MEMW ops, the ECREC op and the ECDAS ops for one ECREC ecall;
/// `None`, with nothing collected, when an operand byte is one the memory state
/// does not hold (as [`collect_ecsm_ops`]).
///
/// Timestamp scheme: `x11` register read and the signature reads (8 doublewords)
/// at `T`; `x12` and `x13` register reads and the hash reads (4 doublewords) at
/// `T + 1`; `x10` register read and the output writes (9 doublewords: the key,
/// then the status) at `T + 2`. The ECDAS rows: the first chain at `T`, the
/// second at `T + 1`, the final addition at `T + 2`.
///
/// With `defer` (and the `parallel` feature) the walk recovers the key itself
/// (`ecsm::ecrec_answer_and_chains`, what it writes) and hands the rest of the witness to the
/// pool ([`ecrec::DeferredEcrec`]): the ECREC op then holds it pending and the
/// ECDAS ops are one row that stands for the call's
/// ([`ecdas::EcdasOperation::deferred_ecrec`]), until
/// [`resolve_deferred_ecrec`] puts them in place. Deferred are the calls whose
/// witness runs the two chains: a key, and no key because `A = −B`. A bail,
/// and an `r` that is no curve x (no chain), are computed here.
fn collect_ecrec_ops(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
    defer: ecrec::EcrecDefer<'_>,
) -> Option<(
    Vec<MemwOperation>,
    ecrec::EcrecOperation,
    Vec<ecdas::EcdasOperation>,
)> {
    let t = op.timestamp;
    let addr_out = register_state.read(10).0;
    let addr_sig = register_state.read(11).0;
    let addr_msg = register_state.read(12).0;
    let parity = register_state.read(13).0;

    let mut sig = [0u8; 64];
    let mut msg = [0u8; 32];
    for (i, b) in sig.iter_mut().enumerate() {
        *b = memory_state.read_byte(addr_sig.wrapping_add(i as u64)).0;
    }
    for (i, b) in msg.iter_mut().enumerate() {
        *b = memory_state.read_byte(addr_msg.wrapping_add(i as u64)).0;
    }
    if memory_state.is_missing() {
        return None;
    }
    let (mut witness, pending) = ecrec_witness_or_deferred(&sig, &msg, parity as u8, t, defer);

    let mut memw_ops = Vec::with_capacity(25);
    let mut reg_read = |reg: u8, at: u64, memw_ops: &mut Vec<MemwOperation>| {
        let (val, old_ts) = register_state.read(reg);
        let value = pack_register_value(val);
        memw_ops.push(
            MemwOperation::new(true, 2 * reg as u64, value, at, 2, true)
                .with_old(value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(reg, val, at);
    };
    let mut reads = |base: u64, bytes: &[u8], at: u64, memw_ops: &mut Vec<MemwOperation>| {
        for (i, chunk) in bytes.chunks_exact(8).enumerate() {
            let addr = base.wrapping_add(8 * i as u64);
            let value: [u32; 8] = std::array::from_fn(|j| chunk[j] as u32);
            let dword = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
            let (_old, old_ts) = memory_state.read_bytes(addr, 8);
            memw_ops
                .push(MemwOperation::new(false, addr, value, at, 8, true).with_old(value, old_ts));
            memory_state.write_bytes(addr, dword, 8, at);
        }
    };
    reg_read(11, t, &mut memw_ops);
    reads(addr_sig, &sig, t, &mut memw_ops);
    reg_read(12, t + 1, &mut memw_ops);
    reg_read(13, t + 1, &mut memw_ops);
    reads(addr_msg, &msg, t + 1, &mut memw_ops);
    reg_read(10, t + 2, &mut memw_ops);

    // The written bytes: the key big-endian (zero on a bail and on no key), then the
    // status doubleword.
    let mut out = [0u8; 72];
    for i in 0..32 {
        out[i] = witness.x_q[31 - i];
        out[32 + i] = witness.y_q[31 - i];
    }
    out[64] = witness.status();
    for (i, chunk) in out.chunks_exact(8).enumerate() {
        let addr = addr_out.wrapping_add(8 * i as u64);
        let value: [u32; 8] = std::array::from_fn(|j| chunk[j] as u32);
        let dword = u64::from_le_bytes(chunk.try_into().expect("8 bytes"));
        let (old_vals, old_ts) = memory_state.read_bytes(addr, 8);
        memw_ops.push(
            MemwOperation::new(false, addr, value, t + 2, 8, false).with_old(old_vals, old_ts),
        );
        memory_state.write_bytes(addr, dword, 8, t + 2);
    }

    // The ECDAS rows move out of the witness; the ECREC op keeps none. A
    // deferred call's are one row standing for them.
    let ecdas_ops = if pending.is_some() {
        vec![ecdas::EcdasOperation::deferred_ecrec(t)]
    } else {
        ecrec::take_ecdas_ops(&mut witness, t)
    };
    let ecrec_op = ecrec::EcrecOperation {
        timestamp: t,
        addr_out,
        addr_sig,
        addr_msg,
        witness,
        pending,
        words: false,
    };
    Some((memw_ops, ecrec_op, ecdas_ops))
}

/// The ECREC call's witness at `t`, computed here; or, with `defer`, the key
/// and status alone ([`::ecsm::EcrecWitness::unresolved`] with them set) and the
/// rest queued on the pool: the calls that run the two chains, a key or no key
/// because `A = −B`. Bails, an `r` that is no curve x, a build without the
/// `parallel` feature, and (under test) the call the forgery switch forges are
/// computed here.
fn ecrec_witness_or_deferred(
    sig: &[u8; 64],
    msg: &[u8; 32],
    parity: u8,
    t: u64,
    defer: ecrec::EcrecDefer<'_>,
) -> (
    ::ecsm::EcrecWitness,
    Option<std::sync::Arc<ecrec::DeferredEcrec>>,
) {
    let count = defer.count;
    let defer = defer.on;
    #[cfg(test)]
    let defer = defer && !forges_ecrec(sig);
    #[cfg(feature = "parallel")]
    if defer {
        let (answer, chains) = ::ecsm::ecrec_answer_and_chains(sig, msg, parity);
        // The key, or `None` for no key because `A = −B`.
        let key = match answer {
            ::ecsm::EcrecAnswer::Key(x_be, y_be) => Some(Some((x_be, y_be))),
            ::ecsm::EcrecAnswer::NoKey => Some(None),
            ::ecsm::EcrecAnswer::Bail => None,
        };
        if chains && let Some(key) = key {
            let le = |be: &[u8]| -> [u8; 32] { std::array::from_fn(|i| be[31 - i]) };
            let mut witness =
                ::ecsm::EcrecWitness::unresolved(le(&sig[..32]), le(&sig[32..]), le(msg), parity);
            witness.ok = true;
            match key {
                Some((x_be, y_be)) => {
                    witness.x_q = le(&x_be);
                    witness.y_q = le(&y_be);
                }
                None => witness.inf = true,
            }
            let pending = ecrec::DeferredEcrec::spawn(*sig, *msg, parity, t, count.cloned());
            return (witness, Some(pending));
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (defer, t, count);
    let witness = ::ecsm::compute_ecrec_witness(sig, msg, parity);
    #[cfg(test)]
    let witness = {
        let mut witness = witness;
        forge_ecrec_swapped_chains(&mut witness);
        witness
    };
    (witness, None)
}

/// Completes the ECREC calls a walk deferred ([`collect_ecrec_ops`] with
/// `defer`), in the run's lists: each pending op takes its witness (waiting for
/// the pool, or computing it here), and each row standing for a call's ECDAS
/// rows is replaced by them, in place, so the lists are the ones a walk
/// without deferring makes. The ECDAS list keeps its layout (its block length,
/// or one block when it was built whole). Refuses lists whose standing rows and
/// pending ops do not pair up one for one in order (by timestamp), and a
/// witness whose key or status is not the one the walk wrote. Lists with no
/// pending op are left as they are, unread past the ECREC ops. Returns which
/// calls had their ECDAS rows' lookups counted where they were computed
/// ([`ecrec::EcdasCount`]); with `count_plain`, the lookups of the rows that
/// are no deferred call's counted here under that form.
fn resolve_deferred_ecrec(
    ecdas_ops: &mut BlockVec<ecdas::CompactEcdasOp>,
    ecrec_ops: &mut BlockVec<ecrec::EcrecOperation>,
    count_plain: Option<ecdas::EcdasForm>,
) -> Result<DeferredJoin, Error> {
    if !ecrec_ops.iter().any(|op| op.pending.is_some()) {
        return Ok(DeferredJoin::default());
    }
    let t = std::time::Instant::now();
    let (mut calls, mut waited, mut busy) = (0usize, 0.0f64, 0.0f64);
    let mut join = DeferredJoin {
        joined: true,
        ..DeferredJoin::default()
    };
    let mut rows_by_call = std::collections::VecDeque::new();
    for op in ecrec_ops.iter_mut() {
        let Some(pending) = op.pending.take() else {
            continue;
        };
        if pending.timestamp() != op.timestamp {
            return Err(Error::Prover(format!(
                "the ECREC call at {}: its deferred witness is the call at {}'s",
                op.timestamp,
                pending.timestamp()
            )));
        }
        let (resolved, wait) = pending.take()?;
        if resolved.counted {
            join.counted.push(pending.id());
        } else {
            join.uncounted += 1;
        }
        let w = &resolved.witness;
        if w.status() != op.witness.status() || w.x_q != op.witness.x_q || w.y_q != op.witness.y_q {
            return Err(Error::Prover(format!(
                "the ECREC call at {}: its witness's key is not the key the walk wrote",
                op.timestamp
            )));
        }
        op.witness = resolved.witness;
        rows_by_call.push_back((op.timestamp, resolved.rows));
        calls += 1;
        waited += wait;
        busy += resolved.secs;
    }
    let mut rows = 0usize;
    let list = std::mem::replace(ecdas_ops, BlockVec::new(1));
    *ecdas_ops = list.rebuilt(|row, out| {
        let Some(at) = row.deferred_ecrec() else {
            join.plain_rows += 1;
            if let Some(form) = count_plain {
                let (_, plane) = join
                    .plain
                    .get_or_insert_with(|| (form, bitwise::BitwisePlane::new()));
                ecrec::count_ecdas_rows(plane, std::slice::from_ref(&row), form);
            }
            out.push(row);
            return Ok(());
        };
        match rows_by_call.pop_front() {
            Some((call, call_rows)) if call == at => {
                rows += call_rows.len();
                out.extend(call_rows);
                Ok(())
            }
            other => Err(Error::Prover(format!(
                "the ECDAS row standing for the ECREC call at {at} meets {}",
                other.map_or("no deferred call".to_string(), |(call, _)| format!(
                    "the deferred call at {call}"
                ))
            ))),
        }
    })?;
    if let Some((call, _)) = rows_by_call.front() {
        return Err(Error::Prover(format!(
            "the deferred ECREC call at {call} has no ECDAS row standing for it"
        )));
    }
    build_stamps::mark("p0 ecrec joined");
    eprintln!(
        "BLOCK ECREC DEFERRED: {calls} calls · {rows} ECDAS rows · witnesses {busy:.2}s (summed) · the finish waited {waited:.3}s · joined in {:.3}s",
        t.elapsed().as_secs_f64()
    );
    Ok(join)
}

/// What [`resolve_deferred_ecrec`] found of the ECDAS rows' lookups counted
/// where each deferred call was computed ([`ecrec::EcdasCount`]).
#[derive(Default)]
pub(crate) struct DeferredJoin {
    /// It joined deferred calls (else it read nothing past the ECREC ops).
    joined: bool,
    /// The calls counted, by number ([`ecrec::DeferredEcrec::id`]).
    counted: Vec<u64>,
    /// The calls not counted.
    uncounted: usize,
    /// The ECDAS rows that are no deferred call's.
    plain_rows: usize,
    /// Their lookups, counted under this form, when asked.
    plain: Option<(ecdas::EcdasForm, bitwise::BitwisePlane)>,
}

impl DeferredJoin {
    /// `count` closed; its planes, with the plane of the rows that are no
    /// deferred call's, when together they hold every ECDAS row's lookups
    /// under `form` and no other: every deferred call counted, the calls on
    /// its planes these ([`ecrec::EcdasCount::close`]), and the other rows,
    /// if any, counted here under `form`. Else `None`, and the finish counts
    /// ECDAS's rows from the list.
    pub(crate) fn planes(
        self,
        count: &ecrec::EcdasCount,
        form: ecdas::EcdasForm,
    ) -> Option<Vec<bitwise::BitwisePlane>> {
        let mut planes = count.close(self.counted, form)?;
        if !self.joined || self.uncounted > 0 {
            return None;
        }
        match self.plain {
            Some((plain_form, plane)) if plain_form == form && self.plain_rows > 0 => {
                planes.push(plane);
            }
            None if self.plain_rows == 0 => {}
            _ => return None,
        }
        Some(planes)
    }
}

/// The register accesses one copy ecall makes, all at the raw ECALL timestamp.
///
/// These mirror `copy:c:read_src`, `copy:c:read_count`, `copy:c:read_dst` and
/// `copy:c:read_fd` one for one. `x11` and `x12` are plain reads; `x10 + 244·is_write`
/// is a read-modify-write that returns `dst_res` (the `void*` the `mem*` calls return,
/// or the advanced commit index a `write` needs); and a `write` additionally reads the
/// file descriptor out of `x10` and returns `count` there.
fn collect_copy_register_ops(
    functionality: copy::Functionality,
    timestamp: u64,
    src: u64,
    dst: u64,
    count: u64,
    register_state: &mut RegisterState,
) -> Result<Vec<MemwOperation>, Error> {
    let is_write = functionality == copy::Functionality::Write;
    let mut ops = Vec::with_capacity(4);

    let read_back = |reg: u8, value: u64, register_state: &mut RegisterState| {
        let packed = pack_register_value(value);
        let (_old_value, old_ts) = register_state.read(reg);
        let op = MemwOperation::new(true, 2 * reg as u64, packed, timestamp, 2, true)
            .with_old(packed, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]);
        register_state.write(reg, value, timestamp);
        op
    };

    ops.push(read_back(11, src, register_state));
    ops.push(read_back(12, count, register_state));

    if is_write {
        // `dst` is the running commit index in x254, and `dst_res = dst + count`.
        let (old_index, old_ts) = register_state.read_index();
        // Checked in release, not `debug_assert`: a mismatch here produces a trace
        // that is merely unprovable, surfacing as an opaque Memw bus imbalance. An
        // error names the cause instead, and does it without taking the process
        // down -- these are the prover's own invariants, and a caller proving one
        // run should not lose the others to a panic.
        if u64::from(old_index) != dst {
            return Err(Error::Prover(format!(
                "the commit index in x254 ({old_index}) must be the `write` \
                 destination ({dst})"
            )));
        }
        let new_index = u32::try_from(dst + count).map_err(|_| {
            Error::Prover(format!(
                "commit index {} exceeds u32 range; the COMMIT bus carries it in one \
                 32-bit limb",
                dst + count
            ))
        })?;
        ops.push(
            MemwOperation::new(
                true,
                register::register_base_address(254),
                pack_register_value(u64::from(new_index)),
                timestamp,
                2,
                true,
            )
            .with_old(
                pack_register_value(u64::from(old_index)),
                [old_ts, old_ts, 0, 0, 0, 0, 0, 0],
            ),
        );
        register_state.write_index(new_index, timestamp);

        // x10 carries the file descriptor in and the byte count out. Only stdout is
        // supported, so the AIR pins the old value to 1.
        let (fd, fd_ts) = register_state.read(10);
        if fd != 1 {
            return Err(Error::Prover(format!(
                "ECALL write: x10 (fd) must be 1, got {fd}"
            )));
        }
        ops.push(
            MemwOperation::new(true, 2 * 10, pack_register_value(count), timestamp, 2, true)
                .with_old(pack_register_value(1), [fd_ts, fd_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(10, count, timestamp);
    } else {
        // `dst_res == dst`: the `mem*` calls return their destination unchanged.
        ops.push(read_back(10, dst, register_state));
    }

    Ok(ops)
}

/// Replays one ecall through the unified copy primitive.
///
/// Register operands are read at `T` by [`collect_copy_register_ops`]. For a copy,
/// every source chunk is read at `T` before any destination chunk is written at
/// `T+1`, which is the executor's snapshot semantics even when the regions overlap;
/// a memset inverts that order so each row's read observes the previous row's write.
/// Chunks are eight bytes while at least eight remain, then one byte per tail row —
/// width is a per-row choice the AIR permits at any count, and this is simply the
/// schedule the builder takes.
///
/// `Write` moves its bytes into the COMMIT domain, so it emits no MEMW write at all.
///
/// There is no terminal row: the chain stops on the row that moves the last bytes,
/// where `count == step`. A zero-length call still produces one row — the degenerate
/// `(count, first) = (0, 1)` state — which moves nothing.
fn collect_copy_ops(
    functionality: copy::Functionality,
    timestamp: u64,
    src: u64,
    dst: u64,
    count: u64,
    memory_state: &mut MemoryState,
) -> (Vec<MemwOperation>, Vec<copy::CopyOperation>) {
    let mut memw_ops = Vec::new();
    let mut rows: Vec<copy::CopyOperation> = Vec::new();
    let inverted = functionality == copy::Functionality::Set;
    let is_write = functionality == copy::Functionality::Write;
    let read_ts = timestamp + u64::from(inverted);
    let write_ts = timestamp + 1 - u64::from(inverted);

    let mut offset = 0u64;
    let mut remaining = count;
    let mut first = true;
    // Snapshot order needs every read to land before any write, so the writes of a
    // non-inverted call are held back to a second pass.
    let mut deferred_writes = Vec::new();

    while remaining != 0 {
        let width = executor::vm::instruction::execution::copy_row_width(
            src, dst, offset, remaining, is_write,
        );
        let source_addr = src.wrapping_add(offset);
        let destination_addr = dst.wrapping_add(offset);
        let (value, old_timestamps) = memory_state.read_bytes(source_addr, width as usize);
        let bytes = value.map(|byte| byte as u8);
        let dword = u64::from_le_bytes(bytes);

        if inverted {
            // Write first, at the earlier timestamp, so this row's read sees the
            // previous row's write.
            let (old_values, old_dst_timestamps) =
                memory_state.read_bytes(destination_addr, width as usize);
            memw_ops.push(
                MemwOperation::new(false, destination_addr, value, write_ts, width, false)
                    .with_old(old_values, old_dst_timestamps),
            );
            memory_state.write_bytes(destination_addr, dword, width as usize, write_ts);
            memw_ops.push(
                MemwOperation::new(false, source_addr, value, read_ts, width, true)
                    .with_old(value, old_timestamps),
            );
            memory_state.write_bytes(source_addr, dword, width as usize, read_ts);
        } else {
            memw_ops.push(
                MemwOperation::new(false, source_addr, value, read_ts, width, true)
                    .with_old(value, old_timestamps),
            );
            memory_state.write_bytes(source_addr, dword, width as usize, read_ts);
            if !is_write {
                deferred_writes.push((destination_addr, width, value, dword));
            }
        }

        rows.push(copy::CopyOperation {
            timestamp,
            src: source_addr,
            dst: destination_addr,
            count: remaining,
            width,
            first,
            end: false,
            functionality,
            value: bytes,
        });

        first = false;
        offset += u64::from(width);
        remaining -= u64::from(width);
    }

    for (destination_addr, width, value, dword) in deferred_writes {
        let (old_values, old_timestamps) =
            memory_state.read_bytes(destination_addr, width as usize);
        memw_ops.push(
            MemwOperation::new(false, destination_addr, value, write_ts, width, false)
                .with_old(old_values, old_timestamps),
        );
        memory_state.write_bytes(destination_addr, dword, width as usize, write_ts);
    }

    match rows.last_mut() {
        Some(last) => last.end = true,
        // A zero-length call: one row, first and last, moving nothing. `count - step`
        // borrows out, which is the AIR's proxy for exactly this state.
        None => rows.push(copy::CopyOperation {
            timestamp,
            src,
            dst,
            count: 0,
            width: 1,
            first: true,
            end: true,
            functionality,
            value: [0; 8],
        }),
    }

    (memw_ops, rows)
}

/// Test hook for the schedule, so the COPY unit tests can pin it.
#[cfg(test)]
pub fn copy_row_width_for_test(
    src: u64,
    dst: u64,
    offset: u64,
    remaining: u64,
    is_write: bool,
) -> u8 {
    executor::vm::instruction::execution::copy_row_width(src, dst, offset, remaining, is_write)
}

/// Test hook for the row schedule the production builder actually emits.
///
/// The COPY unit tests build their rows with a local helper, which is fast but means
/// nothing in that file would notice the real builder drifting away from it. This
/// runs `collect_copy_ops` against a fresh memory image and hands back the rows.
#[cfg(test)]
pub fn copy_ops_for_test(
    functionality: copy::Functionality,
    src: u64,
    dst: u64,
    count: u64,
) -> Vec<copy::CopyOperation> {
    let mut memory_state = MemoryState::new();
    collect_copy_ops(functionality, 100, src, dst, count, &mut memory_state).1
}

/// Collects the memory operations and KECCAK rows of a `keccak256` ecall.
///
/// Recomputes the call from the replayed state, as the walk does for every
/// accelerator: x10/x11/x12 (input address, length, digest address) read back
/// at `T`; the input read from memory; one KECCAK row per block
/// ([`keccak::sponge_ops`], the executor's own permutations). The memory
/// traffic mirrors the chip's sends: per block, each lane wholly inside the
/// input as one 8-byte read and each input byte of the lane the input ends in
/// as a 1-byte read, all at `T`; then the 32-byte digest as four 8-byte writes
/// at `T + 1`.
fn collect_keccak256_ops(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> (Vec<MemwOperation>, Vec<KeccakOperation>) {
    let t = op.timestamp;
    let ptr = register_state.read(10).0;
    let len = register_state.read(11).0;
    let out = register_state.read(12).0;
    debug_assert!(
        executor::vm::instruction::execution::keccak256_addresses_ok(ptr, len, out),
        "keccak256 operands must be validated by the executor"
    );

    let blocks = executor::vm::instruction::execution::keccak256_blocks(len) as usize;
    let mut memw_ops = Vec::with_capacity(3 + 17 * blocks + 7 + 4);

    // Bind x10/x11/x12 at T through the memory argument (register reads).
    for (reg, value) in [(10u8, ptr), (11, len), (12, out)] {
        let reg_value = pack_register_value(value);
        let (_old_val, old_ts) = register_state.read(reg);
        memw_ops.push(
            MemwOperation::new(true, 2 * reg as u64, reg_value, t, 2, true)
                .with_old(reg_value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(reg, value, t);
    }

    let input: Vec<u8> = (0..len)
        .map(|i| memory_state.read_byte(ptr.wrapping_add(i)).0)
        .collect();
    #[allow(unused_mut)]
    let mut rows = keccak::sponge_ops(t, ptr, out, &input);
    #[cfg(test)]
    keccak::forge(&mut rows);

    // The reads, block by block, as the chip sends them.
    for row in &rows {
        let sponge = row.sponge.as_ref().expect("a sponge row");
        for lane in 0..keccak::cols::RATE_LANES {
            if sponge.full(lane) {
                if lane == 0 && keccak::dropped(keccak::SpongeCheck::LaneRead) {
                    continue;
                }
                let addr = sponge.src.wrapping_add(8 * lane as u64);
                let (values, old_ts) = memory_state.read_bytes(addr, 8);
                let dword = values
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (b, &v)| acc | (u64::from(v) << (8 * b)));
                memw_ops.push(
                    MemwOperation::new(false, addr, values, t, 8, true).with_old(values, old_ts),
                );
                memory_state.write_bytes(addr, dword, 8, t);
                continue;
            }
            for byte in 0..7 {
                if !sponge.part(lane, byte) {
                    continue;
                }
                let addr = sponge.src.wrapping_add((8 * lane + byte) as u64);
                let (values, old_ts) = memory_state.read_bytes(addr, 1);
                memw_ops.push(
                    MemwOperation::new(false, addr, values, t, 1, true).with_old(values, old_ts),
                );
                memory_state.write_bytes(addr, u64::from(values[0]), 1, t);
            }
        }
    }

    // The digest: the last row's lanes 0..4, at T + 1.
    let last = rows.last().expect("at least one block");
    let out = last.sponge.as_ref().expect("a sponge row").out;
    for (lane, &dword) in last.output.iter().take(4).enumerate() {
        let addr = out.wrapping_add(8 * lane as u64);
        let value: [u32; 8] = std::array::from_fn(|b| ((dword >> (8 * b)) & 0xFF) as u32);
        let (old_vals, old_ts) = memory_state.read_bytes(addr, 8);
        memw_ops.push(
            MemwOperation::new(false, addr, value, t + 1, 8, false).with_old(old_vals, old_ts),
        );
        memory_state.write_bytes(addr, dword, 8, t + 1);
    }

    (memw_ops, rows)
}

/// [`collect_keccak256_ops`] under the word memory format: the same register
/// reads and rows, the rows' memory as words
/// ([`word_walk::keccak256_words`]): KECCAK_W's words on the rows and the
/// MEMW_W rows in `word_rows`. A call whose words the state lacks makes no
/// row (the state is marked missing and the window is refused).
fn collect_keccak256_word_ops(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
    word_rows: &mut WordRows,
    lookups: Option<&mut Vec<BitwiseOperation>>,
) -> Result<(Vec<MemwOperation>, Vec<KeccakOperation>), Error> {
    let t = op.timestamp;
    let ptr = register_state.read(10).0;
    let len = register_state.read(11).0;
    let out = register_state.read(12).0;
    if !executor::vm::instruction::execution::keccak256_addresses_ok(ptr, len, out) {
        return Err(Error::Prover(format!(
            "keccak256 at timestamp {t}: operands the executor refuses"
        )));
    }
    let mut memw_ops = Vec::with_capacity(3);
    for (reg, value) in [(10u8, ptr), (11, len), (12, out)] {
        let reg_value = pack_register_value(value);
        let (_old_val, old_ts) = register_state.read(reg);
        memw_ops.push(
            MemwOperation::new(true, 2 * reg as u64, reg_value, t, 2, true)
                .with_old(reg_value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(reg, value, t);
    }
    let input: Vec<u8> = (0..len)
        .map(|i| memory_state.read_byte(ptr.wrapping_add(i)).0)
        .collect();
    let mut rows = keccak::sponge_ops(t, ptr, out, &input);
    if !word_walk::keccak256_words(&mut rows, ptr, len, out, memory_state, word_rows, lookups)? {
        return Ok((memw_ops, Vec::new()));
    }
    Ok((memw_ops, rows))
}

/// Collects the memory operations for a `Hint` ecall.
///
/// The `hint` ecall writes a 32-byte value (a modular inverse / sqrt) to guest
/// memory *directly* — bypassing the CPU load/store decode — so the trace builder
/// must reproduce that write itself: the value is not carried in the CPU log. We
/// re-derive the operand addresses from the register state (a0/a1/a2 = x10/x11/x12,
/// like ECSM), read the input from the replayed memory, recompute the output with
/// the executor's `compute_hint` (deterministic, same k256 arithmetic), then emit
/// four 8-byte MEMW writes at `out_addr` +0/8/16/24 and advance `memory_state`.
///
/// The input read is intentionally not modeled (a read leaves the value unchanged;
/// the guest supplied the input via ordinary stores). The value itself is
/// unconstrained — soundness lives in the guest's in-circuit verify.
fn collect_hint_ops(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> (Vec<MemwOperation>, hint::HintOperation) {
    let t = op.timestamp;
    let hint_id = register_state.read(10).0;
    let in_addr = register_state.read(11).0;
    let out_addr = register_state.read(12).0;

    let mut memw_ops = Vec::with_capacity(7);

    // Bind a0/a1/a2 (x10/x11/x12) at ts through the memory argument. x12 ties the
    // output-write base below to the ecall's a2; x10 (selector) and x11 (in_addr) pin
    // the operands the HINT table range-checks against the executor's accepted set, so
    // the AIR cannot prove a hint the executor would reject. All three are register
    // reads (old == value; a read leaves the register unchanged). See `tables::hint`.
    for (reg, value) in [(10u8, hint_id), (11, in_addr), (12, out_addr)] {
        let reg_value = pack_register_value(value);
        let (_old_val, old_ts) = register_state.read(reg);
        memw_ops.push(
            MemwOperation::new(true, 2 * reg as u64, reg_value, t, 2, true)
                .with_old(reg_value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(reg, value, t);
    }

    // Read the 32-byte big-endian input from the replayed memory.
    let mut input = [0u8; 32];
    for (i, b) in input.iter_mut().enumerate() {
        *b = memory_state.read_byte(in_addr.wrapping_add(i as u64)).0;
    }

    // Recompute the output exactly as the executor did (the value isn't in the log).
    let out_bytes = executor::vm::instruction::execution::compute_hint(hint_id, &input);

    // Emit the 32-byte output as four 8-byte MEMW writes at ts = T.
    for i in 0..4 {
        let addr = out_addr.wrapping_add((8 * i) as u64);
        let mut value = [0u32; 8];
        let mut dword = 0u64;
        for j in 0..8 {
            let byte = out_bytes[8 * i + j];
            value[j] = byte as u32;
            dword |= (byte as u64) << (8 * j);
        }
        let (old_vals, old_ts) = memory_state.read_bytes(addr, 8);
        memw_ops
            .push(MemwOperation::new(false, addr, value, t, 8, false).with_old(old_vals, old_ts));
        memory_state.write_bytes(addr, dword, 8, t);
    }

    let hint_op = hint::HintOperation {
        timestamp: t,
        out_addr,
        out_bytes,
        hint_id,
        in_addr,
    };
    (memw_ops, hint_op)
}

/// The largest step a CPU row's register slot takes under the in-row register
/// format: its `IS_HALF[ts − prev − 1]` check.
pub(crate) const IN_ROW_MAX_STEP: u64 = 1 << 16;

/// The previous timestamp a CPU row's register slot at `slot_ts` reads under
/// the in-row register format, the register's last access being at `old_ts`:
/// that access itself while the step is in the slot's reach
/// (`slot_ts − old_ts ≤ 2^16`), else `slot_ts − 1`, where a keep-alive moves
/// the register's token first. The one rule the walk's side records (which
/// the card copies as they are), its keep-alive rows and its IS_HALF counts
/// follow.
pub(crate) fn in_row_prev(slot_ts: u64, old_ts: u64) -> u64 {
    if slot_ts - old_ts > IN_ROW_MAX_STEP {
        slot_ts - 1
    } else {
        old_ts
    }
}

/// Where a walk puts a lookup it makes: a list, or straight into a histogram
/// (a sum, so the counts are the list's counted).
trait LookupSink {
    fn take(&mut self, op: BitwiseOperation);
}

struct IgnoreLookups;

impl LookupSink for IgnoreLookups {
    fn take(&mut self, _: BitwiseOperation) {}
}

impl LookupSink for Vec<BitwiseOperation> {
    #[inline]
    fn take(&mut self, op: BitwiseOperation) {
        self.push(op);
    }
}

impl LookupSink for bitwise::BitwiseHistogram {
    #[inline]
    fn take(&mut self, op: BitwiseOperation) {
        self.bump(op);
    }
}

/// A non-word CPU row's register accesses under the in-row register format
/// (`tables::register::RegisterFormat::InRow`): the row checks them itself, so
/// they make no MEMW op. Returns the row's [`super::cpu::CpuSide`]; a slot
/// whose register was last accessed more than [`IN_ROW_MAX_STEP`] ago gets a
/// keep-alive first, a residual register row moving the register's token, value unchanged,
/// to `slot_ts − 1`, which no access of that register can hold (a row's
/// register slots are `ts`, `ts + 1`, `ts + 2`; the slot before `ts` is the
/// previous row's fourth, which no register access takes). Each slot's
/// `IS_HALF` lookup goes to `lookups` (listed, or counted where made). The
/// register state advances as [`collect_register_ops_from_cpu`] advances it.
fn collect_register_ops_in_row<S: LookupSink>(
    op: CpuOp<'_>,
    register_state: &mut RegisterState,
    memw: &mut MemwBuckets,
    lookups: &mut S,
) -> super::cpu::CpuSide {
    let d = &op.decode.fields;
    let mut side = super::cpu::CpuSide::default();
    // The slot's previous timestamp, after a keep-alive where the step is too
    // long, and its range-check lookup.
    let mut slot = |memw: &mut MemwBuckets, reg: u8, value: u64, ts: u64, old_ts: u64| -> u32 {
        let prev = in_row_prev(ts, old_ts);
        if prev != old_ts {
            let v = [value as u32, (value >> 32) as u32];
            memw.register_rows
                .push(RegRow::keep_alive(2 * u64::from(reg), prev, v, old_ts));
        }
        let d = (ts - prev - 1) as u16;
        lookups.take(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            d as u8,
            (d >> 8) as u8,
        ));
        prev as u32
    };
    let ts = op.timestamp;
    if d.read_register1 && d.rs1 != 0 {
        let (_, old_ts) = if d.rs1 == 255 {
            register_state.read_pc()
        } else {
            register_state.read(d.rs1)
        };
        side.prev_ts[0] = slot(memw, d.rs1, op.rv1, ts, old_ts);
        if d.rs1 == 255 {
            register_state.write_pc(op.rv1, ts);
        } else {
            register_state.write(d.rs1, op.rv1, ts);
        }
    }
    if d.read_register2 && d.rs2 != 0 {
        let (_, old_ts) = register_state.read(d.rs2);
        side.prev_ts[1] = slot(memw, d.rs2, op.rv2, ts + 1, old_ts);
        register_state.write(d.rs2, op.rv2, ts + 1);
    }
    if d.write_register && d.rd != 0 {
        let (old_val, old_ts) = register_state.read(d.rd);
        side.prev_ts[2] = slot(memw, d.rd, old_val, ts + 2, old_ts);
        side.old_rd = [old_val as u32, (old_val >> 32) as u32];
        register_state.write(d.rd, op.rvd, ts + 2);
    }
    register_state.write_pc(op.next_pc, ts + 1);
    side
}

/// Collects register read/write operations (M1, M3, M5) from CpuOperation,
/// pushing them into `memw_ops`.
fn collect_register_ops_from_cpu<S: MemwSink>(
    op: CpuOp<'_>,
    register_state: &mut RegisterState,
    memw_ops: &mut S,
) {
    let d = &op.decode.fields;
    // These register accesses happen for every real instruction. For non-word
    // rows the main CPU sends the MEMW lookups; for word (`*W`) rows the CPU32
    // table sends them. Either way the MEMW *table* receives the same record, so
    // we generate it here (in program order, for register-state timestamps).

    // M1: Read rs1 register at timestamp+0
    // Skip x0 (hardwired zero). x255 (the register where the pc is stored) is handled
    // via read_pc/write_pc since regs[] only covers indices 0..31.
    if d.read_register1 && d.rs1 != 0 {
        let reg_value = pack_register_value(op.rv1);
        let reg_addr = 2 * d.rs1 as u64;
        let (_old_val, old_ts) = if d.rs1 == 255 {
            register_state.read_pc()
        } else {
            register_state.read(d.rs1)
        };
        let ts = op.timestamp;
        // Direct fast path: fill a RegRow when routing to MEMW_R; push_reg_access
        // rebuilds the identical MemwOperation only on the (rare) general/aligned
        // fallback. Reads leave the value unchanged, so old == new here.
        memw_ops.push_reg_access(
            reg_addr,
            [reg_value[0], reg_value[1]],
            [reg_value[0], reg_value[1]],
            ts,
            old_ts,
            true,
        );
        if d.rs1 == 255 {
            register_state.write_pc(op.rv1, op.timestamp);
        } else {
            register_state.write(d.rs1, op.rv1, op.timestamp);
        }
    }

    // M3: Read rs2 register at timestamp+1
    if d.read_register2 && d.rs2 != 0 {
        let reg_value = pack_register_value(op.rv2);
        let reg_addr = 2 * d.rs2 as u64;
        let (_old_val, old_ts) = register_state.read(d.rs2);
        let ts = op.timestamp + 1;
        memw_ops.push_reg_access(
            reg_addr,
            [reg_value[0], reg_value[1]],
            [reg_value[0], reg_value[1]],
            ts,
            old_ts,
            true,
        );
        register_state.write(d.rs2, op.rv2, op.timestamp + 1);
    }

    // M5: Write rd register at timestamp+2
    if d.write_register && d.rd != 0 {
        let reg_value = pack_register_value(op.rvd);
        let reg_addr = 2 * d.rd as u64;
        let (old_val, old_ts) = register_state.read(d.rd);
        let old_value = pack_register_value(old_val);
        let ts = op.timestamp + 2;
        memw_ops.push_reg_access(
            reg_addr,
            [reg_value[0], reg_value[1]],
            [old_value[0], old_value[1]],
            ts,
            old_ts,
            false,
        );
        register_state.write(d.rd, op.rvd, op.timestamp + 2);
    }

    // PC register state update (needed for M1 reads when rs1=255, i.e. AUIPC/JAL).
    // The actual PC read/write is now inline in the CPU via memory bus interactions.
    register_state.write_pc(op.next_pc, op.timestamp + 1);
}

// =============================================================================
// CPU32 (word `*W` instruction) op-generation
// =============================================================================

/// The raw ALU result `res` for a CPU32 row, matching what the dispatched chip
/// (or the ADD/SUB fast-path) computes from the sign-extended `arg1`/`arg2`.
fn cpu32_res(c: &cpu32::Cpu32Operation, arg1: u64, arg2: u64) -> u64 {
    use crate::tables::types::alu_op;
    if c.add {
        return arg1.wrapping_add(arg2);
    }
    if c.sub {
        return arg1.wrapping_sub(arg2);
    }
    if !c.alu {
        return 0;
    }
    let op = c.alu_flags & 0x1F;
    let signed = (c.alu_flags >> 5) & 1 == 1;
    let s2_or_inv = (c.alu_flags >> 6) & 1 == 1;
    let muldiv = (c.alu_flags >> 7) & 1 == 1;
    if op == alu_op::SHIFT || op == alu_op::SHIFTW {
        // The ALU bus carries the chip's raw OUT (not the sign-extended value);
        // CPU32 sign-extends it to rvd.
        ShiftOperation::new(arg1, arg2, s2_or_inv, signed, true).compute_out()
    } else if op == alu_op::MUL {
        MulOperation::new(arg1, signed, arg2, s2_or_inv)
            .compute_product()
            .0
    } else if op == alu_op::DIVREM {
        let d = DvrmOperation::new(arg1, arg2, signed);
        if muldiv {
            d.compute_remainder()
        } else {
            d.compute_quotient()
        }
    } else {
        0
    }
}

/// Builds the CPU32 row for a word (`*W`) instruction. `op.rv1/rv2/rvd` carry the
/// real register values (the main CPU delegate row zeroes its own columns).
fn build_cpu32_op(op: CpuOp<'_>) -> cpu32::Cpu32Operation {
    let f = &op.decode.fields;
    let mut c = cpu32::Cpu32Operation {
        timestamp: op.timestamp,
        pc: op.decode.pc,
        rs1: f.rs1,
        read_register1: f.read_register1,
        rv1: op.rv1,
        rs2: f.rs2,
        read_register2: f.read_register2,
        rv2: op.rv2,
        imm: op.decode.imm,
        res: 0,
        rd: f.rd,
        write_register: f.write_register,
        alu: f.alu,
        alu_flags: f.alu_flags,
        add: f.add,
        sub: f.sub,
        half_instruction_length: f.half_instruction_length,
    };
    let aux = c.compute_aux();
    c.res = cpu32_res(&c, aux.arg1, aux.arg2);
    c
}

/// The BITWISE-table lookups a CPU32 row sends: 5×ARE_BYTES (byte fields),
/// 8×IS_HALF (rv1/rv2 low-word halves + the 4 res halves), 1×BYTE_ALU (extracts
/// the signed bit from `alu_flags`), and the MSB16 sign bits: `res` always, plus
/// `rv1`/`rv2` only when `signed` (their MSB16 is gated by the `signed` column).
fn collect_cpu32_bitwise(c: &cpu32::Cpu32Operation) -> Vec<BitwiseOperation> {
    let mut ops = Vec::with_capacity(17);
    let half = |v: u64, sh: u32| ((v >> sh) & 0xFFFF) as u16;
    let push_half = |ops: &mut Vec<BitwiseOperation>, kind, h: u16| {
        ops.push(BitwiseOperation::halfword(
            kind,
            (h & 0xFF) as u8,
            (h >> 8) as u8,
        ));
    };

    for b in [c.half_instruction_length, c.alu_flags, c.rs1, c.rs2, c.rd] {
        ops.push(BitwiseOperation::single_byte(
            BitwiseOperationType::AreBytes,
            b,
        ));
    }
    // IS_HALF: rv1[0],rv1[1],rv2[0],rv2[1],res[0..3]
    let rv1_h0 = half(c.rv1, 0);
    let rv1_h1 = half(c.rv1, 16);
    let rv2_h0 = half(c.rv2, 0);
    let rv2_h1 = half(c.rv2, 16);
    for h in [rv1_h0, rv1_h1, rv2_h0, rv2_h1] {
        push_half(&mut ops, BitwiseOperationType::IsHalf, h);
    }
    for i in 0..4 {
        push_half(&mut ops, BitwiseOperationType::IsHalf, half(c.res, i * 16));
    }
    // BYTE_ALU[AND, X=32, Y=alu_flags] -> 32*signed (extract signed bit).
    ops.push(BitwiseOperation::byte_op(
        BitwiseOperationType::ByteAluAnd,
        32,
        c.alu_flags,
    ));
    // MSB16 on the high half of each low word. `rv1`/`rv2` are gated by `signed`
    // (the SIGN template's `signed` multiplicity — no lookup when zero-extending);
    // `res` is always sent (μ), since the `*W` result is always sign-extended.
    if c.signed() {
        push_half(&mut ops, BitwiseOperationType::Msb16, rv1_h1);
        push_half(&mut ops, BitwiseOperationType::Msb16, rv2_h1);
    }
    push_half(&mut ops, BitwiseOperationType::Msb16, half(c.res, 16));
    ops
}

/// The ALU-chip op a word ALU instruction dispatches (SHIFT/MUL/DVRM). ADDW/SUBW
/// are the CPU32 ADD/SUB fast-path (no external chip), returning `None`.
#[allow(clippy::type_complexity)]
fn cpu32_chip_op(
    c: &cpu32::Cpu32Operation,
    shift_ops: &mut Vec<ShiftOperation>,
    mul_ops: &mut Vec<(MulOperation, bool)>,
    dvrm_ops: &mut Vec<(DvrmOperation, bool)>,
) {
    use crate::tables::types::alu_op;
    if c.add || c.sub || !c.alu {
        return;
    }
    let aux = c.compute_aux();
    let op = c.alu_flags & 0x1F;
    let signed = aux.signed;
    let s2_or_inv = (c.alu_flags >> 6) & 1 == 1;
    let muldiv = (c.alu_flags >> 7) & 1 == 1;
    if op == alu_op::SHIFT || op == alu_op::SHIFTW {
        shift_ops.push(ShiftOperation::new(
            aux.arg1, aux.arg2, s2_or_inv, signed, true,
        ));
    } else if op == alu_op::MUL {
        mul_ops.push((
            MulOperation::new(aux.arg1, signed, aux.arg2, s2_or_inv),
            muldiv,
        ));
    } else if op == alu_op::DIVREM {
        dvrm_ops.push((DvrmOperation::new(aux.arg1, aux.arg2, signed), muldiv));
    }
}

/// Collects HALT finalization MEMW operations for all 33 registers.
///
/// Per spec (halt.toml): at timestamp 2^32-1, HALT finalizes the GP registers:
/// - x1-x9, x11-x31: write 0 (zeroize)
/// - x10: read (verify exit code = 0; if x10 ≠ 0, proof fails via bus mismatch)
///
/// The PC (x255) is NOT finalized here — it is handled on the inline-PC `memory`
/// bus by the HALT chip's consume_pc/emit_pc plus the CPU padding chain (its
/// REGISTER final token is set separately by the caller, at the last padding
/// timestamp). Also updates `register_state` so `to_final_state_map()` reflects
/// the finalized GP register values.
fn collect_halt_ops(register_state: &mut RegisterState) -> Vec<MemwOperation> {
    let mut ops = Vec::with_capacity(32);
    let ts = halt::HALT_TIMESTAMP;

    // x1-x9: write 0
    for i in 1..=9u8 {
        let (old_val, old_ts) = register_state.read(i);
        let old_value = pack_register_value(old_val);
        let old_timestamps = [old_ts, old_ts, 0, 0, 0, 0, 0, 0];
        let memw_op = MemwOperation::new(true, 2 * i as u64, [0; 8], ts, 2, false)
            .with_old(old_value, old_timestamps);
        ops.push(memw_op);
        register_state.write(i, 0, ts);
    }

    // x10: read with old=0 at ts=2^32-1 (enforce exit_code=0)
    // Per spec halt:c:read_zero_exit_code: old=0 enforces x10 was 0 at halt.
    // Non-zero exit code → bus imbalance → proof failure.
    {
        let (old_val, old_ts) = register_state.read(10);
        let old_value = pack_register_value(old_val);
        let old_timestamps = [old_ts, old_ts, 0, 0, 0, 0, 0, 0];
        let memw_op =
            MemwOperation::new(true, 20, [0; 8], ts, 2, true).with_old(old_value, old_timestamps);
        ops.push(memw_op);
        register_state.write(10, 0, ts);
    }

    // x11-x31: write 0
    for i in 11..=31u8 {
        let (old_val, old_ts) = register_state.read(i);
        let old_value = pack_register_value(old_val);
        let old_timestamps = [old_ts, old_ts, 0, 0, 0, 0, 0, 0];
        let memw_op = MemwOperation::new(true, 2 * i as u64, [0; 8], ts, 2, false)
            .with_old(old_value, old_timestamps);
        ops.push(memw_op);
        register_state.write(i, 0, ts);
    }

    // x255 (PC) is finalized via the inline-PC `memory` bus + REGISTER table, not
    // via a MEMW write at 2^32-1. See `collect_halt_ops` doc and the PC finalization
    // in the caller.

    ops
}

// =============================================================================
// Phase 3: MEMW → LT
// =============================================================================

/// Collects LT operations from MEMW for timestamp ordering.
/// Collect MEMW operations for a KeccakPermute ECALL.
///
/// Generates 25 read operations (input lanes at timestamp) and 25 write
/// operations (output lanes at timestamp+1). Each operation is 8 bytes wide.
fn collect_keccak_memw_ops(
    op: CpuOp<'_>,
    input: &[u64; 25],
    output: &[u64; 25],
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> Vec<MemwOperation> {
    let ts = op.timestamp;
    let state_addr = op.keccak_state_addr();
    let mut memw_ops = Vec::with_capacity(26); // 1 register read + 25 lane ops

    // Per spec (keccak:c:read_addr): read register x10 to get state_addr
    {
        let reg_value = pack_register_value(state_addr);
        let reg_addr = 2 * 10u64; // x10 → address 20
        let (_old_val, old_ts) = register_state.read(10);
        let old_timestamps = [old_ts, old_ts, 0, 0, 0, 0, 0, 0];
        let memw_op = MemwOperation::new(true, reg_addr, reg_value, ts, 2, true)
            .with_old(reg_value, old_timestamps);
        memw_ops.push(memw_op);
        register_state.write(10, state_addr, ts);
    }

    // Per spec (keccak:c:load_store_state): single combined read+write MEMW per lane.
    // input = [0, state_ptr, output_state, timestamp, 0, 0, 1], output = input_state
    // The MEMW table sees: old=input_state, value=output_state, is_read=true.
    for (lane_idx, (&in_lane, &out_lane)) in input.iter().zip(output.iter()).enumerate() {
        let lane_addr = state_addr
            .checked_add(lane_idx as u64 * 8)
            .expect("keccak state address range must be validated by the executor");

        let mut old_bytes = [0u32; 8];
        let mut old_timestamps = [0u64; 8];
        for b in 0..8 {
            old_bytes[b] = ((in_lane >> (b * 8)) & 0xFF) as u32;
            let byte_addr = lane_addr
                .checked_add(b as u64)
                .expect("keccak state address range must be validated by the executor");
            let (_old_val, old_ts) = memory_state.read_byte(byte_addr);
            old_timestamps[b] = old_ts;
        }

        let mut value_bytes = [0u32; 8];
        for (b, byte) in value_bytes.iter_mut().enumerate() {
            *byte = ((out_lane >> (b * 8)) & 0xFF) as u32;
        }

        let memw_op = MemwOperation::new(false, lane_addr, value_bytes, ts, 8, true)
            .with_old(old_bytes, old_timestamps);
        memw_ops.push(memw_op);

        // Update memory state
        for (b, &val) in value_bytes.iter().enumerate() {
            let byte_addr = lane_addr
                .checked_add(b as u64)
                .expect("keccak state address range must be validated by the executor");
            memory_state.write_byte(byte_addr, val as u8, ts);
        }
    }

    memw_ops
}

#[cfg(test)]
thread_local! {
    /// ★ TEST-ONLY — suppresses BLAKE3's *side* contributions to the shared tables.
    ///
    /// A BLAKE3 syscall touches four things: the BLAKE3 table itself, the Ecall bus
    /// (CPU sends, BLAKE3 receives), MEMW (it reads and writes the state region),
    /// and BITWISE (its XORs and byte checks). Omitting the BLAKE3 table from a
    /// proof therefore unbalances FOUR buses at once, and the resulting rejection
    /// says nothing about which one did the work — the omission forgery would be
    /// rejected identically if the Ecall receiver did not exist at all.
    ///
    /// Setting this builds the trace with the MEMW and BITWISE contributions left
    /// out, so those two balance without the table and **Ecall is the only
    /// unmatched interaction left**. That is what makes the forgery test in
    /// `prove_elfs_tests` a test of the Ecall argument rather than of arithmetic
    /// that would hold anyway.
    ///
    /// It exists behind `cfg(test)` because it builds a trace that does not
    /// describe the execution: nothing may prove under it except a deliberate
    /// forgery.
    pub(crate) static STRIP_BLAKE3_SIDE_EFFECTS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn strip_blake3_side_effects() -> bool {
    STRIP_BLAKE3_SIDE_EFFECTS.with(|c| c.get())
}

#[cfg(not(test))]
pub(crate) fn strip_blake3_side_effects() -> bool {
    false
}

/// Phase 4's per-op BITWISE sources, cut into slices of whole ops ([`p4_slice_len`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum P4Source {
    Lt,
    Mul,
    Dvrm,
    Branch,
    Shift,
    Bytewise,
    Eq,
    Store,
    MemwAligned,
    Keccak,
    Ecdas,
}

/// Ops per slice of a phase-4 source. MUL and DVRM deduplicate their bit-gated lookups per
/// instance, so each of their slices is one instance (`mul_chunk` / `dvrm_chunk` rows, from the
/// first op); the others are sums over their ops, so any cut counts the same and the length
/// only bounds a slice's list of lookups (KECCAK sends about 5,000 per permutation).
fn p4_slice_len(source: P4Source, mul_chunk: usize, dvrm_chunk: usize) -> usize {
    match source {
        P4Source::Mul => mul_chunk.max(1),
        P4Source::Dvrm => dvrm_chunk.max(1),
        P4Source::MemwAligned => 1 << 22,
        P4Source::Keccak => 1 << 11,
        P4Source::Ecdas => 1 << 16,
        P4Source::Lt
        | P4Source::Branch
        | P4Source::Shift
        | P4Source::Bytewise
        | P4Source::Eq
        | P4Source::Store => 1 << 20,
    }
}

/// Collect the MEMW operations and the chip group for one Blake3Absorb ECALL.
///
/// The four operands come from the register state the way ECSM's and HINT's do
/// — the CPU row carries nothing useful for an ecall that expands to a group.
/// Every access happens at the ecall's single timestamp, which is why the ABI
/// requires the control and message regions to be disjoint — an overlap would
/// touch one address twice at one timestamp, and no trace can do that:
///
///   Per address, MEMW's genesis and finalization tokens have cardinality one,
///   so that address's accesses form a perfect matching between produced and
///   consumed tokens — a disjoint union of paths and cycles. Every edge carries
///   `old_ts < ts` strictly, so no cycle closes, leaving a single strictly
///   increasing path. Its timestamps are pairwise distinct, for ANY pair of
///   accesses rather than only adjacent ones.
///
/// (The shorter form — "the pair would need `LT(T, T) → 1`" — is not enough on
/// its own: the second access could consume an OLDER token instead of the one
/// the first produced. The matching argument is what rules that out.)
///
/// The message is read but never written, so `memory_state` is untouched by the
/// block reads; only `cv_out` advances it.
fn collect_blake3_absorb_ops(
    op: CpuOp<'_>,
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> (Vec<MemwOperation>, blake3::Blake3AbsorbOperation) {
    use executor::vm::instruction::execution::{BLAKE3_ABSORB_CV_OUT_DWORD, BLAKE3_BLOCK_BYTES};

    let ts = op.timestamp;
    let ctrl_addr = register_state.read(10).0;
    let msg_addr = register_state.read(11).0;
    let num_blocks = register_state.read(12).0;
    let first_flags = register_state.read(13).0;
    let num_blocks_usize =
        usize::try_from(num_blocks).expect("absorb block count must be validated by the executor");

    // 4 register reads + 4 cv_in dwords + 8 dwords per block + 4 cv_out dwords.
    let mut memw_ops = Vec::with_capacity(12 + num_blocks_usize * 8);

    // Bind x10..x13 at ts through the memory argument (reads: old == value).
    for (reg, value) in [
        (10u8, ctrl_addr),
        (11, msg_addr),
        (12, num_blocks),
        (13, first_flags),
    ] {
        let reg_value = pack_register_value(value);
        let (_old_val, old_ts) = register_state.read(reg);
        memw_ops.push(
            MemwOperation::new(true, 2 * reg as u64, reg_value, ts, 2, true)
                .with_old(reg_value, [old_ts, old_ts, 0, 0, 0, 0, 0, 0]),
        );
        register_state.write(reg, value, ts);
    }

    // A pure 8-byte read: `old == value`, the content unchanged. It still
    // advances the address's timestamp, because MEMW models every access as
    // consuming the (addr, old_ts, old_value) token and producing (addr, ts,
    // value) — a read that left the token alone would leave the next access
    // claiming an `old_timestamp` no longer in flight.
    let mut read_dword = |addr: u64, memw_ops: &mut Vec<MemwOperation>| -> u64 {
        let (vals, old_ts) = memory_state.read_bytes(addr, 8);
        let mut dw = 0u64;
        for (b, &v) in vals.iter().enumerate() {
            dw |= (v as u64) << (8 * b);
        }
        memw_ops.push(MemwOperation::new(false, addr, vals, ts, 8, true).with_old(vals, old_ts));
        memory_state.write_bytes(addr, dw, 8, ts);
        dw
    };

    // cv_in: control dwords 0..4, read into the same `h` columns single mode uses.
    let mut cv_in = [0u32; 8];
    for k in 0..4u64 {
        let dw = read_dword(ctrl_addr + k * 8, &mut memw_ops);
        cv_in[2 * k as usize] = dw as u32;
        cv_in[2 * k as usize + 1] = (dw >> 32) as u32;
    }

    // The message blocks, read in place.
    let mut blocks = Vec::with_capacity(num_blocks_usize);
    for i in 0..num_blocks {
        let block_addr = msg_addr + i * BLAKE3_BLOCK_BYTES;
        let mut m = [0u32; 16];
        for k in 0..8u64 {
            let dw = read_dword(block_addr + k * 8, &mut memw_ops);
            m[2 * k as usize] = dw as u32;
            m[2 * k as usize + 1] = (dw >> 32) as u32;
        }
        blocks.push(m);
    }

    let mut absorb_op = blake3::Blake3AbsorbOperation {
        timestamp: ts,
        ctrl_addr,
        msg_addr,
        first_flags: first_flags as u32,
        cv_in,
        blocks,
        old_cv_out: [0; 32],
    };

    // cv_out: control dwords 4..8, written on the group's END row with the
    // chaining value the chain bus delivers there. `expand_absorb` is the same
    // function the trace filler runs, so this cannot disagree with the row it
    // is the write for.
    let rows = blake3::expand_absorb(&absorb_op);
    let final_cv = rows.last().expect("an absorb group has at least 2 rows").h;
    for k in 0..4u64 {
        let addr = ctrl_addr + (BLAKE3_ABSORB_CV_OUT_DWORD + k) * 8;
        let dw = (final_cv[2 * k as usize] as u64) | ((final_cv[2 * k as usize + 1] as u64) << 32);
        let mut value = [0u32; 8];
        for (j, slot) in value.iter_mut().enumerate() {
            *slot = ((dw >> (8 * j)) & 0xFF) as u32;
        }
        let (old_vals, old_ts) = memory_state.read_bytes(addr, 8);
        for (j, &v) in old_vals.iter().enumerate() {
            absorb_op.old_cv_out[k as usize * 8 + j] = v as u8;
        }
        memw_ops
            .push(MemwOperation::new(false, addr, value, ts, 8, true).with_old(old_vals, old_ts));
        memory_state.write_bytes(addr, dw, 8, ts);
    }

    (memw_ops, absorb_op)
}

/// Collect MEMW operations for a Blake3Compress ECALL.
///
/// One register read of x10 plus 22 dword ops at the call's timestamp: the 14
/// input dwords are pure reads (old = value = the input bytes, re-written at
/// `ts` like a LOAD), the 8 output dwords write the compression output over
/// the previous content.
fn collect_blake3_memw_ops(
    op: CpuOp<'_>,
    words: &[u32; 28],
    out: &[u32; 16],
    memory_state: &mut MemoryState,
    register_state: &mut RegisterState,
) -> Vec<MemwOperation> {
    let ts = op.timestamp;
    let state_addr = op.blake3_state_addr();
    let mut memw_ops = Vec::with_capacity(23); // 1 register read + 22 dword ops

    // Read register x10 to bind state_addr (same as keccak:c:read_addr).
    {
        let reg_value = pack_register_value(state_addr);
        let reg_addr = 2 * 10u64; // x10 -> address 20
        let (_old_val, old_ts) = register_state.read(10);
        let old_timestamps = [old_ts, old_ts, 0, 0, 0, 0, 0, 0];
        let memw_op = MemwOperation::new(true, reg_addr, reg_value, ts, 2, true)
            .with_old(reg_value, old_timestamps);
        memw_ops.push(memw_op);
        register_state.write(10, state_addr, ts);
    }

    for k in 0..22usize {
        let dword_addr = state_addr
            .checked_add(k as u64 * 8)
            .expect("blake3 state address range must be validated by the executor");

        // The dword's new value: input dwords re-write their own bytes, output
        // dwords write the compression output.
        let dw = if k < 14 {
            (words[2 * k] as u64) | ((words[2 * k + 1] as u64) << 32)
        } else {
            let o = k - 14;
            (out[2 * o] as u64) | ((out[2 * o + 1] as u64) << 32)
        };
        let mut value_bytes = [0u32; 8];
        for (b, byte) in value_bytes.iter_mut().enumerate() {
            *byte = ((dw >> (b * 8)) & 0xFF) as u32;
        }

        let mut old_bytes = [0u32; 8];
        let mut old_timestamps = [0u64; 8];
        for b in 0..8 {
            let byte_addr = dword_addr
                .checked_add(b as u64)
                .expect("blake3 state address range must be validated by the executor");
            let (old_val, old_ts) = memory_state.read_byte(byte_addr);
            old_bytes[b] = old_val as u32;
            old_timestamps[b] = old_ts;
        }

        let memw_op = MemwOperation::new(false, dword_addr, value_bytes, ts, 8, true)
            .with_old(old_bytes, old_timestamps);
        memw_ops.push(memw_op);

        for (b, &val) in value_bytes.iter().enumerate() {
            let byte_addr = dword_addr
                .checked_add(b as u64)
                .expect("blake3 state address range must be validated by the executor");
            memory_state.write_byte(byte_addr, val as u8, ts);
        }
    }

    memw_ops
}

///
/// From spec memw.md:
/// - MEMW-C4 through MEMW-C7: old_timestamp[i] < timestamp (based on width)
///
/// Returns: Vec of LT operations
fn collect_lt_from_memw(memw_ops: &[MemwOperation]) -> Vec<LtOperation> {
    let mut lt_ops = Vec::with_capacity(memw_ops.len() * 8);
    lt_ops.extend(
        memw_ops
            .iter()
            .flat_map(memw_lt_pairs)
            .map(|(old, ts)| LtOperation::new(old, ts, false)),
    );
    lt_ops
}

/// One MEMW op's timestamp comparisons `(old timestamp, timestamp)`, each
/// `old < timestamp`, in its checks' order: MEMW-C4 `old_timestamp[0]` (every
/// access), MEMW-C5 `[1]` (width ≥ 2), MEMW-C6 `[2]`, `[3]` (width ≥ 4), MEMW-C7
/// `[4..8]` (width 8). The pairs [`collect_lt_from_memw`] makes its LT ops of
/// and the hand-out appends to LT's memory list ([`CompactLt::extend_pairs`]).
pub(crate) fn memw_lt_pairs(op: &MemwOperation) -> impl Iterator<Item = (u64, u64)> + '_ {
    let n = 1
        + usize::from(op.width >= 2)
        + 2 * usize::from(op.width >= 4)
        + 4 * usize::from(op.width == 8);
    op.old_timestamp[..n]
        .iter()
        .map(move |&old| (old, op.timestamp))
}

/// One MEMW_A row's timestamp comparison `(old timestamp, timestamp)`, if it
/// asks LT for one ([`memw_aligned::AlignedRow::lt_pair`]: a
/// [`MemwAlignedOrder::Limbs`] row proves its order itself): the pair
/// [`collect_lt_from_memw_aligned`] makes its LT op of and the hand-out appends
/// to LT's memory list ([`CompactLt::extend_pairs`]).
pub(crate) fn memw_aligned_lt_pair(op: &memw_aligned::AlignedRow) -> Option<(u64, u64)> {
    op.lt_pair()
}

/// Collects LT operations from MEMW_A for timestamp ordering.
///
/// Each aligned operation in [`MemwAlignedOrder::Lt`] has a single
/// old_timestamp < timestamp check; one in [`MemwAlignedOrder::Limbs`] none.
fn collect_lt_from_memw_aligned(memw_aligned_ops: &[memw_aligned::AlignedRow]) -> Vec<LtOperation> {
    // Address overflow LT checks (R1-R3 in MEMW) are intentionally absent.
    // Alignment guarantees addr + (width-1) never wraps: the largest width-N
    // aligned address is 2^64-N, and 2^64-N+(N-1) = 2^64-1, so no u64 overflow.
    memw_aligned_ops
        .iter()
        .filter_map(memw_aligned_lt_pair)
        .map(|(old, ts)| LtOperation::new(old, ts, false))
        .collect()
}

/// Checks whether a MEMW operation qualifies for the aligned fast path (MEMW_A).
///
/// An operation is aligned if:
/// 1. For width > 1: base_address is aligned to width (low bits are zero)
/// 2. All accessed bytes share the same old_timestamp
fn is_aligned_op(op: &MemwOperation) -> bool {
    let low = (op.base_address & 0xFFFF_FFFF) as u32;
    let width = op.width as u32;

    // Check alignment (trivially true for width=1)
    if width > 1 && (low & (width - 1)) != 0 {
        return false;
    }

    // Check uniform old_timestamp
    for i in 1..op.width as usize {
        if op.old_timestamp[i] != op.old_timestamp[0] {
            return false;
        }
    }

    true
}

/// Collects bitwise lookups from MEMW_A operations.
///
/// Per operation, in the order of its interactions
/// ([`memw_aligned::bus_interactions_for`]):
/// - 1 IS_HALF for alignment check: IS_HALF[base_address[0] + mask]
/// - a [`MemwAlignedOrder::Limbs`] row: 2 IS_HALF, the step's limbs
///   (IS_HALF[d0], IS_HALF[d1])
///
/// IS_HALF[base_address[i]] for i ∈ [0, 1] and IS_WORD[base_address[2]] are
/// assumptions — the caller's (CPU's) responsibility.
fn collect_bitwise_from_memw_aligned(ops: &[memw_aligned::AlignedRow]) -> Vec<BitwiseOperation> {
    let mut bitwise_ops = Vec::with_capacity(ops.len());

    for op in ops {
        let low_half = (op.base_address() & 0xFFFF) as u32;
        let mask: u32 = match op.width() {
            2 => 1,
            4 => 3,
            8 => 7,
            _ => 0,
        };

        // IS_HALF[base_address[0] + mask]
        let value = low_half + mask;
        debug_assert!(
            value <= 0xFFFF,
            "misaligned: base_address[0] + mask overflows halfword"
        );
        let x = (value & 0xFF) as u8;
        let y = ((value >> 8) & 0xFF) as u8;
        bitwise_ops.push(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            x,
            y,
        ));
        if op.limbs() {
            let (d0, d1) = op.step_limbs();
            for limb in [d0, d1] {
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    limb as u8,
                    (limb >> 8) as u8,
                ));
            }
        }
    }

    bitwise_ops
}

/// A test's view of the routing: the table [`classify_memw`] sends `op` to
/// under `order`.
#[cfg(test)]
pub(crate) fn route_for_test(op: &MemwOperation, order: MemwAlignedOrder) -> &'static str {
    match classify_memw(op, order) {
        MemwRoute::Register => "MEMW_R",
        MemwRoute::Aligned => "MEMW_A",
        MemwRoute::General => "MEMW",
    }
}

/// MEMW_A's creation site refuses, with an error and no row, a step the
/// limbs cannot carry, whatever routed it there (a routing bug, simulated by
/// handing the op to the creation site directly): the bucket keeps the
/// refusal and the walk returns it ([`walk_cpu_ops`]'s last line; HALT's rows
/// in `collect_all_ops` and the windowed `assemble`). LT's form takes any order.
#[cfg(test)]
mod memw_aligned_refusal_tests {
    use super::*;

    fn op(old: u64, ts: u64) -> MemwOperation {
        MemwOperation::new(false, 0x2000, [1; 8], ts, 8, true).with_old([0; 8], [old; 8])
    }

    #[test]
    fn a_limbs_row_for_a_step_that_does_not_fit_is_refused_with_an_error() {
        for (old, ts) in [
            (5u64, 5 + (1 << 32)),
            ((1 << 32) - 1, 1 << 32),
            (9, 9),
            (10, 9),
        ] {
            let mut limbs = MemwBuckets::with_register_capacity(0, MemwAlignedOrder::Limbs);
            limbs.push_aligned(&op(old, ts));
            limbs.push_aligned(&op(1, 4));
            assert_eq!(limbs.aligned.len(), 1, "{old:#x} → {ts:#x}: no row of it");
            match limbs.refusal() {
                Err(Error::Prover(why)) => assert!(why.starts_with("MEMW_A: "), "{why}"),
                other => panic!("{old:#x} → {ts:#x}: refused with an error, not {other:?}"),
            }
            let mut lt = MemwBuckets::with_register_capacity(0, MemwAlignedOrder::Lt);
            lt.push_aligned(&op(old, ts));
            assert_eq!(lt.aligned.len(), 1);
            assert!(lt.refusal().is_ok(), "LT's form takes any order");
        }
        let mut fits = MemwBuckets::with_register_capacity(0, MemwAlignedOrder::Limbs);
        fits.push_aligned(&op(1, (1 << 32) - 1));
        assert!(fits.refusal().is_ok() && fits.aligned[0].limbs());
    }
}

/// A test's view of [`collect_bitwise_from_memw_aligned`].
#[cfg(test)]
pub(crate) fn bitwise_of_memw_aligned_for_test(
    ops: &[memw_aligned::AlignedRow],
) -> Vec<BitwiseOperation> {
    collect_bitwise_from_memw_aligned(ops)
}

// =============================================================================
// Routing predicates (MEMW_R register fast path)
// =============================================================================

/// An operation routes to MEMW_R if:
/// 1. It's a 2-word register access (is_register = true, width = 2)
/// 2. Both words share the same old_timestamp (atomic register write)
/// 3. timestamp[1] == old_timestamp[1] (upper limbs match)
/// 4. timestamp[0] > old_timestamp[0] (lower limb ordering)
/// 5. timestamp[0] - old_timestamp[0] <= 0x10000 (delta fits in IS_HALF range [1, 2^16])
///
/// Width-1 register ops stay in MEMW, which has
/// dynamic write flags. MEMW_R hardcodes write2=1.
pub(crate) fn is_register_op(op: &MemwOperation) -> bool {
    if !op.is_register || op.width != 2 {
        return false;
    }
    // Both words must share old_timestamp (atomic register write assumption)
    if op.old_timestamp[0] != op.old_timestamp[1] {
        return false;
    }
    reg_ts_delta_in_range(op.timestamp, op.old_timestamp[0])
}

/// The timestamp-delta admission test for MEMW_R (conditions 3-5 of `is_register_op`),
/// factored out so the direct fast path (`push_reg_access`) and the `MemwOperation`
/// classifier (`is_register_op`) share EXACTLY the same routing logic:
/// - `ts_hi == old_ts_hi` (upper limbs match)
/// - `ts_lo > old_ts_lo` (lower-limb ordering)
/// - `ts_lo - old_ts_lo <= 2^16` (delta fits the IS_HALF range [1, 2^16])
///
/// The fast path only calls this for width-2 register accesses whose two words share
/// `old_ts` by construction, so conditions 1-2 of `is_register_op` always hold there.
#[inline]
fn reg_ts_delta_in_range(timestamp: u64, old_ts: u64) -> bool {
    let ts_lo = timestamp & 0xFFFF_FFFF;
    let old_ts_lo = old_ts & 0xFFFF_FFFF;
    let ts_hi = timestamp >> 32;
    let old_ts_hi = old_ts >> 32;
    ts_hi == old_ts_hi && ts_lo > old_ts_lo && (ts_lo - old_ts_lo) <= 0x10000
}

// =============================================================================
// Phase 4: All → Bitwise lookups
// =============================================================================

/// Collects bitwise lookups from LT operations (MSB16, IS_HALFWORD and the
/// ARE_BYTES[μ, 0] multiplicity bound).
///
/// MSB16 and the operand/difference IS_HALFWORD lookups are emitted once per raw
/// op. The IS_BYTE[μ] multiplicity bound (`ARE_BYTES[μ, 0] | 1`) is counted once
/// per row of each `max_rows_lt` chunk, padding rows included, mirroring
/// `chunk_and_generate_optional`.
///
/// Returns: Vec of bitwise lookups
#[cfg(test)]
pub(crate) fn collect_bitwise_from_lt(
    lt_ops: &[LtOperation],
    max_rows_lt: usize,
) -> Vec<BitwiseOperation> {
    let mut bitwise_ops = collect_bitwise_from_lt_ops(lt_ops);
    for chunk in op_chunks(lt_ops, max_rows_lt) {
        bitwise_ops.extend(lt_row_lookups(chunk.iter()));
    }
    bitwise_ops
}

/// [`collect_bitwise_from_lt`]'s per-op lookups (MSB16 and IS_HALFWORD): a sum
/// over the ops, so any slicing of the list counts them all.
pub(crate) fn collect_bitwise_from_lt_ops(lt_ops: &[LtOperation]) -> Vec<BitwiseOperation> {
    let mut bitwise_ops = Vec::with_capacity(lt_ops.len() * 8);
    for_each_lt_lookup(lt_ops, |op| bitwise_ops.push(op));
    bitwise_ops
}

/// [`collect_bitwise_from_lt_ops`]'s lookups counted into `histogram`, with no
/// list built: a block's LT ops are hundreds of millions, eight lookups each.
pub(crate) fn count_bitwise_from_lt_ops(
    lt_ops: &[LtOperation],
    histogram: &mut bitwise::BitwiseHistogram,
) {
    for_each_lt_lookup(lt_ops, |op| histogram.bump(op));
}

/// Every per-op BITWISE lookup of the LT ops `lt_ops` (MSB16 and IS_HALFWORD),
/// op by op.
fn for_each_lt_lookup(lt_ops: &[LtOperation], mut emit: impl FnMut(BitwiseOperation)) {
    for op in lt_ops {
        // MSB16 lookups for lhs[2] and rhs[2]
        let lhs_2 = ((op.lhs >> 48) & 0xFFFF) as u16;
        let rhs_2 = ((op.rhs >> 48) & 0xFFFF) as u16;

        emit(BitwiseOperation::halfword(
            BitwiseOperationType::Msb16,
            (lhs_2 & 0xFF) as u8,
            (lhs_2 >> 8) as u8,
        ));
        emit(BitwiseOperation::halfword(
            BitwiseOperationType::Msb16,
            (rhs_2 & 0xFF) as u8,
            (rhs_2 >> 8) as u8,
        ));

        // IS_HALFWORD lookups for lhs_sub_rhs[0..4]
        let lhs_sub_rhs = op.lhs.wrapping_sub(op.rhs);
        for shift in [0, 16, 32, 48] {
            let half = ((lhs_sub_rhs >> shift) & 0xFFFF) as u16;
            emit(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                (half >> 8) as u8,
            ));
        }

        // IS_HALFWORD lookups for lhs[1] and rhs[1]
        let lhs_1 = ((op.lhs >> 32) & 0xFFFF) as u16;
        let rhs_1 = ((op.rhs >> 32) & 0xFFFF) as u16;
        emit(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (lhs_1 & 0xFF) as u8,
            (lhs_1 >> 8) as u8,
        ));
        emit(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (rhs_1 & 0xFF) as u8,
            (rhs_1 >> 8) as u8,
        ));
    }
}

/// LT's per-row lookup over one table's ops (one chunk): IS_BYTE[μ] | 1, every
/// row its own μ once, padding rows (μ = 0) included, over exactly the rows
/// `generate_lt_trace` builds for the chunk.
pub(crate) fn lt_row_lookups<'a>(
    chunk: impl Iterator<Item = &'a LtOperation>,
) -> Vec<BitwiseOperation> {
    lt_rows_lookups(&dedup_rows_of(chunk))
}

/// LT's per-row lookup over one table's rows `(op, μ)`: IS_BYTE[μ] | 1 once a
/// row, and once a padding row (μ = 0), as [`lt::lt_trace_of_rows`] lays the
/// rows out.
pub(crate) fn lt_rows_lookups(rows: &[(LtOperation, u64)]) -> Vec<BitwiseOperation> {
    let mu_byte = |v: u64| BitwiseOperation::single_byte(BitwiseOperationType::AreBytes, v as u8);
    let mut lookups: Vec<BitwiseOperation> = rows.iter().map(|(_, mu)| mu_byte(*mu)).collect();
    lookups.extend(std::iter::repeat_n(
        mu_byte(0),
        chunk_padding_rows(rows.len()),
    ));
    lookups
}

/// The parts of a segmented LT list ([`Segmented`]) that hold the timestamp
/// comparisons phase 3 derives from memory accesses (MEMW's and MEMW_A's),
/// whose rows are made by merging equal neighbours
/// ([`StreamSkip::lt_merge`]); `None`: every op of a chunk goes through one
/// map, as always.
pub(crate) type LtMergedParts = Option<std::ops::Range<usize>>;

/// The rows of LT ops `start..end` of `list`, one table's: the one row builder
/// of every LT table a finish builds (and builds again in phase B) and of every
/// count of their per-row lookup `ARE_BYTES[μ, 0]`, so the two cannot drift
/// apart. Without merged parts, [`dedup_rows`] of the range, as always. With
/// them, the ops of the other parts (the CPU's comparisons, which do repeat
/// across a run, DVRM's and HINT's) go through one map, and the merged parts'
/// ops are merged with their equal neighbours in list order
/// ([`merge_rows_into`]), their rows after the map's. Every row's μ is in
/// 1..=MU_MAX either way, and each op's μ summed over the chunk's rows is its
/// count in the chunk. The rows are a function of the list and the range.
fn lt_chunk_rows(
    list: &Segmented<'_, LtOperation>,
    merged: &LtMergedParts,
    start: usize,
    end: usize,
) -> Vec<(LtOperation, u64)> {
    let Some(merged) = merged else {
        return dedup_rows(&list.range(start, end));
    };
    let mut mapped: Vec<LtOperation> = Vec::new();
    let mut rows: Vec<(LtOperation, u64)> = Vec::new();
    list.for_each_part_slice(start, end, ROW_SCAN_BLOCK, &mut |part, ops| {
        if merged.contains(&part) {
            if rows.capacity() == 0 {
                // About 0.57 rows an op on a block's memory comparisons.
                rows.reserve((end - start) * 5 / 8 + 16);
            }
            merge_rows_into(&mut rows, ops.iter());
        } else {
            mapped.extend_from_slice(ops);
        }
    });
    let mut out = dedup_rows(&mapped);
    out.append(&mut rows);
    out
}

/// Collects bitwise lookups from MUL operations (MSB16 for sign bits).
///
/// MUL sends MSB16 lookups when signed=1 to extract sign bits,
/// IS_HALF lookups for lhs/rhs input and lo/hi output range checks,
/// and IS_B20 lookups for carry range checks.
///
/// IS_HALF and IS_B20 are emitted once per raw op. The per-row lookups (MSB16
/// and the IS_BYTE[μ_lo]/IS_BYTE[μ_hi] multiplicity bounds) are counted over the
/// rows of each `max_rows_mul` chunk, mirroring `chunk_and_generate_optional` —
/// a unique signed op that spans two instances is sent twice and must be tallied
/// twice.
///
/// Returns: Vec of bitwise lookups
pub(crate) fn collect_bitwise_from_mul(
    mul_ops: &[(MulOperation, bool)],
    max_rows_mul: usize,
) -> Vec<BitwiseOperation> {
    let mut bitwise_ops = Vec::with_capacity(mul_ops.len() * 20);

    // IS_HALF and IS_B20: one set per raw op (multiplicity Sum(MU_LO, MU_HI))
    for (op, _wants_hi) in mul_ops {
        let (lo, hi) = op.compute_product();

        // IS_HALF for lhs/rhs INPUT halfwords (matches the lhs/rhs IS_HALF senders
        // in mul::bus_interactions).
        for word in [op.lhs, op.rhs] {
            for shift in [0, 16, 32, 48] {
                let half = ((word >> shift) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    (half & 0xFF) as u8,
                    (half >> 8) as u8,
                ));
            }
        }

        // IS_HALF for lo halfwords
        for shift in [0, 16, 32, 48] {
            let half = ((lo >> shift) & 0xFFFF) as u16;
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                (half >> 8) as u8,
            ));
        }

        // IS_HALF for hi halfwords
        for shift in [0, 16, 32, 48] {
            let half = ((hi >> shift) & 0xFFFF) as u16;
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                (half >> 8) as u8,
            ));
        }

        // IS_B20 for carry[0..4] range checks
        let raw_products = op.compute_raw_products();
        let carries = mul::compute_carries(lo, hi, &raw_products);
        for carry in carries {
            let x = (carry & 0xFF) as u8;
            let y = ((carry >> 8) & 0xFF) as u8;
            let z = ((carry >> 16) & 0xF) as u8;
            bitwise_ops.push(BitwiseOperation::b20(x, y, z));
        }
    }

    // Per-row lookups, over exactly the rows `generate_mul_trace` builds for each
    // `max_rows_mul` chunk (`chunk_and_generate_optional`): ARE_BYTES[μ_lo, μ_hi]
    // (the batched IS_BYTE bounds) once per row, padding rows included as
    // ARE_BYTES[0, 0], and MSB16 once per row whose sign flag is set — a unique
    // signed op spanning two instances, or split over two rows by `types::MU_MAX`, is
    // sent once per row.
    let mu_bytes = |a: u64, b: u64| {
        BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, a as u8, b as u8)
    };
    for chunk in op_chunks(mul_ops, max_rows_mul) {
        let rows = mul::dedup_mul_rows(chunk);
        bitwise_ops.extend(std::iter::repeat_n(
            mu_bytes(0, 0),
            chunk_padding_rows(rows.len()),
        ));
        for (op, mu) in &rows {
            bitwise_ops.push(mu_bytes(mu.mu_lo, mu.mu_hi));
            if op.lhs_signed {
                let lhs_3 = ((op.lhs >> 48) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::Msb16,
                    (lhs_3 & 0xFF) as u8,
                    (lhs_3 >> 8) as u8,
                ));
            }
            if op.rhs_signed {
                let rhs_3 = ((op.rhs >> 48) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::Msb16,
                    (rhs_3 & 0xFF) as u8,
                    (rhs_3 >> 8) as u8,
                ));
            }
        }
    }

    bitwise_ops
}

/// Collects bitwise lookups from DVRM operations.
///
/// Generates: IS_HALF (×20: n, d, r, n_sub_r, q) and ZERO (×2) per raw op, plus
/// MSB16 (up to ×3) and NEG ZERO (up to ×4) per row of each chunk whose sign bit is set.
///
/// DVRM-A1 (IS_HALF[n]) and DVRM-A2 (IS_HALF[d]) are range-checked by the DVRM
/// table itself (n/d IS_HALF senders in dvrm::bus_interactions), so their lookups
/// are collected here alongside the constraint-level ones.
///
/// IS_HALF and ZERO (C8/C20) are emitted once per raw op. MSB16, the
/// NEG-template ZERO lookups (C3/C5) and the IS_BYTE[μ_q]/IS_BYTE[μ_r]
/// multiplicity bounds are counted over the rows of each `max_rows_dvrm` chunk,
/// mirroring `chunk_and_generate_optional`.
///
/// Returns: Vec of bitwise lookups
pub(crate) fn collect_bitwise_from_dvrm(
    dvrm_ops: &[(DvrmOperation, bool)],
    max_rows_dvrm: usize,
) -> Vec<BitwiseOperation> {
    let mut bitwise_ops = Vec::with_capacity(dvrm_ops.len() * 24);

    for (op, _wants_remainder) in dvrm_ops {
        // IS_HALF for n[0..4] and d[0..4] (DVRM-A1/A2): range-check the input
        // half-limbs so a prover cannot supply non-canonical halves (matches the
        // n/d IS_HALF senders in dvrm::bus_interactions).
        for word in [op.n, op.d] {
            for shift in [0, 16, 32, 48] {
                let half = ((word >> shift) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    (half & 0xFF) as u8,
                    (half >> 8) as u8,
                ));
            }
        }

        // IS_HALF for r[0..4] (DVRM-C13)
        let r = op.compute_remainder();
        for shift in [0, 16, 32, 48] {
            let half = ((r >> shift) & 0xFFFF) as u16;
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                (half >> 8) as u8,
            ));
        }

        // IS_HALF for n_sub_r[0..4] (DVRM-C14)
        let n_sub_r = op.n.wrapping_sub(r);
        for shift in [0, 16, 32, 48] {
            let half = ((n_sub_r >> shift) & 0xFFFF) as u16;
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                (half >> 8) as u8,
            ));
        }

        // IS_HALF for q[0..4] (DVRM-C11)
        let q = op.compute_quotient();
        for shift in [0, 16, 32, 48] {
            let half = ((q >> shift) & 0xFFFF) as u16;
            bitwise_ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                (half >> 8) as u8,
            ));
        }

        // ZERO lookups per raw op (multiplicity = μ_sum = μ_q + μ_r)

        // C8: ZERO[overflow; overflow_sum]
        // overflow_sum = n[0]+n[1]+n[2]+n[3] - 32769*sign_n + 262141 - d[0]-d[1]-d[2]-d[3]
        let n_halves: [u32; 4] = [
            (op.n & 0xFFFF) as u32,
            ((op.n >> 16) & 0xFFFF) as u32,
            ((op.n >> 32) & 0xFFFF) as u32,
            ((op.n >> 48) & 0xFFFF) as u32,
        ];
        let d_halves: [u32; 4] = [
            (op.d & 0xFFFF) as u32,
            ((op.d >> 16) & 0xFFFF) as u32,
            ((op.d >> 32) & 0xFFFF) as u32,
            ((op.d >> 48) & 0xFFFF) as u32,
        ];
        let sign_n: u32 = if op.sign_n() { 1 } else { 0 };
        let overflow_sum = n_halves[0] + n_halves[1] + n_halves[2] + n_halves[3] + 262141
            - 32769 * sign_n
            - d_halves[0]
            - d_halves[1]
            - d_halves[2]
            - d_halves[3];
        bitwise_ops.push(BitwiseOperation::zero(overflow_sum));

        // C20: ZERO[div_by_zero; d[0]+d[1]+d[2]+d[3]]
        let d_sum = d_halves[0] + d_halves[1] + d_halves[2] + d_halves[3];
        bitwise_ops.push(BitwiseOperation::zero(d_sum));
    }

    // Per-row lookups, over exactly the rows `generate_dvrm_trace` builds for each
    // `max_rows_dvrm` chunk (`chunk_and_generate_optional`): ARE_BYTES[μ_q, μ_r] (the
    // batched IS_BYTE bounds) once per row, padding rows included as
    // ARE_BYTES[0, 0]; MSB16 (Column(SIGNED))
    // and the NEG-template ZERO lookups (Column(SIGN_R)/Column(SIGN_D)) once per
    // row whose bit is set. An op split over two rows by `types::MU_MAX` sends
    // them once per row.
    let mu_bytes = |a: u64, b: u64| {
        BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, a as u8, b as u8)
    };
    for chunk in op_chunks(dvrm_ops, max_rows_dvrm) {
        let rows = dvrm::dedup_dvrm_rows(chunk);
        bitwise_ops.extend(std::iter::repeat_n(
            mu_bytes(0, 0),
            chunk_padding_rows(rows.len()),
        ));
        for (op, mu) in &rows {
            bitwise_ops.push(mu_bytes(mu.mu_q, mu.mu_r));

            if op.signed {
                let r = op.compute_remainder();

                // MSB16[n[3]]
                let n_3 = ((op.n >> 48) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::Msb16,
                    (n_3 & 0xFF) as u8,
                    (n_3 >> 8) as u8,
                ));

                // MSB16[r[3]]
                let r_3 = ((r >> 48) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::Msb16,
                    (r_3 & 0xFF) as u8,
                    (r_3 >> 8) as u8,
                ));

                // MSB16[d[3]]
                let d_3 = ((op.d >> 48) & 0xFFFF) as u16;
                bitwise_ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::Msb16,
                    (d_3 & 0xFF) as u8,
                    (d_3 >> 8) as u8,
                ));
            }

            // C3: NEG for r (when sign_r = 1)
            if op.sign_r() {
                let r = op.compute_remainder();
                let r_halves: [u32; 4] = [
                    (r & 0xFFFF) as u32,
                    ((r >> 16) & 0xFFFF) as u32,
                    ((r >> 32) & 0xFFFF) as u32,
                    ((r >> 48) & 0xFFFF) as u32,
                ];
                // C3a: ZERO[1-carry_r[0]; r[0]+r[1]]
                bitwise_ops.push(BitwiseOperation::zero(r_halves[0] + r_halves[1]));
                // C3b: ZERO[1-carry_r[1]; r[0]+r[1]+r[2]+r[3]]
                bitwise_ops.push(BitwiseOperation::zero(
                    r_halves[0] + r_halves[1] + r_halves[2] + r_halves[3],
                ));
            }

            // C5: NEG for d (when sign_d = 1)
            if op.sign_d() {
                let d_halves: [u32; 4] = [
                    (op.d & 0xFFFF) as u32,
                    ((op.d >> 16) & 0xFFFF) as u32,
                    ((op.d >> 32) & 0xFFFF) as u32,
                    ((op.d >> 48) & 0xFFFF) as u32,
                ];
                // C5a: ZERO[1-carry_d[0]; d[0]+d[1]]
                bitwise_ops.push(BitwiseOperation::zero(d_halves[0] + d_halves[1]));
                // C5b: ZERO[1-carry_d[1]; d[0]+d[1]+d[2]+d[3]]
                bitwise_ops.push(BitwiseOperation::zero(
                    d_halves[0] + d_halves[1] + d_halves[2] + d_halves[3],
                ));
            }
        }
    }

    bitwise_ops
}

/// Collects bitwise lookups from BRANCH operations.
///
/// BRANCH sends:
/// - ARE_BYTES[μ, next_pc_low[1]] | 1 - the μ bound batched with the bits 8-15
///   range check, once per row (padding rows included)
/// - BYTE_ALU[AND, unmasked_low_byte, 254, next_pc_low[0]] - LSB masking
/// - IS_HALFWORD[next_pc_high[0..3]] - range checks for bits 16-63
///
/// Returns: Vec of bitwise lookups
#[cfg(test)]
pub(crate) fn collect_bitwise_from_branch(
    branch_ops: &[BranchOperation],
    max_rows_branch: usize,
) -> Vec<BitwiseOperation> {
    let mut bitwise_ops = collect_bitwise_from_branch_ops(branch_ops);
    for chunk in op_chunks(branch_ops, max_rows_branch) {
        bitwise_ops.extend(branch_row_lookups(chunk));
    }
    bitwise_ops
}

/// [`collect_bitwise_from_branch`]'s per-op lookups (the BYTE_ALU mask and the
/// three IS_HALFWORD checks): a sum over the ops, so any slicing counts them all.
pub(crate) fn collect_bitwise_from_branch_ops(
    branch_ops: &[BranchOperation],
) -> Vec<BitwiseOperation> {
    let mut bitwise_ops = Vec::with_capacity(branch_ops.len() * 4);
    for op in branch_ops {
        for_each_branch_lookup(op, |lookup| bitwise_ops.push(lookup));
    }
    bitwise_ops
}

/// [`collect_bitwise_from_branch_ops`]' lookups of one op, one by one.
fn for_each_branch_lookup(op: &BranchOperation, mut emit: impl FnMut(BitwiseOperation)) {
    {
        let next_pc = op.compute_next_pc();
        let next_pc_unmasked = op.compute_next_pc_unmasked();

        // Extract next_pc components
        // next_pc_low[0] is fixed by the BYTE_ALU AND below; next_pc_low[1] is
        // range-checked per row with the μ bound (ARE_BYTES[μ, next_pc_low[1]]).
        let next_pc_high_0 = ((next_pc >> 16) & 0xFFFF) as u16;
        let next_pc_high_1 = ((next_pc >> 32) & 0xFFFF) as u16;
        let next_pc_high_2 = ((next_pc >> 48) & 0xFFFF) as u16;
        let unmasked_low_byte = (next_pc_unmasked & 0xFF) as u8;

        // BYTE_ALU[AND, unmasked_low_byte, 254] → next_pc_low[0]
        // Verifies: next_pc_low[0] = unmasked_low_byte & 0xFE
        emit(BitwiseOperation::byte_op(
            BitwiseOperationType::ByteAluAnd,
            unmasked_low_byte,
            254, // 0xFE mask
        ));

        // IS_HALFWORD[next_pc_high[0]]
        emit(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (next_pc_high_0 & 0xFF) as u8,
            (next_pc_high_0 >> 8) as u8,
        ));

        // IS_HALFWORD[next_pc_high[1]]
        emit(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (next_pc_high_1 & 0xFF) as u8,
            (next_pc_high_1 >> 8) as u8,
        ));

        // IS_HALFWORD[next_pc_high[2]]
        emit(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (next_pc_high_2 & 0xFF) as u8,
            (next_pc_high_2 >> 8) as u8,
        ));
    }
}

/// BRANCH's per-row lookup over one table's ops (one chunk): ARE_BYTES[μ,
/// next_pc_low[1]] | 1 (the batched IS_BYTE bounds), every row once, padding rows
/// included as ARE_BYTES[0, 0], over exactly the rows `generate_branch_trace`
/// builds for the chunk.
pub(crate) fn branch_row_lookups(chunk: &[BranchOperation]) -> Vec<BitwiseOperation> {
    let row_bytes = |mu: u64, low_1: u8| {
        BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, mu as u8, low_1)
    };
    let rows = dedup_rows(chunk);
    let mut lookups: Vec<BitwiseOperation> = rows
        .iter()
        .map(|(op, mu)| row_bytes(*mu, ((op.compute_next_pc() >> 8) & 0xFF) as u8))
        .collect();
    lookups.extend(std::iter::repeat_n(
        row_bytes(0, 0),
        chunk_padding_rows(rows.len()),
    ));
    lookups
}

/// Padding rows of a chip instance with `rows` real rows: `generate_*_trace` pads to
/// `next_power_of_two().max(4)`. The byte checks sent with multiplicity 1 (the μ bound of
/// LT, MUL, DVRM, BRANCH, BYTEWISE and SHIFT's `ARE_BYTES[shift[0], shift[1]]`) fire on
/// each padding row too, as `ARE_BYTES[0, 0]`.
fn chunk_padding_rows(rows: usize) -> usize {
    rows.next_power_of_two().max(4) - rows
}

/// The per-instance op slices the BITWISE collectors walk, mirroring
/// `chunk_and_generate_optional`. `.max(1)`: `chunks(0)` panics even on an empty
/// slice, while the trace builder skips a table with no ops, so a zero row cap
/// must not panic here either.
fn op_chunks<T>(ops: &[T], max_rows: usize) -> std::slice::Chunks<'_, T> {
    ops.chunks(max_rows.max(1))
}

/// SHIFT's `ARE_BYTES[shift[0], shift[1]] | 1` on the padding rows of every
/// `max_rows` instance: each one sends `ARE_BYTES[0, 0]` (padding cells are 0).
/// The real rows are counted by `shift::collect_bitwise_from_shift`.
#[cfg(test)]
pub(crate) fn shift_padding_are_bytes(shift_ops: &[ShiftOperation], max_rows: usize) -> u64 {
    op_chunks(shift_ops, max_rows)
        .map(|chunk| chunk_padding_rows(chunk.len()) as u64)
        .sum()
}

/// BYTEWISE's IS_BYTE[μ] bound (`ARE_BYTES[μ, 0] | 1`): every row of each
/// `max_rows` instance sends its own μ once, padding rows (μ = 0) included, over
/// exactly the rows `generate_bytewise_trace` builds. The per-op BYTE_ALU lookups
/// are counted by `bytewise::BytewiseOperation::collect_bitwise_ops`.
#[cfg(test)]
pub(crate) fn collect_bytewise_mu_bounds(
    bytewise_ops: &[bytewise::BytewiseOperation],
    max_rows: usize,
) -> Vec<BitwiseOperation> {
    let mut bounds = Vec::new();
    for chunk in op_chunks(bytewise_ops, max_rows) {
        bounds.extend(bytewise_row_lookups(chunk));
    }
    bounds
}

/// [`collect_bytewise_mu_bounds`] over one table's ops (one chunk).
pub(crate) fn bytewise_row_lookups(chunk: &[bytewise::BytewiseOperation]) -> Vec<BitwiseOperation> {
    let mu_byte = |v: u64| BitwiseOperation::single_byte(BitwiseOperationType::AreBytes, v as u8);
    let rows = dedup_rows(chunk);
    let mut bounds: Vec<BitwiseOperation> = rows.iter().map(|(_, mu)| mu_byte(*mu)).collect();
    bounds.extend(std::iter::repeat_n(
        mu_byte(0),
        chunk_padding_rows(rows.len()),
    ));
    bounds
}

/// LT's BITWISE lookups from one table's rows `(op, μ)`, as
/// [`lt::lt_trace_of_rows`] lays them out and the AIR sends them: each row's
/// per-op lookups ([`for_each_lt_lookup`]) μ times, its IS_BYTE[μ] bound once,
/// and the padding rows' bound. Over a chunk's deduplicated rows, the same
/// multiplicities as [`collect_bitwise_from_lt_ops`] and [`lt_row_lookups`] of
/// its ops: the rows are the ops' distinct values, each μ times.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn count_lt_table_lookups(
    rows: &[(LtOperation, u64)],
    plane: &mut bitwise::BitwisePlane,
) {
    for (op, mu) in rows {
        for_each_lt_lookup(std::slice::from_ref(op), |lookup| plane.bump_n(lookup, *mu));
        plane.bump_n(
            BitwiseOperation::single_byte(BitwiseOperationType::AreBytes, *mu as u8),
            1,
        );
    }
    plane.bump_n(
        BitwiseOperation::single_byte(BitwiseOperationType::AreBytes, 0),
        chunk_padding_rows(rows.len()) as u64,
    );
}

/// BRANCH's BITWISE lookups from one table's rows, as
/// [`count_lt_table_lookups`] counts LT's: [`collect_bitwise_from_branch_ops`]
/// and [`branch_row_lookups`] of its ops.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn count_branch_table_lookups(
    rows: &[(BranchOperation, u64)],
    plane: &mut bitwise::BitwisePlane,
) {
    for (op, mu) in rows {
        for_each_branch_lookup(op, |lookup| plane.bump_n(lookup, *mu));
        plane.bump_n(
            BitwiseOperation::byte_op(
                BitwiseOperationType::AreBytes,
                *mu as u8,
                ((op.compute_next_pc() >> 8) & 0xFF) as u8,
            ),
            1,
        );
    }
    plane.bump_n(
        BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, 0, 0),
        chunk_padding_rows(rows.len()) as u64,
    );
}

/// BYTEWISE's BITWISE lookups from one table's rows, as
/// [`count_lt_table_lookups`] counts LT's: each op's BYTE_ALU lookups and
/// [`bytewise_row_lookups`] of its ops.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn count_bytewise_table_lookups(
    rows: &[(bytewise::BytewiseOperation, u64)],
    plane: &mut bitwise::BitwisePlane,
) {
    for (op, mu) in rows {
        op.for_each_bitwise_op(|lookup| plane.bump_n(lookup, *mu));
        plane.bump_n(
            BitwiseOperation::single_byte(BitwiseOperationType::AreBytes, *mu as u8),
            1,
        );
    }
    plane.bump_n(
        BitwiseOperation::single_byte(BitwiseOperationType::AreBytes, 0),
        chunk_padding_rows(rows.len()) as u64,
    );
}

/// A count-only hash for [`count_row_lookups`]: the rows' order is not read
/// there, so the trace's process-wide state ([`super::trace_hash`]) is not
/// needed. A multiply-rotate mix, finished with a murmur3 finalizer.
#[derive(Default, Clone, Copy)]
struct RowHasher(u64);

impl std::hash::Hasher for RowHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }

    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^ (x >> 33)
    }
}

/// The per-row lookups of the deduplicating tables' chunks, counted: how
/// many of each, with no list of them ([`count_row_lookups`]). LT's and
/// BYTEWISE's are `ARE_BYTES[μ]` ([`lt_row_lookups`],
/// [`bytewise_row_lookups`]), BRANCH's `ARE_BYTES[μ, next pc's byte 1]`
/// ([`branch_row_lookups`]), the padding rows' at μ = 0.
struct RowCounts {
    /// By μ.
    single: [u64; 256],
    /// By `μ · 256 + byte`, allocated by the first BRANCH chunk.
    branch: Vec<u64>,
    /// What LT's, BRANCH's and BYTEWISE's chunks cost the count.
    scans: [RowScan; 3],
    /// The count's wall seconds, for the line.
    wall: f64,
}

impl RowCounts {
    fn new() -> Self {
        Self {
            single: [0; 256],
            branch: Vec::new(),
            scans: [RowScan::default(); 3],
            wall: 0.0,
        }
    }

    /// The `BLOCK P4 ROWS` line: what each kind's chunks cost the count, how
    /// its chunks were counted (as the scans saw them) and its wall seconds.
    fn line(&self) -> String {
        let (chunks, parted) = self
            .scans
            .iter()
            .fold((0, 0), |(c, p), s| (c + s.chunks, p + s.parted));
        format!(
            "BLOCK P4 ROWS: {} · {} · {} · counted {} in {:.2} s",
            self.scans[0].line("LT"),
            self.scans[1].line("BRANCH"),
            self.scans[2].line("BYTEWISE"),
            if parted == 0 {
                "by one map a chunk".to_string()
            } else if parted == chunks {
                format!("by {} parts a chunk", 1usize << ROW_PARTS_LOG2)
            } else {
                format!("{parted} of {chunks} chunks by parts")
            },
            self.wall,
        )
    }

    fn branch_mut(&mut self) -> &mut [u64] {
        if self.branch.is_empty() {
            self.branch = vec![0; 1 << 16];
        }
        &mut self.branch
    }

    fn merge(mut self, other: Self) -> Self {
        for (a, b) in self.single.iter_mut().zip(other.single) {
            *a += b;
        }
        for (a, b) in self.scans.iter_mut().zip(&other.scans) {
            a.add(b);
        }
        if !other.branch.is_empty() {
            for (a, b) in self.branch_mut().iter_mut().zip(other.branch) {
                *a += b;
            }
        }
        self
    }

    /// Into `histogram`: the multiplicities the lookup lists add.
    fn bump_into(&self, histogram: &mut bitwise::BitwiseHistogram) {
        for (mu, &n) in self.single.iter().enumerate() {
            if n > 0 {
                histogram.bump_n(
                    BitwiseOperation::single_byte(BitwiseOperationType::AreBytes, mu as u8),
                    n,
                );
            }
        }
        for (k, &n) in self.branch.iter().enumerate() {
            if n > 0 {
                histogram.bump_n(
                    BitwiseOperation::byte_op(
                        BitwiseOperationType::AreBytes,
                        (k >> 8) as u8,
                        (k & 0xFF) as u8,
                    ),
                    n,
                );
            }
        }
    }
}

/// A chunk's ops as slices, handed one at a time to the closure it is given
/// ([`Segmented::for_each_slice`]); it may be called more than once.
type Visit<'v, T> = dyn Fn(&mut Slices<'_, T>) + 'v;

/// What takes a chunk's slices ([`Visit`]).
type Slices<'s, T> = dyn FnMut(&[T]) + 's;

/// How many distinct ops `visit` hands over (`len` of them), estimated by
/// linear counting: each op's [`RowHasher`] hash sets a bit of a bitmap of
/// `len` bits (a power of two, at least 64), and the share of bits left clear
/// gives the count. With at most as many distinct ops as bits, its error is a
/// fraction of a percent; it never exceeds `len`.
fn distinct_estimate<T: std::hash::Hash>(visit: &Visit<'_, T>, len: usize) -> usize {
    use std::hash::BuildHasher;
    let bits = len.next_power_of_two().max(64);
    let mut map = vec![0u64; bits / 64];
    let hasher = std::hash::BuildHasherDefault::<RowHasher>::default();
    visit(&mut |ops: &[T]| {
        for op in ops {
            let i = (hasher.hash_one(op) as usize) & (bits - 1);
            map[i / 64] |= 1u64 << (i % 64);
        }
    });
    let set: usize = map.iter().map(|w| w.count_ones() as usize).sum();
    let clear = bits - set;
    if clear == 0 {
        return len;
    }
    let estimate = -(bits as f64) * (clear as f64 / bits as f64).ln();
    (estimate.ceil() as usize).min(len)
}

/// The bytes a map of `(T, u64)` reserved for `capacity` entries holds: its
/// buckets by the map's rule (4 or 8 below 8 entries, else the power of two
/// at or above eight sevenths of them), an entry and a control byte each.
fn map_bytes<T>(capacity: usize) -> usize {
    let buckets = match capacity {
        0 => 0,
        1..=3 => 4,
        4..=7 => 8,
        _ => (capacity * 8 / 7).next_power_of_two(),
    };
    buckets * (std::mem::size_of::<(T, u64)>() + 1)
}

/// What one kind of chunk ([`RowChunk`]) cost the count: chunks, ops, distinct
/// ops, the estimate's largest miss, the bytes its maps reserved against what
/// reserving a whole chunk would have, and the bytes copying the ranges would
/// have taken ([`Segmented::range`]).
#[derive(Clone, Copy, Default)]
struct RowScan {
    chunks: usize,
    ops: usize,
    distinct: usize,
    /// The least and the most distinct ops per op of a chunk.
    least: f64,
    most: f64,
    /// The largest |estimate − distinct| / distinct of a chunk.
    miss: f64,
    reserved: usize,
    by_length: usize,
    copies: usize,
    /// The chunks counted by parts ([`count_rows_by_parts`]).
    parted: usize,
}

impl RowScan {
    fn add(&mut self, other: &Self) {
        let first = self.chunks == 0;
        self.chunks += other.chunks;
        self.ops += other.ops;
        self.distinct += other.distinct;
        if other.chunks > 0 {
            self.least = if first {
                other.least
            } else {
                self.least.min(other.least)
            };
            self.most = self.most.max(other.most);
        }
        self.miss = self.miss.max(other.miss);
        self.reserved += other.reserved;
        self.by_length += other.by_length;
        self.copies += other.copies;
        self.parted += other.parted;
    }

    fn line(&self, name: &str) -> String {
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let per = |b: usize| b as f64 / (1u64 << 20) as f64 / self.chunks.max(1) as f64;
        format!(
            "{name} {} chunks, {:.2} M ops, {:.3} distinct an op (chunks {:.3}–{:.3}), the estimate off by at most \
             {:.2} %; maps reserved {:.2} GiB, {:.1} MiB a chunk, against {:.2} GiB, {:.1} MiB, by length; copies \
             not made {:.2} GiB",
            self.chunks,
            self.ops as f64 / 1e6,
            self.distinct as f64 / self.ops.max(1) as f64,
            self.least,
            self.most,
            self.miss * 100.0,
            gib(self.reserved),
            per(self.reserved),
            gib(self.by_length),
            per(self.by_length),
            gib(self.copies),
        )
    }
}

/// The ops a count reads a slice at a time ([`Segmented::for_each_slice`]).
const ROW_SCAN_BLOCK: usize = 1 << 16;

/// [`dedup_rows_of`]'s rows of the ops `visit` hands over (`len` of them, and
/// it may be called twice), counted only: `each(op, μ, rows)` for every
/// distinct op and μ, then the number of rows. The map is reserved for the
/// distinct ops [`distinct_estimate`] finds, not for the whole chunk; `scan`
/// notes the chunk.
fn count_rows_of<T: std::hash::Hash + Eq + Clone>(
    visit: &Visit<'_, T>,
    len: usize,
    mut each: impl FnMut(&T, u64, u64),
    scan: &mut RowScan,
) -> usize {
    let estimate = distinct_estimate(visit, len);
    let capacity = (estimate + estimate / 32 + 16).min(len);
    let mut counts: HashMap<T, u64, std::hash::BuildHasherDefault<RowHasher>> =
        HashMap::with_capacity_and_hasher(capacity, Default::default());
    visit(&mut |ops: &[T]| {
        for op in ops {
            *counts.entry(op.clone()).or_insert(0) += 1;
        }
    });
    let distinct = counts.len();
    let ratio = distinct as f64 / len.max(1) as f64;
    scan.add(&RowScan {
        chunks: 1,
        ops: len,
        distinct,
        least: ratio,
        most: ratio,
        miss: (estimate as f64 - distinct as f64).abs() / distinct.max(1) as f64,
        reserved: map_bytes::<T>(capacity),
        by_length: map_bytes::<T>(len),
        copies: 0,
        parted: 0,
    });
    let mut rows = 0u64;
    for (op, &count) in &counts {
        let (full, left) = (count / super::types::MU_MAX, count % super::types::MU_MAX);
        if full > 0 {
            each(op, super::types::MU_MAX, full);
        }
        if left > 0 {
            each(op, left, 1);
        }
        rows += full + u64::from(left > 0);
    }
    rows as usize
}

/// How [`count_row_lookups`] counts a chunk's distinct ops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowCount {
    /// One map a chunk, reserved for its distinct ops ([`count_rows_of`]).
    #[default]
    Map,
    /// The chunk's ops split into parts by their hash, each counted with one
    /// small map that stays in a core's cache ([`count_rows_by_parts`]).
    Parts,
}

/// The parts [`count_rows_by_parts`] splits a chunk into: `2^ROW_PARTS_LOG2`
/// of them, so the distinct ops of a part fit a core's own cache. A block's
/// LT chunk holds about a million distinct ops, 32 bytes each with its count.
const ROW_PARTS_LOG2: u32 = 6;

/// Where an op's part is read from its [`RowHasher`] hash: above the low bits
/// a map indexes its buckets by and below the top seven its control bytes
/// hold, so the ops of one part still spread over their map's buckets and
/// still differ in their control bytes.
const ROW_PART_SHIFT: u32 = 40;

/// The part of [`count_rows_by_parts`] `op` falls in. Equal ops hash alike,
/// so every op of one value falls in one part.
fn row_part<T: std::hash::Hash>(op: &T) -> usize {
    use std::hash::BuildHasher;
    let hash = std::hash::BuildHasherDefault::<RowHasher>::default().hash_one(op);
    ((hash >> ROW_PART_SHIFT) as usize) & ((1 << ROW_PARTS_LOG2) - 1)
}

/// [`count_rows_of`], each chunk counted by parts. A first pass notes each
/// op's part ([`row_part`]) and each part's size; a second copies each op into
/// its part; then each part is counted with one map, cleared between parts.
/// A chunk's map holds a million distinct ops far beyond any cache, so each
/// insert waits on memory; a part's holds a sixty-fourth of them. Every op of
/// one value is in one part, so each value's count, and so `each`'s calls,
/// are the one map's (in another order, which nothing reads). `scan` notes
/// the chunk, its reserved bytes the parts' and the map's.
fn count_rows_by_parts<T: std::hash::Hash + Eq + Clone>(
    visit: &Visit<'_, T>,
    len: usize,
    mut each: impl FnMut(&T, u64, u64),
    scan: &mut RowScan,
) -> usize {
    let parts = 1usize << ROW_PARTS_LOG2;
    let mut tags: Vec<u8> = Vec::with_capacity(len);
    let mut sizes = vec![0usize; parts];
    visit(&mut |ops: &[T]| {
        for op in ops {
            let part = row_part(op);
            tags.push(part as u8);
            sizes[part] += 1;
        }
    });
    let mut split: Vec<Vec<T>> = sizes.iter().map(|&n| Vec::with_capacity(n)).collect();
    let mut at = 0usize;
    visit(&mut |ops: &[T]| {
        for op in ops {
            split[tags[at] as usize].push(op.clone());
            at += 1;
        }
    });
    let tag_bytes = tags.capacity();
    drop(tags);
    let mut counts: HashMap<T, u64, std::hash::BuildHasherDefault<RowHasher>> =
        HashMap::with_capacity_and_hasher(
            sizes.iter().max().copied().unwrap_or(0) / 2,
            Default::default(),
        );
    let (mut distinct, mut rows, mut most) = (0usize, 0u64, 0usize);
    for part in split {
        counts.clear();
        for op in part {
            *counts.entry(op).or_insert(0) += 1;
        }
        distinct += counts.len();
        most = most.max(counts.capacity());
        for (op, &count) in &counts {
            let (full, left) = (count / super::types::MU_MAX, count % super::types::MU_MAX);
            if full > 0 {
                each(op, super::types::MU_MAX, full);
            }
            if left > 0 {
                each(op, left, 1);
            }
            rows += full + u64::from(left > 0);
        }
    }
    let ratio = distinct as f64 / len.max(1) as f64;
    scan.add(&RowScan {
        chunks: 1,
        ops: len,
        distinct,
        least: ratio,
        most: ratio,
        miss: 0.0,
        reserved: len * std::mem::size_of::<T>() + tag_bytes + map_bytes::<T>(most),
        by_length: map_bytes::<T>(len),
        copies: 0,
        parted: 1,
    });
    rows as usize
}

/// [`count_rows_of`] or [`count_rows_by_parts`], as `by` says.
fn count_rows<T: std::hash::Hash + Eq + Clone>(
    by: RowCount,
    visit: &Visit<'_, T>,
    len: usize,
    each: impl FnMut(&T, u64, u64),
    scan: &mut RowScan,
) -> usize {
    match by {
        RowCount::Map => count_rows_of(visit, len, each, scan),
        RowCount::Parts => count_rows_by_parts(visit, len, each, scan),
    }
}

/// One table's chunk of [`count_row_lookups`].
#[derive(Clone, Copy)]
enum RowChunk {
    Lt(usize, usize),
    Branch(usize, usize),
    Bytewise(usize, usize),
}

/// The per-row lookups of every LT, BRANCH and BYTEWISE chunk of these lists
/// ([`list_chunks`] at `max_rows`), counted on the whole pool, a chunk a task,
/// with no list of lookups and no histogram per task: the same multiplicities
/// as folding [`lt_row_lookups`], [`branch_row_lookups`] and
/// [`bytewise_row_lookups`] of each chunk into the histogram. With LT's
/// merged parts (`lt_merged`), each LT chunk's rows are [`lt_chunk_rows`]'s,
/// the rows its table is built from.
fn count_row_lookups(
    lt: &Segmented<'_, LtOperation>,
    lt_merged: &LtMergedParts,
    branch: &Segmented<'_, BranchOperation>,
    bytewise: &Segmented<'_, bytewise::BytewiseOperation>,
    max_rows: &crate::tables::MaxRowsConfig,
    by: RowCount,
) -> RowCounts {
    let started = std::time::Instant::now();
    let tasks: Vec<RowChunk> = list_chunks(lt.len(), max_rows.lt)
        .into_iter()
        .map(|(s, e)| RowChunk::Lt(s, e))
        .chain(
            list_chunks(branch.len(), max_rows.branch)
                .into_iter()
                .map(|(s, e)| RowChunk::Branch(s, e)),
        )
        .chain(
            list_chunks(bytewise.len(), max_rows.bytewise)
                .into_iter()
                .map(|(s, e)| RowChunk::Bytewise(s, e)),
        )
        .collect();
    // Each chunk's ops a slice at a time, never copied whole; whether
    // `range` would have copied them is noted as bytes not copied.
    fn visit_of<'s, T: Clone>(
        list: &'s Segmented<'_, T>,
        start: usize,
        end: usize,
        copied: &'s std::cell::Cell<bool>,
    ) -> impl Fn(&mut Slices<'_, T>) + 's {
        move |f: &mut Slices<'_, T>| {
            copied.set(list.for_each_slice(start, end, ROW_SCAN_BLOCK, f));
        }
    }
    let count = |task: &RowChunk| -> RowCounts {
        let mut counts = RowCounts::new();
        let copied = std::cell::Cell::new(false);
        let (kind, ops, size) = match *task {
            RowChunk::Lt(start, end) if lt_merged.is_some() => {
                let rows = lt_chunk_rows(lt, lt_merged, start, end);
                for (_, mu) in &rows {
                    counts.single[*mu as usize] += 1;
                }
                counts.single[0] += chunk_padding_rows(rows.len()) as u64;
                let ratio = rows.len() as f64 / (end - start).max(1) as f64;
                counts.scans[0] = RowScan {
                    chunks: 1,
                    ops: end - start,
                    distinct: rows.len(),
                    least: ratio,
                    most: ratio,
                    ..RowScan::default()
                };
                (0, end - start, std::mem::size_of::<LtOperation>())
            }
            RowChunk::Lt(start, end) => {
                let mut scan = RowScan::default();
                let rows = count_rows(
                    by,
                    &visit_of(lt, start, end, &copied),
                    end - start,
                    |_, mu, n| counts.single[mu as usize] += n,
                    &mut scan,
                );
                counts.single[0] += chunk_padding_rows(rows) as u64;
                counts.scans[0] = scan;
                (0, end - start, std::mem::size_of::<LtOperation>())
            }
            RowChunk::Bytewise(start, end) => {
                let mut scan = RowScan::default();
                let rows = count_rows(
                    by,
                    &visit_of(bytewise, start, end, &copied),
                    end - start,
                    |_, mu, n| counts.single[mu as usize] += n,
                    &mut scan,
                );
                counts.single[0] += chunk_padding_rows(rows) as u64;
                counts.scans[2] = scan;
                (
                    2,
                    end - start,
                    std::mem::size_of::<bytewise::BytewiseOperation>(),
                )
            }
            RowChunk::Branch(start, end) => {
                let mut scan = RowScan::default();
                let table = counts.branch_mut();
                let rows = count_rows(
                    by,
                    &visit_of(branch, start, end, &copied),
                    end - start,
                    |op, mu, n| {
                        let byte = ((op.compute_next_pc() >> 8) & 0xFF) as usize;
                        table[((mu as usize) << 8) | byte] += n
                    },
                    &mut scan,
                );
                table[0] += chunk_padding_rows(rows) as u64;
                counts.scans[1] = scan;
                (1, end - start, std::mem::size_of::<BranchOperation>())
            }
        };
        if copied.get() {
            counts.scans[kind].copies += ops * size;
        }
        counts
    };
    #[cfg(feature = "parallel")]
    let counts = {
        use rayon::prelude::*;
        tasks
            .par_iter()
            .map(count)
            .reduce(RowCounts::new, RowCounts::merge)
    };
    #[cfg(not(feature = "parallel"))]
    let counts = tasks
        .iter()
        .map(count)
        .fold(RowCounts::new(), RowCounts::merge);
    let mut counts = counts;
    counts.wall = started.elapsed().as_secs_f64();
    if let Ok(mut line) = ROW_SCAN_LINE.lock() {
        *line = Some(counts.line());
    }
    counts
}

/// The `(start, end)` op ranges of a list of `len` ops at `max_rows` a table, as
/// [`chunk_and_generate_segmented`] cuts it: the tables whose per-row lookups
/// (the μ bounds, the padding rows' byte checks) the table phase counts. The
/// list holds the streamed chunks' ops unless the build kept only the tails
/// (`StreamSkip::tails`); then the walk counted those chunks' lookups as it
/// handed them out, and the list's chunks are exactly the ones left to build.
pub(crate) fn list_chunks(len: usize, max_rows: usize) -> Vec<(usize, usize)> {
    let max_rows = max_rows.max(1);
    (0..len.div_ceil(max_rows))
        .map(|k| (k * max_rows, ((k + 1) * max_rows).min(len)))
        .collect()
}

/// [`chunk_padding_rows`] for a table of `rows` real rows.
pub(crate) fn padding_rows_of(rows: usize) -> usize {
    chunk_padding_rows(rows)
}

/// Generates ARE_BYTES ops for CPU padding rows.
///
/// CPU padding rows have all byte columns = 0 (RS1=0, RS2=0, RD=0, etc.).
/// Since the CPU bus interactions use Multiplicity::One for range checks,
/// padding rows also send, so we need matching bitwise ops.
///
/// Add the BITWISE lookups every CPU padding row sends. A padding row has all
/// values zero, so per row it sends 3× ARE_BYTES[0,0] (rs1/rs2,
/// rd/instruction_length, alu_flags/mem_flags) and 4× IS_HALF[0] (the four `res`
/// halves). Every padding row sends the same lookups, so their whole
/// contribution is a per-cell count: two `bump_n`s, no per-row work.
fn add_padding_byte_checks(hist: &mut bitwise::BitwiseHistogram, num_padding_rows: usize) {
    let n = num_padding_rows as u64;
    hist.bump_n(
        BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, 0, 0),
        3 * n,
    );
    hist.bump_n(
        BitwiseOperation::halfword(BitwiseOperationType::IsHalf, 0, 0),
        4 * n,
    );
}

/// Collects ARE_BYTES lookups from PAGE data (init and fini values).
///
/// Each PAGE row generates 1 batched ARE_BYTES lookup:
/// - C1+C2: ARE_BYTES[init, fini] — range-checks both bytes in one interaction
///
/// This must be called BEFORE bitwise multiplicities are updated.
///
/// Encode private input as `[len_u32_LE][data]` — the canonical wire format.
/// Must match `executor::vm::memory::Memory::store_private_inputs`.
fn private_input_bytes(private_input: &[u8]) -> Vec<u8> {
    let len_bytes = (private_input.len() as u32).to_le_bytes();
    len_bytes
        .iter()
        .chain(private_input.iter())
        .copied()
        .collect()
}

/// Build the initial-memory image (byte address -> value) from the ELF segments
/// and the private-input region. Single source of "what memory starts as", read
/// by both `MemoryState` seeding and PAGE/bitwise init.
pub(crate) fn build_initial_image(elf: &Elf, private_input: &[u8]) -> HashMap<u64, u8> {
    let mut image: HashMap<u64, u8> = HashMap::new();
    for segment in &elf.data {
        for (i, &word) in segment.values.iter().enumerate() {
            let word_addr = segment.base_addr.wrapping_add(i as u64 * 4);
            for byte_offset in 0..4u64 {
                let byte_addr = word_addr.wrapping_add(byte_offset);
                let byte_value = ((word >> (byte_offset * 8)) & 0xFF) as u8;
                image.insert(byte_addr, byte_value);
            }
        }
    }
    if !private_input.is_empty() {
        use executor::vm::memory::PRIVATE_INPUT_START_INDEX;
        for (i, &b) in private_input_bytes(private_input).iter().enumerate() {
            image.insert(PRIVATE_INPUT_START_INDEX + i as u64, b);
        }
    }
    image
}

/// Build the initial-memory image as a dense per-page store instead of a
/// per-cell `HashMap`. Used by the streaming continuation, which carries the
/// image across all epochs (so its size matters); the byte values are identical
/// to [`build_initial_image`]. Unset cells read back as 0.
pub(crate) fn build_initial_image_paged(elf: &Elf, private_input: &[u8]) -> PagedMem<u8> {
    let mut image = PagedMem::new(0u8);
    for segment in &elf.data {
        for (i, &word) in segment.values.iter().enumerate() {
            let word_addr = segment.base_addr.wrapping_add(i as u64 * 4);
            for byte_offset in 0..4u64 {
                let byte_addr = word_addr.wrapping_add(byte_offset);
                let byte_value = ((word >> (byte_offset * 8)) & 0xFF) as u8;
                image.set(byte_addr, byte_value);
            }
        }
    }
    if !private_input.is_empty() {
        use executor::vm::memory::PRIVATE_INPUT_START_INDEX;
        for (i, &b) in private_input_bytes(private_input).iter().enumerate() {
            image.set(PRIVATE_INPUT_START_INDEX + i as u64, b);
        }
    }
    image
}

/// [`build_initial_image_paged`] written a run at a time
/// ([`PagedMem::set_slice`]): each segment's words as one run of bytes, then
/// the private input's length and bytes, in that order, so a later write wins
/// as there. The same image (`LAMBDA_VM_HOST_HOIST=image`).
pub(crate) fn build_initial_image_by_runs(elf: &Elf, private_input: &[u8]) -> PagedMem<u8> {
    #[cfg(test)]
    host_hoist::calls::note_runs();
    let mut image = PagedMem::new(0u8);
    let mut bytes = Vec::new();
    for segment in &elf.data {
        bytes.clear();
        bytes.extend(segment.values.iter().flat_map(|word| word.to_le_bytes()));
        image.set_slice(segment.base_addr, &bytes);
    }
    if !private_input.is_empty() {
        use executor::vm::memory::PRIVATE_INPUT_START_INDEX;
        // `private_input_bytes`: the length, then the bytes.
        let len_bytes = (private_input.len() as u32).to_le_bytes();
        image.set_slice(PRIVATE_INPUT_START_INDEX, &len_bytes);
        image.set_slice(
            PRIVATE_INPUT_START_INDEX + len_bytes.len() as u64,
            private_input,
        );
    }
    image
}

/// Test helper for computing one epoch's local-to-global touched cells without
/// building every trace table.
#[cfg(test)]
pub(crate) fn epoch_touched_cells<I: ImageSource>(
    elf: &Elf,
    initial_image: &I,
    register_init: &[u32],
    logs: &[Log],
) -> Result<Vec<(u64, u64, u64)>, Error> {
    let instructions = decode::instructions_from_elf(elf)
        .map_err(|e| Error::Execution(format!("Failed to parse instructions: {e}")))?;
    let decode = DecodeTable::from_instructions(&instructions);
    let cpu_ops = collect_cpu_ops(logs, &decode)?;

    let mut memory_state = MemoryState::from_image(initial_image);
    let mut register_state = RegisterState::from_init(register_init);
    let _ = collect_ops_from_cpu(&cpu_ops, &decode, &mut memory_state, &mut register_state)?;

    Ok(touched_cells_from_memory_state(&memory_state))
}

fn touched_cells_from_memory_state(memory_state: &MemoryState) -> local_to_global::EpochTouches {
    let mut touched: Vec<(u64, u64, u64)> = memory_state
        .cells
        .iter()
        .filter(|(_, cell)| cell.1 > 0)
        .map(|(addr, cell)| (addr, cell.0 as u64, cell.1))
        .collect();
    touched.sort_by_key(|&(addr, _, _)| addr);
    touched
}

/// Bucket an initial-memory image into per-page byte arrays for PAGE init columns.
/// A byte at a time ([`crate::paged_mem::init_page_data_by_byte`]).
pub(crate) fn build_init_page_data<I: ImageSource>(image: &I) -> HashMap<u64, Vec<u8>> {
    crate::paged_mem::init_page_data_by_byte(image)
}

fn collect_bitwise_from_page<I: ImageSource>(
    image: &I,
    memory_state: &MemoryState,
    exclude_touched: bool,
    hist: &mut bitwise::BitwiseHistogram,
) {
    use std::collections::BTreeSet;

    let page_size = page::DEFAULT_PAGE_SIZE;

    let init_page_data = build_init_page_data(image);

    // Derive ALL page bases from memory_state (includes ELF + runtime pages)
    let page_bases: BTreeSet<u64> = memory_state.cells.page_bases().collect();

    // Read each offset's final `(value, timestamp)` straight from the dense
    // per-page store instead of a sparse `FinalStateMap` lookup per offset
    // (mostly-miss) — same optimization as `generate_page_tables`. `page_final`
    // derives the final `(fini, ts)` exactly as `generate_page_trace_from_dense`
    // does, so the ARE_BYTES multiplicities match the PAGE table's FINI column and
    // the AreBytes bus stays balanced.
    for &page_base in &page_bases {
        let init_data = init_page_data.get(&page_base);
        let final_page = memory_state.cells.page_data(page_base);

        for offset in 0..page_size {
            // Init value (from ELF or 0). `.get().unwrap_or(0)` matches the relaxed
            // `init_values` contract: a shorter vec reads as trailing zeros.
            let init = init_data.map_or(0u8, |data| data.get(offset).copied().unwrap_or(0));

            let (value, timestamp) = final_page.map_or((0u8, 0u64), |p| p[offset]);
            let (fini, _) = page::page_final(init, value, timestamp, exclude_touched);

            // C1+C2: ARE_BYTES[init, fini] — batched range check for both bytes.
            // Bumped straight into the histogram: this loop visits every byte of
            // every touched page, and the histogram is the only consumer.
            hist.bump(BitwiseOperation::byte_op(
                BitwiseOperationType::AreBytes,
                init,
                fini,
            ));
        }
    }
}

/// BITWISE lookups sent by the COPY table: twelve `IS_HALF` for the three chained
/// dwords on every row, plus four more for `dst_res` on a `write` row.
///
/// The `ZERO` end detection is gone with the lookup it fed: `end` is now pinned by
/// the `restrict_end` constraint group against the borrow out of `count - step`.
#[cfg(test)]
fn collect_bitwise_from_copy(ops: &[copy::CopyOperation]) -> Vec<BitwiseOperation> {
    let mut lookups = Vec::with_capacity(ops.len() * 16);
    for_each_copy_lookup(ops, |op| lookups.push(op));
    lookups
}

/// [`collect_bitwise_from_copy`]'s lookups counted into `histogram`, with no list
/// built: a block's COPY rows are millions, sixteen lookups at most each.
pub(crate) fn count_bitwise_from_copy(
    ops: &[copy::CopyOperation],
    histogram: &mut bitwise::BitwiseHistogram,
) {
    for_each_copy_lookup(ops, |op| histogram.bump(op));
}

/// Every BITWISE lookup the COPY rows `ops` send, in row order.
fn for_each_copy_lookup(ops: &[copy::CopyOperation], mut emit: impl FnMut(BitwiseOperation)) {
    for op in ops {
        let width = u64::from(op.width);
        let count_decr = op.count.wrapping_sub(width);
        let src_incr = op.src.wrapping_add(width);
        let dst_incr = op.dst.wrapping_add(width);

        for value in [src_incr, dst_incr, count_decr] {
            for shift in [0, 16, 32, 48] {
                let half = ((value >> shift) & 0xFFFF) as u16;
                emit(is_half_op(half));
            }
        }

        if op.functionality == copy::Functionality::Write {
            for shift in [0, 16, 32, 48] {
                let half = ((op.dst_res() >> shift) & 0xFFFF) as u16;
                emit(is_half_op(half));
            }
        }
    }
}

/// BITWISE lookups sent by the HINT table: `ARE_BYTES[out[2i], out[2i+1]]` for the
/// 32 output cells, paired exactly as `hint::bus_interactions` pairs its senders, so
/// the BITWISE receiver multiplicities account for them.
fn collect_bitwise_from_hint(hint_ops: &[hint::HintOperation]) -> Vec<BitwiseOperation> {
    let mut lookups = Vec::with_capacity(16 * hint_ops.len());
    for op in hint_ops {
        for i in 0..16 {
            lookups.push(BitwiseOperation::byte_op(
                BitwiseOperationType::AreBytes,
                op.out_bytes[2 * i],
                op.out_bytes[2 * i + 1],
            ));
        }
    }
    lookups
}

// =============================================================================
// BITWISE lookup helpers
// =============================================================================

/// IS_HALF lookup for a value `v in [0, 2^16)` (split into low/high bytes).
fn is_half_op(v: u16) -> BitwiseOperation {
    BitwiseOperation::halfword(
        BitwiseOperationType::IsHalf,
        (v & 0xFF) as u8,
        (v >> 8) as u8,
    )
}

/// IS_BYTE lookup for a single byte (sent as `AreBytes[byte, 0]`).
fn is_byte_op(b: u8) -> BitwiseOperation {
    BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, b, 0)
}

/// BITWISE lookups sent by the ECSM core table (range checks + the `k != 0` ZERO check),
/// so the BITWISE receiver multiplicities account for them.
#[allow(clippy::needless_range_loop)]
pub(crate) fn collect_bitwise_from_ecsm(ops: &[ecsm::EcsmOperation]) -> Vec<BitwiseOperation> {
    let mut out = Vec::new();
    for op in ops {
        let w = &op.witness;
        // IS_BYTE on x2, q0, yG (32 bytes each) and q1 (33 bytes: 0..=32).
        // x2/q0/y_g loop stays at 0..32; q1[32] is outside because q1 is 33 bytes
        // while the others are 32. Do NOT merge into a single loop — extending the
        // loop bound would push q1[32] twice and break AreBytes bus balance.
        for i in 0..32 {
            out.push(is_byte_op(w.x2[i]));
            out.push(is_byte_op(w.q0[i]));
            out.push(is_byte_op(w.y_g[i]));
            out.push(is_byte_op(w.q1[i]));
        }
        out.push(is_byte_op(w.q1[32])); // q1[32]: 33rd byte, not covered by the loop above
        // IS_HALF on the shifted carries (i = 0..62).
        for i in 0..63 {
            out.push(is_half_op((w.c0[i] + ecsm::CARRY_OFFSET_X2) as u16));
            out.push(is_half_op((w.c1[i] + ecsm::CARRY_OFFSET_YG) as u16));
        }
        // IS_HALF on the U256HL limbs of xG_sub_p, k_sub_N and xR_sub_p.
        for i in 0..16 {
            out.push(is_half_op(
                w.x_g_sub_p[2 * i] as u16 + ((w.x_g_sub_p[2 * i + 1] as u16) << 8),
            ));
            out.push(is_half_op(
                w.k_sub_n[2 * i] as u16 + ((w.k_sub_n[2 * i + 1] as u16) << 8),
            ));
            out.push(is_half_op(
                w.x_r_sub_p[2 * i] as u16 + ((w.x_r_sub_p[2 * i + 1] as u16) << 8),
            ));
        }
        // ZERO: assert k != 0 (sum of k's bytes).
        let sum: u32 = w.k.iter().map(|&b| b as u32).sum();
        out.push(BitwiseOperation::zero(sum));
    }
    out
}

/// BITWISE lookups sent by the ECREC table, in the order and under the gate
/// (`OK`, a computed row) of `ecrec::bus_interactions`: byte checks on the
/// witness bytes, halfword checks on the five relations' offset carries and the
/// nine subtraction witnesses, and the four nonzero checks.
pub(crate) fn collect_bitwise_from_ecrec(ops: &[ecrec::EcrecOperation]) -> Vec<BitwiseOperation> {
    let mut out = Vec::new();
    let half = |bytes: &[u8; 32], i: usize| bytes[2 * i] as u16 + ((bytes[2 * i + 1] as u16) << 8);
    for op in ops {
        let w = &op.witness;
        if op.words {
            out.extend(super::ecrec_w::extra_bitwise_ops(op));
        }
        if w.nqr {
            // An r that is no curve x: only the two curve relations' bytes and
            // carries are checked (at `OK + NQR`).
            for bytes in [&w.y_r, &w.x2, &w.q0] {
                out.extend(bytes.iter().map(|&b| is_byte_op(b)));
            }
            out.extend(w.q1.iter().map(|&b| is_byte_op(b)));
            for (carries, offset) in [
                (&w.c0, ecsm::CARRY_OFFSET_X2),
                (&w.c1, ecsm::CARRY_OFFSET_YG),
            ] {
                for c in carries.iter().take(63) {
                    out.push(is_half_op((c + offset) as u16));
                }
            }
            continue;
        }
        if !w.ok {
            continue;
        }
        for bytes in [&w.w, &w.qw, &w.qz, &w.qu, &w.y_r, &w.x2, &w.q0] {
            out.extend(bytes.iter().map(|&b| is_byte_op(b)));
        }
        out.extend(w.q1.iter().map(|&b| is_byte_op(b)));
        out.push(is_byte_op(w.h));
        for (carries, offset) in [
            (&w.cw, ecrec::CARRY_OFFSET_MODN),
            (&w.cz, ecrec::CARRY_OFFSET_MODN),
            (&w.cu, ecrec::CARRY_OFFSET_MODN),
            (&w.c0, ecsm::CARRY_OFFSET_X2),
            (&w.c1, ecsm::CARRY_OFFSET_YG),
        ] {
            for c in carries.iter().take(63) {
                out.push(is_half_op((c + offset) as u16));
            }
        }
        for bytes in [
            &w.r_sub_n,
            &w.s_sub_n,
            &w.u1_sub_n,
            &w.u2_sub_n,
            &w.y_r_sub_p,
            &w.x_a_sub_p,
            &w.x_b_sub_p,
            &w.x_q_sub_p,
            &w.y_q_sub_p,
        ] {
            for i in 0..16 {
                out.push(is_half_op(half(bytes, i)));
            }
        }
        for bytes in [&w.r, &w.s, &w.u1, &w.u2] {
            out.push(BitwiseOperation::zero(
                bytes.iter().map(|&b| b as u32).sum(),
            ));
        }
    }
    out
}

/// BITWISE lookups sent by every ECDAS row (range checks on the byte limbs +
/// carries), over the rows a build keeps compact, each widened back to its op
/// as it is read ([`ecdas::CompactEcdasOp`]).
#[cfg(test)]
pub(crate) fn collect_bitwise_from_compact_ecdas(
    rows: &[ecdas::CompactEcdasOp],
) -> Vec<BitwiseOperation> {
    collect_bitwise_from_compact_ecdas_in(rows, ecdas::EcdasForm::Bytes)
}

/// [`collect_bitwise_from_compact_ecdas`] for ECDAS's table in `form`.
pub(crate) fn collect_bitwise_from_compact_ecdas_in(
    rows: &[ecdas::CompactEcdasOp],
    form: ecdas::EcdasForm,
) -> Vec<BitwiseOperation> {
    let mut out = Vec::new();
    for row in rows {
        match form {
            ecdas::EcdasForm::Bytes => ecdas_lookups(&row.to_op(), &mut out),
            ecdas::EcdasForm::Halves => {
                ecdas_halves_lookups(&ecdas::EcdasRow::step_bytes(row), &mut out)
            }
        }
    }
    out
}

/// One ECDAS row's BITWISE lookups under [`ecdas::EcdasForm::Halves`],
/// appended to `out`, as `ecdas::bus_interactions_for` sends them: the
/// checked bytes two to a lookup, then each relation's carries — `LO` to
/// `IS_HALF`, the `HI`s two to a lookup (the last with 0).
pub(crate) fn ecdas_halves_lookups(s: &ecdas::StepBytes<'_>, out: &mut Vec<BitwiseOperation>) {
    let mut bytes = [0u8; 196];
    bytes[0] = s.round;
    let mut at = 1;
    for part in [
        &s.lambda[..],
        &s.q[0][..],
        &s.x_r[..],
        &s.q[1][..],
        &s.y_r[..],
        &s.q[2][..],
    ] {
        bytes[at..at + part.len()].copy_from_slice(part);
        at += part.len();
    }
    debug_assert_eq!(at, bytes.len());
    for pair in bytes.chunks(2) {
        out.push(BitwiseOperation::byte_op(
            BitwiseOperationType::AreBytes,
            pair[0],
            pair[1],
        ));
    }
    for carries in s.halves_carries() {
        let split = carries.map(ecdas::split_carry);
        for &(lo, _) in &split {
            out.push(is_half_op(lo as u16));
        }
        for pair in split.chunks(2) {
            let hi = |i: usize| pair.get(i).map_or(0, |&(_, h)| h as u8);
            out.push(BitwiseOperation::byte_op(
                BitwiseOperationType::AreBytes,
                hi(0),
                hi(1),
            ));
        }
    }
}

/// One ECDAS row's BITWISE lookups, appended to `out`.
#[allow(clippy::needless_range_loop)]
fn ecdas_lookups(op: &ecdas::EcdasOperation, out: &mut Vec<BitwiseOperation>) {
    {
        let s = &op.step;
        out.push(is_byte_op(s.round));
        for i in 0..32 {
            out.push(is_byte_op(s.lambda[i]));
            out.push(is_byte_op(s.x_r[i]));
            out.push(is_byte_op(s.y_r[i]));
        }
        for i in 0..33 {
            out.push(is_byte_op(s.q0[i]));
            out.push(is_byte_op(s.q1[i]));
            out.push(is_byte_op(s.q2[i]));
        }
        for i in 0..63 {
            out.push(is_half_op((s.c0[i] + ecdas::CARRY_OFFSET_LAMBDA) as u16));
            out.push(is_half_op((s.c1[i] + ecdas::CARRY_OFFSET_XR) as u16));
            out.push(is_half_op((s.c2[i] + ecdas::CARRY_OFFSET_YR) as u16));
        }
    }
}

/// Collect BITWISE lookups generated by the BLAKE3 chip.
///
/// Mirrors `blake3::bus_interactions` send-for-send: the alignment AND, the
/// addr AreBytes pairs, the pointer IS_HALFs, the mixing-core / feed-forward
/// ByteAlu XORs and shift-halfword AreBytes (both via `blake3::ValueFlow`,
/// the same canonical enumeration the senders are built from), the message
/// AreBytes and the OLD_OUT AreBytes.
///
/// The absorb mode's rows are mirrored the same way, off the same
/// `blake3::expand_absorb` the trace filler uses, so a row and the
/// multiplicities it consumes cannot come from two different enumerations.
pub(crate) fn collect_bitwise_from_blake3(
    blake3_ops: &[Blake3Operation],
    absorb_ops: &[blake3::Blake3AbsorbOperation],
) -> Vec<BitwiseOperation> {
    let mut ops = Vec::new();

    /// The four halfword range checks of one DWordHL pointer.
    fn is_half_dword(ops: &mut Vec<BitwiseOperation>, ptr: u64) {
        for shift in [0, 16, 32, 48] {
            let half = ((ptr >> shift) & 0xFFFF) as u16;
            ops.push(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                ((half >> 8) & 0xFF) as u8,
            ));
        }
    }

    for bop in blake3_ops {
        let state_addr = bop.state_addr;

        // Alignment: addr[0] & 7 = 0.
        ops.push(BitwiseOperation::byte_op(
            BitwiseOperationType::ByteAluAnd,
            (state_addr & 0xFF) as u8,
            7,
        ));

        // Addr byte range checks: (addr[2i], addr[2i+1]) pairs.
        for i in 0..4 {
            let lo = ((state_addr >> (2 * i * 8)) & 0xFF) as u8;
            let hi = ((state_addr >> ((2 * i + 1) * 8)) & 0xFF) as u8;
            ops.push(BitwiseOperation::byte_op(
                BitwiseOperationType::AreBytes,
                lo,
                hi,
            ));
        }

        // IS_HALF for the 22 pointers' halfwords.
        for k in 0..blake3::STATE_DWORDS {
            let ptr = state_addr
                .checked_add(k as u64 * 8)
                .expect("blake3 state address range must be validated by the executor");
            for shift in [0, 16, 32, 48] {
                let half = ((ptr >> shift) & 0xFFFF) as u16;
                ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    (half & 0xFF) as u8,
                    ((half >> 8) & 0xFF) as u8,
                ));
            }
        }

        // Mixing core + feed-forward, in the senders' canonical order.
        let flow = blake3::ValueFlow::compute(&bop.h, &bop.m, bop.t, bop.block_len, bop.flags);
        for &(a, b, _out) in &flow.xors {
            for byte in 0..4 {
                ops.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::ByteAluXor,
                    ((a >> (8 * byte)) & 0xFF) as u8,
                    ((b >> (8 * byte)) & 0xFF) as u8,
                ));
            }
        }
        for &(sll_lo, sllc_lo, sll_hi, sllc_hi, _y) in &flow.rots {
            for hw in [sll_lo, sllc_lo, sll_hi, sllc_hi] {
                ops.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::AreBytes,
                    (hw & 0xFF) as u8,
                    (hw >> 8) as u8,
                ));
            }
        }

        // Message AreBytes: (byte 2p, byte 2p+1) of each m word.
        for m in bop.m {
            for p in 0..2 {
                ops.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::AreBytes,
                    ((m >> (16 * p)) & 0xFF) as u8,
                    ((m >> (16 * p + 8)) & 0xFF) as u8,
                ));
            }
        }

        // OLD_OUT AreBytes pairs.
        for p in 0..32 {
            ops.push(BitwiseOperation::byte_op(
                BitwiseOperationType::AreBytes,
                bop.old_out[2 * p],
                bop.old_out[2 * p + 1],
            ));
        }
    }

    // ---- absorb mode ----
    for aop in absorb_ops {
        let rows = blake3::expand_absorb(aop);
        let n_rows = rows.len();
        for (i, r) in rows.iter().enumerate() {
            let compressing = !r.end;
            // Gated on μ: every row of the group.
            ops.push(BitwiseOperation::byte_op(
                BitwiseOperationType::ByteAluAnd,
                (aop.ctrl_addr & 0xFF) as u8,
                7,
            ));
            for p in 0..4 {
                let lo = ((aop.ctrl_addr >> (2 * p * 8)) & 0xFF) as u8;
                let hi = ((aop.ctrl_addr >> ((2 * p + 1) * 8)) & 0xFF) as u8;
                ops.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::AreBytes,
                    lo,
                    hi,
                ));
            }
            // Only the control region's pointers: ptr[8..22] are MU_S-gated.
            for k in 0..blake3::CTRL_DWORDS {
                is_half_dword(
                    &mut ops,
                    aop.ctrl_addr
                        .checked_add(k as u64 * 8)
                        .expect("absorb control region range must be validated by the executor"),
                );
            }
            // OLD_OUT is all-zero except on the END row, where it carries the
            // previous content of cv_out; the check itself is μ-gated either way.
            for p in 0..32 {
                let (lo, hi) = if r.end {
                    (aop.old_cv_out.get(2 * p), aop.old_cv_out.get(2 * p + 1))
                } else {
                    (None, None)
                };
                ops.push(BitwiseOperation::byte_op(
                    BitwiseOperationType::AreBytes,
                    lo.copied().unwrap_or(0),
                    hi.copied().unwrap_or(0),
                ));
            }
            // ZERO[REMAINING] -> END, on every absorb row.
            ops.push(BitwiseOperation::zero(r.remaining));
            // M_BASE halfwords, on every absorb row (it rides the chain to END).
            is_half_dword(&mut ops, r.m_base);
            if r.first {
                // IS_HALF[Q]: the x11 8-alignment witness, `M_BASE[0] / 8`.
                let q = (r.m_base & 0xFFFF) / 8;
                ops.push(BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    (q & 0xFF) as u8,
                    ((q >> 8) & 0xFF) as u8,
                ));
            }

            if compressing {
                // ZERO[REM_DECR] -> NEXT_IS_END, on compressing rows only.
                ops.push(BitwiseOperation::zero(r.remaining - 1));
                // The mixing core, in the senders' canonical order.
                let flow = blake3::ValueFlow::compute(&r.h, &r.m, 0, 64, r.flags);
                for &(a, b, _out) in &flow.xors {
                    for byte in 0..4 {
                        ops.push(BitwiseOperation::byte_op(
                            BitwiseOperationType::ByteAluXor,
                            ((a >> (8 * byte)) & 0xFF) as u8,
                            ((b >> (8 * byte)) & 0xFF) as u8,
                        ));
                    }
                }
                for &(sll_lo, sllc_lo, sll_hi, sllc_hi, _y) in &flow.rots {
                    for hw in [sll_lo, sllc_lo, sll_hi, sllc_hi] {
                        ops.push(BitwiseOperation::byte_op(
                            BitwiseOperationType::AreBytes,
                            (hw & 0xFF) as u8,
                            (hw >> 8) as u8,
                        ));
                    }
                }
                for m in r.m {
                    for p in 0..2 {
                        ops.push(BitwiseOperation::byte_op(
                            BitwiseOperationType::AreBytes,
                            ((m >> (16 * p)) & 0xFF) as u8,
                            ((m >> (16 * p + 8)) & 0xFF) as u8,
                        ));
                    }
                }
                // M_BASE_INCR and the 8 message dword pointers.
                is_half_dword(&mut ops, r.m_base.wrapping_add(64));
                for j in 0..blake3::MSG_DWORDS {
                    is_half_dword(
                        &mut ops,
                        r.m_base
                            .checked_add(j as u64 * 8)
                            .expect("absorb message range must be validated by the executor"),
                    );
                }
            } else {
                // END row: `h`'s bytes are range-checked here instead of by the
                // mixing core, which is gated off (soundness ledger 14).
                for p in 0..16 {
                    let w = r.h[p / 2];
                    let shift = 16 * (p % 2);
                    ops.push(BitwiseOperation::byte_op(
                        BitwiseOperationType::AreBytes,
                        ((w >> shift) & 0xFF) as u8,
                        ((w >> (shift + 8)) & 0xFF) as u8,
                    ));
                }
            }

            if r.first {
                // The in-circuit block cap: IsB20[REM_DECR · 2^10].
                let value = (r.remaining as u64 - 1) * blake3::ABSORB_CAP_SCALE;
                ops.push(BitwiseOperation::b20(
                    (value & 0xFF) as u8,
                    ((value >> 8) & 0xFF) as u8,
                    ((value >> 16) & 0xF) as u8,
                ));
            }
            debug_assert_eq!(r.first, i == 0, "FIRST is the group's first row");
            debug_assert_eq!(r.end, i + 1 == n_rows, "END is the group's last row");
        }
    }

    ops
}

/// Collect BITWISE lookups generated by the keccak chips.
///
/// The keccak round chip sends BYTE_ALU and ARE_BYTES interactions (the θ/ρ
/// halfword shifts are enforced by inline constraints, not HWSL lookups); the
/// keccak core chip sends IS_HALF interactions.
/// All of these must be registered so the BITWISE table's multiplicities are correct.
#[cfg(test)]
pub(crate) fn collect_bitwise_from_keccak(keccak_ops: &[KeccakOperation]) -> Vec<BitwiseOperation> {
    collect_bitwise_from_keccak_for(keccak_ops, KeccakRndForm::Full)
}

/// [`collect_bitwise_from_keccak`] with KECCAK_RND's byte checks as `form`
/// sends them.
#[allow(clippy::needless_range_loop)]
pub(crate) fn collect_bitwise_from_keccak_for(
    keccak_ops: &[KeccakOperation],
    form: KeccakRndForm,
) -> Vec<BitwiseOperation> {
    let mut ops = Vec::new();
    for_each_keccak_lookup(keccak_ops, form, |op| ops.push(op));
    ops
}

/// [`collect_bitwise_from_keccak`]'s lookups counted into `histogram`, with no
/// list built: about five thousand a permutation.
#[cfg(test)]
pub(crate) fn count_bitwise_from_keccak(
    keccak_ops: &[KeccakOperation],
    histogram: &mut bitwise::BitwiseHistogram,
) {
    count_bitwise_from_keccak_for(keccak_ops, KeccakRndForm::Full, histogram);
}

/// [`count_bitwise_from_keccak`] with KECCAK_RND's byte checks as `form` sends
/// them.
pub(crate) fn count_bitwise_from_keccak_for(
    keccak_ops: &[KeccakOperation],
    form: KeccakRndForm,
    histogram: &mut bitwise::BitwiseHistogram,
) {
    for_each_keccak_lookup(keccak_ops, form, |op| histogram.bump(op));
}

/// Every BITWISE lookup the keccak chips send for `keccak_ops`, permutation by
/// permutation, its rounds replayed.
#[allow(clippy::needless_range_loop)]
fn for_each_keccak_lookup(
    keccak_ops: &[KeccakOperation],
    form: KeccakRndForm,
    mut emit: impl FnMut(BitwiseOperation),
) {
    for kop in keccak_ops {
        if let Some(sponge) = &kop.sponge {
            emit_sponge_lookups(kop, sponge, &mut emit);
        } else {
            emit_permute_lookups(kop, &mut emit);
        }
        // Local byte lookups are received by each group's LOCAL_BYTES table,
        // never by BITWISE.
        if !form.byte_lookups_local() {
            emit_round_lookups(kop, form, &mut emit);
        }
    }
}

/// The BITWISE lookups a sponge row of KECCAK sends (`keccak::sponge_bus_interactions`):
/// the 136 rate XORs `INPUT = PREV ⊕ m'`, the halves of `SRC_LO + 135`, and on the
/// last row the halves of `OUT_LO + 31`.
fn emit_sponge_lookups(
    kop: &KeccakOperation,
    sponge: &keccak::SpongeRow,
    emit: &mut impl FnMut(BitwiseOperation),
) {
    let prev = kop.sponge_prev(sponge);
    let padded = sponge.padded();
    for i in 0..keccak::cols::RATE {
        emit(BitwiseOperation::byte_op(
            BitwiseOperationType::ByteAluXor,
            prev[i],
            padded[i],
        ));
    }
    let halves = |value: u64, emit: &mut dyn FnMut(BitwiseOperation)| {
        for half in [value & 0xFFFF, value >> 16] {
            emit(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                ((half >> 8) & 0xFF) as u8,
            ));
        }
    };
    halves((sponge.src & 0xFFFF_FFFF) + 135, &mut *emit);
    if sponge.last {
        halves((sponge.out & 0xFFFF_FFFF) + 31, &mut *emit);
    }
    // Under the word memory format the row is KECCAK_W's: its keys' halves
    // and its words' bytes.
    if let Some(words) = sponge.words.as_deref() {
        super::keccak_w::extra_bitwise_ops(kop, sponge, words, emit);
    }
}

/// The BITWISE lookups a permute row of KECCAK sends: the alignment AND, the
/// address bytes and the low halves of the lane pointers.
fn emit_permute_lookups(kop: &KeccakOperation, emit: &mut impl FnMut(BitwiseOperation)) {
    {
        let state_addr = kop.state_addr;

        emit(BitwiseOperation::byte_op(
            BitwiseOperationType::ByteAluAnd,
            (state_addr & 0xFF) as u8,
            7,
        ));

        // Range-check addr bytes (paired with the ARE_BYTES sends in
        // keccak::bus_interactions): without this the field-element value of
        // the addr_lo / addr_hi linear combinations is unconstrained per byte.
        // 4 paired ops matching the (addr[2i], addr[2i+1]) sender pairing.
        for i in 0..4 {
            let lo = ((state_addr >> (2 * i * 8)) & 0xFF) as u8;
            let hi = ((state_addr >> ((2 * i + 1) * 8)) & 0xFF) as u8;
            emit(BitwiseOperation::byte_op(
                BitwiseOperationType::AreBytes,
                lo,
                hi,
            ));
        }

        // IS_HALF for state_ptr half_lo (25 per call). The top 48 bits go to
        // IS_WH through `IS_WHH`; that table counts its own checks.
        for lane_idx in 0..25 {
            let ptr = state_addr
                .checked_add(lane_idx as u64 * 8)
                .expect("keccak state address range must be validated by the executor");
            let half = (ptr & 0xFFFF) as u16;
            emit(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                (half & 0xFF) as u8,
                ((half >> 8) & 0xFF) as u8,
            ));
        }
    }
}

/// The BITWISE lookups the 24 KECCAK_RND rows of one permutation send.
#[allow(clippy::needless_range_loop)]
fn emit_round_lookups(
    kop: &KeccakOperation,
    form: KeccakRndForm,
    emit: &mut impl FnMut(BitwiseOperation),
) {
    emit_keccak_rnd_rounds(&kop.input, form, 0..24, emit);
}

/// The byte lookups KECCAK_RND's rows `rounds` (of the 24) send for one
/// permutation of `input`, each as the BITWISE operation it names, its rounds
/// replayed: what a row of round `r` sends is emitted as round `r` is.
#[allow(clippy::needless_range_loop)]
pub(crate) fn emit_keccak_rnd_rounds(
    input: &[u64; 25],
    form: KeccakRndForm,
    rounds: std::ops::Range<usize>,
    sink: &mut impl FnMut(BitwiseOperation),
) {
    use executor::vm::instruction::execution::{KECCAK_RC, KECCAK_RHO};
    {
        // Replay keccak round computation to extract bitwise lookups
        let mut state = *input;
        for round in 0..24 {
            let live = rounds.contains(&round);
            let mut emit = |op: BitwiseOperation| {
                if live {
                    sink(op)
                }
            };
            // --- theta: Cxz chain BYTE_ALU[XOR] (160) ---
            let mut cxz = [[[0u8; 8]; 4]; 5];
            for x in 0..5 {
                for b in 0..8 {
                    let v0 = ((state[x] >> (b * 8)) & 0xFF) as u8;
                    let v1 = ((state[x + 5] >> (b * 8)) & 0xFF) as u8;
                    cxz[x][0][b] = v0 ^ v1;
                    emit(BitwiseOperation::byte_op(
                        BitwiseOperationType::ByteAluXor,
                        v0,
                        v1,
                    ));
                }
                for stage in 1..4usize {
                    let y = stage + 1;
                    for b in 0..8 {
                        let prev = cxz[x][stage - 1][b];
                        let sv = ((state[x + 5 * y] >> (b * 8)) & 0xFF) as u8;
                        cxz[x][stage][b] = prev ^ sv;
                        emit(BitwiseOperation::byte_op(
                            BitwiseOperationType::ByteAluXor,
                            prev,
                            sv,
                        ));
                    }
                }
            }

            // theta: ARE_BYTES on Cxz_left (20 pairs). The rotate-by-1 shift is
            // enforced by the keccak_rnd inline μ-gated identity, so no HWSL
            // lookup is emitted here. Cxz_right is range-checked via IS_BIT
            // polynomial constraints on the keccak_rnd chip (spec d75944ee).
            let mut rotated_c = [[0u8; 8]; 5];
            for x in 0..5 {
                let c = cxz[x][3];
                for hw in 0..4 {
                    let halfword = (c[hw * 2] as u16) | ((c[hw * 2 + 1] as u16) << 8);
                    let shifted = halfword << 1; // u16 wraps
                    // ARE_BYTES for cxz_left bytes: paired (low, high) of the halfword,
                    // matching `(cxz_left[x][2i], cxz_left[x][2i+1])` sender pairing;
                    // not sent under `KeccakRndForm::Lean`.
                    if form.checks_cxz_left() {
                        emit(BitwiseOperation::byte_op(
                            BitwiseOperationType::AreBytes,
                            (shifted & 0xFF) as u8,
                            ((shifted >> 8) & 0xFF) as u8,
                        ));
                    }
                }
                // Reconstruct rotated_c using the bit-typed Cxz_right.
                let mut left_bytes = [0u8; 8];
                let mut right_bits = [0u8; 4];
                for hw in 0..4 {
                    let halfword = (c[hw * 2] as u16) | ((c[hw * 2 + 1] as u16) << 8);
                    let shifted = halfword << 1;
                    left_bytes[hw * 2] = (shifted & 0xFF) as u8;
                    left_bytes[hw * 2 + 1] = ((shifted >> 8) & 0xFF) as u8;
                    right_bits[hw] = (halfword >> 15) as u8;
                }
                for b in 0usize..8 {
                    let right_contribution = if b.is_multiple_of(2) {
                        right_bits[(b / 2 + 3) % 4]
                    } else {
                        0
                    };
                    rotated_c[x][b] = left_bytes[b].wrapping_add(right_contribution);
                }
            }

            // theta: Dxz BYTE_ALU[XOR] (40)
            let mut d_bytes = [[0u8; 8]; 5];
            for x in 0..5 {
                for b in 0..8 {
                    let a = cxz[(x + 4) % 5][3][b];
                    let rb = rotated_c[(x + 1) % 5][b];
                    d_bytes[x][b] = a ^ rb;
                    emit(BitwiseOperation::byte_op(
                        BitwiseOperationType::ByteAluXor,
                        a,
                        rb,
                    ));
                }
            }

            // theta final: BYTE_ALU[XOR] (200)
            let mut theta_lanes = [0u64; 25];
            for x in 0..5 {
                for y in 0..5 {
                    let lane = state[x + 5 * y];
                    let mut d_lane = 0u64;
                    for b in 0..8 {
                        d_lane |= (d_bytes[x][b] as u64) << (b * 8);
                    }
                    theta_lanes[x + 5 * y] = lane ^ d_lane;
                    for b in 0..8 {
                        let s = ((lane >> (b * 8)) & 0xFF) as u8;
                        emit(BitwiseOperation::byte_op(
                            BitwiseOperationType::ByteAluXor,
                            s,
                            d_bytes[x][b],
                        ));
                    }
                }
            }

            // rho: ARE_BYTES (200 pairs). The per-lane shift is enforced by the
            // keccak_rnd inline μ-gated identities, so no HWSL lookup is emitted.
            for x in 0..5 {
                for y in 0..5 {
                    let rho_offset = KECCAK_RHO[x][y] as usize;
                    let rnc_val = (rho_offset % 16) as u8;
                    let theta_lane = theta_lanes[x + 5 * y];
                    for hw in 0..4 {
                        let halfword = ((theta_lane >> (hw * 16)) & 0xFFFF) as u16;
                        let (shifted, carry) = if rnc_val == 0 {
                            (halfword, 0u16)
                        } else {
                            (halfword << rnc_val, halfword >> (16 - rnc_val))
                        };
                        // ARE_BYTES paired as (rot_left[b], rot_right[b]) for
                        // each byte of the halfword, matching the sender pairing
                        // in keccak_rnd::bus_interactions.
                        emit(BitwiseOperation::byte_op(
                            BitwiseOperationType::AreBytes,
                            (shifted & 0xFF) as u8,
                            (carry & 0xFF) as u8,
                        ));
                        emit(BitwiseOperation::byte_op(
                            BitwiseOperationType::AreBytes,
                            ((shifted >> 8) & 0xFF) as u8,
                            ((carry >> 8) & 0xFF) as u8,
                        ));
                    }
                }
            }

            // pi: compute pi_lanes
            let mut pi_lanes = [0u64; 25];
            for x in 0..5 {
                for y in 0..5 {
                    let rotated = theta_lanes[x + 5 * y].rotate_left(KECCAK_RHO[x][y]);
                    let dst_x = y;
                    let dst_y = (2 * x + 3 * y) % 5;
                    pi_lanes[dst_x + 5 * dst_y] = rotated;
                }
            }

            // chi: BYTE_ALU[AND] (200) + BYTE_ALU[XOR] (200)
            let mut chi_lanes = [0u64; 25];
            for x in 0..5 {
                for y in 0..5 {
                    let not_next = !pi_lanes[(x + 1) % 5 + 5 * y];
                    let next2 = pi_lanes[(x + 2) % 5 + 5 * y];
                    let and_val = not_next & next2;
                    chi_lanes[x + 5 * y] = pi_lanes[x + 5 * y] ^ and_val;
                    for b in 0..8 {
                        let not_byte = ((not_next >> (b * 8)) & 0xFF) as u8;
                        let n2_byte = ((next2 >> (b * 8)) & 0xFF) as u8;
                        emit(BitwiseOperation::byte_op(
                            BitwiseOperationType::ByteAluAnd,
                            not_byte,
                            n2_byte,
                        ));
                        let pi_byte = ((pi_lanes[x + 5 * y] >> (b * 8)) & 0xFF) as u8;
                        let and_byte = ((and_val >> (b * 8)) & 0xFF) as u8;
                        emit(BitwiseOperation::byte_op(
                            BitwiseOperationType::ByteAluXor,
                            pi_byte,
                            and_byte,
                        ));
                    }
                }
            }

            // iota: BYTE_ALU[XOR] (8)
            let rc_val = KECCAK_RC[round];
            for b in 0..8 {
                let chi_byte = ((chi_lanes[0] >> (b * 8)) & 0xFF) as u8;
                let rc_byte = ((rc_val >> (b * 8)) & 0xFF) as u8;
                emit(BitwiseOperation::byte_op(
                    BitwiseOperationType::ByteAluXor,
                    chi_byte,
                    rc_byte,
                ));
            }

            // Update state
            chi_lanes[0] ^= rc_val;
            state = chi_lanes;
        }
    }
}

/// every address accessed during execution (ELF init + runtime stores/loads).
/// ELF pages get their init data from the binary; all others are zero-init.
#[cfg(test)]
fn generate_page_tables<I: ImageSource>(
    image: &I,
    memory_state: &MemoryState,
    private_input: &[u8],
    exclude_touched: bool,
) -> (
    Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    Vec<PageConfig>,
) {
    let page_configs = page_configs_of(image, memory_state, private_input);
    let pages = page_configs
        .iter()
        .map(|config| page_trace(config, memory_state, exclude_touched))
        .collect();
    (pages, page_configs)
}

/// The PAGE table of `config`'s page.
///
/// The per-page final `(value, timestamp)` is read straight from the dense
/// `memory_state.cells` store (one indexed read per offset) rather than routing
/// through a sparse `FinalStateMap` whose per-page (mostly-miss) lookups dominated
/// PAGE generation. `exclude_touched` (continuation epoch with L2G bookend) drops
/// runtime-written cells (ts > 0) so PAGE self-cancels them (init == fini, ts == 0)
/// and the local-to-global table owns their Memory-bus init/fini instead — applied
/// per offset inside `generate_page_trace_from_dense`.
fn page_trace(
    config: &PageConfig,
    memory_state: &MemoryState,
    exclude_touched: bool,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let final_page = memory_state.cells.page_data(config.page_base);
    page::generate_page_trace_from_dense(config, final_page, exclude_touched)
}

/// [`page_trace`] in `form` ([`page::generate_page_trace_from_dense_as`]).
fn page_trace_as(
    config: &PageConfig,
    memory_state: &MemoryState,
    exclude_touched: bool,
    form: crate::tables::gpack::TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let final_page = memory_state.cells.page_data(config.page_base);
    page::generate_page_trace_from_dense_as(config, final_page, exclude_touched, form)
}

/// The PAGE configs of a run, one a page the memory state holds, in base
/// order: private-input pages, then pages the initial image fills, then
/// zero-init pages, as [`generate_page_tables`] makes them — the PAGE layout,
/// known before any PAGE table is generated.
fn page_configs_of<I: ImageSource>(
    image: &I,
    memory_state: &MemoryState,
    private_input: &[u8],
) -> Vec<PageConfig> {
    use std::collections::BTreeSet;
    #[cfg(test)]
    host_hoist::calls::note_by_byte();

    // Per-page init bytes from the initial-memory image.
    // Its seconds on the build marks (a no-op unless a build records them).
    let pass_t = std::time::Instant::now();
    let init_page_data = build_init_page_data(image);
    build_stamps::mark(&format!(
        "p3 pages init data took {:.3}s",
        pass_t.elapsed().as_secs_f64()
    ));

    // Derive ALL page bases from memory_state (includes ELF + runtime pages)
    let page_bases: BTreeSet<u64> = memory_state.cells.page_bases().collect();

    // Determine which page bases hold private input data — count-based, via the
    // shared helpers (single source of truth with the continuation path).
    let num_private_input_pages = page::private_input_page_count(private_input);

    page_bases
        .into_iter()
        .map(|page_base| {
            if page::is_private_input_page(page_base, num_private_input_pages) {
                let init_data = init_page_data.get(&page_base).cloned().unwrap_or_default();
                PageConfig::with_private_input(page_base, init_data)
            } else if let Some(init_data) = init_page_data.get(&page_base) {
                PageConfig::with_data(page_base, init_data.clone())
            } else {
                PageConfig::zero_init(page_base)
            }
        })
        .collect()
}

/// [`page_configs_of`] from the image's whole pages
/// ([`ImageSource::init_page_data`]), each page's bytes moved into its config
/// rather than copied: the same configs (`LAMBDA_VM_HOST_HOIST=pages`).
fn page_configs_hoisted<I: ImageSource>(
    image: &I,
    memory_state: &MemoryState,
    private_input: &[u8],
) -> Vec<PageConfig> {
    #[cfg(test)]
    host_hoist::calls::note_hoisted();
    let mut init_page_data = image.init_page_data();
    let num_private_input_pages = page::private_input_page_count(private_input);
    // Page bases ascending, as `page_configs_of`'s set of them iterates.
    memory_state
        .cells
        .page_bases()
        .map(|page_base| {
            if page::is_private_input_page(page_base, num_private_input_pages) {
                let init_data = init_page_data.remove(&page_base).unwrap_or_default();
                PageConfig::with_private_input(page_base, init_data)
            } else if let Some(init_data) = init_page_data.remove(&page_base) {
                PageConfig::with_data(page_base, init_data)
            } else {
                PageConfig::zero_init(page_base)
            }
        })
        .collect()
}

// =============================================================================
// Trace Generation
// =============================================================================

/// Per-ELF DECODE artifacts: the parsed instruction map, the pristine DECODE
/// trace (multiplicities all zero) and its PC→row index. They are a pure
/// function of the ELF, so continuation epochs build them once
/// ([`DecodeArtifacts::from_elf`]) and share them across every epoch's trace
/// build ([`Traces::from_image_and_logs_with_decode`]) instead of re-parsing
/// the ELF and regenerating the trace per epoch.
pub struct DecodeArtifacts {
    decode_trace: TraceTable<GoldilocksField, GoldilocksExtension>,
    /// Every instruction's decode by DECODE row: what the CPU ops are read
    /// with (shared with the threads that generate CPU chunks).
    decode: Arc<DecodeTable>,
}

impl DecodeArtifacts {
    /// Parse the ELF and generate the pristine DECODE trace.
    ///
    /// IMPORTANT: uses `generate_decode_trace` (same as
    /// `compute_precomputed_commitment`) so the DECODE trace row ordering
    /// matches the AIR's hardcoded commitment.
    pub fn from_elf(elf: &Elf) -> Result<Self, Error> {
        let instructions = decode::instructions_from_elf(elf)
            .map_err(|e| Error::Execution(format!("Failed to parse instructions: {e}")))?;
        let (decode_trace, _) = decode::generate_decode_trace(&instructions);
        let decode = Arc::new(DecodeTable::from_instructions(&instructions));
        Ok(Self {
            decode_trace,
            decode,
        })
    }
}

/// An epoch's collected operations and end state (Phases 1-2 of the trace
/// build), produced by [`Traces::collect_epoch`] and consumed by
/// [`Traces::build_from_collected`]. Collection must run in epoch order (it
/// reads the advancing memory image); everything downstream of this struct is
/// epoch-local. The cross-epoch values a continuation producer needs — the
/// touched-cell set and the final register file — are derivable here, before
/// any table is generated.
pub struct CollectedEpoch {
    ops: CollectedOps,
    memory_state: MemoryState,
    register_state: RegisterState,
}

impl CollectedEpoch {
    /// The epoch's touched memory cells (sorted by address): the exact values
    /// `build_traces` later stores in `Traces::touched_memory_cells` (both are
    /// [`touched_cells_from_memory_state`] over the same immutable
    /// `memory_state`), available before any table is built.
    pub fn touched_memory_cells(&self) -> local_to_global::EpochTouches {
        touched_cells_from_memory_state(&self.memory_state)
    }

    /// The epoch's final register file (`R_{i+1}`) in
    /// `register_word_address_list` order: the exact values
    /// [`register::fini_from_trace`] reads off the generated REGISTER trace
    /// (see [`register::fini_from_final_state`]), available before the trace
    /// exists.
    pub fn register_fini(&self, register_init: &[u32]) -> Vec<u32> {
        register::fini_from_final_state(&self.register_state.to_final_state_map(), register_init)
    }
}

/// All generated trace tables.
///
/// Every `Vec` field here may be **empty**: a chip the run never reaches carries
/// no table at all, so indexing one without checking panics on a program that
/// happens not to use it. The only exceptions are `cpus` and `memw_registers`,
/// which are built through `chunk_and_generate` and always carry at least one
/// (padded) chunk — the same two `TableCounts::validate` requires. Several
/// fields below spell this out individually; the rule is the struct's, not
/// theirs.
#[cfg_attr(test, derive(Clone))]
pub struct Traces {
    /// CPU execution traces (split into chunks of max_rows::CPU)
    pub cpus: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// BITWISE precomputed lookup table (2^20 rows)
    pub bitwise: TraceTable<GoldilocksField, GoldilocksExtension>,

    /// LT comparison traces (split into chunks of max_rows::LT)
    pub lts: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// SHIFT shift operation traces (split into chunks of max_rows::SHIFT)
    pub shifts: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// MEMW memory/register read/write traces (split into chunks of max_rows::MEMW)
    pub memws: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// MEMW_A aligned memory/register read/write traces (split into chunks of max_rows::MEMW_A)
    pub memw_aligneds: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// LOAD memory load with extension traces (split into chunks of max_rows::LOAD)
    pub loads: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// DECODE instruction decoding table (preprocessed from ELF)
    pub decode: TraceTable<GoldilocksField, GoldilocksExtension>,

    /// MUL multiplication traces (wrapped in Vec for uniform architecture)
    pub muls: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// DVRM division/remainder traces (wrapped in Vec for uniform architecture)
    pub dvrms: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// PAGE tables for memory initialization/finalization (one per page)
    pub pages: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// Page configurations (for bus interactions)
    pub page_configs: Vec<PageConfig>,

    /// REGISTER table for register initialization/finalization
    pub register: TraceTable<GoldilocksField, GoldilocksExtension>,

    /// Committed public output bytes recovered during trace generation.
    pub public_output_bytes: Vec<u8>,

    /// BRANCH target calculation traces (wrapped in Vec for uniform architecture)
    pub branches: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// HALT single-row table for program termination
    pub halt: TraceTable<GoldilocksField, GoldilocksExtension>,

    /// Unified COPY tables: one streaming copy primitive for memcpy/memmove,
    /// memset and the commit syscall's bytes, selected by decoded functionality
    /// columns. Empty when the run neither commits nor copies; a block proof cuts
    /// the rows into tables of a fixed height (`block_whir::split_copy`).
    pub copies: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// KECCAK core table (one row per keccak permutation call). Empty when the
    /// run makes no keccak call.
    pub keccaks: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// KECCAK_RND round table (24 rows per keccak call). Empty alongside KECCAK.
    pub keccak_rnds: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// KECCAK_RC precomputed round constant table (32 rows)
    pub keccak_rc: TraceTable<GoldilocksField, GoldilocksExtension>,

    /// BLAKE3 6-round compression table (one row per compression call)
    pub blake3: TraceTable<GoldilocksField, GoldilocksExtension>,

    /// BLAKE3 compressions the workload actually performed.
    ///
    /// Not derivable from `blake3` above: that trace pads to a 4-row minimum,
    /// so an unused table and a table with four compressions are the same
    /// height. This is what decides whether the proof carries the table at all
    /// (`crate::TableCounts::blake3`).
    ///
    /// ⚠ The six accelerator tables beside it are `Vec`s and say the same thing
    /// with their length, so they need no companion count. BLAKE3 keeps one
    /// because its trace is still a single padded table rather than a vector.
    pub num_blake3_ops: usize,

    /// ECSM core table (one row per scalar-multiplication ecall). Empty when the
    /// run makes no ECSM call.
    pub ecsms: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// ECDAS double/add table (variable rows per ecall). Empty alongside ECSM.
    pub ecdases: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// HINT table (one row per non-constraining hint ecall). Empty when the run
    /// makes no hint ecall.
    pub hints: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// ECREC table (one row per ECDSA public-key recovery ecall). Empty when the
    /// run makes no ECREC call; its ECDAS rows are in `ecdases`.
    pub ecrecs: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// IS_WH table (one row per distinct `(Word, Half)` address pair sent through
    /// `IS_WHH`). Empty when no chip sends one.
    pub is_whs: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,

    /// MEMW_R register-only fast-path traces (split into chunks of max_rows::MEMW_R)
    pub memw_registers: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    /// Local-to-global boundary table for continuation epochs. Empty unless the
    /// continuation driver fills it with the boundary derived from
    /// `touched_memory_cells`.
    pub local_to_global: TraceTable<GoldilocksField, GoldilocksExtension>,
    /// Touched cells observed while replaying this epoch's logs, each as
    /// `(address, end_value, end_timestamp)`. Populated only for continuation
    /// epochs that use the L2G memory bookend.
    pub touched_memory_cells: local_to_global::EpochTouches,
    // Auxiliary ALU / memory / CPU32 dispatch chips (split into chunks of their max_rows)
    pub eqs: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    pub bytewises: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    pub stores: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    pub cpu32s: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    /// The fused memory format's MEM_LOAD and MEM_STORE tables (split into
    /// chunks of their max_rows); empty under the split format.
    pub mem_loads: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    pub mem_stores: Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    /// The word memory format's tables, one list a family in
    /// `block_whir::WORD_TABLES`' order (chunks of their max_rows); empty
    /// under any other format.
    pub word_tables: [Vec<TraceTable<GoldilocksField, GoldilocksExtension>>; 7],
    /// The call tables (`crate::call_tables`): each kind the run calls with
    /// its tables, the kinds in increasing order of id, each with at least
    /// one table; empty under any other format than the word memory format.
    pub call_tables: Vec<(
        crate::call_tables::CallTable,
        Vec<TraceTable<GoldilocksField, GoldilocksExtension>>,
    )>,
}

/// Intermediate state from Phase 2: all ops collected from CPU, ready for
/// Phases 3-5 (LT extension, bitwise, trace generation).
#[derive(Default)]
///
/// The lists a windowed build accumulates over the run (and those assembled
/// from segments) are [`BlockVec`]s: the blocks they were appended in, never
/// concatenated ([`blocks`]); a whole-run build's are one block each.
struct CollectedOps {
    cpu_ops: Vec<CpuOperation>,
    /// One a CPU op under the in-row register format; empty otherwise.
    cpu_side: Vec<super::cpu::CpuSide>,
    memw_ops: Vec<MemwOperation>,
    memw_aligned_ops: Vec<memw_aligned::AlignedRow>,
    /// Direct-fill MEMW_R rows (register fast path).
    memw_register_rows: Vec<RegRow>,
    load_ops: Vec<LoadOperation>,
    lt_ops: BlockVec<LtOperation>,
    shift_ops: BlockVec<ShiftOperation>,
    bitwise_ops: BlockVec<BitwiseOperation>,
    /// Delta-coded ([`CompactBranch`]).
    branch_ops: CompactBranch,
    mul_ops: BlockVec<(MulOperation, bool)>,
    dvrm_ops: BlockVec<(DvrmOperation, bool)>,
    keccak_ops: BlockVec<KeccakOperation>,
    blake3_ops: BlockVec<Blake3Operation>,
    blake3_absorb_ops: BlockVec<blake3::Blake3AbsorbOperation>,
    // Auxiliary ALU / memory / CPU32 dispatch chips (driven by the CPU ALU/MEMORY dispatch).
    /// Delta-coded ([`CompactEq`]).
    eq_ops: CompactEq,
    /// Delta-coded ([`CompactBytewise`]).
    bytewise_ops: CompactBytewise,
    store_ops: BlockVec<store::StoreOperation>,
    cpu32_ops: BlockVec<cpu32::Cpu32Operation>,
    // EC scalar-multiplication accelerator chips. ECDAS's rows held compact
    // (their carries in 16 bits), widened as each is read.
    ecsm_ops: BlockVec<ecsm::EcsmOperation>,
    ecdas_ops: BlockVec<ecdas::CompactEcdasOp>,
    // Unified COPY rows: memcpy/memmove, memset and the `write` byte loop.
    copy_ops: BlockVec<copy::CopyOperation>,
    // Non-constraining hint ecall.
    hint_ops: BlockVec<hint::HintOperation>,
    // ECDSA public-key recovery.
    ecrec_ops: BlockVec<ecrec::EcrecOperation>,
    /// The fused memory format's MEM_LOAD and MEM_STORE rows; empty under
    /// the split format.
    mem_load_rows: Vec<super::mem_load::MemLoadRow>,
    mem_store_rows: Vec<super::mem_store::MemStoreRow>,
    /// The word memory format's CPU word-table rows; empty under any other.
    word_rows: WordRows,
}

/// How many leading chunks of each streamed table a windowed build already
/// generated and handed out (`WindowedTraceBuilder`). Those chunks are the
/// same op slices a whole-run build would chunk; the final build leaves an
/// empty placeholder in their slots ([`Traces::insert_streamed`] puts them
/// back). All zero — every build but the windowed one — changes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamSkip {
    pub(crate) range_prefix: bool,
    pub(crate) trace_seed: super::trace_hash::Seed,
    pub cpu: usize,
    pub memw_register: usize,
    pub memw_aligned: usize,
    pub memw: usize,
    pub load: usize,
    pub lt: usize,
    pub shift: usize,
    pub store: usize,
    /// Rows per KECCAK_RND chunk, when the build cuts KECCAK_RND into chunks of
    /// that many rows (the split a block proof makes); zero builds it whole, as
    /// every build but the block's.
    pub keccak_rnd_rows: usize,
    /// KECCAK_RND chunks already handed out (with `keccak_rnd_rows`).
    pub keccak_rnd: usize,
    /// Each KECCAK_RND chunk handed out during the windows holds the keccak
    /// operations its rows come from (`keccak_rnd::KeccakRndRecords`), for the
    /// card to fill, instead of its columns
    /// ([`WindowedTraceBuilder::stream_keccak_rnd_records`]). The words are the
    /// same. `false` everywhere else.
    ///
    /// [`WindowedTraceBuilder::stream_keccak_rnd_records`]: windowed::WindowedTraceBuilder::stream_keccak_rnd_records
    pub keccak_rnd_records: bool,
    /// Rows per KECCAK, ECSM, ECDAS and COPY table when the build cuts them
    /// into the tables the block's split makes ([`cut_tables`], each packed as
    /// it is built with [`Self::pack`]); zero builds each whole, as every build
    /// but the block's.
    pub keccak_rows: usize,
    pub ecsm_rows: usize,
    pub ecdas_rows: usize,
    pub copy_rows: usize,
    /// Rows per bn254 step table when a test cuts them smaller than the
    /// producer's [`crate::call_tables::BN254_STEPS_CUT`]
    /// ([`Self::bn254_steps_cut`]); zero: that cut.
    pub bn254_steps_rows: usize,
    /// MEMW (general) and MEMW_A ops whose phase-3 LT ops a windowed build has
    /// already put into the windows' LT lists (block path only, which may chunk
    /// LT differently from the whole-run build): the table phase derives LT
    /// only from the ops past these. Zero everywhere else.
    pub memw_lt_done: usize,
    pub memw_aligned_lt_done: usize,
    /// Pack each table the build generates at the bytes its columns need as
    /// soon as it is generated (`TraceTable::pack_main_narrow`), so the build
    /// never holds its tables at eight bytes a cell; the words are the same.
    /// A whole KECCAK_RND, and KECCAK, ECSM, ECDAS and COPY when not cut at
    /// the build (`keccak_rows` and the rest zero), stay wide: the block cuts
    /// them after the build. `false` everywhere but the WHIR block's windowed
    /// finish.
    pub pack: bool,
    /// With [`Self::pack`]: each generator that can writes its table packed as
    /// it generates it, with no 64-bit copy (G-pack, [`super::gpack`]), instead
    /// of building it at 8 bytes a cell and packing it. The bytes are the same.
    pub gpack: bool,
    /// With [`Self::pack`] and KECCAK_RND cut at `keccak_rnd_rows`: each
    /// KECCAK_RND table the build makes holds the keccak operations its rows
    /// come from instead of its columns (`keccak_rnd::KeccakRndRecords`), and
    /// the card fills the columns from them. The words are the same. Such a
    /// table is never dropped, so phase B never builds KECCAK_RND again.
    pub card_fill: bool,
    /// A test's fault: with [`Self::card_fill`], each KECCAK_RND table's
    /// records start this many rows late, so every fill of them (the card's at
    /// both uploads, a host reader's) writes the same wrong table.
    #[cfg(test)]
    pub card_fill_fault: usize,
    /// The streamed tables' op lists hold only the ops past their streamed
    /// chunks (a windowed build that drops each chunk's ops as it hands the
    /// chunk out, [`WindowedTraceBuilder::drop_streamed_ops`]), and
    /// `memw_lt_done` / `memw_aligned_lt_done` count within those. `false`
    /// everywhere else: the lists are the whole run's.
    ///
    /// [`WindowedTraceBuilder::drop_streamed_ops`]: windowed::WindowedTraceBuilder::drop_streamed_ops
    pub tails: bool,
    /// Phase 3 concatenates LT's ops into one list before chunking them, as it
    /// did before keeping them as the segments they come from (the A arm of
    /// the segments, a test's arm). The tables are the same.
    pub concat_lt: bool,
    /// The LT tables the table phase builds make the rows of the timestamp
    /// comparisons phase 3 derives from MEMW and MEMW_A ops by merging equal
    /// neighbours instead of through a map ([`lt_chunk_rows`]); the CPU's,
    /// DVRM's and HINT's comparisons keep their map (the block's prove always
    /// sets it). The chunks are the same; their
    /// rows, and so LT's tables and BITWISE's multiplicities, are not, while
    /// every op's μ summed over LT's rows is. With [`Self::concat_lt`] the
    /// derived ops are in one list with the others and nothing merges.
    /// `false` (a builder's default): the map's rows.
    pub lt_merge: bool,
    /// A test's fault: with [`Self::lt_merge`], LT's tables are built from the
    /// merged rows but every count of their per-row lookups reads the map's
    /// rows, so BITWISE answers lookups no table sends.
    #[cfg(test)]
    pub lt_merge_count_fault: bool,
    /// A test's fault: the first bn254 call's result moved (one bit of its
    /// `x`) in the lists the finish builds from, so no table can make its
    /// rows and the finish must refuse it by name.
    #[cfg(test)]
    pub bn254_result_fault: bool,
    /// Phase 4 counts the deduplicating tables' per-row lookups (LT, BRANCH,
    /// BYTEWISE) on the whole pool, a chunk a task, counts only
    /// ([`count_row_lookups`]), instead of each chunk's list of lookups among
    /// its other collectors (the block's finish). The multiplicities and the
    /// tables are the same.
    pub p4_rows: bool,
    /// How that count counts each chunk's distinct ops ([`RowCount`]): one
    /// map a chunk (the block's), or by parts. The multiplicities are the
    /// same.
    pub p4_by: RowCount,
    /// Phase 4 counts LT's per-op lookups and KECCAK's straight into its
    /// histograms ([`count_bitwise_from_lt_ops`], [`count_bitwise_from_keccak`]),
    /// instead of building each slice's list of them first (the block's
    /// finish). The multiplicities are the same.
    pub p4_direct: bool,
    /// The streamed finish counts the BITWISE lookups (phase 4) in BITWISE's
    /// own table's job, beside the rest's builds, instead of before any of
    /// them (on the block with BITWISE's lookups from the tables). The tables
    /// are the same; a finish that builds every table at once counts first,
    /// as ever.
    pub p4_beside: bool,
    /// With [`Self::p4_beside`] and the slide, the rest is handed on in AIR
    /// order but BITWISE, which goes after every other table, so the tables
    /// that do not read the count reach the packer while it counts (a test's
    /// comparison arm). The tables are the same; the groups they are packed
    /// into, and so the proof's bytes, are not.
    pub bitwise_last: bool,
    /// With the slide and only the streamed chunks' tails kept
    /// ([`Self::tails`]), BITWISE's lookups from LT's, BRANCH's and BYTEWISE's
    /// tables are counted from each table's rows as it is built, instead of
    /// from their ops in phase 4, and BITWISE is built after them and handed
    /// on last, as [`Self::bitwise_last`] hands it (the block's default; a
    /// test's deviation rolls it back). Elsewhere it
    /// changes nothing. The tables are the same; their order is not.
    pub bitwise_from_tables: bool,
    /// With the slide, KECCAK_RND's tables are handed on before every other
    /// table, in their AIR order, and the rest after them as without it (the
    /// block's default; a test's deviation rolls it back),
    /// so the card can commit them while the tables they would wait behind
    /// are built. The tables are the same; the groups they are packed into,
    /// and so the proof's bytes, are not. In waves it changes nothing.
    pub keccak_rnd_first: bool,
    /// With the slide, the page tables are handed on right after
    /// KECCAK_RND's (before every other table without them), in their AIR
    /// order, so the group they fill is committed and argued early: in a
    /// block proved through its levels, the many-table group then reaches
    /// level 1 while phase B still runs, not last. The tables are the same;
    /// the groups, and so the proof's bytes, are not. In waves it changes
    /// nothing.
    pub pages_first: bool,
    /// With the slide, the tables of the families whose rows are known only
    /// once built (LT, MUL, DVRM, BRANCH, BYTEWISE: they pad their
    /// deduplicated rows) start building before the others, so their heights
    /// are told early ([`finish::RowsNote`]). Only when they start: the
    /// tables, their hand-on order and the groups are the same. In waves it
    /// changes nothing.
    pub late_first: bool,
    /// How the tables cut at `keccak_rnd_rows`, `keccak_rows`, `ecsm_rows`,
    /// `ecdas_rows` and `copy_rows` are padded ([`CutPadding`]): the table
    /// phase's counts, its
    /// tables and the tables built again from its lists all read it here. The
    /// default stops at the table that holds the last real row.
    pub cut_padding: CutPadding,
    /// Which byte checks KECCAK_RND sends ([`KeccakRndForm`], the block
    /// format's): BITWISE counts those and no others. The default is today's
    /// table.
    pub keccak_rnd_form: KeccakRndForm,
    /// Which relations ECDAS proves its steps with ([`ecdas::EcdasForm`], the
    /// block format's): the table's columns and the lookups BITWISE counts of
    /// it follow it. The default is today's table.
    pub ecdas_form: ecdas::EcdasForm,
    /// How MEMW_A proves its timestamp order ([`MemwAlignedOrder`], the block
    /// format's): what the walk routes by and lays each aligned row out in, so
    /// what BITWISE and LT count of it. The default is the per-table STARK's.
    pub memw_aligned_order: MemwAlignedOrder,
    /// How register accesses are checked ([`RegisterFormat`], the block
    /// format's): under [`RegisterFormat::InRow`] the walk makes no MEMW op for
    /// a CPU row's own register accesses (it writes the row's side record) and
    /// every other register access is a residual register row; the finish builds REGISTER a
    /// register a row. The default is today's.
    ///
    /// [`RegisterFormat`]: super::register::RegisterFormat
    /// [`RegisterFormat::InRow`]: super::register::RegisterFormat::InRow
    pub register_format: super::register::RegisterFormat,
    /// How the CPU's loads and stores are checked ([`MemoryFormat`], the
    /// block format's): under [`MemoryFormat::Fused`] the walk makes one
    /// MEM_LOAD or MEM_STORE row of each it would route to MEMW_A, and routes
    /// every store itself. The default is today's.
    ///
    /// [`MemoryFormat`]: super::fused_memory::MemoryFormat
    /// [`MemoryFormat::Fused`]: super::fused_memory::MemoryFormat::Fused
    pub memory_format: super::fused_memory::MemoryFormat,
    /// MEM_LOAD and MEM_STORE chunks already handed out (the fused memory
    /// format's).
    pub mem_load: usize,
    pub mem_store: usize,
    /// Under the word memory format, the six CPU word families and MEMW_W are
    /// cut into chunks as the walk fills them
    /// ([`windowed::WindowedTraceBuilder::stream_word_tables`]); `false` (the
    /// builder's default; the block prover streams them unless
    /// `LAMBDA_VM_WORD_STREAM=0`): the finish builds every one of their
    /// tables. The tables are the same.
    pub stream_words: bool,
    /// With [`Self::stream_words`], each word family's chunks already handed
    /// out ([`windowed::StreamTable::WORDS`]' order).
    pub words: [usize; 7],
    /// Under the word memory format, the page runs the finish cuts its pages
    /// at ([`super::page_w::page_tables`]; the block format's
    /// `page_run_log2`): 0, the default, one PAGE_W table a page.
    pub page_run_log2: u8,
    /// The serial host work the build hoists (`LAMBDA_VM_HOST_HOIST`, whose
    /// unset default the block prove reads as every part). The tables are
    /// the same; this struct's default hoists none.
    pub host_hoist: HostHoist,
    /// The finish's last jobs shortened (`LAMBDA_VM_FINISH_EARLY`,
    /// [`FinishEarly`]). The tables are the same.
    pub finish_early: FinishEarly,
}

impl StreamSkip {
    /// The rows a bn254 step table holds before the next is cut: the
    /// producer's [`crate::call_tables::BN254_STEPS_CUT`], or a test's
    /// [`Self::bn254_steps_rows`].
    pub(crate) fn bn254_steps_cut(&self) -> usize {
        if self.bn254_steps_rows == 0 {
            crate::call_tables::BN254_STEPS_CUT
        } else {
            self.bn254_steps_rows
        }
    }
}

/// How the tables a block cuts at a fixed number of rows (KECCAK_RND, KECCAK,
/// ECSM, ECDAS, COPY) are padded. A prover's choice: a block statement states each
/// family's count and every table's height, whatever they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CutPadding {
    /// The whole run's rows padded to a power of two, then cut: the tables the
    /// block's split makes of the whole padded table (`split_rows`). Past the
    /// table that holds the last real row they are padding rows alone.
    WholeRun,
    /// Cut, and stop at the table that holds the last real row, padded to the
    /// cut: [`Self::WholeRun`]'s tables without the ones of padding rows
    /// alone. A padding row of each of the four families has every bus
    /// multiplicity at zero, so a table of them adds nothing to the bus.
    #[default]
    LastTable,
}

impl CutPadding {
    /// How many tables `n` rows cut at `rows` rows a table make: none without
    /// rows; one when the whole padded table (`n.next_power_of_two().max(4)`
    /// rows) is no taller than `rows`; else that table's `total / rows` cuts
    /// ([`Self::WholeRun`]), or the `n.div_ceil(rows)` of them that hold a
    /// real row ([`Self::LastTable`]).
    pub(crate) fn tables(self, n: usize, rows: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let total = n.next_power_of_two().max(4);
        if total <= rows || rows == 0 {
            return 1;
        }
        match self {
            Self::WholeRun => total / rows,
            Self::LastTable => n.div_ceil(rows),
        }
    }
}

/// BITWISE lookups a windowed build counted while the run was still being
/// walked: the histogram of the first `bitwise_ops` in-walk lookups and of the
/// first `memw_register_rows` MEMW_R rows (the table phase's two dominant
/// sources). The table phase counts the rest of those two lists and every other
/// source as always; the histogram is a commutative monoid, so the
/// multiplicities are the same.
pub(crate) struct PreCounted {
    pub(crate) histogram: bitwise::BitwiseHistogram,
    pub(crate) bitwise_ops: usize,
    pub(crate) memw_register_rows: usize,
    /// The (timestamp, next pc) of the last ECALL among CPU ops that are no
    /// longer in the CPU list ([`StreamSkip::tails`]): the HALT search's answer
    /// when the list left holds none.
    pub(crate) last_ecall: Option<(u64, u64)>,
    /// The phase-3 LT ops of the MEMW (general) and MEMW_A ops that are no
    /// longer in their lists ([`StreamSkip::tails`] without the MEMW-derived LT
    /// ops streamed), in list order: phase 3 puts each before the LT ops of the
    /// list it derives from the ops left.
    pub(crate) memw_lt: CompactLt,
    pub(crate) memw_aligned_lt: CompactLt,
    /// How many of the CPU tail's first ops had DECODE's lookups counted
    /// where they were made (`WindowedTraceBuilder::count_where_made`), and of
    /// the MEMW_A and SHIFT (the walk's segment) tails' first rows their
    /// BITWISE lookups: the finish counts from there. Zero otherwise.
    pub(crate) cpu_decoded: usize,
    pub(crate) memw_aligned_rows: usize,
    pub(crate) shift_rows: usize,
    /// Where the walkers' deferred ECREC calls count their ECDAS rows'
    /// lookups (`LAMBDA_VM_FINISH_EARLY=ecdas-count`); the finish takes the
    /// counts when they are every row's ([`DeferredJoin::planes`]).
    pub(crate) ecdas_count: Option<std::sync::Arc<ecrec::EcdasCount>>,
}

impl PreCounted {
    /// The bytes it takes on the heap: the histogram and the derived LT ops.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.histogram.heap_bytes() + self.memw_lt.heap_bytes() + self.memw_aligned_lt.heap_bytes()
    }

    /// [`Self::heap_bytes`] part by part.
    pub(crate) fn heap_parts(&self) -> Vec<(String, usize)> {
        vec![
            ("counted histogram".to_string(), self.histogram.heap_bytes()),
            ("counted memw_lt".to_string(), self.memw_lt.heap_bytes()),
            (
                "counted memw_a_lt".to_string(),
                self.memw_aligned_lt.heap_bytes(),
            ),
        ]
    }

    /// Each part's largest single allocation, named as in [`Self::heap_parts`].
    pub(crate) fn largest_parts(&self) -> Vec<(String, usize)> {
        vec![
            ("counted histogram".to_string(), self.histogram.heap_bytes()),
            ("counted memw_lt".to_string(), self.memw_lt.largest_bytes()),
            (
                "counted memw_a_lt".to_string(),
                self.memw_aligned_lt.largest_bytes(),
            ),
        ]
    }
}

/// KECCAK_RND cut into tables of `rows` rows, the first `streamed` of them left
/// as placeholders: the tables `split_rows` makes of the whole table
/// ([`keccak_rnd::generate_keccak_rnd_trace`]), each built from the ops that
/// reach it, as many of them as `padding` counts ([`CutPadding::tables`]). A
/// table no taller than `rows` stays one table, as the split leaves it.
pub(crate) fn keccak_rnd_chunks(
    ops: &[KeccakRoundOperation],
    rows: usize,
    streamed: usize,
    padding: CutPadding,
    pack: bool,
    form: TraceForm,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    // The chunks written packed (G-pack, once the widths are known) are built
    // in one parallel pass: a chunk written packed holds no 64-bit table, so a
    // wave would bound nothing but the parallelism. At the median block one
    // pass against waves of `KECCAK_RND_PACK_WAVE` took the finish from 15.8
    // to 9.1 s.
    keccak_rnd_chunks_in_waves(ops, rows, streamed, padding, pack, form, usize::MAX)
}

/// [`keccak_rnd_chunks`], the chunks written packed built `packed_wave` at a
/// time (`usize::MAX`: all at once).
fn keccak_rnd_chunks_in_waves(
    ops: &[KeccakRoundOperation],
    rows: usize,
    streamed: usize,
    padding: CutPadding,
    pack: bool,
    form: TraceForm,
    packed_wave: usize,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    if ops.is_empty() {
        return Ok(Vec::new());
    }
    let total = (ops.len() * 24).next_power_of_two().max(4);
    if total <= rows {
        if streamed > 0 {
            return Err(Error::Prover(format!(
                "{streamed} KECCAK_RND chunks were streamed but the table is one of {total} rows"
            )));
        }
        return Ok(vec![packed_if(
            pack,
            keccak_rnd::generate_keccak_rnd_rows_as(ops, 0, total, form),
        )]);
    }
    let chunks = padding.tables(ops.len() * 24, rows);
    if streamed > chunks {
        return Err(Error::Prover(format!(
            "{streamed} KECCAK_RND chunks were streamed but the run has {chunks}"
        )));
    }
    let chunk = |c: usize| {
        if c < streamed {
            return streamed_placeholder();
        }
        let (first, end) = keccak_rnd_op_range(c, rows, ops.len());
        packed_if(
            pack,
            keccak_rnd::generate_keccak_rnd_rows_as(
                &ops[first..end],
                c * rows - first * 24,
                rows,
                form,
            ),
        )
    };
    // Packed, a few chunks at a time in parallel: each chunk's pack is serial,
    // and one task building them all one after another would be the finish's
    // last; at most `KECCAK_RND_PACK_WAVE` chunks are wide at once. Once the
    // chunks are written packed (the first wave left G-pack their widths) none
    // is wide, and `packed_wave` go at once.
    #[cfg(feature = "parallel")]
    if pack {
        let mut tables = Vec::with_capacity(chunks);
        while tables.len() < chunks {
            let wave = if keccak_rnd::rows_written_packed(form) {
                packed_wave
            } else {
                KECCAK_RND_PACK_WAVE
            };
            let first = tables.len();
            let end = first.saturating_add(wave.max(1)).min(chunks);
            tables.par_extend((first..end).into_par_iter().map(chunk));
        }
        return Ok(tables);
    }
    #[cfg(not(feature = "parallel"))]
    let _ = packed_wave;
    Ok((0..chunks).map(chunk).collect())
}

/// The padding rows KECCAK_RND's tables hold for `n` KECCAK ops (24 rows an op):
/// the whole table's when it is built whole (`rows == 0`) or fits one table of
/// `rows`, else the tables `padding` makes of `rows` rows each ([`keccak_rnd_chunks`])
/// less the real rows. Each sends KECCAK_RND's byte checks as `ARE_BYTES[0, 0]`
/// (`keccak_rnd::ARE_BYTES_PER_ROW`), so BITWISE counts them.
pub(crate) fn keccak_rnd_padding_rows(n: usize, rows: usize, padding: CutPadding) -> usize {
    if n == 0 {
        return 0;
    }
    let real = n * 24;
    let total = real.next_power_of_two().max(4);
    if rows == 0 || total <= rows {
        return total - real;
    }
    padding.tables(real, rows) * rows - real
}

/// KECCAK_RND chunks built and packed at once ([`keccak_rnd_chunks`]): each is
/// ≈ 0.8 GiB at eight bytes a cell (1,480 columns of 2^16 rows) before its pack.
const KECCAK_RND_PACK_WAVE: usize = 4;

/// A table of one row an op (KECCAK, ECSM, ECDAS), built as the tables of
/// `rows` rows the block's split makes of the whole padded table
/// (`split_rows`): one table when the whole is no taller than `rows`, else
/// `total / rows` cuts, cut k the ops of rows `[k·rows, (k+1)·rows)` and the
/// padding to `rows` rows (`generate(ops, rows, form)`, a family's
/// `generate_*_rows_as`), as many of them as `padding` counts
/// ([`CutPadding::tables`]). No ops, no table. Each cut is packed as it is
/// built when `pack`. The words are the split's; the whole table and its split
/// copy are never held. A cut is read from the list's blocks: borrowed when it
/// is a block (ECDAS's blocks are its cut), copied when it straddles two.
fn cut_tables<T: Clone + Sync>(
    ops: &BlockVec<T>,
    rows: usize,
    padding: CutPadding,
    pack: bool,
    form: TraceForm,
    written_packed: fn(TraceForm) -> bool,
    generate: impl Fn(&[T], usize, TraceForm) -> TraceTable<GoldilocksField, GoldilocksExtension>
    + Send
    + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    if ops.is_empty() {
        return Ok(Vec::new());
    }
    if !rows.is_power_of_two() {
        return Err(Error::Prover(format!(
            "tables cut at {rows} rows: a power of two is needed"
        )));
    }
    let n = ops.len();
    let total = n.next_power_of_two().max(4);
    if total <= rows {
        return Ok(vec![packed_if(pack, generate(&ops.whole(), total, form))]);
    }
    let cut = |k: usize| {
        let (first, end) = ((k * rows).min(n), ((k + 1) * rows).min(n));
        packed_if(pack, generate(&ops.range(first, end), rows, form))
    };
    let cuts = padding.tables(n, rows);
    // Written packed once the family's widths are known (`tables::gpack`):
    // until then a cut is built at 8 bytes a cell, so the first goes alone and
    // leaves its widths for the rest.
    #[cfg(feature = "parallel")]
    {
        let mut tables = Vec::with_capacity(cuts);
        while tables.len() < cuts {
            let first = tables.len();
            let end = if written_packed(form) {
                cuts
            } else {
                first + 1
            };
            tables.par_extend((first..end).into_par_iter().map(cut));
        }
        Ok(tables)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = written_packed;
        Ok((0..cuts).map(cut).collect())
    }
}

/// The ops whose rows reach KECCAK_RND chunk `chunk` of `rows` rows (24 rows an
/// op), clamped to the `len` ops there are.
pub(crate) fn keccak_rnd_op_range(chunk: usize, rows: usize, len: usize) -> (usize, usize) {
    let first = (chunk * rows / 24).min(len);
    let end = ((chunk + 1) * rows).div_ceil(24).min(len);
    (first, end)
}

/// The slot a streamed chunk leaves in the final build: no rows, no columns.
pub(crate) fn streamed_placeholder() -> TraceTable<GoldilocksField, GoldilocksExtension> {
    TraceTable::from_columns_main(Vec::new(), 1)
}

/// `generate`, each table it makes packed at the bytes its columns need as it
/// is made when `pack` ([`StreamSkip::pack`]); `generate` itself otherwise.
fn packed_by<T>(
    pack: bool,
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync {
    move |ops| packed_if(pack, generate(ops))
}

/// `table`, packed ([`TraceTable::pack_main_narrow`]) when `pack`.
fn packed_if(
    pack: bool,
    mut table: TraceTable<GoldilocksField, GoldilocksExtension>,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    if pack {
        table.pack_main_narrow();
    }
    table
}

/// [`chunk_and_generate`] / [`chunk_and_generate_optional`] (`optional`) with
/// the first `skip` chunks already handed out: those slots get placeholders
/// and are not generated again. `skip == 0` is the plain call. With `tails`,
/// `ops` holds only the ops past those chunks ([`StreamSkip::tails`]).
fn chunk_and_generate_skipping<T: Sync>(
    ops: &[T],
    max_rows: usize,
    skip: usize,
    tails: bool,
    optional: bool,
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    if skip == 0 {
        return if optional {
            chunk_and_generate_optional(ops, max_rows, generate)
        } else {
            chunk_and_generate(ops, max_rows, generate)
        };
    }
    let chunks: Vec<&[T]> = ops.chunks(max_rows).collect();
    let rest = if tails {
        chunks
    } else {
        if skip > chunks.len() {
            return Err(Error::Prover(format!(
                "{skip} chunks were streamed but the run has {} of this table",
                chunks.len()
            )));
        }
        chunks[skip..].to_vec()
    };
    let mut tables: Vec<_> = (0..skip).map(|_| streamed_placeholder()).collect();
    tables.extend(generate_chunks(rest, generate)?);
    Ok(tables)
}

/// Chunk raw ops and generate one trace table per chunk, padding an empty `ops`
/// to a single chunk so the table is always present in the proof.
///
/// For tables that may be omitted entirely, use [`chunk_and_generate_optional`].
fn chunk_and_generate<T: Sync>(
    ops: &[T],
    max_rows: usize,
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    let op_chunks: Vec<&[T]> = if ops.is_empty() {
        vec![&[][..]]
    } else {
        ops.chunks(max_rows).collect()
    };
    generate_chunks(op_chunks, generate)
}

/// Like [`chunk_and_generate`], but an empty `ops` yields no table at all: the
/// chip is left out of the proof instead of costing a padded sub-proof.
///
/// The empty case short-circuits rather than falling through to `ops.chunks`,
/// which panics on a zero chunk size even for an empty slice. `max_rows` comes
/// from a caller-supplied [`MaxRowsConfig`] whose fields are public.
///
/// Sound because a chip contributes to the run only through its LogUp bus, and a
/// chip with no rows contributes zero. A prover that omits a table whose ops did
/// execute leaves its counterparty's sends unmatched, and the bus-balance check
/// over the tables that *are* present rejects the proof. See
/// `TableCounts::validate`.
fn chunk_and_generate_optional<T: Sync>(
    ops: &[T],
    max_rows: usize,
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    let op_chunks: Vec<&[T]> = if ops.is_empty() {
        vec![]
    } else {
        ops.chunks(max_rows).collect()
    };
    generate_chunks(op_chunks, generate)
}

/// Generate a single trace table for `ops`, or none at all when `ops` is empty.
///
/// The accelerator chips are not chunked: one call means one table. What they do
/// share with the chunked chips is that an empty op list should cost nothing, so
/// this returns an empty `Vec` and the table drops out of the proof. Soundness
/// rests on the same LogUp argument as [`chunk_and_generate_optional`].
fn generate_optional<T: Sync>(
    ops: &[T],
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    let op_chunks: Vec<&[T]> = if ops.is_empty() { vec![] } else { vec![ops] };
    generate_chunks(op_chunks, generate)
}

/// Generate one trace table per already-chunked op slice.
fn generate_chunks<T: Sync>(
    op_chunks: Vec<&[T]>,
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    generate_chunks_with(
        op_chunks,
        |chunk: &&[T], generate: &dyn Fn(&[T]) -> TraceTable<_, _>| generate(chunk),
        generate,
    )
}

/// [`generate_chunks`] over chunks that `view` hands to the generator as op
/// slices, each made only when its generation starts (a chunk that straddles
/// two segments is copied, or expanded, then, and freed with its table).
fn generate_chunks_with<C: Send, T>(
    chunks: Vec<C>,
    view: impl Fn(
        &C,
        &dyn Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension>,
    ) -> TraceTable<GoldilocksField, GoldilocksExtension>
    + Sync,
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    let generate = |chunk: C| view(&chunk, &generate);
    #[cfg(feature = "parallel")]
    let tables = chunks.into_par_iter().map(generate).collect();
    #[cfg(not(feature = "parallel"))]
    let tables = chunks.into_iter().map(generate).collect();
    Ok(tables)
}

/// A list kept as the segments it is the concatenation of, never concatenated
/// (phase 3's LT ops: the kept tail, the MEMW and MEMW_A prefixes and what the
/// finish derives, each a list of its own).
struct Segmented<'a, T> {
    parts: Vec<Part<'a, T>>,
}

/// One segment of a [`Segmented`] list: ops in memory, or ops kept in a
/// compact form that expands any range of them ([`CompactLt`]).
enum Part<'a, T> {
    Ops(&'a [T]),
    Compact(&'a (dyn Expand<T> + Sync)),
}

impl<T> Clone for Part<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Part<'_, T> {}

impl<T> Part<'_, T> {
    fn len(&self) -> usize {
        match self {
            Part::Ops(ops) => ops.len(),
            Part::Compact(c) => c.len(),
        }
    }
}

/// Ops kept in a compact form: how many, and any range of them expanded.
trait Expand<T> {
    fn len(&self) -> usize;
    /// Ops `start..end`, appended to `out`.
    fn expand_into(&self, start: usize, end: usize, out: &mut Vec<T>);
}

impl<'a, T: Clone> Segmented<'a, T> {
    fn len(&self) -> usize {
        self.parts.iter().map(Part::len).sum()
    }

    /// Ops `start..end` of the concatenation, handed to `f` a slice at a time
    /// with no copy of the range: an in-memory segment's ops as they lie, a
    /// compact segment's expanded `block` ops at a time into one small buffer.
    /// Returns whether [`Self::range`] would have copied them (they span
    /// segments, or a compact one holds them).
    fn for_each_slice(
        &self,
        start: usize,
        end: usize,
        block: usize,
        f: &mut dyn FnMut(&[T]),
    ) -> bool {
        self.for_each_part_slice(start, end, block, &mut |_, ops| f(ops))
    }

    /// [`Self::for_each_slice`], each slice handed over with the index of the
    /// part it lies in.
    fn for_each_part_slice(
        &self,
        start: usize,
        end: usize,
        block: usize,
        f: &mut dyn FnMut(usize, &[T]),
    ) -> bool {
        let (mut at, mut pieces, mut compact) = (0usize, 0usize, false);
        let mut buf: Vec<T> = Vec::new();
        for (index, part) in self.parts.iter().enumerate() {
            let (lo, hi) = (at, at + part.len());
            at = hi;
            if lo >= end {
                break;
            }
            if hi <= start {
                continue;
            }
            let (a, b) = (start.max(lo) - lo, end.min(hi) - lo);
            pieces += 1;
            match part {
                Part::Ops(ops) => f(index, &ops[a..b]),
                Part::Compact(c) => {
                    compact = true;
                    let mut k = a;
                    while k < b {
                        let e = (k + block.max(1)).min(b);
                        buf.clear();
                        c.expand_into(k, e, &mut buf);
                        f(index, &buf);
                        k = e;
                    }
                }
            }
        }
        pieces > 1 || compact
    }

    /// Ops `start..end` of the concatenation: borrowed when one in-memory
    /// segment holds them, copied (or expanded) otherwise.
    fn range(&self, start: usize, end: usize) -> std::borrow::Cow<'a, [T]> {
        let mut at = 0usize;
        let mut pieces: Vec<(Part<'a, T>, usize, usize)> = Vec::new();
        for part in &self.parts {
            let (lo, hi) = (at, at + part.len());
            if hi > start && lo < end {
                pieces.push((*part, start.max(lo) - lo, end.min(hi) - lo));
            }
            at = hi;
            if at >= end {
                break;
            }
        }
        match pieces.as_slice() {
            [] => std::borrow::Cow::Borrowed(&[]),
            [(Part::Ops(ops), lo, hi)] => std::borrow::Cow::Borrowed(&ops[*lo..*hi]),
            _ => {
                let mut out = Vec::with_capacity(end.saturating_sub(start));
                for (part, lo, hi) in pieces {
                    match part {
                        Part::Ops(ops) => out.extend_from_slice(&ops[lo..hi]),
                        Part::Compact(c) => c.expand_into(lo, hi, &mut out),
                    }
                }
                std::borrow::Cow::Owned(out)
            }
        }
    }
}

/// LT ops with `signed` and `invert` false — the timestamp checks phase 3
/// derives from MEMW and MEMW_A ops — kept as a stream of zigzag LEB128
/// deltas, `rhs` from the previous op's and `lhs` from its own `rhs`: a few
/// bytes an op instead of 24. Every [`COMPACT_LT_BLOCK`] ops a sparse index
/// records where the stream stands, so any range expands on its own. The
/// ops expand exactly as pushed, in order. The stream is stored in blocks of
/// at most [`blocks::BLOCK_BYTES`] that are never reallocated once full
/// ([`blocks`]); an op's two varints never straddle two blocks.
#[derive(Default)]
pub(crate) struct CompactLt {
    bytes: Vec<Vec<u8>>,
    /// (block, byte offset in it, previous `rhs`) at op `k * COMPACT_LT_BLOCK`.
    index: Vec<(u32, u32, u64)>,
    len: usize,
    last_rhs: u64,
    /// The ops as they are, 24 bytes each, instead of the stream
    /// ([`WindowedTraceBuilder::raw_memw_lt`]).
    raw: Option<Vec<LtOperation>>,
    /// Bytes a block of the stream holds; 0 is [`blocks::BLOCK_BYTES`] (tests
    /// set a small one, to cross blocks).
    block_bytes: usize,
}

const COMPACT_LT_BLOCK: usize = 4096;

/// The most bytes one compact LT op takes: two varints of at most ten.
const COMPACT_LT_OP_BYTES: usize = 20;

impl CompactLt {
    /// A list whose stream is cut into blocks of `bytes` (at least an op's).
    #[cfg(test)]
    pub(crate) fn with_block_bytes(bytes: usize) -> Self {
        Self {
            block_bytes: bytes.max(COMPACT_LT_OP_BYTES),
            ..Self::default()
        }
    }

    /// Bytes a block of the stream holds.
    fn block_bytes(&self) -> usize {
        if self.block_bytes == 0 {
            blocks::BLOCK_BYTES
        } else {
            self.block_bytes
        }
    }

    /// An empty list that keeps its ops as this one does (as they are, or as
    /// the stream in blocks of the same bytes).
    pub(crate) fn empty_like(&self) -> Self {
        Self {
            raw: self.raw.as_ref().map(|_| Vec::new()),
            block_bytes: self.block_bytes,
            ..Self::default()
        }
    }

    /// Whether it holds no op.
    pub(crate) fn holds_none(&self) -> bool {
        self.raw.as_ref().map_or(self.len == 0, Vec::is_empty)
    }

    /// A list that keeps its ops as they are (the A arm of the compact form).
    pub(crate) fn raw() -> Self {
        Self {
            raw: Some(Vec::new()),
            ..Self::default()
        }
    }

    /// Append `ops` (each with `signed` and `invert` false).
    #[cfg(test)]
    pub(crate) fn extend(&mut self, ops: &[LtOperation]) {
        self.extend_pairs(ops.iter().map(|op| {
            debug_assert!(
                !op.signed && !op.invert,
                "a compact LT op is unsigned, not inverted"
            );
            (op.lhs, op.rhs)
        }));
    }

    /// Append the timestamp comparisons `(old timestamp, timestamp)`, each the
    /// LT op `old < timestamp` (unsigned, not inverted), in order: the one way
    /// a memory access's comparisons enter LT's memory lists, whose rows
    /// [`lt_chunk_rows`] makes for both the tables and the counts of their
    /// per-row lookups ([`StreamSkip::lt_merge`]).
    pub(crate) fn extend_pairs(&mut self, pairs: impl IntoIterator<Item = (u64, u64)>) {
        if let Some(raw) = &mut self.raw {
            raw.extend(
                pairs
                    .into_iter()
                    .map(|(old, ts)| LtOperation::new(old, ts, false)),
            );
            return;
        }
        fn put(out: &mut Vec<u8>, mut v: u64) {
            while v >= 0x80 {
                out.push(v as u8 | 0x80);
                v >>= 7;
            }
            out.push(v as u8);
        }
        let zigzag = |d: u64| (d << 1) ^ ((d as i64 >> 63) as u64);
        let block_bytes = self.block_bytes();
        for (old, ts) in pairs {
            // Room for the op in the last block: grown as a `Vec` grows up to a
            // block's bytes, else a new block, allocated whole.
            let room = self
                .bytes
                .last()
                .is_some_and(|last| last.len() + COMPACT_LT_OP_BYTES <= block_bytes);
            if !room {
                let capacity = if self.bytes.is_empty() {
                    4096.min(block_bytes)
                } else {
                    block_bytes
                };
                self.bytes.push(Vec::with_capacity(capacity));
            }
            let block = self.bytes.len() - 1;
            let Some(last) = self.bytes.last_mut() else {
                continue;
            };
            if last.capacity() - last.len() < COMPACT_LT_OP_BYTES {
                let want = (last.capacity() * 2)
                    .min(block_bytes)
                    .max(last.len() + COMPACT_LT_OP_BYTES);
                last.reserve_exact(want - last.len());
            }
            if self.len.is_multiple_of(COMPACT_LT_BLOCK) {
                self.index
                    .push((block as u32, last.len() as u32, self.last_rhs));
            }
            put(last, zigzag(ts.wrapping_sub(self.last_rhs)));
            put(last, zigzag(ts.wrapping_sub(old)));
            self.last_rhs = ts;
            self.len += 1;
        }
    }

    /// The bytes it takes on the heap (capacities).
    pub(crate) fn heap_bytes(&self) -> usize {
        self.raw.as_ref().map_or(0, vec_heap_bytes)
            + self.bytes.iter().map(Vec::capacity).sum::<usize>()
            + self.bytes.capacity() * std::mem::size_of::<Vec<u8>>()
            + self.index.capacity() * std::mem::size_of::<(u32, u32, u64)>()
    }

    /// The bytes its largest single allocation takes.
    pub(crate) fn largest_bytes(&self) -> usize {
        let blocks = self.bytes.iter().map(Vec::capacity).max().unwrap_or(0);
        let raw = self.raw.as_ref().map_or(0, vec_heap_bytes);
        let index = self.index.capacity() * std::mem::size_of::<(u32, u32, u64)>();
        blocks.max(raw).max(index)
    }
}

impl Expand<LtOperation> for CompactLt {
    fn len(&self) -> usize {
        self.raw.as_ref().map_or(self.len, Vec::len)
    }

    fn expand_into(&self, start: usize, end: usize, out: &mut Vec<LtOperation>) {
        if let Some(raw) = &self.raw {
            out.extend_from_slice(&raw[start.min(raw.len())..end.min(raw.len())]);
            return;
        }
        let end = end.min(self.len);
        if start >= end {
            return;
        }
        let get = |bytes: &[u8], at: &mut usize| {
            let (mut v, mut shift) = (0u64, 0u32);
            loop {
                let b = bytes[*at];
                *at += 1;
                v |= u64::from(b & 0x7f) << shift;
                if b < 0x80 {
                    return v;
                }
                shift += 7;
            }
        };
        let unzigzag = |z: u64| (z >> 1) ^ (z & 1).wrapping_neg();
        let first = start / COMPACT_LT_BLOCK;
        let (block, at, mut prev) = self.index[first];
        let (mut block, mut at) = (block as usize, at as usize);
        out.reserve(end - start);
        for k in first * COMPACT_LT_BLOCK..end {
            // An op lies in one block: the next op starts the next block once
            // this one ends.
            if at >= self.bytes[block].len() {
                block += 1;
                at = 0;
            }
            let bytes = &self.bytes[block];
            let rhs = prev.wrapping_add(unzigzag(get(bytes, &mut at)));
            let lhs = rhs.wrapping_sub(unzigzag(get(bytes, &mut at)));
            prev = rhs;
            if k >= start {
                out.push(LtOperation::new(lhs, rhs, false));
            }
        }
    }
}

/// [`chunk_and_generate_skipping`] over a [`Segmented`] list: the same chunks
/// (whole multiples of `max_rows` of the concatenation, the same placeholders
/// and padding rules), each made from the segments only as it is generated.
fn chunk_and_generate_segmented<T: Clone + Sync>(
    ops: &Segmented<'_, T>,
    max_rows: usize,
    skip: usize,
    tails: bool,
    optional: bool,
    generate: impl Fn(&[T]) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    chunk_and_generate_ranges(ops.len(), max_rows, skip, tails, optional, |start, end| {
        generate(&ops.range(start, end))
    })
}

/// [`chunk_and_generate_segmented`]'s chunks of a list of `len` ops, each
/// table made by `generate` from its range `start..end` of the list.
fn chunk_and_generate_ranges(
    len: usize,
    max_rows: usize,
    skip: usize,
    tails: bool,
    optional: bool,
    generate: impl Fn(usize, usize) -> TraceTable<GoldilocksField, GoldilocksExtension> + Send + Sync,
) -> Result<Vec<TraceTable<GoldilocksField, GoldilocksExtension>>, Error> {
    let max_rows = max_rows.max(1);
    let chunks: Vec<(usize, usize)> = (0..len.div_ceil(max_rows))
        .map(|k| (k * max_rows, ((k + 1) * max_rows).min(len)))
        .collect();
    let (placeholders, chunks) = if skip == 0 {
        // As `chunk_and_generate` / `chunk_and_generate_optional`: an empty
        // list is one empty chunk, or no table at all when the table is
        // optional.
        let chunks = if len == 0 && !optional {
            vec![(0, 0)]
        } else {
            chunks
        };
        (0, chunks)
    } else if tails {
        (skip, chunks)
    } else {
        if skip > chunks.len() {
            return Err(Error::Prover(format!(
                "{skip} chunks were streamed but the run has {} of this table",
                chunks.len()
            )));
        }
        (skip, chunks[skip..].to_vec())
    };
    let mut tables: Vec<_> = (0..placeholders).map(|_| streamed_placeholder()).collect();
    #[cfg(feature = "parallel")]
    let built: Vec<_> = chunks
        .into_par_iter()
        .map(|(start, end)| generate(start, end))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let built: Vec<_> = chunks
        .into_iter()
        .map(|(start, end)| generate(start, end))
        .collect();
    tables.extend(built);
    Ok(tables)
}

/// What [`collect_all_ops`] derives from the CPU ops, kept as the SEGMENTS its
/// lists are concatenations of: a filter over every CPU op, then what CPU32
/// dispatches, then what the DVRM ops imply (over the filter's DVRM ops, then
/// CPU32's). A run routed window by window appends each segment per window and
/// concatenates the segments at the end, which gives exactly the lists a
/// whole-run routing gives (the windowed builder).
#[derive(Debug, Default)]
struct RoutedSegments {
    branch_ops: Vec<BranchOperation>,
    mul_filter: Vec<(MulOperation, bool)>,
    dvrm_filter: Vec<(DvrmOperation, bool)>,
    eq_ops: Vec<eq::EqOperation>,
    bytewise_ops: Vec<bytewise::BytewiseOperation>,
    store_ops: Vec<store::StoreOperation>,
    shift_cpu32: Vec<ShiftOperation>,
    mul_cpu32: Vec<(MulOperation, bool)>,
    dvrm_cpu32: Vec<(DvrmOperation, bool)>,
    bitwise_cpu32: Vec<BitwiseOperation>,
    lt_dvrm_filter: Vec<LtOperation>,
    lt_dvrm_cpu32: Vec<LtOperation>,
    mul_dvrm_filter: Vec<(MulOperation, bool)>,
    mul_dvrm_cpu32: Vec<(MulOperation, bool)>,
}

/// [`RoutedSegments`] accumulated over a run, window by window: each segment
/// a [`BlockVec`] in blocks of its table's chunk (or [`blocks::BLOCK_BYTES`]),
/// never reallocated as it grows. The same segments, in the same order.
struct RoutedBlocks {
    /// Delta-coded ([`CompactBranch`]).
    branch_ops: CompactBranch,
    mul_filter: BlockVec<(MulOperation, bool)>,
    dvrm_filter: BlockVec<(DvrmOperation, bool)>,
    /// Delta-coded ([`CompactEq`]).
    eq_ops: CompactEq,
    /// Delta-coded ([`CompactBytewise`]).
    bytewise_ops: CompactBytewise,
    store_ops: BlockVec<store::StoreOperation>,
    shift_cpu32: BlockVec<ShiftOperation>,
    mul_cpu32: BlockVec<(MulOperation, bool)>,
    dvrm_cpu32: BlockVec<(DvrmOperation, bool)>,
    bitwise_cpu32: BlockVec<BitwiseOperation>,
    lt_dvrm_filter: BlockVec<LtOperation>,
    lt_dvrm_cpu32: BlockVec<LtOperation>,
    mul_dvrm_filter: BlockVec<(MulOperation, bool)>,
    mul_dvrm_cpu32: BlockVec<(MulOperation, bool)>,
}

impl RoutedBlocks {
    /// Empty segments, each in blocks of its table's chunk at `m`.
    fn new(m: &super::MaxRowsConfig) -> Self {
        fn list<T>(chunk: usize) -> BlockVec<T> {
            BlockVec::new(block_len::<T>(chunk))
        }
        Self {
            branch_ops: CompactBranch::default(),
            mul_filter: list(m.mul),
            dvrm_filter: list(m.dvrm),
            eq_ops: CompactEq::default(),
            bytewise_ops: CompactBytewise::default(),
            store_ops: list(m.store),
            shift_cpu32: list(m.shift),
            mul_cpu32: list(m.mul),
            dvrm_cpu32: list(m.dvrm),
            bitwise_cpu32: list(usize::MAX),
            lt_dvrm_filter: list(m.lt),
            lt_dvrm_cpu32: list(m.lt),
            mul_dvrm_filter: list(m.mul),
            mul_dvrm_cpu32: list(m.mul),
        }
    }

    /// Appends a later window's segments, segment by segment.
    fn append(&mut self, other: RoutedSegments) {
        self.branch_ops.extend(&other.branch_ops);
        self.mul_filter.extend(other.mul_filter);
        self.dvrm_filter.extend(other.dvrm_filter);
        self.eq_ops.extend(&other.eq_ops);
        self.bytewise_ops.extend(&other.bytewise_ops);
        self.store_ops.extend(other.store_ops);
        self.shift_cpu32.extend(other.shift_cpu32);
        self.mul_cpu32.extend(other.mul_cpu32);
        self.dvrm_cpu32.extend(other.dvrm_cpu32);
        self.bitwise_cpu32.extend(other.bitwise_cpu32);
        self.lt_dvrm_filter.extend(other.lt_dvrm_filter);
        self.lt_dvrm_cpu32.extend(other.lt_dvrm_cpu32);
        self.mul_dvrm_filter.extend(other.mul_dvrm_filter);
        self.mul_dvrm_cpu32.extend(other.mul_dvrm_cpu32);
    }

    /// Each segment's (name, heap bytes, largest single allocation).
    fn sizes(&self) -> [(&'static str, usize, usize); 14] {
        fn of<T>(name: &'static str, list: &BlockVec<T>) -> (&'static str, usize, usize) {
            (name, list.heap_bytes(), list.largest_bytes())
        }
        [
            (
                "branch",
                self.branch_ops.heap_bytes(),
                self.branch_ops.largest_bytes(),
            ),
            of("mul_filter", &self.mul_filter),
            of("dvrm_filter", &self.dvrm_filter),
            ("eq", self.eq_ops.heap_bytes(), self.eq_ops.largest_bytes()),
            (
                "bytewise",
                self.bytewise_ops.heap_bytes(),
                self.bytewise_ops.largest_bytes(),
            ),
            of("store", &self.store_ops),
            of("shift_cpu32", &self.shift_cpu32),
            of("mul_cpu32", &self.mul_cpu32),
            of("dvrm_cpu32", &self.dvrm_cpu32),
            of("bitwise_cpu32", &self.bitwise_cpu32),
            of("lt_dvrm_filter", &self.lt_dvrm_filter),
            of("lt_dvrm_cpu32", &self.lt_dvrm_cpu32),
            of("mul_dvrm_filter", &self.mul_dvrm_filter),
            of("mul_dvrm_cpu32", &self.mul_dvrm_cpu32),
        ]
    }

    /// The bytes its segments take on the heap.
    fn heap_bytes(&self) -> usize {
        self.sizes().iter().map(|&(_, bytes, _)| bytes).sum()
    }

    /// [`Self::heap_bytes`] segment by segment, each named `segments {name}`.
    fn heap_parts(&self) -> Vec<(String, usize)> {
        self.sizes()
            .iter()
            .map(|&(name, bytes, _)| (format!("segments {name}"), bytes))
            .collect()
    }

    /// Each segment's largest single allocation, named `segments {name}`.
    fn largest_parts(&self) -> Vec<(String, usize)> {
        self.sizes()
            .iter()
            .map(|&(name, _, largest)| (format!("segments {name}"), largest))
            .collect()
    }
}

/// The routing of [`collect_all_ops`], segment by segment ([`RoutedSegments`]),
/// each CPU op read with `decode`.
fn route_ops(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    cpu32_ops: &[cpu32::Cpu32Operation],
    stores: bool,
) -> RoutedSegments {
    let ops = || cpu_ops.iter().map(|op| decode.op(op));
    // Collect BRANCH operations from CPU ops where branch_cond = true
    let branch_ops: Vec<BranchOperation> = ops()
        .filter(|op| op.branch_cond())
        .map(route_branch)
        .collect();

    // Collect MUL operations from non-word MUL instructions. lhs_signed = `signed`
    // (alu_flags bit 5); rhs_signed = `signed2` (bit 6); wants_hi = `muldiv` (bit 7).
    let mul_filter: Vec<(MulOperation, bool)> = ops()
        .filter(|op| !op.decode.fields.word_instr && op.decode.fields.is_mul())
        .map(route_mul)
        .collect();

    // Collect DVRM operations from non-word DIV/REM instructions.
    let dvrm_filter: Vec<(DvrmOperation, bool)> = ops()
        .filter(|op| !op.decode.fields.word_instr && op.decode.fields.is_divrem())
        .map(route_dvrm)
        .collect();

    // Collect the ALU/MEMORY chip ops (non-word rows).
    // EQ: BEQ/BNE (invert = alu_flags bit 6). BYTEWISE: AND/OR/XOR (op = alu_op).
    let eq_ops: Vec<eq::EqOperation> = ops()
        .filter(|op| !op.decode.fields.word_instr && op.decode.fields.is_eq())
        .map(route_eq)
        .collect();
    let bytewise_ops: Vec<bytewise::BytewiseOperation> = ops()
        .filter(|op| {
            let f = &op.decode.fields;
            !f.word_instr && (f.is_and() || f.is_or() || f.is_xor())
        })
        .map(route_bytewise)
        .collect();
    // STORE: receives MEMORY(memory_op=1) from the CPU and sends the MEMW write
    // at timestamp+1 (mirrors `collect_store_op_from_cpu`, which records the MEMW
    // table row).
    // Under the fused memory format the walk routes the stores (`stores`
    // false): the segment is its list.
    let store_ops: Vec<store::StoreOperation> = ops()
        .filter(|op| stores && op.decode.fields.is_store())
        .map(route_store)
        .collect();

    route_from_cpu_segments::<true>(
        branch_ops,
        mul_filter,
        dvrm_filter,
        eq_ops,
        bytewise_ops,
        store_ops,
        cpu32_ops,
    )
}

/// [`route_ops`] in one pass over the CPU ops instead of one per segment: each
/// op goes to every segment whose filter it passes, in CPU order, which is each
/// filter's order — the same segments.
fn route_ops_one_pass(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    cpu32_ops: &[cpu32::Cpu32Operation],
    stores: bool,
) -> RoutedSegments {
    let mut router = CpuRouter::default().routing_stores(stores);
    for op in cpu_ops {
        router.push(decode.op(op));
    }
    router.finish::<true>(cpu32_ops)
}

/// [`route_ops_one_pass`] op by op: each CPU op pushed goes to every segment
/// whose filter it passes, in the order pushed; [`Self::finish`] then routes
/// the CPU32 ops and what the DVRM ops imply. Pushed a window's CPU ops in
/// order, in any batches, it gives the segments `route_ops_one_pass` gives
/// over them.
#[derive(Default)]
struct CpuRouter {
    branch_ops: Vec<BranchOperation>,
    mul_filter: Vec<(MulOperation, bool)>,
    dvrm_filter: Vec<(DvrmOperation, bool)>,
    eq_ops: Vec<eq::EqOperation>,
    bytewise_ops: Vec<bytewise::BytewiseOperation>,
    store_ops: Vec<store::StoreOperation>,
    /// Under the fused memory format the walk routes the stores: this router
    /// routes none.
    skip_stores: bool,
}

impl CpuRouter {
    /// This router routing the stores (`stores`, today's) or leaving them to
    /// the walk (the fused memory format).
    fn routing_stores(mut self, stores: bool) -> Self {
        self.skip_stores = !stores;
        self
    }

    /// A router whose six segments (BRANCH, MUL, DVRM, EQ, BYTEWISE, STORE)
    /// start with room for `capacities` ops each.
    fn with_capacities(capacities: [usize; 6]) -> Self {
        let [branch, mul, dvrm, eq, bytewise, store] = capacities;
        Self {
            branch_ops: Vec::with_capacity(branch),
            mul_filter: Vec::with_capacity(mul),
            dvrm_filter: Vec::with_capacity(dvrm),
            eq_ops: Vec::with_capacity(eq),
            bytewise_ops: Vec::with_capacity(bytewise),
            store_ops: Vec::with_capacity(store),
            skip_stores: false,
        }
    }

    /// Routes one CPU op into the segments its filters pick.
    #[inline]
    fn push(&mut self, op: CpuOp<'_>) {
        let f = &op.decode.fields;
        if op.branch_cond() {
            self.branch_ops.push(route_branch(op));
        }
        if !f.word_instr {
            if f.is_mul() {
                self.mul_filter.push(route_mul(op));
            }
            if f.is_divrem() {
                self.dvrm_filter.push(route_dvrm(op));
            }
            if f.is_eq() {
                self.eq_ops.push(route_eq(op));
            }
            if f.is_and() || f.is_or() || f.is_xor() {
                self.bytewise_ops.push(route_bytewise(op));
            }
        }
        if f.is_store() && !self.skip_stores {
            self.store_ops.push(route_store(op));
        }
    }

    /// The segments, with the CPU32 ops' dispatch and the DVRM-implied ops.
    fn finish<const LOOKUPS: bool>(self, cpu32_ops: &[cpu32::Cpu32Operation]) -> RoutedSegments {
        route_from_cpu_segments::<LOOKUPS>(
            self.branch_ops,
            self.mul_filter,
            self.dvrm_filter,
            self.eq_ops,
            self.bytewise_ops,
            self.store_ops,
            cpu32_ops,
        )
    }
}

/// [`route_ops_one_pass`] appended to the run's `segments` in place (no
/// window's segments to copy in), with each CPU op's BITWISE lookups counted
/// into `histogram` in the same pass ([`CpuOp::count_bitwise_into`]): the same
/// segments `segments.append(route_ops_one_pass(..))` gives, and the same
/// counts. CPU32's dispatch goes through lists of the window's own (few ops),
/// and the DVRM-implied LT and MUL ops are derived from the window's part of
/// each DVRM segment.
fn route_ops_into(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    cpu32_ops: &[cpu32::Cpu32Operation],
    segments: &mut RoutedBlocks,
    histogram: &mut bitwise::BitwiseHistogram,
    stores: bool,
) {
    let dvrm_before = segments.dvrm_filter.len();
    route_cpu_ops_into(cpu_ops, decode, segments, histogram, stores);
    route_window_tail_into(cpu32_ops, segments, dvrm_before);
}

/// [`route_ops_into`]'s pass over the CPU ops alone, appending to the run's
/// segments: called on a window's CPU ops in order, in any batches, then
/// [`route_window_tail_into`] once, it routes as `route_ops_into` routes the
/// window.
fn route_cpu_ops_into(
    cpu_ops: &[CpuOperation],
    decode: &DecodeTable,
    segments: &mut RoutedBlocks,
    histogram: &mut bitwise::BitwiseHistogram,
    stores: bool,
) {
    for op in cpu_ops {
        let op = decode.op(op);
        op.count_bitwise_into(histogram);
        let f = &op.decode.fields;
        if op.branch_cond() {
            segments
                .branch_ops
                .extend(std::slice::from_ref(&route_branch(op)));
        }
        if !f.word_instr {
            if f.is_mul() {
                segments.mul_filter.push(route_mul(op));
            }
            if f.is_divrem() {
                segments.dvrm_filter.push(route_dvrm(op));
            }
            if f.is_eq() {
                segments.eq_ops.extend(std::slice::from_ref(&route_eq(op)));
            }
            if f.is_and() || f.is_or() || f.is_xor() {
                segments
                    .bytewise_ops
                    .extend(std::slice::from_ref(&route_bytewise(op)));
            }
        }
        if stores && f.is_store() {
            segments.store_ops.push(route_store(op));
        }
    }
}

/// The rest of [`route_ops_into`] once a window's CPU ops are routed: its
/// CPU32 ops' dispatch and what its DVRM ops imply (`dvrm_before`: the DVRM
/// segment's length before the window).
fn route_window_tail_into(
    cpu32_ops: &[cpu32::Cpu32Operation],
    segments: &mut RoutedBlocks,
    dvrm_before: usize,
) {
    // As `route_from_cpu_segments`, over this window's part of each list.
    let (mut shift_cpu32, mut mul_cpu32, mut dvrm_cpu32) = (Vec::new(), Vec::new(), Vec::new());
    for c in cpu32_ops {
        cpu32_chip_op(c, &mut shift_cpu32, &mut mul_cpu32, &mut dvrm_cpu32);
        segments.bitwise_cpu32.extend(collect_cpu32_bitwise(c));
    }
    let dvrm_lt = |dvrm: &[(DvrmOperation, bool)], out: &mut BlockVec<LtOperation>| {
        out.extend(
            dvrm.iter()
                .map(|(op, _wants_remainder)| LtOperation::new(op.abs_r(), op.abs_d(), false)),
        )
    };
    let dvrm_mul = |dvrm: &[(DvrmOperation, bool)], out: &mut BlockVec<(MulOperation, bool)>| {
        for (op, _wants_remainder) in dvrm {
            let mul_op = MulOperation::new(op.d, op.signed, op.compute_quotient(), op.sign_q());
            out.push((mul_op.clone(), false)); // C13: lo (muldiv_selector=0)
            out.push((mul_op, true)); // C14: hi (muldiv_selector=1)
        }
    };
    let dvrm_filter = segments
        .dvrm_filter
        .range(dvrm_before, segments.dvrm_filter.len());
    dvrm_lt(&dvrm_filter, &mut segments.lt_dvrm_filter);
    dvrm_lt(&dvrm_cpu32, &mut segments.lt_dvrm_cpu32);
    dvrm_mul(&dvrm_filter, &mut segments.mul_dvrm_filter);
    dvrm_mul(&dvrm_cpu32, &mut segments.mul_dvrm_cpu32);
    drop(dvrm_filter);
    segments.shift_cpu32.extend(shift_cpu32);
    segments.mul_cpu32.extend(mul_cpu32);
    segments.dvrm_cpu32.extend(dvrm_cpu32);
}

// [`route_ops`]'s op for each segment it filters out of the CPU ops.
fn route_branch(op: CpuOp<'_>) -> BranchOperation {
    BranchOperation::new(
        op.decode.pc,
        op.decode.imm, // offset as full 64-bit DWordWL (already sign-extended)
        op.rv1,        // register value must match the CPU's BRANCH bus signature
        op.decode.fields.jalr(),
    )
}
fn route_mul(op: CpuOp<'_>) -> (MulOperation, bool) {
    let f = op.decode.fields;
    (
        MulOperation::new(op.rv1, f.alu_signed(), op.arg2(), f.alu_signed2_or_invert()),
        f.alu_muldiv(),
    )
}
fn route_dvrm(op: CpuOp<'_>) -> (DvrmOperation, bool) {
    let f = op.decode.fields;
    (
        DvrmOperation::new(op.rv1, op.arg2(), f.alu_signed()),
        f.alu_muldiv(),
    )
}
fn route_eq(op: CpuOp<'_>) -> eq::EqOperation {
    eq::EqOperation::new(op.rv1, op.arg2(), op.decode.fields.alu_signed2_or_invert())
}
fn route_bytewise(op: CpuOp<'_>) -> bytewise::BytewiseOperation {
    bytewise::BytewiseOperation::new(op.rv1, op.arg2(), op.decode.fields.alu_op())
}
fn route_store(op: CpuOp<'_>) -> store::StoreOperation {
    // The MEMORY bus and the STORE chip's MEMW write share the base
    // timestamp (spec store.toml uses one `timestamp` for both).
    store::StoreOperation::new(
        op.res,
        op.timestamp,
        op.rv2,
        op.decode.fields.mem_bytes() as u8,
    )
}

/// The rest of [`route_ops`] once the CPU ops' segments are filtered: CPU32's
/// dispatch and what the DVRM ops imply.
fn route_from_cpu_segments<const LOOKUPS: bool>(
    branch_ops: Vec<BranchOperation>,
    mul_filter: Vec<(MulOperation, bool)>,
    dvrm_filter: Vec<(DvrmOperation, bool)>,
    eq_ops: Vec<eq::EqOperation>,
    bytewise_ops: Vec<bytewise::BytewiseOperation>,
    store_ops: Vec<store::StoreOperation>,
    cpu32_ops: &[cpu32::Cpu32Operation],
) -> RoutedSegments {
    // CPU32 (word `*W`) dispatch: each CPU32 row that uses the full ALU sends to
    // the SHIFT/MUL/DVRM chips (ADDW/SUBW are the CPU32 ADD/SUB fast-path). These
    // word DVRM ops are added before the DVRM→LT/MUL loops so they get their own
    // internal consistency lookups. CPU32 also sends its own BITWISE range checks.
    let mut shift_cpu32 = Vec::new();
    let mut mul_cpu32 = Vec::new();
    let mut dvrm_cpu32 = Vec::new();
    let mut bitwise_cpu32 = Vec::new();
    for c in cpu32_ops {
        cpu32_chip_op(c, &mut shift_cpu32, &mut mul_cpu32, &mut dvrm_cpu32);
        if LOOKUPS {
            bitwise_cpu32.extend(collect_cpu32_bitwise(c));
        }
    }

    // Collect LT operations from DVRM: |r| < |d| (unsigned comparison)
    let lt_of = |dvrm: &[(DvrmOperation, bool)]| -> Vec<LtOperation> {
        dvrm.iter()
            .map(|(op, _wants_remainder)| LtOperation::new(op.abs_r(), op.abs_d(), false))
            .collect()
    };
    let lt_dvrm_filter = lt_of(&dvrm_filter);
    let lt_dvrm_cpu32 = lt_of(&dvrm_cpu32);

    // Collect MUL operations from DVRM: d * q = n_sub_r (C13 lo, C14 hi)
    let mul_of = |dvrm: &[(DvrmOperation, bool)]| -> Vec<(MulOperation, bool)> {
        let mut out = Vec::with_capacity(2 * dvrm.len());
        for (op, _wants_remainder) in dvrm {
            let d = op.d;
            let d_signed = op.signed;
            let q = op.compute_quotient();
            let q_signed = op.sign_q();
            let mul_op = MulOperation::new(d, d_signed, q, q_signed);
            out.push((mul_op.clone(), false)); // C13: lo (muldiv_selector=0)
            out.push((mul_op, true)); // C14: hi (muldiv_selector=1)
        }
        out
    };
    let mul_dvrm_filter = mul_of(&dvrm_filter);
    let mul_dvrm_cpu32 = mul_of(&dvrm_cpu32);

    RoutedSegments {
        branch_ops,
        mul_filter,
        dvrm_filter,
        eq_ops,
        bytewise_ops,
        store_ops,
        shift_cpu32,
        mul_cpu32,
        dvrm_cpu32,
        bitwise_cpu32,
        lt_dvrm_filter,
        lt_dvrm_cpu32,
        mul_dvrm_filter,
        mul_dvrm_cpu32,
    }
}

/// Phase 2: Collect and route all operations from CPU ops.
///
/// Takes the raw output of `collect_ops_from_cpu` plus `register_state`
/// (for HALT finalization), and returns fully-routed ops ready for Phase 3+.
#[allow(clippy::too_many_arguments)]
fn collect_all_ops(
    cpu_ops: Vec<CpuOperation>,
    decode: &DecodeTable,
    mut memw: MemwBuckets,
    load_ops: Vec<LoadOperation>,
    lt_ops: Vec<LtOperation>,
    shift_ops: Vec<ShiftOperation>,
    bitwise_ops: Vec<BitwiseOperation>,
    keccak_ops: Vec<KeccakOperation>,
    blake3_ops: Vec<Blake3Operation>,
    blake3_absorb_ops: Vec<blake3::Blake3AbsorbOperation>,
    cpu32_ops: Vec<cpu32::Cpu32Operation>,
    ecsm_ops: Vec<ecsm::EcsmOperation>,
    ecdas_ops: Vec<ecdas::EcdasOperation>,
    copy_ops: Vec<copy::CopyOperation>,
    hint_ops: Vec<hint::HintOperation>,
    ecrec_ops: Vec<ecrec::EcrecOperation>,
    register_state: &mut RegisterState,
    is_final: bool,
) -> Result<CollectedOps, Error> {
    // HALT finalization: 33 register MEMW operations at timestamp 2^32-1.
    // Must come before Phase 3 (LT from MEMW) so HALT ops get timestamp checks.
    // Only the final epoch terminates; intermediate epochs keep their boundary
    // register state (no zeroizing) so it can seed the next epoch.
    if is_final {
        // Route halt ops through the same classifier; they append to the end of their
        // buckets.
        memw.extend_ops(collect_halt_ops(register_state));
        memw.refusal()?;
    }

    // The walk (`collect_ops_from_cpu`) already routed every MemwOperation into its bucket at
    // creation via `MemwBuckets`, so there is no separate routing pass here: the ops are not
    // moved a second time. Order within each bucket is the walk's insertion order, which the
    // multiplicity counts depend on being deterministic.
    let MemwBuckets {
        register_rows: memw_register_rows,
        aligned: memw_aligned_ops,
        general: memw_ops,
        words: _,
        order: _,
        registers: _,
        memory: _,
        refused: _,
    } = memw;

    let RoutedSegments {
        branch_ops,
        mul_filter,
        dvrm_filter,
        eq_ops,
        bytewise_ops,
        store_ops,
        shift_cpu32,
        mul_cpu32,
        dvrm_cpu32,
        bitwise_cpu32,
        lt_dvrm_filter,
        lt_dvrm_cpu32,
        mul_dvrm_filter,
        mul_dvrm_cpu32,
    } = route_ops(&cpu_ops, decode, &cpu32_ops, true);
    // The lists are the segments in the order the routing always produced them:
    // each CPU-op filter, then what CPU32 dispatches, then what DVRM implies,
    // each segment a block of its own (no copies).
    let shift_ops = BlockVec::from_vec(shift_ops).chain(BlockVec::from_vec(shift_cpu32));
    let bitwise_ops = BlockVec::from_vec(bitwise_ops).chain(BlockVec::from_vec(bitwise_cpu32));
    let mul_ops = BlockVec::from_vec(mul_filter)
        .chain(BlockVec::from_vec(mul_cpu32))
        .chain(BlockVec::from_vec(mul_dvrm_filter))
        .chain(BlockVec::from_vec(mul_dvrm_cpu32));
    let dvrm_ops = BlockVec::from_vec(dvrm_filter).chain(BlockVec::from_vec(dvrm_cpu32));
    let lt_ops = BlockVec::from_vec(lt_ops)
        .chain(BlockVec::from_vec(lt_dvrm_filter))
        .chain(BlockVec::from_vec(lt_dvrm_cpu32));

    Ok(CollectedOps {
        cpu_ops,
        cpu_side: Vec::new(),
        memw_ops,
        memw_aligned_ops,
        memw_register_rows,
        load_ops,
        lt_ops,
        shift_ops,
        bitwise_ops,
        branch_ops: CompactBranch::from_ops(&branch_ops),
        mul_ops,
        dvrm_ops,
        keccak_ops: BlockVec::from_vec(keccak_ops),
        blake3_ops: BlockVec::from_vec(blake3_ops),
        blake3_absorb_ops: BlockVec::from_vec(blake3_absorb_ops),
        eq_ops: CompactEq::from_ops(&eq_ops),
        bytewise_ops: CompactBytewise::from_ops(&bytewise_ops),
        store_ops: BlockVec::from_vec(store_ops),
        cpu32_ops: BlockVec::from_vec(cpu32_ops),
        ecsm_ops: BlockVec::from_vec(ecsm_ops),
        ecdas_ops: BlockVec::from_vec(
            ecdas_ops
                .iter()
                .map(ecdas::CompactEcdasOp::from_op)
                .collect(),
        ),
        copy_ops: BlockVec::from_vec(copy_ops),
        hint_ops: BlockVec::from_vec(hint_ops),
        ecrec_ops: BlockVec::from_vec(ecrec_ops),
        mem_load_rows: Vec::new(),
        mem_store_rows: Vec::new(),
        word_rows: WordRows::default(),
    })
}

/// When each phase of a trace build ended, and when each table type's phase-5
/// generator finished — seconds since [`build_stamps::start`]. Off (one atomic
/// load a mark) unless the block prover turns it on for its readout; the
/// epoch pipeline never does.
/// The last pool count's `BLOCK P4 ROWS` line ([`RowCounts::line`]), for the
/// block's log to print once the finish is done.
static ROW_SCAN_LINE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Adds `secs` to `name`'s seconds in `by` (the order is first seen).
#[cfg(feature = "parallel")]
fn add_source_seconds(by: &mut Vec<(&'static str, f64)>, name: &'static str, secs: f64) {
    match by.iter_mut().find(|(n, _)| *n == name) {
        Some((_, total)) => *total += secs,
        None => by.push((name, secs)),
    }
}

/// Starts a `BLOCK P4 ROWS` line with `line`, for the walls to be added to.
#[cfg(feature = "parallel")]
fn start_row_scan_line(line: String) {
    if let Ok(mut slot) = ROW_SCAN_LINE.lock() {
        *slot = Some(line);
    }
}

/// Adds `more` to the last pool count's `BLOCK P4 ROWS` line, if there is one.
#[cfg(feature = "parallel")]
fn add_to_row_scan_line(more: &str) {
    if let Ok(mut line) = ROW_SCAN_LINE.lock()
        && let Some(line) = line.as_mut()
    {
        line.push_str(more);
    }
}

/// Takes the last pool count's `BLOCK P4 ROWS` line, if one ran since.
pub(crate) fn take_row_scan_line() -> Option<String> {
    ROW_SCAN_LINE.lock().ok().and_then(|mut line| line.take())
}

/// The last BITWISE table's `BLOCK BITWISE` line (its multiplicities' digest),
/// for the block's log, while a build records its marks.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
static BITWISE_LINE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Notes the BITWISE multiplicities `histogram` for [`take_bitwise_line`],
/// while a build records its marks (the block's readout).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
fn note_bitwise(histogram: &bitwise::BitwiseHistogram, from_tables: bool) {
    if build_stamps::since_start().is_none() {
        return;
    }
    let line = format!(
        "BLOCK BITWISE: multiplicities digest {:016x} · LT's, BRANCH's and BYTEWISE's lookups \
         counted {}",
        histogram.digest(),
        if from_tables {
            "from their tables' rows"
        } else {
            "from their ops"
        }
    );
    if let Ok(mut slot) = BITWISE_LINE.lock() {
        *slot = Some(line);
    }
}

/// Takes the last `BLOCK BITWISE` line, if a BITWISE table was built since.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn take_bitwise_line() -> Option<String> {
    BITWISE_LINE.lock().ok().and_then(|mut line| line.take())
}

pub(crate) mod build_stamps {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    /// A build's start and its marks, `(label, seconds since the start)`.
    type Marks = (Instant, Vec<(String, f64)>);

    static ON: AtomicBool = AtomicBool::new(false);
    static LOG: Mutex<Option<Marks>> = Mutex::new(None);
    /// Called with each mark's label while a build records: a memory log's
    /// line at each phase end (`LAMBDA_VM_TRACE=memlog`).
    static HOOK: Mutex<Option<Hook>> = Mutex::new(None);

    pub(crate) type Hook = std::sync::Arc<dyn Fn(&str) + Send + Sync>;

    /// Sets (or, `None`, clears) the hook every mark calls.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn set_hook(hook: Option<Hook>) {
        if let Ok(mut slot) = HOOK.lock() {
            *slot = hook;
        }
    }

    /// Starts recording, clearing what an earlier build left.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn start() {
        if let Ok(mut log) = LOG.lock() {
            *log = Some((Instant::now(), Vec::new()));
        }
        ON.store(true, Ordering::Relaxed);
    }

    pub(crate) fn mark(label: &str) {
        if !ON.load(Ordering::Relaxed) {
            return;
        }
        if let Ok(mut log) = LOG.lock()
            && let Some((t0, marks)) = log.as_mut()
        {
            let at = t0.elapsed().as_secs_f64();
            marks.push((label.to_string(), at));
        }
        let hook = HOOK.lock().ok().and_then(|slot| slot.clone());
        if let Some(hook) = hook {
            hook(label);
        }
    }

    /// Seconds since the build's start while it records, else `None`.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn since_start() -> Option<f64> {
        if !ON.load(Ordering::Relaxed) {
            return None;
        }
        LOG.lock()
            .ok()
            .and_then(|log| log.as_ref().map(|(t0, _)| t0.elapsed().as_secs_f64()))
    }

    /// Stops recording and hands back the marks.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn take() -> Vec<(String, f64)> {
        ON.store(false, Ordering::Relaxed);
        LOG.lock()
            .ok()
            .and_then(|mut log| log.take())
            .map(|(_, marks)| marks)
            .unwrap_or_default()
    }
}

/// Phases 3-5: From routed ops, produce all traces and assemble `Traces`: the
/// finish's plan ([`finish::FinishPlan`]) and every table it counted.
///
/// `initial_image` controls PAGE table generation: `Some(image)` generates real
/// PAGE tables and PAGE bitwise lookups seeded from the initial-memory image;
/// `None` produces empty page tables.
#[allow(clippy::too_many_arguments)]
fn build_traces<I: ImageSource + Sync>(
    ops: CollectedOps,
    initial_image: Option<&I>,
    memory_state: &MemoryState,
    register_init: &[u32],
    decode_trace: TraceTable<GoldilocksField, GoldilocksExtension>,
    decode_table: &DecodeTable,
    register_state: RegisterState,
    max_rows: &super::MaxRowsConfig,
    private_input: &[u8],
    is_final: bool,
    l2g_memory_bookend: bool,
    skip: &StreamSkip,
    pre: Option<PreCounted>,
) -> Result<Traces, Error> {
    #[cfg(test)]
    if finish_oracle::on() {
        return finish_oracle::build_traces_oracle(
            ops,
            initial_image,
            memory_state,
            register_init,
            decode_trace,
            decode_table,
            register_state,
            max_rows,
            private_input,
            is_final,
            l2g_memory_bookend,
            skip,
            pre,
        );
    }
    finish::FinishPlan::new(
        ops,
        initial_image,
        memory_state,
        register_init,
        decode_trace,
        decode_table,
        register_state,
        max_rows,
        private_input,
        is_final,
        l2g_memory_bookend,
        skip,
        pre,
    )?
    .emit_all()
}

/// [`Traces::runtime_page_ranges`] of these page configs: the runtime pages
/// (zero-init, not covered by ELF segments), contiguous ones merged.
pub(crate) fn runtime_page_ranges_of(page_configs: &[PageConfig]) -> Vec<crate::RuntimePageRange> {
    let page_size = page::DEFAULT_PAGE_SIZE as u64;

    // Collect sorted non-ELF page bases (zero-init pages are runtime pages)
    let runtime_bases: Vec<u64> = page_configs
        .iter()
        .filter(|config| config.init_values.is_none())
        .map(|config| config.page_base)
        .collect();

    // Run-length encode contiguous pages into (base, count) ranges
    let mut ranges = Vec::new();
    if runtime_bases.is_empty() {
        return ranges;
    }

    let mut start = runtime_bases[0];
    let mut count = 1u64;

    for &base in &runtime_bases[1..] {
        if base == start + count * page_size {
            count += 1;
        } else {
            ranges.push(crate::RuntimePageRange { base: start, count });
            start = base;
            count = 1;
        }
    }
    ranges.push(crate::RuntimePageRange { base: start, count });

    ranges
}

impl Traces {
    /// The bytes the main tables take: eight a cell, or their packed bytes
    /// (the page configs and the touched cells left out). A measurement (`LAMBDA_VM_TRACE=memlog`):
    /// every table field is named, so a new one does not compile until it is
    /// counted here.
    pub fn main_bytes(&self) -> usize {
        type T = TraceTable<GoldilocksField, GoldilocksExtension>;
        fn one(t: &T) -> usize {
            t.narrow_main().map_or_else(
                || t.main_table.width * t.main_table.height * std::mem::size_of::<u64>(),
                |packed| packed.data().len(),
            )
        }
        fn all(ts: &[T]) -> usize {
            ts.iter().map(one).sum()
        }
        let Traces {
            cpus,
            bitwise,
            lts,
            shifts,
            memws,
            memw_aligneds,
            loads,
            decode,
            muls,
            dvrms,
            pages,
            page_configs: _,
            register,
            public_output_bytes: _,
            branches,
            halt,
            copies,
            keccaks,
            keccak_rnds,
            keccak_rc,
            blake3,
            num_blake3_ops: _,
            ecsms,
            ecdases,
            hints,
            ecrecs,
            is_whs,
            memw_registers,
            local_to_global,
            touched_memory_cells: _,
            eqs,
            bytewises,
            stores,
            cpu32s,
            mem_loads,
            mem_stores,
            word_tables,
            call_tables,
        } = self;
        word_tables.iter().map(|ts| all(ts)).sum::<usize>()
            + call_tables.iter().map(|(_, ts)| all(ts)).sum::<usize>()
            + [
                cpus,
                lts,
                shifts,
                memws,
                memw_aligneds,
                loads,
                muls,
                dvrms,
                pages,
                branches,
                copies,
                keccaks,
                keccak_rnds,
                ecsms,
                ecdases,
                hints,
                ecrecs,
                is_whs,
                memw_registers,
                eqs,
                bytewises,
                stores,
                cpu32s,
                mem_loads,
                mem_stores,
            ]
            .into_iter()
            .map(|ts| all(ts))
            .sum::<usize>()
            + [
                bitwise,
                decode,
                register,
                halt,
                keccak_rc,
                blake3,
                local_to_global,
            ]
            .into_iter()
            .map(one)
            .sum::<usize>()
    }

    /// Returns the total number of main-trace field elements across all tables.
    ///
    /// Counts only the main (base-field) trace columns — equivalent to SP1's
    /// `main_area` — for apples-to-apples comparison with other zkVMs.
    ///
    /// Preprocessed columns (committed in a separate PCS round during setup, not at
    /// proving time) are excluded: BITWISE (11), DECODE (5), REGISTER (4), PAGE (2),
    /// CPU (1, `TIMESTAMP`).
    pub fn total_field_elements(&self) -> u64 {
        use super::bitwise::NUM_PRECOMPUTED_COLS as BITWISE_PRECOMPUTED;
        use super::bitwise::cols::NUM_COLUMNS as BITWISE_COLS;
        use super::blake3::cols::NUM_COLUMNS as BLAKE3_COLS;
        use super::branch::cols::NUM_COLUMNS as BRANCH_COLS;
        use super::bytewise::cols::NUM_COLUMNS as BYTEWISE_COLS;
        use super::cpu::cols::NUM_COLUMNS as CPU_COLS;
        use super::cpu32::cols::NUM_COLUMNS as CPU32_COLS;
        use super::decode::NUM_PRECOMPUTED_COLS as DECODE_PRECOMPUTED;
        use super::decode::cols::NUM_COLUMNS as DECODE_COLS;
        use super::dvrm::cols::NUM_COLUMNS as DVRM_COLS;
        use super::ecsm::cols::NUM_COLUMNS as ECSM_COLS;
        use super::eq::cols::NUM_COLUMNS as EQ_COLS;
        use super::halt::cols::NUM_COLUMNS as HALT_COLS;
        use super::hint::cols::NUM_COLUMNS as HINT_COLS;
        use super::is_wh::cols::NUM_COLUMNS as IS_WH_COLS;
        use super::keccak::cols::NUM_COLUMNS as KECCAK_COLS;
        use super::keccak_rc::NUM_PRECOMPUTED_COLS as KECCAK_RC_PRECOMPUTED;
        use super::keccak_rc::cols::NUM_COLUMNS as KECCAK_RC_COLS;
        use super::keccak_rnd::cols::NUM_COLUMNS as KECCAK_RND_COLS;
        use super::load::cols::NUM_COLUMNS as LOAD_COLS;
        use super::lt::cols::NUM_COLUMNS as LT_COLS;
        use super::memw::cols::NUM_COLUMNS as MEMW_COLS;
        use super::memw_aligned::cols::NUM_COLUMNS as MEMW_A_COLS;
        use super::memw_register::cols::NUM_COLUMNS as MEMW_R_COLS;
        use super::mul::cols::NUM_COLUMNS as MUL_COLS;
        use super::page::NUM_PREPROCESSED_COLS as PAGE_PREPROCESSED;
        use super::page::cols::NUM_COLUMNS as PAGE_COLS;
        use super::register::NUM_PREPROCESSED_COLS as REGISTER_PREPROCESSED;
        use super::register::cols::NUM_COLUMNS as REGISTER_COLS;
        use super::shift::cols::NUM_COLUMNS as SHIFT_COLS;
        use super::store::cols::NUM_COLUMNS as STORE_COLS;

        let Traces {
            cpus,
            num_blake3_ops,
            bitwise,
            lts,
            shifts,
            memws,
            memw_aligneds,
            loads,
            decode,
            muls,
            dvrms,
            pages,
            register,
            branches,
            halt,
            keccaks,
            keccak_rnds,
            keccak_rc,
            blake3,
            ecsms,
            ecdases,
            hints,
            ecrecs,
            copies,
            is_whs,
            memw_registers,
            eqs,
            bytewises,
            stores,
            cpu32s,
            mem_loads,
            mem_stores,
            word_tables,
            call_tables,
            page_configs: _,
            public_output_bytes: _,
            local_to_global: _,
            touched_memory_cells: _,
        } = self;

        let mut total: u64 = 0;
        for t in cpus {
            total += (t.num_rows() * (CPU_COLS - super::cpu::NUM_PRECOMPUTED_COLS)) as u64;
        }
        total += (bitwise.num_rows() * (BITWISE_COLS - BITWISE_PRECOMPUTED)) as u64;
        for t in lts {
            total += (t.num_rows() * LT_COLS) as u64;
        }
        for t in shifts {
            total += (t.num_rows() * SHIFT_COLS) as u64;
        }
        for t in memws {
            total += (t.num_rows() * MEMW_COLS) as u64;
        }
        for t in memw_aligneds {
            total += (t.num_rows() * MEMW_A_COLS) as u64;
        }
        for t in loads {
            total += (t.num_rows() * LOAD_COLS) as u64;
        }
        total += (decode.num_rows() * (DECODE_COLS - DECODE_PRECOMPUTED)) as u64;
        for t in muls {
            total += (t.num_rows() * MUL_COLS) as u64;
        }
        for t in dvrms {
            total += (t.num_rows() * DVRM_COLS) as u64;
        }
        for t in branches {
            total += (t.num_rows() * BRANCH_COLS) as u64;
        }
        total += (halt.num_rows() * HALT_COLS) as u64;
        total += (register.num_rows() * (REGISTER_COLS - REGISTER_PREPROCESSED)) as u64;
        for t in pages {
            total += (t.num_rows() * (PAGE_COLS - PAGE_PREPROCESSED)) as u64;
        }
        for t in memw_registers {
            total += (t.num_rows() * MEMW_R_COLS) as u64;
        }
        for t in keccaks {
            total += (t.num_rows() * KECCAK_COLS) as u64;
        }
        for t in keccak_rnds {
            total += (t.num_rows() * KECCAK_RND_COLS) as u64;
        }
        total += (keccak_rc.num_rows() * (KECCAK_RC_COLS - KECCAK_RC_PRECOMPUTED)) as u64;
        // Counted only when the proof carries the table (`table_counts().blake3`);
        // an unused BLAKE3 trace is padding the prover never commits.
        if *num_blake3_ops > 0 {
            total += (blake3.num_rows() * BLAKE3_COLS) as u64;
        }
        for t in eqs {
            total += (t.num_rows() * EQ_COLS) as u64;
        }
        for t in bytewises {
            total += (t.num_rows() * BYTEWISE_COLS) as u64;
        }
        for t in stores {
            total += (t.num_rows() * STORE_COLS) as u64;
        }
        for t in cpu32s {
            total += (t.num_rows() * CPU32_COLS) as u64;
        }
        for t in mem_loads {
            total += (t.num_rows() * super::mem_load::cols::NUM_COLUMNS) as u64;
        }
        for t in mem_stores {
            total += (t.num_rows() * super::mem_store::cols::NUM_COLUMNS) as u64;
        }
        for (k, ts) in word_tables.iter().enumerate() {
            let (columns, _) = super::word_cpu::word_table_shape(k);
            for t in ts {
                total += (t.num_rows() * columns) as u64;
            }
        }
        for t in ecsms {
            total += (t.num_rows() * ECSM_COLS) as u64;
        }
        // ECDAS at its own table's width: the byte form's 521 columns or the
        // limb form's 515, whichever the table was built in.
        for t in ecdases {
            total += (t.num_rows() * t.main_table.width) as u64;
        }
        for t in hints {
            total += (t.num_rows() * HINT_COLS) as u64;
        }
        for t in ecrecs {
            total += (t.num_rows() * super::ecrec::cols::NUM_COLUMNS) as u64;
        }
        for t in copies {
            total += (t.num_rows() * super::copy::cols::NUM_COLUMNS) as u64;
        }
        for t in is_whs {
            total += (t.num_rows() * IS_WH_COLS) as u64;
        }
        // A call table at its own table's width.
        for t in call_tables.iter().flat_map(|(_, ts)| ts) {
            total += (t.num_rows() * t.main_table.width) as u64;
        }
        total
    }

    /// Returns the total number of auxiliary-trace field elements (extension field)
    /// across all tables.
    ///
    /// The LogUp layout packs N bus interactions into ⌈N/2⌉ EF columns
    /// (`num_committed_pairs + 1` accumulated column). Each EF column costs one
    /// extension-field element per row.
    pub fn total_auxiliary_field_elements(&self) -> u64 {
        // ⌈N/2⌉ = number of aux EF columns for a table with N bus interactions.
        fn aux_cols(n: usize) -> usize {
            n.div_ceil(2)
        }

        let n_cpu = aux_cols(super::cpu::bus_interactions(0).len());
        let n_bitwise = aux_cols(super::bitwise::bus_interactions().len());
        let n_lt = aux_cols(super::lt::bus_interactions().len());
        let n_shift = aux_cols(super::shift::bus_interactions().len());
        let n_memw = aux_cols(super::memw::bus_interactions().len());
        let n_memw_a = aux_cols(super::memw_aligned::bus_interactions().len());
        let n_load = aux_cols(super::load::bus_interactions().len());
        let n_mem_load = aux_cols(super::mem_load::bus_interactions().len());
        let n_mem_store = aux_cols(super::mem_store::bus_interactions().len());
        let n_decode = aux_cols(super::decode::bus_interactions().len());
        let n_mul = aux_cols(super::mul::bus_interactions().len());
        let n_dvrm = aux_cols(super::dvrm::bus_interactions().len());
        let n_branch = aux_cols(super::branch::bus_interactions().len());
        let n_halt = aux_cols(super::halt::bus_interactions().len());
        let n_register = aux_cols(super::register::bus_interactions(0).len());
        // page::bus_interactions count is constant regardless of page_base.
        let n_page = aux_cols(super::page::bus_interactions(0).len());
        let n_memw_r = aux_cols(super::memw_register::bus_interactions().len());
        let n_keccak = aux_cols(super::keccak::bus_interactions().len());
        let n_keccak_rnd = aux_cols(super::keccak_rnd::bus_interactions().len());
        let n_keccak_rc = aux_cols(super::keccak_rc::bus_interactions().len());
        let n_blake3 = aux_cols(super::blake3::bus_interactions().len());
        let n_eq = aux_cols(super::eq::bus_interactions().len());
        let n_bytewise = aux_cols(super::bytewise::bus_interactions().len());
        let n_store = aux_cols(super::store::bus_interactions().len());
        let n_cpu32 = aux_cols(super::cpu32::bus_interactions().len());
        let n_ecsm = aux_cols(super::ecsm::bus_interactions().len());
        let n_ecdas = aux_cols(super::ecdas::bus_interactions().len());
        let n_copy = aux_cols(super::copy::bus_interactions().len());
        let n_hint = aux_cols(super::hint::bus_interactions().len());
        let n_ecrec = aux_cols(super::ecrec::bus_interactions().len());
        let n_is_wh = aux_cols(super::is_wh::bus_interactions().len());

        let Traces {
            cpus,
            num_blake3_ops,
            bitwise,
            lts,
            shifts,
            memws,
            memw_aligneds,
            loads,
            decode,
            muls,
            dvrms,
            pages,
            register,
            branches,
            halt,
            keccaks,
            keccak_rnds,
            keccak_rc,
            blake3,
            ecsms,
            ecdases,
            hints,
            ecrecs,
            copies,
            is_whs,
            memw_registers,
            eqs,
            bytewises,
            stores,
            cpu32s,
            mem_loads,
            mem_stores,
            word_tables,
            call_tables,
            page_configs: _,
            public_output_bytes: _,
            local_to_global: _,
            touched_memory_cells: _,
        } = self;

        let mut total: u64 = 0;
        for t in cpus {
            total += (t.num_rows() * n_cpu) as u64;
        }
        total += (bitwise.num_rows() * n_bitwise) as u64;
        for t in lts {
            total += (t.num_rows() * n_lt) as u64;
        }
        for t in shifts {
            total += (t.num_rows() * n_shift) as u64;
        }
        for t in memws {
            total += (t.num_rows() * n_memw) as u64;
        }
        for t in memw_aligneds {
            total += (t.num_rows() * n_memw_a) as u64;
        }
        for t in loads {
            total += (t.num_rows() * n_load) as u64;
        }
        total += (decode.num_rows() * n_decode) as u64;
        for t in muls {
            total += (t.num_rows() * n_mul) as u64;
        }
        for t in dvrms {
            total += (t.num_rows() * n_dvrm) as u64;
        }
        for t in branches {
            total += (t.num_rows() * n_branch) as u64;
        }
        total += (halt.num_rows() * n_halt) as u64;
        total += (register.num_rows() * n_register) as u64;
        for t in pages {
            total += (t.num_rows() * n_page) as u64;
        }
        for t in memw_registers {
            total += (t.num_rows() * n_memw_r) as u64;
        }
        for t in keccaks {
            total += (t.num_rows() * n_keccak) as u64;
        }
        for t in keccak_rnds {
            total += (t.num_rows() * n_keccak_rnd) as u64;
        }
        total += (keccak_rc.num_rows() * n_keccak_rc) as u64;
        if *num_blake3_ops > 0 {
            total += (blake3.num_rows() * n_blake3) as u64;
        }
        for t in eqs {
            total += (t.num_rows() * n_eq) as u64;
        }
        for t in bytewises {
            total += (t.num_rows() * n_bytewise) as u64;
        }
        for t in stores {
            total += (t.num_rows() * n_store) as u64;
        }
        for t in cpu32s {
            total += (t.num_rows() * n_cpu32) as u64;
        }
        for t in mem_loads {
            total += (t.num_rows() * n_mem_load) as u64;
        }
        for t in mem_stores {
            total += (t.num_rows() * n_mem_store) as u64;
        }
        for (k, ts) in word_tables.iter().enumerate() {
            let (_, interactions) = super::word_cpu::word_table_shape(k);
            for t in ts {
                total += (t.num_rows() * aux_cols(interactions)) as u64;
            }
        }
        for t in ecsms {
            total += (t.num_rows() * n_ecsm) as u64;
        }
        for t in ecdases {
            total += (t.num_rows() * n_ecdas) as u64;
        }
        for t in hints {
            total += (t.num_rows() * n_hint) as u64;
        }
        for t in ecrecs {
            total += (t.num_rows() * n_ecrec) as u64;
        }
        for t in copies {
            total += (t.num_rows() * n_copy) as u64;
        }
        for t in is_whs {
            total += (t.num_rows() * n_is_wh) as u64;
        }
        for (kind, ts) in call_tables {
            let n = aux_cols(crate::call_tables::bus_interactions_of(*kind));
            for t in ts {
                total += (t.num_rows() * n) as u64;
            }
        }
        total
    }

    /// Returns the number of chunks for each split table.
    pub fn table_counts(&self) -> crate::TableCounts {
        crate::TableCounts {
            cpu: self.cpus.len(),
            lt: self.lts.len(),
            memw: self.memws.len(),
            memw_aligned: self.memw_aligneds.len(),
            load: self.loads.len(),
            mul: self.muls.len(),
            dvrm: self.dvrms.len(),
            shift: self.shifts.len(),
            branch: self.branches.len(),
            memw_register: self.memw_registers.len(),
            eq: self.eqs.len(),
            bytewise: self.bytewises.len(),
            store: self.stores.len(),
            cpu32: self.cpu32s.len(),
            keccak: self.keccaks.len(),
            keccak_rnd: self.keccak_rnds.len(),
            ecsm: self.ecsms.len(),
            ecdas: self.ecdases.len(),
            hint: self.hints.len(),
            ecrec: self.ecrecs.len(),
            copy: self.copies.len(),
            // 0 or 1: the table is carried only when the workload used it. The
            // six above read their own `Vec` length; this one cannot, because a
            // BLAKE3 trace pads to four rows whether or not it was used.
            blake3: usize::from(self.num_blake3_ops > 0),
            is_wh: self.is_whs.len(),
        }
    }

    /// The fused memory format's tables: MEM_LOAD's and MEM_STORE's chunks
    /// (none under the split format). Counted apart from
    /// [`Self::table_counts`]: a block states them in a field of its own.
    pub fn fused_counts(&self) -> [usize; 2] {
        [self.mem_loads.len(), self.mem_stores.len()]
    }

    /// The word memory format's tables, family by family
    /// (`block_whir::WORD_TABLES`; none under any other format). Counted apart
    /// from [`Self::table_counts`], as the fused ones.
    pub fn word_counts(&self) -> [usize; 7] {
        self.word_tables.each_ref().map(Vec::len)
    }

    /// The call tables the run built, as a block statement states them
    /// (`crate::call_tables`): `[id, tables]` a kind, in increasing order of
    /// id. Counted apart from [`Self::table_counts`], as the word ones.
    pub fn call_counts(&self) -> Vec<[u64; 2]> {
        let built: Vec<_> = self
            .call_tables
            .iter()
            .map(|(kind, ts)| (*kind, ts.len()))
            .collect();
        crate::call_tables::stated_pairs(&built)
    }

    /// Extract page configurations from ELF only (deterministic from binary).
    ///
    /// Returns PageConfigs for pages covered by ELF segments, with their
    /// init data populated. Used by the verifier to reconstruct the ELF
    /// portion of the PAGE table layout.
    ///
    /// The image is written a segment at a time ([`build_initial_image_by_runs`])
    /// and its pages moved out in ascending base order
    /// ([`PagedMem::into_page_data`], no copy): with the store's fill 0, a
    /// page is listed if and only if a segment wrote a byte in it, each
    /// written byte holding the last value written there and every other
    /// byte 0. That is the map a byte at a time gives
    /// ([`Self::page_configs_from_elf_by_byte`], kept as the tests'
    /// reference), at a fraction of its cost; each page's bytes are held
    /// once.
    pub fn page_configs_from_elf(elf: &Elf) -> Vec<PageConfig> {
        build_initial_image_by_runs(elf, &[])
            .into_page_data()
            .into_iter()
            .map(|(base, data)| PageConfig::with_data(base, data))
            .collect()
    }

    /// [`Self::page_configs_from_elf`] built a byte at a time: every ELF byte
    /// put in a map, then bucketed into pages. The reference the fast build is
    /// checked against.
    #[cfg(test)]
    pub(crate) fn page_configs_from_elf_by_byte(elf: &Elf) -> Vec<PageConfig> {
        Self::page_configs_from_page_data(build_init_page_data(&build_initial_image(elf, &[])))
    }

    /// The ELF's pages, by base, each with its bytes (the reference's).
    #[cfg(test)]
    fn page_configs_from_page_data(init_page_data: HashMap<u64, Vec<u8>>) -> Vec<PageConfig> {
        use std::collections::BTreeSet;

        let page_bases: BTreeSet<u64> = init_page_data.keys().copied().collect();

        page_bases
            .into_iter()
            .map(|base| {
                if let Some(init_data) = init_page_data.get(&base) {
                    PageConfig::with_data(base, init_data.clone())
                } else {
                    PageConfig::zero_init(base)
                }
            })
            .collect()
    }

    /// Reconstruct page configs from ELF, runtime page ranges, and private-input page count.
    ///
    /// Used by the verifier to reconstruct the full PAGE table layout.
    /// Combines:
    /// - Deterministic ELF pages (preprocessed, init from binary)
    /// - Runtime pages from prover hints (preprocessed, zero-init)
    /// - Private-input pages (NOT preprocessed, verifier doesn't see init values)
    ///
    /// `max_pages` caps how many configs may be materialised. `runtime_page_ranges`
    /// is a prover-chosen field of `VmProof` with a free `u64` count, and this
    /// function is what turns it into allocations — so the cap must be enforced
    /// *before* the loop, not by the `expected_proof_count` check downstream, which
    /// only runs once the `Vec` already exists. The verifier passes the most pages
    /// its sub-proofs can hold (the sub-proof count with one table a page; times
    /// a page table's most pages under the block format's page runs): a layout
    /// needing more can never verify, so this rejects nothing an honest prover
    /// could produce.
    pub fn page_configs_from_elf_and_runtime(
        elf: &Elf,
        runtime_page_ranges: &[crate::RuntimePageRange],
        num_private_input_pages: usize,
        max_pages: usize,
    ) -> Result<Vec<PageConfig>, Error> {
        let mut configs = Self::page_configs_from_elf(elf);
        let page_size = page::DEFAULT_PAGE_SIZE;

        let too_many = |have: usize| {
            Error::MalformedPageLayout(format!(
                "page layout needs more than {max_pages} pages (at least {have}); \
                 the proof cannot contain that many sub-proofs",
            ))
        };
        if configs.len() > max_pages {
            return Err(too_many(configs.len()));
        }

        // Add zero-init runtime pages (stack, heap).
        for r in runtime_page_ranges {
            let (base, count) = (r.base, r.count);
            if count == 0 {
                return Err(Error::MalformedPageLayout(format!(
                    "runtime page range at 0x{base:x} has count 0; the honest \
                     run-length encoding never emits an empty range",
                )));
            }
            // Alignment is what makes the duplicate-base check below a complete
            // overlap check: page-aligned pages of one size either share a base or
            // are disjoint, so there is no partial-overlap case to consider.
            if base % page_size as u64 != 0 {
                return Err(Error::MalformedPageLayout(format!(
                    "runtime page base 0x{base:x} is not {page_size}-byte aligned",
                )));
            }
            // Reject before allocating: `count` is untrusted, so both the running
            // total and the address arithmetic have to be checked up front.
            let projected = configs
                .len()
                .saturating_add(usize::try_from(count).unwrap_or(usize::MAX));
            if projected > max_pages {
                return Err(too_many(projected));
            }
            // Guards the `base + i * page_size` below for every `i < count`.
            //
            // Bound the range's LAST BYTE, not its exclusive end: the stack's top page
            // legitimately sits at the very top of the address space, where the
            // exclusive end is exactly 2^64 and only the last byte is representable.
            // Checking the end instead rejects every honest proof (`count >= 1` is
            // already established above, so `span - 1` cannot underflow).
            count
                .checked_mul(page_size as u64)
                .and_then(|span| base.checked_add(span - 1))
                .ok_or_else(|| {
                    Error::MalformedPageLayout(format!(
                        "runtime page range at 0x{base:x} with count {count} overflows \
                         the address space",
                    ))
                })?;
            for i in 0..count {
                configs.push(PageConfig::zero_init(base + i * page_size as u64));
            }
        }

        // Add private-input pages (non-preprocessed, verifier doesn't know init values)
        for page_base in page::private_input_page_bases(num_private_input_pages) {
            configs.push(PageConfig {
                page_base,
                init_values: None, // Verifier doesn't know these
                is_private_input: true,
            });
        }
        if configs.len() > max_pages {
            return Err(too_many(configs.len()));
        }

        configs.sort_by_key(|c| c.page_base);

        // Exactly one page per address. Two PAGE tables covering the same base each
        // provide a genesis token for every address in it, and the memory argument's
        // soundness rests on the init set holding exactly one entry per address: with
        // two, a witness can have the real page's row consume the duplicate's token
        // and vice versa, injecting a value the program never wrote. A duplicate is
        // never legitimate — the honest builder derives ELF pages from a `BTreeSet`
        // and run-length-encodes the rest — so reject rather than dedupe silently,
        // which would mask a prover bug instead of surfacing it.
        if let Some(w) = configs
            .windows(2)
            .find(|w| w[0].page_base == w[1].page_base)
        {
            return Err(Error::MalformedPageLayout(format!(
                "two page tables cover base 0x{:x}; each address must have exactly \
                 one genesis token",
                w[0].page_base,
            )));
        }

        Ok(configs)
    }

    /// Extracts runtime page ranges from the generated page configs.
    ///
    /// Returns run-length encoded `(base, count)` pairs for page bases not
    /// covered by ELF segments. Contiguous pages are merged into a single range.
    ///
    /// Runtime (non-ELF) pages are identified by `init_values == None`
    /// (zero-init), avoiding a redundant ELF segment scan.
    pub fn runtime_page_ranges(&self) -> Vec<crate::RuntimePageRange> {
        runtime_page_ranges_of(&self.page_configs)
    }

    /// Generates all traces from ELF and execution logs using phased collection.
    ///
    /// The phases are:
    /// 0. ELF → DECODE (preprocessed table)
    /// 1. Logs → CPU operations
    /// 2. CPU ops → MEMW, LOAD, LT, Bitwise, Branch (state tracking for MEMW/LOAD)
    /// 3. MEMW → LT operations (timestamp ordering)
    /// 4. LT, MEMW, Branch → Bitwise lookups
    /// 5. Generate all traces including PAGE tables
    pub fn from_elf_and_logs(
        elf: &Elf,
        logs: &[Log],
        max_rows: &super::MaxRowsConfig,
        private_input: &[u8],
    ) -> Result<Self, Error> {
        let initial_image = build_initial_image(elf, private_input);
        let register_init = register::register_init_from_entry_point(elf.entry_point);
        Self::from_image_and_logs(
            elf,
            &initial_image,
            &register_init,
            logs,
            max_rows,
            private_input,
            true,
            false,
        )
    }

    /// Build traces for one execution epoch starting from an explicit
    /// initial-memory image (the epoch's starting memory) rather than the ELF
    /// image. `elf` is still used for the program code (DECODE) and entry point.
    ///
    /// `register_init` is the epoch's starting register image (word address ->
    /// value): the program-start image for the first epoch, or an epoch's boundary
    /// register snapshot for later epochs. It seeds both `RegisterState` (for
    /// first-access old values) and the REGISTER table's init column.
    ///
    /// `is_final` marks the last epoch: it applies HALT finalization (zeroize
    /// registers, require the terminating ECALL). Intermediate epochs (`false`)
    /// skip HALT and keep their boundary register/memory state.
    #[allow(clippy::too_many_arguments)]
    pub fn from_image_and_logs<I: ImageSource + Sync>(
        elf: &Elf,
        initial_image: &I,
        register_init: &[u32],
        logs: &[Log],
        max_rows: &super::MaxRowsConfig,
        private_input: &[u8],
        is_final: bool,
        l2g_memory_bookend: bool,
    ) -> Result<Self, Error> {
        let artifacts = DecodeArtifacts::from_elf(elf)?;
        Self::from_image_and_logs_with_decode(
            &artifacts,
            initial_image,
            register_init,
            logs,
            max_rows,
            private_input,
            is_final,
            l2g_memory_bookend,
        )
    }

    /// [`Self::from_image_and_logs`] with the per-ELF DECODE artifacts supplied
    /// by the caller. Continuation epochs of the same ELF build
    /// [`DecodeArtifacts`] once and reuse them here, so the per-epoch producer
    /// chain skips the ELF re-parse and the pristine DECODE trace regeneration
    /// (Phase 0) — the trace is cloned (a memcpy) and its multiplicities are
    /// filled per epoch.
    #[allow(clippy::too_many_arguments)]
    pub fn from_image_and_logs_with_decode<I: ImageSource + Sync>(
        artifacts: &DecodeArtifacts,
        initial_image: &I,
        register_init: &[u32],
        logs: &[Log],
        max_rows: &super::MaxRowsConfig,
        private_input: &[u8],
        is_final: bool,
        l2g_memory_bookend: bool,
    ) -> Result<Self, Error> {
        let collected =
            Self::collect_epoch(artifacts, initial_image, register_init, logs, is_final)?;
        Self::build_from_collected(
            artifacts,
            collected,
            Some(initial_image),
            register_init,
            max_rows,
            private_input,
            is_final,
            l2g_memory_bookend,
        )
    }

    /// The sequential-critical half of an epoch's trace build: log collection
    /// and op routing (Phases 1-2), which read the pre-epoch memory image and
    /// produce the epoch's memory/register end state. This must run in epoch
    /// order (the image advances between epochs); the table generation that
    /// consumes the result ([`Self::build_from_collected`]) is epoch-local and
    /// can run on another thread.
    pub fn collect_epoch<I: ImageSource + Sync>(
        artifacts: &DecodeArtifacts,
        initial_image: &I,
        register_init: &[u32],
        logs: &[Log],
        is_final: bool,
    ) -> Result<CollectedEpoch, Error> {
        // A non-final epoch must not contain the program-terminating instruction
        // (next_pc == 0). Otherwise the CPU sends an ECALL bus token with no HALT
        // table to receive it (HALT is excluded when !is_final), producing an
        // unverifiable proof. Fail explicitly instead.
        if !is_final && logs.iter().any(|log| log.next_pc == 0) {
            return Err(Error::HaltInNonFinalEpoch);
        }

        // Phase 1: Logs → CPU operations
        #[cfg(feature = "instruments")]
        let __sp = stark::instruments::span("p1_cpu_ops");
        let cpu_ops = collect_cpu_ops(logs, &artifacts.decode)?;
        #[cfg(feature = "instruments")]
        drop(__sp);
        build_stamps::mark("p1 cpu ops");

        Self::collect_epoch_from_cpu_ops(cpu_ops, artifacts, initial_image, register_init, is_final)
    }

    /// Phase 2 of [`Self::collect_epoch`], over already-built CPU operations.
    fn collect_epoch_from_cpu_ops<I: ImageSource + Sync>(
        cpu_ops: Vec<CpuOperation>,
        artifacts: &DecodeArtifacts,
        initial_image: &I,
        register_init: &[u32],
        is_final: bool,
    ) -> Result<CollectedEpoch, Error> {
        // Phase 2: Collect + route all ops
        let mut memory_state = MemoryState::from_image(initial_image);
        let mut register_state = RegisterState::from_init(register_init);
        #[cfg(feature = "instruments")]
        let __sp = stark::instruments::span("p2a_collect_cpu");
        let (
            memw_ops,
            load_ops,
            lt_ops,
            shift_ops,
            bitwise_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            cpu32_ops,
            ecsm_ops,
            ecdas_ops,
            copy_ops,
            hint_ops,
            ecrec_ops,
        ) = collect_ops_from_cpu(
            &cpu_ops,
            &artifacts.decode,
            &mut memory_state,
            &mut register_state,
        )?;
        #[cfg(feature = "instruments")]
        drop(__sp);
        build_stamps::mark("p2a collect");

        #[cfg(feature = "instruments")]
        let __sp = stark::instruments::span("p2b_collect_all");
        let ops = collect_all_ops(
            cpu_ops,
            &artifacts.decode,
            memw_ops,
            load_ops,
            lt_ops,
            shift_ops,
            bitwise_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            cpu32_ops,
            ecsm_ops,
            ecdas_ops,
            copy_ops,
            hint_ops,
            ecrec_ops,
            &mut register_state,
            is_final,
        )?;
        #[cfg(feature = "instruments")]
        drop(__sp);
        build_stamps::mark("p2b route");

        Ok(CollectedEpoch {
            ops,
            memory_state,
            register_state,
        })
    }

    /// The epoch-local half of an epoch's trace build: table generation
    /// (Phases 3-5) over an already-collected epoch. Reads nothing sequential —
    /// continuation callers run this on a builder-pool thread while the
    /// producer collects the next epoch. `initial_image` is only used for PAGE
    /// tables and their bitwise lookups, both skipped in continuation mode
    /// (`l2g_memory_bookend`), where callers pass `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_collected<I: ImageSource + Sync>(
        artifacts: &DecodeArtifacts,
        collected: CollectedEpoch,
        initial_image: Option<&I>,
        register_init: &[u32],
        max_rows: &super::MaxRowsConfig,
        private_input: &[u8],
        is_final: bool,
        l2g_memory_bookend: bool,
    ) -> Result<Self, Error> {
        // Phase 0 (cached): the pristine DECODE trace is cloned so
        // `build_traces` can fill this epoch's multiplicities.
        #[cfg(feature = "instruments")]
        let __sp = stark::instruments::span("p0_decode");
        let decode_trace = artifacts.decode_trace.clone();
        #[cfg(feature = "instruments")]
        drop(__sp);

        // Phases 3-5
        #[cfg(feature = "instruments")]
        let __sp = stark::instruments::span("p3to5_build_traces");
        let result = build_traces(
            collected.ops,
            initial_image,
            &collected.memory_state,
            register_init,
            decode_trace,
            &artifacts.decode,
            collected.register_state,
            max_rows,
            private_input,
            is_final,
            l2g_memory_bookend,
            &StreamSkip::default(),
            None,
        );
        #[cfg(feature = "instruments")]
        drop(__sp);
        result
    }

    /// Generates all traces from execution logs (legacy API).
    ///
    /// This is a compatibility wrapper. Prefer `from_elf_and_logs` for new code
    /// as it generates PAGE tables from ELF data.
    ///
    /// Note: This creates empty PAGE tables since no ELF is provided.
    pub fn from_logs(
        logs: &[Log],
        instructions: U64HashMap<Instruction>,
        max_rows: &super::MaxRowsConfig,
    ) -> Result<Self, Error> {
        // Phase 1: Logs → CPU operations
        let decode_table = DecodeTable::from_instructions(&instructions);
        let cpu_ops = collect_cpu_ops(logs, &decode_table)?;

        // Phase 2: Collect + route all ops
        let mut memory_state = MemoryState::new();
        let entry_point = cpu_ops
            .first()
            .map_or(0, |op| decode_table.entry(op.decode_row).pc);
        let register_init = register::register_init_from_entry_point(entry_point);
        let mut register_state = RegisterState::new(entry_point);
        let (
            memw_ops,
            load_ops,
            lt_ops,
            shift_ops,
            bitwise_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            cpu32_ops,
            ecsm_ops,
            ecdas_ops,
            copy_ops,
            hint_ops,
            ecrec_ops,
        ) = collect_ops_from_cpu(
            &cpu_ops,
            &decode_table,
            &mut memory_state,
            &mut register_state,
        )?;

        let ops = collect_all_ops(
            cpu_ops,
            &decode_table,
            memw_ops,
            load_ops,
            lt_ops,
            shift_ops,
            bitwise_ops,
            keccak_ops,
            blake3_ops,
            blake3_absorb_ops,
            cpu32_ops,
            ecsm_ops,
            ecdas_ops,
            copy_ops,
            hint_ops,
            ecrec_ops,
            &mut register_state,
            true,
        )?;

        // DECODE (from_elf_and_logs does this in Phase 0; same result either way)
        let (decode_trace, _) = decode::generate_decode_trace(&instructions);

        // Phases 3-5 (elf=None → empty PAGE tables)
        build_traces(
            ops,
            None::<&HashMap<u64, u8>>,
            &memory_state,
            &register_init,
            decode_trace,
            &decode_table,
            register_state,
            max_rows,
            &[],
            true,
            false,
            &StreamSkip::default(),
            None,
        )
    }
}

#[cfg(test)]
mod p4_slice_tests {
    use super::{
        BitwiseOperation, DvrmOperation, LtOperation, MulOperation, P4Source,
        collect_bitwise_from_dvrm, collect_bitwise_from_lt_ops, collect_bitwise_from_mul,
        p4_slice_len,
    };
    use std::collections::HashMap;

    fn counts(ops: &[BitwiseOperation], into: &mut HashMap<BitwiseOperation, u64>) {
        for op in ops {
            *into.entry(*op).or_default() += 1;
        }
    }

    /// Counts `ops` whole, and slice by slice at phase 4's length for `source`.
    fn whole_and_sliced<T>(
        ops: &[T],
        source: P4Source,
        mul_chunk: usize,
        dvrm_chunk: usize,
        collect: impl Fn(&[T]) -> Vec<BitwiseOperation>,
    ) -> (
        HashMap<BitwiseOperation, u64>,
        HashMap<BitwiseOperation, u64>,
        usize,
    ) {
        let mut whole = HashMap::new();
        counts(&collect(ops), &mut whole);
        let mut sliced = HashMap::new();
        let mut slices = 0;
        for slice in ops.chunks(p4_slice_len(source, mul_chunk, dvrm_chunk)) {
            counts(&collect(slice), &mut sliced);
            slices += 1;
        }
        (whole, sliced, slices)
    }

    /// Phase 4's slices count every lookup the whole sources count. MUL and DVRM deduplicate
    /// their signed lookups per instance, so their slices must be whole instances: the ops
    /// below repeat inside and across instances, so a cut one row off (checked here) changes
    /// the counts, and a `p4_slice_len` that misaligns them fails the equality. LT is a sum
    /// over its ops, cut across its 2^20-op slices.
    #[test]
    fn phase_4_slices_count_what_the_whole_sources_count() {
        const CHUNK: usize = 8;
        let mul: Vec<(MulOperation, bool)> = (0..203u64)
            .map(|i| {
                // Three distinct signed ops, repeating: each instance deduplicates its own.
                let op = MulOperation {
                    lhs: (i % 3 + 1) << 61 | 5,
                    lhs_signed: true,
                    rhs: 3 << 61 | 7,
                    rhs_signed: true,
                };
                (op, i % 3 == 0)
            })
            .collect();
        let (whole, sliced, slices) = whole_and_sliced(&mul, P4Source::Mul, CHUNK, CHUNK, |s| {
            collect_bitwise_from_mul(s, CHUNK)
        });
        assert!(slices > 1);
        assert_eq!(whole, sliced, "MUL");
        let mut off = HashMap::new();
        for slice in mul.chunks(CHUNK + 1) {
            counts(&collect_bitwise_from_mul(slice, CHUNK), &mut off);
        }
        assert_ne!(whole, off, "MUL's ops do not tell a misaligned cut apart");

        let dvrm: Vec<(DvrmOperation, bool)> = (0..197u64)
            .map(|i| {
                let op = DvrmOperation {
                    n: (i % 3 + 1) << 61 | 9,
                    d: 5 << 60 | 3,
                    signed: true,
                };
                (op, i % 2 == 0)
            })
            .collect();
        let (whole, sliced, slices) = whole_and_sliced(&dvrm, P4Source::Dvrm, CHUNK, CHUNK, |s| {
            collect_bitwise_from_dvrm(s, CHUNK)
        });
        assert!(slices > 1);
        assert_eq!(whole, sliced, "DVRM");
        let mut off = HashMap::new();
        for slice in dvrm.chunks(CHUNK + 1) {
            counts(&collect_bitwise_from_dvrm(slice, CHUNK), &mut off);
        }
        assert_ne!(whole, off, "DVRM's ops do not tell a misaligned cut apart");

        let lt: Vec<LtOperation> = (0..(1u64 << 20) + 37)
            .map(|i| LtOperation {
                lhs: i.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                rhs: i.rotate_left(17),
                signed: i % 2 == 0,
                invert: i % 3 == 0,
            })
            .collect();
        let (whole, sliced, slices) =
            whole_and_sliced(&lt, P4Source::Lt, CHUNK, CHUNK, collect_bitwise_from_lt_ops);
        assert_eq!(slices, 2);
        assert_eq!(whole, sliced, "LT");
    }
}

#[cfg(test)]
mod kr_wave_tests {
    use super::{
        CutPadding, KECCAK_RND_PACK_WAVE, KeccakRoundOperation, TraceForm, keccak_rnd,
        keccak_rnd_chunks_in_waves,
    };

    /// `count` ops with distinct states, each 24 rows.
    fn ops(count: usize) -> Vec<KeccakRoundOperation> {
        (0..count as u64)
            .map(|i| KeccakRoundOperation {
                timestamp: 4 * i + 1,
                input: std::array::from_fn(|l| {
                    (i + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((l as u64) << 7)
                }),
                output: std::array::from_fn(|l| {
                    (i + 3).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ l as u64
                }),
            })
            .collect()
    }

    /// A table's main trace as words, row-major, whether it is held packed or wide.
    fn words(
        table: &stark::trace::TraceTable<super::GoldilocksField, super::GoldilocksExtension>,
    ) -> Vec<u64> {
        match table.narrow_main() {
            Some(packed) => {
                let columns: Vec<Vec<u64>> = (0..packed.cols()).map(|c| packed.column(c)).collect();
                (0..packed.rows())
                    .flat_map(|r| columns.iter().map(move |column| column[r]))
                    .collect()
            }
            None => {
                let main = &table.main_table;
                (0..main.height)
                    .flat_map(|r| (0..main.width).map(move |c| *main.get(r, c).value()))
                    .collect()
            }
        }
    }

    /// The finish's KECCAK_RND tables are the same tables, in the same order, however many of
    /// the chunks written packed go at once: the wave moves time, never a word.
    #[test]
    fn keccak_rnd_chunks_are_the_same_at_every_packed_wave() {
        // 21 ops = 504 rows in a 512-row table: eight chunks of 64 rows, the last part padding,
        // and ops cut across chunk edges.
        let ops = ops(21);
        let padding = CutPadding::default();
        let reference = keccak_rnd_chunks_in_waves(
            &ops,
            64,
            0,
            padding,
            true,
            TraceForm::Narrow,
            KECCAK_RND_PACK_WAVE,
        )
        .expect("the chunks");
        assert_eq!(reference.len(), 8);
        for wave in [1, 3, usize::MAX] {
            let tables =
                keccak_rnd_chunks_in_waves(&ops, 64, 0, padding, true, TraceForm::Narrow, wave)
                    .expect("the chunks");
            assert_eq!(tables.len(), reference.len(), "wave {wave}");
            for (i, (got, want)) in tables.iter().zip(&reference).enumerate() {
                assert_eq!(
                    got.narrow_main().map(|p| p.widths().to_vec()),
                    want.narrow_main().map(|p| p.widths().to_vec()),
                    "wave {wave}, chunk {i}: widths"
                );
                assert_eq!(words(got), words(want), "wave {wave}, chunk {i}");
            }
        }
        // The wide build is the same words too.
        let wide =
            keccak_rnd_chunks_in_waves(&ops, 64, 0, padding, false, TraceForm::Wide, usize::MAX)
                .expect("the chunks");
        for (i, (got, want)) in wide.iter().zip(&reference).enumerate() {
            assert_eq!(words(got), words(want), "wide, chunk {i}");
        }
        // Once a KECCAK_RND trace was written in this process, the next is written packed
        // (the wave's switch), except where every trace is wide.
        assert_eq!(
            keccak_rnd::rows_written_packed(TraceForm::Narrow),
            !cfg!(feature = "debug-checks")
        );
        assert!(!keccak_rnd::rows_written_packed(TraceForm::Wide));
    }
}

#[cfg(test)]
mod segmented_tests {
    use super::*;

    type Table = TraceTable<GoldilocksField, GoldilocksExtension>;

    /// One column holding the ops, padded to a power of two.
    fn table_of(ops: &[u64]) -> Table {
        let rows = ops.len().next_power_of_two().max(4);
        let mut data = crate::tables::types::zeroed_fe_vec(rows);
        for (cell, &op) in data.iter_mut().zip(ops) {
            *cell = crate::tables::types::FE::from(op);
        }
        TraceTable::new_main(data, 1, 1)
    }

    fn words(tables: &[Table]) -> Vec<(usize, Vec<u64>)> {
        tables
            .iter()
            .map(|t| {
                (
                    t.main_table.width,
                    t.main_table
                        .row_major_data()
                        .iter()
                        .map(|v| v.canonical())
                        .collect(),
                )
            })
            .collect()
    }

    /// LT ops with every kind of delta: increasing and decreasing `rhs`, `lhs`
    /// above and below it, both ends of `u64`, and runs sharing one `rhs` (a
    /// MEMW op's checks).
    fn lt_ops(n: usize) -> Vec<LtOperation> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rhs = 1000u64;
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let (lhs, rhs) = match i % 7 {
                    0 => (0, u64::MAX),
                    1 => (u64::MAX, 0),
                    2 => (x, x >> 3),
                    3 | 4 => {
                        rhs += x % 9;
                        (rhs - x % 1000, rhs)
                    }
                    5 => (rhs - x % (1 << 40), rhs),
                    _ => (x >> 1, rhs),
                };
                LtOperation::new(lhs, rhs, false)
            })
            .collect()
    }

    fn same_lt(a: &[LtOperation], b: &[LtOperation]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                (x.lhs, x.rhs, x.signed, x.invert) == (y.lhs, y.rhs, y.signed, y.invert)
            })
    }

    /// The compact LT list expands to exactly the ops pushed, over any range:
    /// within one index block, across blocks, from the start, to the end, past
    /// it, and empty; pushed all at once or in pieces. The raw list (the A arm)
    /// expands to them too.
    #[test]
    fn compact_lt_ops_expand_to_what_was_pushed() {
        let n = 3 * COMPACT_LT_BLOCK + 123;
        let ops = lt_ops(n);
        let mut whole = CompactLt::default();
        whole.extend(&ops);
        let mut pieces = CompactLt::default();
        for piece in ops.chunks(1000) {
            pieces.extend(piece);
        }
        let mut raw = CompactLt::raw();
        for piece in ops.chunks(777) {
            raw.extend(piece);
        }
        // The stream cut into blocks of a few ops: an op never straddles two,
        // and every range crosses some.
        let mut blocked = CompactLt::with_block_bytes(64);
        for piece in ops.chunks(333) {
            blocked.extend(piece);
        }
        assert!(
            blocked.bytes.len() > n / 8,
            "{} blocks",
            blocked.bytes.len()
        );
        assert!(
            blocked
                .bytes
                .iter()
                .all(|b| b.len() <= 64 && b.capacity() <= 64)
        );
        assert!(blocked.largest_bytes() <= 64.max(blocked.index.capacity() * 16));
        assert!(whole.heap_bytes() < n * std::mem::size_of::<LtOperation>());
        assert!(raw.heap_bytes() >= n * std::mem::size_of::<LtOperation>());
        for compact in [&whole, &pieces, &raw, &blocked] {
            assert_eq!(Expand::len(compact), n);
            for (start, end) in [
                (0, n),
                (0, 1),
                (5, 17),
                (COMPACT_LT_BLOCK - 3, COMPACT_LT_BLOCK + 3),
                (COMPACT_LT_BLOCK, 2 * COMPACT_LT_BLOCK),
                (2 * COMPACT_LT_BLOCK + 1, n),
                (n - 1, n + 50),
                (7, 7),
                (n + 3, n + 9),
            ] {
                let mut out = Vec::new();
                compact.expand_into(start, end, &mut out);
                assert!(
                    same_lt(&out, &ops[start.min(n)..end.min(n)]),
                    "{start}..{end}"
                );
            }
        }
        // Empty lists expand to nothing.
        for empty in [CompactLt::default(), CompactLt::raw()] {
            assert_eq!(Expand::len(&empty), 0);
            let mut out = Vec::new();
            empty.expand_into(0, 10, &mut out);
            assert!(out.is_empty());
        }
    }

    /// LT generated as a table per chunk, its first column the lhs and its
    /// second the rhs.
    fn lt_table(ops: &[LtOperation]) -> Table {
        let rows = ops.len().next_power_of_two().max(4);
        let mut data = crate::tables::types::zeroed_fe_vec(rows * 2);
        for (r, op) in ops.iter().enumerate() {
            data[2 * r] = crate::tables::types::FE::from(op.lhs);
            data[2 * r + 1] = crate::tables::types::FE::from(op.rhs);
        }
        TraceTable::new_main(data, 2, 1)
    }

    /// A list with compact segments chunks as its concatenation, as the
    /// phase-3 LT list does with its MEMW-derived segments kept compact.
    #[test]
    fn a_list_with_compact_segments_chunks_as_its_concatenation() {
        let all = lt_ops(2 * COMPACT_LT_BLOCK + 77);
        let (a, b, c) = (
            &all[..100],
            &all[100..COMPACT_LT_BLOCK + 300],
            &all[COMPACT_LT_BLOCK + 300..],
        );
        let mut compact_b = CompactLt::default();
        compact_b.extend(b);
        let mut compact_c = CompactLt::with_block_bytes(40);
        compact_c.extend(c);
        let segmented = Segmented {
            parts: vec![
                Part::Ops(a),
                Part::Compact(&compact_b),
                Part::Ops(&[]),
                Part::Compact(&compact_c),
            ],
        };
        for max in [1, 64, 1000, COMPACT_LT_BLOCK, 1 << 20] {
            for (skip, tails) in [(0, false), (1, false)] {
                let whole = chunk_and_generate_skipping(&all, max, skip, tails, true, lt_table)
                    .expect("whole");
                let split =
                    chunk_and_generate_segmented(&segmented, max, skip, tails, true, lt_table)
                        .expect("segmented");
                assert_eq!(words(&whole), words(&split), "max {max} skip {skip}");
            }
        }
    }

    /// Chunked from its segments, a list gives the tables its concatenation
    /// gives: every split of the segments (empty ones too), chunk sizes that
    /// cut inside and across them, with and without chunks streamed ahead
    /// (tails or whole lists), optional or not, and an empty list.
    #[test]
    fn a_segmented_list_chunks_as_its_concatenation() {
        let all: Vec<u64> = (1..=37).collect();
        let layouts: [&[usize]; 4] = [&[37], &[0, 10, 0, 27], &[5, 5, 5, 22], &[1, 36, 0]];
        for layout in layouts {
            let mut parts = Vec::new();
            let mut at = 0;
            for &n in layout {
                parts.push(Part::Ops(&all[at..at + n]));
                at += n;
            }
            let segmented = Segmented { parts };
            for max in [1, 4, 5, 10, 37, 100] {
                for (skip, tails) in [(0, false), (2, true), (2, false)] {
                    for optional in [true, false] {
                        // With `tails`, the list is what is left past the
                        // streamed chunks: the same list either way here.
                        let whole =
                            chunk_and_generate_skipping(&all, max, skip, tails, optional, table_of);
                        let split = chunk_and_generate_segmented(
                            &segmented, max, skip, tails, optional, table_of,
                        );
                        match (whole, split) {
                            (Ok(a), Ok(b)) => assert_eq!(
                                words(&a),
                                words(&b),
                                "{layout:?} max {max} skip {skip} tails {tails} optional {optional}"
                            ),
                            (Err(_), Err(_)) => {}
                            (a, b) => panic!(
                                "{layout:?} max {max} skip {skip}: {:?} vs {:?}",
                                a.is_ok(),
                                b.is_ok()
                            ),
                        }
                    }
                }
            }
        }
        let empty: Segmented<'_, u64> = Segmented {
            parts: vec![Part::Ops(&[]), Part::Ops(&[])],
        };
        for optional in [true, false] {
            let a = chunk_and_generate_skipping(&[] as &[u64], 4, 0, false, optional, table_of)
                .expect("whole");
            let b = chunk_and_generate_segmented(&empty, 4, 0, false, optional, table_of)
                .expect("segmented");
            assert_eq!(words(&a), words(&b), "empty, optional {optional}");
        }
    }
}

#[cfg(all(test, feature = "parallel"))]
mod cut_tests {
    use super::cut_padding_tests::is_today_without_its_padding_tables;
    use super::{
        BlockVec, CutPadding, Error, GoldilocksExtension, GoldilocksField, KeccakOperation,
        TraceForm, cut_tables, ecdas, ecsm, keccak,
    };
    use stark::lookup::BusInteraction;
    use stark::trace::TraceTable;

    type Table = TraceTable<GoldilocksField, GoldilocksExtension>;

    /// A table's main trace as words, row-major, whether it is held packed or wide.
    fn words(table: &Table) -> Vec<u64> {
        match table.narrow_main() {
            Some(packed) => {
                let columns: Vec<Vec<u64>> = (0..packed.cols()).map(|c| packed.column(c)).collect();
                (0..packed.rows())
                    .flat_map(|r| columns.iter().map(move |column| column[r]))
                    .collect()
            }
            None => {
                let main = &table.main_table;
                (0..main.height)
                    .flat_map(|r| (0..main.width).map(move |c| *main.get(r, c).value()))
                    .collect()
            }
        }
    }

    /// Distinct bytes a value `i` and a field `f`, so a row in the wrong place differs.
    fn bytes<const N: usize>(i: usize, f: u64) -> [u8; N] {
        std::array::from_fn(|b| {
            ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ f.wrapping_mul(31) ^ b as u64)
                as u8
        })
    }

    /// In-range carries (the generators' debug checks read them).
    fn carries(i: usize) -> [i64; 64] {
        std::array::from_fn(|k| ((i + k) % 7) as i64 - 3)
    }

    fn keccak_ops(n: usize) -> Vec<KeccakOperation> {
        (0..n)
            .map(|i| KeccakOperation {
                timestamp: 4 * i as u64 + 1,
                state_addr: 0x1000 + 0x100 * i as u64,
                input: std::array::from_fn(|l| (i as u64 + 1).wrapping_mul(0x9e37_79b9) ^ l as u64),
                output: std::array::from_fn(|l| {
                    (i as u64 + 7).wrapping_mul(0xc2b2_ae3d) ^ l as u64
                }),
                sponge: None,
            })
            .collect()
    }

    fn ecdas_step(i: usize) -> ::ecsm::EcdasStep {
        ::ecsm::EcdasStep {
            x_a: bytes(i, 1),
            y_a: bytes(i, 2),
            x_g: bytes(i, 3),
            y_g: bytes(i, 4),
            round: (i % 256) as u8,
            op: (i % 2) as u8,
            next_op: ((i + 1) % 2) as u8,
            lambda: bytes(i, 5),
            x_r: bytes(i, 6),
            y_r: bytes(i, 7),
            q0: bytes(i, 8),
            q1: bytes(i, 9),
            q2: bytes(i, 10),
            c0: carries(i),
            c1: carries(i + 1),
            c2: carries(i + 2),
        }
    }

    fn ecdas_ops(n: usize) -> Vec<ecdas::EcdasOperation> {
        (0..n)
            .map(|i| ecdas::EcdasOperation {
                timestamp: 4 * i as u64 + 3,
                step: ecdas_step(i),
            })
            .collect()
    }

    fn ecsm_ops(n: usize) -> Vec<ecsm::EcsmOperation> {
        (0..n)
            .map(|i| ecsm::EcsmOperation {
                timestamp: 4 * i as u64 + 2,
                addr_xg: 0x2000 + 0x40 * i as u64,
                addr_k: 0x3000 + 0x40 * i as u64,
                addr_xr: 0x4000 + 0x40 * i as u64,
                witness: ::ecsm::EcsmWitness {
                    x_g: bytes(i, 11),
                    y_g: bytes(i, 12),
                    k: bytes(i, 13),
                    x2: bytes(i, 14),
                    q0: bytes(i, 15),
                    c0: carries(i),
                    q1: bytes(i, 16),
                    c1: carries(i + 3),
                    x_g_sub_p: bytes(i, 17),
                    k_sub_n: bytes(i, 18),
                    x_r_sub_p: bytes(i, 19),
                    len_k: (i % 256) as u8,
                    x_r: bytes(i, 20),
                    y_r: bytes(i, 21),
                    steps: Vec::new(),
                },
            })
            .collect()
    }

    /// `cut_tables` against the block's split of the whole wide table, for one
    /// family: every op count around the cut sizes, every cut size from one row
    /// to past the whole table, built wide, packed after the build, and
    /// written packed. With the whole run padded, the same tables, word for
    /// word, in the same order; cut at the last real row, those tables without
    /// the ones of padding rows alone, which carry nothing on the family's
    /// bus `interactions`.
    fn cuts_are_the_split<T: Clone + Sync>(
        name: &str,
        ops: impl Fn(usize) -> Vec<T>,
        whole: impl Fn(&[T]) -> Table,
        written_packed: fn(TraceForm) -> bool,
        rows_as: impl Fn(&[T], usize, TraceForm) -> Table + Send + Sync + Copy,
        interactions: &[BusInteraction],
    ) {
        let whole_run = CutPadding::WholeRun;
        let mut left_out = 0usize;
        for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 33, 64, 65] {
            let ops = ops(n);
            // The ops in one block, and in blocks of three that cuts straddle.
            let one = BlockVec::from_vec(ops.clone());
            let mut threes = BlockVec::new(3);
            threes.extend(ops.iter().cloned());
            for log2 in 0..=7 {
                let rows = 1usize << log2;
                let split = crate::block_whir::split_rows(whole(&ops), rows);
                for (pack, form, blocks) in [
                    (false, TraceForm::Wide, &one),
                    (true, TraceForm::Wide, &threes),
                    (true, TraceForm::Narrow, &one),
                    (true, TraceForm::Narrow, &threes),
                ] {
                    let cut =
                        cut_tables(blocks, rows, whole_run, pack, form, written_packed, rows_as)
                            .expect("the cuts");
                    assert_eq!(
                        cut.len(),
                        split.len(),
                        "{name} n {n} rows {rows}: table count"
                    );
                    for (k, (got, want)) in cut.iter().zip(&split).enumerate() {
                        assert_eq!(
                            got.num_rows(),
                            want.num_rows(),
                            "{name} n {n} rows {rows} cut {k}: height"
                        );
                        assert_eq!(
                            got.narrow_main().is_some(),
                            pack,
                            "{name} n {n} rows {rows} cut {k}: packed"
                        );
                        assert!(
                            words(got) == words(want),
                            "{name} n {n} rows {rows} cut {k} (pack {pack}, {form:?}): words"
                        );
                    }
                    let last = cut_tables(
                        blocks,
                        rows,
                        CutPadding::LastTable,
                        pack,
                        form,
                        written_packed,
                        rows_as,
                    )
                    .expect("the cuts");
                    assert_eq!(
                        last.len(),
                        CutPadding::LastTable.tables(n, rows),
                        "{name} n {n} rows {rows}: tables with a real row"
                    );
                    is_today_without_its_padding_tables(&last, &cut, interactions).unwrap_or_else(
                        |e| panic!("{name} n {n} rows {rows} (pack {pack}, {form:?}): {e}"),
                    );
                    left_out += cut.len() - last.len();
                }
            }
        }
        assert!(
            left_out > 0,
            "{name}: no table of padding rows alone was left out"
        );
        for padding in [whole_run, CutPadding::LastTable] {
            // No ops, no table, as the whole build's `generate_optional`.
            assert!(
                cut_tables(
                    &BlockVec::from_vec(ops(0)),
                    4,
                    padding,
                    true,
                    TraceForm::Narrow,
                    written_packed,
                    rows_as
                )
                .expect("no cuts")
                .is_empty()
            );
            // A cut that is not a power of two is refused, not split some other way.
            assert!(matches!(
                cut_tables(
                    &BlockVec::from_vec(ops(9)),
                    6,
                    padding,
                    true,
                    TraceForm::Narrow,
                    written_packed,
                    rows_as
                ),
                Err(Error::Prover(_))
            ));
        }
    }

    #[test]
    fn keccak_cuts_are_the_split_of_the_whole_table() {
        cuts_are_the_split(
            "KECCAK",
            keccak_ops,
            keccak::generate_keccak_trace,
            keccak::rows_written_packed,
            keccak::generate_keccak_rows_as,
            &keccak::bus_interactions(),
        );
    }

    #[test]
    fn ecsm_cuts_are_the_split_of_the_whole_table() {
        cuts_are_the_split(
            "ECSM",
            ecsm_ops,
            ecsm::generate_ecsm_trace,
            ecsm::rows_written_packed,
            ecsm::generate_ecsm_rows_as,
            &ecsm::bus_interactions(),
        );
    }

    /// Phase 4 counts a compact ECDAS row's lookups as the op's.
    #[test]
    fn compact_ecdas_rows_count_the_ops_lookups() {
        let wide = ecdas_ops(37);
        let compact: Vec<ecdas::CompactEcdasOp> =
            wide.iter().map(ecdas::CompactEcdasOp::from_op).collect();
        let mut want = Vec::new();
        for op in &wide {
            super::ecdas_lookups(op, &mut want);
        }
        assert!(!want.is_empty());
        assert_eq!(super::collect_bitwise_from_compact_ecdas(&compact), want);
    }

    #[test]
    fn ecdas_cuts_are_the_split_of_the_whole_table() {
        cuts_are_the_split(
            "ECDAS",
            ecdas_ops,
            ecdas::generate_ecdas_trace,
            ecdas::rows_written_packed,
            ecdas::generate_ecdas_rows_as,
            &ecdas::bus_interactions(),
        );
    }
}

#[cfg(test)]
mod ecrec_ops_tests {
    use super::{CpuOperation, MemoryState, RegisterState, collect_ecrec_ops};

    /// ★ The walk refuses an inversion of zero by name, as the executor does
    /// (it never holds one in a run), before the call reads or writes
    /// anything: `test_fp381_inverse_zero`'s run up to its FP381 ECALL,
    /// walked under the word memory format, then that ECALL (decoded from the
    /// ELF, inverting `Y = p`) gives the call's error, and the call's own
    /// accesses are as they were: x10–x13 keep their values and stamps, and
    /// all six words of D, X and Y theirs. (The ECALL row's own reads, x17
    /// and the PC, come before the call is dispatched; they are not the
    /// call's.)
    #[test]
    fn the_walk_refuses_an_inversion_of_zero_by_name() {
        use crate::tables::fused_memory::MemoryFormat;
        use executor::fp381::{FP381_SYSCALL_NUMBER, P};
        use executor::vm::instruction::decoding::Instruction;
        use executor::vm::logs::Log;
        let program =
            executor::elf::Elf::load(&crate::test_utils::asm_elf_bytes("test_fp381_inverse_zero"))
                .expect("the ELF loads");
        // The run a cycle at a time, up to the ECALL the executor refuses.
        let mut executor =
            executor::vm::execution::Executor::new(&program, Vec::new()).expect("the executor");
        let mut logs: Vec<Log> = Vec::new();
        let refusal = loop {
            match executor.resume_with_limit(1) {
                Ok(Some(window)) => logs.extend_from_slice(window),
                Ok(None) => panic!("the run reached its halt"),
                Err(e) => break format!("{e:?}"),
            }
        };
        assert!(refusal.contains("InverseOfZero"), "{refusal}");
        let ecall_pc = logs.last().expect("cycles before the call").next_pc;
        assert!(matches!(
            executor.instructions.get(ecall_pc),
            Some(Instruction::EcallEbreak)
        ));
        // The ECALL's log as a run that made it would hold it.
        logs.push(Log {
            current_pc: ecall_pc,
            next_pc: ecall_pc + 4,
            src1_val: FP381_SYSCALL_NUMBER,
            src2_val: 0,
            dst_val: 0,
        });
        let artifacts = super::DecodeArtifacts::from_elf(&program).expect("the decode artifacts");
        let cpu_ops =
            super::collect_cpu_ops_from(&logs, &artifacts.decode, 0).expect("the CPU ops");
        let (before, ecall) = cpu_ops.split_at(cpu_ops.len() - 1);
        let format = crate::block_whir::BlockFormat::production().with_memory(MemoryFormat::Words);
        let walk = |ops: &[CpuOperation],
                    memory_state: &mut MemoryState,
                    register_state: &mut RegisterState| {
            let mut out = super::WalkOutputs::with_capacity(ops.len(), format.memw_aligned);
            out.memw.registers = format.registers;
            out.memw.memory = format.memory;
            super::collect_ops_from_cpu_into(
                ops,
                &artifacts.decode,
                memory_state,
                register_state,
                &mut out,
                true,
            )
        };
        let image = super::build_initial_image(&program, &[]);
        let mut memory_state = MemoryState::from_image(&image);
        let mut register_state = RegisterState::from_init(
            &crate::tables::register::register_init_from_entry_point(program.entry_point),
        );
        walk(before, &mut memory_state, &mut register_state).expect("the cycles before the call");
        assert_eq!(register_state.read(13).0, 3, "an inversion");
        assert_eq!(
            register_state.read(17).0,
            FP381_SYSCALL_NUMBER,
            "an FP381 call"
        );
        let operands = [10u8, 11, 12].map(|reg| register_state.read(reg).0);
        // The call's registers and its operands' words, each word's value and
        // its bytes' stamps.
        let call_state = |memory_state: &mut MemoryState, register_state: &RegisterState| {
            let registers = [10u8, 11, 12, 13].map(|reg| register_state.read(reg));
            let words: Vec<(u64, [u64; 8])> = operands
                .iter()
                .flat_map(|&base| (0..6u64).map(move |i| base + 8 * i))
                .map(|addr| {
                    let (bytes, stamps) = memory_state.read_bytes(addr, 8);
                    let value = bytes
                        .iter()
                        .rev()
                        .fold(0u64, |v, &b| (v << 8) | u64::from(b));
                    (value, stamps)
                })
                .collect();
            (registers, words)
        };
        let held = call_state(&mut memory_state, &register_state);
        let values: Vec<u64> = held.1.iter().map(|&(value, _)| value).collect();
        let x = [1, 0, 0, 0, 0, 0];
        assert_eq!(
            values,
            [[7u64; 6], x, P].concat(),
            "D, X and Y as the ELF holds them"
        );
        let why = match walk(ecall, &mut memory_state, &mut register_state) {
            Err(crate::Error::Prover(why)) => why,
            Err(e) => panic!("another refusal: {e:?}"),
            Ok(()) => panic!("an inversion of zero was walked"),
        };
        assert_eq!(
            why,
            format!(
                "the FP381 call at timestamp {}: field inversion requires a nonzero residue",
                ecall[0].timestamp
            )
        );
        let after = call_state(&mut memory_state, &register_state);
        assert_eq!(after.0, held.0, "x10–x13: values and stamps");
        for (i, (now, was)) in after.1.iter().zip(&held.1).enumerate() {
            assert_eq!(
                now,
                was,
                "{} word {}: value and stamps",
                ["D", "X", "Y"][i / 6],
                i % 6
            );
        }
    }

    /// An ECREC call's ECDAS rows are its witness's first chain at `T`, second chain
    /// at `T + 1` and final addition at `T + 2`; the ECREC op keeps none. Its MEMW
    /// ops are the 25 the table sends (four register reads, eight signature reads,
    /// four hash reads, nine output writes), and the written bytes are the key
    /// big-endian, then status 0.
    #[test]
    fn an_ecrec_calls_rows_are_keyed_at_t_t1_t2() {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len() / 2)
                .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
                .collect()
        };
        let sig: Vec<u8> = hex(concat!(
            "3284bae4a1b693dfbe8ac67400e4891f3b53681c5159a315561051f3d2c57139",
            "97d4b2f2f728a54ed562a12237f6b11d32d626e7fcc24c3470b0729e095bd057"
        ));
        let msg = hex("c0ffee0011223344556677889900aabbccddeeff00112233445566778899aabb");
        let key = hex(concat!(
            "8733750fdf82edb525a2c9f9d201ad1b26e163b8093f3c8f6eb83377d157edb2",
            "ce023840e38085bfcf2b27bd66be6a877f0ec281b073ca0f9ab31cfc0733b62a"
        ));
        let (addr_out, addr_sig, addr_msg) = (0x1000u64, 0x2000u64, 0x3000u64);
        let mut memory_state = MemoryState::new();
        let mut register_state = RegisterState::new(0);
        register_state.write(10, addr_out, 1);
        register_state.write(11, addr_sig, 1);
        register_state.write(12, addr_msg, 1);
        register_state.write(13, 0, 1);
        for (base, bytes) in [(addr_sig, &sig), (addr_msg, &msg)] {
            for (i, chunk) in bytes.chunks_exact(8).enumerate() {
                let dword = u64::from_le_bytes(chunk.try_into().unwrap());
                memory_state.write_bytes(base + 8 * i as u64, dword, 8, 1);
            }
        }
        let t = 400;
        let decode = crate::tables::types::DecodeEntry::default();
        let op = CpuOperation {
            timestamp: t,
            ..Default::default()
        };
        let (memw, ecrec_op, ecdas_ops) = collect_ecrec_ops(
            super::CpuOp::new(&decode, &op),
            &mut memory_state,
            &mut register_state,
            false.into(),
        )
        .expect("the operands are held");
        assert_eq!(memw.len(), 25);
        let w = &ecrec_op.witness;
        assert!(w.ok && w.chain1.is_empty() && w.chain2.is_empty() && w.add.is_none());
        let fresh =
            ::ecsm::compute_ecrec_witness(&sig.try_into().unwrap(), &msg.try_into().unwrap(), 0);
        let (n1, n2) = (fresh.chain1.len(), fresh.chain2.len());
        assert_eq!(ecdas_ops.len(), n1 + n2 + 1);
        assert!(ecdas_ops[..n1].iter().all(|o| o.timestamp == t));
        assert!(ecdas_ops[n1..n1 + n2].iter().all(|o| o.timestamp == t + 1));
        assert_eq!(ecdas_ops[n1 + n2].timestamp, t + 2);
        assert_eq!(
            format!("{:?}", ecdas_ops[n1 + n2].step),
            format!("{:?}", fresh.add.unwrap())
        );
        let written: Vec<u8> = (0..9)
            .flat_map(|i| {
                memory_state
                    .read_bytes(addr_out + 8 * i, 8)
                    .0
                    .iter()
                    .map(|&b| b as u8)
                    .collect::<Vec<u8>>()
            })
            .collect();
        assert_eq!(&written[..64], &key[..]);
        assert_eq!(&written[64..], &[0u8; 8]);
    }
}

#[cfg(test)]
mod ecsm_steps_tests {
    use super::{
        CpuOperation, GoldilocksExtension, GoldilocksField, MemoryState, RegisterState,
        collect_ecsm_ops, ecdas, ecsm,
    };
    use stark::trace::TraceTable;

    /// A table's main trace as words, row-major.
    fn words(table: &TraceTable<GoldilocksField, GoldilocksExtension>) -> Vec<u64> {
        let main = &table.main_table;
        (0..main.height)
            .flat_map(|r| (0..main.width).map(move |c| *main.get(r, c).value()))
            .collect()
    }

    /// An ECSM call's ECDAS rows are its witness's steps, moved out of the ECSM
    /// op: the ECDAS table of the ops the builder collects is the table of the
    /// steps a fresh witness computes, the ECSM table is the fresh witness's,
    /// and the ECSM op keeps no steps.
    #[test]
    fn an_ecsm_calls_ecdas_rows_are_its_witness_steps() {
        let mut gx = [
            0x79, 0xBE, 0x66, 0x7E, 0xF9, 0xDC, 0xBB, 0xAC, 0x55, 0xA0, 0x62, 0x95, 0xCE, 0x87,
            0x0B, 0x07, 0x02, 0x9B, 0xFC, 0xDB, 0x2D, 0xCE, 0x28, 0xD9, 0x59, 0xF2, 0x81, 0x5B,
            0x16, 0xF8, 0x17, 0x98,
        ];
        gx.reverse();
        let mut big = [0xA5u8; 32];
        big[31] = 0x7F;
        let scalars: Vec<[u8; 32]> = [1u64, 2, 5, 0xFFFF, 1_000_003]
            .iter()
            .map(|v| {
                let mut k = [0u8; 32];
                k[..8].copy_from_slice(&v.to_le_bytes());
                k
            })
            .chain([big])
            .collect();
        let (addr_xr, addr_xg, addr_k) = (0x1000u64, 0x2000u64, 0x3000u64);
        for (i, k) in scalars.iter().enumerate() {
            let mut memory_state = MemoryState::new();
            let mut register_state = RegisterState::new(0);
            register_state.write(10, addr_xr, 1);
            register_state.write(11, addr_xg, 1);
            register_state.write(12, addr_k, 1);
            for d in 0..4 {
                let dword = |bytes: &[u8; 32]| {
                    u64::from_le_bytes(bytes[8 * d..8 * d + 8].try_into().expect("8 bytes"))
                };
                memory_state.write_bytes(addr_xg + 8 * d as u64, dword(&gx), 8, 1);
                memory_state.write_bytes(addr_k + 8 * d as u64, dword(k), 8, 1);
            }
            let t = 100 + 10 * i as u64;
            let decode = crate::tables::types::DecodeEntry::default();
            let op = CpuOperation {
                timestamp: t,
                ..Default::default()
            };
            let (_, ecsm_op, ecdas_ops) = collect_ecsm_ops(
                super::CpuOp::new(&decode, &op),
                &mut memory_state,
                &mut register_state,
            )
            .expect("the operands are held");
            let fresh = ::ecsm::compute_witness(k, &gx).expect("a valid scalar and point");
            assert!(ecsm_op.witness.steps.is_empty(), "scalar {i}: steps kept");
            assert_eq!(ecdas_ops.len(), fresh.steps.len(), "scalar {i}");
            let want: Vec<ecdas::EcdasOperation> = fresh
                .steps
                .iter()
                .cloned()
                .map(|step| ecdas::EcdasOperation { timestamp: t, step })
                .collect();
            assert_eq!(
                words(&ecdas::generate_ecdas_trace(&ecdas_ops)),
                words(&ecdas::generate_ecdas_trace(&want)),
                "scalar {i}: ECDAS rows"
            );
            let whole = ecsm::EcsmOperation {
                timestamp: t,
                addr_xg,
                addr_k,
                addr_xr,
                witness: fresh,
            };
            assert_eq!(
                words(&ecsm::generate_ecsm_trace(&[ecsm_op])),
                words(&ecsm::generate_ecsm_trace(&[whole])),
                "scalar {i}: ECSM row"
            );
        }
    }
}
