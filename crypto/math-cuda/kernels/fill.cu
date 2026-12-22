// A table's columns filled on the card from the records its rows come from,
// instead of filled packed on the host and widened here (`widen_narrow_col_major`
// in arith.cu): CPU from the executor's logs and the program's decode table,
// SHIFT from its ops, KECCAK_RND from its keccak operations.
//
// Each kernel writes exactly the words the prover's host fill writes for the
// same rows (`prover/src/tables/{cpu,shift,keccak_rnd}.rs`), every one
// canonical as `FE::from(u64)` makes it, column-major (`out[col * height + row]`):
// the layout a table's run of columns has in the multilinear prover's resident
// store, which is the layout the widen writes. A kernel covers every row of the
// table, the padding rows included, so its output needs no zeroing.
//
// The records are the `#[repr(C)]` structs of `src/fill.rs`, field for field;
// the static_asserts below and the const asserts there pin both sides.

#include <cstddef>
#include <cstdint>

#include "ext3_inv.cuh"
#include "goldilocks.cuh"

// ---------------------------------------------------------------------------
// The records
// ---------------------------------------------------------------------------

// The executor's log of one cycle (`executor/src/vm/logs.rs`).
struct LogC {
    uint64_t current_pc;
    uint64_t next_pc;
    uint64_t src1_val;
    uint64_t src2_val;
    uint64_t dst_val;
};
static_assert(sizeof(LogC) == 40, "LogC is 40 bytes");
static_assert(offsetof(LogC, dst_val) == 32, "LogC field order");

// One CPU row's register slots under the register format that checks a CPU
// row's register accesses in the row itself (`cpu.rs`, `CpuSide`): the
// previous timestamps of rs1, rs2 and rd, then rd's old value (low, high).
struct CpuSideC {
    uint32_t prev_ts[3];
    uint32_t old_rd[2];
};
static_assert(sizeof(CpuSideC) == 20, "CpuSideC is 20 bytes");
static_assert(offsetof(CpuSideC, old_rd) == 12, "CpuSideC field order");

// One DECODE row (`types.rs`, `DecodeEntry`): the pc, the extended immediate,
// then `ShrunkDecode`'s fields as bytes (flags 0 or 1).
struct DecodeEntryC {
    uint64_t pc;
    uint64_t imm;
    uint8_t read_register1;
    uint8_t read_register2;
    uint8_t write_register;
    uint8_t word_instr;
    uint8_t alu;
    uint8_t add;
    uint8_t sub;
    uint8_t memory;
    uint8_t branch;
    uint8_t ecall;
    uint8_t rs1;
    uint8_t rs2;
    uint8_t rd;
    uint8_t half_instruction_length;
    uint8_t alu_flags;
    uint8_t mem_flags;
};
static_assert(sizeof(DecodeEntryC) == 32, "DecodeEntryC is 32 bytes");
static_assert(offsetof(DecodeEntryC, read_register1) == 16, "DecodeEntryC field order");
static_assert(offsetof(DecodeEntryC, mem_flags) == 31, "DecodeEntryC field order");

// A run of pcs 4 apart (`decode.rs`, `DecodeTable::runs`): pc `first_pc + 4k`
// is DECODE row `row + k` for `k < len`. The runs are ascending and disjoint.
struct DecodeRunC {
    uint64_t first_pc;
    uint32_t row;
    uint32_t len;
};
static_assert(sizeof(DecodeRunC) == 16, "DecodeRunC is 16 bytes");
static_assert(offsetof(DecodeRunC, len) == 12, "DecodeRunC field order");

// One keccak permutation call (`keccak_rnd.rs`, `KeccakRoundOperation`): its 24
// rows are the rounds from `input`. `output` is carried, not read.
struct KeccakOpC {
    uint64_t timestamp;
    uint64_t input[25];
    uint64_t output[25];
};
static_assert(sizeof(KeccakOpC) == 408, "KeccakOpC is 408 bytes");
static_assert(offsetof(KeccakOpC, output) == 208, "KeccakOpC field order");

// The same call as a table held as its records carries it
// (`multilinear::records::KeccakRndOp`): the fields its rows read, no output.
struct KeccakOpInC {
    uint64_t timestamp;
    uint64_t input[25];
};
static_assert(sizeof(KeccakOpInC) == 208, "KeccakOpInC is 208 bytes");
static_assert(offsetof(KeccakOpInC, input) == 8, "KeccakOpInC field order");

// One SHIFT op (`shift.rs`, `ShiftOperation`): the full shift amount, the input
// as four 16-bit halves, the amount's low byte, and flags 0 or 1.
struct ShiftOpC {
    uint64_t shift_amount;
    uint16_t in_halves[4];
    uint8_t shift;
    uint8_t direction;
    uint8_t is_signed;
    uint8_t word_instr;
};
static_assert(sizeof(ShiftOpC) == 24, "ShiftOpC is 24 bytes");
static_assert(offsetof(ShiftOpC, in_halves) == 8, "ShiftOpC field order");
static_assert(offsetof(ShiftOpC, word_instr) == 19, "ShiftOpC field order");

// ---------------------------------------------------------------------------
// The setters (`types.rs`, `VmTable`)
// ---------------------------------------------------------------------------

namespace fill {

// One row's cells: column `col` at `out[col * height + row]`.
struct RowWriter {
    uint64_t *out;
    uint64_t height;
    uint64_t row;

    // `set_u64` (and `set_bool` / `set_byte` / `set_half` / `set_word`): one
    // canonical word.
    __device__ __forceinline__ void word(uint32_t col, uint64_t v) const {
        out[(uint64_t)col * height + row] = goldilocks::canonical(v);
    }
    // `set_dword_wl`: the low and high 32-bit words.
    __device__ __forceinline__ void dword_wl(uint32_t col, uint64_t v) const {
        word(col, v & 0xFFFFFFFFull);
        word(col + 1, v >> 32);
    }
    // `set_dword_hl`: four 16-bit halves, low first.
    __device__ __forceinline__ void dword_hl(uint32_t col, uint64_t v) const {
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) word(col + i, (v >> (16 * i)) & 0xFFFFull);
    }
    // `set_dword_bl`: eight bytes, low first.
    __device__ __forceinline__ void dword_bl(uint32_t col, uint64_t v) const {
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) word(col + i, (v >> (8 * i)) & 0xFFull);
    }
    // Columns `[first, end)` zero: a padding row's.
    __device__ __forceinline__ void zeros(uint32_t first, uint32_t end) const {
        for (uint32_t c = first; c < end; ++c) out[(uint64_t)c * height + row] = 0;
    }
};

}  // namespace fill

// ---------------------------------------------------------------------------
// SHIFT (`shift.rs`, `generate_shift_trace_segments_as` and
// `ShiftOperation::compute_aux`)
// ---------------------------------------------------------------------------

namespace shift_cols {
constexpr uint32_t IN_0 = 0;  // 4 columns
constexpr uint32_t SHIFT_AMOUNT = 4;
constexpr uint32_t DIRECTION = 5;
constexpr uint32_t SIGNED = 6;
constexpr uint32_t WORD_INSTR = 7;
constexpr uint32_t OUT_0 = 8;  // 2 columns
constexpr uint32_t IS_NEGATIVE = 10;
constexpr uint32_t BIT_SHIFT = 11;
constexpr uint32_t ZBS = 12;
constexpr uint32_t X_0 = 13;  // 5 columns
constexpr uint32_t Y_0 = 18;  // 4 columns
constexpr uint32_t LIMB_SHIFT_RAW_0 = 22;  // 3 columns
constexpr uint32_t MU = 25;
constexpr uint32_t SHIFT_B1 = 26;
constexpr uint32_t SHIFT_H1 = 27;
constexpr uint32_t SHIFT_HIGH = 28;
constexpr uint32_t NUM_COLUMNS = 29;
}  // namespace shift_cols

// Rows `[0, n)` from `ops`, rows `[n, height)` padding (ZBS 1, every other
// column zero). One thread a row.
extern "C" __global__ void fill_shift(const ShiftOpC *ops, uint64_t n, uint64_t height,
                                      uint64_t *out) {
    namespace c = shift_cols;
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;
    const fill::RowWriter w{out, height, row};
    if (row >= n) {
        w.zeros(0, c::NUM_COLUMNS);
        w.word(c::ZBS, 1);
        return;
    }
    const ShiftOpC op = ops[row];
    const bool left = op.direction == 0;
    const bool right = !left;
    const bool is_negative = op.is_signed != 0 && ((op.in_halves[3] >> 15) & 1) == 1;
    const uint16_t extension = is_negative ? 0xFFFF : 0;
    const uint8_t bit_shift =
        left ? (uint8_t)(op.shift & 15) : (uint8_t)((uint16_t)(256 - (uint16_t)op.shift) & 15);
    const bool zbs = bit_shift == 0;
    // `hwsl`: (half << z) & 0xFFFF; `hwslc`: half >> (16 - z), 0 at z = 0.
    uint16_t x[5] = {0, 0, 0, 0, 0};
    uint16_t y[4] = {0, 0, 0, 0};
    if (zbs) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (left) {
                x[i] = op.in_halves[i];
            } else {
                y[i] = op.in_halves[i];
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = (uint16_t)((uint32_t)op.in_halves[i] << bit_shift);
            y[i] = (uint16_t)(op.in_halves[i] >> (16 - bit_shift));
        }
        x[4] = (uint16_t)((uint32_t)extension << bit_shift);
    }
    // `limb_shift`: one-hot of (shift >> 4) & mask.
    const int limb = op.word_instr != 0 ? ((op.shift >> 4) & 1) : ((op.shift >> 4) & 3);
    // `compute_shifted`, 16-bit wrapping sums.
    uint16_t shifted[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t v = 0;
        if (left && limb <= i) {
            const int k = i - limb;
            v = (uint16_t)(v + (k == 0 ? x[0] : (uint16_t)(x[k] + y[k - 1])));
        }
        if (right) {
            if (limb <= 3 - i) {
                const int k = i + limb;
                v = (uint16_t)(v + (uint16_t)(y[k] + x[k + 1]));
            } else {
                v = (uint16_t)(v + extension);
            }
        }
        shifted[i] = v;
    }
    w.dword_hl(c::IN_0, (uint64_t)op.in_halves[0] | (uint64_t)op.in_halves[1] << 16 |
                            (uint64_t)op.in_halves[2] << 32 | (uint64_t)op.in_halves[3] << 48);
    w.word(c::SHIFT_AMOUNT, op.shift);
    w.word(c::SHIFT_B1, (op.shift_amount >> 8) & 0xFFull);
    w.word(c::SHIFT_H1, (op.shift_amount >> 16) & 0xFFFFull);
    w.word(c::SHIFT_HIGH, op.shift_amount >> 32);
    w.word(c::DIRECTION, op.direction != 0);
    w.word(c::SIGNED, op.is_signed != 0);
    w.word(c::WORD_INSTR, op.word_instr != 0);
    w.word(c::OUT_0, (uint64_t)shifted[0] | (uint64_t)shifted[1] << 16);
    w.word(c::OUT_0 + 1, (uint64_t)shifted[2] | (uint64_t)shifted[3] << 16);
    w.word(c::IS_NEGATIVE, is_negative);
    w.word(c::BIT_SHIFT, bit_shift);
    w.word(c::ZBS, zbs);
#pragma unroll
    for (int i = 0; i < 5; ++i) w.word(c::X_0 + i, x[i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) w.word(c::Y_0 + i, y[i]);
#pragma unroll
    for (int i = 0; i < 3; ++i) w.word(c::LIMB_SHIFT_RAW_0 + i, limb == i);
    w.word(c::MU, 1);
}

// ---------------------------------------------------------------------------
// CPU (`cpu.rs`, `CpuOperation::from_log` then `fill_cpu_rows`)
// ---------------------------------------------------------------------------

namespace cpu_cols {
constexpr uint32_t TIMESTAMP = 0;
constexpr uint32_t PC_0 = 1;
constexpr uint32_t RS1 = 3;
constexpr uint32_t RS2 = 4;
constexpr uint32_t RD = 5;
constexpr uint32_t READ_REGISTER1 = 6;
constexpr uint32_t READ_REGISTER2 = 7;
constexpr uint32_t WRITE_REGISTER = 8;
constexpr uint32_t IMM_0 = 9;
constexpr uint32_t HALF_INSTRUCTION_LENGTH = 11;
constexpr uint32_t WORD_INSTR = 12;
constexpr uint32_t ALU = 13;
constexpr uint32_t ALU_FLAGS = 14;
constexpr uint32_t ADD = 15;
constexpr uint32_t SUB = 16;
constexpr uint32_t MEMORY = 17;
constexpr uint32_t MEM_FLAGS = 18;
constexpr uint32_t BRANCH = 19;
constexpr uint32_t ECALL = 20;
constexpr uint32_t NEXT_PC_0 = 21;
constexpr uint32_t RVD_0 = 23;
constexpr uint32_t PC_DOUBLE_READ = 25;
constexpr uint32_t RV1_0 = 26;
constexpr uint32_t RV2_0 = 28;
constexpr uint32_t ARG2_0 = 30;
constexpr uint32_t RES_0 = 32;
constexpr uint32_t BRANCH_COND = 36;
constexpr uint32_t NUM_COLUMNS = 37;
// The in-row register format's five (`cpu.rs`, `inrow_cols`): PREV_TS_1,
// PREV_TS_2, PREV_TS_D, OLD_RD_0, OLD_RD_1.
constexpr uint32_t PREV_TS_1 = 37;
constexpr uint32_t OLD_RD_0 = 40;
constexpr uint32_t NUM_COLUMNS_IN_ROW = 42;
}  // namespace cpu_cols

// `alu_op::EQ` / `alu_op::LT` (`types.rs`).
constexpr uint32_t FILL_ALU_EQ = 3;
constexpr uint32_t FILL_ALU_LT = 4;
// The CPU padding rows' pc (`cpu.rs`, `CPU_PADDING_PC`).
constexpr uint64_t FILL_CPU_PADDING_PC = 1;

namespace fill {

// `DecodeTable::row`: the row of the run holding `pc`, or -1. The runs are
// ascending and disjoint, so the only run that can hold `pc` is the last one
// starting at or below it.
__device__ __forceinline__ int64_t decode_row(const DecodeRunC *runs, uint32_t nruns,
                                              uint64_t pc) {
    uint32_t lo = 0, hi = nruns;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (runs[mid].first_pc <= pc) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return -1;
    const DecodeRunC run = runs[lo - 1];
    uint64_t offset = pc - run.first_pc;
    if (offset % 4 != 0 || offset / 4 >= run.len) return -1;
    return (int64_t)run.row + (int64_t)(offset / 4);
}

// `CpuOperation::branch_taken`: `alu_flags = op + 32·signed + 64·invert`.
__device__ __forceinline__ bool branch_taken(uint8_t alu_flags, uint64_t rv1, uint64_t rv2) {
    uint32_t op = alu_flags & 0x1F;
    bool is_signed = (alu_flags >> 5) & 1;
    bool invert = (alu_flags >> 6) & 1;
    bool cmp = false;
    if (op == FILL_ALU_EQ) {
        cmp = rv1 == rv2;
    } else if (op == FILL_ALU_LT) {
        cmp = is_signed ? (int64_t)rv1 < (int64_t)rv2 : rv1 < rv2;
    }
    return cmp != invert;
}

}  // namespace fill

// Rows `[0, n)` from `logs`, each read with its DECODE entry; rows
// `[n, height)` the CPU padding rows. Every row's TIMESTAMP is the table's own
// preprocessed `4·(row + 1)` (`cpu.rs`, `local_timestamp`). A log whose pc has
// no DECODE row counts into `missing` and leaves its row zero: the caller
// refuses the table. With `sides` (the in-row register format's, one a log;
// null otherwise) the table has five more columns: row `r < n` takes side
// record `r` (`cpu.rs`, `generate_cpu_trace_inrow_segments_as`), a padding row
// zeros. One thread a row.
extern "C" __global__ void fill_cpu_from_logs(const LogC *logs, uint64_t n,
                                              const DecodeEntryC *entries,
                                              const DecodeRunC *runs, uint32_t nruns,
                                              uint64_t height, uint64_t *out,
                                              unsigned long long *missing,
                                              const CpuSideC *sides) {
    namespace c = cpu_cols;
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;
    const fill::RowWriter w{out, height, row};
    const uint64_t timestamp = 4 * (row + 1);

    if (row >= n) {
        // pc = next_pc = 1, every flag 0.
        w.zeros(0, sides ? c::NUM_COLUMNS_IN_ROW : c::NUM_COLUMNS);
        w.word(c::TIMESTAMP, timestamp);
        w.word(c::PC_0, FILL_CPU_PADDING_PC);
        w.word(c::NEXT_PC_0, FILL_CPU_PADDING_PC);
        return;
    }

    if (sides) {
        const CpuSideC side = sides[row];
#pragma unroll
        for (uint32_t i = 0; i < 3; ++i) w.word(c::PREV_TS_1 + i, side.prev_ts[i]);
        w.word(c::OLD_RD_0, side.old_rd[0]);
        w.word(c::OLD_RD_0 + 1, side.old_rd[1]);
    }

    const LogC log = logs[row];
    int64_t at = fill::decode_row(runs, nruns, log.current_pc);
    if (at < 0) {
        atomicAdd(missing, 1ull);
        w.zeros(0, sides ? c::NUM_COLUMNS_IN_ROW : c::NUM_COLUMNS);
        return;
    }
    const DecodeEntryC e = entries[at];
    uint64_t length = 2 * (uint64_t)e.half_instruction_length;
    bool word_instr = e.word_instr != 0;

    // `from_log`. A word instruction's row is a CPU32 delegate: its operational
    // columns are zero and its pc advances by the length.
    uint64_t next_pc = e.pc + length;
    uint64_t rv1 = 0, rv2 = 0, arg2 = 0, res = 0, rvd = 0;
    bool branch_cond = false;
    if (!word_instr) {
        // x255 is the pc register (AUIPC / JAL read it through rs1).
        rv1 = e.rs1 == 255 ? log.current_pc : (e.read_register1 ? log.src1_val : 0);
        rv2 = e.read_register2 ? log.src2_val : 0;
        bool jalr = (e.mem_flags & 1) != 0;
        arg2 = e.memory ? e.imm : (e.branch ? rv2 : rv2 + e.imm);
        branch_cond = e.branch && (jalr || fill::branch_taken(e.alu_flags, rv1, rv2));
        if (e.add) {
            res = rv1 + arg2;
        } else if (e.sub) {
            res = rv1 - arg2;
        } else if (e.alu) {
            res = e.branch ? (uint64_t)branch_cond : log.dst_val;
        } else if (e.branch && jalr) {
            // A JAL/JALR row's link, which its `rvd` must equal.
            res = e.pc + length;
        }
        // Under MEMORY, mem_flags bit 0 is the store bit.
        if (e.memory) {
            rvd = jalr ? 0 : log.dst_val;
        } else if (e.branch) {
            rvd = e.pc + length;
        } else {
            rvd = res;
        }
        // An ECALL keeps pc + length (the executor's 0 signals the halt).
        if (!e.ecall && branch_cond) next_pc = log.next_pc;
    }

    // `fill_cpu_rows`.
    bool live = !word_instr;
    w.word(c::TIMESTAMP, timestamp);
    w.dword_wl(c::PC_0, e.pc);
    w.word(c::RS1, live ? e.rs1 : 0);
    w.word(c::RS2, live ? e.rs2 : 0);
    w.word(c::RD, live ? e.rd : 0);
    // x0 is never read or written; x255 is read.
    w.word(c::READ_REGISTER1, live && e.read_register1 && e.rs1 != 0);
    w.word(c::READ_REGISTER2, live && e.read_register2 && e.rs2 != 0);
    w.word(c::WRITE_REGISTER, live && e.write_register && e.rd != 0);
    w.dword_wl(c::IMM_0, live ? e.imm : 0);
    w.word(c::HALF_INSTRUCTION_LENGTH, e.half_instruction_length);
    w.word(c::WORD_INSTR, word_instr);
    w.word(c::ALU, live && e.alu);
    w.word(c::ALU_FLAGS, live ? e.alu_flags : 0);
    w.word(c::ADD, live && e.add);
    w.word(c::SUB, live && e.sub);
    w.word(c::MEMORY, live && e.memory);
    w.word(c::MEM_FLAGS, live ? e.mem_flags : 0);
    w.word(c::BRANCH, live && e.branch);
    w.word(c::ECALL, live && e.ecall);
    w.dword_wl(c::NEXT_PC_0, next_pc);
    w.dword_wl(c::RVD_0, rvd);
    w.dword_wl(c::RV1_0, rv1);
    w.dword_wl(c::RV2_0, rv2);
    w.dword_wl(c::ARG2_0, arg2);
    w.dword_hl(c::RES_0, res);
    w.word(c::BRANCH_COND, branch_cond);
    // The inline pc read's column.
    w.word(c::PC_DOUBLE_READ, live && e.read_register1 && e.rs1 == 255);
}

// ---------------------------------------------------------------------------
// KECCAK_RND (`keccak_rnd.rs`, `generate_keccak_rnd_rows_as` and `fill_op`)
// ---------------------------------------------------------------------------

namespace keccak_cols {
constexpr uint32_t TIMESTAMP_0 = 0;
constexpr uint32_t ROUND = 2;
constexpr uint32_t START = 3;
constexpr uint32_t CXZ = START + 200;
constexpr uint32_t CXZ_LEFT = CXZ + 160;
constexpr uint32_t CXZ_RIGHT = CXZ_LEFT + 40;
constexpr uint32_t DXZ = CXZ_RIGHT + 20;
constexpr uint32_t THETA = DXZ + 40;
constexpr uint32_t ROT_LEFT = THETA + 200;
constexpr uint32_t ROT_RIGHT = ROT_LEFT + 200;
constexpr uint32_t CHI_ANDS = ROT_RIGHT + 200;
constexpr uint32_t CHI = CHI_ANDS + 200;
constexpr uint32_t RC = CHI + 200;
constexpr uint32_t IOTA = RC + 8;
constexpr uint32_t MU = IOTA + 8;
constexpr uint32_t NUM_COLUMNS = MU + 1;
static_assert(NUM_COLUMNS == 1480, "KECCAK_RND has 1,480 columns");
}  // namespace keccak_cols

// The kernel's grid.y: three runs of columns, each a function of the round's
// start state alone. Threads of different sections recompute the state.
//   0: timestamp, round, start, Cxz, Cxz_left, Cxz_right, Dxz   [0, 463)
//   1: theta, rot_left, rot_right                                [463, 1063)
//   2: chi_ands, chi, rc, iota, mu                                [1063, 1480)
constexpr uint32_t FILL_KECCAK_SECTIONS = 3;

__device__ __constant__ uint64_t FILL_KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

// `KECCAK_RHO[x][y]`, indexed by lane `x + 5y`.
__device__ __constant__ uint32_t FILL_KECCAK_RHO[25] = {
    0,  1,  62, 28, 27,  // y = 0: x = 0..4
    36, 44, 6,  55, 20,  // y = 1
    3,  10, 43, 25, 39,  // y = 2
    41, 45, 15, 21, 8,   // y = 3
    18, 2,  61, 56, 14,  // y = 4
};

namespace fill {

__device__ __forceinline__ uint64_t rotl(uint64_t v, uint32_t n) {
    return n == 0 ? v : (v << n) | (v >> (64 - n));
}

// θ's column parities `C[x]` and `D[x] = C[x−1] ⊕ rotl(C[x+1], 1)`.
__device__ __forceinline__ void theta_d(const uint64_t s[25], uint64_t cpar[5],
                                        uint64_t d[5]) {
#pragma unroll
    for (int x = 0; x < 5; ++x) cpar[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20];
#pragma unroll
    for (int x = 0; x < 5; ++x) d[x] = cpar[(x + 4) % 5] ^ rotl(cpar[(x + 1) % 5], 1);
}

// θ applied, then ρ and π: `b[y + 5·((2x + 3y) mod 5)] = rotl(θ[x + 5y], ρ[x][y])`.
__device__ __forceinline__ void rho_pi(uint64_t s[25], const uint64_t d[5], uint64_t b[25]) {
#pragma unroll
    for (int y = 0; y < 5; ++y) {
#pragma unroll
        for (int x = 0; x < 5; ++x) {
            b[y + 5 * ((2 * x + 3 * y) % 5)] = rotl(s[x + 5 * y] ^ d[x], FILL_KECCAK_RHO[x + 5 * y]);
        }
    }
}

// One round of Keccak-f[1600] on `s`.
__device__ __forceinline__ void keccak_round(uint64_t s[25], uint64_t rc) {
    uint64_t cpar[5], d[5], b[25];
    theta_d(s, cpar, d);
    rho_pi(s, d, b);
#pragma unroll
    for (int y = 0; y < 5; ++y) {
#pragma unroll
        for (int x = 0; x < 5; ++x) {
            s[x + 5 * y] = b[x + 5 * y] ^ (~b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
        }
    }
    s[0] ^= rc;
}

// `hwsl` on each halfword of `v` at once: the halfwords shifted left by `n`
// (their low part, `rot_left`) and the bits they carry out (`rot_right`).
__device__ __forceinline__ void halfword_shift(uint64_t v, uint32_t n, uint64_t &left,
                                               uint64_t &right) {
    if (n == 0) {
        left = v;
        right = 0;
        return;
    }
    const uint64_t keep_high = ((0xFFFFull << n) & 0xFFFFull) * 0x0001000100010001ull;
    const uint64_t keep_low = ((1ull << n) - 1) * 0x0001000100010001ull;
    left = (v << n) & keep_high;
    right = (v >> (16 - n)) & keep_low;
}

}  // namespace fill

// Rows `[skip, skip + rows)` of the table `ops` make (24 rows an op, op `k`'s
// round `r` at row `24k + r`), as a table of `rows` rows; rows past the last
// op are zero (μ = 0). An op the slice cuts writes only its rows inside. Grid:
// x a run of rows, one thread a row, so a column's stores coalesce; y the
// column section (`FILL_KECCAK_SECTIONS`). `Op` is either record: the rows
// read its timestamp and input alone.
template <typename Op>
__device__ __forceinline__ void fill_keccak_rnd_rows(const Op *ops, uint32_t nops, uint64_t skip,
                                                     uint64_t rows, uint64_t *out) {
    namespace c = keccak_cols;
    uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const uint32_t section = blockIdx.y;
    const fill::RowWriter w{out, rows, row};
    const uint32_t first_col = section == 0 ? 0 : (section == 1 ? c::THETA : c::CHI_ANDS);
    const uint32_t end_col = section == 0 ? c::THETA : (section == 1 ? c::CHI_ANDS : c::NUM_COLUMNS);

    const uint64_t at = skip + row;
    const uint64_t op = at / 24;
    const uint32_t round = (uint32_t)(at % 24);
    if (op >= nops) {
        w.zeros(first_col, end_col);
        return;
    }

    // The state at the start of this row's round.
    uint64_t s[25];
#pragma unroll
    for (int i = 0; i < 25; ++i) s[i] = ops[op].input[i];
    for (uint32_t r = 0; r < round; ++r) fill::keccak_round(s, FILL_KECCAK_RC[r]);

    uint64_t cpar[5], d[5];
    fill::theta_d(s, cpar, d);

    if (section == 0) {
        w.dword_wl(c::TIMESTAMP_0, ops[op].timestamp);
        w.word(c::ROUND, round);
#pragma unroll
        for (int lane = 0; lane < 25; ++lane) w.dword_bl(c::START + 8 * lane, s[lane]);
#pragma unroll
        for (int x = 0; x < 5; ++x) {
            // The parity chain: stage k is lanes y = 0..k+1 of column x.
            uint64_t chain = s[x] ^ s[x + 5];
            w.dword_bl(c::CXZ + (4 * x) * 8, chain);
#pragma unroll
            for (int stage = 1; stage < 4; ++stage) {
                chain ^= s[x + 5 * (stage + 1)];
                w.dword_bl(c::CXZ + (4 * x + stage) * 8, chain);
            }
            // HWSL(C[x], 1): the halfwords shifted by one and their carry bits.
            uint64_t left, right;
            fill::halfword_shift(cpar[x], 1, left, right);
            w.dword_bl(c::CXZ_LEFT + 8 * x, left);
#pragma unroll
            for (int hw = 0; hw < 4; ++hw) {
                w.word(c::CXZ_RIGHT + 4 * x + hw, (right >> (16 * hw)) & 1);
            }
            w.dword_bl(c::DXZ + 8 * x, d[x]);
        }
    } else if (section == 1) {
#pragma unroll
        for (int y = 0; y < 5; ++y) {
#pragma unroll
            for (int x = 0; x < 5; ++x) {
                const int lane = x + 5 * y;
                const uint64_t theta = s[lane] ^ d[x];
                w.dword_bl(c::THETA + 8 * lane, theta);
                uint64_t left, right;
                fill::halfword_shift(theta, FILL_KECCAK_RHO[lane] % 16, left, right);
                w.dword_bl(c::ROT_LEFT + 8 * lane, left);
                w.dword_bl(c::ROT_RIGHT + 8 * lane, right);
            }
        }
    } else {
        uint64_t b[25];
        fill::rho_pi(s, d, b);
        const uint64_t rc = FILL_KECCAK_RC[round];
#pragma unroll
        for (int y = 0; y < 5; ++y) {
#pragma unroll
            for (int x = 0; x < 5; ++x) {
                const int lane = x + 5 * y;
                const uint64_t ands = ~b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y];
                const uint64_t chi = b[lane] ^ ands;
                w.dword_bl(c::CHI_ANDS + 8 * lane, ands);
                w.dword_bl(c::CHI + 8 * lane, chi);
                if (lane == 0) w.dword_bl(c::IOTA, chi ^ rc);
            }
        }
        w.dword_bl(c::RC, rc);
        w.word(c::MU, 1);
    }
}

extern "C" __global__ void fill_keccak_rnd(const KeccakOpC *ops, uint32_t nops, uint64_t skip,
                                           uint64_t rows, uint64_t *out) {
    fill_keccak_rnd_rows(ops, nops, skip, rows, out);
}

// The same, over the records a table held as its keccak operations uploads.
extern "C" __global__ void fill_keccak_rnd_in(const KeccakOpInC *ops, uint32_t nops,
                                              uint64_t skip, uint64_t rows, uint64_t *out) {
    fill_keccak_rnd_rows(ops, nops, skip, rows, out);
}

// ---------------------------------------------------------------------------
// The lean BLAKE3 round table (`prover/src/lfm/blake3_lean.rs`, `fill_rounds`
// and `fill_g`): rows `[skip, skip + rows)` of the table `ops` make, op `k`'s
// round `r` at row `7k + r`; rows past the last op are zero (MU = 0). One
// thread a row, so a column's stores coalesce: the thread runs the op's
// rounds before its own, then writes its row. Standard 7-round BLAKE3 at
// counter 0: the state starts `h ‖ IV[0..4] ‖ 0 ‖ 0 ‖ block_len ‖ flags`.
// ---------------------------------------------------------------------------

// One compression as the round table's records carry it (`fill.rs`, `B3lOpC`).
struct B3lOpC {
    uint32_t h[8];
    uint32_t m[16];
    uint32_t block_len;
    uint32_t flags;
    uint64_t tag;
};
static_assert(sizeof(B3lOpC) == 112, "B3lOpC is 112 bytes");
static_assert(offsetof(B3lOpC, tag) == 104, "B3lOpC field order");

namespace b3l {

constexpr uint32_t ROUNDS = 7;
constexpr uint32_t COLS = 379;
// `round::` columns: preprocessed MU, TAG, RND; the input state's a words, b
// bytes, c words, d bytes; the message; eight G-blocks of 40.
constexpr uint32_t MU = 0, TAG = 1, RND = 2;
constexpr uint32_t IA = 3, IB = 7, IC = 23, ID = 27, M = 43, G = 59, G_SIZE = 40;
// Offsets inside a G-block.
constexpr uint32_t A1 = 0, X1 = 4, C1 = 8, P2 = 12, A2 = 20, X3 = 24, C2 = 28, Z = 32, T = 36;
static_assert(G + 8 * G_SIZE == COLS, "the round row's width");

__constant__ uint32_t IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                               0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
__constant__ uint8_t PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
// The (a, b, c, d) of a round's 8 G-calls: 4 column mixes, then 4 diagonal.
__constant__ uint8_t GI[8][4] = {{0, 4, 8, 12}, {1, 5, 9, 13}, {2, 6, 10, 14}, {3, 7, 11, 15},
                                 {0, 5, 10, 15}, {1, 6, 11, 12}, {2, 7, 8, 13}, {3, 4, 9, 14}};

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

// One round over `v` with the round's message `m`.
__device__ __forceinline__ void round(uint32_t *v, const uint32_t *m) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int a = GI[j][0], b = GI[j][1], c = GI[j][2], d = GI[j][3];
        v[a] = v[a] + v[b] + m[2 * j];
        v[d] = rotr(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];
        v[b] = rotr(v[b] ^ v[c], 12);
        v[a] = v[a] + v[b] + m[2 * j + 1];
        v[d] = rotr(v[d] ^ v[a], 8);
        v[c] = v[c] + v[d];
        v[b] = rotr(v[b] ^ v[c], 7);
    }
}

// The next round's message: `m'[i] = m[PERM[i]]`.
__device__ __forceinline__ void permute(uint32_t *m) {
    uint32_t t[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) t[i] = m[PERM[i]];
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = t[i];
}

// A word's four bytes, low first, from `col`.
__device__ __forceinline__ void bytes(const fill::RowWriter &w, uint32_t col, uint32_t x) {
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) w.word(col + k, (x >> (8 * k)) & 0xFFu);
}

}  // namespace b3l

extern "C" __global__ void fill_b3l_round(const B3lOpC *ops, uint32_t nops, uint64_t skip,
                                          uint64_t rows, uint64_t *out) {
    namespace l = b3l;
    const uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const fill::RowWriter w{out, rows, row};
    const uint64_t at = skip + row;
    const uint64_t op = at / l::ROUNDS;
    const uint32_t r = (uint32_t)(at % l::ROUNDS);
    if (op >= nops) {
        w.zeros(0, l::COLS);
        return;
    }
    const B3lOpC &o = ops[op];
    uint32_t v[16], m[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = o.h[i];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[8 + i] = l::IV[i];
    v[12] = 0;
    v[13] = 0;
    v[14] = o.block_len;
    v[15] = o.flags;
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = o.m[i];
    for (uint32_t rr = 0; rr < r; ++rr) {
        l::round(v, m);
        l::permute(m);
    }

    w.word(l::MU, 1);
    w.word(l::TAG, o.tag);
    w.word(l::RND, r);
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        w.word(l::IA + i, v[i]);
        l::bytes(w, l::IB + 4 * i, v[4 + i]);
        w.word(l::IC + i, v[8 + i]);
        l::bytes(w, l::ID + 4 * i, v[12 + i]);
    }
#pragma unroll
    for (uint32_t k = 0; k < 16; ++k) w.word(l::M + k, m[k]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t base = l::G + j * l::G_SIZE;
        const int a = l::GI[j][0], b = l::GI[j][1], c = l::GI[j][2], d = l::GI[j][3];
        const uint32_t a1 = v[a] + v[b] + m[2 * j];
        const uint32_t x1 = v[d] ^ a1;
        const uint32_t d1 = l::rotr(x1, 16);
        const uint32_t c1 = v[c] + d1;
        const uint32_t x2 = v[b] ^ c1;
        const uint32_t b1 = l::rotr(x2, 12);
        const uint32_t a2 = a1 + b1 + m[2 * j + 1];
        const uint32_t x3 = d1 ^ a2;
        const uint32_t d2 = l::rotr(x3, 8);
        const uint32_t c2 = c1 + d2;
        const uint32_t z = b1 ^ c2;
        const uint32_t b2 = l::rotr(z, 7);
        l::bytes(w, base + l::A1, a1);
        l::bytes(w, base + l::X1, x1);
        l::bytes(w, base + l::C1, c1);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t byte = (x2 >> (8 * k)) & 0xFFu;
            w.word(base + l::P2 + 2 * k, byte & 15u);
            w.word(base + l::P2 + 2 * k + 1, byte >> 4);
        }
        l::bytes(w, base + l::A2, a2);
        l::bytes(w, base + l::X3, x3);
        l::bytes(w, base + l::C2, c2);
        l::bytes(w, base + l::Z, z);
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) w.word(base + l::T + k, (z >> (8 * k + 7)) & 1u);
        v[a] = a2;
        v[b] = b2;
        v[c] = c2;
        v[d] = d2;
    }
}

// ---------------------------------------------------------------------------
// The lean BLAKE2b round table (`prover/src/lfm/blake2b_lean.rs`,
// `fill_round_row`) and its spread table's counts (`count_round_row`): rows
// `[skip, skip + rows)` of the table `ops` make, op `k`'s round `r` at row
// `12k + r`; rows past the last op are zero (MU = 0). One thread a row: the
// thread runs the op's rounds before its own, then writes its row (or, for
// `B2L_SPREAD`, adds its row's 480 spread lookups into the counts).
// ---------------------------------------------------------------------------

// One compression as B2L's records carry it (`fill.rs`, `B2lOpC`).
struct B2lOpC {
    uint64_t h[8];
    uint64_t m[16];
    uint64_t t;
    uint64_t last;
    uint64_t tag;
};
static_assert(sizeof(B2lOpC) == 216, "B2lOpC is 216 bytes");
static_assert(offsetof(B2lOpC, t) == 192, "B2lOpC field order");
static_assert(offsetof(B2lOpC, tag) == 208, "B2lOpC field order");

namespace b2l {

constexpr uint32_t ROUNDS = 12;
constexpr uint32_t COLS = 461;
// `round::` columns.
constexpr uint32_t MU = 0, TAG = 1, RND = 2, E_ = 3;
constexpr uint32_t AI = 13, CI = 21, BP = 29, DP = 45, M = 61, G0 = 93, G_WIDTH = 46;
// Offsets inside a G.
constexpr uint32_t A1 = 0, C1 = 4, A2 = 8, C2 = 12, D1X = 16, B1X = 20, D2X = 28, ZX = 36, K = 42;
static_assert(G0 + 8 * G_WIDTH == COLS, "the round row's width");

// `spread::`: columns and the row offsets of the digit-count blocks.
constexpr uint32_t SP_K = 0, SP_S = 1, SP_M = 2, SP_M2 = 3;
constexpr uint64_t AT16 = 0, AT15 = 1u << 16, AT12 = AT15 + (1u << 15), AT8 = AT12 + (1u << 12),
                   AT4 = AT8 + (1u << 8);

__constant__ uint64_t IV[8] = {0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull,
                               0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
                               0x510e527fade682d1ull, 0x9b05688c2b3e6c1full,
                               0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull};
__constant__ uint8_t SIGMA[10][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};
// The (a, b, c, d) of a round's 8 Gs: 4 column steps, then 4 diagonal.
__constant__ uint8_t LANES[8][4] = {{0, 4, 8, 12}, {1, 5, 9, 13}, {2, 6, 10, 14}, {3, 7, 11, 15},
                                    {0, 5, 10, 15}, {1, 6, 11, 12}, {2, 7, 8, 13}, {3, 4, 9, 14}};

__device__ __forceinline__ uint64_t rotr(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64u - n));
}

// `plane(x, odd)`: bits `2i + odd` of `x` as base-four digits (at bit `2i`).
__device__ __forceinline__ uint64_t plane(uint32_t x, uint32_t odd) {
    return (uint64_t)((x >> odd) & 0x55555555u);
}

// A plane's digits back as bits (`unspread` of an honest plane).
__device__ __forceinline__ uint32_t compact(uint64_t p) {
    uint32_t x = (uint32_t)p & 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    x = (x | (x >> 8)) & 0x0000FFFFu;
    return x;
}

// `spread_bits(i)` for `i < 2^16`.
__device__ __forceinline__ uint64_t spread16(uint32_t i) {
    uint32_t x = i & 0xFFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return (uint64_t)x;
}

// The work vector before round 0 (`executor::blake2::init` at counter
// `[t, 0]`).
__device__ __forceinline__ void init(const B2lOpC &o, uint64_t *v) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = o.h[i];
        v[8 + i] = IV[i];
    }
    v[12] ^= o.t;
    if (o.last != 0) v[14] = ~v[14];
}

// One full round on `v` (SIGMA row `rr mod 10`).
__device__ __forceinline__ void round(uint64_t *v, const uint64_t *m, uint32_t rr) {
    const uint8_t *s = SIGMA[rr % 10];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int a = LANES[g][0], b = LANES[g][1], c = LANES[g][2], d = LANES[g][3];
        v[a] = v[a] + v[b] + m[s[2 * g]];
        v[d] = rotr(v[d] ^ v[a], 32);
        v[c] = v[c] + v[d];
        v[b] = rotr(v[b] ^ v[c], 24);
        v[a] = v[a] + v[b] + m[s[2 * g + 1]];
        v[d] = rotr(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];
        v[b] = rotr(v[b] ^ v[c], 63);
    }
}

// One G's words, as `fill_round_row` computes them.
struct GWords {
    uint64_t a1, c1, a2, c2, d1x, d1, b1x, b1, d2x, d2, zx, b2;
    uint64_t k[4];
};

// `a + b + x mod 2^64` and the carries out of its low and high halves.
__device__ __forceinline__ uint64_t add3(uint64_t a, uint64_t b, uint64_t x, uint64_t &k0,
                                         uint64_t &k1) {
    const uint64_t lo = (a & 0xFFFFFFFFull) + (b & 0xFFFFFFFFull) + (x & 0xFFFFFFFFull);
    k0 = lo >> 32;
    const uint64_t hi = (a >> 32) + (b >> 32) + (x >> 32) + k0;
    k1 = hi >> 32;
    return a + b + x;
}

__device__ __forceinline__ GWords gwords(uint64_t a, uint64_t b, uint64_t c, uint64_t d,
                                         uint64_t x, uint64_t y) {
    GWords w;
    w.a1 = add3(a, b, x, w.k[0], w.k[1]);
    w.d1x = d ^ w.a1;
    w.d1 = rotr(w.d1x, 32);
    w.c1 = c + w.d1;
    w.b1x = b ^ w.c1;
    w.b1 = rotr(w.b1x, 24);
    w.a2 = add3(w.a1, w.b1, y, w.k[2], w.k[3]);
    w.d2x = w.d1 ^ w.a2;
    w.d2 = rotr(w.d2x, 16);
    w.c2 = w.c1 + w.d2;
    w.zx = w.b1 ^ w.c2;
    w.b2 = rotr(w.zx, 63);
    return w;
}

// `put_planes`: per half `h`, its even then odd plane at `col + 2h`.
__device__ __forceinline__ void planes(const fill::RowWriter &w, uint32_t col, uint64_t x) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t half = (uint32_t)(x >> (32 * h));
        w.word(col + 2 * h, plane(half, 0));
        w.word(col + 2 * h + 1, plane(half, 1));
    }
}

// `put_split`: per half `h` at `col + 4h`, the planes of its low `low` bits
// then of its top bits.
__device__ __forceinline__ void split(const fill::RowWriter &w, uint32_t col, uint64_t x,
                                      uint32_t low) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t half = (uint32_t)(x >> (32 * h));
        const uint32_t lo = half & ((1u << low) - 1u), top = half >> low;
        w.word(col + 4 * h, plane(lo, 0));
        w.word(col + 4 * h + 1, plane(lo, 1));
        w.word(col + 4 * h + 2, plane(top, 0));
        w.word(col + 4 * h + 3, plane(top, 1));
    }
}

// The spread counts: `(k, s)` at row `at + i` of column `M`, `(DBL, 2s)` at
// row `i` of column `M2`.
struct Counts {
    unsigned long long *m;
    unsigned long long *m2;
    __device__ __forceinline__ void add(uint64_t at, uint64_t p) const {
        atomicAdd(m + at + compact(p), 1ull);
    }
    __device__ __forceinline__ void dbl(uint64_t p) const { atomicAdd(m2 + compact(p), 1ull); }
    // A word's four planes, `S16` each.
    __device__ __forceinline__ void word16(uint64_t x) const {
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t half = (uint32_t)(x >> (32 * h));
            add(AT16, plane(half, 0));
            add(AT16, plane(half, 1));
        }
    }
    // The XOR residual of words `x` and `y`: `2·(X ∧ Y)` plane by plane.
    __device__ __forceinline__ void residual(uint64_t x, uint64_t y) const {
        const uint64_t z = x & y;
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t half = (uint32_t)(z >> (32 * h));
            dbl(plane(half, 0));
            dbl(plane(half, 1));
        }
    }
};

}  // namespace b2l

extern "C" __global__ void fill_b2l_round(const B2lOpC *ops, uint32_t nops, uint64_t skip,
                                          uint64_t rows, uint64_t *out) {
    namespace l = b2l;
    const uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const fill::RowWriter w{out, rows, row};
    const uint64_t at = skip + row;
    const uint64_t op = at / l::ROUNDS;
    const uint32_t r = (uint32_t)(at % l::ROUNDS);
    if (op >= nops) {
        w.zeros(0, l::COLS);
        return;
    }
    const B2lOpC &o = ops[op];
    uint64_t v[16], m[16];
    l::init(o, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = o.m[i];
    for (uint32_t rr = 0; rr < r; ++rr) l::round(v, m, rr);

    const uint32_t sigma = r % 10;
    w.word(l::MU, 1);
    w.word(l::TAG, o.tag);
    w.word(l::RND, r);
#pragma unroll
    for (uint32_t j = 0; j < 10; ++j) w.word(l::E_ + j, j == sigma ? 1 : 0);
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        w.word(l::AI + 2 * i, v[i] & 0xFFFFFFFFull);
        w.word(l::AI + 2 * i + 1, v[i] >> 32);
        w.word(l::CI + 2 * i, v[8 + i] & 0xFFFFFFFFull);
        w.word(l::CI + 2 * i + 1, v[8 + i] >> 32);
        l::planes(w, l::BP + 4 * i, v[4 + i]);
        l::planes(w, l::DP + 4 * i, v[12 + i]);
    }
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i) {
        w.word(l::M + 2 * i, m[i] & 0xFFFFFFFFull);
        w.word(l::M + 2 * i + 1, m[i] >> 32);
    }
    const uint8_t *s = l::SIGMA[sigma];
#pragma unroll
    for (uint32_t g = 0; g < 8; ++g) {
        const int a = l::LANES[g][0], b = l::LANES[g][1], c = l::LANES[g][2], d = l::LANES[g][3];
        const uint32_t base = l::G0 + l::G_WIDTH * g;
        const l::GWords gw = l::gwords(v[a], v[b], v[c], v[d], m[s[2 * g]], m[s[2 * g + 1]]);
        l::planes(w, base + l::A1, gw.a1);
        l::planes(w, base + l::C1, gw.c1);
        l::planes(w, base + l::A2, gw.a2);
        l::planes(w, base + l::C2, gw.c2);
        l::planes(w, base + l::D1X, gw.d1x);
        l::split(w, base + l::B1X, gw.b1x, 24);
        l::split(w, base + l::D2X, gw.d2x, 16);
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t half = (uint32_t)(gw.zx >> (32 * h));
            const uint64_t odd = l::plane(half, 1);
            w.word(base + l::ZX + 2 * h, l::plane(half, 0));
            w.word(base + l::ZX + 2 * h + 1, odd & ((1ull << 30) - 1));
            w.word(base + l::ZX + 4 + h, odd >> 30);
        }
#pragma unroll
        for (uint32_t n = 0; n < 4; ++n) w.word(base + l::K + n, gw.k[n]);
        v[a] = gw.a2;
        v[b] = gw.b2;
        v[c] = gw.c2;
        v[d] = gw.d2;
    }
}

// `B2L_SPREAD`'s preprocessed `K`, `S` (`spread_prep`) and zeroed counts:
// one thread a row.
extern "C" __global__ void fill_b2l_spread_prep(uint64_t rows, uint64_t *out) {
    namespace l = b2l;
    const uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const fill::RowWriter w{out, rows, row};
    uint64_t k = 16, s = 0;
    if (row < l::AT15) {
        k = 16;
        s = l::spread16((uint32_t)(row - l::AT16));
    } else if (row < l::AT12) {
        k = 15;
        s = l::spread16((uint32_t)(row - l::AT15));
    } else if (row < l::AT8) {
        k = 12;
        s = l::spread16((uint32_t)(row - l::AT12));
    } else if (row < l::AT4) {
        k = 8;
        s = l::spread16((uint32_t)(row - l::AT8));
    } else if (row < l::AT4 + 16) {
        k = 4;
        s = l::spread16((uint32_t)(row - l::AT4));
    }
    w.word(l::SP_K, k);
    w.word(l::SP_S, s);
    w.word(l::SP_M, 0);
    w.word(l::SP_M2, 0);
}

// Every spread lookup of round row `i` of the table `ops` make (12 an op),
// added into `B2L_SPREAD`'s counts (`out`, `rows` = 2^17, column-major; the
// prep kernel zeroed them first): `round_spread_values`' 480, as words.
extern "C" __global__ void fill_b2l_spread_count(const B2lOpC *ops, uint32_t nops, uint64_t rows,
                                                 uint64_t *out) {
    namespace l = b2l;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (uint64_t)nops * l::ROUNDS) return;
    const uint64_t op = i / l::ROUNDS;
    const uint32_t r = (uint32_t)(i % l::ROUNDS);
    const B2lOpC &o = ops[op];
    uint64_t v[16], m[16];
    l::init(o, v);
#pragma unroll
    for (int j = 0; j < 16; ++j) m[j] = o.m[j];
    for (uint32_t rr = 0; rr < r; ++rr) l::round(v, m, rr);
    const l::Counts cnt{reinterpret_cast<unsigned long long *>(out) + l::SP_M * rows,
                        reinterpret_cast<unsigned long long *>(out) + l::SP_M2 * rows};
    // The 32 incoming `b` and `d` planes.
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        cnt.word16(v[4 + j]);
        cnt.word16(v[12 + j]);
    }
    const uint8_t *s = l::SIGMA[r % 10];
#pragma unroll
    for (uint32_t g = 0; g < 8; ++g) {
        const int a = l::LANES[g][0], b = l::LANES[g][1], c = l::LANES[g][2], d = l::LANES[g][3];
        const l::GWords gw = l::gwords(v[a], v[b], v[c], v[d], m[s[2 * g]], m[s[2 * g + 1]]);
        // The stored pieces: A1, C1, A2, C2, D1X (S16 each).
        cnt.word16(gw.a1);
        cnt.word16(gw.c1);
        cnt.word16(gw.a2);
        cnt.word16(gw.c2);
        cnt.word16(gw.d1x);
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
            // B1X: low 24 bits' planes (S12), top 8 bits' (S4).
            const uint32_t bh = (uint32_t)(gw.b1x >> (32 * h));
            cnt.add(l::AT12, l::plane(bh & 0xFFFFFFu, 0));
            cnt.add(l::AT12, l::plane(bh & 0xFFFFFFu, 1));
            cnt.add(l::AT4, l::plane(bh >> 24, 0));
            cnt.add(l::AT4, l::plane(bh >> 24, 1));
            // D2X: low and top 16 bits' planes (S8).
            const uint32_t dh = (uint32_t)(gw.d2x >> (32 * h));
            cnt.add(l::AT8, l::plane(dh & 0xFFFFu, 0));
            cnt.add(l::AT8, l::plane(dh & 0xFFFFu, 1));
            cnt.add(l::AT8, l::plane(dh >> 16, 0));
            cnt.add(l::AT8, l::plane(dh >> 16, 1));
            // ZX: the even plane (S16), the odd plane's low 15 digits (S15).
            const uint32_t zh = (uint32_t)(gw.zx >> (32 * h));
            cnt.add(l::AT16, l::plane(zh, 0));
            cnt.add(l::AT15, l::plane(zh, 1) & ((1ull << 30) - 1));
        }
        // The XOR residuals: (d, A1), (b, C1), (d1, A2), (b1, C2).
        cnt.residual(v[d], gw.a1);
        cnt.residual(v[b], gw.c1);
        cnt.residual(gw.d1, gw.a2);
        cnt.residual(gw.b1, gw.c2);
        v[a] = gw.a2;
        v[b] = gw.b2;
        v[c] = gw.c2;
        v[d] = gw.d2;
    }
}

// ---------------------------------------------------------------------------
// The LFM recursion chips' value columns (`prover/src/lfm/chip_records.rs`,
// the host's `trace.rs` fillers): a chip table's preprocessed prefix is
// widened into its first columns by `widen_narrow_col_major`; `out` here is
// the table's columns after it, column-major (`out[col * height + row]`).
// Rows past `real` are zero, as the host's trace leaves them.
// ---------------------------------------------------------------------------

// `cols` columns from `values` (`cols` words a row, row-major): column `c` of
// row `r` is `values[r * cols + c]`, canonical. One thread a cell, in the
// columns' order, so the stores coalesce.
extern "C" __global__ void fill_lfm_values(const uint64_t *__restrict__ values, uint64_t cols,
                                           uint64_t real, uint64_t height,
                                           uint64_t *__restrict__ out) {
    const uint64_t cell = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cols * height) return;
    const uint64_t c = cell / height;
    const uint64_t row = cell - c * height;
    out[cell] = row < real ? goldilocks::canonical(values[row * cols + c]) : 0;
}

namespace lfm_bitdec {
constexpr uint32_t BITS = 64;
constexpr uint32_t Z = 64;
constexpr uint32_t GINV = 65;
constexpr uint32_t COLS = 66;
}  // namespace lfm_bitdec

// `LFM_BITDEC`'s value columns from one word a row (the decomposed value,
// canonical): its 64 bits low first; `Z` = 1 when its top 32 bits are all
// ones, else 0; `GINV` = the inverse of `(2^32 - 1) - top` when that is
// nonzero, else 0 (the executor's `BitDecRow`). One thread a row.
extern "C" __global__ void fill_lfm_bitdec(const uint64_t *__restrict__ values, uint64_t real,
                                           uint64_t height, uint64_t *__restrict__ out) {
    namespace b = lfm_bitdec;
    const uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;
    const fill::RowWriter w{out, height, row};
    if (row >= real) {
        w.zeros(0, b::COLS);
        return;
    }
    const uint64_t v = goldilocks::canonical(values[row]);
    for (uint32_t i = 0; i < b::BITS; ++i) w.word(i, (v >> i) & 1ull);
    const uint64_t g = 0xFFFFFFFFull - (v >> 32);
    w.word(b::Z, g == 0 ? 1ull : 0ull);
    w.word(b::GINV, g == 0 ? 0ull : ext3_inv::gl_inv(g));
}
