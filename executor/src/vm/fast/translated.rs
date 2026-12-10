//! Ahead-of-time translation of decoded basic blocks on Linux x86-64.
//! Native exits carry the first unexecuted PC and the unspent cycle budget.
//! A short budget, non-entry PC, exceptional address or unsupported op takes
//! one interpreter step on the same registers and memory.
use super::super::history::{WordAccess, WordCell};
use super::*;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

// The host assembler encodes fixed sequences at build time. The startup
// emitter supplies guest-specific operands, branches and exit fixups.
core::arch::global_asm!(include_str!("translated_x86.S"));

#[repr(C)]
struct Fragment {
    bytes: *const u8,
    len: usize,
}

macro_rules! template {
    ($emitter:expr, $name:ident) => {{
        unsafe extern "C" {
            #[link_name = concat!("lambda_vm_aot_", stringify!($name))]
            static TEMPLATE: Fragment;
        }
        // SAFETY: the assembler emits one pointer and the exact length of
        // its static read-only instruction sequence in each descriptor.
        unsafe {
            $emitter.put(std::slice::from_raw_parts(TEMPLATE.bytes, TEMPLATE.len));
        }
    }};
}

// The lean ABI passes this frame in r9. Its record cursor can advance by
// at most one WordAccess per guest cycle. Rust reserves that space first.
#[repr(C)]
struct LeanFrame {
    dirty: *mut u8,
    cursor: *mut WordAccess,
    entries: *const usize,
    end_ts: u32,
    stamps: [u32; 32],
    pages: *const usize,
    next: *mut WordCell,
    next_end: *mut WordCell,
    next_index: u32,
}
const _: () = {
    assert!(std::mem::offset_of!(LeanFrame, cursor) == 8);
    assert!(std::mem::offset_of!(LeanFrame, entries) == 16);
    assert!(std::mem::offset_of!(LeanFrame, end_ts) == 24);
    assert!(std::mem::offset_of!(LeanFrame, stamps) == 28);
    assert!(std::mem::offset_of!(LeanFrame, pages) == 160);
    assert!(std::mem::offset_of!(LeanFrame, next) == 168);
    assert!(std::mem::offset_of!(LeanFrame, next_end) == 176);
    assert!(std::mem::offset_of!(LeanFrame, next_index) == 184);
    assert!(super::super::memory::PAGE_BITS == 16);
    assert!(size_of::<WordCell>() == 16);
    assert!(std::mem::offset_of!(WordCell, word) == 0);
    assert!(std::mem::offset_of!(WordCell, ts) == 8);
    assert!(std::mem::offset_of!(WordAccess, addr) == 0);
    assert!(std::mem::offset_of!(WordAccess, word) == 8);
    assert!(std::mem::offset_of!(WordAccess, ts) == 16);
    assert!(std::mem::offset_of!(WordAccess, next) == 20);
};

#[repr(C)]
struct Exit {
    pc: u64,
    left: u64,
}

// SysV: rdi = registers, rsi = start of contiguous flat memory, rdx =
// budget, rcx = entry table, r8 = greatest fast offset, r9 = dirty bytes.
// The lean trampoline instead receives the entry in rcx and LeanFrame in r9.
// It saves/restores r12, the running record cursor. Both return pc in rax
// and budget in rdx. Each block exit is a normal ret.
type Entry = unsafe extern "C" fn(*mut u64, *mut u8, u64, *const usize, u64, *mut u8) -> Exit;

struct Image {
    code: NonNull<u8>,
    len: usize,
    entries: Vec<usize>,
    trampoline: usize,
}

// SAFETY: the RX mapping and its resolved entry table are immutable.
unsafe impl Send for Image {}
// SAFETY: as above: nothing in an Image is written after it is built, and
// its native code keeps its state in registers and the caller's frame.
unsafe impl Sync for Image {}

/// An image kept for the process, with the program and form it was built
/// from: a hit compares the ops themselves, never a digest of them.
struct Cached {
    base: u64,
    lean: bool,
    records: bool,
    ops: Box<[Op]>,
    image: Arc<Image>,
}

/// The images built so far in this process: a resident prover translates
/// its guest once, not once a block.
static IMAGES: Mutex<Vec<Cached>> = Mutex::new(Vec::new());
/// The images [`IMAGES`] keeps; the least recently used goes first.
const CACHED_IMAGES: usize = 8;

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: this Image owns the complete mapping.
        unsafe { libc::munmap(self.code.as_ptr().cast(), self.len) };
    }
}

const NO_ENTRY: usize = usize::MAX;
const MAX_BLOCK: usize = 64;
// The decoded ops an image translates (the block guest's text is about
// 1.2 M instructions) and the maximum emitted code, including the dispatcher,
// fault stubs and trampoline. Code offsets always fit in a rel32 displacement.
const MAX_IMAGE_OPS: usize = 1 << 22;
const MAX_CODE: usize = 1 << 30;
const NO_STAMP: i32 = i32::MIN;
const STACK_BYTES: u64 = 0u64.wrapping_sub(FlatLayout::GUEST.high_base);
const FLAT_BYTES: u64 = STACK_BYTES + FlatLayout::GUEST.low_end;
const _: () = assert!(STACK_BYTES == 1 << 28);

struct Assembler {
    lean: bool,
    // Under the lean ABI: write each access's record (the lean stream), or
    // only stamp the shadow (the checkpoint pass).
    records: bool,
    // The checkpoint pass's register stamps, deferred: each register's last
    // stamp (offset from r11) since the last flush, written at the next
    // point the block may leave (a guard, a jump, its end).
    pending: [i32; 32],
    bytes: Vec<u8>,
    code_limit: usize,
    exhausted: bool,
    // rel32 locations for guest block transfers and the indirect dispatcher.
    jumps: Vec<(usize, usize)>,
    indirect: Vec<usize>,
    // A guard that fails before instruction i refunds the unexecuted suffix.
    faults: Vec<(usize, u32, u8)>,
}

impl Assembler {
    fn put(&mut self, bytes: &[u8]) {
        if self.exhausted || bytes.len() > self.code_limit - self.bytes.len() {
            self.exhausted = true;
            return;
        }
        self.bytes.extend_from_slice(bytes);
    }

    fn add_fault(&mut self, at: usize, pc: u32, refund: u8) {
        // Reserve the stub's add and exit while the body is emitted.
        const FAULT_STUB_BYTES: usize = 4 + 6;
        if self.exhausted || FAULT_STUB_BYTES > self.code_limit - self.bytes.len() {
            self.exhausted = true;
            return;
        }
        self.code_limit -= FAULT_STUB_BYTES;
        self.faults.push((at, pc, refund));
    }

    fn u32(&mut self, value: u32) {
        self.put(&value.to_le_bytes());
    }

    fn rel32(&mut self, opcode: &[u8]) -> usize {
        self.put(opcode);
        let at = self.bytes.len();
        self.u32(0);
        at
    }

    fn patch(&mut self, at: usize, to: usize) {
        // The partial instruction's displacement may not have been emitted.
        if self.exhausted {
            return;
        }
        let delta = i32::try_from(to as i64 - (at + 4) as i64).expect("bounded code");
        self.bytes[at..at + 4].copy_from_slice(&delta.to_le_bytes());
    }

    fn exit(&mut self, pc: u32) {
        self.put(&[0xb8]); // mov eax, pc
        self.u32(pc);
        self.put(&[0xc3]);
    }

    // Append ModRM for register field 'host' and [rdi + guest * 8].
    fn slot(&mut self, host: u8, guest: u8) {
        let offset = guest * 8;
        if offset <= 127 {
            self.put(&[0x47 | (host << 3), offset]);
        } else {
            self.put(&[0x87 | (host << 3)]);
            self.u32(u32::from(offset));
        }
    }

    fn read_rax(&mut self, reg: u8) {
        if reg == 0 {
            self.put(&[0x31, 0xc0]); // xor eax, eax
        } else {
            self.put(&[0x48, 0x8b]);
            self.slot(0, reg);
        }
    }

    fn write_rax(&mut self, rd: u8) {
        if rd != 0 {
            self.put(&[0x48, 0x89]);
            self.slot(0, rd);
        }
    }

    fn write_link(&mut self, rd: u8, pc: u32) {
        if rd != 0 {
            // mov qword [rdi + rd*8], imm32 (sign-extended by x86)
            if pc <= i32::MAX as u32 {
                self.put(&[0x48, 0xc7]);
                self.slot(0, rd);
                self.u32(pc);
            } else {
                self.put(&[0x41, 0xba]); // mov r10d, pc
                self.u32(pc);
                self.put(&[0x4c, 0x89]);
                self.slot(2, rd);
            }
        }
    }

    fn immediate(&mut self, group: u8, imm: i32, wide: bool) {
        if wide {
            self.put(&[0x48]);
        }
        if let Ok(small) = i8::try_from(imm) {
            self.put(&[0x83, 0xc0 | (group << 3), small as u8]);
        } else {
            self.put(&[0x81, 0xc0 | (group << 3)]);
            self.u32(imm as u32);
        }
    }

    fn relation(&mut self, unsigned: bool) {
        self.put(&[
            0x0f,
            if unsigned { 0x92 } else { 0x9c },
            0xc0,
            0x0f,
            0xb6,
            0xc0,
        ]);
    }

    // r11d holds the timestamp just after the block. Its distance to
    // this instruction is known at translation time.
    fn timestamp(&mut self, host: u8, delta: i32) {
        let rex = if host >= 8 { 0x45 } else { 0x41 };
        self.put(&[rex, 0x8d]);
        let field = (host & 7) << 3;
        if let Ok(d) = i8::try_from(delta) {
            self.put(&[0x43 | field, d as u8]);
        } else {
            self.put(&[0x83 | field]);
            self.u32(delta as u32);
        }
    }

    fn stamp_regs(&mut self, op: Op, refund: u8) {
        if !self.lean {
            return;
        }
        if !self.records {
            // Later slots override earlier ones, as the interpreter writes
            // rs1 at T, rs2 at T + 1, rd at T + 2.
            for (slot, reg) in [op.rs1, op.rs2, op.rd].into_iter().enumerate() {
                if reg != 0 {
                    self.pending[usize::from(reg & 31)] = slot as i32 - 4 * i32::from(refund);
                }
            }
            return;
        }
        for (slot, reg) in [op.rs1, op.rs2, op.rd].into_iter().enumerate() {
            if reg == 0 {
                continue;
            }
            self.timestamp(10, slot as i32 - 4 * i32::from(refund));
            self.put(&[0x45, 0x89]); // mov [r9 + stamps + reg*4], r10d
            let offset = 28 + reg * 4;
            if offset <= 127 {
                self.put(&[0x51, offset]);
            } else {
                self.put(&[0x91]);
                self.u32(u32::from(offset));
            }
        }
    }

    // The deferred register stamps written (the checkpoint pass).
    fn flush(&mut self) {
        for reg in 1..32u8 {
            let delta = std::mem::replace(&mut self.pending[usize::from(reg)], NO_STAMP);
            if delta == NO_STAMP {
                continue;
            }
            self.timestamp(10, delta);
            self.put(&[0x45, 0x89]); // mov [r9 + stamps + reg*4], r10d
            let offset = 28 + reg * 4;
            if offset <= 127 {
                self.put(&[0x51, offset]);
            } else {
                self.put(&[0x91]);
                self.u32(u32::from(offset));
            }
        }
    }

    fn record_word(&mut self, pc: u32, refund: u8, width: u8) {
        // A table entry only exists after the ordinary keeper has registered
        // this page. Derive its index from the already range-checked offset.
        template!(self, shadow_page);
        let absent = self.rel32(&[0x0f, 0x84]);
        self.add_fault(absent, pc, refund);
        template!(self, shadow_cell);
        if width > 1 {
            // A crossing within a 4 KiB chunk shares the first word's
            // registered shadow page. Append its second old cell before
            // changing either word. A full side buffer exits before effects.
            self.put(&[0x89, 0xc1, 0x83, 0xe1, 7, 0x83, 0xf9, 8 - width]);
            let single = self.rel32(&[0x0f, 0x86]);
            template!(self, check_next_word);
            let full = self.rel32(&[0x0f, 0x83]);
            self.add_fault(full, pc, refund);
            template!(self, capture_next_word);
            self.timestamp(1, -4 * i32::from(refund));
            template!(self, stamp_next_word);
            let join = self.rel32(&[0xe9]);
            self.patch(single, self.bytes.len());
            self.put(&[0x66, 0x0f, 0x76, 0xc9]); // xmm1 = NO_ACCESS
            self.patch(join, self.bytes.len());
        }
        self.put(&[0x66, 0x41, 0x0f, 0x6e, 0x02]); // movd xmm0,[r10] (old stamp)
        self.timestamp(1, -4 * i32::from(refund));
        template!(self, capture_first_word);
        if width > 1 {
            self.put(&[0x66, 0x41, 0x0f, 0x7e, 0x4a, 20]);
        } else {
            self.put(&[0x41, 0xc7, 0x42, 20]);
            self.u32(NO_ACCESS);
        }
        self.put(&[0x49, 0x83, 0xc4, 24]); // add r12, sizeof(WordAccess)
    }

    // The checkpoint pass's access: the word's shadow cell (and the next
    // word's, for an access crossing into it) set to the cycle's timestamp,
    // nothing recorded. Every exit comes before the first effect.
    fn stamp_word(&mut self, pc: u32, refund: u8, width: u8) {
        template!(self, shadow_page);
        let absent = self.rel32(&[0x0f, 0x84]);
        self.add_fault(absent, pc, refund);
        template!(self, shadow_cell);
        if width > 1 {
            self.put(&[0x89, 0xc1, 0x83, 0xe1, 7, 0x83, 0xf9, 8 - width]);
            let single = self.rel32(&[0x0f, 0x86]); // jbe: inside one word
            self.timestamp(1, -4 * i32::from(refund));
            self.put(&[0x41, 0x89, 0x4a, 4]); // mov [r10 + 4], ecx
            self.patch(single, self.bytes.len());
        }
        self.timestamp(1, -4 * i32::from(refund));
        self.put(&[0x41, 0x89, 0x0a]); // mov [r10], ecx
    }

    fn memory(&mut self, op: Op, pc: u32, refund: u8) {
        use Kind::*;
        // The guards below may leave the block: the stamps so far first.
        self.flush();
        self.read_rax(op.rs1);
        // Unsigned addition deliberately wraps the guest stack to offset zero.
        self.immediate(0, op.imm + STACK_BYTES as i32, true);
        self.put(&[0x4c, 0x39, 0xc0]); // cmp rax, r8
        let range = self.rel32(&[0x0f, 0x87]); // ja
        self.add_fault(range, pc, refund);
        let width = match op.kind {
            Lb | Lbu | Sb => 1,
            Lh | Lhu | Sh => 2,
            Lw | Lwu | Sw => 4,
            _ => 8,
        };
        // Keep multi-byte operations inside one dirty chunk. This also
        // excludes accesses that wrap the guest address space at the seam.
        if width > 1 {
            self.put(&[0x41, 0x89, 0xc2, 0x41, 0x81, 0xe2]);
            self.u32(4095); // r10d = offset in chunk
            self.put(&[0x41, 0x81, 0xfa]);
            self.u32(4096 - u32::from(width));
            let crosses_chunk = self.rel32(&[0x0f, 0x87]);
            self.add_fault(crosses_chunk, pc, refund);
        }
        if self.lean && self.records {
            self.record_word(pc, refund, width);
        } else if self.lean {
            self.stamp_word(pc, refund, width);
        }
        self.stamp_regs(op, refund);
        if matches!(op.kind, Sb | Sh | Sw | Sd) {
            self.put(&[0x4c, 0x8b]); // mov r10, [regfile+rs2]
            self.slot(2, op.rs2);
            self.put(match op.kind {
                Sb => &[0x44, 0x88, 0x14, 0x06],
                Sh => &[0x66, 0x44, 0x89, 0x14, 0x06],
                Sw => &[0x44, 0x89, 0x14, 0x06],
                _ => &[0x4c, 0x89, 0x14, 0x06],
            }); // [rsi+rax] = r10 (at the store width)
            self.put(&[0x48, 0xc1, 0xe8, 12]);
            if self.lean {
                self.put(&[0x4d, 0x8b, 0x11, 0x41, 0xc6, 0x04, 0x02, 1]);
            } else {
                self.put(&[0x41, 0xc6, 0x04, 0x01, 1]);
            }
        } else {
            self.put(match op.kind {
                Lb => &[0x48, 0x0f, 0xbe, 0x04, 0x06],
                Lbu => &[0x0f, 0xb6, 0x04, 0x06],
                Lh => &[0x48, 0x0f, 0xbf, 0x04, 0x06],
                Lhu => &[0x0f, 0xb7, 0x04, 0x06],
                Lw => &[0x48, 0x63, 0x04, 0x06],
                Lwu => &[0x8b, 0x04, 0x06],
                _ => &[0x48, 0x8b, 0x04, 0x06],
            }); // load rax, [rsi+rax]
            self.write_rax(op.rd);
        }
    }

    fn alu(&mut self, op: Op, pc: u32) {
        use Kind::*;
        if op.rd == 0 {
            return;
        }
        let word = matches!(
            op.kind,
            Addw | Subw | Mulw | Addiw | Sllw | Srlw | Sraw | Slliw | Srliw | Sraiw
        );
        self.read_rax(op.rs1);
        match op.kind {
            Mulh | Mulhu => {
                self.put(&[0x49, 0x89, 0xd2, 0x48, 0xf7]); // preserve budget in r10
                self.slot(if op.kind == Mulhu { 4 } else { 5 }, op.rs2);
                self.put(&[0x48, 0x89, 0xd0, 0x4c, 0x89, 0xd2]); // high product; restore rdx
            }
            Add | Sub | Xor | Or | And | Addw | Subw | Slt | Sltu | Mul | Mulw => {
                if !word {
                    self.put(&[0x48]);
                }
                match op.kind {
                    Mul | Mulw => self.put(&[0x0f, 0xaf]),
                    k => self.put(&[match k {
                        Add | Addw => 0x03,
                        Sub | Subw => 0x2b,
                        Xor => 0x33,
                        Or => 0x0b,
                        And => 0x23,
                        _ => 0x3b,
                    }]),
                }
                self.slot(0, op.rs2);
                if matches!(op.kind, Slt | Sltu) {
                    self.relation(op.kind == Sltu);
                }
            }
            Addi | Addiw | Xori | Ori | Andi | Slti | Sltiu => {
                let group = match op.kind {
                    Addi | Addiw => 0,
                    Ori => 1,
                    Andi => 4,
                    Xori => 6,
                    _ => 7,
                };
                if group != 0 || op.imm != 0 {
                    self.immediate(group, op.imm, !word);
                }
                if group == 7 {
                    self.relation(op.kind == Sltiu);
                }
            }
            Sll | Srl | Sra | Sllw | Srlw | Sraw | Slli | Srli | Srai | Slliw | Srliw | Sraiw => {
                let immediate = matches!(op.kind, Slli | Srli | Srai | Slliw | Srliw | Sraiw);
                let modrm = match op.kind {
                    Sll | Slli | Sllw | Slliw => 0xe0,
                    Srl | Srli | Srlw | Srliw => 0xe8,
                    _ => 0xf8,
                };
                if !immediate {
                    self.put(&[0x49, 0x89, 0xca, 0x8b]); // save rcx in r10, mov ecx, rs2
                    self.slot(1, op.rs2);
                }
                if !word {
                    self.put(&[0x48]);
                }
                self.put(&[if immediate { 0xc1 } else { 0xd3 }, modrm]);
                if immediate {
                    self.put(&[op.imm as u8]);
                } else {
                    self.put(&[0x4c, 0x89, 0xd1]);
                }
            }
            Lui | Auipc => {
                let value = if op.kind == Lui {
                    lui_value(op.imm as u32)
                } else {
                    auipc_value(u64::from(pc), op.imm as u32)
                };
                self.put(&[0x48, 0xb8]);
                self.put(&value.to_le_bytes());
            }
            _ => unreachable!("unsupported ops exit before emission"),
        }
        if word {
            self.put(&[0x48, 0x98]);
        } // cdqe
        self.write_rax(op.rd);
    }
}

fn supported(k: Kind) -> bool {
    use Kind::*;
    !matches!(
        k,
        Step | Mulhsu | Div | Divu | Rem | Remu | Divw | Divuw | Remw | Remuw
    )
}

fn branch(k: Kind) -> Option<u8> {
    use Kind::*;
    Some(match k {
        Beq => 0x84,
        Bne => 0x85,
        Blt => 0x8c,
        Bge => 0x8d,
        Bltu => 0x82,
        Bgeu => 0x83,
        _ => return None,
    })
}

fn target(index: usize, imm: i32, len: usize) -> Option<usize> {
    if imm % 4 != 0 {
        return None;
    }
    let i = index.checked_add_signed((imm / 4) as isize)?;
    (i < len).then_some(i)
}

impl Image {
    /// [`Image::build`], kept for the process: a later run of the same ops
    /// in the same form takes the same image. A refused build is not kept.
    fn cached(base: u64, ops: &[Op], lean: bool, records: bool) -> Option<Arc<Self>> {
        Self::cached_in(&IMAGES, base, ops, lean, records)
    }

    fn cached_in(
        images: &Mutex<Vec<Cached>>,
        base: u64,
        ops: &[Op],
        lean: bool,
        records: bool,
    ) -> Option<Arc<Self>> {
        let same =
            |c: &Cached| c.base == base && c.lean == lean && c.records == records && *c.ops == *ops;
        // A hit moves to the back: the front is the least recently used.
        let take = |images: &mut Vec<Cached>| {
            let at = images.iter().position(same)?;
            let hit = images.remove(at);
            let image = hit.image.clone();
            images.push(hit);
            Some(image)
        };
        let lock = || images.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(image) = take(&mut lock()) {
            return Some(image);
        }
        // Built outside the lock: another program or form (the count pass's
        // beside the coordinator's pass) builds at the same time.
        let image = Arc::new(Self::build(base, ops, lean, records)?);
        let mut images = lock();
        // The same image built meanwhile by another thread: keep one.
        if let Some(kept) = take(&mut images) {
            return Some(kept);
        }
        if images.len() >= CACHED_IMAGES {
            images.remove(0);
        }
        images.push(Cached {
            base,
            lean,
            records,
            ops: ops.into(),
            image: image.clone(),
        });
        Some(image)
    }

    fn build(base: u64, ops: &[Op], lean: bool, records: bool) -> Option<Self> {
        Self::build_within(base, ops, lean, records, MAX_CODE)
    }

    /// [`Image::build`] under a budget of `code_limit` emitted bytes (a
    /// test's tighter one; [`MAX_CODE`] otherwise): an image that needs more
    /// is refused.
    fn build_within(
        base: u64,
        ops: &[Op],
        lean: bool,
        records: bool,
        code_limit: usize,
    ) -> Option<Self> {
        let n = ops.len();
        if !base.is_multiple_of(4)
            || n == 0
            || n > MAX_IMAGE_OPS
            || base.checked_add(n as u64 * 4)? > u32::MAX as u64
        {
            return None;
        }
        let pc = |i: usize| (base + 4 * i as u64) as u32;
        // A JAL or branch to pc 0 runs in the interpreter, which refuses it
        // before any effect: pc 0 is the halted state, which only the halt
        // call (never native) enters. A JALR checks its target in place.
        let native = |i: usize, op: &Op| {
            supported(op.kind)
                && !((branch(op.kind).is_some() || op.kind == Kind::Jal)
                    && pc_relative(u64::from(pc(i)), op.imm) == 0)
        };
        let mut leaders = vec![false; n + 1];
        leaders[0] = true;
        leaders[n] = true;
        for (i, op) in ops.iter().enumerate() {
            if branch(op.kind).is_some() || op.kind == Kind::Jal {
                if let Some(j) = target(i, op.imm, n) {
                    leaders[j] = true;
                }
                leaders[i + 1] = true;
            }
            if op.kind == Kind::Jalr || !native(i, op) {
                leaders[i + 1] = true;
            }
            if !native(i, op) {
                leaders[i] = true;
            }
        }
        let mut asm = Assembler {
            lean,
            records,
            pending: [NO_STAMP; 32],
            bytes: Vec::new(),
            code_limit,
            exhausted: false,
            jumps: Vec::new(),
            indirect: Vec::new(),
            faults: Vec::new(),
        };
        let mut entries = vec![NO_ENTRY; n];
        let mut i = 0;
        while i < n {
            if asm.exhausted {
                return None;
            }
            let start = i;
            i += 1;
            while !leaders[i] && i - start < MAX_BLOCK {
                i += 1;
            }
            entries[start] = asm.bytes.len();
            if !native(start, &ops[start]) || pc(start) == 0 {
                asm.exit(pc(start));
                continue;
            }
            let count = (i - start) as u8;
            asm.put(&[0x48, 0x83, 0xfa, count, 0x73, 6]); // cmp rdx,count; jae body
            asm.exit(pc(start));
            asm.put(&[0x48, 0x83, 0xea, count]); // sub rdx,count
            if lean {
                template!(asm, block_clock);
            }
            for (offset, &op) in ops[start..i].iter().enumerate() {
                let j = start + offset;
                if !matches!(
                    op.kind,
                    Kind::Lb
                        | Kind::Lbu
                        | Kind::Lh
                        | Kind::Lhu
                        | Kind::Lw
                        | Kind::Lwu
                        | Kind::Ld
                        | Kind::Sb
                        | Kind::Sh
                        | Kind::Sw
                        | Kind::Sd
                        | Kind::Jalr
                ) {
                    asm.stamp_regs(op, (i - j) as u8);
                }
                if branch(op.kind).is_some() || op.kind == Kind::Jal {
                    asm.flush();
                }
                if let Some(cc) = branch(op.kind) {
                    asm.read_rax(op.rs1);
                    asm.put(&[0x48, 0x3b]);
                    asm.slot(0, op.rs2);
                    if let Some(dest) = target(j, op.imm, n) {
                        let at = asm.rel32(&[0x0f, cc]);
                        asm.jumps.push((at, dest));
                    } else {
                        // Taken target may be a non-decoded or misaligned
                        // 64-bit address. Return it without truncating.
                        asm.put(&[0x70 | ((cc ^ 1) & 15), 11, 0x48, 0xb8]);
                        asm.put(&pc_relative(u64::from(pc(j)), op.imm).to_le_bytes());
                        asm.put(&[0xc3]);
                    }
                } else {
                    match op.kind {
                        Kind::Jal => {
                            asm.write_link(op.rd, pc(j + 1));
                            if let Some(dest) = target(j, op.imm, n) {
                                let at = asm.rel32(&[0xe9]);
                                asm.jumps.push((at, dest));
                            } else {
                                asm.put(&[0x48, 0xb8]);
                                asm.put(&pc_relative(u64::from(pc(j)), op.imm).to_le_bytes());
                                asm.put(&[0xc3]);
                            }
                        }
                        Kind::Jalr => {
                            asm.flush();
                            asm.read_rax(op.rs1);
                            if op.imm != 0 {
                                asm.immediate(0, op.imm, true);
                            }
                            asm.immediate(4, -2, true);
                            // A target of pc 0 leaves for the interpreter
                            // before any effect (stamps, link), as a memory
                            // guard does: it refuses the jump.
                            asm.put(&[0x48, 0x85, 0xc0]); // test rax, rax
                            let zero = asm.rel32(&[0x0f, 0x84]); // jz
                            asm.add_fault(zero, pc(j), (i - j) as u8);
                            asm.stamp_regs(op, (i - j) as u8);
                            asm.flush();
                            asm.write_link(op.rd, pc(j + 1));
                            let at = asm.rel32(&[0xe9]);
                            asm.indirect.push(at);
                        }
                        Kind::Lb
                        | Kind::Lbu
                        | Kind::Lh
                        | Kind::Lhu
                        | Kind::Lw
                        | Kind::Lwu
                        | Kind::Ld
                        | Kind::Sb
                        | Kind::Sh
                        | Kind::Sw
                        | Kind::Sd => asm.memory(op, pc(j), (i - j) as u8),
                        _ => asm.alu(op, pc(j)),
                    }
                }
            }
            // The block falls through into the next one's budget check.
            asm.flush();
        }
        asm.exit(pc(n));
        if asm.exhausted {
            return None;
        }
        // Indirect jumps validate the byte address before indexing a table
        // whose nonzero entries are all generated block starts.
        let dispatch = asm.bytes.len();
        if lean {
            asm.put(&[0x49, 0x8b, 0x49, 16]);
        } // mov rcx,[r9+entries]
        asm.put(&[0x49, 0x89, 0xc2, 0x41, 0xbb]); // mov r10,rax; mov r11d,base
        asm.u32(base as u32);
        asm.put(&[0x4d, 0x29, 0xda, 0x49, 0xc1, 0xca, 2]); // sub r10,r11; ror r10,2
        asm.put(&[0x49, 0x81, 0xfa]);
        asm.u32(n as u32);
        template!(asm, indirect_entry);
        for at in std::mem::take(&mut asm.indirect) {
            asm.patch(at, dispatch);
        }
        for (at, dest) in std::mem::take(&mut asm.jumps) {
            asm.patch(at, entries[dest]);
        }
        asm.code_limit = code_limit;
        for (at, pc, refund) in std::mem::take(&mut asm.faults) {
            asm.patch(at, asm.bytes.len());
            asm.put(&[0x48, 0x83, 0xc2, refund]); // add rdx,refund
            asm.exit(pc);
        }
        // The lean entry trampoline keeps the append cursor in r12 across
        // all linked blocks. Preserve this callee-saved SysV register and
        // write the cursor back once on exit. The fourth argument is the
        // validated block address; indirect transfers reload the guest table.
        let trampoline = asm.bytes.len();
        if lean {
            template!(asm, lean_entry);
        }
        if asm.exhausted {
            return None;
        }
        let len = asm.bytes.len();
        // SAFETY: allocate a private RW mapping, copy exactly len bytes and
        // seal RX before publishing any entry points. No executable writes.
        unsafe {
            let raw = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE,
                -1,
                0,
            );
            if raw == libc::MAP_FAILED {
                return None;
            }
            if raw.is_null() {
                libc::munmap(raw, len);
                return None;
            }
            std::ptr::copy_nonoverlapping(asm.bytes.as_ptr(), raw.cast(), len);
            if libc::mprotect(raw, len, libc::PROT_READ | libc::PROT_EXEC) != 0 {
                libc::munmap(raw, len);
                return None;
            }
            for e in &mut entries {
                *e = if *e == NO_ENTRY { 0 } else { raw as usize + *e };
            }
            Some(Self {
                code: NonNull::new(raw.cast())?,
                len,
                entries,
                trampoline: raw as usize + trampoline,
            })
        }
    }
}

#[derive(Default)]
pub(super) struct NativeBlocks {
    image: Option<Arc<Image>>,
    /// The checkpoint pass's image ([`FastExecutor::advance_stamps`]), built
    /// at its first call.
    stamp_image: Option<Arc<Image>>,
    stamp_tried: bool,
    /// Translate only the checkpoint pass: the lean stream stays on the
    /// interpreter ([`FastExecutor::with_translated_stamps`]).
    pub(super) stamps_only: bool,
    pub(super) marks: Vec<u8>,
    shadow_pages: Vec<usize>,
    known_pages: usize,
}

impl FastExecutor {
    /// Prepare contiguous memory for optional translation. A failed mapping
    /// or unsupported guest keeps the interpreter available.
    pub fn with_translation(elf: &Elf, input: Vec<u8>) -> Result<Self, ExecutorError> {
        let Ok(memory) = FlatMemory::for_translation() else {
            return Self::new(elf, input);
        };
        let mut vm = Self::with_memory(elf, input, memory)?;
        vm.native = Some(NativeBlocks::default());
        Ok(vm)
    }

    /// [`FastExecutor::with_translation`] translating only the checkpoint
    /// pass ([`FastExecutor::advance_stamps`]): the lean stream's windows
    /// stay on the interpreter.
    pub fn with_translated_stamps(elf: &Elf, input: Vec<u8>) -> Result<Self, ExecutorError> {
        let mut vm = Self::with_translation(elf, input)?;
        if let Some(n) = &mut vm.native {
            n.stamps_only = true;
        }
        Ok(vm)
    }

    /// Start a state-only translated run on the same architectural state
    /// and interpreter fallback as a recording run.
    pub fn new_translated_plain(elf: &Elf, input: Vec<u8>) -> Result<Self, ExecutorError> {
        let mut vm = Self::with_translation(elf, input)?;
        if let Some(n) = &mut vm.native {
            n.compile(vm.ops_base, &vm.ops, false);
        }
        Ok(vm)
    }

    /// Size of the executable images, both forms together, zero while
    /// interpreting ([`FastExecutor::translated_images`]).
    pub fn translated_code_bytes(&self) -> usize {
        let (run, pass) = self.translated_images();
        run + pass
    }

    /// Sizes of the state or lean stream's image and of the checkpoint
    /// pass's image (built at its first window), zero where there is none.
    pub fn translated_images(&self) -> (usize, usize) {
        let len = |image: &Option<Arc<Image>>| image.as_ref().map_or(0, |i| i.len);
        self.native
            .as_ref()
            .map_or((0, 0), |n| (len(&n.image), len(&n.stamp_image)))
    }

    /// Run at most this many instructions, stopping at halt or the block clock limit.
    pub fn advance_state(&mut self, limit: usize) -> Result<usize, ExecutorError> {
        if self.word_history.is_some() || self.history.is_some() {
            return Err(ExecutorError::History(
                "state-only execution requires a run without history".into(),
            ));
        }
        let mut blocks = self.native.take();
        let result = match blocks.as_mut() {
            Some(n) => n.run::<false>(self, limit),
            None => NativeBlocks::default().run::<false>(self, limit),
        };
        self.native = blocks;
        result
    }
}

impl NativeBlocks {
    /// [`FastExecutor::advance_stamps`] on the translated image (built at
    /// the first call; the interpreter where it cannot be built).
    pub(super) fn run_stamps(
        &mut self,
        vm: &mut FastExecutor,
        limit: usize,
    ) -> Result<usize, ExecutorError> {
        let off = || ExecutorError::History("the word history is off".into());
        if !self.stamp_tried {
            self.stamp_tried = true;
            self.stamp_image = Image::cached(vm.ops_base, &vm.ops, true, false);
            if self.stamp_image.is_some() {
                self.marks.resize((FLAT_BYTES >> 12) as usize, 0);
                if self.shadow_pages.is_empty() {
                    self.shadow_pages = vec![0; (FLAT_BYTES >> 16) as usize];
                    self.known_pages = 0;
                }
            }
        }
        let first = vm.cycles;
        let Some(image) = &self.stamp_image else {
            vm.interpret_word_stamps(limit)?;
            return Ok((vm.cycles - first) as usize);
        };
        // Pages the interpreter stamped since the last native run.
        vm.word_history
            .as_mut()
            .ok_or_else(off)?
            .shadow
            .export_new_pages(&mut self.known_pages, &mut self.shadow_pages);
        let mut left = (limit as u64).min((HISTORY_MAX_CYCLES + 1).saturating_sub(first));
        while left != 0 && vm.pc != 0 {
            let index = vm.pc.wrapping_sub(vm.ops_base).rotate_right(2);
            if let Some(&address) = image.entries.get(index as usize)
                && address != 0
            {
                // SAFETY: the trampoline of this sealed image.
                let run: Entry = unsafe { std::mem::transmute(image.trampoline) };
                let budget = left.min(1 << 20);
                let h = vm.word_history.as_mut().ok_or_else(off)?;
                let mut frame = LeanFrame {
                    dirty: self.marks.as_mut_ptr(),
                    cursor: std::ptr::null_mut(),
                    entries: image.entries.as_ptr(),
                    end_ts: cycle_timestamp(vm.cycles + budget) as u32,
                    stamps: h.cells.regs.map(|(_, t)| t as u32),
                    pages: self.shadow_pages.as_ptr(),
                    next: std::ptr::null_mut(),
                    next_end: std::ptr::null_mut(),
                    next_index: 0,
                };
                // SAFETY: as the lean run's call: a sealed entry of this
                // image, every emitted access inside the checked flat range
                // and one dirty chunk, shadow cells only through registered
                // pages; the stamp image writes no record.
                let exit = unsafe {
                    run(
                        vm.regs.as_mut_ptr(),
                        vm.memory.translated_base(),
                        budget,
                        address as *const usize,
                        FLAT_BYTES - 8,
                        (&raw mut frame).cast(),
                    )
                };
                if exit.left < budget {
                    for ((cell, &stamp), &value) in
                        h.cells.regs.iter_mut().zip(&frame.stamps).zip(&vm.regs)
                    {
                        if cell.1 != u64::from(stamp) {
                            *cell = (value, u64::from(stamp));
                        }
                    }
                    h.cells.pc = (
                        exit.pc,
                        cycle_timestamp(vm.cycles + budget - exit.left - 1) + 1,
                    );
                }
                vm.pc = exit.pc;
                let ran = budget - exit.left;
                vm.cycles += ran;
                left -= ran;
                if vm.pc == 0 || left == 0 {
                    break;
                }
                if exit.left == 0 {
                    continue;
                }
            }
            vm.interpret_word_stamps(1)?;
            vm.word_history
                .as_mut()
                .ok_or_else(off)?
                .shadow
                .export_new_pages(&mut self.known_pages, &mut self.shadow_pages);
            left -= 1;
        }
        let done = (vm.cycles - first) as usize;
        if done < limit && vm.pc != 0 {
            return Err(ExecutorError::History(format!(
                "cycle {} is past the {HISTORY_MAX_CYCLES} a history's timestamps hold",
                vm.cycles
            )));
        }
        Ok(done)
    }

    pub(super) fn compile(&mut self, base: u64, ops: &[Op], lean: bool) {
        self.image = Image::cached(base, ops, lean, true);
        if self.image.is_some() {
            self.marks.resize((FLAT_BYTES >> 12) as usize, 0);
            if lean {
                self.shadow_pages = vec![0; (FLAT_BYTES >> 16) as usize];
            }
        }
        self.known_pages = 0;
    }

    pub(super) fn run<const LEAN: bool>(
        &mut self,
        vm: &mut FastExecutor,
        limit: usize,
    ) -> Result<usize, ExecutorError> {
        if LEAN && self.image.is_none() {
            let first = vm.cycles;
            vm.interpret_word_lean(limit)?;
            return Ok((vm.cycles - first) as usize);
        }
        let first = vm.cycles;
        let mut left = (limit as u64).min((HISTORY_MAX_CYCLES + 1).saturating_sub(first));
        while left != 0 && vm.pc != 0 {
            let index = vm.pc.wrapping_sub(vm.ops_base).rotate_right(2);
            if let Some(image) = &self.image
                && let Some(&address) = image.entries.get(index as usize)
                && address != 0
            {
                // SAFETY: address is a sealed entry of this image. VM and
                // marks are exclusively borrowed for the call. Every emitted
                // guest access fits the checked flat range and a single dirty
                // chunk. Shadow pages and both record cursors are bounded.
                let entry = if LEAN { image.trampoline } else { address };
                let run: Entry = unsafe { std::mem::transmute(entry) };
                let mut budget = left;
                let entries = image.entries.as_ptr();
                let dirty = self.marks.as_mut_ptr();
                let flat = vm.memory.translated_base();
                let regs = vm.regs.as_mut_ptr();
                let exit = if LEAN {
                    budget = budget.min(1 << 15);
                    let h = vm.word_history.as_mut().unwrap();
                    let words = &mut h.window.word_accesses;
                    let before = words.len();
                    if words.capacity() == before {
                        words.reserve(256.min(budget as usize));
                    }
                    budget = budget.min((words.capacity() - before) as u64);
                    let next_words = &mut h.window.next_words;
                    if next_words.capacity() == next_words.len() {
                        next_words.reserve(32);
                    }
                    let next = next_words.spare_capacity_mut();
                    let next_end = next.as_mut_ptr_range().end.cast::<WordCell>();
                    let next = next.as_mut_ptr().cast::<WordCell>();
                    let initial_next = next_words.len();
                    let cursor = words.spare_capacity_mut().as_mut_ptr().cast::<WordAccess>();
                    let mut frame = LeanFrame {
                        dirty,
                        cursor,
                        entries,
                        end_ts: cycle_timestamp(vm.cycles + budget) as u32,
                        stamps: h.cells.regs.map(|(_, t)| t as u32),
                        pages: self.shadow_pages.as_ptr(),
                        next,
                        next_end,
                        next_index: initial_next as u32,
                    };
                    let exit = unsafe {
                        run(
                            regs,
                            flat,
                            budget,
                            address as *const usize,
                            FLAT_BYTES - 8,
                            (&raw mut frame).cast(),
                        )
                    };
                    // Each successful native memory op initialized one slot.
                    let added = (frame.cursor as usize - cursor as usize) / size_of::<WordAccess>();
                    assert!(added <= (budget - exit.left) as usize);
                    let new_next = frame.next_index as usize;
                    assert!(new_next <= next_words.capacity() && new_next - initial_next <= added);
                    unsafe {
                        words.set_len(before + added);
                        next_words.set_len(new_next);
                    }

                    if exit.left < budget {
                        for ((cell, &stamp), &value) in
                            h.cells.regs.iter_mut().zip(&frame.stamps).zip(&vm.regs)
                        {
                            if cell.1 != u64::from(stamp) {
                                *cell = (value, u64::from(stamp));
                            }
                        }
                        h.cells.pc = (
                            exit.pc,
                            cycle_timestamp(vm.cycles + budget - exit.left - 1) + 1,
                        );
                    }
                    exit
                } else {
                    unsafe { run(regs, flat, budget, entries, FLAT_BYTES - 8, dirty) }
                };
                vm.pc = exit.pc;
                let ran = budget - exit.left;
                vm.cycles += ran;
                left -= ran;
                if vm.pc == 0 || left == 0 {
                    break;
                }
                if exit.left == 0 {
                    continue;
                }
            }
            if LEAN {
                vm.interpret_word_lean(1)?;
                if self.image.is_some() {
                    vm.word_history
                        .as_mut()
                        .unwrap()
                        .shadow
                        .export_new_pages(&mut self.known_pages, &mut self.shadow_pages);
                }
                left -= 1;
                continue;
            }
            let index = vm.pc.wrapping_sub(vm.ops_base).rotate_right(2);
            let op = vm.ops.get(index as usize).copied().unwrap_or(STEP);
            // An ECALL never runs native code: it is counted here, its number
            // read before the cycle runs.
            if let Some(counts) = vm.ecall_counts.as_deref_mut()
                && op.kind == Kind::Step
                && matches!(vm.instructions.get(vm.pc), Some(Instruction::EcallEbreak))
            {
                counts.add(vm.regs[17]);
            }
            let log = match fast_cycle(op, vm.pc, &mut vm.regs, &mut vm.memory) {
                Some(log) => log,
                None => reference_cycle(
                    vm.pc,
                    &mut vm.regs,
                    &mut vm.memory,
                    &vm.instructions,
                    &mut vm.budget,
                )?,
            };
            vm.pc = log.next_pc;
            vm.cycles += 1;
            left -= 1;
        }
        let done = (vm.cycles - first) as usize;
        if done < limit && vm.pc != 0 {
            return Err(ExecutorError::History(format!(
                "cycle {} is past the {HISTORY_MAX_CYCLES} a history's timestamps hold",
                vm.cycles
            )));
        }
        Ok(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf::Segment;

    #[test]
    fn stops_at_the_last_representable_cycle() {
        let elf = Elf {
            entry_point: 4,
            data: vec![Segment {
                base_addr: 4,
                values: vec![0x00150513, 0xffdff06f],
                is_executable: true,
            }],
        }; // addi a0,a0,1; jal zero,-4
        let mut plain = FastExecutor::new_translated_plain(&elf, vec![]).unwrap();
        let mut lean = FastExecutor::with_translation(&elf, vec![]).unwrap();
        let mut control = FastExecutor::new(&elf, vec![]).unwrap();
        let start = HISTORY_MAX_CYCLES - 2;
        plain.set_cycles(start);
        assert_eq!(plain.advance_state(0).unwrap(), 0);
        assert_eq!(plain.advance_state(3).unwrap(), 3);
        assert!(plain.advance_state(1).is_err());
        for engine in [&mut lean, &mut control] {
            engine.enable_word_history().unwrap();
            engine.enable_lean_stream().unwrap();
            engine.set_cycles(start);
        }
        assert_eq!(
            lean.resume_word_lean(1).unwrap(),
            control.resume_word_lean(1).unwrap()
        );
        assert_eq!(
            lean.resume_word_lean(2).unwrap(),
            control.resume_word_lean(2).unwrap()
        );
        assert_eq!(
            lean.resume_word_lean(1).unwrap_err().to_string(),
            control.resume_word_lean(1).unwrap_err().to_string()
        );
        assert_eq!(lean.cycles(), HISTORY_MAX_CYCLES + 1);
        assert_eq!(lean.pc(), plain.pc());
        assert_eq!(lean.registers().to_array(), plain.registers().to_array());
    }

    /// A program of `n` decoded ops at 0x400: `x10` counted up by `n - 7`
    /// straight-line `addi`s, run three times through a JALR back to the
    /// top, then the halt.
    fn long_program(n: usize) -> Elf {
        let addi = |rd: u32, rs1: u32, imm: u32| (imm & 0xfff) << 20 | rs1 << 15 | rd << 7 | 0x13;
        let mut code = vec![addi(12, 0, 3), addi(13, 0, 0x408)];
        code.resize(n - 5, addi(10, 10, 1));
        code.extend([
            addi(11, 11, 1),
            0x00c5_d463, // bge x11, x12, +8: out after the third round
            0x0006_8067, // jalr x0, 0(x13): back to the first addi of x10
            addi(17, 0, 93),
            0x73, // ecall: halt
        ]);
        assert_eq!(code.len(), n);
        Elf {
            entry_point: 0x400,
            data: vec![Segment {
                base_addr: 0x400,
                values: code,
                is_executable: true,
            }],
        }
    }

    /// `limit` cycles of the translated run and of the interpreter: the same
    /// pc, registers and cycles.
    fn same_as_the_interpreter(elf: &Elf, translated: &mut FastExecutor, limit: usize) {
        let mut control = FastExecutor::new(elf, vec![]).unwrap();
        let ran = translated.advance_state(limit).unwrap();
        assert_eq!(control.advance_state(limit).unwrap(), ran);
        assert_eq!(translated.cycles(), control.cycles());
        assert_eq!(translated.pc(), control.pc());
        assert_eq!(
            translated.registers().to_array(),
            control.registers().to_array()
        );
    }

    /// The block guest's text is over 2^20 decoded ops: a program just over
    /// that is translated (native code, not the interpreter a cycle at a
    /// time) and runs to its halt as the interpreter does; one just over the
    /// 2^22 cap is refused an image and still runs, interpreted.
    #[test]
    fn a_program_over_a_million_ops_is_translated_and_one_over_the_cap_is_not() {
        let n = (1 << 20) + 4096;
        let elf = long_program(n);
        let mut translated = FastExecutor::new_translated_plain(&elf, vec![]).unwrap();
        assert!(
            translated.translated_code_bytes() > 0,
            "no image for {n} ops"
        );
        same_as_the_interpreter(&elf, &mut translated, 5000);
        let mut whole = FastExecutor::new_translated_plain(&elf, vec![]).unwrap();
        same_as_the_interpreter(&elf, &mut whole, usize::MAX >> 1);
        assert_eq!(whole.pc(), 0, "halted");
        assert_eq!(whole.registers().to_array()[10], 3 * (n as u64 - 7));

        let elf = long_program((1 << 22) + 1);
        let mut over = FastExecutor::new_translated_plain(&elf, vec![]).unwrap();
        assert_eq!(over.translated_code_bytes(), 0, "an image over the cap");
        same_as_the_interpreter(&elf, &mut over, 5000);
    }

    /// A short loop at 0x1000 adding `step` to `x10` five times, then the
    /// halt: programs of one base and length whose ops differ by `step`.
    fn stepping_program(step: u32) -> Elf {
        Elf {
            entry_point: 0x1000,
            data: vec![Segment {
                base_addr: 0x1000,
                values: vec![
                    0x0050_0593,              // addi x11, x0, 5
                    step << 20 | 0x0005_0513, // addi x10, x10, step
                    0xfff5_8593,              // addi x11, x11, -1
                    0xfe05_9ce3,              // bne x11, x0, -8
                    0x05d0_0893,              // addi x17, x0, 93
                    0x73,                     // ecall: halt
                ],
                is_executable: true,
            }],
        }
    }

    /// The code budget latches once exhausted (c7cf6e2a9): an image that
    /// needs `need` bytes is refused under every tighter budget, wherever the
    /// budget runs out (an instruction, a fault stub's reservation, the
    /// dispatcher, a stub, the trampoline), with no panic and no image, and is
    /// built at `need` with the same code. Swept over every budget, in the
    /// plain, lean and checkpoint-pass forms, of a program with loads, stores,
    /// a branch, an indirect jump and an ECALL.
    ///
    /// Mutation: `put` emits past the budget (an image is built under it), or
    /// `patch` writes once exhausted (a displacement past the emitted code:
    /// a panic).
    #[test]
    fn an_image_over_its_code_budget_is_refused_under_every_tighter_budget() {
        let addi = |rd: u32, rs1: u32, imm: u32| (imm & 0xfff) << 20 | rs1 << 15 | rd << 7 | 0x13;
        let elf = Elf {
            entry_point: 0x400,
            data: vec![Segment {
                base_addr: 0x400,
                values: vec![
                    addi(10, 10, 1),
                    0x00a1_3023, // sd x10, 0(x2)
                    0x0001_3583, // ld x11, 0(x2)
                    0x0081_2603, // lw x12, 8(x2)
                    0x00a1_01a3, // sb x10, 3(x2)
                    0x00c5_d463, // bge x11, x12, +8
                    0x0006_8067, // jalr x0, 0(x13)
                    addi(17, 0, 93),
                    0x73, // ecall: halt
                ],
                is_executable: true,
            }],
        };
        let vm = FastExecutor::new(&elf, vec![]).unwrap();
        let (base, ops) = (vm.ops_base, vm.ops.clone());
        let code = |image: &Image| {
            // SAFETY: the image's sealed mapping of `len` readable bytes.
            unsafe { std::slice::from_raw_parts(image.code.as_ptr(), image.len) }.to_vec()
        };
        for (lean, records) in [(false, true), (true, true), (true, false)] {
            let full = Image::build(base, &ops, lean, records).expect("the image");
            let need = full.len;
            for limit in 0..need {
                assert!(
                    Image::build_within(base, &ops, lean, records, limit).is_none(),
                    "built under {limit} of {need} bytes (lean {lean}, records {records})"
                );
            }
            let exact = Image::build_within(base, &ops, lean, records, need).expect("at its size");
            assert_eq!(code(&exact), code(&full));
        }
    }

    /// The image cache tells programs apart by their ops: two programs of
    /// one base and length take two images, each runs as its interpreter
    /// run does; the same program in the same form again takes the image
    /// already built, another form builds its own.
    #[test]
    fn the_image_cache_compares_the_ops() {
        let ops = |elf: &Elf| {
            let vm = FastExecutor::new(elf, vec![]).unwrap();
            (vm.ops_base, vm.ops.clone())
        };
        let (one, two) = (stepping_program(1), stepping_program(2));
        let ((base, a), (base_b, b)) = (ops(&one), ops(&two));
        assert_eq!((base, a.len()), (base_b, b.len()));
        assert_ne!(a, b);
        let cache = Mutex::new(Vec::new());
        let first = Image::cached_in(&cache, base, &a, false, true).unwrap();
        let other = Image::cached_in(&cache, base, &b, false, true).unwrap();
        assert!(!Arc::ptr_eq(&first, &other), "another program's image");
        let again = Image::cached_in(&cache, base, &a, false, true).unwrap();
        assert!(Arc::ptr_eq(&first, &again), "the same program built twice");
        let lean = Image::cached_in(&cache, base, &a, true, true).unwrap();
        assert!(!Arc::ptr_eq(&first, &lean), "another form's image");
        let stamps = Image::cached_in(&cache, base, &a, true, false).unwrap();
        assert!(!Arc::ptr_eq(&lean, &stamps), "the pass's image");
        assert_eq!(cache.lock().unwrap().len(), 4);
        // A hit is the most recently used: the next insert past the cap
        // drops the least recently used entry, not the hit.
        let a_hit = Image::cached_in(&cache, base, &a, false, true).unwrap();
        assert!(Arc::ptr_eq(&first, &a_hit));
        for step in 3..3 + CACHED_IMAGES as u32 - 3 {
            let (base, ops) = ops(&stepping_program(step));
            Image::cached_in(&cache, base, &ops, false, true).unwrap();
        }
        assert_eq!(cache.lock().unwrap().len(), CACHED_IMAGES);
        let other_again = Image::cached_in(&cache, base, &b, false, true).unwrap();
        assert!(
            !Arc::ptr_eq(&other, &other_again),
            "the least recently used kept"
        );
        let first_again = Image::cached_in(&cache, base, &a, false, true).unwrap();
        assert!(Arc::ptr_eq(&first, &first_again), "a recent hit evicted");

        // Through the process's cache: each program its own run.
        for (elf, step) in [(&one, 1), (&two, 2), (&one, 1)] {
            let mut vm = FastExecutor::new_translated_plain(elf, vec![]).unwrap();
            assert!(vm.translated_code_bytes() > 0);
            same_as_the_interpreter(elf, &mut vm, 1000);
            assert_eq!(vm.pc(), 0, "halted");
            assert_eq!(vm.registers().to_array()[10], 5 * step);
        }
    }
}
