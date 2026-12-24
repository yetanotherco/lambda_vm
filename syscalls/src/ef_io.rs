//! EF zkVM IO interface: <https://github.com/eth-act/zkvm-standards/blob/main/standards/io-interface/README.md>
//!
//! Two C-callable functions that match the EF standard so portable applications
//! compile unchanged across zkVMs:
//!
//! - `read_input`: returns a zero-copy pointer + size to the private input.
//! - `write_output`: appends bytes to the public output. Multiple calls
//!   concatenate.
//!
//! On Lambda VM these map to:
//! - `read_input` → memory-mapped private input region at `0xFF000000`
//!   (4-byte LE length prefix at base, data at `+4`).
//! - `write_output` → ECALL #64 (Commit). The trace builder maintains a
//!   running commitment index in synthetic register `x254`, so multiple
//!   ECALLs naturally concatenate at the proof level.

#[cfg(all(target_arch = "riscv64", not(feature = "external-runtime")))]
use core::arch::asm;

#[cfg(all(target_arch = "riscv64", not(feature = "external-runtime")))]
use crate::syscalls::{PRIVATE_INPUT_START, SyscallNumbers, private_input_len};

/// EF IO: return a zero-copy pointer and size for the private input.
///
/// Per the spec this function is idempotent, callable multiple times, and
/// cannot fail. If `buf_size` is 0, the value of `buf_ptr` is unspecified.
/// The size is the prover-written prefix clamped to the host's input cap, as
/// every reader takes it (`syscalls::private_input_len`).
/// Privacy of the input is the guest's responsibility; the VM does not
/// enforce it.
///
/// # Safety
///
/// `buf_ptr` and `buf_size` must be valid, writable pointers.
#[cfg(all(target_arch = "riscv64", not(feature = "external-runtime")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn read_input(buf_ptr: *mut *const u8, buf_size: *mut usize) {
    unsafe {
        let len_ptr = PRIVATE_INPUT_START as *const u32;
        let len = private_input_len(core::ptr::read_volatile(len_ptr));
        *buf_ptr = (PRIVATE_INPUT_START + 4) as *const u8;
        *buf_size = len;
    }
}

/// Append `size` bytes to public output. The executor enforces
/// `MAX_PUBLIC_OUTPUT_TOTAL_SIZE` across all calls. Exceeding it aborts execution.
///
/// # Safety
///
/// `output` must point to `size` readable bytes within guest memory.
#[cfg(all(target_arch = "riscv64", not(feature = "external-runtime")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn write_output(output: *const u8, size: usize) {
    unsafe {
        asm!(
            "ecall",
            // fd = 1 (stdout) in, byte count out — the COPY chip proves both halves,
            // so `a0` must be declared clobbered rather than preserved.
            inout("a0") 1usize => _,
            in("a1") output,
            in("a2") size,
            in("a7") SyscallNumbers::Commit as usize,
        );
    }
}

/// Host-side stub — Lambda VM's IO interface is only implemented for the
/// `riscv64` guest target. Not exported with C linkage on host so the
/// generic name doesn't collide with C dependencies in test builds.
#[cfg(not(target_arch = "riscv64"))]
pub fn read_input(_buf_ptr: *mut *const u8, _buf_size: *mut usize) {
    unimplemented!("read_input is only implemented for riscv64 targets");
}

/// Host-side stub — Lambda VM's IO interface is only implemented for the
/// `riscv64` guest target. Not exported with C linkage on host so the
/// generic name doesn't collide with C dependencies in test builds.
#[cfg(not(target_arch = "riscv64"))]
pub fn write_output(_output: *const u8, _size: usize) {
    unimplemented!("write_output is only implemented for riscv64 targets");
}
