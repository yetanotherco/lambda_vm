#[cfg(target_arch = "riscv64")]
use core::arch::asm;

/// Memory-mapped private input region start address.
/// Layout: 4-byte LE length prefix at this address, data at +4.
/// The host pre-loads the input; the guest reads directly (no ecall).
/// Must match `executor::vm::memory::PRIVATE_INPUT_START_INDEX`.
#[cfg(target_arch = "riscv64")]
pub const PRIVATE_INPUT_START: usize = 0xFF000000;

/// Maximum private-input length the guest will read, in bytes (512 MiB).
/// The host caps stored input at this size in `Memory::store_private_inputs`,
/// so an honest length prefix is always `<=` this bound; a larger value can only
/// come from a malformed or forged prefix. The reader clamps to this cap so a
/// bogus length can never make the guest fabricate an arbitrarily long slice.
/// Must match `executor::vm::memory::MAX_PRIVATE_INPUT_SIZE`.
#[cfg(any(target_arch = "riscv64", test))]
const MAX_PRIVATE_INPUT_SIZE: usize = 512 * 1024 * 1024;

/// The private input's length from its prover-written prefix, clamped to
/// [`MAX_PRIVATE_INPUT_SIZE`]. Every reader of the region takes its length
/// here ([`get_private_input_slice`], `ef_io::read_input`), so none hands the
/// guest a length no honest host can write.
#[cfg(any(target_arch = "riscv64", test))]
pub(crate) fn private_input_len(prefix: u32) -> usize {
    (prefix as usize).min(MAX_PRIVATE_INPUT_SIZE)
}

#[cfg(target_arch = "riscv64")]
pub enum SyscallNumbers {
    Print = 1,
    Panic = 2,
    Commit = 64,
    Halt = 93,
}

/// Syscall number for Keccak-256 of a buffer (u64::MAX - 4). Must match
/// `executor::...::execution::KECCAK256_SYSCALL_NUMBER`.
#[cfg(target_arch = "riscv64")]
const KECCAK256_SYSCALL_NUMBER: usize = usize::MAX - 4;

/// Syscall number for the ECDSA public-key recovery accelerator (-12 as usize). Must match
/// the executor's `ECREC_SYSCALL_NUMBER`.
#[cfg(target_arch = "riscv64")]
const ECREC_SYSCALL_NUMBER: usize = usize::MAX - 11;

/// Copy-accelerator syscall number, serving `memcpy` and `memmove` (-30 as usize).
/// Must match the executor.
#[cfg(all(
    target_arch = "riscv64",
    not(feature = "fast-memcpy"),
    not(feature = "external-runtime")
))]
pub(crate) const DMA_MEMCPY_SYSCALL_NUMBER: usize = usize::MAX - 29;
/// Maximum bytes sent in one DMA ecall. Larger `memcpy` calls are split by the
/// strong assembly stub so the COPY table's height stays bounded by cycles.
#[cfg(all(
    target_arch = "riscv64",
    not(feature = "fast-memcpy"),
    not(feature = "external-runtime")
))]
pub(crate) const DMA_MEMCPY_MAX_BYTES: usize = 256;

/// `memset` syscall number (-31 as usize). Must match the executor.
#[cfg(all(
    target_arch = "riscv64",
    not(feature = "fast-memcpy"),
    not(feature = "external-runtime")
))]
pub(crate) const DMA_MEMSET_SYSCALL_NUMBER: usize = usize::MAX - 30;

/// Keep this a no-op. The Ecall bus has no Print receiver, so emitting the call
/// would leave LogUp unbalanced and fail verification.
pub fn print_string(_s: &str) {}

/// # Safety
///
/// This function should not be called by the user
/// It is only for rust std internal uses
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_write(_fildes: i32, buf: *const u8, size: usize) -> isize {
    print_string("sys_write called\n");
    let content = unsafe { core::slice::from_raw_parts(buf, size) };
    print_string(&("SYS_WRITE: ".to_owned() + str::from_utf8(content).unwrap_or("<invalid utf8>"))); // Does the print of the sys write
    size.try_into().unwrap_or(-1)
}

#[cfg(target_arch = "riscv64")]
/// # Safety
///
/// This function should not be called by the user
/// It is only for rust std internal uses
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_panic(msg_ptr: *const u8, len: usize) {
    print_string("Sys panic called\n");
    unsafe {
        asm!(
            "ecall",
            in("a0") msg_ptr,
            in("a1") len,
            in("a7") SyscallNumbers::Panic as usize,
        )
    }
}

#[cfg(target_arch = "riscv64")]
pub fn commit(slice: &[u8]) {
    unsafe {
        asm!(
            "ecall",
            // `a0` carries the file descriptor in and the byte count out, so it must
            // be declared clobbered: with a plain `in` the compiler is entitled to
            // assume it still holds 1 afterwards and reuse it, which would read a
            // value the COPY chip proves is `count`.
            inout("a0") 1usize => _,
            in("a1") slice.as_ptr(),
            in("a2") slice.len(),
            in("a7") SyscallNumbers::Commit as usize,
        )
    }
}

#[cfg(not(target_arch = "riscv64"))]
pub fn commit(_slice: &[u8]) {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

/// Read private input bytes from the memory-mapped region at
/// `PRIVATE_INPUT_START = 0xFF000000`.
///
/// The host pre-loads the input before execution; this function reads the
/// 4-byte LE length prefix and then copies the data bytes into a new `Vec`.
/// No ecall is performed — it's a plain memory read (ZisK-style).
#[cfg(target_arch = "riscv64")]
pub fn get_private_input() -> Vec<u8> {
    // Copy the borrowed private-input bytes into an owned `Vec`. The raw-pointer
    // read (length prefix + data slice) and its single `unsafe` block live in
    // `get_private_input_slice`, so the memory layout is defined in one place.
    get_private_input_slice().to_vec()
}

#[cfg(not(target_arch = "riscv64"))]
pub fn get_private_input() -> Vec<u8> {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

/// Borrow the private input bytes in place from the memory-mapped region —
/// no copy, no allocation. Same layout as [`get_private_input`]; the returned
/// slice starts at `PRIVATE_INPUT_START + 4` (a 4-aligned address) and lives
/// for the whole execution (the host never remaps the region).
#[cfg(target_arch = "riscv64")]
pub fn get_private_input_slice() -> &'static [u8] {
    // SAFETY: The host pre-loads private input at PRIVATE_INPUT_START before
    // execution and never remaps it afterward, so the returned slice is valid
    // for the `'static` lifetime of the guest's single-threaded execution
    // region, which stays mapped and unmodified for the whole execution.
    let len_ptr = PRIVATE_INPUT_START as *const u32;
    // Bound the slice by the host's input limit. The prover-written length
    // prefix may claim more bytes than the reserved region can hold.
    let len = private_input_len(unsafe { core::ptr::read_volatile(len_ptr) });
    let data_ptr = (PRIVATE_INPUT_START + 4) as *const u8;
    unsafe { core::slice::from_raw_parts(data_ptr, len) }
}

#[cfg(not(target_arch = "riscv64"))]
pub fn get_private_input_slice() -> &'static [u8] {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

#[cfg(target_arch = "riscv64")]
pub fn sys_halt() -> ! {
    // NOTE: no print_string here — the Print ecall is unmatched on the Ecall bus
    // and would cause a verification failure.
    unsafe {
        asm!(
            "ecall",
            in("a0") 0usize, // exit_code = 0 (enforced by HALT read on x10)
            in("a7") SyscallNumbers::Halt as usize,
        );
    }
    unreachable!()
}

#[cfg(not(target_arch = "riscv64"))]
pub fn sys_halt() -> ! {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

/// Whether [`keccak256`] accepts these addresses — a sufficient form of the
/// executor's `keccak256_addresses_ok`, cheap enough to run before every call:
/// every input block's 136-byte window, and the 32-byte output, stay below one
/// `2^32` boundary of the low address word. (`136·(⌊len/136⌋ + 1) ≤ len + 136`,
/// so this refuses at most a few calls the VM would take; a caller hashes heap
/// copies for those, which always fit: [`HEAP_COPIES_FIT`].)
#[inline(always)]
pub fn keccak256_fits(input: &[u8], out: &[u8; 32]) -> bool {
    keccak256_addresses_ok(
        input.as_ptr() as u64,
        input.len() as u64,
        out.as_ptr() as u64,
    )
}

/// [`keccak256_fits`] on raw addresses: the input at `ptr`, `len` bytes, and
/// the digest at `out`.
#[inline(always)]
pub fn keccak256_addresses_ok(ptr: u64, len: u64, out: u64) -> bool {
    const TOP: u64 = 1 << 32;
    let ptr_lo = ptr & (TOP - 1);
    let out_lo = out & (TOP - 1);
    // `len < 2^32` first, so the sum below cannot overflow.
    len < TOP && ptr_lo + len + 136 <= TOP && out_lo + 32 <= TOP
}

/// Every heap buffer and heap digest [`keccak256_fits`]: the heap ends at
/// `MAX_MEMORY_SIZE` (0xC000_0000), 136 bytes and more below `2^32`, so a
/// heap allocation's last block window and a heap digest stay in the low
/// address word. What lets a caller hash heap copies of the buffers the call
/// refuses.
pub const HEAP_COPIES_FIT: bool = (crate::allocator::MAX_MEMORY_SIZE as u64) + 136 <= 1 << 32;
const _: () = assert!(HEAP_COPIES_FIT);

#[cfg(target_arch = "riscv64")]
/// Keccak-256 of `input` into `out`, in one VM call (the KECCAK table's sponge
/// mode). The caller checks [`keccak256_fits`] first: the VM refuses operands
/// whose blocks cross a `2^32` address-word boundary.
pub fn keccak256(input: &[u8], out: &mut [u8; 32]) {
    unsafe {
        asm!(
            "ecall",
            in("a0") input.as_ptr(),
            in("a1") input.len(),
            in("a2") out.as_mut_ptr(),
            in("a7") KECCAK256_SYSCALL_NUMBER,
            options(nostack),
        )
    }
}

#[cfg(not(target_arch = "riscv64"))]
/// Keccak-256 of `input` into `out`, in one VM call.
pub fn keccak256(_input: &[u8], _out: &mut [u8; 32]) {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

/// Check the ECREC executor's address bounds before calling [`ecrecover`].
/// Each operand (72-byte output, 64-byte signature and 32-byte hash) must be
/// 8-aligned and stay within one `2^32` address word. Signature and hash must
/// be disjoint. The caller supplies parity as `recid & 1`.
#[inline(always)]
pub fn ecrecover_fits(out: &[u8; 72], sig: &[u8; 64], msg: &[u8; 32]) -> bool {
    ecrecover_addresses_ok(
        out.as_ptr() as u64,
        sig.as_ptr() as u64,
        msg.as_ptr() as u64,
    )
}

/// [`ecrecover_fits`] on raw addresses.
#[inline(always)]
pub fn ecrecover_addresses_ok(out: u64, sig: u64, msg: u64) -> bool {
    const TOP: u64 = 1 << 32;
    let below_boundary = |addr: u64, last: u64| (addr & (TOP - 1)) + last < TOP;
    below_boundary(out, 71)
        && below_boundary(sig, 63)
        && below_boundary(msg, 31)
        && !(sig < msg.wrapping_add(32) && msg < sig.wrapping_add(64))
        && [out, sig, msg].iter().all(|a| a % 8 == 0)
}

#[cfg(target_arch = "riscv64")]
/// Recover a secp256k1 key with ECREC. `sig` is `r ‖ s`, `msg` is the hash,
/// and `parity` is the low recovery bit. Signature, hash and output coordinates
/// are 32-byte big-endian values. `out` may alias either of the disjoint inputs.
///
/// The little-endian status after `Q.x ‖ Q.y` is 0 for a proven key, 2 for no
/// key and 1 for a bail. Range-check `r` and `s` in `[1, N)` when the caller
/// must distinguish out-of-range signatures from failed recovery. For
/// in-range scalars, ECREC proves status 2 when `r` has no curve point or
/// the two recovery terms cancel at infinity. The key bytes are zero on 1 or 2.
///
/// A bail is unconstrained, so recompute in software even for a valid signature.
/// Prefill a nonzero status so missing output also leads to recomputation.
pub fn ecrecover(out: &mut [u8; 72], sig: &[u8; 64], msg: &[u8; 32], parity: u64) {
    unsafe {
        asm!(
            "ecall",
            in("a0") out.as_mut_ptr(), // x10 = address to write the key and status
            in("a1") sig.as_ptr(),     // x11 = address of r ‖ s
            in("a2") msg.as_ptr(),     // x12 = address of the message hash
            in("a3") parity,           // x13 = parity of R's y
            in("a7") ECREC_SYSCALL_NUMBER,
        )
    }
}

#[cfg(not(target_arch = "riscv64"))]
/// Recover the secp256k1 public key of an ECDSA signature via the ECREC accelerator.
pub fn ecrecover(_out: &mut [u8; 72], _sig: &[u8; 64], _msg: &[u8; 32], _parity: u64) {
    unimplemented!("syscalls are only implemented for riscv64 targets");
}

// =============================================================================
// Stub implementations for unsupported std functions
// These functions are required by Rust's std zkvm module but are not supported
// in Lambda VM. They will panic at runtime if called.
// =============================================================================

/// # Safety
///
/// This function is not supported in Lambda VM.
/// It will panic if called.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_read(_fd: u32, _buf: *mut u8, _nbytes: usize) -> usize {
    panic!("sys_read is not supported: io::Read for Stdin is not implemented in Lambda VM");
}

/// # Safety
///
/// This function is not supported in Lambda VM.
/// It will panic if called.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_argc() -> usize {
    panic!("sys_argc is not supported: command-line arguments are not available in Lambda VM");
}

/// # Safety
///
/// This function is not supported in Lambda VM.
/// It will panic if called.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sys_argv(_buf: *mut u32, _buf_nwords: usize, _arg_idx: usize) -> usize {
    panic!("sys_argv is not supported: command-line arguments are not available in Lambda VM");
}

#[cfg(test)]
mod private_input_len_tests {
    use super::{MAX_PRIVATE_INPUT_SIZE, private_input_len};

    /// A prefix at or below the host's cap is taken as written; one above
    /// it (only a forged prefix can be) is clamped to the cap.
    #[test]
    fn a_prefix_above_the_cap_is_clamped() {
        assert_eq!(MAX_PRIVATE_INPUT_SIZE, 512 * 1024 * 1024);
        for prefix in [0u32, 1, 4096, (512 << 20) - 1, 512 << 20] {
            assert_eq!(private_input_len(prefix), prefix as usize);
        }
        for prefix in [(512 << 20) + 1, 1 << 31, u32::MAX] {
            assert_eq!(private_input_len(prefix), MAX_PRIVATE_INPUT_SIZE);
        }
    }
}

#[cfg(test)]
mod keccak256_fits_tests {
    use super::keccak256_addresses_ok as ok;

    const TOP: u64 = 1 << 32;

    /// A buffer at a synthetic pointer near `2^32` (the private input's region
    /// ends there) whose last 136-byte block window crosses the boundary is
    /// refused, even when the buffer itself ends below it; so is a digest that
    /// crosses it. The same addresses one byte lower fit.
    #[test]
    fn a_window_or_a_digest_across_the_low_word_boundary_does_not_fit() {
        assert!(ok(TOP - 136 - 100, 100, 0x2000));
        assert!(!ok(TOP - 135 - 100, 100, 0x2000));
        // The buffer ends within 136 bytes below 2^32.
        assert!(!ok(TOP - 200, 100, 0x2000));
        assert!(ok(TOP - 136, 0, 0x2000));
        assert!(!ok(TOP - 135, 0, 0x2000));
        assert!(ok(0x1000, 100, TOP - 32));
        assert!(!ok(0x1000, 100, TOP - 31));
        // The same at a nonzero high word, and a length of 2^32.
        assert!(!ok(3 * TOP - 200, 100, 0x2000));
        assert!(!ok(0, TOP, 0x2000));
    }

    /// Any buffer and digest inside the heap (`[0, MAX_MEMORY_SIZE)`) fit: the
    /// fallback's heap copies are always taken.
    #[test]
    fn every_heap_buffer_fits() {
        let end = crate::allocator::MAX_MEMORY_SIZE as u64;
        assert!(super::HEAP_COPIES_FIT);
        for len in [0, 1, 135, 136, 137, 1 << 20, end / 2, end - 0x1000] {
            assert!(
                ok(end - len, len, end - 32),
                "{len} bytes ending at the heap's end"
            );
            assert!(
                ok(0x1000, len.min(end - 0x1000), 0x1000),
                "{len} bytes at the heap's start"
            );
        }
    }
}

#[cfg(test)]
mod ecrecover_fits_tests {
    use super::ecrecover_addresses_ok as ok;

    #[test]
    fn disjoint_operands_below_the_boundary_fit() {
        assert!(ok(0x1000, 0x2000, 0x3000));
        // The hash right after the signature, and right before it.
        assert!(ok(0x1000, 0x2000, 0x2040));
        assert!(ok(0x1000, 0x2000, 0x1fe0));
        // The output may alias either input.
        assert!(ok(0x2000, 0x2000, 0x3000));
        // High address words are free.
        assert!(ok(0xffff_ffff_0000_1000, 0x7_0000_2000, 0x7_0000_3000));
    }

    #[test]
    fn an_unaligned_operand_does_not_fit() {
        assert!(!ok(0x1004, 0x2000, 0x3000));
        assert!(!ok(0x1000, 0x2001, 0x3000));
        assert!(!ok(0x1000, 0x2000, 0x3007));
    }

    #[test]
    fn overlapping_signature_and_hash_do_not_fit() {
        assert!(!ok(0x1000, 0x2000, 0x2000));
        assert!(!ok(0x1000, 0x2000, 0x203f));
        assert!(!ok(0x1000, 0x2000, 0x1fe1));
    }

    #[test]
    fn an_operand_across_a_low_word_boundary_does_not_fit() {
        const TOP: u64 = 1 << 32;
        // The last byte exactly at 2^32 − 1 fits; one further does not.
        assert!(ok(TOP - 72, 0x2000, 0x3000));
        assert!(!ok(TOP - 71, 0x2000, 0x3000));
        assert!(ok(0x1000, TOP - 64, 0x3000));
        assert!(!ok(0x1000, TOP - 63, 0x3000));
        assert!(ok(0x1000, 0x2000, TOP - 32));
        assert!(!ok(0x1000, 0x2000, TOP - 31));
        // The same at a nonzero high word.
        assert!(!ok(0x1000, 0x2000, 5 * TOP - 31));
    }
}
