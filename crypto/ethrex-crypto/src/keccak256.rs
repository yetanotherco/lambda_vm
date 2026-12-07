//! Keccak-256 on the riscv64 guest: one `keccak256` VM call a hash behind a
//! bounded cache of repeated short inputs (`keccak_cache`), on heap copies for
//! a buffer the call refuses.

#[cfg(target_arch = "riscv64")]
pub(crate) static KECCAK_CACHE: crate::keccak_cache::GuestCache =
    crate::keccak_cache::GuestCache::new();

/// Keccak-256 via LambdaVM (riscv64 guest only): one `keccak256` call that
/// absorbs, pads, permutes and squeezes in the VM. The call refuses an input
/// whose last 136-byte block window, or a 32-byte digest, crosses a 2^32
/// address-word boundary (`keccak256_fits`), which a buffer in the private
/// input's region near 2^32 or on the stack can; then it hashes heap copies of
/// both, which it always takes (`HEAP_COPIES_FIT`: the heap ends below
/// 0xC000_0000).
#[cfg(target_arch = "riscv64")]
pub(crate) fn keccak256_via_lambdavm(input: &[u8]) -> [u8; 32] {
    use lambda_vm_syscalls::syscalls;
    let mut out = [0u8; 32];
    if syscalls::keccak256_fits(input, &out) {
        syscalls::keccak256(input, &mut out);
        return out;
    }
    let copy = input.to_vec();
    let mut heap_out = Box::new([0u8; 32]);
    syscalls::keccak256(&copy, &mut heap_out);
    *heap_out
}
