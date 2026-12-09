//! SHA-256 for ethrex's `Crypto::sha256` (the 0x02 precompile and the KZG
//! versioned hash): on the riscv64 guest the padding wrapper over the
//! compression call (`lambda_vm_syscalls::sha256`), whose every call is made
//! on operands the VM serves; on the host the trait's own `sha2` default,
//! since the call exists only in the VM.

/// SHA-256 of `input` through the compression call.
#[cfg(target_arch = "riscv64")]
#[inline]
pub(crate) fn sha256(input: &[u8]) -> [u8; 32] {
    lambda_vm_syscalls::sha256::sha256(input)
}
