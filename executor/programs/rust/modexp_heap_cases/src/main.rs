//! MODEXP before Osaka on a guest heap that is almost full, called the way the
//! ethrex block guest calls it: ethrex's precompile entry
//! (`ethrex_levm::precompiles::execute_precompile`, under Prague) with the
//! block guest's crypto provider (`LambdaVmEcsmCrypto`). The driver is
//! `tooling/ethrex-tests/tests/modexp_heap.rs`.
//!
//! The guest heap is a fixed range that is never freed, and a block can fill
//! it through its own earlier transactions (every CALL copies its arguments
//! into a fresh buffer). A MODEXP call whose operand padding then does not fit
//! must stop the guest, so that nothing can be proved: every other client
//! computes that call, and reporting it as failed would let a block go on down
//! a branch no other client takes.
//!
//! The private input is `gas u64 ‖ free u64 ‖ calldata` (little-endian). The
//! guest copies the calldata, then allocates (without touching) every heap byte
//! but `free`, then makes one MODEXP call with `gas` and commits one record:
//! `status u8 ‖ gas used u64 ‖ len u32 ‖ output`, status 0 for success, 1 for
//! an exceptional halt and 2 for any other error (gas and length 0). If the
//! heap does not end where this guest expects it, it commits `0xEE ‖ code u8`
//! instead.

use core::alloc::Layout;

use ethrex_common::types::Fork;
use ethrex_common::{Address, Bytes};
use ethrex_levm::errors::VMError;
use ethrex_levm::precompiles::execute_precompile;
use lambda_vm_ethrex_crypto::LambdaVmEcsmCrypto;
use lambda_vm_syscalls::syscalls;

/// Where the guest heap ends: `MAX_MEMORY_SIZE` in `syscalls/src/allocator.rs`.
/// Checked at run time below: the fill must fit and no more than `free` bytes
/// may be left after it.
const HEAP_END: usize = 0xC000_0000;

/// The heap does not end at [`HEAP_END`]: the fill did not fit, or more than
/// the requested free bytes are left after it.
const HEAP_ENDS_BEFORE: u8 = 1;
const HEAP_ENDS_AFTER: u8 = 2;

/// Allocates `size` bytes (alignment 1) and never frees them; null when the
/// heap cannot provide them. `std::alloc::alloc` reports a failure as null
/// rather than stopping the guest, and the bump allocator does not move its
/// cursor on a failure, so a failed probe leaves the heap as it was. The
/// pointer goes through `black_box`: the compiler may otherwise remove an
/// allocation whose memory is never used and take it as successful.
fn leak(size: usize) -> *mut u8 {
    let layout = Layout::from_size_align(size, 1).unwrap();
    // SAFETY: `size` is nonzero at every call site.
    core::hint::black_box(unsafe { std::alloc::alloc(layout) })
}

pub fn main() {
    let input = syscalls::get_private_input_slice();
    let (head, calldata) = input.split_at(16);
    let start_gas = u64::from_le_bytes(head[..8].try_into().unwrap());
    let free = u64::from_le_bytes(head[8..].try_into().unwrap()) as usize;
    // Everything the call's caller allocates, before the heap is filled.
    let calldata = Bytes::copy_from_slice(calldata);
    let mut address = [0u8; 20];
    address[19] = 0x05;
    let address = Address::from(address);
    let mut output = Vec::with_capacity(64);

    // Fill the heap up to `free` bytes before its end. The fill is never
    // written, so it costs the proof no page.
    let cursor = leak(1) as usize;
    let fill = HEAP_END
        .checked_sub(cursor + 1)
        .and_then(|left| left.checked_sub(free))
        .filter(|&fill| fill > 0);
    if fill.is_none_or(|fill| leak(fill).is_null()) {
        syscalls::commit(&[0xEE, HEAP_ENDS_BEFORE]);
        return;
    }
    if !leak(free + 1).is_null() {
        syscalls::commit(&[0xEE, HEAP_ENDS_AFTER]);
        return;
    }

    let mut gas = start_gas;
    let result = execute_precompile(
        address,
        &calldata,
        &mut gas,
        Fork::Prague,
        None,
        &LambdaVmEcsmCrypto,
        None,
    );
    match result {
        Ok(out) => {
            output.push(0);
            output.extend_from_slice(&(start_gas - gas).to_le_bytes());
            output.extend_from_slice(&(out.len() as u32).to_le_bytes());
            output.extend_from_slice(&out);
        }
        Err(error) => {
            output.push(match error {
                VMError::ExceptionalHalt(_) => 1,
                _ => 2,
            });
            output.extend_from_slice(&[0u8; 12]);
        }
    }
    syscalls::commit(&output);
}
