#![no_main]

use std::io::stdout;
use std::io::Write;
use lambda_vm_syscalls as syscalls;

/// This test does not verify the output, it only prints on stdout
#[unsafe(export_name = "main")]
pub fn main() -> i32 {
    syscalls::allocator::init_allocator();
    stdout().write(b"Hello from sys_write!\n").unwrap();
    return 1;
}

// The entry (`-e _vm_entry`): `main`, then the halt call with main's value
// left in a0, which the executor's tests read. The halt call is a run's only
// way out: a return to pc 0 is an error.
core::arch::global_asm!(
    ".globl _vm_entry",
    "_vm_entry:",
    "call main",
    "li a7, 93",
    "ecall",
);
