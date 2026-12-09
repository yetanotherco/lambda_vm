#![no_main]

use lambda_vm_syscalls::syscalls::print_string;

#[unsafe(export_name = "main")]
pub fn main() -> i32 {
    print_string("Hello, World!");
    1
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
