#![no_main]

use std::collections::HashMap;
use lambda_vm_syscalls as syscalls;

#[unsafe(export_name = "main")]
pub fn main() -> i32 {
    syscalls::allocator::init_allocator();
    let mut map = HashMap::new();
    map.insert("one", 1);
    map.insert("two", 2);
    return map["two"] + map["one"];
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
