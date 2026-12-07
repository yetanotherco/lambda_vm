#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

fn fib(n: u32) -> u32 {
    match n {
        0 => 0,
        1 => 1,
        _ => fib(n - 1) + fib(n - 2),
    }
}

#[unsafe(no_mangle)]
pub fn main() -> u32 {
    fib(26)
}

// The entry (`-e _vm_entry`): `main`, then the halt call with exit code 0.
// The halt call is a run's only way out: a return to pc 0 is an error.
core::arch::global_asm!(
    ".globl _vm_entry",
    "_vm_entry:",
    "call main",
    "li a0, 0",
    "li a7, 93",
    "ecall",
);
