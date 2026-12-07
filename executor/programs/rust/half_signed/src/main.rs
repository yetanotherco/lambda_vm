#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

fn use_byte(value: u32) -> [u16;2] {
    let bytes = value.to_be_bytes();
    [
        (bytes[0] as u16) << 8 | (bytes[1] as u16),
        (bytes[2] as u16) << 8 | (bytes[3] as u16),
    ]
}

#[unsafe(export_name = "main")]
pub fn main() -> i32 {
    let value: u32 = 0xDEADBEEF;
    let bytes = use_byte(value);
    (bytes[1] as i16 - bytes[0] as i16) as i32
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
