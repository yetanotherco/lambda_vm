use lambda_vm_syscalls as syscalls;
use std::collections::HashMap;

const ITERATIONS: usize = 100;
const MAP_SIZE: usize = 100;

pub fn main() {
    syscalls::allocator::init_allocator();

    let mut sum: u64 = 0;

    for iteration in 0..ITERATIONS {
        let mut map: HashMap<u64, u64> = HashMap::new();

        // Insert entries
        for i in 0..MAP_SIZE {
            let key = (iteration * MAP_SIZE + i) as u64;
            let value = key.wrapping_mul(31);
            map.insert(key, value);
        }

        // Lookup and accumulate
        for i in 0..MAP_SIZE {
            let key = (iteration * MAP_SIZE + i) as u64;
            if let Some(&value) = map.get(&key) {
                sum = sum.wrapping_add(value);
            }
        }
    }

    syscalls::syscalls::commit(&sum.to_le_bytes());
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
