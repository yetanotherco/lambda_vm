//! Commits its private input, of any length, as its output in digest mode.
use lambda_vm_syscalls::{output::commit_output, syscalls::get_private_input_slice};

pub fn main() {
    commit_output(get_private_input_slice());
}
