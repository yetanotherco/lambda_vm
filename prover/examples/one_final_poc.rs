extern crate lambda_vm_prover as prover;

prover::require_production_build!();

#[path = "../../bin/cli/src/proof_process.rs"]
mod proof_process;

fn main() -> std::process::ExitCode {
    prover::alloc_purge::install(proof_process::allocator::HOOKS);
    for line in proof_process::posture_lines() {
        eprintln!("{line}");
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    match prover::lfm::levels::one_final::run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
