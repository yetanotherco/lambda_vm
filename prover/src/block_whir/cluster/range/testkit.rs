//! Test-only helpers of the parent module, kept out of its shipped code.

use super::*;

pub(in crate::block_whir) fn tamper_boundary(
    logs: &mut Vec<executor::vm::logs::Log>,
    history: &mut Option<executor::vm::history::WindowHistory>,
) {
    // Cycles 4..8 of test_commit_4 start with sb t0, 1(sp) and end with
    // addi t0, zero, 0xDD. This worker owns only that window.
    let fault = std::env::var("LAMBDA_VM_CLUSTER_TEST_FAULT");
    let fault = match fault.as_deref() {
        Ok(fault @ ("boundary-register" | "boundary-memory" | "boundary-drop-cycle")) => fault,
        _ => return,
    };
    let history = history.as_mut().expect("boundary history");
    assert_eq!(history.first, 4);
    match fault {
        "boundary-register" => {
            history.registers.as_mut().unwrap().regs[5].0 ^= 1;
            if !history.lean {
                logs[0].src2_val ^= 1;
            }
        }
        "boundary-memory" => history.word_accesses[0].word ^= 1,
        _ if history.lean => history.cycles -= 1,
        _ => {
            logs.pop().unwrap();
            history.extras.pop().unwrap();
        }
    }
}

/// An explicit cut list runs the same range builder in one process. With
/// in-process workers, the same list is built concurrently.
pub(in crate::block_whir) fn configured() -> Result<Option<Vec<usize>>, Error> {
    match std::env::var("LAMBDA_VM_CLUSTER_WINDOWS") {
        Ok(word) if word == "-" => Ok(Some(Vec::new())),
        Ok(word) => parse_cuts(&word).map(Some),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(invalid(&format!("LAMBDA_VM_CLUSTER_WINDOWS: {e}"))),
    }
}
