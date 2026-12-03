//! Process declaration for the standalone block base command.

use std::sync::atomic::{AtomicBool, Ordering};

static DECLARED: AtomicBool = AtomicBool::new(false);

/// Declare this process base-only. Idempotent; never undone.
pub fn declare() {
    DECLARED.store(true, Ordering::SeqCst);
}

/// Whether this process declared it proves block bases only.
pub fn declared() -> bool {
    DECLARED.load(Ordering::SeqCst)
}

/// The recursion's refusal in a base-only process: `Err` naming the
/// declaration once [`declare`] ran, `Ok` otherwise. Every recursion entry
/// point calls it before it proves or verifies anything.
pub fn refuse_recursion() -> Result<(), String> {
    if declared() {
        return Err(
            "this process declared it proves block bases only (prove-block-base): no recursion \
             runs in it, over any base"
                .to_string(),
        );
    }
    Ok(())
}
