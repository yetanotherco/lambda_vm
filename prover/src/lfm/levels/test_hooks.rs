use super::super::wlfm_leg::faults::{self, DigestFault, DigestGuard};
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Hooks {
    /// Level `n`'s emitted program forged (1 or 2): its first
    /// zero-divisor assertion a multiply ([`super::forged_for_test`]).
    pub(crate) forge_level: Option<usize>,
    /// The verifier's host check of level 1's columns left out
    /// ([`super::verify_levels_digested`]).
    pub(crate) skip_digested_check: bool,
    /// One cell of the prover's own level-1 columns changed before its
    /// check of level 1's claims against them
    /// ([`super::super::wlfm::check_claims_against_columns`]): the
    /// prover's columns and its trace's prefix disagree, as under a fill
    /// fault.
    pub(crate) fault_level1_columns: bool,
    /// A fault in the verifier's derivation of level 1 in pieces
    /// ([`super::level1_in_pieces`]).
    pub(crate) pieces: PiecesFault,
}

/// A fault in the derivation of level 1 in pieces, each the mutant of
/// one of its rules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PiecesFault {
    #[default]
    None,
    /// The count pass's addresses of the first group one more.
    CountOff,
    /// The first group's first declared cell left out.
    DeclaredLeftOut,
    /// One read from outside dropped from the tail's output.
    OutsideReadDropped,
    /// The first group's first declared cell's count read a row down.
    CountMoved,
    /// A panic while a piece is checked.
    PanicInPiece,
    /// The tail's first seed moved to its second seed's address.
    SeedMoved,
}

std::thread_local! {
    static HOOKS: Cell<Hooks> = const {
        Cell::new(Hooks {
            forge_level: None,
            skip_digested_check: false,
            fault_level1_columns: false,
            pieces: PiecesFault::None,
        })
    };
}

/// This thread's hooks.
pub(crate) fn get() -> Hooks {
    HOOKS.with(Cell::get)
}

/// Restores this thread's earlier hooks when dropped.
pub(crate) struct Guard(Hooks);

impl Drop for Guard {
    fn drop(&mut self) {
        HOOKS.with(|c| c.set(self.0));
    }
}

fn set(hooks: Hooks) -> Guard {
    Guard(HOOKS.with(|c| c.replace(hooks)))
}

/// Level `level`'s emitted program forged by the prover this thread
/// calls, until the guard drops.
pub(crate) fn forge_level(level: usize) -> Guard {
    set(Hooks {
        forge_level: Some(level),
        ..get()
    })
}

/// The host's check of level 1's columns left out of the verifier this
/// thread calls, until the guard drops.
pub(crate) fn skip_digested_check() -> Guard {
    set(Hooks {
        skip_digested_check: true,
        ..get()
    })
}

/// One cell of level 1's columns changed in the prover this thread
/// calls, after level 1's prove and before the prover checks its claims
/// against them, until the guard drops.
pub(crate) fn fault_level1_columns() -> Guard {
    set(Hooks {
        fault_level1_columns: true,
        ..get()
    })
}

/// `fault` in the derivation of level 1 in pieces this thread calls,
/// until the guard drops.
pub(crate) fn pieces_fault(fault: PiecesFault) -> Guard {
    set(Hooks {
        pieces: fault,
        ..get()
    })
}

/// What the levels' prover carries from its caller's thread onto its
/// own: the caller's hooks and its leg digest fault.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Carried {
    hooks: Hooks,
    digest: DigestFault,
}

impl Carried {
    /// The calling thread's, read once.
    pub(crate) fn capture() -> Self {
        Self {
            hooks: get(),
            digest: faults::get_digest(),
        }
    }

    /// Whether level `level`'s program is forged.
    pub(crate) fn forges(&self, level: usize) -> bool {
        self.hooks.forge_level == Some(level)
    }

    /// Whether the caller faulted the leg's columns digest.
    pub(crate) fn faults_the_digest(&self) -> bool {
        self.digest != DigestFault::None
    }

    /// Whether the caller faulted the prover's own level-1 columns.
    pub(crate) fn faults_level1_columns(&self) -> bool {
        self.hooks.fault_level1_columns
    }

    /// Installed on the current thread (a driver's) until both guards
    /// drop.
    pub(crate) fn install(self) -> (Guard, DigestGuard) {
        (set(self.hooks), faults::set_digest(self.digest))
    }
}
