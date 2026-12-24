//! Where a process takes its release files from: the program it is bound to ([`bind`]), or the
//! environment words. Every reader of a release file asks [`named`] for its path.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// The release files by the environment word that names each, in the wire's order.
pub(crate) const FILES: [(&str, &str); 6] = [
    ("release macros", "LAMBDA_DESIGNB_MACROS"),
    ("K / C and piece bundle", "LAMBDA_DESIGNB_KC_BUNDLE"),
    ("level-1 ROM", "LAMBDA_DESIGNB_KEY"),
    ("one-card tier file", "LAMBDA_DESIGNB_TIERS"),
    ("range tier file", "LAMBDA_DESIGNB_RANGE_TIERS"),
    ("W list", "LAMBDA_DESIGNB_W_LIST"),
];

/// The files' places in [`FILES`].
pub(crate) const MACROS: usize = 0;
pub(crate) const BUNDLE: usize = 1;
pub(crate) const ROM: usize = 2;
pub(crate) const TIERS: usize = 3;
pub(crate) const RANGE_TIERS: usize = 4;
pub(crate) const W_LIST: usize = 5;

/// The release files of the program this process is bound to, in [`FILES`]' order: the digest of the
/// key they were bound under and each file's path (`None`: the program has no such file).
#[cfg_attr(
    not(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    )),
    allow(dead_code)
)]
struct Bound {
    id: [u8; 32],
    paths: [Option<String>; FILES.len()],
}

static BOUND: OnceLock<Bound> = OnceLock::new();

/// Whether a reader asked for a file before a program was bound ([`bind`] then refuses: the readers
/// keep what they read for the life of the process).
static ASKED: AtomicBool = AtomicBool::new(false);

/// The path of the release file `env` names: the bound program's ([`bind`]), else the environment
/// word's. The one place a release file's path comes from.
pub(crate) fn named(env: &str) -> Option<String> {
    if let Some(bound) = BOUND.get() {
        let at = FILES.iter().position(|f| f.1 == env)?;
        return bound.paths[at].clone();
    }
    ASKED.store(true, Ordering::SeqCst);
    std::env::var_os(env).map(|path| path.to_string_lossy().into_owned())
}

/// Binds this process to one program's release files (`paths` in [`FILES`]' order) under the key of
/// digest `id`, once: the readers hold each file for the life of the process, so a process that read
/// one already, is bound to another program, or has a release word in its environment is refused.
#[cfg_attr(
    not(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    )),
    allow(dead_code)
)]
pub(crate) fn bind(id: [u8; 32], paths: [Option<String>; FILES.len()]) -> Result<(), String> {
    if let Some((name, env)) = FILES.iter().find(|f| std::env::var_os(f.1).is_some()) {
        return Err(format!(
            "{env} names a {name} beside a program package, which has its own: refused"
        ));
    }
    let fresh = BOUND.get().is_none();
    if fresh && ASKED.load(Ordering::SeqCst) {
        return Err(
            "a program package is bound before any release file is read: refused".to_string(),
        );
    }
    let bound = BOUND.get_or_init(|| Bound {
        id,
        paths: paths.clone(),
    });
    if bound.id != id || bound.paths != paths {
        return Err("this process is bound to another program: refused (one a process)".into());
    }
    Ok(())
}

/// Whether this process is bound to a program ([`bind`]).
pub(crate) fn is_bound() -> bool {
    BOUND.get().is_some()
}
