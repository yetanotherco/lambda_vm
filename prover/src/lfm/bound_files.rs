//! Where a process takes its release files from: the program it is bound to ([`bind`]), or the
//! environment words. Every reader of a release file asks [`named`] for its path, every guard
//! [`given`] whether there is one.

use std::path::PathBuf;
use std::sync::OnceLock;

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

/// The release files of the program a process is bound to, in [`FILES`]' order: the digest of the
/// key they were bound under and each file's path (`None`: the program has no such file).
struct Bound {
    id: [u8; 32],
    paths: [Option<PathBuf>; FILES.len()],
    /// The file of the program's own level-1 bodies beside a ROM shared by programs, and the index
    /// digest the program key pins for it. No environment word names such a file.
    own_bodies: Option<OwnBodies>,
}

/// A file of a program's own bodies: its path and the index digest its key pins.
pub(crate) type OwnBodies = (PathBuf, [u8; 32]);

/// The bound program's file of its own bodies, for the reader of the ROM.
#[cfg_attr(
    not(all(feature = "parallel", not(feature = "blake2b-320"))),
    allow(dead_code)
)]
pub(crate) fn own_bodies() -> Option<&'static OwnBodies> {
    match SOURCE.get()? {
        Source::Package(bound) => bound.own_bodies.as_ref(),
        Source::Environment => None,
    }
}

/// Where a process's release files come from.
enum Source {
    Environment,
    #[cfg_attr(
        not(all(
            feature = "parallel",
            feature = "designb-v3",
            not(feature = "blake2b-320")
        )),
        allow(dead_code)
    )]
    Package(Box<Bound>),
}

/// This process's source, decided once: by the first [`bind`], or by the first reader or guard that
/// asks before it. The readers keep what they read for the life of the process, so it never changes,
/// and one cell holds the decision, so a reader beside a bind takes its file from the package or
/// makes the bind refuse.
static SOURCE: OnceLock<Source> = OnceLock::new();

fn at(env: &str) -> Option<usize> {
    FILES.iter().position(|f| f.1 == env)
}

/// The path of the release file `env` names: the bound program's ([`bind`]), else the environment
/// word's. The one place a release file's path comes from.
pub(crate) fn named(env: &str) -> Option<PathBuf> {
    match SOURCE.get_or_init(|| Source::Environment) {
        Source::Package(bound) => bound.paths[at(env)?].clone(),
        Source::Environment => of_word(env, std::env::var_os(env)?),
    }
}

/// The path an environment word's value gives. One that is not Unicode counts as unset, but for a
/// tier file, whose path is then its lossy text.
fn of_word(env: &str, value: std::ffi::OsString) -> Option<PathBuf> {
    match value.into_string() {
        Ok(path) => Some(path.into()),
        Err(raw) => matches!(at(env), Some(TIERS | RANGE_TIERS))
            .then(|| raw.to_string_lossy().into_owned().into()),
    }
}

/// Whether the release file `env` names is given at all: a word set to anything counts, also to
/// what [`named`] takes no path from.
pub(crate) fn given(env: &str) -> bool {
    match SOURCE.get_or_init(|| Source::Environment) {
        Source::Package(bound) => at(env).is_some_and(|at| bound.paths[at].is_some()),
        Source::Environment => std::env::var_os(env).is_some(),
    }
}

/// Refuses a process that is bound to a package, or has a release word in its environment: a package
/// is made and checked without release files. It decides no source: a process may ask, make a package
/// and then bind it.
#[cfg_attr(
    not(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    )),
    allow(dead_code)
)]
pub(crate) fn none_yet() -> Result<(), String> {
    if let Some((name, env)) = in_environment() {
        return Err(format!(
            "{env} names a {name}: a program package is made and checked without release files: refused"
        ));
    }
    if matches!(SOURCE.get(), Some(Source::Package(_))) {
        return Err(
            "this process is bound to a program package: make or check one before, or in a process \
             of its own: refused"
                .into(),
        );
    }
    Ok(())
}

/// The first release file a word of the environment names, by its name and its word.
#[cfg_attr(
    not(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    )),
    allow(dead_code)
)]
fn in_environment() -> Option<(&'static str, &'static str)> {
    FILES
        .into_iter()
        .find(|(_, env)| std::env::var_os(env).is_some())
}

/// Binds this process to one program's release files (`paths` in [`FILES`]' order) under the key of
/// digest `id`, once: the readers hold each file for the life of the process, so a process that read
/// one already, is bound to another program or in another role, or has a release word in its
/// environment is refused.
#[cfg_attr(
    not(all(
        feature = "parallel",
        feature = "designb-v3",
        not(feature = "blake2b-320")
    )),
    allow(dead_code)
)]
pub(crate) fn bind(
    id: [u8; 32],
    paths: [Option<PathBuf>; FILES.len()],
    own_bodies: Option<OwnBodies>,
) -> Result<(), String> {
    if let Some((name, env)) = in_environment() {
        return Err(format!(
            "{env} names a {name} beside a program package, which has its own: refused"
        ));
    }
    match SOURCE.get_or_init(|| {
        Source::Package(Box::new(Bound {
            id,
            paths: paths.clone(),
            own_bodies: own_bodies.clone(),
        }))
    }) {
        Source::Package(bound)
            if bound.id == id && bound.paths == paths && bound.own_bodies == own_bodies =>
        {
            Ok(())
        }
        Source::Package(_) => Err(
            "this process is bound to another program key, or to this one in the other role or from \
             another directory: refused (one program and one role a process)"
                .into(),
        ),
        Source::Environment => Err(
            "this process asked for a release file before a program package was bound, and keeps \
             the answer: refused (bind the package first)"
                .into(),
        ),
    }
}

#[cfg(test)]
const CHILD: &str = "BOUND_FILES_CHILD";

/// The process [`alone`] runs the test `name` in.
#[cfg(test)]
pub(crate) fn child(name: &str, vars: &[(&str, &std::ffi::OsStr)]) -> std::process::Command {
    let mut run = std::process::Command::new(std::env::current_exe().unwrap());
    for (_, env) in FILES {
        run.env_remove(env);
    }
    run.args([name, "--exact", "--nocapture", "--include-ignored"])
        .env(CHILD, "1")
        .envs(vars.iter().copied());
    run
}

/// Runs the test of path `name` in a process of its own with `vars` set and no other release word,
/// and requires it to pass; `true` in that process, where the test goes on. A source is decided once
/// a process, so each case needs one.
#[cfg(test)]
pub(crate) fn alone(name: &str, vars: &[(&str, &std::ffi::OsStr)]) -> bool {
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let out = child(name, vars).output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && said.contains("1 passed"),
        "{said}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alone(name: &str, vars: &[(&str, &std::ffi::OsStr)]) -> bool {
        super::alone(&format!("lfm::bound_files::tests::{name}"), vars)
    }

    fn paths(dir: &str) -> [Option<PathBuf>; FILES.len()] {
        std::array::from_fn(|i| (i != W_LIST).then(|| PathBuf::from(format!("{dir}/{i}"))))
    }

    /// The first bind decides, a second one of the same files is taken, and one of another program
    /// or directory is refused and changes nothing.
    #[test]
    fn a_process_is_bound_once() {
        if !alone("a_process_is_bound_once", &[]) {
            return;
        }
        none_yet().expect("neither bound nor named");
        bind([1; 32], paths("a"), None).expect("the first");
        let e = none_yet().unwrap_err();
        assert!(e.contains("is bound to a program package"), "{e}");
        bind([1; 32], paths("a"), None).expect("the same again");
        for (id, dir) in [([2; 32], "a"), ([1; 32], "b")] {
            let e = bind(id, paths(dir), None).unwrap_err();
            assert!(e.contains("bound to another program"), "{e}");
        }
        assert_eq!(named(FILES[ROM].1), Some("a/2".into()));
        assert!(given(FILES[ROM].1) && !given(FILES[W_LIST].1));
        assert_eq!(named(FILES[W_LIST].1), None);
    }

    /// A reader keeps its answer, so a bind after one is refused, also when the answer was none.
    #[test]
    fn a_bind_after_a_reader_is_refused() {
        if !alone("a_bind_after_a_reader_is_refused", &[]) {
            return;
        }
        assert_eq!(named(FILES[MACROS].1), None);
        let e = bind([1; 32], paths("a"), None).unwrap_err();
        assert!(e.contains("before a program package was bound"), "{e}");
        assert_eq!(named(FILES[MACROS].1), None);
    }

    /// Readers beside a bind: either every one of them reads the package, or the bind is refused and
    /// none does.
    #[test]
    fn readers_beside_a_bind_agree_with_it() {
        if !alone("readers_beside_a_bind_agree_with_it", &[]) {
            return;
        }
        let start = std::sync::Barrier::new(9);
        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        named(FILES[MACROS].1).is_some()
                    })
                })
                .collect();
            start.wait();
            let bound = bind([1; 32], paths("a"), None).is_ok();
            for r in readers {
                assert_eq!(r.join().unwrap(), bound);
            }
        });
    }

    /// A release word beside a package is refused, set to nothing too.
    #[test]
    fn a_release_word_beside_a_package_is_refused() {
        let empty = std::ffi::OsStr::new("");
        if !alone(
            "a_release_word_beside_a_package_is_refused",
            &[(FILES[TIERS].1, empty)],
        ) {
            return;
        }
        let e = bind([1; 32], paths("a"), None).unwrap_err();
        assert!(
            e.contains(FILES[TIERS].1) && e.contains("beside a program package"),
            "{e}"
        );
        let e = none_yet().unwrap_err();
        assert!(e.contains(FILES[TIERS].1), "{e}");
    }

    /// A word that is not Unicode: given, and no path to any reader but a tier file's.
    #[cfg(unix)]
    #[test]
    fn a_word_that_is_not_unicode_names_no_file() {
        use std::os::unix::ffi::OsStrExt as _;
        let raw = std::ffi::OsStr::from_bytes(b"dir\xff/file");
        if !alone(
            "a_word_that_is_not_unicode_names_no_file",
            &FILES.map(|(_, env)| (env, raw)),
        ) {
            return;
        }
        for (i, (_, env)) in FILES.iter().enumerate() {
            assert!(given(env), "{env}");
            let lossy = PathBuf::from("dir\u{fffd}/file");
            let want = [TIERS, RANGE_TIERS].contains(&i).then_some(lossy);
            assert_eq!(named(env), want, "{env}");
        }
    }

    /// A package's directory may have any name the system takes.
    #[cfg(unix)]
    #[test]
    fn a_packages_paths_keep_their_bytes() {
        use std::os::unix::ffi::{OsStrExt as _, OsStringExt as _};
        if !alone("a_packages_paths_keep_their_bytes", &[]) {
            return;
        }
        let raw = PathBuf::from(std::ffi::OsString::from_vec(b"dir\xff/rom.bin".to_vec()));
        let mut paths = paths("a");
        paths[ROM] = Some(raw);
        bind([1; 32], paths, None).expect("bound");
        let named = named(FILES[ROM].1).expect("the ROM");
        assert_eq!(named.as_os_str().as_bytes(), b"dir\xff/rom.bin");
    }
}
