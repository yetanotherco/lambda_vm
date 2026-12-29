//! What a prover bound to a program package knows of its level-1 bodies: which templates the package's
//! ROM and its file of the program's own bodies hold. The prove derives each template of its own level
//! 1 beside the proof ([`super::sched2::items::prover_v3_items`]'s check); that thread asks here, and
//! level 1 leaves its own thread only with the answer ([`join`]). A run whose proof the package's
//! verifier would refuse for a missing body is so refused before level 1 is proved.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock, PoisonError, mpsc};
use std::time::Instant;

use super::{Body, RomMap, template_difference, verify};

/// The templates of a package.
pub(crate) struct Held {
    /// The ROM's, by id: its index is held to the key's pin, and no body of it is read here.
    shared: HashSet<u128>,
    /// The program's own, whole.
    own: RomMap,
}

/// The bound package's templates: a process is bound to one package.
static HELD: OnceLock<Held> = OnceLock::new();

type Verdict = Result<String, String>;

/// The verdict to come on the level 1 whose check began last. One a process: two proves that overlap could
/// take each other's. No command runs two in a process bound to a package, and a library caller is told so
/// ([`crate::lfm::program_key::Prover::bind`]).
static VERDICT: Mutex<Option<mpsc::Receiver<Verdict>>> = Mutex::new(None);

fn verdict() -> std::sync::MutexGuard<'static, Option<mpsc::Receiver<Verdict>>> {
    VERDICT.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Held {
    /// The ROM file `rom` under its pin, and the file of own bodies where the package has one. Each pin
    /// is compared before anything of its file is parsed.
    pub(crate) fn read(
        rom: (&Path, [u8; 32]),
        own: Option<(&Path, [u8; 32])>,
    ) -> Result<Self, String> {
        let shared = verify::pinned_ids(rom.0, &rom.1)?;
        let own = match own {
            None => RomMap::default(),
            Some((path, pin)) => {
                let named = |e: String| format!("{}: {e}", path.display());
                let bytes = std::fs::read(path).map_err(|e| named(e.to_string()))?;
                verify::own_bodies_of(&bytes, &pin, |h| shared.contains(h)).map_err(named)?
            }
        };
        Ok(Self { shared, own })
    }

    /// Keeps this package's templates for the process's proofs. A package with the VM's empty ROM is not
    /// kept: its verifier derives every body itself, so a proof under it can lack none.
    pub(crate) fn keep(self) {
        if !self.shared.is_empty() {
            let _ = HELD.set(self);
        }
    }

    /// Of the templates `needed`: how many the package's ROM holds, and how many the program's own file.
    pub(crate) fn count(&self, needed: &RomMap) -> (usize, usize) {
        let of = |held: &dyn Fn(&u128) -> bool| needed.keys().filter(|h| held(h)).count();
        (
            of(&|h| self.shared.contains(h)),
            of(&|h| self.own.contains_key(h)),
        )
    }

    /// Whether the package's verifier finds each template of `needed` where it looks for it: in the ROM,
    /// or in the program's own file, there the same body in full. An own body that a record of the macro
    /// library names (`named`, asked only when an own body is needed) is refused whether or not this run's
    /// verifier would take that record: no package is made of such a ROM and library. Says what was compared.
    pub(crate) fn covers(
        &self,
        needed: &BTreeMap<u128, &Body>,
        named: impl FnOnce() -> Result<HashSet<u128>, String>,
    ) -> Verdict {
        let held = |h: &u128| self.shared.contains(h) || self.own.contains_key(h);
        let mut lacking = needed.keys().filter(|h| !held(h));
        if let Some(h) = lacking.next() {
            return Err(format!(
                "this run needs {} level-1 bodies that neither the package's ROM nor its file of the \
                 program's own bodies holds (the first {h:032x}), so its verifier would refuse the \
                 proof: make the package with this input too: refused before level 1 is proved",
                1 + lacking.count()
            ));
        }
        let own: Vec<_> = needed
            .iter()
            .filter_map(|(h, b)| Some((h, self.own.get(h)?, *b)))
            .collect();
        for (h, held, body) in &own {
            if let Some(what) = template_difference(held, body) {
                return Err(format!(
                    "the program's own body {h:032x} is not the one this run derives ({what}): refused \
                     before level 1 is proved"
                ));
            }
        }
        if !own.is_empty() {
            let named = named()?;
            if let Some((h, _, _)) = own.iter().find(|(h, _, _)| named.contains(h)) {
                return Err(format!(
                    "a macro record names the template {h:032x}, which the package's ROM lacks and only \
                     the program's own bodies hold: the ROM and the macro library do not go together, and \
                     a verifier that takes the record refuses the proof: refused before level 1 is proved"
                ));
            }
        }
        Ok(format!(
            "{} templates of this run: {} in the package's ROM (by id), {} among the program's own \
             bodies (in full)",
            needed.len(),
            needed.len() - own.len(),
            own.len()
        ))
    }
}

/// The check of one level 1, begun by the thread that pages it: `None` in a process bound to no package,
/// or to one that can lack no body.
pub(crate) struct Asked(&'static Held, mpsc::Sender<Verdict>);

/// Begins the check of the level 1 being paged. The verdict on one begun before is dropped: a program made
/// from an early statement that the final one does not confirm is never proved.
pub(crate) fn begin() -> Option<Asked> {
    let held = HELD.get()?;
    let (tx, rx) = mpsc::channel();
    *verdict() = Some(rx);
    Some(Asked(held, tx))
}

impl Asked {
    /// Gives the verdict on the bodies `needed` ([`join`] takes it).
    pub(crate) fn answer<'b>(self, needed: impl Iterator<Item = (u128, &'b Body)>) {
        let t = Instant::now();
        let needed = needed.collect();
        let named = || {
            let Some((_, macros)) = verify::release_macros()? else {
                return Ok(HashSet::new());
            };
            macros.named_templates()
        };
        let said = self.0.covers(&needed, named);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let _ = self
            .1
            .send(said.map(|s| format!("{s}; compared in {ms:.1} ms")));
    }
}

/// Waits for the verdict on the level 1 paged last; its refusal is level 1's. Nothing in a process bound
/// to no package, or to one that can lack no body.
pub(crate) fn join() -> Result<(), String> {
    if HELD.get().is_none() {
        return Ok(());
    }
    let t = Instant::now();
    let asked = verdict().take();
    let said = asked
        .and_then(|rx| rx.recv().ok())
        .ok_or("level 1's bodies were not compared with the package's: refused")??;
    eprintln!(
        "PACKAGE BODIES: {said}; waited {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::verify::tests::body;
    use super::*;

    /// ★ A template is found in the ROM by id, or among the program's own bodies, there the same in full
    /// and named by no record; each other case is refused by the template's id.
    #[test]
    fn a_run_needs_only_what_its_package_holds() {
        let one = |v: u64| body(&[(v, 0)], 3);
        let (a, b, c) = (one(1), one(2), one(3));
        let held = Held {
            shared: [0xa].into(),
            own: [(0xb, std::sync::Arc::new(one(2)))].into_iter().collect(),
        };
        let none = || Ok(HashSet::new());
        let said = held.covers(&[(0xa, &a), (0xb, &b)].into(), none).unwrap();
        assert!(said.contains("2 templates of this run: 1 in"), "{said}");
        // No own body needed: the records are not asked.
        let asked = || panic!("no own body is needed");
        held.covers(&[(0xa, &a)].into(), asked).expect("the ROM's");
        let lacks = held.covers(&[(0xb, &b), (0xc, &c)].into(), none);
        let e = lacks.unwrap_err();
        assert!(
            e.contains("needs 1 level-1 bodies") && e.contains("0c"),
            "{e}"
        );
        let e = held.covers(&[(0xb, &c)].into(), none).unwrap_err();
        assert!(e.contains("is not the one this run derives"), "{e}");
        let named = || Ok([0xb].into());
        let e = held.covers(&[(0xb, &b)].into(), named).unwrap_err();
        assert!(e.contains("a macro record names the template"), "{e}");
        held.covers(&[(0xa, &a)].into(), || Ok([0xa].into()))
            .expect("a record may name the ROM's");
    }
}
