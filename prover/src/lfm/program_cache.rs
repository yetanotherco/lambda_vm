//! A process-wide cache of compiled level programs, by a key their caller derives from everything
//! the program is a function of (PoC, route 2's fixed level 1 first).
//!
//! Route 2's fixed level-1 program is one program a tuple: the same instructions for every admitted
//! statement of the tuple under one ELF, format, options and compression (the fixed key's level-1
//! id is a constant of its entry). Emitting and compiling it costs seconds a block (about 4 s on a
//! 16-core host at 160 bits), so a resident prover compiles it once and reuses it: the cache holds
//! the compiled program and its arena marks under its [`ProgramKey`].
//!
//! A cached program is CHECKED OUT for a proof (moved out, so the proof owns it as before) and
//! CHECKED IN once the proof has let it go; a second proof of the same key while one holds it
//! compiles its own (and its check-in replaces the entry). Nothing here reads a proof: the key is
//! the caller's own derivation, so a wrong key can cost completeness (a program the verifier's key
//! does not name), never soundness (the verifier compares its key's level ids).
//!
//! The seam for other per-key artifacts (the closing stack's prepared columns, lane 121): key them
//! by the same [`ProgramKey`] ([`ProgramKey::bytes`]); this module holds the program and its marks
//! only, and a level-1 id once the caller recorded one ([`record_level1_id`]) for a check against a
//! fixed key entry ([`check_level1_id`]).

use std::collections::HashMap;
use std::sync::Mutex;

use super::compiler::LfmProgram;

/// What a cached program is a function of, digested (BLAKE3 of the caller's identity words under
/// a domain): equal keys must mean equal programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProgramKey([u8; 32]);

impl ProgramKey {
    /// The key of a program from its caller's identity words (each length-framed).
    pub(crate) fn of(domain: &str, words: &[&[u8]]) -> Self {
        use digest::Update;
        let mut h = crypto::hash::blake3::Blake3Std::new();
        h.update(b"LAMBDAVM_LEVEL_PROGRAM_CACHE_V1");
        h.update(&(domain.len() as u64).to_le_bytes());
        h.update(domain.as_bytes());
        for w in words {
            h.update(&(w.len() as u64).to_le_bytes());
            h.update(w);
        }
        Self(h.finalize_digest())
    }

    /// The key's bytes: what another per-key cache keys by.
    pub(crate) fn bytes(&self) -> [u8; 32] {
        self.0
    }

    /// The first eight bytes in hex, for log lines.
    pub(crate) fn short(&self) -> String {
        self.0[..8].iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// One cached program: the compiled program, its arena marks (front, groups), and the level-1
/// id a caller recorded once it was known.
pub(crate) struct CachedProgram {
    pub(crate) program: LfmProgram,
    pub(crate) marks: Vec<u32>,
}

enum Slot {
    /// In the cache, ready to check out.
    In(CachedProgram),
    /// Checked out by a proof.
    Out,
}

struct Entry {
    slot: Slot,
    level1_id: Option<Vec<u8>>,
    hits: u64,
    /// Other per-key artifacts (the seam: lane 121's closing stack), one a type, shared.
    extras: HashMap<std::any::TypeId, Box<dyn std::any::Any + Send + Sync>>,
}

impl Entry {
    fn empty() -> Self {
        Self {
            slot: Slot::Out,
            level1_id: None,
            hits: 0,
            extras: HashMap::new(),
        }
    }
}

fn cache() -> &'static Mutex<HashMap<ProgramKey, Entry>> {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<ProgramKey, Entry>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// Whether the cache is on: always in a production build; in a test build only on a thread that
/// asked ([`enable_for_test`]), so the tests' programs (faults included) never meet.
fn on() -> bool {
    #[cfg(test)]
    {
        ON_FOR_TEST.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[cfg(test)]
thread_local! {
    static ON_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests only: turn the cache on for this thread.
#[cfg(test)]
pub(crate) fn enable_for_test(on: bool) {
    ON_FOR_TEST.with(|c| c.set(on));
}

/// The cached program of `key`, moved out for one proof (`None`: not cached, or held by another
/// proof). Check it back in with [`check_in`].
pub(crate) fn check_out(key: &ProgramKey) -> Option<CachedProgram> {
    if !on() {
        return None;
    }
    let mut map = cache().lock().ok()?;
    let entry = map.get_mut(key)?;
    match std::mem::replace(&mut entry.slot, Slot::Out) {
        Slot::In(cached) => {
            entry.hits += 1;
            Some(cached)
        }
        Slot::Out => None,
    }
}

/// `program` (compiled for `key`) put in the cache, replacing what it held.
pub(crate) fn check_in(key: ProgramKey, cached: CachedProgram) {
    if !on() {
        return;
    }
    if let Ok(mut map) = cache().lock() {
        let entry = map.entry(key).or_insert_with(Entry::empty);
        entry.slot = Slot::In(cached);
    }
}

/// THE SEAM for other per-key artifacts: `value` kept with `key`'s entry (one a type `T`, e.g. an
/// `Arc` of a closing stack's prepared columns), evicted with it. Works whether or not the program
/// itself is cached yet (the entry is made).
pub(crate) fn put_extra<T: Clone + Send + Sync + 'static>(key: &ProgramKey, value: T) {
    if !on() {
        return;
    }
    if let Ok(mut map) = cache().lock() {
        map.entry(*key)
            .or_insert_with(Entry::empty)
            .extras
            .insert(std::any::TypeId::of::<T>(), Box::new(value));
    }
}

/// The artifact of type `T` kept with `key` ([`put_extra`]), cloned out (an `Arc` is cheap).
pub(crate) fn get_extra<T: Clone + Send + Sync + 'static>(key: &ProgramKey) -> Option<T> {
    if !on() {
        return None;
    }
    let map = cache().lock().ok()?;
    map.get(key)?
        .extras
        .get(&std::any::TypeId::of::<T>())?
        .downcast_ref::<T>()
        .cloned()
}

/// The heap a cached program holds, in bytes (an accounting, not the allocator's): its
/// instructions (capacity), their boxed operands and cap tables' node lists, its column groups'
/// data (capacity), its arena schema, plus the marks.
pub(crate) fn held_bytes(cached: &CachedProgram) -> usize {
    use super::instr::Instr;
    use std::mem::size_of;
    let p = &cached.program;
    let instrs = p.instrs.capacity() * size_of::<Instr>();
    let boxed: usize = p
        .instrs
        .iter()
        .map(|i| match i {
            Instr::B2l(op) => size_of_val(&**op),
            Instr::B3l(op) => size_of_val(&**op),
            Instr::CapTable(t) => {
                size_of_val(&**t) + t.nodes.capacity() * size_of::<super::instr::Addr>()
            }
            _ => 0,
        })
        .sum();
    let columns: usize = p
        .groups
        .as_array()
        .iter()
        .map(|g| g.data.capacity() * size_of::<crate::tables::types::FE>())
        .sum();
    let arenas = p.arena_schema.lens.capacity() * size_of::<u32>();
    instrs + boxed + columns + arenas + cached.marks.capacity() * size_of::<u32>()
}

/// How many proofs took `key`'s program from the cache.
pub(crate) fn hits(key: &ProgramKey) -> u64 {
    cache()
        .lock()
        .ok()
        .and_then(|m| m.get(key).map(|e| e.hits))
        .unwrap_or(0)
}

/// Record the level-1 id the proof of `key`'s program derived (the first one sticks).
pub(crate) fn record_level1_id(key: &ProgramKey, id: &[u8]) {
    if let Ok(mut map) = cache().lock()
        && let Some(entry) = map.get_mut(key)
        && entry.level1_id.is_none()
    {
        entry.level1_id = Some(id.to_vec());
    }
}

/// A fixed key entry's level-1 id against the one recorded for `key`: `Err` (and the program
/// evicted) when they differ; `Ok` when equal or none is recorded yet.
pub(crate) fn check_level1_id(key: &ProgramKey, expected: &[u8]) -> Result<(), String> {
    let mut map = cache()
        .lock()
        .map_err(|_| "the program cache's lock".to_string())?;
    match map.get(key).and_then(|e| e.level1_id.clone()) {
        Some(id) if id != expected => {
            map.remove(key);
            Err(format!(
                "the cached level-1 program {} is not the key's (evicted)",
                key.short()
            ))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program() -> LfmProgram {
        let mut b = super::super::builder::LfmBuilder::new();
        let one = b.felt_const(crate::tables::types::FE::from(1u64));
        b.public(one.as_cell());
        super::super::compiler::compile(b.finish())
    }

    /// A key is the caller's identity words: one word more or moved changes it.
    #[test]
    fn a_key_is_its_words() {
        let a = ProgramKey::of("l1", &[b"KKP", b"fmt"]);
        assert_eq!(a, ProgramKey::of("l1", &[b"KKP", b"fmt"]));
        assert_ne!(a, ProgramKey::of("l1", &[b"KKPf", b"mt"]), "framed words");
        assert_ne!(a, ProgramKey::of("l2", &[b"KKP", b"fmt"]), "the domain");
    }

    /// Check out moves the program out (a second check-out misses), check in puts it back; the
    /// cache is off on a thread that did not ask; a recorded level-1 id refuses another and evicts.
    #[test]
    fn check_out_and_in() {
        let key = ProgramKey::of("test", &[b"check_out_and_in"]);
        check_in(
            key,
            CachedProgram {
                program: program(),
                marks: vec![0, 1],
            },
        );
        assert!(check_out(&key).is_none(), "off on this thread");
        enable_for_test(true);
        check_in(
            key,
            CachedProgram {
                program: program(),
                marks: vec![0, 1],
            },
        );
        let c = check_out(&key).expect("cached");
        assert_eq!(c.marks, vec![0, 1]);
        assert!(check_out(&key).is_none(), "held by the first proof");
        check_in(key, c);
        assert!(check_out(&key).is_some());
        assert_eq!(hits(&key), 2);
        record_level1_id(&key, &[7; 40]);
        check_level1_id(&key, &[7; 40]).expect("the same id");
        put_extra(&key, std::sync::Arc::new(5u32));
        assert_eq!(get_extra::<std::sync::Arc<u32>>(&key).as_deref(), Some(&5));
        assert!(
            get_extra::<std::sync::Arc<u64>>(&key).is_none(),
            "one a type"
        );
        assert!(check_level1_id(&key, &[8; 40]).is_err(), "another id");
        assert!(check_out(&key).is_none(), "evicted");
        assert!(
            get_extra::<std::sync::Arc<u32>>(&key).is_none(),
            "with its extras"
        );
        enable_for_test(false);
    }
}
