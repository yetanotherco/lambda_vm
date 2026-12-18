//! A process-wide cache of compiled level programs, by a key their caller derives from everything
//! the program is a function of (PoC, route 2's fixed level 1 first).
//!
//! Route 2's fixed level-1 program is shared by admitted statements with the same tuple and
//! prepared stack under one ELF, format, options and compression (the fixed key's level-1 id is a
//! constant of its entry). Emitting and compiling it costs seconds a block (about 4 s on a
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
//! by the same [`ProgramKey`] ([`ProgramKey::bytes`]). A fixed-key entry can check the recorded
//! level-1 id ([`record_level1_id`], [`check_level1_id`]).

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

    /// The cache key for one route-2 fixed level-1 program.
    pub(crate) fn fixed_level1(
        domain: &str,
        tuple_words: &[u8],
        stack_v2: &[u8; 32],
        context: &[&[u8]],
    ) -> Self {
        let mut words = Vec::with_capacity(2 + context.len());
        words.push(tuple_words);
        words.push(stack_v2);
        words.extend_from_slice(context);
        Self::of(domain, &words)
    }

    /// The key's bytes: what another per-key cache keys by.
    #[allow(dead_code)] // the seam's callers (lane 121's closing stack) are not landed yet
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
    /// The executor's pieced setup of the program (need pass and schedule: a function of its
    /// instructions and marks), so a hit does not make it again before its first wave.
    pub(crate) setup: Option<super::executor::PiecedSetup>,
    /// Pair level 1's immutable host preparation and any retired prepared stack.
    pub(crate) pair_prebuild: Option<std::sync::Arc<super::wlfm::WlfmPrebuild>>,
}

enum Slot {
    /// In the cache, ready to check out.
    In(Box<CachedProgram>),
    /// Checked out by a proof.
    Out,
}

struct Entry {
    slot: Slot,
    level1_id: Option<Vec<u8>>,
    hits: u64,
    /// When the entry was last checked in or out (the cache's own counter): the least recent
    /// cached program is evicted past [`MAX_CACHED`].
    used: u64,
    /// Other per-key artifacts (the seam: lane 121's closing stack), one a type, shared.
    #[cfg_attr(not(test), allow(dead_code))]
    // the seam's callers (lane 121's closing stack) are not landed yet
    extras: HashMap<std::any::TypeId, Box<dyn std::any::Any + Send + Sync>>,
}

impl Entry {
    fn empty() -> Self {
        Self {
            slot: Slot::Out,
            level1_id: None,
            hits: 0,
            used: 0,
            extras: HashMap::new(),
        }
    }
}

/// The most programs held at once: a route-2 fixed level-1 program holds 6.7-11 GiB (lane 119,
/// 61d437237), so a resident prover keeps the few most recent tuples.
pub(crate) const MAX_CACHED: usize = 4;

/// Design A11: the two-leaf route holds ONE program a process (its newest tuple's). A resident pair
/// with [`MAX_CACHED`] leaf programs grew to about 60 GiB a process and was killed on a 120 GiB
/// live-class host (Bulgaria, 12-18); first visits never hit the cache, second visits of the
/// newest tuple still do.
pub(crate) const MAX_CACHED_TWOLEAF: usize = 1;

/// The bound in force: [`MAX_CACHED_TWOLEAF`] on the two-leaf route, else [`MAX_CACHED`].
fn max_cached() -> usize {
    if crate::lfm::levels::twoleaf::on() {
        MAX_CACHED_TWOLEAF
    } else {
        MAX_CACHED
    }
}

/// The cache's use counter ([`Entry::used`]).
fn tick() -> u64 {
    static TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    TICK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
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
    // Design A12: under a bound of one (the two-leaf route), a miss evicts the other cached
    // program now (freed beside), not at this proof's check-in: the old leaf program no longer
    // sits beside the new one while the new one is emitted, set up and executed (the coordinator's
    // transient peak).
    if max_cached() == 1
        && !evict_old()
        && !map.get(key).is_some_and(|e| matches!(e.slot, Slot::In(_)))
    {
        let others: Vec<ProgramKey> = map
            .iter()
            .filter(|(k, e)| *k != key && matches!(e.slot, Slot::In(_)))
            .map(|(k, _)| *k)
            .collect();
        let evicted: Vec<Entry> = others.iter().filter_map(|k| map.remove(k)).collect();
        drop(map);
        drop_beside(evicted);
        return None;
    }
    let entry = map.get_mut(key)?;
    match std::mem::replace(&mut entry.slot, Slot::Out) {
        Slot::In(cached) => {
            entry.hits += 1;
            entry.used = tick();
            Some(*cached)
        }
        Slot::Out => None,
    }
}

/// `program` (compiled for `key`) put in the cache, replacing what it held.
pub(crate) fn check_in(key: ProgramKey, cached: CachedProgram) {
    if !on() {
        return;
    }
    if max_cached() == 1 && keep_none() {
        drop_beside(vec![cached]);
        return;
    }
    let mut evicted = Vec::new();
    if let Ok(mut map) = cache().lock() {
        let entry = map.entry(key).or_insert_with(Entry::empty);
        entry.slot = Slot::In(Box::new(cached));
        entry.used = tick();
        // Past the bound, the least recently used cached program goes (never the one just in).
        let bound = max_cached();
        while map
            .values()
            .filter(|e| matches!(e.slot, Slot::In(_)))
            .count()
            > bound
        {
            let Some(old) = map
                .iter()
                .filter(|(k, e)| **k != key && matches!(e.slot, Slot::In(_)))
                .min_by_key(|(_, e)| e.used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            evicted.extend(map.remove(&old));
        }
    }
    drop_beside(evicted);
}

/// Design A12 (A/B word, dies after its A/B): `ZF_A12_KEEP=0` keeps no leaf program and no join
/// on the two-leaf route (a first visit never hits them; the coordinator's peak).
pub(crate) fn keep_none() -> bool {
    static NONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NONE.get_or_init(|| std::env::var("ZF_A12_KEEP").is_ok_and(|v| v == "0"))
}

/// Design A12 (A/B word, dies after its A/B): `ZF_A12_EVICT_OLD=1` keeps A11's eviction (in
/// line, at check-in; the join's at its check-in).
pub(crate) fn evict_old() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OLD.get_or_init(|| std::env::var("ZF_A12_EVICT_OLD").is_ok_and(|v| v == "1"))
}

/// Design A12: what a cache evicts is freed on a thread of its own, not on the proof's line (a
/// leaf program with its setup and prebuild is about 5.7 GiB; the cap of one cost about 0.2 s a
/// block on Box B when freed in line, just before the leaf's prove).
pub(crate) fn drop_beside<T: Send + 'static>(evicted: Vec<T>) {
    if evicted.is_empty() || evict_old() {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("cache-evict".into())
        .spawn(move || drop(evicted));
    // Never fails in practice; if it does, the evicted entries were moved into the closure and
    // are freed with it here.
    drop(spawned);
}

/// THE SEAM for other per-key artifacts: `value` kept with `key`'s entry (one a type `T`, e.g. an
/// `Arc` of a closing stack's prepared columns), evicted with it. Works whether or not the program
/// itself is cached yet (the entry is made).
#[cfg_attr(not(test), allow(dead_code))] // the seam's callers (lane 121's closing stack) are not landed yet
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
#[cfg_attr(not(test), allow(dead_code))] // the seam's callers (lane 121's closing stack) are not landed yet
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
#[cfg_attr(not(test), allow(dead_code))] // the seam's callers (lane 121's closing stack) are not landed yet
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

    /// The cache is process-wide: its tests take turns.
    static TURNS: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
        let _turn = TURNS.lock().unwrap_or_else(|e| e.into_inner());
        let key = ProgramKey::of("test", &[b"check_out_and_in"]);
        check_in(
            key,
            CachedProgram {
                program: program(),
                marks: vec![0, 1],
                setup: None,
                pair_prebuild: None,
            },
        );
        assert!(check_out(&key).is_none(), "off on this thread");
        enable_for_test(true);
        check_in(
            key,
            CachedProgram {
                program: program(),
                marks: vec![0, 1],
                setup: None,
                pair_prebuild: None,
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

    #[test]
    fn fixed_level1_cache_keys_use_the_prepared_stack_digest() {
        let _turn = TURNS.lock().unwrap_or_else(|e| e.into_inner());
        enable_for_test(true);
        for domain in ["route2-fixed-level1", "route2-fixed-level1-pair-worker"] {
            let key = |digest| {
                ProgramKey::fixed_level1(domain, b"classes=KKP|profile=Tight", digest, &[b"fmt"])
            };
            check_in(
                key(&[1; 32]),
                CachedProgram {
                    program: program(),
                    marks: vec![0, 1],
                    setup: None,
                    pair_prebuild: None,
                },
            );
            assert!(
                check_out(&key(&[2; 32])).is_none(),
                "{domain}: changed stack"
            );
            let cached = check_out(&key(&[1; 32])).expect("the same stack hits");
            assert_eq!(cached.marks, vec![0, 1]);
        }
        enable_for_test(false);
    }

    /// Past [`MAX_CACHED`] programs the least recently used one is evicted, never the newest.
    #[test]
    fn the_least_recent_program_goes_past_the_bound() {
        let _turn = TURNS.lock().unwrap_or_else(|e| e.into_inner());
        enable_for_test(true);
        let keys: Vec<_> = (0..=MAX_CACHED as u8)
            .map(|i| ProgramKey::of("bound", &[&[i]]))
            .collect();
        for &key in &keys[..MAX_CACHED] {
            check_in(
                key,
                CachedProgram {
                    program: program(),
                    marks: vec![0],
                    setup: None,
                    pair_prebuild: None,
                },
            );
        }
        // Key 0 used again: key 1 is now the least recent.
        let c = check_out(&keys[0]).expect("cached");
        check_in(keys[0], c);
        check_in(
            keys[MAX_CACHED],
            CachedProgram {
                program: program(),
                marks: vec![0],
                setup: None,
                pair_prebuild: None,
            },
        );
        assert!(check_out(&keys[1]).is_none(), "the least recent is evicted");
        for &key in [keys[0], keys[2], keys[MAX_CACHED]].iter() {
            let c = check_out(&key).expect("kept");
            check_in(key, c);
        }
        enable_for_test(false);
    }
}
