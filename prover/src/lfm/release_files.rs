//! The release files that decide what a design B prover proves (its page orders, its tiers, the
//! wraps it looks up), each by the digest of the bytes this process loaded. The two sides of a
//! cluster session exchange them at connect ([`ReleaseFiles::same_as`]): a worker orders its leaf
//! by its own files, so one started with another file, or with none, would give proofs that are
//! refused on every block.

use std::sync::atomic::{AtomicBool, Ordering};

use super::bound_files::{BUNDLE, FILES, MACROS, RANGE_TIERS, ROM, TIERS, W_LIST, given};
use super::cluster_levels::Compressions;
use super::designb_tier::{TIER_KEY, TierFile};
use super::last_level::ProofCompression;
use super::verifier_key::VerifierKey;

/// Whether this build proves every chain under release files that a verifier key pins.
pub(crate) const RELEASE_BUILD: bool = TIER_KEY;

/// Whether this process may prove under layout v3 with no K / C and piece bundle: a prove that
/// makes the recordings the next bundle is built from. The tests have no release files.
static WITHOUT_BUNDLE: AtomicBool = AtomicBool::new(cfg!(test));

/// `--no-kc-bundle`: the proofs of this process are a new bundle's recordings. Every F / W / P
/// group is paged as glue, so a verifier whose key pins a bundle refuses them. Refused with a
/// bundle named: its cuts would be taken after all.
pub fn allow_no_bundle() -> Result<(), String> {
    let (name, env) = FILES[BUNDLE];
    if given(env) {
        return Err(format!(
            "--no-kc-bundle with a {name} named ({env}): refused"
        ));
    }
    eprintln!("PROVING WITHOUT A BUNDLE (--no-kc-bundle): recordings, not release proofs");
    WITHOUT_BUNDLE.store(true, Ordering::SeqCst);
    Ok(())
}

/// The name of the bundle this process proves with ([`super::kc_bundle::loaded_name`]), for a
/// prover's own log; `None` without one.
pub fn bundle_name() -> Option<&'static str> {
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    return super::kc_bundle::loaded_name();
    #[cfg(not(all(feature = "canon-tiers", not(feature = "blake2b-320"))))]
    None
}

/// The words of a verify's refusal `why`. Level 1's program depends on the bundle, so a file
/// made with another one than the key pins is refused as a wrong proof is: at the last proof's
/// layer relation, the first check that reads the program. Under a key that pins a bundle, both
/// causes and the pinned bundle's name are added there. Only words: the verdict is the caller's,
/// and nothing is read from the file.
pub(crate) fn last_proof_refusal(why: String) -> String {
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    let pinned = super::kc_bundle::pinned_bundle().and_then(|_| bundle_name());
    #[cfg(not(all(feature = "canon-tiers", not(feature = "blake2b-320"))))]
    let pinned = None;
    with_both_causes(why, pinned)
}

/// Whether the last proof's refusal `why` is its layer relation's: the first check that reads level 1's
/// digest, so the one that refuses a proof of another program.
pub(crate) fn reads_another_program(why: &str) -> bool {
    why.contains("LayerRelationMismatch")
}

fn with_both_causes(why: String, pinned: Option<&str>) -> String {
    match pinned {
        Some(name) if reads_another_program(&why) => format!(
            "{why}: the proof does not match the program this key rebuilds. Either the proof is \
             wrong, or it was made with another K / C and piece bundle than the one this key pins \
             ({name})"
        ),
        _ => why,
    }
}

/// Layout v3: a prove with no bundle is refused by name before it starts. Its page order is
/// another one than the release's, so its file would be refused only once it is proved.
pub(crate) fn refuse_without_bundle() -> Result<(), String> {
    bundle_rule(
        given(FILES[BUNDLE].1),
        WITHOUT_BUNDLE.load(Ordering::SeqCst),
    )
}

fn bundle_rule(given: bool, allowed: bool) -> Result<(), String> {
    if !cfg!(all(feature = "designb-v3", not(feature = "blake2b-320"))) || given || allowed {
        return Ok(());
    }
    let (name, env) = FILES[BUNDLE];
    Err(format!(
        "layout v3: no {name} ({env}): a verifier whose key pins one refuses this proof. Either \
         take the release files of this guest (README.md, section \"Release files\"), or, for a \
         program that has none, make its package with `cli program-key` and prove with \
         `cli prove-program`. To make a new bundle's recordings, prove with --no-kc-bundle: refused"
    ))
}

/// Why this process cannot check a file it proved, if it cannot. A verifier takes the release
/// files only under a key that pins them, so a check without that key would refuse a good proof.
pub(crate) fn unchecked_without(key: Option<&VerifierKey>) -> Result<Option<String>, String> {
    Ok(match key {
        Some(key) => ReleaseFiles::hold_loaded(key).err(),
        None if TIER_KEY || ReleaseFiles::loaded()?.0.iter().any(Option::is_some) => {
            Some("no verifier key is given (--verifier-key)".into())
        }
        None => None,
    })
}

/// Holds the files of the program this process is bound to prove to the program's key, before it
/// proves: a range tier file only when the key pins one (a one-card program has none).
#[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
pub(crate) fn hold_program(key: &VerifierKey) -> Result<(), String> {
    ReleaseFiles::loaded()?.held(key, key.designb_range_tiers().is_some())?;
    parse_macros()
}

/// Holds this process's W list to the range tier file that names it, whose pin the caller held. The list
/// is not parsed for it.
pub(crate) fn hold_list() -> Result<(), String> {
    match super::designb_tier::release_range_tiers()? {
        Some(file) if TIER_KEY => {
            let mut files = ReleaseFiles::default();
            files.0[W_LIST] = super::cluster_levels::w_list_unparsed_digest()?;
            files.list_is_named(&file.rule)
        }
        _ => Ok(()),
    }
}

/// The profiles a tier file can be built for.
pub(super) const PROFILES: [ProofCompression; 6] = [
    ProofCompression::One,
    ProofCompression::Two,
    ProofCompression::Three,
    ProofCompression::Four,
    ProofCompression::Five,
    ProofCompression::FiveWide,
];

/// A coordinator of `workers` workers at the compressions `compression` holds its tier files to both
/// before it starts: each file states the chain it was built for, and a verifier refuses every
/// proof of another one. The error names the value that differs. The one-card file is held to the
/// compression of a block proved as one range and the range file to that of one proved as several:
/// only a package has two ([`Compressions`]).
pub(crate) fn hold_chain(compression: Compressions, workers: usize) -> Result<(), String> {
    if !TIER_KEY {
        return Ok(());
    }
    chain_held(
        super::designb_tier::release_tiers()?,
        super::designb_tier::release_range_tiers()?,
        compression,
        workers + 1,
    )
}

/// [`hold_chain`] of the files `one` (one card) and `range`, for `machines` machines.
fn chain_held(
    one: Option<&TierFile>,
    range: Option<&TierFile>,
    Compressions { one_range, ranges }: Compressions,
    machines: usize,
) -> Result<(), String> {
    // Design W's files before its last level's own query grind state compression 5's rule. No run of
    // this build may take them, at 5 neither: every verifier refuses the proof.
    for (file, compression) in [(one, one_range), (range, ranges)] {
        if file.is_some() {
            super::last_level::refuse_w_before_grind(compression.last())?;
        }
    }
    // `states`: the file's rule; `wants`: this run's, as this build words it.
    let refused = |file: usize, states: &[u8], wants: &[u8], holds: &dyn Fn(_) -> bool| {
        let compression = if file == TIERS { one_range } else { ranges };
        let (name, env) = FILES[file];
        if let Some(old) = PROFILES
            .into_iter()
            .find(|c| super::last_level::is_w_before_grind(c.last()) && holds(*c))
        {
            return Err(format!(
                "the {name} ({env}) was built for {}, not for --compression {old}: take this \
                 release's file",
                super::last_level::W_BEFORE_GRIND
            ));
        }
        let built: Vec<String> = PROFILES
            .into_iter()
            .filter(|&profile| holds(profile))
            .map(|profile| profile.to_string())
            .collect();
        Err(match built.is_empty() {
            true => format!(
                "the {name} ({env}) was built under another chain rule than this build's: it \
                 states \"{}\", this build \"{}\"",
                rule_from_the_difference(states, wants),
                rule_from_the_difference(wants, states)
            ),
            false => format!(
                "the {name} ({env}) was built for --compression {}, this run is at {compression}",
                built.join(" or ")
            ),
        })
    };
    if let Some(file) = one
        && file.check_rule(one_range.stop(), one_range.last()).is_err()
    {
        let wants = TierFile::rule(one_range.stop(), one_range.last());
        return refused(TIERS, &file.rule, &wants, &|c: ProofCompression| {
            file.check_rule(c.stop(), c.last()).is_ok()
        });
    }
    let Some(file) = range else {
        return Ok(());
    };
    let compression = ranges;
    let chain = |c: ProofCompression, n: usize| file.is_range_chain(c.stop(), c.last(), n);
    if chain(compression, machines) {
        let w = super::cluster_levels::is_w_rule(&file.rule);
        return super::last_level::refuse_w_last_without_w(compression.last(), w).map_err(|e| {
            format!(
                "the {} ({}): {e}",
                FILES[RANGE_TIERS].0, FILES[RANGE_TIERS].1
            )
        });
    }
    let counts = || 2..=MOST_MACHINES;
    if let Some(built) = counts().find(|&n| chain(compression, n)) {
        let (name, env) = FILES[RANGE_TIERS];
        return Err(format!(
            "the {name} ({env}) was built for {built} machines, this topology has {machines}"
        ));
    }
    let wants = TierFile::range_rule(compression.stop(), compression.last(), machines);
    refused(RANGE_TIERS, &file.rule, &wants, &|c| {
        counts().any(|n| chain(c, n))
    })
}

/// A few words of the chain rule `rule` from where it first differs from `other`, for the log.
fn rule_from_the_difference(rule: &[u8], other: &[u8]) -> String {
    let same = rule.iter().zip(other).take_while(|(a, b)| a == b).count();
    // From the start of the word that differs.
    let from = rule[..same].iter().rposition(|&b| b == b'|' || b == b' ');
    let from = from.map_or(0, |at| at + 1);
    let end = rule.len().min(from + 80);
    String::from_utf8_lossy(&rule[from..end]).trim().to_string()
}

/// The most machines a range tier file is looked up for, to name the count it was built for.
pub(super) const MOST_MACHINES: usize = 16;

/// Parses the header of the release macros given, if any: a file cut short stops a process at its
/// start, not at its first block.
/// Asked after a key's pin was held ([`ReleaseFiles::hold_loaded`]), or by a process that is to
/// prove, whose own files these are ([`ReleaseFiles::loaded_to_prove`]).
fn parse_macros() -> Result<(), String> {
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    super::designb_host::verify::release_macros()?;
    Ok(())
}

/// A digest's first bytes, as the log names it.
fn short(digest: &Option<[u8; 32]>) -> String {
    match digest {
        Some(d) => d[..8].iter().map(|b| format!("{b:02x}")).collect(),
        None => "none".to_string(),
    }
}

/// A file's encoding: whether it is given, then its digest (zeros when it is not).
const ENTRY: usize = 33;

/// The release files of one process, in [`FILES`]' order: each one's digest, `None` when it is not
/// given (or this build reads none).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReleaseFiles([Option<[u8; 32]>; FILES.len()]);

impl ReleaseFiles {
    pub(crate) const BYTES: usize = ENTRY * FILES.len();

    /// This process's files: each is read here if it was not yet, and its digest is the one kept
    /// with the bytes read (no path is read again). Each is parsed here too, but the release
    /// macros: only their header is read and its digest checked, so that a key's pin is held
    /// before they are parsed ([`parse_macros`], next in [`Self::hold_loaded`] and
    /// [`Self::loaded_to_prove`]). A file that does not load is an error that names it.
    pub(crate) fn loaded() -> Result<Self, String> {
        #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
        {
            use super::{cluster_levels, designb_host::verify, designb_tier, kc_bundle};
            type DigestRead = fn() -> Result<Option<[u8; 32]>, String>;
            let read: [DigestRead; FILES.len()] = [
                verify::release_macros_digest,
                || Ok(kc_bundle::release_bundle()?.map(|(_, b)| b.file_digest)),
                || Ok(verify::release_key()?.map(|k| k.file_digest)),
                designb_tier::tiers_digest,
                designb_tier::range_tiers_digest,
                cluster_levels::w_list_digest,
            ];
            // Beside each other: the macros and the ROM are hundreds of megabytes.
            let made = std::thread::scope(|scope| {
                let all = read.map(|f| scope.spawn(f));
                all.map(|t| t.join().expect("a release file's reader"))
            });
            let mut out = Self::default();
            for (slot, digest) in out.0.iter_mut().zip(made) {
                *slot = digest?;
            }
            Ok(out)
        }
        #[cfg(not(all(feature = "canon-tiers", not(feature = "blake2b-320"))))]
        Ok(Self::default())
    }

    /// [`Self::loaded`] for a process that is to prove ([`refuse_without_bundle`]), the release
    /// macros parsed.
    pub(crate) fn loaded_to_prove() -> Result<Self, String> {
        refuse_without_bundle()?;
        let files = Self::loaded()?;
        parse_macros()?;
        Ok(files)
    }

    /// Whether a verifier under `key` takes proofs made with these files, one-card and two-card
    /// ones (a local fallback and a small block may be either): each given file is the one the key
    /// pins, the bundle is given exactly when the key pins one, and what every proof of this build
    /// needs is there. An error names the file.
    pub(crate) fn held_to(&self, key: &VerifierKey) -> Result<(), String> {
        self.held(key, TIER_KEY)
    }

    /// [`Self::held_to`], a range tier file needed or not.
    fn held(&self, key: &VerifierKey, range_needed: bool) -> Result<(), String> {
        let v3 = cfg!(all(feature = "designb-v3", not(feature = "blake2b-320")));
        for (file, pin, needed) in [
            (MACROS, key.designb_macros(), v3),
            (BUNDLE, key.designb_kc_bundle(), false),
            (ROM, key.designb_rom(), false),
            (TIERS, key.designb_tiers(), TIER_KEY),
            (RANGE_TIERS, key.designb_range_tiers(), range_needed),
        ] {
            let (name, env) = FILES[file];
            let given = self.0[file];
            if needed && given.is_none() {
                return Err(format!("no {name} is given ({env})"));
            }
            let missing = file == BUNDLE && cfg!(feature = "canon-tiers") && pin.is_some();
            if given != pin && (given.is_some() || missing) {
                return Err(format!(
                    "the {name} ({env}, {}) is not the one the verifier key pins ({})",
                    short(&given),
                    short(&pin)
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0; Self::BYTES];
        for (slot, digest) in out.chunks_exact_mut(ENTRY).zip(&self.0) {
            if let Some(digest) = digest {
                slot[0] = 1;
                slot[1..].copy_from_slice(digest);
            }
        }
        out
    }

    /// [`Self::to_bytes`]' inverse; any other encoding is refused.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != Self::BYTES {
            return Err("a release file list of another length".into());
        }
        let mut out = Self::default();
        for (slot, e) in out.0.iter_mut().zip(bytes.chunks_exact(ENTRY)) {
            *slot = match (e[0], <[u8; 32]>::try_from(&e[1..]).expect("32 bytes")) {
                (0, digest) if digest == [0; 32] => None,
                (1, digest) => Some(digest),
                _ => return Err("a release file list with a malformed entry".into()),
            };
        }
        Ok(out)
    }

    /// The files a worker's part of the proof follows from; `peer` loaded these otherwise.
    fn decisive(&self, peer: &Self) -> Vec<usize> {
        [MACROS, BUNDLE, RANGE_TIERS, W_LIST]
            .into_iter()
            .filter(|&file| self.0[file] != peer.0[file])
            .collect()
    }

    /// The environment words of [`Self::decisive`]'s files, joined by commas.
    pub(crate) fn differing(&self, peer: &Self) -> String {
        let words: Vec<&str> = self.decisive(peer).iter().map(|&f| FILES[f].1).collect();
        words.join(",")
    }

    /// What to log of the files that no worker uses: the one-card tier file orders no range leaf
    /// and only a verifier reads the ROM, so a peer may lack either.
    pub(crate) fn unused_differ(&self, peer: &Self, who: &str) -> Option<String> {
        let differ: Vec<String> = [TIERS, ROM]
            .into_iter()
            .filter(|&file| self.0[file] != peer.0[file])
            .map(|file| self.versus(peer, file, who))
            .collect();
        (!differ.is_empty()).then(|| format!("{}: not used by a worker", differ.join("; ")))
    }

    /// Both sides' digests of file `file`, for the log.
    fn versus(&self, peer: &Self, file: usize, who: &str) -> String {
        let (name, env) = FILES[file];
        format!(
            "the {name} ({env}): the {who} has {}, this process {}",
            short(&peer.0[file]),
            short(&self.0[file])
        )
    }

    /// [`Self::held_to`] of this process's files, and what a verifier holds them to beyond their
    /// own digests: the release the bundle was made for, and the W list the range tier file's
    /// rule names.
    pub(crate) fn hold_loaded(key: &VerifierKey) -> Result<(), String> {
        let files = Self::loaded()?;
        files.held_to(key)?;
        parse_macros()?;
        #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
        if let Some((path, bundle)) = super::kc_bundle::release_bundle()? {
            super::designb_host::verify::bundle_is_for(path, bundle, key)?;
        }
        hold_list()
    }

    /// The W list is the one the pinned range tier file's rule `rule` names last
    /// ([`super::cluster_levels::w_rule`]); another chain's rule names none.
    fn list_is_named(&self, rule: &[u8]) -> Result<(), String> {
        let named = self.0[W_LIST].is_some_and(|d| {
            let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
            rule.ends_with(hex.as_bytes())
        });
        if named || !super::cluster_levels::is_w_rule(rule) {
            return Ok(());
        }
        let (name, env) = FILES[W_LIST];
        Err(format!(
            "the {name} ({env}, {}) is not the one the pinned range tier file names",
            short(&self.0[W_LIST])
        ))
    }

    /// Whether the peer (`peer`, named by `who`) loaded the same [`Self::decisive`] files: an
    /// error names every one that differs and its digest on both sides.
    pub(crate) fn same_as(&self, peer: &Self, who: &str) -> Result<(), String> {
        let differ: Vec<String> = self
            .decisive(peer)
            .into_iter()
            .map(|file| self.versus(peer, file, who))
            .collect();
        if differ.is_empty() {
            return Ok(());
        }
        Err(format!(
            "release files differ: {}: refused",
            differ.join("; ")
        ))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A list with file `i` at digest `d`, the others not given.
    pub(crate) fn with(i: usize, d: u8) -> ReleaseFiles {
        let mut files = ReleaseFiles::default();
        files.0[i] = Some([d; 32]);
        files
    }

    /// Both causes are named where a program mismatch shows, under a pinned bundle alone: every
    /// other refusal keeps its words.
    #[test]
    fn a_program_mismatch_under_a_pinned_bundle_names_both_causes() {
        let why = "it does not verify: LayerRelationMismatch { layer: 1 }";
        let worded = with_both_causes(why.into(), Some("0123456789abcdef"));
        assert!(worded.starts_with(why), "{worded}");
        for part in [
            "does not match the program this key rebuilds",
            "the proof is wrong, or it was made with another K / C and piece bundle",
            "(0123456789abcdef)",
        ] {
            assert!(worded.contains(part), "{worded}");
        }
        assert_eq!(with_both_causes(why.into(), None), why);
        let other = "it does not verify: OpeningRejected";
        assert_eq!(
            with_both_causes(other.into(), Some("0123456789abcdef")),
            other
        );
    }

    /// Absent and other digests are compared alike, and the refusal names the file alone. The two
    /// files no worker uses are only logged.
    #[test]
    fn a_peer_with_another_release_file_is_refused_by_its_name() {
        for (i, (name, env)) in FILES.iter().enumerate() {
            let mine = with(i, 7);
            let sent = ReleaseFiles::from_bytes(&mine.to_bytes()).unwrap();
            mine.same_as(&sent, "worker").expect("the same files");
            assert_eq!(mine.unused_differ(&sent, "worker"), None);
            for peer in [with(i, 8), ReleaseFiles::default()] {
                if matches!(i, TIERS | ROM) {
                    mine.same_as(&peer, "worker").expect("not a worker's");
                    let line = mine.unused_differ(&peer, "worker").unwrap();
                    assert!(line.contains(env), "{line}");
                    continue;
                }
                assert_eq!(mine.differing(&peer), *env);
                let e = mine.same_as(&peer, "worker").unwrap_err();
                assert!(e.contains(name) && e.contains(env), "{e}");
                assert_eq!(e.matches("LAMBDA_DESIGNB_").count(), 1, "{e}");
                peer.same_as(&mine, "coordinator").unwrap_err();
            }
        }
        assert_eq!(FILES[BUNDLE].1, "LAMBDA_DESIGNB_KC_BUNDLE");
        let mut bad = with(0, 7).to_bytes();
        bad[0] = 0;
        ReleaseFiles::from_bytes(&bad).expect_err("a digest of no file");
        ReleaseFiles::from_bytes(&bad[1..]).expect_err("another length");
    }

    /// A key takes the files it pins and no others. Another file, an unpinned one, a missing
    /// bundle and a missing tier file are each refused by name, and so is a W list the range tier
    /// file's rule does not name.
    #[test]
    #[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
    fn a_key_takes_only_the_release_files_it_pins() {
        let key = VerifierKey::new(b"elf")
            .with_designb_macros([1; 32])
            .with_designb_kc_bundle([2; 32])
            .with_designb_tiers([4; 32])
            .with_designb_range_tiers([5; 32]);
        let mut files = ReleaseFiles::default();
        for (i, d) in [(MACROS, 1), (BUNDLE, 2), (TIERS, 4), (RANGE_TIERS, 5)] {
            files.0[i] = Some([d; 32]);
        }
        files.held_to(&key).expect("the pinned files");
        let (other, v3) = (Some([9; 32]), cfg!(feature = "designb-v3"));
        for (i, given, refused) in [
            (MACROS, other, true),
            (MACROS, None, v3),
            (BUNDLE, other, true),
            (BUNDLE, None, true),
            (ROM, other, true),
            (TIERS, other, true),
            (TIERS, None, true),
            (RANGE_TIERS, other, true),
            (RANGE_TIERS, None, true),
        ] {
            let mut files = files.clone();
            files.0[i] = given;
            match files.held_to(&key) {
                Err(e) => assert!(refused && e.contains(FILES[i].1), "{e}"),
                Ok(()) => assert!(!refused, "{} {given:?}", FILES[i].1),
            }
        }
        assert!(unchecked_without(None).unwrap().is_some());

        let hex = |d: u8| format!("{d:02x}").repeat(32);
        let rule = |d: u8| format!("chain | design W: wraps | W list {}", hex(d)).into_bytes();
        files
            .list_is_named(b"design U")
            .expect("no W rule, no list");
        files.0[W_LIST] = Some([6; 32]);
        files.list_is_named(&rule(6)).expect("the named list");
        for other in [Some([7; 32]), None] {
            files.0[W_LIST] = other;
            let e = files.list_is_named(&rule(6)).unwrap_err();
            assert!(e.contains(FILES[W_LIST].1), "{e}");
        }
    }

    /// A start at another compression level, or with another number of machines, than the tier
    /// files were built for is refused by that value; design W's longer rule is taken too.
    #[test]
    fn a_start_names_the_level_or_the_machine_count_its_tier_files_are_not_for() {
        use ProofCompression::{Four, One, Three};
        let file = |first: u8, rule: Vec<u8>| TierFile {
            first,
            rule,
            entries: Vec::new(),
        };
        let one = |c: ProofCompression| file(1, TierFile::rule(c.stop(), c.last()));
        let range = |c: ProofCompression, n| file(2, TierFile::range_rule(c.stop(), c.last(), n));
        let held = |a: &TierFile, b: &TierFile, c: ProofCompression, n| {
            chain_held(Some(a), Some(b), c.into(), n)
        };
        held(&one(Four), &range(Four, 2), Four, 2).expect("their own level and count");
        chain_held(None, None, One.into(), 2).expect("no tier file, nothing to hold");
        // A package's: one compression for a block proved as one range, its pair file's for several. Each
        // file is held to its own, and neither passes for the other's.
        let package = Compressions {
            one_range: Four,
            ranges: Three,
        };
        let mut pairs = range(Three, 2);
        pairs
            .rule
            .extend_from_slice(b" | design W: wraps | W list 00");
        chain_held(Some(&one(Four)), Some(&pairs), package, 2).expect("a package's two");
        let e = chain_held(Some(&one(Three)), Some(&pairs), package, 2).unwrap_err();
        assert!(
            e.contains(FILES[TIERS].1) && e.contains("this run is at 4"),
            "{e}"
        );
        let e = chain_held(Some(&one(Four)), Some(&range(Four, 2)), package, 2).unwrap_err();
        assert!(
            e.contains(FILES[RANGE_TIERS].1) && e.contains("this run is at 3"),
            "{e}"
        );
        let e = held(&one(Four), &pairs, Four, 2).unwrap_err();
        assert!(
            e.contains(FILES[RANGE_TIERS].1) && e.contains("--compression 3"),
            "{e}"
        );
        let mut w = range(Three, 2);
        w.rule.extend_from_slice(b" | design W: wraps | W list 00");
        held(&one(Three), &w, Three, 2).expect("design W's rule starts with the range rule");
        if crate::lfm::last_level::W_LAST_GRIND.is_some() {
            let e = held(&one(Three), &range(Three, 2), Three, 2).unwrap_err();
            assert!(e.contains("does not state design W's rule"), "{e}");
        }
        let e = held(&one(Four), &range(Four, 2), One, 2).unwrap_err();
        assert!(
            e.contains(FILES[TIERS].1) && e.contains("--compression 4"),
            "{e}"
        );
        assert!(e.contains("this run is at 1"), "{e}");
        let e = held(&one(Three), &range(Four, 2), Three, 2).unwrap_err();
        assert!(
            e.contains(FILES[RANGE_TIERS].1) && e.contains("--compression 4"),
            "{e}"
        );
        // Design W's files before its last level's own query grind are named as that, never as files
        // to run at compression 5, and no run at 5 takes them.
        if crate::lfm::last_level::W_LAST_GRIND.is_some() {
            let five = ProofCompression::Five;
            let (old_one, mut old_w) = (one(five), range(five, 2));
            old_w
                .rule
                .extend_from_slice(b" | design W: wraps | W list 00");
            for (a, b, env) in [(&old_one, &w, TIERS), (&one(Three), &old_w, RANGE_TIERS)] {
                let e = held(a, b, Three, 2).unwrap_err();
                assert!(e.contains(FILES[env].1), "{e}");
                assert!(e.contains(crate::lfm::last_level::W_BEFORE_GRIND), "{e}");
                assert!(!e.contains("built for --compression 5"), "{e}");
            }
            let e = held(&old_one, &old_w, five, 2).unwrap_err();
            assert!(e.contains(crate::lfm::last_level::W_BEFORE_GRIND), "{e}");
        }
        // A file of an earlier build, its rule worded otherwise: the right level and count, and a
        // key that pins it, do not make it this build's. The refusal quotes both rules. W's too.
        let older = |rule: Vec<u8>| {
            let text = String::from_utf8(rule).unwrap();
            let (before, after) = text
                .split_once(" | canon ")
                .expect("the tier rule's digest");
            format!("{before} | canon 00{}", &after[2..]).into_bytes()
        };
        for tail in ["", " | design W: wraps | W list 00"] {
            let mut rule = older(TierFile::range_rule(Four.stop(), Four.last(), 2));
            rule.extend_from_slice(tail.as_bytes());
            let e = held(&one(Four), &file(2, rule), Four, 2).unwrap_err();
            assert!(e.contains(FILES[RANGE_TIERS].1), "{e}");
            assert!(
                e.contains("another chain rule") && e.contains("\"00"),
                "{e}"
            );
        }
        let old = file(1, older(TierFile::rule(Four.stop(), Four.last())));
        let e = chain_held(Some(&old), None, Four.into(), 2).unwrap_err();
        assert!(
            e.contains(FILES[TIERS].1) && e.contains("another chain rule"),
            "{e}"
        );
        // Two machines' rule must not be read as twelve's beginning, or the other way round.
        for (built, asked) in [(2, 3), (3, 2), (12, 2)] {
            let e = held(&one(Four), &range(Four, built), Four, asked).unwrap_err();
            let want = format!("built for {built} machines, this topology has {asked}");
            assert!(e.contains(&want), "{e}");
        }
    }

    /// Only a layout v3 prove needs the bundle, and only a recording may go without it.
    #[test]
    fn a_layout_v3_prove_without_a_bundle_is_refused_unless_it_records() {
        bundle_rule(true, false).unwrap();
        bundle_rule(false, true).unwrap();
        let refused = bundle_rule(false, false);
        if cfg!(all(feature = "designb-v3", not(feature = "blake2b-320"))) {
            let e = refused.unwrap_err();
            assert!(
                e.contains(FILES[BUNDLE].1) && e.contains("--no-kc-bundle"),
                "{e}"
            );
        } else {
            refused.unwrap();
        }
    }

    /// Runs the ignored test `name` of this module alone, in a process of its own (the release files
    /// are read once a process), with only `files` (a place in [`FILES`], its bytes) given.
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    fn in_a_process_of_its_own(name: &str, files: &[(usize, Vec<u8>)]) {
        let mut start = std::process::Command::new(std::env::current_exe().unwrap());
        for (_, env) in FILES {
            start.env_remove(env);
        }
        let mut paths = Vec::new();
        for (file, bytes) in files {
            let file_name = format!("{name}-{file}-{}.bin", std::process::id());
            let path = std::env::temp_dir().join(file_name);
            std::fs::write(&path, bytes).unwrap();
            start.env(FILES[*file].1, &path);
            paths.push(path);
        }
        let name = format!("lfm::release_files::tests::{name}");
        let out = start
            .args(["--exact", &name, "--ignored", "--nocapture"])
            .output()
            .unwrap();
        for path in paths {
            std::fs::remove_file(path).unwrap();
        }
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && text.contains("1 passed"), "{text}");
    }

    /// ★ A release macro file cut one byte short, its header whole, is refused by name when a
    /// process starts: one that is to prove ([`a_start_on_a_cut_file`]), and one that holds its
    /// files to a verifier key that pins them ([`a_start_under_a_key_on_a_cut_file`]).
    #[test]
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    fn a_cut_macro_file_is_refused_at_startup() {
        use crate::lfm::designb_host::sched2::{kcclose::test_rec, macros_bytes};
        let key = "CPU/(42, 21)/None;CPU/(42, 21)/None;|Lx|T1|A4";
        let mut cut = macros_bytes(&[(key.into(), test_rec(10))]);
        cut.pop();
        let tiers = |level| {
            let file = TierFile::new_at(level, b"a test's".to_vec(), Vec::new()).unwrap();
            file.to_bytes()
        };
        in_a_process_of_its_own("a_start_on_a_cut_file", &[(MACROS, cut.clone())]);
        in_a_process_of_its_own(
            "a_start_under_a_key_on_a_cut_file",
            &[(MACROS, cut), (TIERS, tiers(1)), (RANGE_TIERS, tiers(2))],
        );
    }

    /// [`a_cut_macro_file_is_refused_at_startup`]'s process that is to prove.
    #[test]
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    #[ignore = "run in a process of its own by a_cut_macro_file_is_refused_at_startup"]
    fn a_start_on_a_cut_file() {
        ReleaseFiles::loaded().expect("the header is whole");
        let e = ReleaseFiles::loaded_to_prove().unwrap_err();
        assert!(
            e.contains("release macros") && e.contains("macro 0: truncated"),
            "{e}"
        );
    }

    /// [`a_cut_macro_file_is_refused_at_startup`]'s process under a key that pins its files.
    #[test]
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    #[ignore = "run in a process of its own by a_cut_macro_file_is_refused_at_startup"]
    fn a_start_under_a_key_on_a_cut_file() {
        let files = ReleaseFiles::loaded().expect("the header is whole");
        let pin = |file: usize| files.0[file].expect("given");
        let key = VerifierKey::new(b"elf")
            .with_designb_macros(pin(MACROS))
            .with_designb_tiers(pin(TIERS))
            .with_designb_range_tiers(pin(RANGE_TIERS));
        files.held_to(&key).expect("the pinned files");
        let e = ReleaseFiles::hold_loaded(&key).unwrap_err();
        assert!(
            e.contains("release macros") && e.contains("macro 0: truncated"),
            "{e}"
        );
    }

    /// ★ The macros pin is compared before the header is parsed: a file whose header does not
    /// parse is refused for the pin under a key that pins another file, and for its header only
    /// under the key that pins it.
    #[test]
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    fn the_macros_pin_is_held_before_the_header_is_parsed() {
        use crate::lfm::designb_host::sched2::{kcclose::test_rec, macros_bytes};
        let bytes = macros_bytes(&[("no group's key".into(), test_rec(10))]);
        in_a_process_of_its_own("a_pin_on_a_header_that_does_not_parse", &[(MACROS, bytes)]);
    }

    /// [`the_macros_pin_is_held_before_the_header_is_parsed`]'s process.
    #[test]
    #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
    #[ignore = "run in a process of its own by the_macros_pin_is_held_before_the_header_is_parsed"]
    fn a_pin_on_a_header_that_does_not_parse() {
        use crate::lfm::designb_host::verify::{check_macros_pin, release_macros_digest};
        let own = release_macros_digest()
            .expect("the header's digest is the one the file states")
            .expect("given");
        let mut other = own;
        other[0] ^= 1;
        let under =
            |pin| check_macros_pin(Some(&VerifierKey::new(b"elf").with_designb_macros(pin)));
        let e = under(other).unwrap_err();
        assert!(
            e.contains("are not the ones the verifier key pins") && !e.contains("macro 0"),
            "{e}"
        );
        let e = under(own).unwrap_err();
        assert!(e.contains("macro 0") && !e.contains("pins"), "{e}");
    }
}
