//! The tampers of a published block file, each a function of the file taken
//! apart, and their runs: on the small fixtures (`security_posture`'s tests, at
//! test security) and on a RELEASE file of each format we ship, under its
//! verifier key and release files (box runs, below).
//!
//! A tamper counts as tested only when the check it is aimed at refuses it. A
//! refusal by a header's version or by another rule of the decoding says nothing
//! about that check, so each tamper names the text of its own check
//! ([`Tamper::check`]) and a run compares it.
//!
//! The release runs, one a format, read the file, the guest ELF and the
//! verifier key from `TAMPER_PROOF`, `TAMPER_ELF` and `TAMPER_KEY`, and the
//! release files from the words a verifier reads (`LAMBDA_DESIGNB_*`). They need
//! a build with the file's feature set and WITHOUT `test-security`:
//! `cargo test --release -p lambda-vm-prover --lib --features designb-v3 --
//! --ignored --exact --nocapture
//! lfm::file_tamper_tests::a_release_one_card_file_refuses_every_tamper`
//! (`.._two_card_file_..`, `.._w_file_..`). The one-card run sends its file to
//! the range reader too, so its key must pin the range tier file as well. A
//! two-card file must be of a block whose join is not the last level under the
//! wrap profiles (a larger block), or their tier rule is never read.

use super::last_level::{
    CLUSTER_COMPRESSION_FILE_VERSION, CLUSTER_COMPRESSION_FILE_VERSION_W, FRONTIER_WIRE_CODE,
    GroupPointSets, LAST_FILE_HEADER, LAST_FILE_VERSION_COMPRESSION, ProofCompression,
    W_BEFORE_GRIND, W_LAST_GRIND, block_file_version, is_w_before_grind, put_group_point_sets,
    take_group_point_sets,
};
use super::levels::{LevelStop, MAX_LEVELS};
use super::levels_file::BlockLevelsFile;
use super::verifier_key::{KeyMode, VerifierKey};
use super::wire::{Out, Reader, Wire, take_first_tight_path_offset, take_query_nonce_offsets};
use crate::tables::types::FEE;

/// A published file taken apart: its parsed outer form and its last level's
/// header, leaf map (a range file's), point sets and tight final proof.
#[derive(Clone)]
pub(crate) struct Parts {
    file: BlockLevelsFile,
    pub(crate) level: ProofCompression,
    pub(crate) range: bool,
    header: Vec<u8>,
    map: Option<Vec<u8>>,
    pub(crate) points: GroupPointSets,
    wire: Vec<u8>,
}

impl Parts {
    /// The file `bytes`, which its own reader takes.
    pub(crate) fn of(bytes: &[u8], range: bool) -> Self {
        let (level, file) = if range {
            BlockLevelsFile::from_range_published(bytes, None)
        } else {
            BlockLevelsFile::from_published(bytes, None)
        }
        .expect("the file's header");
        let (header, rest) = file.last_level.split_at(LAST_FILE_HEADER);
        let (header, mut rest) = (header.to_vec(), rest);
        let map = range.then(|| {
            let mut reader = Reader::new(rest);
            let size = reader.length(file.statement.groups.len()).unwrap();
            let map = reader.take(size).unwrap().to_vec();
            rest = reader.rest();
            map
        });
        let (points, wire) = take_group_point_sets(rest, 1, 2 * MAX_LEVELS).unwrap();
        let wire = wire.to_vec();
        let parts = Self {
            file: file.clone(),
            level,
            range,
            header,
            map,
            points,
            wire,
        };
        assert_eq!(
            parts.last_level(),
            file.last_level,
            "taken apart and put back"
        );
        parts
    }

    /// The last level's header version: the format the verifier must expect.
    pub(crate) fn version(&self) -> u8 {
        self.header[4]
    }

    fn last_level(&self) -> Vec<u8> {
        let mut out = Out::new(false);
        out.extend_from_slice(&self.header);
        if let Some(map) = &self.map {
            (map.len() as u64).put(&mut out);
            out.extend_from_slice(map);
        }
        let mut bytes = out.into_bytes();
        put_group_point_sets(&mut bytes, &self.points).unwrap();
        bytes.extend_from_slice(&self.wire);
        bytes
    }

    /// The verdict on the file as it stands, through the verifier's own entry.
    pub(crate) fn verify(&self, elf: &[u8], key: KeyMode<'_>) -> Result<(), String> {
        let mut file = self.file.clone();
        file.last_level = self.last_level();
        file.verify_prepared(elf, self.level, self.range, key)
    }

    /// [`Self::verify`] on the honest file; returns where its first Merkle path
    /// with siblings starts in the final proof (its frontier, in a file that
    /// closes with one).
    pub(crate) fn control(&self, elf: &[u8], key: KeyMode<'_>) -> usize {
        take_first_tight_path_offset();
        self.verify(elf, key).expect("the honest file");
        take_first_tight_path_offset().expect("a tight path with siblings")
    }
}

/// One tampered file, what was changed, and the check that must refuse it (a
/// part of that check's text; `None`: the change is of no rule, and the file
/// must verify).
pub(crate) struct Tamper {
    pub(crate) name: String,
    pub(crate) file: Parts,
    pub(crate) check: Option<&'static str>,
}

/// What a verifier does under a compression profile: all it reads of it
/// ([`the_verifier_reads_a_profiles_stop_and_last_level_alone`]).
fn rules(level: ProofCompression) -> (LevelStop, super::last_level::LastLevel) {
    (level.stop(), level.last())
}

/// What the final proof's check says: the one verification of the last proof.
fn final_proof(parts: &Parts) -> &'static str {
    if parts.range {
        "the range wrap does not verify"
    } else {
        "the last level does not verify"
    }
}

/// One bit of the first sibling of the path at `path` changed. A path starts
/// with a bit a sibling (at most 64), the first sibling is never a reference,
/// and its digest is 32 bytes: the byte 8 further is inside that digest, so
/// the file decodes and the opening must refuse.
pub(crate) fn changed_sibling(parts: &Parts, path: usize) -> Tamper {
    let mut file = parts.clone();
    assert_eq!(file.wire[path] & 1, 0, "the first sibling is a literal");
    file.wire[path + 8] ^= 1;
    Tamper {
        name: "a sibling of the first Merkle path changed".into(),
        file,
        check: Some("OpeningRejected"),
    }
}

/// The first sibling of the path at `path` marked as a reference: the
/// encoding's own rule (a reference names a sibling already sent).
pub(crate) fn sibling_made_a_reference(parts: &Parts, path: usize) -> Tamper {
    let mut file = parts.clone();
    assert_eq!(file.wire[path] & 1, 0, "the first sibling is a literal");
    file.wire[path] |= 1;
    Tamper {
        name: "the first sibling made a reference".into(),
        file,
        check: Some("reference to sibling"),
    }
}

/// The last proof's Merkle frontier, from `at` to the end of the file, tampered
/// with: a node changed, the first and the last one missing, one too many at the
/// end and in the middle, two exchanged, and a byte cut off. All but the cut byte
/// decode (no count is sent), so the openings must refuse them.
pub(crate) fn changed_frontier(parts: &Parts, at: usize) -> Vec<Tamper> {
    const NODE: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;
    let nodes = (parts.wire.len() - at) / NODE;
    assert_eq!(at + nodes * NODE, parts.wire.len(), "whole nodes");
    assert!(nodes > 64, "{nodes} nodes");
    let (root, left) = ("FrontierRejected", "FrontierLeftover");
    let tamper = |name: &str, check, edit: &dyn Fn(&mut Vec<u8>)| {
        let mut file = parts.clone();
        edit(&mut file.wire);
        assert_ne!(file.wire, parts.wire, "{name}");
        Tamper {
            name: name.into(),
            file,
            check: Some(check),
        }
    };
    let (middle, end) = (at + nodes / 2 * NODE, parts.wire.len());
    vec![
        tamper("the first frontier node changed", root, &|w| w[at + 8] ^= 1),
        tamper("a frontier node changed", root, &|w| w[middle] ^= 1),
        tamper("the last frontier node changed", root, &|w| w[end - 1] ^= 1),
        tamper("the first frontier node missing", root, &|w| {
            w.drain(at..at + NODE);
        }),
        tamper("the last frontier node missing", root, &|w| {
            w.truncate(end - NODE);
        }),
        tamper("a frontier node too many at the end", left, &|w| {
            w.extend_from_within(end - NODE..);
        }),
        tamper("a frontier node too many", root, &|w| {
            let node = w[at..at + NODE].to_vec();
            w.splice(middle..middle, node);
        }),
        tamper("two frontier nodes exchanged", root, &|w| {
            let (a, b) = w.split_at_mut(middle + NODE);
            a[middle..].swap_with_slice(&mut b[..NODE]);
        }),
        tamper(
            "a byte of the frontier missing",
            "is not whole nodes",
            &|w| {
                w.pop();
            },
        ),
    ]
}

/// Design W's query grind ([`W_LAST_GRIND`]), at every round's nonce: the next nonce (it meets the
/// bits with odds of 2^-27), then one that meets the 18 bits W's files had before and not these,
/// looked for at the transcript state the verifier checked the first one against. Both decode, and
/// the grind's own check must refuse both, before the round's positions are drawn. `at`: each
/// nonce's offset in the final proof.
#[cfg(feature = "test-faults")]
fn short_grinds(parts: &Parts, at: &[usize], elf: &[u8], key: &VerifierKey) -> Vec<Tamper> {
    use crypto::grinding::is_valid_nonce;
    use multilinear::{whir_chain::REJECTED_GRIND_STATE, whir_hash::GrindingDigest};
    let bits = W_LAST_GRIND.expect("a build whose design W has its own query grind");
    let old = crate::zf_format::PRODUCTION_WHIR_GRIND_BITS;
    assert_eq!((bits, old), (27, 18));
    let check = Some("GrindingRejected { bits: 27 }");
    let with = |at: usize, nonce: u64| {
        let mut reader = Reader::new(&parts.wire[at..]);
        let honest = u64::get(&mut reader).expect("a nonce");
        let end = parts.wire.len() - reader.rest().len();
        let mut out = Out::new(false);
        honest.wrapping_add(nonce).put(&mut out);
        let mut file = parts.clone();
        file.wire.splice(at..end, out.into_bytes());
        (honest, file)
    };
    let mut tampers = Vec::new();
    for (round, &at) in at.iter().enumerate() {
        let (honest, file) = with(at, 1);
        REJECTED_GRIND_STATE.lock().unwrap().take();
        file.verify(elf, key.read_mode())
            .expect_err("a nonce that misses the bits");
        let state = (REJECTED_GRIND_STATE.lock().unwrap().take()).expect("the grind's own refusal");
        let valid = |nonce, bits| is_valid_nonce::<GrindingDigest>(&state, nonce, bits);
        assert!(
            valid(honest, bits),
            "round {round}: the state is this nonce's"
        );
        let short = (0..)
            .find(|&n| valid(n, old) && !valid(n, bits))
            .expect("a nonce of the old bits");
        tampers.push(Tamper {
            name: format!("round {round}: a query nonce that misses the {bits} bits"),
            file,
            check,
        });
        tampers.push(Tamper {
            name: format!("round {round}: a query nonce that meets the old {old} bits alone"),
            file: with(at, short.wrapping_sub(honest)).1,
            check,
        });
    }
    tampers
}

/// The nonces are looked for at a state only a `test-faults` build records: without it the run of a
/// design W file would leave the grind untested, so it stops.
#[cfg(not(feature = "test-faults"))]
fn short_grinds(_: &Parts, _: &[usize], _: &[u8], _: &VerifierKey) -> Vec<Tamper> {
    panic!("a design W file's grind tampers need the features designb-v3,test-faults");
}

/// One coordinate of point set `set`'s first group changed.
pub(crate) fn changed_point(parts: &Parts, set: usize) -> Tamper {
    let mut file = parts.clone();
    file.points[set][0][0] += FEE::one();
    Tamper {
        name: format!("a coordinate of point set {set} changed"),
        file,
        check: Some(final_proof(parts)),
    }
}

/// Point set 0 sent twice (`check`: the format's rule on the count).
pub(crate) fn duplicated_set(parts: &Parts, check: &'static str) -> Tamper {
    let mut file = parts.clone();
    file.points.push(parts.points[0].clone());
    Tamper {
        name: "a point set duplicated".into(),
        file,
        check: Some(check),
    }
}

/// The last point set left out (`check`: the format's rule on the count).
pub(crate) fn dropped_set(parts: &Parts, check: &'static str) -> Tamper {
    let mut file = parts.clone();
    file.points.pop();
    Tamper {
        name: "a point set dropped".into(),
        file,
        check: Some(check),
    }
}

/// Two leaves' point sets in each other's place; their shapes say so unless
/// they are equal.
pub(crate) fn exchanged_sets(parts: &Parts) -> Tamper {
    let shape = |set: &[Vec<FEE>]| set.iter().map(Vec::len).collect::<Vec<_>>();
    let same = shape(&parts.points[0]) == shape(&parts.points[1]);
    let mut file = parts.clone();
    file.points.swap(0, 1);
    Tamper {
        name: "two leaves' point sets exchanged".into(),
        file,
        check: Some(if same {
            final_proof(parts)
        } else {
            "range leaf 0: "
        }),
    }
}

/// The common prefixes of two points exchanged, every shape kept: the first
/// points of two leaves (a range file) or of level 1's first two groups.
/// `None` when the file has one point.
pub(crate) fn exchanged_points(parts: &Parts) -> Option<Tamper> {
    let mut file = parts.clone();
    let (a, b) = if parts.range {
        let (a, b) = file.points.split_at_mut(1);
        (&mut a[0][0], &mut b[0][0])
    } else {
        let (a, b) = file.points[0].split_at_mut(1);
        (&mut a[0], b.first_mut()?)
    };
    let n = a.len().min(b.len());
    a[..n].swap_with_slice(&mut b[..n]);
    assert_ne!(*a, *b, "two different points");
    Some(Tamper {
        name: "two points' common prefixes exchanged".into(),
        file,
        check: Some(final_proof(parts)),
    })
}

/// Both headers relabelled to every other compression profile, the verifier
/// asked for that profile. `check`: what binds the profile in this format. A
/// profile with the same [`rules`] is another name of this one, so that file
/// must verify: computed here, never a fixed pair.
pub(crate) fn relabelled(parts: &Parts, check: &'static str) -> Vec<Tamper> {
    ProofCompression::ALL
        .into_iter()
        .filter(|&level| level != parts.level)
        .map(|level| {
            let mut file = parts.clone();
            file.level = level;
            file.header[5] = level.code();
            // One card: the profile's own version, so the file reaches the check of its profile.
            if !parts.range {
                file.header[4] = block_file_version(level);
            }
            // Design W's old last level is refused by name before any rule is compared.
            // So is compression 3 on two cards where the range tier file is not design W's.
            let no_w = parts.range
                && W_LAST_GRIND.is_some()
                && level == ProofCompression::Three
                && !super::cluster_levels::w_on();
            let check = if is_w_before_grind(level.last()) {
                W_BEFORE_GRIND
            } else if no_w {
                "does not state design W's rule"
            } else {
                check
            };
            Tamper {
                name: format!("compression {} relabelled {level}", parts.level),
                file,
                check: (rules(level) != rules(parts.level)).then_some(check),
            }
        })
        .collect()
}

/// An empty leaf map: a range file's map left out, or a one-card file sent as
/// a range file of no leaf.
pub(crate) fn empty_map(parts: &Parts) -> Tamper {
    let mut file = parts.clone();
    if !parts.range {
        file.range = true;
        // The inner version the range reader takes under the release's range tier file.
        file.header[4] = match super::cluster_levels::w_on() {
            true => CLUSTER_COMPRESSION_FILE_VERSION_W,
            false => CLUSTER_COMPRESSION_FILE_VERSION,
        };
    }
    file.map = Some(Vec::new());
    Tamper {
        name: "an empty leaf map".into(),
        file,
        check: Some("a published range file needs a nonempty leaf map"),
    }
}

/// The verdict on `file`, its point sets brought to the count its profile's
/// chain carries when the count rule is what refuses it (`count`: part of that
/// rule's text): a relabelled file must reach the check of its profile. Returns
/// the count the verdict is for.
fn verdict_past_the_count(
    file: &Parts,
    elf: &[u8],
    key: &VerifierKey,
    count: &[&str],
) -> (usize, Result<(), String>) {
    let by_count = |verdict: &Result<(), String>| {
        let why = verdict.as_ref().err();
        why.is_some_and(|why| count.iter().any(|c| why.contains(c)))
    };
    let own = file.points.len();
    let mut verdict = file.verify(elf, key.read_mode());
    for n in 1..=own + 2 {
        if !by_count(&verdict) {
            break;
        }
        let mut other = file.clone();
        other.points.truncate(n);
        while other.points.len() < n {
            other.points.push(file.points[own - 1].clone());
        }
        let next = other.verify(elf, key.read_mode());
        if !by_count(&next) {
            return (n, next);
        }
        verdict = next;
    }
    (own, verdict)
}

/// Every tamper of a release file of inner version `version`, each refused by
/// its own check under the release's key; each verdict printed. A tamper
/// another check refuses first is printed NOT TESTED and fails the run, and so
/// does any acceptance but a profile's other name ([`relabelled`]), which a
/// verifier asked for the file's own profile must refuse. One case has no file
/// to test with, and says so: under the two-level profile a range file's join is
/// its last level, no tier rule is read, and the proof of a longer chain is
/// refused as it is decoded under the join's shape.
/// `count`: the format's rules on the number of point sets (a duplicated, then
/// a dropped one; the rest, a relabelled file's). `profile`: what binds the
/// compression profile; `None` for a range file whose join is its last level,
/// where no tier rule is read: the file must then carry each leaf's points and no
/// other set.
fn every_tamper_is_refused(
    range: bool,
    version: u8,
    count: &[&'static str],
    profile: Option<&'static str>,
) {
    let read = |name: &str| {
        let path = std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{name} {path}: {e}"))
    };
    assert!(
        !std::hint::black_box(crate::security_posture::TEST_POSTURE),
        "a release file verifies at the production posture only"
    );
    let (proof, elf) = (read("TAMPER_PROOF"), read("TAMPER_ELF"));
    let key = VerifierKey::from_bytes(&read("TAMPER_KEY")).expect("the verifier key");
    let parts = Parts::of(&proof, range);
    assert_eq!(
        parts.version(),
        version,
        "the file is of this test's format"
    );
    take_query_nonce_offsets();
    let path = parts.control(&elf, key.read_mode());
    let nonces = take_query_nonce_offsets();
    if profile.is_none() {
        assert!(
            range && parts.points.len() == 2,
            "the join is not the last level"
        );
    }
    println!(
        "TAMPER {version:#x} control: the honest file verifies ({} bytes, compression {}, {} \
         point sets)",
        proof.len(),
        parts.level,
        parts.points.len()
    );
    let mut tampers = if parts.header[6] == FRONTIER_WIRE_CODE {
        changed_frontier(&parts, path)
    } else {
        vec![
            changed_sibling(&parts, path),
            sibling_made_a_reference(&parts, path),
        ]
    };
    tampers.extend([
        duplicated_set(&parts, count[0]),
        dropped_set(&parts, count[1]),
        empty_map(&parts),
    ]);
    tampers.extend((0..parts.points.len()).map(|set| changed_point(&parts, set)));
    tampers.extend(exchanged_points(&parts));
    if range {
        tampers.push(exchanged_sets(&parts));
    }
    if W_LAST_GRIND.is_some() && parts.level == ProofCompression::Three {
        assert_eq!(nonces.len(), 5, "a query grind in every round that opens");
        tampers.extend(short_grinds(&parts, &nonces, &elf, &key));
    }
    // A round with one opening too few: no count is sent, so the decoder leaves it out
    // ([`super::wire::DROP_AN_OPENING`]) and the verifier's own count must refuse the proof.
    if W_LAST_GRIND.is_some() && parts.level == ProofCompression::Three {
        for (round, queries) in [70usize, 42, 31, 24, 20].into_iter().enumerate() {
            super::wire::DROP_AN_OPENING.set(Some(round));
            let verdict = parts.verify(&elf, key.read_mode());
            super::wire::DROP_AN_OPENING.set(None);
            let why = verdict.expect_err("a round with one opening too few");
            let check = match round {
                0 => "wrong round-zero query shape".to_string(),
                _ => format!(
                    "QueryCountMismatch {{ expected: {queries}, got: {} }}",
                    queries - 1
                ),
            };
            assert!(
                why.contains(&check),
                "round {round} of {queries} queries: {why}"
            );
            println!(
                "TAMPER {version:#x} round {round}: one opening fewer than {queries}: refused by \
                 its check: {why}"
            );
        }
    }
    let labels = tampers.len();
    tampers.extend(profile.iter().flat_map(|check| relabelled(&parts, check)));
    let (mut wrong, mut not_testable) = (Vec::new(), 0);
    for (i, tamper) in tampers.iter().enumerate() {
        let name = &tamper.name;
        let (sets, verdict) = if i < labels {
            let verdict = tamper.file.verify(&elf, key.read_mode());
            (tamper.file.points.len(), verdict)
        } else {
            verdict_past_the_count(&tamper.file, &elf, &key, count)
        };
        let line = match (verdict, tamper.check) {
            (Ok(()), None) => {
                // Another name of the same rules; asked for the file's own name, it is refused.
                let mut own = tamper.file.clone();
                own.level = parts.level;
                let why = own.verify(&elf, key.read_mode()).expect_err(name);
                assert!(why.contains("compression level"), "{name}: {why}");
                format!(
                    "verifies, as it must (the same stop and last level); asked for {}: {why}",
                    parts.level
                )
            }
            (Err(why), Some(check)) if why.contains(check) => {
                format!("refused by its check ({sets} point sets): {why}")
            }
            (Err(why), Some(_))
                if range && i >= labels && tamper.file.level.stop() == LevelStop::DEFAULT =>
            {
                not_testable += 1;
                format!(
                    "refused ({sets} point sets), its profile's check NOT TESTABLE here (no tier \
                     rule under two levels): {why}"
                )
            }
            (verdict, check) => {
                wrong.push(name);
                match (verdict, check) {
                    (Ok(()), _) => "ACCEPTED".to_string(),
                    (Err(why), None) => format!("REFUSED, of no rule: {why}"),
                    (Err(why), Some(_)) => {
                        format!("NOT TESTED, refused before its check ({sets} point sets): {why}")
                    }
                }
            }
        };
        println!("TAMPER {version:#x} {name}: {line}");
    }
    parts
        .verify(&elf, key.read_mode())
        .expect("the honest file, after the tampers");
    println!(
        "TAMPER {version:#x} VERDICT: {} tampers, {} as stated, {not_testable} not testable",
        tampers.len(),
        tampers.len() - wrong.len() - not_testable
    );
    assert!(wrong.is_empty(), "accepted or not tested: {wrong:?}");
}

/// What a verifier's process keeps from one file to the next decides nothing: two blocks' files
/// (`TAMPER_PROOF` and `TAMPER_PROOF_2`, of one layout) verify one after the other in both orders,
/// and a changed file of either, read between them, is refused by its check every time.
#[test]
#[ignore = "needs two release files: TAMPER_PROOF, TAMPER_PROOF_2, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn two_blocks_files_verify_in_any_order_in_one_process() {
    let read = |name: &str| {
        let path = std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{name} {path}: {e}"))
    };
    let (first, second, elf) = (
        read("TAMPER_PROOF"),
        read("TAMPER_PROOF_2"),
        read("TAMPER_ELF"),
    );
    let key = VerifierKey::from_bytes(&read("TAMPER_KEY")).expect("the verifier key");
    assert_ne!(first, second, "two files");
    let range = first[8] == CLUSTER_COMPRESSION_FILE_VERSION;
    let blocks = [Parts::of(&first, range), Parts::of(&second, range)];
    assert_ne!(
        blocks[0].file.statement.table_num_vars, blocks[1].file.statement.table_num_vars,
        "two blocks of different shapes"
    );
    let changed = [0, 1].map(|b: usize| changed_point(&blocks[b], 0));
    // (block, changed): both orders, each block's changed file before and after the other block.
    let order = [
        (0, false),
        (1, false),
        (0, true),
        (1, false),
        (0, false),
        (1, true),
        (0, false),
        (1, false),
        (1, true),
        (0, true),
        (0, false),
    ];
    let mut whys: [Option<String>; 2] = [None, None];
    for (step, (b, tampered)) in order.into_iter().enumerate() {
        if !tampered {
            let verdict = blocks[b].verify(&elf, key.read_mode());
            verdict.unwrap_or_else(|why| panic!("step {step}, block {b}: {why}"));
            continue;
        }
        let why = changed[b].file.verify(&elf, key.read_mode());
        let why = why.expect_err("a changed file");
        let check = changed[b].check.expect("its check");
        assert!(why.contains(check), "step {step}, block {b}: {why}");
        match &whys[b] {
            None => whys[b] = Some(why),
            Some(before) => assert_eq!(*before, why, "step {step}, block {b}"),
        }
    }
    println!(
        "ORDER VERDICT: {} files read as stated: {whys:?}",
        order.len()
    );
}

/// [`two_blocks_files_verify_in_any_order_in_one_process`] with the layout and the guest changing:
/// a one-card file (`TAMPER_PROOF`) and a two-card one (`TAMPER_PROOF_2`) of one profile and bundle
/// verify one after the other, then each is refused under another guest that loads (one byte of its program
/// changed), twice, so that its parse is the kept one the second time, and both verify again under
/// the right guest. The two files must stand under one set of release words, bundle included, which
/// a process reads once. Change U's two layouts do, made without a bundle; design W's are not here
/// because its release has another bundle for each layout, so no process reads both.
#[test]
#[ignore = "needs two release files: TAMPER_PROOF, TAMPER_PROOF_2, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_changed_layout_or_guest_between_files_decides_nothing() {
    let read = |name: &str| {
        let path = std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{name} {path}: {e}"))
    };
    let elf = read("TAMPER_ELF");
    let key = VerifierKey::from_bytes(&read("TAMPER_KEY")).expect("the verifier key");
    let files = [("TAMPER_PROOF", false), ("TAMPER_PROOF_2", true)].map(|(name, range)| {
        let bytes = read(name);
        assert_eq!(
            bytes[8] == CLUSTER_COMPRESSION_FILE_VERSION,
            range,
            "{name}"
        );
        Parts::of(&bytes, range)
    });
    assert_eq!(files[0].level, files[1].level, "one profile's two layouts");
    // Another program: the first byte from the middle on whose change loads and moves a segment.
    let loaded = |elf: &[u8]| {
        executor::elf::Elf::load(elf)
            .ok()
            .map(|e| format!("{:?}", e.data))
    };
    let honest = loaded(&elf).expect("the guest loads");
    let other = (elf.len() / 2..elf.len())
        .step_by(4099)
        .take(64)
        .find_map(|at| {
            let mut other = elf.clone();
            other[at] ^= 1;
            let moved = loaded(&other).is_some_and(|d| d != honest);
            moved.then_some(other)
        })
        .expect("a changed guest that loads");
    let holds = |step: &str| {
        for (i, file) in files.iter().enumerate() {
            let verdict = file.verify(&elf, key.read_mode());
            verdict.unwrap_or_else(|why| panic!("{step}, file {i}: {why}"));
        }
    };
    holds("at first");
    let mut whys = Vec::new();
    for _ in 0..2 {
        for (i, file) in files.iter().enumerate() {
            let why = file.verify(&other, key.read_mode());
            whys.push(why.expect_err(&format!("file {i} under another guest")));
            let why = key.verify(&other, &file.file, file.level, file.range);
            let why = why.expect_err("the key pins its guest");
            assert!(why.contains("ELF digest differs"), "{why}");
        }
    }
    assert_eq!(
        whys[..2],
        whys[2..],
        "the same refusals from the kept parse"
    );
    holds("after the other guest");
    println!("LAYOUT VERDICT: both files as stated; under another guest: {whys:?}");
}

/// The rule of a tier chain under another profile than its release file's.
const TIER_RULE: &str = "the tier file was built under another chain rule";

#[test]
#[ignore = "needs a release file: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_release_one_card_file_refuses_every_tamper() {
    let count = [
        "a tier chain's file carries level 1's points alone, not",
        "group-point sets, expected at least 1",
    ];
    every_tamper_is_refused(
        false,
        LAST_FILE_VERSION_COMPRESSION,
        &count,
        Some(TIER_RULE),
    );
}

/// Design W's one-card file (compression 3), under its own version.
#[test]
#[ignore = "needs a release file: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_release_w_one_card_file_refuses_every_tamper() {
    let count = [
        "a tier chain's file carries level 1's points alone, not",
        "group-point sets, expected at least 1",
    ];
    let version = block_file_version(ProofCompression::Three);
    assert_ne!(version, LAST_FILE_VERSION_COMPRESSION);
    every_tamper_is_refused(false, version, &count, Some(TIER_RULE));
}

/// A good file (`TAMPER_PROOF`, either layout) made with another bundle than `TAMPER_KEY` pins:
/// refused, and the refusal says so and names the pinned bundle.
#[test]
#[ignore = "needs a file made with another bundle: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_file_of_another_bundle_is_refused_with_the_pinned_bundles_name() {
    let read = |name: &str| {
        let path = std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{name} {path}: {e}"))
    };
    let (bytes, elf) = (read("TAMPER_PROOF"), read("TAMPER_ELF"));
    let key = VerifierKey::from_bytes(&read("TAMPER_KEY")).expect("the verifier key");
    let parts = Parts::of(&bytes, bytes[8] == CLUSTER_COMPRESSION_FILE_VERSION);
    let why = parts.verify(&elf, key.read_mode());
    let why = why.expect_err("a file of another bundle");
    println!("OTHER BUNDLE: {why}");
    let name = super::release_files::bundle_name().expect("a bundle");
    for part in [
        final_proof(&parts),
        "LayerRelationMismatch",
        "made with another K / C and piece bundle",
        name,
    ] {
        assert!(why.contains(part), "{why}");
    }
}

/// What does not fit in one run of [`a_record_that_does_not_fit_is_survived_and_named`]: its name, and
/// whether the walk itself can tell (the group's own run is then used at once) or only a second pass.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
const MISFITS: [(&str, bool); 6] = [
    ("a literal lane of each K / C record", false),
    ("the structure of each K / C record", true),
    ("the affine source of a lane of each K / C record", true),
    ("a literal lane of each piece template that has one", false),
    (
        "the last leaf of each piece template that can lose it",
        false,
    ),
    ("every stamped run", true),
];
/// The last two of [`MISFITS`]: one made by [`bundle_without_last_leaves`], and one that changes no byte.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
const SHORT: usize = 4;
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
const FAILS: usize = 5;

/// `bundle` with misfit `case` of [`MISFITS`] in it, one of the first four; as it is for another. Every other
/// byte stays, so it is the bundle of the same build and release.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn bundle_with_a_misfit(bundle: &[u8], case: usize) -> Vec<u8> {
    use super::kc_bundle::KcBundle;
    let held = KcBundle::parse(bundle).expect("this build's bundle");
    let mut out = bundle.to_vec();
    let find = |from: usize, old: &[u8]| {
        let at = bundle[from..].windows(old.len()).position(|w| w == old);
        from + at.expect("the entry's bytes")
    };
    if case < 3 {
        for rec in held.records.values() {
            let mut new = rec.clone();
            match case {
                0 => {
                    let derived = |s: usize| rec.derived.iter().any(|d| d.slot as usize == s);
                    let slot = (0..rec.consts.len())
                        .find(|&s| !derived(s))
                        .expect("a literal");
                    new.consts[slot] = rec.consts[slot].checked_sub(1).unwrap_or(1);
                }
                1 => new.stream[0] ^= 1,
                _ => {
                    let aff = new.derived.iter_mut().find_map(|d| d.aff.as_mut());
                    aff.expect("an affine lane").1.part += 1;
                }
            }
            let (old, new) = (rec.encode(), new.encode());
            let at = find(0, &old);
            out[at..at + old.len()].copy_from_slice(&new);
        }
    } else if case == 3 {
        let mut from = 0;
        for (.., stamp) in held.pieces.expect("a piece library").stamps() {
            let Some((stamp, new)) = stamp.and_then(|s| Some((s, s.with_another_literal()?)))
            else {
                continue;
            };
            let bytes = |s: &super::designb_host::sched2::stamp::Stamp| {
                let mut b = Vec::new();
                s.encode(&mut b);
                b
            };
            let (old, new) = (bytes(stamp), bytes(&new));
            from = find(from, &old);
            out[from..from + old.len()].copy_from_slice(&new);
        }
    }
    out
}

/// `bundle` with each piece template that can lose its last leaf without it ([`Stamp::without_its_last_leaf`],
/// under the ROM `rom`): it parses and loads, and what reads that leaf's cells reads cells that nothing writes.
///
/// [`Stamp::without_its_last_leaf`]: super::designb_host::sched2::stamp::Stamp::without_its_last_leaf
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn bundle_without_last_leaves(
    bundle: &[u8],
    rom: &super::designb_host::RomMap,
) -> Vec<u8> {
    use super::designb_host::sched2::stamp::Stamp;
    let held = super::kc_bundle::KcBundle::parse(bundle).expect("this build's bundle");
    // The piece library lies before the last section: a count, then a digest, a length and bytes each.
    let closed: usize = held.closed.values().map(|b| 36 + b.len()).sum();
    let end = bundle.len() - 4 - closed;
    let (head, old) = bundle[..end].split_at(end - held.pieces_len);
    // A template's leaves come after their length.
    let framed = |s: &Stamp| {
        let mut b = vec![0; 4];
        s.encode(&mut b);
        let n = u32::try_from(b.len() - 4).unwrap();
        b[..4].copy_from_slice(&n.to_le_bytes());
        b
    };
    let (mut pieces, mut from) = (Vec::new(), 0);
    for (.., stamp) in held.pieces.as_ref().expect("a piece library").stamps() {
        let Some((stamp, new)) = stamp.and_then(|s| Some((s, s.without_its_last_leaf(rom)?)))
        else {
            continue;
        };
        let was = framed(stamp);
        let at = old[from..].windows(was.len()).position(|w| w == was);
        let at = from + at.expect("the template's leaves");
        pieces.extend_from_slice(&old[from..at]);
        pieces.extend(framed(&new));
        from = at + was.len();
    }
    pieces.extend_from_slice(&old[from..]);
    let mut out = head[..head.len() - 4].to_vec();
    out.extend(u32::try_from(pieces.len()).unwrap().to_le_bytes());
    out.extend(pieces);
    out.extend_from_slice(&bundle[end..]);
    out
}

/// ★ A valid file (`TAMPER_PROOF`, one card or two, of a block that uses K / C records and pieces) verifies
/// under a bundle that does not fit it, for each kind of misfit of [`MISFITS`]: the groups are counted, and a
/// second pass is made only where the walk cannot tell. A changed file is still refused, with one second
/// pass at most, and the full check refuses every such bundle with none. When a group that the walk itself
/// named then fails, the refusal is announced, every group still named, and a second pass accepts the file if
/// something had been taken by key. Each case is a process of its
/// own, this test again, since a process reads one bundle. Run by hand with the release's words, like the runs of
/// this file's header, before a release and on the final version of a change to the walk.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
#[test]
#[ignore = "needs a release file: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_record_that_does_not_fit_is_survived_and_named() {
    use super::designb_host::{
        FULL_CHECK,
        sched2::{FAIL_A_NAMED_GROUP, FAIL_STAMPED_RUNS},
    };
    use super::kc_bundle::KC_BUNDLE_ENV;
    use std::sync::atomic::Ordering::SeqCst;
    const CASE: &str = "TAMPER_MISFIT";
    let path = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
    let read = |name: &str| std::fs::read(path(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    // `TAMPER_LOW`: level 1 in batches (`VerifyMemory::Low`). What a walk whose named group fails has walked
    // by then depends on the file and on the threads, and two expectations below are of one of each: the
    // one-card proof of mainnet block 25475471 made under the release's words, on one thread. Its ten K / C
    // groups (0 to 9) pass `low`'s limit on their own, and its four groups with stamped pieces come after.
    const LOW_IS_OF: &str = "under TAMPER_LOW this is expected of the one-card proof of block 25475471 \
                             on one thread (RAYON_NUM_THREADS=1), and of no other file or thread count";
    let memory = match std::env::var_os("TAMPER_LOW") {
        Some(_) => {
            assert_eq!(rayon::current_num_threads(), 1, "threads: {LOW_IS_OF}");
            super::verifier_key::VerifyMemory::Low
        }
        None => Default::default(),
    };
    let key = VerifierKey::from_bytes(&read("TAMPER_KEY")).expect("the verifier key");
    let key = key.with_memory(memory);
    let Ok(case) = std::env::var(CASE) else {
        let bundle = read(KC_BUNDLE_ENV);
        let dir = std::env::temp_dir().join(format!("misfits-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rom = super::designb_host::verify::release_key().expect("the release's ROM");
        let rom = &rom.expect("the release's ROM is named").rom;
        for case in 0..=MISFITS.len() {
            let altered = if case == SHORT {
                bundle_without_last_leaves(&bundle, rom)
            } else {
                bundle_with_a_misfit(&bundle, case)
            };
            assert_eq!(
                altered == bundle,
                case >= FAILS,
                "case {case} changes the bundle"
            );
            let own = VerifierKey::from_bytes(&read("TAMPER_KEY"))
                .expect("the verifier key")
                .with_designb_kc_bundle(*blake3::hash(&altered).as_bytes());
            let (b, k) = (dir.join("bundle"), dir.join("key"));
            std::fs::write(&b, altered).unwrap();
            std::fs::write(&k, own.to_bytes()).unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "--nocapture"])
                .arg("lfm::file_tamper_tests::a_record_that_does_not_fit_is_survived_and_named")
                .envs([(CASE, case.to_string())])
                .envs([(KC_BUNDLE_ENV, &b), ("TAMPER_KEY", &k)])
                .status()
                .unwrap();
            assert!(status.success(), "case {case}: {:?}", MISFITS.get(case));
        }
        std::fs::remove_dir_all(&dir).unwrap();
        return;
    };
    // The last case: nothing is wrong.
    let case: usize = case.parse().unwrap();
    let (what, at_once) = MISFITS.get(case).copied().unwrap_or(("nothing", true));
    let wrong = case < MISFITS.len();
    FAIL_STAMPED_RUNS.store(case == FAILS, SeqCst);
    let (bytes, elf) = (read("TAMPER_PROOF"), read("TAMPER_ELF"));
    let parts = Parts::of(&bytes, bytes[8] == CLUSTER_COMPRESSION_FILE_VERSION);
    // The verdict, the second passes made and the groups named.
    let run = |parts: &Parts| {
        let before = (crate::second_passes(), crate::replay_misfits());
        let verdict = parts.verify(&elf, key.read_mode());
        let passes = crate::second_passes() - before.0;
        (verdict, passes, crate::replay_misfits() - before.1)
    };
    let walks = || std::mem::take(&mut *super::designb_host::verify::WALKS.lock().unwrap());
    walks();
    let (verdict, passes, named) = run(&parts);
    // In batches: several, in either pass.
    let made: Vec<usize> = walks().iter().map(|w| w[0]).collect();
    let batches = memory == super::verifier_key::VerifyMemory::Low;
    assert!(
        made.iter().all(|&n| if batches { n > 1 } else { n == 0 }),
        "{made:?}"
    );
    println!("MISFIT {what}: {made:?} batches a walk");
    println!("MISFIT {what}: {verdict:?}, {passes} second passes, {named} groups named");
    assert_eq!(verdict, Ok(()), "{what}");
    assert_eq!(passes, usize::from(!at_once), "{what}");
    assert_eq!(named > 0, wrong, "{what}");
    if wrong && at_once {
        FAIL_A_NAMED_GROUP.store(true, SeqCst);
        let announced = crate::refused_after_records();
        let (verdict, passes, still) = run(&parts);
        println!("MISFIT {what}, a named group fails: {verdict:?}, {still} groups named");
        assert!(!FAIL_A_NAMED_GROUP.load(SeqCst), "{what}: a group failed");
        let of = if batches { LOW_IS_OF } else { "in one pass" };
        // Announced, and decided by a second pass, when the walk had taken something by key. One that stops at
        // `low`'s limit has not come to the groups with stamped pieces: with no K / C record that fits, it had
        // taken nothing.
        let took = !batches || what == "every stamped run";
        assert_eq!(passes, usize::from(took), "{what}: passes: {of}");
        if took {
            assert_eq!(verdict, Ok(()), "{what}: {of}");
            assert!(still >= named, "{what}: groups named: {of}");
        } else {
            assert!(verdict.is_err_and(|e| e.contains("failed by a test")));
            assert_eq!(still, named, "{what}: groups named: {of}");
        }
        let more = crate::refused_after_records() - announced;
        assert_eq!(more, usize::from(took), "{what}: refusals announced: {of}");
    }
    // A changed point: the last proof is then read against another digest.
    let changed = changed_point(&parts, 0).file;
    let (verdict, passes, _) = run(&changed);
    println!("MISFIT {what}, a changed file: {verdict:?}, {passes} second passes");
    assert!(verdict.is_err() && passes <= 1, "{what}");
    FULL_CHECK.store(true, SeqCst);
    let (verdict, passes, _) = run(&parts);
    println!("MISFIT {what}, the full check: {verdict:?}, {passes} second passes");
    assert_eq!((verdict.is_err(), passes), (wrong, 0), "{what}");
}

/// A design W file made before its last level's own query grind (`TAMPER_PROOF`, two cards or one),
/// read as compression 5 under this build's numbers: only its header bytes changed, and the tier
/// files and the key that pins them may be the old release's, whose rule is compression 5's. It is
/// refused by name, and unchanged it is refused by its version.
#[test]
#[ignore = "needs an old release file: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn an_old_w_file_under_this_builds_numbers_is_refused_by_name() {
    let read = |name: &str| {
        let path = std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{name} {path}: {e}"))
    };
    let (mut proof, elf) = (read("TAMPER_PROOF"), read("TAMPER_ELF"));
    let key = VerifierKey::from_bytes(&read("TAMPER_KEY")).expect("the verifier key");
    let inner = proof
        .windows(4)
        .position(|w| w == super::last_level::LAST_FILE_MAGIC)
        .expect("the last level's header");
    let range = proof[8] == CLUSTER_COMPRESSION_FILE_VERSION;
    let verdict = |proof: &[u8], level: ProofCompression| {
        let (_, file) = if range {
            BlockLevelsFile::from_range_published(proof, Some(level))
        } else {
            BlockLevelsFile::from_published(proof, Some(level))
        }?;
        file.verify_prepared(&elf, level, range, key.read_mode())
    };
    assert_eq!((proof[9], proof[inner + 5]), (3, 3), "a compression 3 file");
    let why = verdict(&proof, ProofCompression::Three).expect_err("an old version");
    assert!(
        why.contains("before its last level's own query grind"),
        "{why}"
    );
    println!("OLD W FILE as it is: {why}");
    let five = ProofCompression::Five;
    (proof[9], proof[inner + 5]) = (five.code(), five.code());
    if range {
        proof[inner + 4] = CLUSTER_COMPRESSION_FILE_VERSION_W;
    }
    let why = verdict(&proof, five).expect_err("the old last level under new numbers");
    assert!(why.contains(W_BEFORE_GRIND), "{why}");
    println!("OLD W FILE under this build's numbers: {why}");
}

/// The two-card format of this build's own version (under change U, or the
/// layout that replaces it).
#[test]
#[ignore = "needs a release file: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_release_two_card_file_refuses_every_tamper() {
    let carried = "a tier range file carries each leaf's points and the join's, not";
    let count = [
        carried,
        carried,
        "extra ordinary level points",
        "group-point sets, expected at least",
    ];
    every_tamper_is_refused(
        true,
        CLUSTER_COMPRESSION_FILE_VERSION,
        &count,
        Some(TIER_RULE),
    );
}

/// A two-card file whose JOIN is its last level: a block small enough for the
/// join to take the wrap, or any block under the two-level profile.
#[test]
#[ignore = "needs a release file: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_release_join_last_file_refuses_every_tamper() {
    let count = [
        "the range file has extra ordinary level points",
        "group-point sets, expected at least 2",
    ];
    every_tamper_is_refused(true, CLUSTER_COMPRESSION_FILE_VERSION, &count, None);
}

/// Design W's file, under a release whose range tier file states the W rule.
#[test]
#[ignore = "needs a release file: TAMPER_PROOF, TAMPER_ELF, TAMPER_KEY and the release's words"]
fn a_release_w_file_refuses_every_tamper() {
    let count = [
        "a W range file carries each leaf's points only, not",
        "group-point sets, expected at least 2",
    ];
    let rule = "the range tier file is not the W chain rule's of this W list";
    every_tamper_is_refused(true, CLUSTER_COMPRESSION_FILE_VERSION_W, &count, Some(rule));
}

/// The verifier takes nothing from a compression profile but its stop and its
/// last level, after both headers named the profile the caller asked for. So
/// two profiles equal in both are one profile with two names: compressions 3
/// and 5 in the 128-bit build, and nothing else there. In design B's release builds
/// the query grind of compression 3's last level ([`W_LAST_GRIND`]) tells them apart.
#[test]
fn the_verifier_reads_a_profiles_stop_and_last_level_alone() {
    let same: Vec<_> = ProofCompression::ALL
        .into_iter()
        .enumerate()
        .flat_map(|(i, a)| ProofCompression::ALL[i + 1..].iter().map(move |&b| (a, b)))
        .filter(|&(a, b)| rules(a) == rules(b))
        .collect();
    let aliases = [(ProofCompression::Three, ProofCompression::Five)];
    if super::last_level::SEC160_WIDE_C3 || W_LAST_GRIND.is_some() {
        assert_eq!(same, []);
    } else {
        assert_eq!(same, aliases);
    }
    for (source, entries) in [
        (
            include_str!("levels.rs"),
            &["pub(super) fn verify_blake3_block_compression_using("][..],
        ),
        (
            include_str!("cluster_levels.rs"),
            &["\nfn check_range_compression(", "\nfn check_w_range("][..],
        ),
    ] {
        for entry in entries {
            let at = source.find(entry).unwrap_or_else(|| panic!("{entry}"));
            let body = &source[at..at + source[at..].find("\n}\n").unwrap()];
            let body = body.split_whitespace().collect::<Vec<_>>().join(" ");
            let body = &body[body.find(") -> Result").unwrap()..];
            for (at, word) in body.match_indices("compression") {
                let (before, after) = (&body[..at], &body[at + word.len()..]);
                if before.ends_with(|c: char| c.is_alphanumeric() || c == '_')
                    || after.starts_with(|c: char| c.is_alphanumeric() || c == '_')
                {
                    continue; // Part of another name.
                }
                assert!(
                    after.starts_with(".stop()")
                        || after.starts_with(".last()")
                        || before.ends_with("compression_file_parts(file, ")
                        || before.ends_with("block_file_version(")
                        || before.ends_with("points, wire, "),
                    "{entry} reads `compression{}`",
                    &after[..after.len().min(40)]
                );
            }
        }
    }
}
