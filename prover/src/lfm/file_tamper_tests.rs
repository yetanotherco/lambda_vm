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
    put_group_point_sets, take_group_point_sets,
};
use super::levels::{LevelStop, MAX_LEVELS};
use super::levels_file::BlockLevelsFile;
use super::verifier_key::{KeyMode, VerifierKey};
use super::wire::{Out, Reader, Wire, take_first_tight_path_offset, take_frontier_counts};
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
        take_frontier_counts();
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

/// The last proof's Merkle frontiers, from `at` to the end of the file, tampered
/// with: in the last chain's list a node changed, the first and the last one
/// missing, one too many at the end and in the middle, two exchanged, and a byte
/// cut off. All but the cut byte decode (that list has no count), so the openings
/// must refuse them. In a file of several chains (`counts`, one for each but the
/// last), the only number the form states too: a count one too high, one too low,
/// and a node moved to the next chain and back with both counts changed to match,
/// each refused by the chain it belongs to; and a count past the bytes left.
pub(crate) fn changed_frontier(parts: &Parts, at: usize, counts: &[usize]) -> Vec<Tamper> {
    const NODE: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;
    type Node = [u8; NODE];
    let mut lists: Vec<Vec<Node>> = Vec::new();
    let mut reader = Reader::new(&parts.wire[at..]);
    let nodes = |reader: &mut Reader<'_>, n: usize| -> Vec<Node> {
        let bytes = reader.take(n * NODE).unwrap();
        bytes
            .chunks_exact(NODE)
            .map(|c| c.try_into().unwrap())
            .collect()
    };
    for &count in counts {
        assert_eq!(
            reader.length(usize::MAX).unwrap(),
            count,
            "the count stated"
        );
        lists.push(nodes(&mut reader, count));
    }
    let left = reader.left();
    assert!(left.is_multiple_of(NODE), "whole nodes");
    lists.push(nodes(&mut reader, left / NODE));
    let body = |lists: &[Vec<Node>], counts: &[usize]| {
        let mut out = Out::new(false);
        out.extend_from_slice(&parts.wire[..at]);
        for (i, list) in lists.iter().enumerate() {
            if let Some(&count) = counts.get(i) {
                (count as u64).put(&mut out);
            }
            list.iter().for_each(|node| out.extend_from_slice(node));
        }
        out.into_bytes()
    };
    assert_eq!(body(&lists, counts), parts.wire, "taken apart and put back");
    let last = lists.len() - 1;
    let n = lists[last].len();
    assert!(n > 64, "{n} nodes");
    let (root, over) = ("FrontierRejected", "FrontierLeftover");
    let mut out = Vec::new();
    let mut tamper = |name: &str, check, wire: Vec<u8>| {
        assert_ne!(wire, parts.wire, "{name}");
        let mut file = parts.clone();
        file.wire = wire;
        out.push(Tamper {
            name: name.into(),
            file,
            check: Some(check),
        });
    };
    let edited = |edit: &dyn Fn(&mut Vec<Node>)| {
        let mut lists = lists.clone();
        edit(&mut lists[last]);
        body(&lists, counts)
    };
    tamper(
        "the first frontier node changed",
        root,
        edited(&|l| l[0][8] ^= 1),
    );
    tamper(
        "a frontier node changed",
        root,
        edited(&|l| l[n / 2][0] ^= 1),
    );
    tamper(
        "the last frontier node changed",
        root,
        edited(&|l| l[n - 1][NODE - 1] ^= 1),
    );
    tamper(
        "the first frontier node missing",
        root,
        edited(&|l| drop(l.remove(0))),
    );
    tamper(
        "the last frontier node missing",
        root,
        edited(&|l| drop(l.pop())),
    );
    tamper(
        "a frontier node too many at the end",
        over,
        edited(&|l| l.push(l[n - 1])),
    );
    tamper(
        "a frontier node too many",
        root,
        edited(&|l| l.insert(n / 2, l[0])),
    );
    tamper(
        "two frontier nodes exchanged",
        root,
        edited(&|l| l.swap(n / 2, n / 2 + 1)),
    );
    let cut = parts.wire[..parts.wire.len() - 1].to_vec();
    tamper("a byte of the frontier missing", "is not whole nodes", cut);
    if let Some(at) = last.checked_sub(1) {
        let with = |at: usize, count: usize| {
            let mut counts = counts.to_vec();
            counts[at] = count;
            body(&lists, &counts)
        };
        tamper("a node count one too high", over, with(at, counts[at] + 1));
        tamper("a node count one too low", root, with(at, counts[at] - 1));
        let moved = |edit: &dyn Fn(&mut Vec<Vec<Node>>)| {
            let mut lists = lists.clone();
            edit(&mut lists);
            let counts: Vec<_> = lists[..last].iter().map(Vec::len).collect();
            body(&lists, &counts)
        };
        let to_next = moved(&|l| {
            let node = l[0].pop().unwrap();
            l[1].insert(0, node);
        });
        tamper(
            "a node moved to the next chain, both counts changed",
            root,
            to_next,
        );
        let back = moved(&|l| {
            let node = l[1].remove(0);
            l[0].push(node);
        });
        tamper(
            "a node moved to the chain before, both counts changed",
            over,
            back,
        );
        tamper(
            "a node count past the bytes left",
            "past the limit",
            with(0, 1 << 40),
        );
    }
    out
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
        file.header[4] = CLUSTER_COMPRESSION_FILE_VERSION;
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
    let path = parts.control(&elf, key.read_mode());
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
        changed_frontier(&parts, path, &take_frontier_counts())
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

/// A two-card file whose JOIN is its last level: any block under the two-level
/// profile, whose last level may open several chains (the node counts' tampers),
/// or a block small enough for the join to take the wrap.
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
/// and 5 in the 128-bit build, and nothing else there.
#[test]
fn the_verifier_reads_a_profiles_stop_and_last_level_alone() {
    let same: Vec<_> = ProofCompression::ALL
        .into_iter()
        .enumerate()
        .flat_map(|(i, a)| ProofCompression::ALL[i + 1..].iter().map(move |&b| (a, b)))
        .filter(|&(a, b)| rules(a) == rules(b))
        .collect();
    let aliases = [(ProofCompression::Three, ProofCompression::Five)];
    if super::last_level::SEC160_WIDE_C3 {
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
                        || before.ends_with("points, wire, "),
                    "{entry} reads `compression{}`",
                    &after[..after.len().min(40)]
                );
            }
        }
    }
}
