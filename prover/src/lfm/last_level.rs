//! The LAST level's own format: the proof the host verifies, never a parent.
//!
//! Every level proves under the same levers ([`super::levels::level_levers`])
//! because every level but the last is verified in-guest by the level above
//! it, and the in-guest verifier needs the stacked instruction columns and
//! today's chains. The last level's proof is verified by the host alone, so it
//! may take the formats only the host verifier checks, each a lever of the
//! W-LFM format that exists and is tested on its own:
//!
//! - **evaluated instruction columns** ([`WlfmPrep::Evaluated`]): the verifier
//!   derives the program, so it evaluates each table's preprocessed prefix at
//!   the table's point itself; no prepared stack is committed or opened;
//! - **a first fold of its own** ([`WlfmLevers::first_fold`]): the first round's
//!   fold, a leaf of `2^k` values a polynomial, the query count sized over the
//!   schedule it gives;
//! - **a final polynomial** ([`FinalPoly::Vars`]): each chain stops committing
//!   once at most `v` variables remain and sends that polynomial.
//!
//! A fourth knob is an encoding, not a format: the last proof's file in the
//! compact wire encoding with every repeated Merkle sibling sent once
//! ([`super::wire::WireFormat::Dedup`]).
//!
//! # A verifier constant, pinned a family
//!
//! The format is the verifier's constant ([`LastLevel::pinned`]): under the
//! BLAKE3 family the last level evaluates its columns, folds 4 variables
//! first and sends a final polynomial ([`LastLevel::ON`]); under Poseidon1
//! those levers are off ([`LastLevel::OFF`], the levers every level proves under:
//! [`super::levels::level_levers`]), and a lever asked for there is refused.
//! Each knob can turn its own lever off (or, under BLAKE3, back on) in a
//! process, for measurement and as a fallback; an unset knob is the family's
//! pinned value. The levels' prover reads the process's value
//! ([`last_level`]) once and gives it to the last level only. The default
//! block verifier selects the rate and shrink from the same process knobs.
//! Its other levers are pinned. The levers are folded into the last level's
//! config and identity, and the verifier checks the named file format
//! independently of the proof.
//! Only the formats proved end to end are taken ([`LastLevel::is_tested`]).
//!
//! # The file
//!
//! The last level's file ([`last_level_file`]) opens with a header: the
//! magic [`LAST_FILE_MAGIC`], the file version [`LAST_FILE_VERSION`], the
//! code of the format the proof was made in ([`LastLevel::code`]) and the
//! encoding's code. A reader is given the one format it checks and refuses a
//! file of another version or another format by name before decoding
//! anything ([`read_last_level_file`]). The range files
//! ([`CLUSTER_LAST_FILE_VERSION`], [`CLUSTER_POINTS_FILE_VERSION`]) carry a
//! validated leaf map as a second statement input to the opt-in cluster
//! verifier. After the
//! common header come the map's little-endian u32 length, one byte per group,
//! and a 32-byte checksum to detect corruption before decoding the proof.
//! For a single leaf the map length is zero and the checksum is omitted.
//! The join's program identity binds the validated map.

use multilinear::whir_chain::FinalPoly;

use super::wire::WireFormat;
use super::wlfm::{WlfmFamily, WlfmLevers, WlfmPrep, WlfmRate};
use crate::tables::types::{FE, FEE};

/// `LAMBDA_VM_LAST_LEVEL_EVALUATED=0|1`: `1` (the BLAKE3 levels' pinned
/// value) evaluates the last level's instruction columns in the verifier,
/// `0` commits and opens them in a prepared stack, as every other level.
/// Unset or empty is the family's pinned value ([`LastLevel::pinned`]).
pub const LAST_EVALUATED_ENV: &str = "LAMBDA_VM_LAST_LEVEL_EVALUATED";

/// `LAMBDA_VM_LAST_LEVEL_FIRST_FOLD=4|off`: `4` (the BLAKE3 levels' pinned
/// value) folds 4 variables in the last level's chains' first round; `off`
/// (or `6`, the same first fold under its own name) is every level's. Unset
/// or empty is the family's pinned value.
pub const LAST_FIRST_FOLD_ENV: &str = "LAMBDA_VM_LAST_LEVEL_FIRST_FOLD";

/// `LAMBDA_VM_LAST_LEVEL_FINAL=9|off`: `9` (the BLAKE3 levels' pinned value)
/// stops the last level's chains at a final polynomial of at most 9
/// variables; `off` (or `0`) commits every round's successor, as every other
/// level. Unset or empty is the family's pinned value.
pub const LAST_FINAL_ENV: &str = "LAMBDA_VM_LAST_LEVEL_FINAL";

/// Blowup of the host-verified last level: 2 (default), 4 or 8.
pub const LAST_LEVEL_BLOWUP_ENV: &str = "LAMBDA_VM_LAST_LEVEL_BLOWUP";

/// Domain shrink of the last level's WHIR rounds: 3 (default) or 2.
pub const LAST_LEVEL_SHRINK_ENV: &str = "LAMBDA_VM_LAST_LEVEL_SHRINK";

/// `LAMBDA_VM_LAST_LEVEL_WIRE=dedup|compact|rkyv`: the encoding of the last
/// level's proof file (an encoding, not a format: the decoded proof is the
/// one the prover made). Unset or empty is [`LAST_WIRE_DEFAULT`].
pub const LAST_WIRE_ENV: &str = "LAMBDA_VM_LAST_LEVEL_WIRE";

/// The last level's file encoding when [`LAST_WIRE_ENV`] is unset: the
/// compact encoding with every repeated Merkle sibling sent once.
pub const LAST_WIRE_DEFAULT: WireFormat = WireFormat::Dedup;

/// The last level's first fold under every lever: a round-0 leaf of 16
/// values a polynomial, where every level's first fold of 6 opens 64.
pub const LAST_FIRST_FOLD_MEASURED: u8 = 4;

/// The last level's final polynomial's width under every lever: the BLAKE3
/// base's own (`block_whir::B3_BASE_FINAL_VARS`).
pub const LAST_FINAL_MEASURED: u8 = 9;

/// A reviewed block proof profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProofSize {
    /// The two-level chain.
    Fast,
    /// The shape-selected final wrap at blowup 4.
    Balanced,
    /// The shape-selected final wrap at blowup 8.
    Compact,
    /// The shape-selected final wrap at blowup 16.
    Smallest,
}

impl ProofSize {
    /// The recursion stopping rule for this profile.
    pub const fn stop(self) -> super::levels::LevelStop {
        match self {
            Self::Fast => super::levels::LevelStop::DEFAULT,
            _ => super::levels::LevelStop::Wrap { polys: 2 },
        }
    }

    /// The final proof's fixed WHIR settings.
    pub const fn last(self) -> LastLevel {
        LastLevel {
            rate: match self {
                Self::Fast | Self::Balanced => WlfmRate::Four,
                Self::Compact => WlfmRate::Eight,
                Self::Smallest => WlfmRate::Sixteen,
            },
            shrink: Some(2),
            ..LastLevel::ON
        }
    }
}

/// The last level's format beyond every level's: a verifier constant, named
/// by both sides. [`LastLevel::pinned`] is a family's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LastLevel {
    /// The instruction columns evaluated by the verifier.
    pub evaluated: bool,
    /// The chains' first fold; `None` is every level's.
    pub first_fold: Option<u8>,
    /// The chains' final polynomial.
    pub final_poly: FinalPoly,
    /// The proof's round-0 blowup.
    pub rate: WlfmRate,
    /// The round domain shrink; absent inherits the chain's round form.
    pub shrink: Option<u8>,
}

impl LastLevel {
    /// Every lever off: the levers every level proves under. The Poseidon1
    /// levels' pinned format, and the BLAKE3 levels' before the last level
    /// had a format of its own.
    pub const OFF: Self = Self {
        evaluated: false,
        first_fold: None,
        final_poly: FinalPoly::Off,
        rate: WlfmRate::Two,
        shrink: None,
    };

    /// The BLAKE3 levels' pinned format, with the ordinary rate and shrink.
    pub const ON: Self = Self {
        evaluated: true,
        first_fold: Some(LAST_FIRST_FOLD_MEASURED),
        final_poly: FinalPoly::Vars(LAST_FINAL_MEASURED),
        ..Self::OFF
    };

    /// The format `family`'s public verifier names, and its prover makes
    /// with every knob unset: [`Self::ON`] under BLAKE3, [`Self::OFF`] under
    /// Poseidon1 (where a lever is refused,
    /// `levels::check_last_level_family`).
    pub const fn pinned(family: WlfmFamily) -> Self {
        match family {
            WlfmFamily::B3 => Self::ON,
            WlfmFamily::P1 => Self::OFF,
        }
    }

    /// Whether every lever is off.
    pub fn is_off(&self) -> bool {
        *self == Self::OFF
    }

    /// Whether this format has been proved and verified end to end: every
    /// original lever off, all on, or one alone. Rate and shrink experiments
    /// use all three original levers.
    pub fn is_tested(&self) -> bool {
        let on = [
            self.evaluated,
            self.first_fold.is_some(),
            self.final_poly != FinalPoly::Off,
        ]
        .iter()
        .filter(|&&b| b)
        .count();
        let measured = self.rate != Self::ON.rate || self.shrink != Self::ON.shrink;
        *self == ProofSize::Smallest.last()
            || (if measured { on == 3 } else { on != 2 }) && self.code().is_some()
    }

    /// The levers the last level proves under: every level's
    /// ([`super::levels::level_levers`]) with this format's own on top.
    pub fn levers(&self, family: WlfmFamily) -> WlfmLevers {
        let every = super::levels::level_levers(family);
        WlfmLevers {
            prep: if self.evaluated {
                WlfmPrep::Evaluated
            } else {
                every.prep
            },
            first_fold: self.first_fold.or(every.first_fold),
            final_poly: match self.final_poly {
                FinalPoly::Off => every.final_poly,
                on => on,
            },
            shrink: self.shrink,
            ..every
        }
    }

    /// Bits 0–2 encode the columns, first fold and final polynomial.
    /// Bit 3 encodes blowup 8, bit 4 shrink 2 and bit 5 blowup 4.
    /// Returns no code for settings the file cannot represent.
    pub fn code(&self) -> Option<u8> {
        let first = match self.first_fold {
            None => 0,
            Some(LAST_FIRST_FOLD_MEASURED) => 2,
            Some(_) => return None,
        };
        let last = match self.final_poly {
            FinalPoly::Off => 0,
            FinalPoly::Vars(LAST_FINAL_MEASURED) => 4,
            FinalPoly::Vars(_) => return None,
        };
        let rate = match self.rate {
            WlfmRate::Two => 0,
            WlfmRate::Four => 32,
            WlfmRate::Eight => 8,
            _ => return None,
        };
        let shrink = match self.shrink {
            None => 0,
            Some(2) => 16,
            Some(_) => return None,
        };
        Some(u8::from(self.evaluated) | first | last | rate | shrink)
    }

    /// The format a header's code names; `None` for a code no format has.
    pub fn from_code(code: u8) -> Option<Self> {
        let rate = match code & (32 | 8) {
            0 => WlfmRate::Two,
            32 => WlfmRate::Four,
            8 => WlfmRate::Eight,
            _ => return None,
        };
        (code < 64).then_some(Self {
            rate,
            shrink: (code & 16 != 0).then_some(2),
            evaluated: code & 1 != 0,
            first_fold: (code & 2 != 0).then_some(LAST_FIRST_FOLD_MEASURED),
            final_poly: if code & 4 != 0 {
                FinalPoly::Vars(LAST_FINAL_MEASURED)
            } else {
                FinalPoly::Off
            },
        })
    }
}

impl std::fmt::Display for LastLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let columns = if self.evaluated {
            "evaluated"
        } else {
            "committed"
        };
        write!(f, "instruction columns {columns}, first fold ")?;
        match self.first_fold {
            Some(k) => write!(f, "{k}")?,
            None => write!(f, "every level's")?,
        }
        match self.final_poly {
            FinalPoly::Vars(v) => write!(f, ", final polynomial of {v} variables")?,
            FinalPoly::Off => write!(f, ", no final polynomial")?,
        }
        write!(f, ", blowup {}", self.rate.factor())?;
        if let Some(shrink) = self.shrink {
            write!(f, ", shrink {shrink}")?;
        }
        Ok(())
    }
}

/// The last-level knobs' words, parsed: `None` where a knob is unset (the
/// family's pinned value, [`LastLevelKnobs::resolve`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LastLevelKnobs {
    /// [`LAST_EVALUATED_ENV`].
    pub evaluated: Option<bool>,
    /// [`LAST_FIRST_FOLD_ENV`]: `Some(None)` is every level's first fold.
    pub first_fold: Option<Option<u8>>,
    /// [`LAST_FINAL_ENV`].
    pub final_poly: Option<FinalPoly>,
    /// [`LAST_LEVEL_BLOWUP_ENV`].
    pub rate: Option<WlfmRate>,
    /// [`LAST_LEVEL_SHRINK_ENV`]: explicit 3 inherits the chain's shrink.
    pub shrink: Option<Option<u8>>,
}

impl LastLevelKnobs {
    /// The format under `family`: each knob's value where it is set, the
    /// family's pinned value ([`LastLevel::pinned`]) where it is not.
    pub fn resolve(self, family: WlfmFamily) -> LastLevel {
        let pinned = LastLevel::pinned(family);
        LastLevel {
            evaluated: self.evaluated.unwrap_or(pinned.evaluated),
            first_fold: self.first_fold.unwrap_or(pinned.first_fold),
            final_poly: self.final_poly.unwrap_or(pinned.final_poly),
            rate: self.rate.unwrap_or(pinned.rate),
            shrink: self.shrink.unwrap_or(pinned.shrink),
        }
    }
}

/// A knob's word, trimmed and lower case; unset or empty is `None`.
fn set_word(word: Option<&str>) -> Option<String> {
    word.map(|w| w.trim().to_ascii_lowercase())
        .filter(|w| !w.is_empty())
}

/// [`LAST_EVALUATED_ENV`]'s word: unset or empty is the family's (`None`),
/// `0` or `off` is off, `1` or `on` is on; anything else is refused.
pub fn evaluated_word(word: Option<&str>) -> Result<Option<bool>, String> {
    match set_word(word).as_deref() {
        None => Ok(None),
        Some("0") | Some("off") => Ok(Some(false)),
        Some("1") | Some("on") => Ok(Some(true)),
        Some(other) => Err(format!(
            "{LAST_EVALUATED_ENV}={other:?}: expected 0, 1, off or on"
        )),
    }
}

/// [`LAST_FIRST_FOLD_ENV`]'s word: unset or empty is the family's (`None`);
/// `off` or `6` (every level's first fold, under its own name) is every
/// level's; `4` is [`LAST_FIRST_FOLD_MEASURED`]; anything else is refused
/// until it is tested.
pub fn first_fold_word(word: Option<&str>) -> Result<Option<Option<u8>>, String> {
    match set_word(word).as_deref() {
        None => Ok(None),
        Some("off") | Some("6") => Ok(Some(None)),
        Some("4") => Ok(Some(Some(LAST_FIRST_FOLD_MEASURED))),
        Some(other) => Err(format!(
            "{LAST_FIRST_FOLD_ENV}={other:?}: expected off or {LAST_FIRST_FOLD_MEASURED}"
        )),
    }
}

/// [`LAST_FINAL_ENV`]'s word: unset or empty is the family's (`None`); `0`
/// or `off` is no final polynomial; `9` is [`LAST_FINAL_MEASURED`];
/// anything else is refused until it is tested.
pub fn final_word(word: Option<&str>) -> Result<Option<FinalPoly>, String> {
    match set_word(word).as_deref() {
        None => Ok(None),
        Some("0") | Some("off") => Ok(Some(FinalPoly::Off)),
        Some("9") => Ok(Some(FinalPoly::Vars(LAST_FINAL_MEASURED))),
        Some(other) => Err(format!(
            "{LAST_FINAL_ENV}={other:?}: expected off or {LAST_FINAL_MEASURED}"
        )),
    }
}

/// [`LAST_WIRE_ENV`]'s word: unset or empty is [`LAST_WIRE_DEFAULT`];
/// `rkyv`, `compact` and `dedup` name their encodings; anything else is
/// refused.
pub fn wire_word(word: Option<&str>) -> Result<WireFormat, String> {
    match set_word(word).as_deref() {
        None => Ok(LAST_WIRE_DEFAULT),
        Some("rkyv") => Ok(WireFormat::Rkyv),
        Some("compact") => Ok(WireFormat::Compact),
        Some("dedup") => Ok(WireFormat::Dedup),
        Some(other) => Err(format!(
            "{LAST_WIRE_ENV}={other:?}: expected rkyv, compact or dedup"
        )),
    }
}

pub(super) fn blowup_word(word: Option<&str>) -> Result<Option<WlfmRate>, String> {
    match set_word(word).as_deref() {
        None => Ok(None),
        Some("2") => Ok(Some(WlfmRate::Two)),
        Some("4") => Ok(Some(WlfmRate::Four)),
        Some("8") => Ok(Some(WlfmRate::Eight)),
        Some(other) => Err(format!(
            "{LAST_LEVEL_BLOWUP_ENV}={other:?}: expected 2, 4 or 8"
        )),
    }
}

pub(super) fn shrink_word(word: Option<&str>) -> Result<Option<Option<u8>>, String> {
    match set_word(word).as_deref() {
        None => Ok(None),
        Some("3") => Ok(Some(None)),
        Some("2") => Ok(Some(Some(2))),
        Some(other) => Err(format!(
            "{LAST_LEVEL_SHRINK_ENV}={other:?}: expected 3 or 2"
        )),
    }
}

/// The format knobs' words, parsed.
pub fn last_level_knobs(
    evaluated: Option<&str>,
    first_fold: Option<&str>,
    final_poly: Option<&str>,
    blowup: Option<&str>,
    shrink: Option<&str>,
) -> Result<LastLevelKnobs, String> {
    Ok(LastLevelKnobs {
        evaluated: evaluated_word(evaluated)?,
        first_fold: first_fold_word(first_fold)?,
        final_poly: final_word(final_poly)?,
        rate: blowup_word(blowup)?,
        shrink: shrink_word(shrink)?,
    })
}

/// A knob's word in this process; a word that is not Unicode is refused.
fn env_word(name: &str) -> Result<Option<String>, String> {
    match std::env::var(name) {
        Ok(w) => Ok(Some(w)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(w)) => Err(format!("{name}={w:?}: not a word")),
    }
}

/// The format knobs the environment sets, parsed now.
pub fn last_level_knobs_from_env() -> Result<LastLevelKnobs, String> {
    last_level_knobs(
        env_word(LAST_EVALUATED_ENV)?.as_deref(),
        env_word(LAST_FIRST_FOLD_ENV)?.as_deref(),
        env_word(LAST_FINAL_ENV)?.as_deref(),
        env_word(LAST_LEVEL_BLOWUP_ENV)?.as_deref(),
        env_word(LAST_LEVEL_SHRINK_ENV)?.as_deref(),
    )
}

/// The last level's format in this process under `family`: a test's
/// override on this thread, else the environment's knobs (read once) over
/// the family's pinned format ([`LastLevelKnobs::resolve`]).
pub fn last_level(family: WlfmFamily) -> Result<LastLevel, String> {
    #[cfg(test)]
    if let Some(last) = test_last::get() {
        return Ok(last);
    }
    static KNOBS: std::sync::OnceLock<Result<LastLevelKnobs, String>> = std::sync::OnceLock::new();
    KNOBS
        .get_or_init(last_level_knobs_from_env)
        .clone()
        .map(|knobs| knobs.resolve(family))
}

/// The last level's file encoding in this process ([`LAST_WIRE_ENV`]).
pub fn last_wire() -> Result<WireFormat, String> {
    wire_word(env_word(LAST_WIRE_ENV)?.as_deref())
}

/// The first bytes of a last-level file.
pub const LAST_FILE_MAGIC: [u8; 4] = *b"LVLF";

/// The last-level file's version: the header's layout and what its codes
/// mean. A reader reads this version alone.
pub const LAST_FILE_VERSION: u8 = 1;

/// The last-level file's version when level 1 is bound by evaluation
/// (`levels::Level1Binding::Evaluated`): [`LAST_FILE_VERSION`]'s header, then
/// level 1's points ([`last_level_file_with_points`]), then the same body. A
/// reader reads one version alone, the one its binding names. Version 4:
/// the levels' challenge sampler tests a candidate's range with three-row
/// nonzero tests (`edsl::is_nonzero`), so both levels' programs differ from
/// version 3's. The same layout made before it,
/// [`LAST_FILE_VERSION_POINTS_DECOMPOSED_RANGE`], and the one before that,
/// [`LAST_FILE_VERSION_POINTS_GREEDY`], are refused by name before anything
/// is derived.
pub const LAST_FILE_VERSION_POINTS: u8 = 4;

/// A retired version of [`LAST_FILE_VERSION_POINTS`]: the same layout, its
/// levels' challenge sampler testing a candidate's range on 32-bit
/// decompositions (the programs before the nonzero test). No reader reads
/// it; it is named so that its refusal says what it holds.
pub const LAST_FILE_VERSION_POINTS_DECOMPOSED_RANGE: u8 = 3;

/// The first retired version of [`LAST_FILE_VERSION_POINTS`]: the same
/// layout, its level 1's lean tables cut greedily (before their tail rule).
/// No reader reads it; it is named so that its refusal says what it holds.
pub const LAST_FILE_VERSION_POINTS_GREEDY: u8 = 2;

/// The most points a points file may carry (one a level-1 table with
/// instruction columns): a reader refuses more before it allocates them.
pub const MAX_FILE_POINTS: usize = 1 << 12;

/// The most coordinates a point may have (a table's height in variables).
pub const MAX_POINT_COORDINATES: usize = 64;

/// The Goldilocks modulus: a coordinate's canonical value is below it.
const GOLDILOCKS: u64 = 0xFFFF_FFFF_0000_0001;

/// The range files take versions of their own, from [`CLUSTER_FILE_VERSIONS`]
/// up (the high bit set), so the default files' versions, which move one at
/// a time from 1, never meet them. Each range version names its levels'
/// programs as the default points version does: a change that moves them
/// takes the next range version.
pub const CLUSTER_FILE_VERSIONS: u8 = 0x80;

/// The range file of one leaf, bound by its prepared roots: the header, a
/// zero leaf-map length, the proof. Version 0x81: the levels' sampler tests
/// a candidate's range by division, as [`LAST_FILE_VERSION_POINTS`]' does.
/// The same layout made before it took version 4, now the default points
/// file's: a range reader refuses a version-4 file as a default one.
pub const CLUSTER_LAST_FILE_VERSION: u8 = CLUSTER_FILE_VERSIONS | 1;

/// The range file of several leaves, each bound by evaluation: the header,
/// the statement's leaf map (its length, its bytes, its checksum), then each
/// leaf's points in leaf order (each block as a points file carries them,
/// [`LAST_FILE_VERSION_POINTS`]; [`MAX_FILE_POINTS`] over all leaves), then
/// the join's proof. A reader of one leaf's file refuses it, and the reverse.
/// Each base group's commit-time point is drawn under its label by owner
/// (`multilinear_block::group_label`: its leaf in the map and its index
/// among that leaf's groups), which every leaf derives from the map, and the
/// base takes each owner's groups together, in range order. Version 0x82:
/// the levels' sampler tests a candidate's range by division, as
/// [`LAST_FILE_VERSION_POINTS`]' does. The same layout made before it,
/// [`CLUSTER_POINTS_FILE_VERSION_DECOMPOSED_RANGE`], and the one before that,
/// [`CLUSTER_POINTS_FILE_VERSION_INDEXED`], are refused by name before
/// anything is derived. A range proof of the base alone keeps
/// the default format (each group labelled by its place, its index relayed
/// between machines): it is a default block proof, and the default levels
/// over it ship [`LAST_FILE_VERSION`] or [`LAST_FILE_VERSION_POINTS`] files,
/// which a range reader refuses by version, as a default reader refuses this
/// one.
pub const CLUSTER_POINTS_FILE_VERSION: u8 = CLUSTER_FILE_VERSIONS | 2;

/// A retired version of [`CLUSTER_POINTS_FILE_VERSION`]: the same layout, its
/// levels' challenge sampler testing a candidate's range on 32-bit
/// decompositions. No reader reads it; it is named so that its refusal says
/// what it holds.
pub const CLUSTER_POINTS_FILE_VERSION_DECOMPOSED_RANGE: u8 = 6;

/// The retired version of [`CLUSTER_POINTS_FILE_VERSION`]: the same layout,
/// each base group's commit-time point drawn under its place in the block.
/// No reader reads it; it is named so that its refusal says what it holds.
pub const CLUSTER_POINTS_FILE_VERSION_INDEXED: u8 = 5;

/// The header's length: the magic, the version, the format's code and the
/// encoding's code.
pub const LAST_FILE_HEADER: usize = LAST_FILE_MAGIC.len() + 3;

/// An encoding's code in the file header.
fn wire_code(wire: WireFormat) -> u8 {
    match wire {
        WireFormat::Rkyv => 0,
        WireFormat::Compact => 1,
        WireFormat::Dedup => 2,
    }
}

/// The last level's proof, made in `format`, as a file in `wire`'s encoding:
/// the header ([`LAST_FILE_MAGIC`], [`LAST_FILE_VERSION`], `format`'s code,
/// the encoding's code), then the rkyv archive or the compact bytes
/// ([`super::wire`]).
pub fn last_level_file(
    proof: &super::wlfm::WlfmProof,
    format: LastLevel,
    wire: WireFormat,
) -> Result<Vec<u8>, String> {
    file_of(proof, FilePrefix::None, format, wire)
}

/// [`last_level_file`] in version [`LAST_FILE_VERSION_POINTS`]: the header,
/// then level 1's `points` (a u32 LE count, then each point as a one-byte
/// coordinate count and each coordinate's three canonical u64 LE values),
/// then the same body. The points are where the host evaluates level 1's
/// instruction columns (`wlfm::check_digested`).
pub fn last_level_file_with_points(
    proof: &super::wlfm::WlfmProof,
    points: &[Vec<FEE>],
    format: LastLevel,
    wire: WireFormat,
) -> Result<Vec<u8>, String> {
    file_of(proof, FilePrefix::Points(points), format, wire)
}

/// A range file: one leaf's ([`CLUSTER_LAST_FILE_VERSION`], no map and no
/// points), or several leaves' ([`CLUSTER_POINTS_FILE_VERSION`], the map and
/// one points block a leaf).
pub(crate) fn encode_file(
    proof: &super::wlfm::WlfmProof,
    format: LastLevel,
    wire: WireFormat,
    map: Option<&super::cluster_levels::LeafMap>,
    points: &[Vec<Vec<FEE>>],
) -> Result<Vec<u8>, String> {
    match map {
        None if !points.is_empty() => Err("a range file of one leaf carries no points".into()),
        Some(map) if points.len() != map.num_leaves() => Err(format!(
            "a range file of {} leaves carries {} points blocks",
            map.num_leaves(),
            points.len()
        )),
        _ => file_of(proof, FilePrefix::LeafMap(map, points), format, wire),
    }
}

enum FilePrefix<'a> {
    None,
    Points(&'a [Vec<FEE>]),
    LeafMap(
        Option<&'a super::cluster_levels::LeafMap>,
        &'a [Vec<Vec<FEE>>],
    ),
}

fn file_of(
    proof: &super::wlfm::WlfmProof,
    prefix: FilePrefix<'_>,
    format: LastLevel,
    wire: WireFormat,
) -> Result<Vec<u8>, String> {
    let code = format
        .code()
        .ok_or_else(|| format!("the last level's format ({format}) has no file code"))?;
    let body = match super::wire::encode_as(proof, wire) {
        Some(bytes) => bytes,
        None => rkyv::to_bytes::<rkyv::rancor::Error>(proof)
            .map(|b| b.to_vec())
            .map_err(|e| format!("the last level's archive: {e}"))?,
    };
    let version = match prefix {
        FilePrefix::None => LAST_FILE_VERSION,
        FilePrefix::Points(_) => LAST_FILE_VERSION_POINTS,
        FilePrefix::LeafMap(None, _) => CLUSTER_LAST_FILE_VERSION,
        FilePrefix::LeafMap(Some(_), _) => CLUSTER_POINTS_FILE_VERSION,
    };
    let mut file = Vec::with_capacity(LAST_FILE_HEADER + body.len());
    file.extend_from_slice(&LAST_FILE_MAGIC);
    file.extend_from_slice(&[version, code, wire_code(wire)]);
    match prefix {
        FilePrefix::None => {}
        FilePrefix::Points(points) => put_points(&mut file, points)?,
        FilePrefix::LeafMap(None, _) => file.extend_from_slice(&0u32.to_le_bytes()),
        FilePrefix::LeafMap(Some(map), points) => {
            let bytes = map.as_bytes();
            let len = u32::try_from(bytes.len()).map_err(|_| "leaf map length overflows u32")?;
            file.extend_from_slice(&len.to_le_bytes());
            file.extend_from_slice(bytes);
            file.extend_from_slice(&leaf_map_checksum(bytes));
            let total: usize = points.iter().map(Vec::len).sum();
            if total > MAX_FILE_POINTS {
                return Err(format!(
                    "{total} points over the leaves, more than a file carries ({MAX_FILE_POINTS})"
                ));
            }
            for leaf in points {
                put_points(&mut file, leaf)?;
            }
        }
    }
    file.extend_from_slice(&body);
    Ok(file)
}

/// Level 1's points as a points file ([`LAST_FILE_VERSION_POINTS`]) carries
/// them.
fn put_points(out: &mut Vec<u8>, points: &[Vec<FEE>]) -> Result<(), String> {
    use math::field::traits::IsPrimeField;
    if points.len() > MAX_FILE_POINTS {
        return Err(format!(
            "{} points, more than a file carries ({MAX_FILE_POINTS})",
            points.len()
        ));
    }
    out.extend_from_slice(&(points.len() as u32).to_le_bytes());
    for point in points {
        if point.len() > MAX_POINT_COORDINATES {
            return Err(format!(
                "a point of {} coordinates, more than a file carries ({MAX_POINT_COORDINATES})",
                point.len()
            ));
        }
        out.push(point.len() as u8);
        for coordinate in point {
            for c in coordinate.value() {
                let v = crate::tables::types::GoldilocksField::canonical(c.value());
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Level 1's points from the front of `bytes`, and the bytes after them.
/// Refused, never panicked on: a count or a point above its cap, a truncated
/// point, a coordinate value at or above the modulus.
fn take_points(bytes: &[u8]) -> Result<(Vec<Vec<FEE>>, &[u8]), String> {
    let Some((count, mut rest)) = bytes.split_at_checked(4) else {
        return Err("the last-level file's points: no count".into());
    };
    let count = u32::from_le_bytes(count.try_into().map_err(|_| "a count")?) as usize;
    if count > MAX_FILE_POINTS {
        return Err(format!(
            "the last-level file carries {count} points, more than any level 1 has ({MAX_FILE_POINTS})"
        ));
    }
    let mut points = Vec::with_capacity(count);
    for p in 0..count {
        let Some((&len, after)) = rest.split_first() else {
            return Err(format!("the last-level file's point {p} is cut short"));
        };
        let len = usize::from(len);
        if len > MAX_POINT_COORDINATES {
            return Err(format!(
                "the last-level file's point {p} has {len} coordinates, more than any table ({MAX_POINT_COORDINATES})"
            ));
        }
        let Some((coordinates, after)) = after.split_at_checked(len * 24) else {
            return Err(format!("the last-level file's point {p} is cut short"));
        };
        let mut point = Vec::with_capacity(len);
        for coordinate in coordinates.chunks_exact(24) {
            let mut lanes = [FE::zero(), FE::zero(), FE::zero()];
            for (lane, bytes) in lanes.iter_mut().zip(coordinate.chunks_exact(8)) {
                let v = u64::from_le_bytes(bytes.try_into().map_err(|_| "a coordinate")?);
                if v >= GOLDILOCKS {
                    return Err(format!(
                        "the last-level file's point {p} has a coordinate at or above the modulus"
                    ));
                }
                *lane = FE::from(v);
            }
            point.push(FEE::new(lanes));
        }
        points.push(point);
        rest = after;
    }
    Ok((points, rest))
}

/// The proof a last-level file holds ([`last_level_file`]), for a verifier
/// that checks the last level's format `format`. Refused before anything is
/// decoded unless the file opens with the magic, is of [`LAST_FILE_VERSION`]
/// and names `format`'s code: a file made in another format is refused with
/// both formats named. A compact body must be exactly one proof's encoding;
/// an archive body is validated by rkyv and is not held to one encoding. The
/// proof read is then verified in full by the caller; the header decides
/// nothing the verifier checks.
pub fn read_last_level_file(
    bytes: &[u8],
    format: LastLevel,
) -> Result<super::wlfm::WlfmProof, String> {
    read_file(bytes, format, LAST_FILE_VERSION).map(|(proof, _)| proof)
}

/// [`read_last_level_file`] for a file of [`LAST_FILE_VERSION_POINTS`]
/// ([`last_level_file_with_points`]): the proof and level 1's points. A file
/// of any other version (1, or the retired 2 and 3) is refused by name. The
/// points are untrusted: their count
/// and their lengths are checked against level 1 by the caller
/// (`wlfm::check_digested`), their values here.
pub fn read_last_level_file_with_points(
    bytes: &[u8],
    format: LastLevel,
) -> Result<(super::wlfm::WlfmProof, Vec<Vec<FEE>>), String> {
    read_file(bytes, format, LAST_FILE_VERSION_POINTS)
        .map(|(proof, points)| (proof, points.unwrap_or_default()))
}

/// What each version's file holds, for a refusal's text.
fn version_holds(version: u8) -> &'static str {
    match version {
        LAST_FILE_VERSION => "level 1 bound by its prepared roots, no points",
        LAST_FILE_VERSION_POINTS => {
            "level 1's points: level 1 bound by evaluation, its lean tables' tails folded, \
             the levels' sampler testing a candidate's range by division"
        }
        LAST_FILE_VERSION_POINTS_DECOMPOSED_RANGE => {
            "level 1's points, the levels' sampler testing a candidate's range on 32-bit \
             decompositions (retired)"
        }
        LAST_FILE_VERSION_POINTS_GREEDY => {
            "level 1's points, its lean tables cut before the tail rule (retired)"
        }
        CLUSTER_LAST_FILE_VERSION => "one range leaf bound by its prepared roots",
        CLUSTER_POINTS_FILE_VERSION => {
            "range leaves bound by evaluation, each leaf's points, groups labelled by owner"
        }
        CLUSTER_POINTS_FILE_VERSION_DECOMPOSED_RANGE => {
            "range leaves bound by evaluation, the levels' sampler testing a candidate's range \
             on 32-bit decompositions (a retired range version)"
        }
        CLUSTER_POINTS_FILE_VERSION_INDEXED => {
            "range leaves bound by evaluation, groups labelled by their place (a retired range \
             version)"
        }
        _ => "a layout no verifier reads",
    }
}

/// A file's proof, and its points when its version carries them.
type FileRead = (super::wlfm::WlfmProof, Option<Vec<Vec<FEE>>>);

fn read_file(bytes: &[u8], format: LastLevel, read: u8) -> Result<FileRead, String> {
    let (wire, body) = file_header(bytes, format, read)?;
    let (points, body) = if read == LAST_FILE_VERSION_POINTS {
        let (points, body) = take_points(body)?;
        (Some(points), body)
    } else {
        (None, body)
    };
    Ok((decode_body(wire, body)?, points))
}

/// A range file's parts before its proof: the leaf map (none for one leaf),
/// each leaf's points in leaf order (none for one leaf), the encoding's code
/// and the proof's bytes.
pub(crate) type ClusterFileParts<'a> = (
    Option<super::cluster_levels::LeafMap>,
    Vec<Vec<Vec<FEE>>>,
    u8,
    &'a [u8],
);

/// The range file checks the version, the map and the points before handing
/// any bytes to a proof decoder. One leaf: [`CLUSTER_LAST_FILE_VERSION`] with
/// a zero map length. Several: [`CLUSTER_POINTS_FILE_VERSION`] with the map,
/// its checksum and one points block a leaf of the map. Every other version is
/// refused by name.
pub(crate) fn cluster_file_parts(
    bytes: &[u8],
    format: LastLevel,
    groups: usize,
) -> Result<ClusterFileParts<'_>, String> {
    let read = match bytes.get(4) {
        Some(&CLUSTER_POINTS_FILE_VERSION) => CLUSTER_POINTS_FILE_VERSION,
        Some(&version)
            if version != CLUSTER_LAST_FILE_VERSION && bytes.starts_with(&LAST_FILE_MAGIC) =>
        {
            // What the file is, then both versions this reader reads, by name.
            let kind = match version {
                LAST_FILE_VERSION
                | LAST_FILE_VERSION_POINTS
                | LAST_FILE_VERSION_POINTS_DECOMPOSED_RANGE
                | LAST_FILE_VERSION_POINTS_GREEDY => "a default last-level file, not a range file",
                CLUSTER_POINTS_FILE_VERSION_DECOMPOSED_RANGE
                | CLUSTER_POINTS_FILE_VERSION_INDEXED => "a retired range file version",
                _ => "an unknown file version",
            };
            return Err(format!(
                "last-level file version {version} ({}): {kind}; a range reader reads version \
                 {CLUSTER_LAST_FILE_VERSION} ({}) or {CLUSTER_POINTS_FILE_VERSION} ({})",
                version_holds(version),
                version_holds(CLUSTER_LAST_FILE_VERSION),
                version_holds(CLUSTER_POINTS_FILE_VERSION)
            ));
        }
        _ => CLUSTER_LAST_FILE_VERSION,
    };
    let (wire, body) = file_header(bytes, format, read)?;
    let (len, remaining) = body
        .split_at_checked(4)
        .ok_or("truncated leaf map length")?;
    let len = u32::from_le_bytes(len.try_into().expect("four bytes")) as usize;
    if read == CLUSTER_LAST_FILE_VERSION {
        if len != 0 {
            return Err(format!(
                "a version-{CLUSTER_LAST_FILE_VERSION} range file is one leaf's, with no leaf map; \
                 several leaves are version {CLUSTER_POINTS_FILE_VERSION}"
            ));
        }
        return Ok((None, Vec::new(), wire, remaining));
    }
    if len != groups {
        return Err(format!("leaf map length {len}, expected {groups} groups"));
    }
    let (map, remaining) = remaining
        .split_at_checked(len)
        .ok_or("truncated leaf map")?;
    let (checksum, mut rest) = remaining
        .split_at_checked(32)
        .ok_or("truncated leaf map checksum")?;
    if checksum != leaf_map_checksum(map) {
        return Err("altered leaf map: checksum mismatch".into());
    }
    let map = super::cluster_levels::LeafMap::decode(map, groups)?;
    let mut points = Vec::with_capacity(map.num_leaves());
    let mut total = 0usize;
    for leaf in 0..map.num_leaves() {
        let (block, after) = take_points(rest)
            .map_err(|e| format!("leaf {leaf}'s points truncated or malformed: {e}"))?;
        total += block.len();
        if total > MAX_FILE_POINTS {
            return Err(format!(
                "the range file carries more than {MAX_FILE_POINTS} points over its leaves"
            ));
        }
        points.push(block);
        rest = after;
    }
    Ok((Some(map), points, wire, rest))
}

fn leaf_map_checksum(bytes: &[u8]) -> [u8; 32] {
    use digest::Digest;
    crypto::hash::blake3::chain::Blake3Std::digest(bytes).into()
}

fn file_header(bytes: &[u8], format: LastLevel, read: u8) -> Result<(u8, &[u8]), String> {
    let want = format
        .code()
        .ok_or_else(|| format!("the verifier's last-level format ({format}) has no file code"))?;
    let Some((header, body)) = bytes.split_at_checked(LAST_FILE_HEADER) else {
        return Err("not a last-level file: shorter than its header".into());
    };
    if header[..LAST_FILE_MAGIC.len()] != LAST_FILE_MAGIC {
        return Err("not a last-level file: no LVLF header".into());
    }
    let (version, code, wire) = (header[4], header[5], header[6]);
    if version != read {
        return Err(format!(
            "last-level file version {version}, this verifier reads {read} (version \
             {version}: {}; version {read}: {})",
            version_holds(version),
            version_holds(read)
        ));
    }
    if code != want {
        let made = LastLevel::from_code(code)
            .map_or_else(|| "a code no format has".to_string(), |f| f.to_string());
        return Err(format!(
            "the last-level file's proof is in format {code} ({made}); this verifier checks \
             format {want} ({format})"
        ));
    }
    Ok((wire, body))
}

pub(crate) fn decode_body(wire: u8, body: &[u8]) -> Result<super::wlfm::WlfmProof, String> {
    match wire {
        0 => {
            super::wire::check_wire_len(body)?;
            let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(body.len());
            aligned.extend_from_slice(body);
            rkyv::from_bytes::<super::wlfm::WlfmProof, rkyv::rancor::Error>(&aligned)
                .map_err(|e| format!("the last level's archive: {e}"))
        }
        1 => super::wire::decode(body),
        2 => super::wire::decode_dedup(body),
        other => Err(format!("the last-level file's encoding {other} is unknown")),
    }
}

/// A test's last-level format for this thread until the guard drops.
#[cfg(test)]
pub(crate) fn set_last_level_for_test(last: LastLevel) -> test_last::Guard {
    test_last::set(last)
}

#[cfg(test)]
pub(crate) mod test_last {
    use super::LastLevel;
    use std::cell::Cell;

    thread_local! {
        static LAST: Cell<Option<LastLevel>> = const { Cell::new(None) };
    }

    /// Restores the thread's earlier override when dropped.
    pub(crate) struct Guard(Option<LastLevel>);

    impl Drop for Guard {
        fn drop(&mut self) {
            LAST.with(|c| c.set(self.0));
        }
    }

    pub(super) fn set(last: LastLevel) -> Guard {
        Guard(LAST.with(|c| c.replace(Some(last))))
    }

    pub(super) fn get() -> Option<LastLevel> {
        LAST.with(Cell::get)
    }
}

#[cfg(test)]
mod points_tests {
    use super::{GOLDILOCKS, MAX_FILE_POINTS, MAX_POINT_COORDINATES, put_points, take_points};
    use crate::tables::types::{FE, FEE};

    fn points() -> Vec<Vec<FEE>> {
        (0..3u64)
            .map(|p| {
                (0..(p as usize + 2))
                    .map(|k| {
                        let k = k as u64;
                        FEE::new([FE::from(p + k), FE::from(GOLDILOCKS - 1), FE::from(k)])
                    })
                    .collect()
            })
            .collect()
    }

    /// ★ The points as untrusted input: written and read back, with the bytes
    /// after them left; refused, never panicked on, when cut at any byte,
    /// when the count or a point's length is above its cap, and when a
    /// coordinate's value is the modulus or above (the largest canonical
    /// value is taken).
    #[test]
    fn the_points_round_trip_and_every_malformed_point_is_refused() {
        let points = points();
        let mut bytes = Vec::new();
        put_points(&mut bytes, &points).expect("written");
        let end = bytes.len();
        bytes.extend_from_slice(b"BODY");
        let (read, rest) = take_points(&bytes).expect("read");
        assert_eq!(read, points);
        assert_eq!(rest, b"BODY");
        for cut in 0..end {
            let e = take_points(&bytes[..cut]).expect_err("a cut");
            assert!(
                e.contains("cut short") || e.contains("no count"),
                "{cut}: {e}"
            );
        }
        let mut count = bytes.clone();
        count[..4].copy_from_slice(&(MAX_FILE_POINTS as u32 + 1).to_le_bytes());
        assert!(
            take_points(&count)
                .expect_err("a count")
                .contains("more than")
        );
        let mut long = bytes.clone();
        long[4] = MAX_POINT_COORDINATES as u8 + 1;
        assert!(
            take_points(&long)
                .expect_err("a length")
                .contains("more than")
        );
        for (lane, value) in [(0usize, GOLDILOCKS), (2, u64::MAX)] {
            let mut high = bytes.clone();
            let at = 5 + 8 * lane;
            high[at..at + 8].copy_from_slice(&value.to_le_bytes());
            let e = take_points(&high).expect_err("a coordinate at the modulus");
            assert!(e.contains("modulus"), "{e}");
        }
        let too_many = vec![Vec::new(); MAX_FILE_POINTS + 1];
        assert!(put_points(&mut Vec::new(), &too_many).is_err());
        let too_long = vec![vec![FEE::zero(); MAX_POINT_COORDINATES + 1]];
        assert!(put_points(&mut Vec::new(), &too_long).is_err());
        let (none, rest) = take_points(&[0, 0, 0, 0]).expect("no point");
        assert!(none.is_empty() && rest.is_empty());
    }
}
