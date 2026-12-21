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
//! # Pinned verifier format
//!
//! [`LastLevel::ON`] is the pinned BLAKE3 last-level format. The process
//! knobs can select the supported alternate settings for measurements.
//! Published block verifiers select these settings from their fixed format.
//! The rate and shrink environment words are for prover measurements.
//!
//! # The file
//!
//! The last level's file opens with a header: the magic
//! [`LAST_FILE_MAGIC`], the file version ([`LAST_FILE_VERSION_COMPRESSION`]
//! for the published file), the compression profile's code and the tight
//! encoding's code; then each digested level's group points and the tight
//! final proof ([`compression_file`]). A reader is given the profile it
//! checks and refuses a file of another version, profile or encoding before
//! anything is derived ([`compression_file_parts`]). The range file
//! ([`CLUSTER_COMPRESSION_FILE_VERSION`]) carries a validated leaf map as a
//! second statement input to the range verifier
//! (`cluster_levels::verify_range_compression`); the join's program identity
//! binds the validated map.

use multilinear::whir_chain::FinalPoly;

use super::wlfm::{WlfmLevers, WlfmPrep, WlfmRate};
use crate::tables::types::FEE;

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

/// The last level's first fold under every lever: a round-0 leaf of 16
/// values a polynomial, where every level's first fold of 6 opens 64.
pub const LAST_FIRST_FOLD_MEASURED: u8 = 4;

/// The last level's final polynomial's width under every lever: the BLAKE3
/// base's own (`block_whir::B3_BASE_FINAL_VARS`).
pub const LAST_FINAL_MEASURED: u8 = 9;

/// ★ FORMAT (160-bit build only): compression 3 under `security-160` wraps at
/// [`SEC160_C3_WRAP_POLYS`] polynomials with compression 2's last level
/// ([`ProofCompression::stop`], [`ProofCompression::last`]). At the 160-bit
/// query counts level 3 of a median block is about 13 % over two 2^27
/// polynomials, so the two-polynomial stop proves a fourth level; three
/// polynomials hold it with about a quarter to spare. Off in every other
/// build, where compression 3 is unchanged.
pub const SEC160_WIDE_C3: bool = cfg!(feature = "security-160");

/// The polynomials compression 3's last level may stack under
/// [`SEC160_WIDE_C3`]: one group of at most three 2^27 polynomials.
pub const SEC160_C3_WRAP_POLYS: usize = 3;

/// ★ FORMAT (design B's release builds only, feature `tier-key`): the query grind's bits in every
/// round of compression 3's last level, design W's, on two cards and on one. The query counts
/// follow by the production rule at the same per-chain target
/// ([`multilinear::query_count::num_queries`]), so a round opens fewer positions and the published
/// file is about 17 KB smaller. A constant of the build: no file and no environment word names it.
/// `None` in every other build, whose compression 3 is unchanged, in the experimental build whose
/// last level the host evaluates, and in the 160-bit build ([`W_SUITE`]: design W is not ported
/// to the 160-bit suite, whose compression 3 and 2 keep their own rules, [`SEC160_WIDE_C3`]).
pub(crate) const W_LAST_GRIND: Option<u8> =
    if super::designb_tier::TIER_KEY && !super::designb_tier::TIER_LAST_EVALUATED && W_SUITE {
        Some(27)
    } else {
        None
    };

/// Whether design W's rules (its last level's own query grind [`W_LAST_GRIND`] and the refusals of
/// the format before it) are this build's: every build but the 160-bit suite (`blake2b-320`), which
/// has no design W. `blake2b-256` keeps them, as before.
pub(crate) const W_SUITE: bool = !cfg!(feature = "blake2b-320");

/// ★ FORMAT (design B's 160-bit one-card build under change U: `blake2b-320` with `tier-key`, the last
/// level host-verified on its closing roots): the query grind's bits in every round of compression
/// 3's last level (compression 2's last level otherwise, [`SEC160_WIDE_C3`]). The query counts
/// follow by the production rule at the same per-chain target of 160
/// ([`multilinear::query_count::num_queries`]: 138, 69, 46, 35, 28 against 147, 74, 49, 37, 30), so
/// a round opens fewer positions. A constant of the build, as [`W_LAST_GRIND`] is at 128: no file
/// and no environment word names it. Its files take versions of their own
/// ([`SEC160_GRIND_VERSIONS`]); compression 2 keeps its last level and its version.
pub(crate) const SEC160_LAST_GRIND: Option<u8> = if super::levels::SEC160_WITNESS_MULT
    && super::designb_tier::TIER_KEY
    && !super::designb_tier::TIER_LAST_EVALUATED
{
    Some(27)
} else {
    None
};

/// The one-card compression-3 versions under [`SEC160_LAST_GRIND`]: page order version 2 (53) and
/// layout v3 (54). The same build's compression-3 files before the grind had its compression 2's
/// number, and are refused by name ([`before_w_grind_refusal`]).
pub const SEC160_GRIND_VERSIONS: [u8; 2] = [53, 54];

/// The polynomials [`ProofCompression::FiveWide`]'s last level may stack: one group of at most
/// three 2^27 polynomials at blowup 8.
pub const FIVE_WIDE_WRAP_POLYS: usize = 3;

/// The fixed block proof compression profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ProofCompression {
    /// Two levels, final blowup 4.
    One = 1,
    /// Wrap at blowup 4.
    Two = 2,
    /// Wrap at blowup 8.
    Three = 3,
    /// Wrap at blowup 16.
    Four = 4,
    /// Wrap of at most two polynomials at blowup 8 with the 2^30 argue bin
    /// in every build: the 160-bit build's small-file profile, compression
    /// 3's geometry before [`SEC160_WIDE_C3`] (and still in the 128-bit
    /// build).
    Five = 5,
    /// "c5w3", the 160-bit build only: compression 5's final with a THREE-polynomial wrap in the
    /// default argue bin (2^26), taken by route 2's fixed chain at level 4 where compression 5's
    /// two-polynomial final does not fit there (the chain would need a fifth level;
    /// [`super::levels::fixed_wide_final`]). Never asked for: a chain asked for compression 5
    /// selects it, and the file and the fixed key's entry record it.
    FiveWide = 6,
}

impl ProofCompression {
    /// The formats a prover can be asked for, in their wire order ([`Self::FiveWide`] is selected,
    /// never asked for).
    pub const ALL: [Self; 5] = [Self::One, Self::Two, Self::Three, Self::Four, Self::Five];
    /// The selected final of the 160-bit build ([`Self::FiveWide`]); none elsewhere.
    pub const WIDE: Option<Self> = if SEC160_WIDE_C3 {
        Some(Self::FiveWide)
    } else {
        None
    };
    /// The default when neither the flag nor the environment selects a level.
    pub const DEFAULT: Self = Self::One;

    /// Stable file tag.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The word shared by CLI help, parsing and format diagnostics.
    pub const fn word(self) -> &'static str {
        match self {
            Self::One => "1",
            Self::Two => "2",
            Self::Three => "3",
            Self::Four => "4",
            Self::Five => "5",
            Self::FiveWide => "c5w3",
        }
    }

    /// The compression a chain is asked for to end in this profile: compression 5 for
    /// [`Self::FiveWide`] (selected inside the chain), itself otherwise.
    pub const fn requested(self) -> Self {
        match self {
            Self::FiveWide => Self::Five,
            other => other,
        }
    }

    /// The profile named by an ORDINARY or RANGE file's header: the asked-for formats only.
    /// [`Self::FiveWide`]'s code is refused by name there: it is the fixed route's own, selected
    /// inside a fixed chain and never asked for (review R-160-C5W3 F1).
    pub fn from_compression_code(code: u8) -> Result<Self, String> {
        Self::from_code(code, false)
    }

    /// The profile named by a FIXED-chain file's headers (outer and inner) or a fixed key's
    /// entry: the asked-for formats and, in the 160-bit build, [`Self::FiveWide`].
    pub fn from_fixed_compression_code(code: u8) -> Result<Self, String> {
        Self::from_code(code, true)
    }

    fn from_code(code: u8, fixed: bool) -> Result<Self, String> {
        if let Some(c) = code
            .checked_sub(1)
            .and_then(|index| Self::ALL.get(usize::from(index)))
        {
            return Ok(*c);
        }
        match Self::WIDE.filter(|w| w.code() == code) {
            Some(wide) if fixed => Ok(wide),
            Some(wide) => Err(format!(
                "proof compression level {code} ({}) is the fixed route's own final: an ordinary \
                 or range file never carries it",
                wide.word()
            )),
            None if fixed && Self::WIDE.is_some() => Err(format!(
                "unknown proof compression level {code}; expected 1 through 5, or 6 (c5w3, \
                 selected by the fixed route)"
            )),
            None => Err(format!(
                "unknown proof compression level {code}; expected 1 through 5"
            )),
        }
    }

    /// The recursion stopping rule for this profile.
    ///
    /// ★ Under `security-160`, compression 3 stops at the first level above
    /// level 1 that is one group of at most [`SEC160_C3_WRAP_POLYS`]
    /// polynomials, not two ([`Self::last`] gives it compression 2's last
    /// level, blowup 4). A verifier constant of the build: the prover's chain
    /// and the verifier's derivation both read the stop here.
    pub const fn stop(self) -> super::levels::LevelStop {
        match self {
            Self::One => super::levels::LevelStop::DEFAULT,
            Self::Three if SEC160_WIDE_C3 => super::levels::LevelStop::Wrap {
                polys: SEC160_C3_WRAP_POLYS,
            },
            // Its wrap from level 4 on ([`super::levels::FIXED_WIDE_LEVEL`]).
            Self::FiveWide => super::levels::LevelStop::Wrap {
                polys: FIVE_WIDE_WRAP_POLYS,
            },
            _ => super::levels::LevelStop::Wrap { polys: 2 },
        }
    }

    /// The profile's fixed final-level parameters. Under `security-160`,
    /// compression 3's are compression 2's (blowup 4, the default argue bin):
    /// three stacked polynomials at blowup 8 would not fit a 32 GB card.
    /// Compression 5's are the 128-bit build's compression 3's in every build
    /// (two polynomials at blowup 8, the 2^30 argue bin).
    pub fn last(self) -> LastLevel {
        if SEC160_WIDE_C3 && self == Self::Three {
            return LastLevel {
                grind: SEC160_LAST_GRIND,
                ..Self::Two.last()
            };
        }
        LastLevel {
            rate: match self {
                Self::One | Self::Two => WlfmRate::Four,
                Self::Three | Self::Five | Self::FiveWide => WlfmRate::Eight,
                Self::Four => WlfmRate::Sixteen,
            },
            shrink: Some(2),
            // c5w3 argues in the default bin: three x8 codewords and every table's GKR tree in
            // one 2^30 bin do not fit a 32 GB card (one 3.1 GB tree went to the host, +1.6 to
            // +7.3 s; lane 118, Box C).
            argue_bin: matches!(self, Self::Three | Self::Four | Self::Five).then_some(30),
            grind: match self {
                Self::Three => W_LAST_GRIND,
                _ => None,
            },
            ..LastLevel::ON
        }
    }

    /// The profile description for command help.
    pub const fn help(self) -> &'static str {
        match self {
            Self::One => {
                "Two levels. File size grows with the block, about 429 KB on the median block and 715 KB on the large block. Added time is 0 s on both (reference)."
            }
            Self::Two => {
                "Near-constant size, wrap at blowup 4. About 328 KB median and 374 KB large. Adds 0.21 s median and 0.24 s large."
            }
            Self::Three if SEC160_WIDE_C3 => {
                "Near-constant size, wrap of up to three polynomials at blowup 4 (the 160-bit build)."
            }
            Self::Three => {
                "Near-constant size, wrap at blowup 8. About 288 KB median and 317 KB large. Adds 0.33 s median and 0.40 s large."
            }
            Self::Four => {
                "Near-constant size, wrap at blowup 16. About 266 KB median and 294 KB large. Adds 0.46 s median and 0.53 s large."
            }
            Self::Five => {
                "Near-constant size, wrap of up to two polynomials at blowup 8 (compression 3 of the 128-bit build; the 160-bit build's smallest file)."
            }
            Self::FiveWide => {
                "Selected, never asked for: compression 5 with a three-polynomial wrap in the default argue bin, route 2's fixed chain's final where compression 5 would need a fifth level (the 160-bit build)."
            }
        }
    }
}

impl std::str::FromStr for ProofCompression {
    type Err = String;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|mode| mode.word() == word)
            .ok_or_else(|| match Self::WIDE {
                // c5w3 is never asked for: the fixed route selects it, and a fixed key names it.
                Some(wide) if wide.word() == word => format!(
                    "proof compression {word:?} is selected by the fixed route, never asked for: \
                     ask for 5 (a fixed chain takes c5w3 where it needs it), and verify a fixed file \
                     without --compression (its key names its profile)"
                ),
                _ => format!("unknown proof compression level {word:?}; expected 1 through 5"),
            })
    }
}

impl std::fmt::Display for ProofCompression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.word())
    }
}

/// Env selection for the proving command.
pub const COMPRESSION_ENV: &str = "LAMBDA_VM_COMPRESSION";

/// Stream wrap execution as its child's proof opens.
pub fn wrap_stream_setting() -> Result<bool, String> {
    const WORD: &str = "LAMBDA_VM_WRAP_STREAM";
    match env_word(WORD)?.as_deref() {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        _ => Err(format!("{WORD} must be 0 or 1")),
    }
}

/// Use the explicit choice, otherwise parse the process's setting.
pub fn compression_setting(
    explicit: Option<ProofCompression>,
) -> Result<Option<ProofCompression>, String> {
    match explicit {
        Some(level) => Ok(Some(level)),
        None => env_word(COMPRESSION_ENV)?
            .map(|word| word.trim().parse())
            .transpose()
            .map_err(|error| format!("{COMPRESSION_ENV}: {error}")),
    }
}

/// The last level's format beyond every level's: a verifier constant, named
/// by both sides. [`LastLevel::pinned`] is a family's.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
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
    /// The final proof's batched-argue bin override.
    pub argue_bin: Option<u8>,
    /// The query grind's bits in every round when not the format's ([`W_LAST_GRIND`]).
    pub grind: Option<u8>,
}

/// The derived text, with the query grind named only where it is set: a tier file's chain rule
/// holds this text ([`super::designb_tier::TierFile::rule`]), and the rule of a profile with the
/// format's grind is the one it had before the field.
impl std::fmt::Debug for LastLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            evaluated,
            first_fold,
            final_poly,
            rate,
            shrink,
            argue_bin,
            grind,
        } = self;
        let mut d = f.debug_struct("LastLevel");
        d.field("evaluated", evaluated)
            .field("first_fold", first_fold)
            .field("final_poly", final_poly)
            .field("rate", rate)
            .field("shrink", shrink)
            .field("argue_bin", argue_bin);
        if grind.is_some() {
            d.field("grind", grind);
        }
        d.finish()
    }
}

impl LastLevel {
    /// Every lever off, the same settings as the intermediate levels.
    pub const OFF: Self = Self {
        evaluated: false,
        first_fold: None,
        final_poly: FinalPoly::Off,
        rate: WlfmRate::Two,
        shrink: None,
        argue_bin: None,
        grind: None,
    };

    /// The BLAKE3 levels' pinned format, with the ordinary rate and shrink.
    pub const ON: Self = Self {
        evaluated: true,
        first_fold: Some(LAST_FIRST_FOLD_MEASURED),
        final_poly: FinalPoly::Vars(LAST_FINAL_MEASURED),
        ..Self::OFF
    };

    /// The default format of the BLAKE3 last-level prover and verifier.
    pub const fn pinned() -> Self {
        Self::ON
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
        if self.grind.is_some() && self.grind != W_LAST_GRIND && self.grind != SEC160_LAST_GRIND {
            return false;
        }
        let legacy = Self {
            argue_bin: None,
            grind: None,
            ..*self
        };
        let measured = self.rate != Self::ON.rate || self.shrink != Self::ON.shrink;
        (on == 3 && self.rate == WlfmRate::Sixteen && self.shrink == Some(2))
            || (if measured { on == 3 } else { on != 2 }) && legacy.code().is_some()
    }

    /// The levers the last level proves under: every level's
    /// ([`super::levels::level_levers`]) with this format's own on top.
    pub fn levers(&self) -> WlfmLevers {
        let every = super::levels::level_levers();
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
            argue_bin: self.argue_bin,
            grind: self.grind.or(every.grind),
            ..every
        }
    }

    /// Bits 0–2 encode the columns, first fold and final polynomial.
    /// Bit 3 encodes blowup 8, bit 4 shrink 2 and bit 5 blowup 4.
    /// Returns no code for settings the file cannot represent.
    pub fn code(&self) -> Option<u8> {
        if self.argue_bin.is_some() || self.grind.is_some() {
            return None;
        }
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
            argue_bin: None,
            grind: None,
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
        if let Some(bits) = self.grind {
            write!(f, ", query grind {bits} bits")?;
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
    pub fn resolve(self) -> LastLevel {
        let pinned = LastLevel::pinned();
        LastLevel {
            evaluated: self.evaluated.unwrap_or(pinned.evaluated),
            first_fold: self.first_fold.unwrap_or(pinned.first_fold),
            final_poly: self.final_poly.unwrap_or(pinned.final_poly),
            rate: self.rate.unwrap_or(pinned.rate),
            shrink: self.shrink.unwrap_or(pinned.shrink),
            ..pinned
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

/// The format knobs the environment sets, parsed now. Tests only: a
/// production build reads no last-level word (`env_words::TEST_BUILD_ONLY`).
#[cfg(test)]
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
#[cfg(test)]
pub fn last_level() -> Result<LastLevel, String> {
    #[cfg(test)]
    if let Some(last) = test_last::get() {
        return Ok(last);
    }
    static KNOBS: std::sync::OnceLock<Result<LastLevelKnobs, String>> = std::sync::OnceLock::new();
    KNOBS
        .get_or_init(last_level_knobs_from_env)
        .clone()
        .map(|knobs| knobs.resolve())
}

/// The first bytes of a last-level file.
pub const LAST_FILE_MAGIC: [u8; 4] = *b"LVLF";

/// The retired last-level file of the unbound chain: the header, then the
/// last proof's whole body (level 1 bound by its prepared roots). No reader
/// reads it.
pub const LAST_FILE_VERSION: u8 = 1;

/// The retired last-level file of level 1 bound by evaluation:
/// [`LAST_FILE_VERSION`]'s header, then level 1's points, then the proof's
/// whole body (the published file, [`LAST_FILE_VERSION_COMPRESSION`],
/// replaced it). No reader reads it; it is named so no new file takes its
/// number.
pub const LAST_FILE_VERSION_POINTS: u8 = 4;

/// Inner compression-profile file: an ordered group-point list for every
/// digested level, followed by a deduplicated final proof. Version 14 since
/// level 1's page order version 2 (change L3: every group of the plan one
/// unit, [`super::designb_host::L1_ORDER_VERSION`]) changed level 1's committed
/// (paged) layout (the format cutover from [`LAST_FILE_VERSION_COMPRESSION_ORDER_V1`]);
/// 15 in a build with the canonical tier rule (`canon-tiers`): the tier rule
/// is a rule of the version, so each build refuses the other's file by name
/// ([`earlier_format_refusal`]).
pub const LAST_FILE_VERSION_COMPRESSION: u8 = if super::levels::SEC160_WITNESS_MULT {
    LAST_FILE_VERSIONS_SEC160[SEC160_AT]
} else if super::designb_tier::TIER_LAST_EVALUATED {
    LAST_FILE_VERSIONS_TIER_EVAL[DESIGNB_V3 as usize]
} else if super::designb_tier::TIER_KEY {
    if DESIGNB_V3 {
        LAST_FILE_VERSION_DESIGNB_V3
    } else {
        LAST_FILE_VERSION_TIER_KEY
    }
} else if super::wlfm::canon_tiers::CANON_TIERS {
    15
} else {
    14
};

/// [`LAST_FILE_VERSION_COMPRESSION`] in design B's 160-bit build ([`super::levels::SEC160_WITNESS_MULT`]:
/// `blake2b-320` with `canon-tiers`): every level of the bound chain takes its send counts as witness,
/// `B2L_HEAD`'s included, and leaves them out of the columns digest. The range file is
/// `CLUSTER_FILE_VERSIONS | 48` (0xb0). The same build's files before (15, 0x89) are refused by name
/// ([`SEC160_BEFORE_WM`]).
pub const LAST_FILE_VERSION_SEC160_WM: u8 = 48;

/// Design B's 160-bit one-card versions: without change U (48), with change U (feature `tier-key`:
/// levels 2 on closing levels from the release's tier file) in page order version 2 (49) and in
/// layout v3 (50, feature `designb-v3`), and the same two with the last level evaluated on the
/// host (51, 52, feature `tier-eval`); each build refuses the others' by name
/// ([`earlier_format_refusal`]). Range files: 0xb0 to 0xb4 (two cards are not ported under
/// change U).
pub const LAST_FILE_VERSIONS_SEC160: [u8; 5] = [LAST_FILE_VERSION_SEC160_WM, 49, 50, 51, 52];

/// This build's place in [`LAST_FILE_VERSIONS_SEC160`].
const SEC160_AT: usize = if super::designb_tier::TIER_KEY {
    1 + DESIGNB_V3 as usize + 2 * super::designb_tier::TIER_LAST_EVALUATED as usize
} else {
    0
};

/// What each of [`LAST_FILE_VERSIONS_SEC160`] holds, for a refusal.
const SEC160_FORMATS: [&str; 5] = [
    "without design B change U",
    "under design B change U, level 1 in page order version 2",
    "under design B change U, level 1 in layout v3",
    "under design B change U, last level evaluated, level 1 in page order version 2",
    "under design B change U, last level evaluated, level 1 in layout v3",
];

/// The versions design B's 160-bit build wrote while its send counts were program text: one card (15)
/// and the range file (0x89). Refused by name in that build alone ([`earlier_format_refusal`]); the
/// 128-bit canon-tiers build still writes these numbers.
pub const SEC160_BEFORE_WM: [u8; 2] = [15, CLUSTER_FILE_VERSIONS | 9];

/// [`LAST_FILE_VERSION_COMPRESSION`] under design B change U (feature `tier-key`,
/// [`super::designb_tier`]): level 1's identity a published word, levels 2 on closing levels from
/// the release's tier file, one point set. A build with and a build without the change refuse
/// each other's file by name ([`earlier_format_refusal`]). 32 since the last proof carries its
/// trees' canonical Merkle frontiers ([`FRONTIER_WIRE_CODE`]; 27 was the recut last level's with a
/// path an opening, [`LAST_FILE_VERSIONS_BEFORE_FRONTIER`], 21 change U in page order version 2
/// before the recut, 20 in page order version 1).
pub const LAST_FILE_VERSION_TIER_KEY: u8 = 32;

/// Whether this build pages level 1 in layout v3 (feature `designb-v3`,
/// [`super::designb_host::L1_ORDER_VERSION`] 3).
const DESIGNB_V3: bool = cfg!(feature = "designb-v3");

/// [`LAST_FILE_VERSION_TIER_KEY`] under design B layout v3 (feature `designb-v3`): level 1 in
/// page order version 3 (its items: a group's piece calls by template, a K / C group's release
/// macro's closed items, [`super::designb_host::sched2::kcclose`]). A build with and a build
/// without layout v3 refuse each other's file by name ([`earlier_format_refusal`]). 44 since the
/// straight ladder's steps and the chain's rounds are piece calls, which moves their rows' pages
/// ([`LAST_FILE_VERSIONS_BEFORE_STEP_PIECES`]: 33; 28: the recut last level with paths; 23: before
/// the recut; 22: every K / C leaf glue, before the K / C groups' closed items changed the page
/// order).
pub const LAST_FILE_VERSION_DESIGNB_V3: u8 = 44;

/// The retired versions of layout v3's files whose straight ladder steps and chain rounds were paged
/// as glue, outside any piece call: one card (33) and the range file (0xa1), design W's one-card
/// file (41) and range file (0xa9). The same program, other pages. (Design W's 0xa3 is older still:
/// [`CLUSTER_W_VERSIONS_BEFORE_GRIND`].) No reader reads them; they are refused at the header by name
/// ([`earlier_format_refusal`]) and named so no new file takes their numbers.
pub const LAST_FILE_VERSIONS_BEFORE_STEP_PIECES: [u8; 4] = [
    33,
    CLUSTER_FILE_VERSIONS | 33,
    41,
    CLUSTER_FILE_VERSIONS | 41,
];

/// The retired versions of change U's files whose last proof carries a path at each opening: one
/// card in page order version 2 (27) and layout v3 (28), the range files (0x9b, 0x9e) and design
/// W's (0x9d, 0x9f). The same statement and the same chain, each tree's nodes sent otherwise. No
/// reader reads them; they are refused at the header by name ([`earlier_format_refusal`]) and
/// named so no new file takes their numbers.
pub const LAST_FILE_VERSIONS_BEFORE_FRONTIER: [u8; 6] = [
    27,
    28,
    CLUSTER_FILE_VERSIONS | 27,
    CLUSTER_FILE_VERSIONS | 29,
    CLUSTER_FILE_VERSIONS | 30,
    CLUSTER_FILE_VERSIONS | 31,
];

/// The retired versions of change U's files before the last level's recut
/// ([`super::designb_tier::last_recut`]): one card in page order version 2 (21) and layout v3 (23),
/// the range files (0x95, 0x99) and design W's (0x98, 0x9a). The same layouts, the last level's lean tables cut
/// as every level's. No reader reads them; they are refused at the header by name
/// ([`earlier_format_refusal`]) and named so no new file takes their numbers.
pub const LAST_FILE_VERSIONS_BEFORE_RECUT: [u8; 6] = [
    21,
    23,
    CLUSTER_FILE_VERSIONS | 21,
    CLUSTER_FILE_VERSIONS | 24,
    CLUSTER_FILE_VERSIONS | 25,
    CLUSTER_FILE_VERSIONS | 26,
];

/// Design W's one-card file (compression 3 under change U) in page order version 2 (40) and in
/// layout v3 (45; 41 before the step and round pieces): its last level grinds [`W_LAST_GRIND`] bits
/// before each round's positions. It had compression 4's numbers (32, 33) before, and is refused
/// under them by name ([`before_w_grind_refusal`]).
const LAST_FILE_VERSION_W_ORDERS: [u8; 2] = [40, 45];

/// The version of this build's one-card file under `compression`: [`LAST_FILE_VERSION_COMPRESSION`],
/// or design W's own where its last level has its own query grind. A version names one format.
pub const fn block_file_version(compression: ProofCompression) -> u8 {
    match compression {
        ProofCompression::Three if W_LAST_GRIND.is_some() => {
            LAST_FILE_VERSION_W_ORDERS[DESIGNB_V3 as usize]
        }
        ProofCompression::Three if SEC160_LAST_GRIND.is_some() => {
            SEC160_GRIND_VERSIONS[DESIGNB_V3 as usize]
        }
        _ => LAST_FILE_VERSION_COMPRESSION,
    }
}

/// [`block_file_version`] of the profile a published header's compression byte `code` names; the
/// other profiles' where it names none (the reader then refuses the byte).
pub(crate) fn block_file_version_of_code(code: Option<u8>) -> u8 {
    code.and_then(|c| ProofCompression::from_compression_code(c).ok())
        .map_or(LAST_FILE_VERSION_COMPRESSION, block_file_version)
}

/// The retired versions of design W's two-card files (0xa2 in page order version 2, 0xa3 in layout
/// v3) whose last level grinds 18 bits before each round's positions. No reader reads them; they
/// are refused by name ([`before_w_grind_refusal`]) and named so no new file takes their numbers.
pub const CLUSTER_W_VERSIONS_BEFORE_GRIND: [u8; 2] =
    [CLUSTER_FILE_VERSIONS | 34, CLUSTER_FILE_VERSIONS | 35];

/// The numbers design W's one-card files had before that grind, compression 4's of their day: page
/// order version 2 (32) and layout v3 (33). Written out: compression 4's own number has moved since
/// ([`LAST_FILE_VERSION_DESIGNB_V3`]).
const ONE_CARD_W_VERSIONS_BEFORE_GRIND: [u8; 2] = [32, 33];

/// The refusal of a design W file made before its last level's own query grind ([`W_LAST_GRIND`]):
/// a two-card file by its version, a one-card file by its version and its header's compression
/// byte, since it had compression 4's numbers.
pub(crate) fn before_w_grind_refusal(version: u8, code: u8) -> Option<String> {
    if SEC160_LAST_GRIND.is_some()
        && code == ProofCompression::Three.code()
        && version == LAST_FILE_VERSION_COMPRESSION
    {
        return Some(format!(
            "block proof version {version:#x}: a 160-bit compression-3 file whose last level grinds \
             18 bits before each round's positions (before its own query grind of {} bits); verify \
             it with the release that made it",
            SEC160_LAST_GRIND.unwrap_or(0)
        ));
    }
    if !W_SUITE {
        return None;
    }
    let one_card = W_LAST_GRIND.is_some()
        && code == ProofCompression::Three.code()
        && ONE_CARD_W_VERSIONS_BEFORE_GRIND.contains(&version);
    (one_card || CLUSTER_W_VERSIONS_BEFORE_GRIND.contains(&version)).then(|| {
        format!(
            "block proof version {version:#x}: a design W file (compression 3) whose last proof \
             grinds 18 bits before each round's positions (before its last level's own query \
             grind); verify it with the release that made it"
        )
    })
}

/// What a refusal calls design W's last level as it was before its own query grind.
pub(crate) const W_BEFORE_GRIND: &str = "design W's last level before its own query grind (18 bits, which is compression 5 in this build)";

/// Whether `last` is compression 3's last level without its query grind ([`W_LAST_GRIND`]): design
/// W's old format. Compression 5 has the same stop and last level, so the old tier files state its
/// rule. No tier chain of this build ends in it ([`refuse_w_before_grind`]).
pub(crate) fn is_w_before_grind(last: LastLevel) -> bool {
    W_LAST_GRIND.is_some()
        && last
            == LastLevel {
                grind: None,
                ..ProofCompression::Three.last()
            }
}

/// Refuses a tier chain that ends in design W's old last level, whatever tier files and key state
/// it, so a version of design W's files names one last level ([`block_file_version`]).
pub(crate) fn refuse_w_before_grind(last: LastLevel) -> Result<(), String> {
    if is_w_before_grind(last) {
        return Err(format!(
            "a tier chain ending in {W_BEFORE_GRIND}: verify the file with the release that made \
             it: refused"
        ));
    }
    Ok(())
}

/// Refuses two cards at compression 3 where the range tier file does not state design W's rule
/// (`w`): the last level with its own query grind ([`W_LAST_GRIND`]) is design W's, under design W's
/// numbers, and change U's range file keeps one last level a compression under its own.
pub(crate) fn refuse_w_last_without_w(last: LastLevel, w: bool) -> Result<(), String> {
    if W_LAST_GRIND.is_some() && last == ProofCompression::Three.last() && !w {
        return Err(
            "two cards at compression 3 are design W's in this build, and the range tier file does \
             not state design W's rule: refused"
                .into(),
        );
    }
    Ok(())
}

/// The releases' versions of change U and design W: one card, the range files and design W's, each in
/// page order version 2 and layout v3.
const RELEASE_FILE_VERSIONS: [u8; 8] = [
    LAST_FILE_VERSION_TIER_KEY,
    LAST_FILE_VERSION_DESIGNB_V3,
    LAST_FILE_VERSION_W_ORDERS[0],
    LAST_FILE_VERSION_W_ORDERS[1],
    CLUSTER_FILE_VERSIONS | LAST_FILE_VERSION_TIER_KEY,
    CLUSTER_FILE_VERSIONS | CLUSTER_DESIGNB_V3,
    CLUSTER_W_ORDERS[0],
    CLUSTER_W_ORDERS[1],
];

/// The versions of the experimental build whose last level the host evaluates (feature `tier-eval`),
/// in page order version 2 and layout v3: one card (36, 46) and, with the cluster bit, the range
/// files (0xa4, 0xae); then design W's (0xa6, 0xaf). Its last proof carries paths, so it never
/// shares a number with a release build's files, which close with frontiers: a version has one
/// form ([`check_block_form`]).
pub const LAST_FILE_VERSIONS_TIER_EVAL: [u8; 4] = [36, 46, 38, 47];

/// The experimental build's layout v3 numbers before the step and round pieces
/// ([`LAST_FILE_VERSIONS_BEFORE_STEP_PIECES`]): 37 and 39, with and without the cluster bit. Refused
/// by name by every build.
const LAST_FILE_VERSIONS_TIER_EVAL_BEFORE_STEP_PIECES: [u8; 2] = [37, 39];

/// Layout v3's one-card file with every K / C leaf glue (before the closed items): refused by name
/// by every tier-key build.
const LAST_FILE_VERSION_DESIGNB_V3_KC_GLUE: u8 = 22;

/// The one-card file of the tier-key build on the other side of layout v3.
const LAST_FILE_VERSION_OTHER_ORDER: u8 = if DESIGNB_V3 {
    LAST_FILE_VERSION_TIER_KEY
} else {
    LAST_FILE_VERSION_DESIGNB_V3
};

/// The canonical-tier version a change-U build refuses, and the change-U version a canonical-tier
/// build refuses, by name.
const LAST_FILE_VERSION_OTHER_U: u8 = if super::designb_tier::TIER_KEY {
    15
} else {
    LAST_FILE_VERSION_TIER_KEY
};

/// [`LAST_FILE_VERSION_COMPRESSION`] of the build with the other tier rule.
const LAST_FILE_VERSION_COMPRESSION_OTHER_TIERS: u8 = if super::wlfm::canon_tiers::CANON_TIERS {
    14
} else {
    15
};

/// The retired versions of [`LAST_FILE_VERSION_COMPRESSION`] (10 without the
/// canonical tier rule, 11 with it, 20 under change U): the same layouts,
/// level 1 paged in page order version 1 (one layout over every leaf's affine
/// runs). No reader reads them; they are refused at the header by name
/// ([`earlier_format_refusal`]) and named so no new file takes their numbers.
pub const LAST_FILE_VERSION_COMPRESSION_ORDER_V1: [u8; 3] = [10, 11, 20];

/// The retired version of [`LAST_FILE_VERSION_COMPRESSION`]: the same layout,
/// level 1 paged before the Pack-lane relocation rule (design B's level-1
/// emitters: uniform constants, the stacked weight's prefix tree, one-output
/// selects, witness send counts). No reader reads it; it is refused at the
/// header by name ([`earlier_format_refusal`]) and named so no new file takes
/// its number.
pub const LAST_FILE_VERSION_COMPRESSION_PACK_SHARED: u8 = 9;

/// The retired version of [`LAST_FILE_VERSION_COMPRESSION`]: the same layout,
/// its levels' programs before design B's level-1 emitters (route 2's slot
/// groups). No reader reads it; it is refused at the header as an earlier
/// format ([`earlier_format_refusal`]) and named so no new file takes its
/// number.
pub const LAST_FILE_VERSION_COMPRESSION_SLOT_GROUPS: u8 = 7;

/// The retired version of [`LAST_FILE_VERSION_COMPRESSION`]: the same layout,
/// its levels' programs before route 2's slot groups (main's ladder and
/// group labels). No reader reads it; it is refused at the header as an
/// earlier format ([`earlier_format_refusal`]) and named so no new file takes
/// its number.
pub const LAST_FILE_VERSION_COMPRESSION_EARLIER: u8 = 5;

/// Closing chain piece 4: route 2's FIXED chain's file, inner and outer version byte: the
/// compression header, ZERO group-point sets (its levels are closing levels: no level-1 points),
/// then the tight last proof. Today's reader refuses it by version, and the fixed reader refuses
/// today's file by version ([`fixed_file_body`], [`super::levels_file::BlockLevelsFile::from_fixed_published`]).
pub const FIXED_FILE_VERSION: u8 = 6;

/// The fixed outer envelope for a pair. The inner version remains 6.
pub const FIXED_PAIR_FILE_VERSION: u8 = 8;

/// The fixed terminal with a joint prefix opening.
pub(crate) const FIXED_COMMITTED_FILE_VERSION: u8 = if cfg!(feature = "blake2b-320") {
    12
} else {
    16
};

/// The pair envelope for version 12.
pub(crate) const FIXED_COMMITTED_PAIR_FILE_VERSION: u8 = if cfg!(feature = "blake2b-320") {
    13
} else {
    17
};

pub(crate) const fn fixed_outer_version(committed: bool, pair: bool) -> u8 {
    match (committed, pair) {
        (false, false) => FIXED_FILE_VERSION,
        (false, true) => FIXED_PAIR_FILE_VERSION,
        (true, false) => FIXED_COMMITTED_FILE_VERSION,
        (true, true) => FIXED_COMMITTED_PAIR_FILE_VERSION,
    }
}

pub(crate) const fn is_fixed_pair_version(version: u8) -> bool {
    version == FIXED_PAIR_FILE_VERSION
        || (super::route2_fixed::INTEGRATED_FIXED_SUITE
            && version == FIXED_COMMITTED_PAIR_FILE_VERSION)
}

pub(crate) const fn is_fixed_inner_version(version: u8) -> bool {
    version == FIXED_FILE_VERSION
        || (super::route2_fixed::INTEGRATED_FIXED_SUITE && version == FIXED_COMMITTED_FILE_VERSION)
}

/// Only fixed outer headers may name the c5w3 compression code.
pub(crate) const fn is_fixed_file_version(version: u8) -> bool {
    is_fixed_inner_version(version) || is_fixed_pair_version(version)
}

/// A retired version of [`LAST_FILE_VERSION_POINTS`]: the same layout, its
/// levels' challenge sampler testing a candidate's range on 32-bit
/// decompositions (the programs before the nonzero test). No reader reads
/// it; it is named so no new file takes its number.
pub const LAST_FILE_VERSION_POINTS_DECOMPOSED_RANGE: u8 = 3;

/// The first retired version of [`LAST_FILE_VERSION_POINTS`]: the same
/// layout, its level 1's lean tables cut greedily (before their tail rule).
/// No reader reads it; it is named so no new file takes its number.
pub const LAST_FILE_VERSION_POINTS_GREEDY: u8 = 2;

/// The most points a points file may carry (one a level-1 table with
/// instruction columns): a reader refuses more before it allocates them.
pub const MAX_FILE_POINTS: usize = 1 << 12;

/// The most coordinates a point may have (a table's height in variables).
pub const MAX_POINT_COORDINATES: usize = 64;

/// The Goldilocks modulus: a coordinate's canonical value is below it.
#[cfg(test)]
const GOLDILOCKS: u64 = 0xFFFF_FFFF_0000_0001;

/// The range files take versions of their own, from [`CLUSTER_FILE_VERSIONS`]
/// up (the high bit set), so the default files' versions, which move one at
/// a time from 1, never meet them. Each range version names its levels'
/// programs as the default points version does: a change that moves them
/// takes the next range version.
pub const CLUSTER_FILE_VERSIONS: u8 = 0x80;

/// The retired uncompressed range file of one leaf (its proof bound by its
/// prepared roots). No reader reads it; it is named so no new file takes its
/// number.
pub const CLUSTER_LAST_FILE_VERSION: u8 = CLUSTER_FILE_VERSIONS | 1;

/// The retired uncompressed range file of several leaves (the leaf map with
/// its checksum, each leaf's points, the join's whole proof). No reader reads
/// it; it is named so no new file takes its number.
pub const CLUSTER_POINTS_FILE_VERSION: u8 = CLUSTER_FILE_VERSIONS | 2;

/// The range file: the header, the canonical leaf map, each leaf's group
/// points (then each digested level's), and the tight host-verified final
/// proof. Each base group's commit-time point is drawn under its label by
/// owner (`multilinear_block::group_label`: its leaf in the map and its index
/// among that leaf's groups), which every leaf derives from the map.
/// 0x88 since level 1's page order version 2 changed level 1's committed
/// layout (the format cutover from [`CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1`]);
/// 0x89 in a build with the canonical tier rule, as [`LAST_FILE_VERSION_COMPRESSION`].
pub const CLUSTER_COMPRESSION_FILE_VERSION: u8 = CLUSTER_FILE_VERSIONS
    | if super::levels::SEC160_WITNESS_MULT {
        LAST_FILE_VERSIONS_SEC160[SEC160_AT]
    } else if super::designb_tier::TIER_LAST_EVALUATED {
        LAST_FILE_VERSIONS_TIER_EVAL[DESIGNB_V3 as usize]
    } else if DESIGNB_V3 {
        CLUSTER_DESIGNB_V3
    } else if super::designb_tier::TIER_KEY {
        LAST_FILE_VERSION_TIER_KEY
    } else if super::wlfm::canon_tiers::CANON_TIERS {
        9
    } else {
        8
    };

/// [`CLUSTER_COMPRESSION_FILE_VERSION`] under design B layout v3 (0xac; 0xa1 before the step and
/// round pieces, 0x9e before the Merkle frontiers, 0x99 before the last level's recut): every range
/// leaf in page order version 3, as [`LAST_FILE_VERSION_DESIGNB_V3`]'s level 1. Builds with and
/// without layout v3 refuse each other's file by name ([`earlier_format_refusal`]).
const CLUSTER_DESIGNB_V3: u8 = 44;

/// [`CLUSTER_COMPRESSION_FILE_VERSION_W`] in page order version 2 (0xa8) and in version 3 (0xad;
/// 0xa9 before the step and round pieces); 0xa2 and 0xa3 before the last level's own query grind,
/// 0x9d and 0x9f before the Merkle frontiers, 0x98 and 0x9a before the last level's recut.
const CLUSTER_W_ORDERS: [u8; 2] = [
    CLUSTER_FILE_VERSIONS | LAST_FILE_VERSION_W_ORDERS[0],
    CLUSTER_FILE_VERSIONS | LAST_FILE_VERSION_W_ORDERS[1],
];

/// The two-card files of the tier-key build on the other side of layout v3: change U's, design W's.
const CLUSTER_FILE_VERSIONS_OTHER_ORDER: [u8; 2] = if DESIGNB_V3 {
    [
        CLUSTER_FILE_VERSIONS | LAST_FILE_VERSION_TIER_KEY,
        CLUSTER_W_ORDERS[0],
    ]
} else {
    [
        CLUSTER_FILE_VERSIONS | CLUSTER_DESIGNB_V3,
        CLUSTER_W_ORDERS[1],
    ]
};

/// [`CLUSTER_COMPRESSION_FILE_VERSION`] of the build on the other side of design B change U.
const CLUSTER_COMPRESSION_FILE_VERSION_OTHER_U: u8 = CLUSTER_FILE_VERSIONS
    | if super::designb_tier::TIER_KEY {
        9
    } else {
        LAST_FILE_VERSION_TIER_KEY
    };

/// [`CLUSTER_COMPRESSION_FILE_VERSION`] of the build with the other tier rule.
const CLUSTER_COMPRESSION_FILE_VERSION_OTHER_TIERS: u8 = CLUSTER_FILE_VERSIONS
    | if super::wlfm::canon_tiers::CANON_TIERS {
        8
    } else {
        9
    };

/// The retired versions of [`CLUSTER_COMPRESSION_FILE_VERSION`] (0x86, 0x87,
/// 0x94 under change U): the same layouts, level 1 paged in page order v1. No
/// reader reads them; they are refused at the header by name
/// ([`earlier_format_refusal`]) and named so no new file takes their numbers.
pub const CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1: [u8; 3] = [
    CLUSTER_FILE_VERSIONS | 6,
    CLUSTER_FILE_VERSIONS | 7,
    CLUSTER_FILE_VERSIONS | 20,
];

/// The retired version of [`CLUSTER_COMPRESSION_FILE_VERSION`] (0x85): the
/// same layout, level 1 paged before the Pack-lane relocation rule. No reader
/// reads it; it is refused at the header by name ([`earlier_format_refusal`])
/// and named so no new file takes its number.
pub const CLUSTER_COMPRESSION_FILE_VERSION_PACK_SHARED: u8 = CLUSTER_FILE_VERSIONS | 5;

/// The retired version of [`CLUSTER_COMPRESSION_FILE_VERSION`]: the same
/// layout, its levels' programs before design B's level-1 emitters (route 2's
/// slot groups). No reader reads it; it is refused at the header as an
/// earlier format ([`earlier_format_refusal`]) and named so no new file takes
/// its number.
pub const CLUSTER_COMPRESSION_FILE_VERSION_SLOT_GROUPS: u8 = CLUSTER_FILE_VERSIONS | 4;

/// The retired version of [`CLUSTER_COMPRESSION_FILE_VERSION`]: the same
/// layout, its levels' programs before route 2's slot groups. No reader reads
/// it; it is refused at the header as an earlier format
/// ([`earlier_format_refusal`]) and named so no new file takes its number.
pub const CLUSTER_COMPRESSION_FILE_VERSION_EARLIER: u8 = CLUSTER_FILE_VERSIONS | 3;

/// The retired design W PoC range file (0x97): the W join's words before the catalog root word,
/// the range key before every wrap's round form, and earlier word layouts under the same number.
/// No reader reads it; it is refused at the header by name ([`earlier_format_refusal`]) and named
/// so no new file takes its number.
pub const CLUSTER_COMPRESSION_FILE_VERSION_W_POC: u8 = CLUSTER_FILE_VERSIONS | 23;

/// The design W range file (two cards, each range leaf wrapped on its own card, the join of the
/// wraps by catalog legs): the range file's layout, each leaf's points only, the join's words
/// ending in each wrap's identity and the W list's catalog root. A verifier takes it when, and
/// only when, the range tier file its key pins states the W rule.
pub const CLUSTER_COMPRESSION_FILE_VERSION_W: u8 = if super::designb_tier::TIER_LAST_EVALUATED {
    CLUSTER_FILE_VERSIONS | LAST_FILE_VERSIONS_TIER_EVAL[2 + DESIGNB_V3 as usize]
} else {
    CLUSTER_W_ORDERS[DESIGNB_V3 as usize]
};

/// The refusal of a file whose version is one of the formats before the
/// current one (the cutovers at [`LAST_FILE_VERSION_COMPRESSION`] and
/// [`CLUSTER_COMPRESSION_FILE_VERSION`]): its layout parses, its proof does
/// not verify under today's programs, so it is refused by its version alone.
/// Census harnesses only (test builds): under `ZF_READ_EARLIER=1` a reader expecting `expected`
/// also takes the slot-groups file version just before it (the same layout), so a census can
/// rebuild today's levels from an earlier file's statement. Never in a release build.
pub(crate) fn earlier_read_ok(found: u8, expected: u8) -> bool {
    #[cfg(test)]
    if std::env::var("ZF_READ_EARLIER").is_ok_and(|v| v == "1") {
        return (found, expected)
            == (
                LAST_FILE_VERSION_COMPRESSION_SLOT_GROUPS,
                LAST_FILE_VERSION_COMPRESSION,
            )
            || (found, expected)
                == (
                    CLUSTER_COMPRESSION_FILE_VERSION_SLOT_GROUPS,
                    CLUSTER_COMPRESSION_FILE_VERSION,
                )
            // A statement read from a file of the format before the Pack-lane rule (the ROM
            // tools' job files): the statement's bytes did not change.
            || (found, expected)
                == (
                    LAST_FILE_VERSION_COMPRESSION_PACK_SHARED,
                    LAST_FILE_VERSION_COMPRESSION,
                )
            || (found, expected)
                == (
                    CLUSTER_COMPRESSION_FILE_VERSION_PACK_SHARED,
                    CLUSTER_COMPRESSION_FILE_VERSION,
                )
            // A statement read from a file of page order version 1: the statement's bytes did
            // not change.
            || (LAST_FILE_VERSION_COMPRESSION_ORDER_V1.contains(&found)
                && expected == LAST_FILE_VERSION_COMPRESSION)
            || (CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1.contains(&found)
                && expected == CLUSTER_COMPRESSION_FILE_VERSION);
    }
    let _ = (found, expected);
    false
}

pub(crate) fn earlier_format_refusal(version: u8) -> Option<String> {
    if super::levels::SEC160_WITNESS_MULT && SEC160_BEFORE_WM.contains(&version) {
        return Some(format!(
            "block proof version {version:#x}: a 160-bit design B file whose send counts are \
             program text (before witness multiplicities at 160 bits); verify it with the release \
             that made it"
        ));
    }
    if super::levels::SEC160_WITNESS_MULT
        && SEC160_LAST_GRIND.is_none()
        && SEC160_GRIND_VERSIONS.contains(&version)
    {
        return Some(format!(
            "block proof version {version:#x}: a 160-bit compression-3 file whose last level has its \
             own query grind (design B change U); this verifier is built without it"
        ));
    }
    if super::levels::SEC160_WITNESS_MULT
        && let Some(at) = LAST_FILE_VERSIONS_SEC160
            .iter()
            .position(|&v| v == version & !CLUSTER_FILE_VERSIONS)
        && at != SEC160_AT
    {
        return Some(format!(
            "block proof version {version:#x}: a 160-bit file of another design B build ({}); \
             this verifier reads files {}",
            SEC160_FORMATS[at], SEC160_FORMATS[SEC160_AT]
        ));
    }
    if LAST_FILE_VERSIONS_BEFORE_STEP_PIECES.contains(&version)
        || LAST_FILE_VERSIONS_TIER_EVAL_BEFORE_STEP_PIECES
            .contains(&(version & !CLUSTER_FILE_VERSIONS))
    {
        return Some(format!(
            "block proof version {version:#x}: level 1 paged in layout v3 before the ladder's \
             steps and the chain's rounds were piece calls; verify it with the release that made it"
        ));
    }
    if !super::designb_tier::TIER_LAST_EVALUATED
        && LAST_FILE_VERSIONS_TIER_EVAL.contains(&(version & !CLUSTER_FILE_VERSIONS))
    {
        return Some(format!(
            "block proof version {version:#x}: made by the experimental build whose last level the \
             host evaluates (feature tier-eval); no release reads it"
        ));
    }
    if super::designb_tier::TIER_LAST_EVALUATED && RELEASE_FILE_VERSIONS.contains(&version) {
        return Some(format!(
            "block proof version {version:#x}: a design B release's file (its last proof closes \
             with Merkle frontiers); this is the experimental build whose last level the host \
             evaluates (feature tier-eval): verify it with the release that made it"
        ));
    }
    if LAST_FILE_VERSIONS_BEFORE_FRONTIER.contains(&version) {
        return Some(format!(
            "block proof version {version:#x}: a design B change U file whose last proof carries \
             a Merkle path at each opening (before each tree's canonical frontier); verify it \
             with the release that made it"
        ));
    }
    if LAST_FILE_VERSIONS_BEFORE_RECUT.contains(&version) {
        return Some(format!(
            "block proof version {version:#x}: a design B change U file made before its last \
             level's tables were recut (heads and selects in one table each, rounds in full \
             chunks); verify it with the release that made it"
        ));
    }
    if super::designb_tier::TIER_KEY && version == LAST_FILE_VERSION_DESIGNB_V3_KC_GLUE {
        let this = if DESIGNB_V3 {
            "layout v3 with the K / C groups' closed items"
        } else {
            "page order version 2"
        };
        return Some(format!(
            "block proof version {version:#x}: level 1 paged in layout v3 with every K / C leaf \
             glue (before the K / C groups' closed items); this verifier reads level 1 in {this}; \
             verify it with the release that made it"
        ));
    }
    if CLUSTER_W_VERSIONS_BEFORE_GRIND.contains(&version) {
        return before_w_grind_refusal(version, ProofCompression::Three.code());
    }
    if super::designb_tier::TIER_KEY
        && (version == LAST_FILE_VERSION_OTHER_ORDER
            || version == LAST_FILE_VERSION_W_ORDERS[!DESIGNB_V3 as usize]
            || CLUSTER_FILE_VERSIONS_OTHER_ORDER.contains(&version))
    {
        let (made, this) = if DESIGNB_V3 { (2, 3) } else { (3, 2) };
        return Some(format!(
            "block proof version {version:#x}: level 1 paged in page order version {made}; this \
             verifier reads level 1 in page order version {this} (design B layout v3 is the \
             build feature designb-v3); verify it with the release that made it"
        ));
    }
    if LAST_FILE_VERSION_COMPRESSION_ORDER_V1.contains(&version)
        || CLUSTER_COMPRESSION_FILE_VERSION_ORDER_V1.contains(&version)
    {
        return Some(format!(
            "block proof version {version:#x}: level 1 paged in page order version 1 (before \
             every group was one unit, an earlier design B format); this verifier reads level 1 \
             in page order version {}; verify it with the release that made it",
            super::designb_host::L1_ORDER_VERSION
        ));
    }
    if super::wlfm::canon_tiers::CANON_TIERS
        && matches!(
            version,
            LAST_FILE_VERSION_OTHER_U | CLUSTER_COMPRESSION_FILE_VERSION_OTHER_U
        )
    {
        let (made, this) = if super::designb_tier::TIER_KEY {
            ("without", "with")
        } else {
            ("with", "without")
        };
        return Some(format!(
            "block proof version {version:#x}: made {made} design B change U (levels 2 on by \
             tier key); this verifier is built {this} it"
        ));
    }
    if version == CLUSTER_COMPRESSION_FILE_VERSION_W_POC {
        return Some(format!(
            "block proof version {version:#x}: a design W PoC range file (retired: the join's \
             words before the catalog root word); verify it with the release that made it"
        ));
    }
    if matches!(
        version,
        LAST_FILE_VERSION_COMPRESSION_PACK_SHARED | CLUSTER_COMPRESSION_FILE_VERSION_PACK_SHARED
    ) {
        return Some(format!(
            "block proof version {version:#x}: level 1 paged before the Pack-lane relocation \
             rule (an earlier design B format); verify it with the release that made it"
        ));
    }
    if matches!(
        version,
        LAST_FILE_VERSION_COMPRESSION_OTHER_TIERS | CLUSTER_COMPRESSION_FILE_VERSION_OTHER_TIERS
    ) {
        let (made, this) = if super::wlfm::canon_tiers::CANON_TIERS {
            ("without", "with")
        } else {
            ("with", "without")
        };
        return Some(format!(
            "block proof version {version:#x}: made {made} the canonical tier rule; this \
             verifier is built {this} it"
        ));
    }
    matches!(
        version,
        LAST_FILE_VERSION_COMPRESSION_EARLIER
            | LAST_FILE_VERSION_COMPRESSION_SLOT_GROUPS
            | CLUSTER_COMPRESSION_FILE_VERSION_EARLIER
            | CLUSTER_COMPRESSION_FILE_VERSION_SLOT_GROUPS
    )
    .then(|| {
        format!(
            "block proof version {version:#x}: a proof of an earlier format version; \
             verify it with the release that made it"
        )
    })
}

/// A retired version of [`CLUSTER_POINTS_FILE_VERSION`]: the same layout, its
/// levels' challenge sampler testing a candidate's range on 32-bit
/// decompositions. No reader reads it; it is named so no new file takes its
/// number.
pub const CLUSTER_POINTS_FILE_VERSION_DECOMPOSED_RANGE: u8 = 6;

/// The retired version of [`CLUSTER_POINTS_FILE_VERSION`]: the same layout,
/// each base group's commit-time point drawn under its place in the block.
/// No reader reads it; it is named so no new file takes its number.
pub const CLUSTER_POINTS_FILE_VERSION_INDEXED: u8 = 5;

/// The header's length: the magic, the version, the format's code and the
/// encoding's code.
pub const LAST_FILE_HEADER: usize = LAST_FILE_MAGIC.len() + 3;

pub(crate) type GroupPointSets = Vec<Vec<Vec<FEE>>>;

/// A prefix node remembers the first earlier point that reaches it.
#[derive(Default)]
struct PointPrefixes {
    edges: std::collections::HashMap<(usize, [u64; crate::tables::types::EXT_DEGREE]), usize>,
    first: Vec<usize>,
}

impl PointPrefixes {
    fn insert(&mut self, point: &[FEE], index: usize) -> (usize, usize) {
        use math::field::traits::IsPrimeField;
        let mut best = (0, 0);
        let mut node = 0;
        for (depth, value) in point.iter().enumerate() {
            let lanes = value
                .value()
                .map(|f| crate::tables::types::GoldilocksField::canonical(f.value()));
            node = *self.edges.entry((node, lanes)).or_insert_with(|| {
                self.first.push(index);
                self.first.len()
            });
            let earlier = self.first[node - 1];
            if earlier < index {
                best = (earlier, depth + 1);
            }
        }
        best
    }
}

pub(crate) fn put_group_point_sets(
    out: &mut Vec<u8>,
    sets: &[Vec<Vec<FEE>>],
) -> Result<(), String> {
    use super::wire::{Out, Wire};
    let mut writer = Out::new(false);
    (sets.len() as u64).put(&mut writer);
    let mut total = 0;
    for points in sets {
        total += points.len();
        if total > MAX_FILE_POINTS {
            return Err("too many group points".into());
        }
        (points.len() as u64).put(&mut writer);
        let mut prefixes = PointPrefixes::default();
        for (index, point) in points.iter().enumerate() {
            if point.len() > MAX_POINT_COORDINATES {
                return Err("a group point is too long".into());
            }
            let (prior, len) = prefixes.insert(point, index + 1);
            (point.len() as u64).put(&mut writer);
            (prior as u64).put(&mut writer);
            if prior != 0 {
                (len as u64).put(&mut writer);
            }
            point[len..]
                .iter()
                .for_each(|coordinate| coordinate.put(&mut writer));
        }
    }
    out.extend_from_slice(&writer.into_bytes());
    Ok(())
}

pub(crate) fn take_group_point_sets(
    bytes: &[u8],
    min: usize,
    max: usize,
) -> Result<(GroupPointSets, &[u8]), String> {
    use super::wire::{Reader, Wire};
    let mut r = Reader::new(bytes);
    let count = r.length(max)?;
    if count < min {
        return Err(format!(
            "file carries {count} group-point sets, expected at least {min}"
        ));
    }
    let mut total = 0;
    let mut sets = Vec::with_capacity(count);
    for _ in 0..count {
        let groups = r.length(MAX_FILE_POINTS - total)?;
        total += groups;
        let mut points: Vec<Vec<FEE>> = Vec::new();
        let mut prefixes = PointPrefixes::default();
        for index in 0..groups {
            let height = r.length(MAX_POINT_COORDINATES)?;
            let prior = r.length(index)?;
            let mut point = Vec::new();
            let len = if prior == 0 {
                0
            } else {
                let len = r.length(points[prior - 1].len().min(height))?;
                point.extend_from_slice(&points[prior - 1][..len]);
                len
            };
            for _ in len..height {
                point.push(FEE::get(&mut r)?);
            }
            if prefixes.insert(&point, index + 1) != (prior, len) {
                return Err("noncanonical group-point prefix reference".into());
            }
            points.push(point);
        }
        sets.push(points);
    }
    Ok((sets, r.rest()))
}

#[cfg(test)]
#[test]
fn tight_points_require_the_longest_backward_prefix() {
    let coordinates = [FEE::from(1u64), FEE::from(2u64), FEE::from(3u64)];
    let all = vec![vec![
        coordinates[..2].to_vec(),
        coordinates.to_vec(),
        coordinates[..1].to_vec(),
    ]];
    let mut encoded = Vec::new();
    put_group_point_sets(&mut encoded, &all).expect("encode points");
    assert_eq!(
        take_group_point_sets(&encoded, 1, 1).unwrap(),
        (all, &[][..])
    );
    for end in 0..encoded.len() {
        assert!(
            take_group_point_sets(&encoded[..end], 1, 1).is_err(),
            "accepted a group-point file truncated to {end} bytes"
        );
    }
    let mut invalid = encoded.clone();
    invalid[3] = 1; // A reference in the first point.
    assert!(take_group_point_sets(&invalid, 1, 1).is_err());
    let mut invalid = encoded.clone();
    invalid[4..12].copy_from_slice(&GOLDILOCKS.to_le_bytes());
    assert!(take_group_point_sets(&invalid, 1, 1).is_err());
    let mut invalid = encoded;
    let tail = invalid.len() - 1;
    invalid[tail] = 2; // The final point has only one coordinate.
    assert!(take_group_point_sets(&invalid, 1, 1).is_err());
}

/// The tight last proof with a Merkle path at each opening, repeated nodes by reference: the
/// files of a build without the tier key, and route 2's fixed files in every build.
pub(crate) const TIGHT_WIRE_CODE: u8 = 3;

/// The tight last proof with each tree's canonical Merkle frontier at its end
/// ([`multilinear::whir_chain::PathForm::Frontier`]).
pub(crate) const FRONTIER_WIRE_CODE: u8 = 4;

/// The wire code of this build's ordinary and range files. It says the form of every last level
/// they can end in ([`super::levels::last_path_form`], held by [`check_block_form`]).
pub(crate) const BLOCK_WIRE_CODE: u8 =
    if super::designb_tier::TIER_KEY && !super::designb_tier::TIER_LAST_EVALUATED {
        FRONTIER_WIRE_CODE
    } else {
        TIGHT_WIRE_CODE
    };

/// ★ One version, one form: the last level `a` of this build's ordinary or range file sends its
/// authentication nodes as the file's version and wire code say ([`BLOCK_WIRE_CODE`]). `a` is the
/// verifier's own derivation, or the prover's level before its file is written, never a proof's
/// word. A last level of another form is refused by name on both sides, so no version this build
/// writes or reads can carry two.
pub(crate) fn check_block_form(a: &super::wlfm::WlfmArtifacts) -> Result<(), String> {
    use multilinear::whir_chain::PathForm;
    let of_version = if BLOCK_WIRE_CODE == FRONTIER_WIRE_CODE {
        PathForm::Frontier
    } else {
        PathForm::Capped
    };
    let form = a.config.format.paths;
    if form != of_version {
        return Err(format!(
            "the last level sends its Merkle nodes as {form:?}, this file version as \
             {of_version:?}: refused"
        ));
    }
    Ok(())
}

pub(crate) fn compression_file(
    run: &super::levels::LevelsRun,
    compression: ProofCompression,
) -> Result<Vec<u8>, String> {
    let final_proof = run.proofs.last().ok_or("no final proof")?;
    let points = run
        .levels
        .iter()
        .zip(&run.digested_points)
        .map(|(level, points)| super::wlfm::compress_group_points(&level.build.artifacts, points))
        .collect::<Result<Vec<_>, _>>()?;
    // Design B change U: level 1 is the one digested level (levels 2 on are closing levels).
    let digested_levels = if super::designb_tier::TIER_KEY {
        1
    } else {
        run.proofs.len().saturating_sub(1)
    };
    if points.len() != digested_levels || run.proofs.len() < 2 {
        return Err("the compression file needs the points of every digested level".into());
    }
    let mut file = LAST_FILE_MAGIC.to_vec();
    file.extend_from_slice(&[
        block_file_version(compression),
        compression.code(),
        BLOCK_WIRE_CODE,
    ]);
    put_group_point_sets(&mut file, &points)?;
    let final_level = &run.levels.last().ok_or("no final level")?.build.artifacts;
    let top = run.plan.top_layout().total();
    let digests: Vec<_> = final_proof
        .public_words
        .get(top..)
        .ok_or("missing block public words")?
        .iter()
        .map(|(_, word)| *word)
        .collect();
    // Design B change U: one point set (level 1's), then level 1's identity after its digest.
    let id_words = if super::designb_tier::TIER_KEY {
        if points.len() != 1 {
            return Err(format!(
                "a tier chain's file carries level 1's points alone, not {} sets",
                points.len()
            ));
        }
        super::designb_tier::ID_WORDS
    } else {
        0
    };
    if digests.len() != points.len() * super::wlfm_leg::DIGEST_PUBLIC_WORDS + id_words {
        return Err("missing digested level words".into());
    }
    check_block_form(final_level)?;
    file.extend_from_slice(&encode_wrap(&run.plan, final_level, final_proof, &digests)?);
    Ok(file)
}

pub(crate) fn encode_wrap(
    plan: &super::whir_block::WhirBlockPlan,
    artifacts: &super::wlfm::WlfmArtifacts,
    final_proof: &super::wlfm::WlfmProof,
    digests: &[super::LfmWord],
) -> Result<Vec<u8>, String> {
    let shape = super::wire::TightShape::of(artifacts)?;
    let (words, state) = super::whir_block::tight_public_words(plan, digests);
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): D13 pieces 5-6's
    // arms `id-limb-swap` / `out-byte-bump-commitconst` write the tight file over the proof's OWN
    // public words (what a cheating prover sends): the verifier, which derives the words, must
    // refuse it at the last level's verification.
    #[cfg(feature = "r2-fault")]
    let words = if matches!(
        super::route2_open::r2_fault_word().as_deref(),
        Some("id-limb-swap" | "out-byte-bump-commitconst")
    ) {
        let own: Vec<super::LfmWord> = final_proof.public_words.iter().map(|(_, w)| *w).collect();
        let moved = own
            .iter()
            .zip(&words)
            .enumerate()
            .filter(|(i, (a, b))| !state.contains(i) && a != b)
            .count();
        eprintln!(
            "R2FAULT forged tight file: the proof's own public words ({moved} differ from the derived)"
        );
        own
    } else {
        words
    };
    let wire = super::wire::encode_tight(final_proof, &shape, &words, state.clone())?;
    // Depth-3 guard probe (piece 1, tests (a)/(b)): on every tight proof a test makes, the exact
    // walker's parts sum to the body and the shape-only bound covers every part.
    #[cfg(test)]
    {
        let (again, exact) =
            super::wire::encode_tight_parts(final_proof, &shape, &words, state.clone())?;
        assert_eq!(again, wire);
        assert_eq!(exact.total(), wire.len(), "the exact walker misses bytes");
        let zeros = super::wire::known_zero_factors(artifacts)?;
        for z in [None, Some(&zeros)] {
            let bound = super::wire::tight_bytes_max(&shape, state.len(), z)?;
            assert_eq!(
                bound.reduces, exact.reduces,
                "the reductions' bytes are not the shape's"
            );
            for ((name, e), (_, b)) in exact.named().iter().zip(bound.named()) {
                assert!(
                    b >= *e,
                    "the bound's {name} ({b}) is under its exact bytes ({e})"
                );
            }
        }
    }
    // The prover decodes what it wrote and re-encodes it in the full wire
    // format before publishing, so a writer bug fails here instead of at a
    // verifier. It costs about 0.5-2 ms on a real block's final proof.
    let check_start = std::time::Instant::now();
    let decoded = super::wire::decode_tight(&wire, &shape, words, state)?;
    if super::wire::encode(&decoded) != super::wire::encode(final_proof) {
        return Err("the tight proof did not round trip byte-for-byte".into());
    }
    if option_env!("LAMBDA_VM_CHECK_TIGHT_ROUNDTRIP").is_some() {
        eprintln!(
            "TIGHT ROUND TRIP {:.3} ms",
            check_start.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(wire)
}

/// Closing chain piece 4: the fixed chain's inner file over its tight last proof `body`
/// ([`encode_wrap`] with no digested words): [`FIXED_FILE_VERSION`]'s header, a point-set count
/// of zero, the body.
#[cfg(test)]
pub(crate) fn fixed_file(compression: ProofCompression, body: &[u8]) -> Result<Vec<u8>, String> {
    fixed_file_with_final(compression, body, false)
}

pub(crate) fn fixed_file_with_final(
    compression: ProofCompression,
    body: &[u8],
    committed: bool,
) -> Result<Vec<u8>, String> {
    let mut file = LAST_FILE_MAGIC.to_vec();
    let version = fixed_outer_version(committed, false);
    file.extend_from_slice(&[version, compression.code(), TIGHT_WIRE_CODE]);
    put_group_point_sets(&mut file, &[])?;
    file.extend_from_slice(body);
    Ok(file)
}

/// Closing chain piece 4: the fixed file's tight last proof, refused unless the header is
/// [`FIXED_FILE_VERSION`]'s at `expected` and the file carries no group-point set.
pub(crate) fn fixed_file_body(file: &[u8], expected: ProofCompression) -> Result<&[u8], String> {
    let version = file.get(4).copied().unwrap_or(FIXED_FILE_VERSION);
    #[cfg(test)]
    let accepts_version = test_fixed::ignores_version() || is_fixed_inner_version(version);
    #[cfg(not(test))]
    let accepts_version = is_fixed_inner_version(version);
    let version = if accepts_version {
        version
    } else {
        FIXED_FILE_VERSION
    };
    let rest = compression_file_parts(file, expected, version)?;
    let (sets, body) = take_group_point_sets(rest, 0, 0)
        .map_err(|e| format!("the fixed file carries group-point sets: {e}"))?;
    if !sets.is_empty() {
        return Err("the fixed file carries group-point sets".into());
    }
    if body.is_empty() {
        return Err("the fixed file has no last proof".into());
    }
    Ok(body)
}

/// Piece 4's mutant (test only): a fixed reader that takes whatever version the file names.
#[cfg(test)]
pub(crate) mod test_fixed {
    std::thread_local! {
        static IGNORE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub(crate) fn ignores_version() -> bool {
        IGNORE.with(std::cell::Cell::get)
    }

    pub(crate) fn set_ignore_version(on: bool) {
        IGNORE.with(|c| c.set(on));
    }
}

pub(crate) fn compression_file_parts(
    file: &[u8],
    expected: ProofCompression,
    version: u8,
) -> Result<&[u8], String> {
    super::levels_file::check_published_len(file)?;
    let (header, rest) = file
        .split_at_checked(LAST_FILE_HEADER)
        .ok_or("truncated LVLF compression header")?;
    if header[..4] != LAST_FILE_MAGIC {
        return Err("missing LVLF compression header".into());
    }
    if header[4] != version && !earlier_read_ok(header[4], version) {
        if let Some(refusal) = before_w_grind_refusal(header[4], header[5])
            .or_else(|| earlier_format_refusal(header[4]))
        {
            return Err(refusal);
        }
        return Err(format!(
            "LVLF version {}, expected version {version}",
            header[4]
        ));
    }
    // The fixed chain's file (its version) may name c5w3; an ordinary or range file never does.
    let actual = if is_fixed_inner_version(version) {
        ProofCompression::from_fixed_compression_code(header[5])?
    } else {
        ProofCompression::from_compression_code(header[5])?
    };
    if actual != expected {
        return Err(format!(
            "LVLF compression level {actual}, expected {expected}"
        ));
    }
    let wire = if is_fixed_inner_version(version) {
        TIGHT_WIRE_CODE
    } else {
        BLOCK_WIRE_CODE
    };
    if header[6] != wire {
        let name = if wire == FRONTIER_WIRE_CODE {
            "tight with Merkle frontiers"
        } else {
            "tight"
        };
        return Err(format!(
            "LVLF wire code {}, expected {name} ({wire})",
            header[6]
        ));
    }
    Ok(rest)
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

#[cfg(all(test, feature = "tier-key"))]
mod order_version_tests {
    use super::*;

    /// ★ A tier-key build reads its own page order's one-card file and refuses the other's (layout
    /// v3 under `designb-v3`, version 2 without) by name.
    #[test]
    fn the_other_page_orders_file_is_refused_by_name() {
        let (own_order, other_order) = if DESIGNB_V3 { (3, 2) } else { (2, 3) };
        assert_eq!(super::super::designb_host::L1_ORDER_VERSION, own_order);
        assert!(earlier_format_refusal(LAST_FILE_VERSION_COMPRESSION).is_none());
        let other = if DESIGNB_V3 {
            LAST_FILE_VERSION_TIER_KEY
        } else {
            LAST_FILE_VERSION_DESIGNB_V3
        };
        let refusal = earlier_format_refusal(other).expect("the other order's file is refused");
        assert!(
            refusal.contains(&format!("page order version {other_order}")),
            "{refusal}"
        );
        // Two cards: change U's file (0xa0 / 0xac) and design W's (0xa8 / 0xad), the same way; then
        // design W's one-card file (40 / 45).
        let (own, other) = if DESIGNB_V3 {
            ([0xac, 0xad, 45], [0xa0, 0xa8, 40])
        } else {
            ([0xa0, 0xa8, 40], [0xac, 0xad, 45])
        };
        assert_eq!(
            own,
            [
                CLUSTER_COMPRESSION_FILE_VERSION,
                CLUSTER_COMPRESSION_FILE_VERSION_W,
                block_file_version(ProofCompression::Three),
            ]
        );
        for v in own {
            assert!(earlier_format_refusal(v).is_none(), "{v:#x}");
        }
        for v in other {
            let refusal =
                earlier_format_refusal(v).expect("the other order's range file is refused");
            assert!(
                refusal.contains(&format!("paged in page order version {other_order}")),
                "{refusal}"
            );
        }
        // Layout v3's file with every K / C leaf glue (22) is refused by both builds by name.
        assert_eq!(LAST_FILE_VERSION_DESIGNB_V3, 44);
        let refusal = earlier_format_refusal(LAST_FILE_VERSION_DESIGNB_V3_KC_GLUE)
            .expect("the glue K / C file is refused");
        assert!(refusal.contains("every K / C leaf glue"), "{refusal}");
    }
}

#[cfg(test)]
mod w_grind_tests {
    use super::*;

    /// ★ Compression 3's own query grind is design W's: every other profile's last level is the one
    /// it was, its text included (a tier file's chain rule holds it), and the fixed chain of the
    /// same profile keeps the format's grind.
    #[test]
    fn compression_3_alone_has_its_own_query_grind() {
        use super::super::levels::{ChainKind, levers_bound};
        let w = super::super::designb_tier::TIER_KEY
            && !super::super::designb_tier::TIER_LAST_EVALUATED
            && W_SUITE;
        assert_eq!(W_LAST_GRIND, w.then_some(27));
        for level in ProofCompression::ALL {
            let last = level.last();
            // Design W's at 128, the 160-bit last level's under change U.
            let own = if level == ProofCompression::Three {
                W_LAST_GRIND.or(SEC160_LAST_GRIND)
            } else {
                None
            };
            assert_eq!(last.grind, own, "{level}");
            assert_eq!(
                format!("{last:?}").contains("grind"),
                own.is_some(),
                "{level}"
            );
            assert!(last.is_tested(), "{level}");
            for (kind, grind) in [
                (ChainKind::TierClosing, own),
                (
                    ChainKind::Bound([7; multilinear::whir_hash::WHIR_DIGEST_BYTES]),
                    own,
                ),
                (ChainKind::FixedClosing, None),
                (ChainKind::FixedClosingHost, None),
            ] {
                assert_eq!(
                    levers_bound(last, kind, 3, true).grind,
                    grind,
                    "{level} {kind:?}"
                );
                assert_eq!(
                    levers_bound(last, kind, 3, false).grind,
                    None,
                    "{level} {kind:?}"
                );
            }
        }
        if !SEC160_WIDE_C3 {
            assert_eq!(
                format!("{:?}", ProofCompression::Four.last()),
                "LastLevel { evaluated: true, first_fold: Some(4), final_poly: Vars(9), \
                 rate: Sixteen, shrink: Some(2), argue_bin: Some(30) }"
            );
        }
    }

    /// ★ The 160-bit suite has no design W: whatever the tier key, compression 3 and 2 keep the 160
    /// rules (compression 3's last level is compression 2's, blowup 4), and none of design W's
    /// refusals reads them. Under change U compression 3's last level has its own query grind
    /// ([`SEC160_LAST_GRIND`]) and its own file version; the old one is refused by name.
    #[test]
    #[cfg(feature = "blake2b-320")]
    fn the_160_suite_keeps_its_compression_3_and_2_without_design_w() {
        use ProofCompression::{Three, Two};
        assert!(!W_SUITE);
        assert_eq!(W_LAST_GRIND, None);
        assert!(SEC160_WIDE_C3, "the 160-bit suite's compression 3");
        let two = LastLevel {
            rate: WlfmRate::Four,
            shrink: Some(2),
            argue_bin: None,
            grind: None,
            ..LastLevel::ON
        };
        assert_eq!(Two.last(), two);
        // Compression 3's last level is compression 2's, with its own query grind under change U.
        assert_eq!(
            Three.last(),
            LastLevel {
                grind: SEC160_LAST_GRIND,
                ..two
            }
        );
        assert_eq!(
            SEC160_LAST_GRIND,
            (super::super::designb_tier::TIER_KEY
                && !super::super::designb_tier::TIER_LAST_EVALUATED
                && cfg!(feature = "canon-tiers"))
            .then_some(27)
        );
        assert!(Three.last().is_tested());
        assert_eq!(block_file_version(Two), LAST_FILE_VERSION_COMPRESSION);
        assert_eq!(
            block_file_version(Three),
            if SEC160_LAST_GRIND.is_some() {
                SEC160_GRIND_VERSIONS[DESIGNB_V3 as usize]
            } else {
                LAST_FILE_VERSION_COMPRESSION
            }
        );
        // The old compression-3 number is refused by name in a grinding build, compression 2's kept.
        let old = before_w_grind_refusal(LAST_FILE_VERSION_COMPRESSION, Three.code());
        assert_eq!(old.is_some(), SEC160_LAST_GRIND.is_some());
        assert!(before_w_grind_refusal(LAST_FILE_VERSION_COMPRESSION, Two.code()).is_none());
        for level in [Three, Two] {
            let last = level.last();
            assert!(!is_w_before_grind(last), "{level}");
            refuse_w_before_grind(last).unwrap();
            refuse_w_last_without_w(last, false).unwrap();
            for version in ONE_CARD_W_VERSIONS_BEFORE_GRIND
                .into_iter()
                .chain(CLUSTER_W_VERSIONS_BEFORE_GRIND)
            {
                assert!(
                    before_w_grind_refusal(version, level.code()).is_none(),
                    "{level}"
                );
            }
        }
    }

    /// The release tool builds no tier file at compression 5, design W's old last level: every
    /// verifier would refuse the proofs made with it.
    #[test]
    #[cfg(not(feature = "blake2b-320"))]
    fn no_tier_file_is_built_for_the_last_level_before_the_grind() {
        if W_LAST_GRIND.is_none() {
            return;
        }
        let built = super::super::whir_block::lean_plan::TierBuilder::new;
        let why = built(ProofCompression::Five.code())
            .err()
            .expect("a tier file at compression 5");
        assert!(why.contains(W_BEFORE_GRIND), "{why}");
        for level in [ProofCompression::Three, ProofCompression::Four] {
            built(level.code()).expect("a released profile");
        }
    }

    /// A design W file of the 18-bit format is refused by name: two cards' by its version, one
    /// card's by compression 4's version on a compression 3 file. Compression 4's is taken.
    #[test]
    fn a_w_file_before_the_grind_is_refused_by_name() {
        let why = "before its last level's own query grind";
        let (c3, c4) = (
            ProofCompression::Three.code(),
            ProofCompression::Four.code(),
        );
        for version in [0xa2, 0xa3] {
            // Design W's numbers mean nothing to the 160-bit suite, which has no design W.
            if !W_SUITE {
                assert!(before_w_grind_refusal(version, c3).is_none());
                continue;
            }
            assert!(before_w_grind_refusal(version, c3).unwrap().contains(why));
            assert!(earlier_format_refusal(version).unwrap().contains(why));
        }
        let mut file = LAST_FILE_MAGIC.to_vec();
        // Compression 3's number before the grind: compression 4's of that day, which has moved
        // since in layout v3 (33, now 44).
        let before = if W_LAST_GRIND.is_some() && DESIGNB_V3 {
            33
        } else {
            LAST_FILE_VERSION_COMPRESSION
        };
        file.extend_from_slice(&[before, c3, BLOCK_WIRE_CODE]);
        let of = |file: &[u8], c| compression_file_parts(file, c, block_file_version(c)).map(drop);
        let old = of(&file, ProofCompression::Three);
        file[4] = LAST_FILE_VERSION_COMPRESSION;
        file[5] = c4;
        of(&file, ProofCompression::Four).expect("compression 4 keeps its version");
        assert!(before_w_grind_refusal(file[4], c4).is_none());
        if SEC160_LAST_GRIND.is_some() {
            // The 160-bit build's compression 3 before its own grind had compression 2's number.
            let e = old.unwrap_err();
            assert!(e.contains("before its own query grind"), "{e}");
            return;
        }
        if W_LAST_GRIND.is_none() {
            return old.expect("compression 3 keeps its version");
        }
        assert!(old.unwrap_err().contains(why));
        // The new version names compression 3 alone.
        file[4] = block_file_version(ProofCompression::Three);
        assert!(of(&file, ProofCompression::Four).is_err());
        file[5] = c3;
        of(&file, ProofCompression::Three).expect("design W's one-card version");
    }
}

#[cfg(test)]
mod block_form_tests {
    use super::super::levels::{ChainKind, last_path_form, levers_bound};
    use super::super::wlfm::WlfmPrep;
    use super::*;
    use multilinear::whir_chain::PathForm;

    /// Two places alone stamp the frontier, one a side: the prover's preparation of a last level and
    /// the verifier's rebuild of a tier chain's. Both ask [`last_path_form`] first. The verifier's
    /// frame takes the form it is given, so a third stamper would need its own check that the form
    /// is its file version's ([`check_block_form`]): read it, then add it here.
    #[test]
    fn two_places_alone_stamp_the_frontier() {
        /// The lines of `text` outside its own test modules, which may stand anywhere in a file. A
        /// module ends at the first closing brace under its first line, as rustfmt lays it out.
        fn outside_test_modules(text: &str) -> Vec<&str> {
            let (mut out, mut lines) = (Vec::new(), text.lines().peekable());
            while let Some(line) = lines.next() {
                let code = line.trim_start();
                out.push(line);
                if !code.starts_with("#[cfg(test)]") && !code.starts_with("#[cfg(all(test,") {
                    continue;
                }
                while let Some(l) = lines.next_if(|l| l.trim_start().starts_with("#[")) {
                    out.push(l);
                }
                let module = |l: &&str| {
                    let item = l.trim_start();
                    let item = item.strip_prefix("pub(crate) ").unwrap_or(item);
                    item.starts_with("mod ") && item.ends_with('{')
                };
                if lines.next_if(module).is_some() {
                    let end = format!("{}}}", &line[..line.len() - code.len()]);
                    assert!(lines.any(|l| l == end), "a test module without an end");
                }
            }
            out
        }
        fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("a source directory") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    rust_files(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        // What follows a test module is read.
        let text = "a\n#[cfg(test)]\nmod t {\n    b {\n    }\n}\nc\n#[cfg(test)]\nfn d() {\n}\n";
        let read = outside_test_modules(text).join(" ");
        assert_eq!(read, "a #[cfg(test)] c #[cfg(test)] fn d() { }");
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        let mut stamps = Vec::new();
        for file in files {
            let name = file.strip_prefix(&src).unwrap().display().to_string();
            if name.ends_with("_tests.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&file).expect("read");
            for line in outside_test_modules(&text) {
                let code = line.split("//").next().unwrap_or("").trim();
                let set = ["paths = ", "paths: "].iter().any(|s| code.contains(s));
                if (code.contains("with_frontier") && !code.contains("fn with_frontier("))
                    || (set && code.contains("PathForm::Frontier"))
                {
                    stamps.push(format!("{name}: {code}"));
                }
            }
        }
        stamps.sort();
        let wlfm = "lfm/wlfm.rs: self.";
        assert_eq!(
            stamps,
            [
                "lfm/levels.rs: a.with_frontier()".to_string(),
                "lfm/levels.rs: pre = pre.with_frontier()?;".to_string(),
                // A test's shape, in no shipped build.
                "lfm/wire.rs: self.config.format.paths = PathForm::Frontier;".to_string(),
                // The stamp itself, and a prebuild's hand-on to it.
                format!("{wlfm}artifacts = self.artifacts.with_frontier()?;"),
                format!("{wlfm}config.format.paths = PathForm::Frontier;"),
            ],
            "another place stamps the frontier"
        );
    }

    /// ★ For every version this build writes and every kind of last level a file of it can end in,
    /// the verifier derives one form, the one the version's wire code says. The kinds are matched
    /// without a wildcard: a new one must say here which files it ends.
    #[test]
    fn every_version_carries_one_path_form() {
        const ID: multilinear::whir_commit::Commitment =
            [7; multilinear::whir_hash::WHIR_DIGEST_BYTES];
        let tier = super::super::designb_tier::TIER_KEY;
        let code = |form| match form {
            PathForm::Capped => TIGHT_WIRE_CODE,
            PathForm::Frontier => FRONTIER_WIRE_CODE,
        };
        let block = [
            LAST_FILE_VERSION_COMPRESSION,
            CLUSTER_COMPRESSION_FILE_VERSION,
            CLUSTER_COMPRESSION_FILE_VERSION_W,
            block_file_version(ProofCompression::Three),
        ];
        let mut forms = std::collections::BTreeMap::<u8, Vec<(String, u8)>>::new();
        for kind in [
            ChainKind::Bound(ID),
            ChainKind::TierClosing,
            ChainKind::FixedClosing,
            ChainKind::FixedClosingHost,
            ChainKind::Unbound,
        ] {
            let versions: &[u8] = match kind {
                // One card without the tier key; the range join as the last level in any build.
                ChainKind::Bound(_) if tier => &block[1..2],
                ChainKind::Bound(_) => &block[..2],
                ChainKind::TierClosing if tier => &block,
                ChainKind::FixedClosing | ChainKind::FixedClosingHost => {
                    &[FIXED_FILE_VERSION, FIXED_COMMITTED_FILE_VERSION]
                }
                // No file of this build ends in one.
                ChainKind::TierClosing | ChainKind::Unbound => &[],
            };
            for &version in versions {
                for level in ProofCompression::ALL {
                    // The levers name the binding the verifier derives for that last level.
                    let prep = levers_bound(level.last(), kind, 2, true).prep;
                    assert_ne!(prep, WlfmPrep::Digested, "{kind:?} is not a last level");
                    forms
                        .entry(version)
                        .or_default()
                        .push((format!("{kind:?} {level}"), code(last_path_form(kind))));
                }
            }
        }
        for (version, kinds) in &forms {
            let said = if is_fixed_inner_version(*version) || !block.contains(version) {
                TIGHT_WIRE_CODE
            } else {
                BLOCK_WIRE_CODE
            };
            for (kind, form) in kinds {
                assert_eq!(*form, said, "version {version:#x}, last level {kind}");
            }
        }
        for version in &block[..2] {
            assert!(forms.contains_key(version), "{version:#x} ends in no kind");
        }
        // No number of the experimental build is a release build's, nor one retired.
        let evaluated = super::super::designb_tier::TIER_LAST_EVALUATED;
        for version in block {
            let number = version & !CLUSTER_FILE_VERSIONS;
            assert_eq!(LAST_FILE_VERSIONS_TIER_EVAL.contains(&number), evaluated);
            assert!(!LAST_FILE_VERSIONS_BEFORE_FRONTIER.contains(&version));
            assert!(!LAST_FILE_VERSIONS_BEFORE_RECUT.contains(&version));
            assert!(!LAST_FILE_VERSIONS_BEFORE_STEP_PIECES.contains(&version));
            assert!(!LAST_FILE_VERSIONS_TIER_EVAL_BEFORE_STEP_PIECES.contains(&number));
        }
        if !evaluated {
            for number in LAST_FILE_VERSIONS_TIER_EVAL {
                for version in [number, CLUSTER_FILE_VERSIONS | number] {
                    let why = earlier_format_refusal(version).expect("refused by name");
                    assert!(why.contains("tier-eval"), "{why}");
                }
            }
        }
    }
}
