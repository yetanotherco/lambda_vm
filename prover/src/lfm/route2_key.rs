//! Closing chain piece 5 (design D-ROUTE2-FIXED-ADMISSION 1.1, closing design 8): route 2's
//! fixed-key entry, its file and its load checks.
//!
//! One entry per (ELF, format, compression, tuple). It holds what the fixed-key verifier reads
//! instead of the statement's AIRs and the level derivation:
//! - the verifier format: [`block_format_tag`] AND the FULL [`BlockFormat`] as its `Debug` text
//!   (audit pin N4-5: the tag omits the KECCAK_RND and ECDAS forms, `format.rs:693`; the text
//!   names every field, the precedent of `verifier_key::verifier_format`);
//! - the ELF digest, the options' text and the compression code;
//! - the ELF frame (1.1 (a)): DECODE's log height and preprocessed count, the genesis pages;
//! - the kind templates (1.1 (b)), one a record kind, sorted by name, and their digest;
//! - the tuple entry (1.1 (c)): the tuple, the level count, the prepared stack's inputs digest and
//!   roots, the carried-root count a group, the provenance record (D-f);
//! - the last level: its IDENTITY digest (`WlfmArtifacts::program_id`) and its section, the
//!   program and levers the verifier re-derives the artifacts from at load (lead's ruling (b),
//!   12-13: no stored columns; the builder, piece 6, writes the section, and the loader refuses
//!   an entry whose re-derived identity is not the recorded one, [`FixedKeyEntry::check_last_identity`]).
//!
//! Every field is a verifier-side constant of the entry, never read from a proof. Load refuses an
//! entry whose format (tag or full text), ELF or compression is not the verifier's, and an entry
//! whose kinds digest is not its kinds' ([`FixedKeyEntry::load`]). The encoding is canonical:
//! [`FixedKeyEntry::to_bytes`] of a read entry gives the bytes read.

#![cfg_attr(feature = "blake2b-320", allow(dead_code))]
#![cfg_attr(not(test), allow(unused_imports))]
use crate::lfm::route2_admit::KindTemplate;
use crate::lfm::wire::Reader;

#[cfg(feature = "blake2b-320")]
pub(crate) const KEY_VERSION: u8 = 26;
#[cfg(feature = "blake2b-320")]
const OTHER_SUITE: (&[u8], &str) = (&[21, 22, 23, 24, 25], "128-bit (BLAKE3, cubic)");
#[cfg(feature = "blake2b-320")]
pub(crate) const KEY_SUITE: &[u8] =
    b"lambda-vm/route2-fixed-key/suite/blake2b-320/ext4/security-160\0";

/// One record kind's template (1.1 (b)): [`KindTemplate`] plus the two facts the frame checks
/// read (whether it receives on a local bus; its preprocessed count).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KindRecord {
    pub kind: String,
    pub tmpl: KindTemplate,
    pub receives_local: bool,
    pub prep: u32,
}

/// Lane 125 (review F1): this build's chain-code stamp, a BLAKE3 digest of the source that defines
/// the fixed chain (`prover/build.rs`).
#[cfg(test)]
pub(crate) fn chain_code() -> [u8; 32] {
    let hex = env!("LAMBDA_VM_CHAIN_CODE").as_bytes();
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        let d = |c: u8| (c as char).to_digit(16).expect("a hex stamp") as u8;
        *o = d(hex[2 * i]) << 4 | d(hex[2 * i + 1]);
    }
    out
}

/// Lane 125 (review F3): the most tables a stated level may have. The fixed chain's closing levels
/// below the last have 17-73 (MEASURED on the named blocks); a hand-made key stating more is
/// refused before any program is emitted.
pub(crate) const MAX_STATED_TABLES: usize = 512;

/// Geometry of the committed final program. Its roots come from the last level record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LastShape {
    pub lfm_chunks: Vec<Vec<u32>>,
    pub b3l: [Vec<u32>; 7],
    pub rounds: Option<u8>,
}

impl LastShape {
    /// The shape of `a` (a host-verified closing level's artifacts).
    pub(crate) fn of(a: &crate::lfm::wlfm::WlfmArtifacts) -> Self {
        let v = |x: &[usize]| x.iter().map(|&n| n as u32).collect::<Vec<u32>>();
        let b = &a.b3l;
        Self {
            lfm_chunks: a.lfm_chunks.iter().map(|c| v(c)).collect(),
            b3l: [
                v(&b.rounds),
                v(&b.heads),
                v(&b.muxes),
                v(&b.caps),
                v(&b.cap_reads),
                v(b.b2l_rounds()),
                v(b.b2l_heads()),
            ],
            rounds: a.shrink.or(a.rounds),
        }
    }

    pub(crate) fn put(&self, out: &mut Vec<u8>) {
        let list = |out: &mut Vec<u8>, l: &[u32]| {
            put_u32(out, l.len());
            l.iter()
                .for_each(|&n| out.extend_from_slice(&n.to_le_bytes()));
        };
        put_u32(out, self.lfm_chunks.len());
        for c in &self.lfm_chunks {
            list(out, c);
        }
        for l in &self.b3l {
            list(out, l);
        }
        match self.rounds {
            None => out.push(0),
            Some(r) => out.extend_from_slice(&[1, r]),
        }
    }

    pub(crate) fn get(r: &mut Reader<'_>) -> Result<Self, String> {
        let list = |r: &mut Reader<'_>| -> Result<Vec<u32>, String> {
            let n = get_count(r, MAX_STATED_TABLES, "last-level chunks")?;
            (0..n).map(|_| get_u32(r)).collect()
        };
        let n = get_count(r, 64, "last-level chips")?;
        let lfm_chunks = (0..n).map(|_| list(r)).collect::<Result<_, _>>()?;
        let mut b3l: [Vec<u32>; 7] = Default::default();
        for l in &mut b3l {
            *l = list(r)?;
        }
        let rounds = match get_u8(r)? {
            0 => None,
            1 => Some(get_u8(r)?),
            b => return Err(format!("a round-form flag byte {b}")),
        };
        Ok(Self {
            lfm_chunks,
            b3l,
            rounds,
        })
    }
}

#[cfg(test)]
thread_local! {
    /// Test only: the full-format compare at load is skipped (piece 5's N4-5 mutant).
    pub(crate) static SKIP_FULL_FORMAT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn put_u32(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&u32::try_from(v).expect("a count fits u32").to_le_bytes());
}

fn get_u8(r: &mut Reader<'_>) -> Result<u8, String> {
    Ok(r.take(1)?[0])
}

fn get_u32(r: &mut Reader<'_>) -> Result<u32, String> {
    Ok(u32::from_le_bytes(r.take(4)?.try_into().unwrap()))
}

fn get_count(r: &mut Reader<'_>, max: usize, what: &str) -> Result<usize, String> {
    let n = get_u32(r)? as usize;
    if n > max {
        return Err(format!("{n} {what}, past the limit {max}"));
    }
    Ok(n)
}

#[cfg(test)]
pub(crate) mod tests {

    /// c5w3: an entry of the selected compression ([`ProofCompression::FiveWide`], code 6)
    /// round-trips and loads under it; a verifier expecting compression 5 refuses it (and a c5
    /// entry under c5w3); a compression byte no profile has (7) is refused at parse. The entry's
    /// layout is unchanged (version 10): one byte value more.
    #[cfg(feature = "security-160")]
    #[test]
    fn a_c5w3_entry_round_trips_and_its_compression_is_bound() {
        let format = BlockFormat::DEFAULT;
        let wide = FixedKeyEntry {
            compression: ProofCompression::FiveWide,
            ..entry()
        };
        let five = FixedKeyEntry {
            compression: ProofCompression::Five,
            ..entry()
        };
        let (wb, fb) = (wide.to_bytes(), five.to_bytes());
        let diff: Vec<usize> = (0..wb.len()).filter(|&i| wb[i] != fb[i]).collect();
        assert_eq!(diff.len(), 1, "one compression byte: {diff:?}");
        let at = diff[0];
        assert_eq!((wb[at], fb[at]), (6, 5));
        let load_as = |b: &[u8], c: ProofCompression| {
            FixedKeyEntry::load(b, &format, b"opts", &[7; NODE_BYTES], c)
        };
        assert_eq!(
            load_as(&wb, ProofCompression::FiveWide)
                .expect("c5w3")
                .compression,
            ProofCompression::FiveWide
        );
        assert!(
            load_as(&wb, ProofCompression::Five).is_err(),
            "c5w3 entry under c5"
        );
        assert!(
            load_as(&fb, ProofCompression::FiveWide).is_err(),
            "c5 entry under c5w3"
        );
        let mut bad = wb.clone();
        bad[at] = 7;
        let err = FixedKeyEntry::from_bytes(&bad).unwrap_err();
        assert!(err.contains("compression level 7"), "{err}");
        assert_eq!(
            ProofCompression::FiveWide.requested(),
            ProofCompression::Five
        );
        assert_eq!(ProofCompression::FiveWide.word(), "c5w3");
        assert_eq!(
            ProofCompression::FiveWide.stop(),
            crate::lfm::levels::LevelStop::Wrap { polys: 3 }
        );
        let last = ProofCompression::FiveWide.last();
        assert_eq!(
            (last.rate, last.argue_bin),
            (ProofCompression::Five.last().rate, None)
        );
        assert!(
            !ProofCompression::ALL.contains(&ProofCompression::FiveWide),
            "never asked for"
        );
    }

    /// Under the 160-bit suite route 2's fixed program is not built (its sponge, descriptor and
    /// openings are BLAKE3 and cubic): governance's first rule refuses every format by name, so no
    /// statement takes the fixed leaf and the fixed-key verifier refuses every file.
    #[test]
    #[cfg(all(feature = "blake2b-320", not(feature = "route2-160")))]
    fn no_format_is_route_2s_under_the_160_bit_suite() {
        let output = [0u8; crate::lfm::whir_block::FRONT_OUTPUT_LEN];
        let err =
            crate::lfm::whir_block::r2_rules_0_to_2(&BlockFormat::DEFAULT, &output, true, true)
                .unwrap_err();
        assert!(err.contains("not route 2's"), "{err}");
    }
}
