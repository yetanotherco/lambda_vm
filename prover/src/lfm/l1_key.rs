//! The kind record of a format ([`KindRecord`], read by the kind templates' checks) and the stated
//! geometry of a tier's last level ([`LastShape`], read from the release's tier file, its counts
//! bounded at load).

#![cfg_attr(feature = "blake2b-320", allow(dead_code))]
#![cfg_attr(not(test), allow(unused_imports))]
use crate::lfm::l1_admit::KindTemplate;
use crate::lfm::wire::Reader;

/// One record kind's template (1.1 (b)): [`KindTemplate`] plus the two facts the frame checks
/// read (whether it receives on a local bus; its preprocessed count).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KindRecord {
    pub kind: String,
    pub tmpl: KindTemplate,
    pub receives_local: bool,
    pub prep: u32,
}

/// This build's chain-code stamp (`prover/build.rs`), the K / C bundle's source digest
/// (`kc_bundle::KC_SOURCE_DIGEST`).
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

/// The most chunks a tier file's last-level shape may state; a tier file stating more is refused at
/// load ([`LastShape::get`]), before any program is emitted.
pub(crate) const MAX_STATED_TABLES: usize = 512;

/// The most chunks one list of a tier entry's key (level 1's shape, or the range join's) may
/// state when parsed ([`LastShape::get`]). A load bound only: it caps the reservation made from a
/// stated count before the list's bytes are read. The key's lists grow with the block (b2l_rounds:
/// 592 chunks at the 160-bit ceiling rung 3, about 1,400 at rung 8), so they get their own bound;
/// the last level keeps [`MAX_STATED_TABLES`].
pub(crate) const MAX_KEY_CHUNKS: usize = 2048;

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

    /// Reads a shape whose lists state at most `max_chunks` chunks each: [`MAX_KEY_CHUNKS`] for
    /// a tier entry's key, [`MAX_STATED_TABLES`] for its last level. `what` names the refusal.
    pub(crate) fn get(r: &mut Reader<'_>, max_chunks: usize, what: &str) -> Result<Self, String> {
        let list = |r: &mut Reader<'_>| -> Result<Vec<u32>, String> {
            let n = get_count(r, max_chunks, what)?;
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
