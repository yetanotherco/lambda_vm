//! The release files that decide what a design B prover proves (its page orders, its tiers, the
//! wraps it looks up), each by the digest of the bytes this process loaded. The two sides of a
//! cluster session exchange them at connect ([`ReleaseFiles::same_as`]): a worker orders its leaf
//! by its own files, so one started with another file, or with none, would give proofs that are
//! refused on every block.

/// The release files by the environment word that names each, in the wire's order.
const FILES: [(&str, &str); 6] = [
    ("release macros", "LAMBDA_DESIGNB_MACROS"),
    ("K / C and piece bundle", "LAMBDA_DESIGNB_KC_BUNDLE"),
    ("level-1 ROM", "LAMBDA_DESIGNB_KEY"),
    ("one-card tier file", "LAMBDA_DESIGNB_TIERS"),
    ("range tier file", "LAMBDA_DESIGNB_RANGE_TIERS"),
    ("W list", "LAMBDA_DESIGNB_W_LIST"),
];

/// A file's encoding: whether it is given, then its digest (zeros when it is not).
const ENTRY: usize = 33;

/// The release files of one process, in [`FILES`]' order: each one's digest, `None` when it is not
/// given (or this build reads none).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ReleaseFiles([Option<[u8; 32]>; FILES.len()]);

impl ReleaseFiles {
    pub(crate) const BYTES: usize = ENTRY * FILES.len();

    /// This process's files: each is read and parsed here if it was not yet, and its digest is the
    /// one kept with the parsed bytes (no path is read again). A file that does not load is an
    /// error that names it.
    pub(crate) fn loaded() -> Result<Self, String> {
        #[cfg(all(feature = "canon-tiers", not(feature = "blake2b-320")))]
        {
            use super::{cluster_levels, designb_host::verify, designb_tier, kc_bundle};
            let read: [fn() -> Result<Option<[u8; 32]>, String>; FILES.len()] = [
                || Ok(verify::release_macros()?.map(|(_, m)| m.digest)),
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

    /// Whether the peer (`peer`, named by `who`) loaded the same files: an error names every file
    /// that differs and its digest on both sides.
    pub(crate) fn same_as(&self, peer: &Self, who: &str) -> Result<(), String> {
        let short = |digest: &Option<[u8; 32]>| match digest {
            Some(d) => d[..8].iter().map(|b| format!("{b:02x}")).collect(),
            None => "none".to_string(),
        };
        let differ: Vec<String> = FILES
            .iter()
            .zip(self.0.iter().zip(&peer.0))
            .filter(|(_, (mine, theirs))| mine != theirs)
            .map(|((name, env), (mine, theirs))| {
                format!(
                    "the {name} ({env}): the {who} has {}, this process {}",
                    short(theirs),
                    short(mine)
                )
            })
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

    /// Every file is compared, absent and other digests alike, and the refusal names it alone.
    #[test]
    fn a_peer_with_another_release_file_is_refused_by_its_name() {
        for (i, (name, env)) in FILES.iter().enumerate() {
            let mine = with(i, 7);
            let sent = ReleaseFiles::from_bytes(&mine.to_bytes()).unwrap();
            mine.same_as(&sent, "worker").expect("the same files");
            for peer in [with(i, 8), ReleaseFiles::default()] {
                let e = mine.same_as(&peer, "worker").unwrap_err();
                assert!(e.contains(name) && e.contains(env), "{e}");
                assert_eq!(e.matches("LAMBDA_DESIGNB_").count(), 1, "{e}");
                peer.same_as(&mine, "coordinator").unwrap_err();
            }
        }
        let mut bad = with(0, 7).to_bytes();
        bad[0] = 0;
        ReleaseFiles::from_bytes(&bad).expect_err("a digest of no file");
        ReleaseFiles::from_bytes(&bad[1..]).expect_err("another length");
    }
}
