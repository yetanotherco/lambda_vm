//! A release catalog of fixed keys. Leaves are sorted by digest, padded on the right,
//! and authenticated by the client-pinned root. Paths are returned in input order.

use std::io::Read;
use std::path::Path;

use super::route2_key::{FixedKeyEntry, MAX_KEY_FILE_BYTES};

pub type CatalogDigest = [u8; DIGEST_BYTES];
pub const DIGEST_BYTES: usize = multilinear::whir_hash::WHIR_DIGEST_BYTES;

const ENTRY_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/entry/v1\0";
const LEAF_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/leaf/v1\0";
const NODE_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/node/v1\0";
const EMPTY_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/empty/v1\0";
const ROOT_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/root/v1\0";
const PATH_MAGIC: &[u8; 5] = if cfg!(feature = "blake2b-320") {
    b"R2CP\x01"
} else {
    b"R2CP\x02"
};
const HEADER_BYTES: usize = PATH_MAGIC.len() + 8;
const MAX_PATH_BYTES: usize = HEADER_BYTES + 32 * DIGEST_BYTES;

pub struct FixedCatalog {
    pub root: CatalogDigest,
    /// One serialized membership path for each entry, in the caller's order.
    pub paths: Vec<Vec<u8>>,
}

#[cfg(feature = "blake2b-320")]
fn hash(domain: &[u8], fields: &[&[u8]]) -> CatalogDigest {
    use crypto::hash::blake2b::Blake2b320;
    use digest::Digest;

    let mut hasher = Blake2b320::new();
    hasher.update(domain);
    for field in fields {
        hasher.update(field);
    }
    hasher.finalize().into()
}

#[cfg(not(feature = "blake2b-320"))]
fn hash(domain: &[u8], fields: &[&[u8]]) -> CatalogDigest {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(super::route2_key::KEY_SUITE);
    for field in fields {
        hasher.update(field);
    }
    *hasher.finalize().as_bytes()
}

fn entry_leaf(bytes: &[u8]) -> Result<CatalogDigest, String> {
    if !super::route2_fixed::INTEGRATED_FIXED_SUITE {
        return Err("fixed catalogs require a supported fixed-key suite".into());
    }
    if bytes.len() as u64 > MAX_KEY_FILE_BYTES {
        return Err("fixed catalog entry exceeds the fixed-key size limit".into());
    }
    let entry = FixedKeyEntry::from_bytes(bytes)?;
    if entry.to_bytes() != bytes {
        return Err("fixed catalog entry has a noncanonical encoding".into());
    }
    let entry_digest = hash(ENTRY_DOMAIN, &[bytes]);
    Ok(hash(
        LEAF_DOMAIN,
        &[
            &entry_digest,
            &entry.chain_code,
            &entry.elf_digest,
            &[entry.version(), entry.compression.code()],
            &(entry.format_tag.len() as u32).to_le_bytes(),
            &entry.format_tag,
            &(entry.format_full.len() as u32).to_le_bytes(),
            &entry.format_full,
        ],
    ))
}

fn parent(left: &CatalogDigest, right: &CatalogDigest) -> CatalogDigest {
    hash(NODE_DOMAIN, &[left, right])
}

fn root_digest(count: u32, tree: &CatalogDigest) -> CatalogDigest {
    hash(ROOT_DOMAIN, &[&count.to_le_bytes(), tree])
}

fn depth(count: u32) -> usize {
    (u32::BITS - count.saturating_sub(1).leading_zeros()) as usize
}

impl FixedCatalog {
    pub fn build(entries: &[Vec<u8>]) -> Result<Self, String> {
        let leaves = entries
            .iter()
            .map(|bytes| entry_leaf(bytes))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_leaves(leaves)
    }

    fn from_leaves(leaves: Vec<CatalogDigest>) -> Result<Self, String> {
        let count = u32::try_from(leaves.len()).map_err(|_| "too many fixed catalog entries")?;
        if count == 0 {
            return Err("a fixed catalog needs at least one entry".into());
        }
        let mut leaves: Vec<_> = leaves.into_iter().enumerate().collect();
        leaves.sort_unstable_by_key(|&(_, leaf)| leaf);
        if leaves.windows(2).any(|pair| pair[0].1 == pair[1].1) {
            return Err("duplicate fixed catalog entry".into());
        }

        let mut layer: Vec<_> = leaves.iter().map(|&(_, leaf)| leaf).collect();
        let padded_len = layer
            .len()
            .checked_next_power_of_two()
            .ok_or("fixed catalog too large")?;
        layer.resize(padded_len, hash(EMPTY_DOMAIN, &[]));
        let mut paths = vec![Vec::new(); count as usize];
        for (index, &(input, _)) in leaves.iter().enumerate() {
            paths[input].extend_from_slice(PATH_MAGIC);
            paths[input].extend_from_slice(&count.to_le_bytes());
            paths[input].extend_from_slice(&(index as u32).to_le_bytes());
        }
        for height in 0..depth(count) {
            for (index, &(input, _)) in leaves.iter().enumerate() {
                paths[input].extend_from_slice(&layer[(index >> height) ^ 1]);
            }
            layer = layer
                .chunks_exact(2)
                .map(|pair| parent(&pair[0], &pair[1]))
                .collect();
        }
        Ok(Self {
            root: root_digest(count, &layer[0]),
            paths,
        })
    }
}

/// Entry bytes authenticated under a caller-supplied trusted catalog root.
pub struct AuthenticatedEntry<'a>(&'a [u8]);

impl<'a> AuthenticatedEntry<'a> {
    pub(crate) fn bytes(&self) -> &'a [u8] {
        self.0
    }
}

/// Authenticate the same bytes the caller will give to the fixed-key loader.
pub fn authenticate_entry<'a>(
    root: &CatalogDigest,
    entry: &'a [u8],
    path: &[u8],
) -> Result<AuthenticatedEntry<'a>, String> {
    authenticate_leaf(root, entry_leaf(entry)?, path)?;
    Ok(AuthenticatedEntry(entry))
}

fn authenticate_leaf(
    root: &CatalogDigest,
    mut node: CatalogDigest,
    path: &[u8],
) -> Result<(), String> {
    if path.len() < HEADER_BYTES || !path.starts_with(PATH_MAGIC) {
        return Err("invalid fixed catalog path header".into());
    }
    let (magic_and_count, index_bytes) = path[..HEADER_BYTES].split_at(PATH_MAGIC.len() + 4);
    let count = u32::from_le_bytes(magic_and_count[PATH_MAGIC.len()..].try_into().unwrap());
    let mut index = u32::from_le_bytes(index_bytes.try_into().unwrap());
    if index >= count || path.len() != HEADER_BYTES + depth(count) * DIGEST_BYTES {
        return Err("invalid fixed catalog path length or index".into());
    }
    for sibling in path[HEADER_BYTES..].chunks_exact(DIGEST_BYTES) {
        let sibling = sibling.try_into().unwrap();
        node = if index & 1 == 0 {
            parent(&node, sibling)
        } else {
            parent(sibling, &node)
        };
        index >>= 1;
    }
    if root_digest(count, &node) != *root {
        return Err("entry is not authenticated by the fixed catalog root".into());
    }
    Ok(())
}

pub fn read_path(path: &Path) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(MAX_PATH_BYTES as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("fixed catalog path {}: {e}", path.display()))?;
    if bytes.len() > MAX_PATH_BYTES {
        return Err("fixed catalog path exceeds its size limit".into());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_paths_bind_the_leaf_index_and_count() {
        let leaves = [[1; DIGEST_BYTES], [2; DIGEST_BYTES], [3; DIGEST_BYTES]];
        let catalog = FixedCatalog::from_leaves(leaves.to_vec()).unwrap();
        for (leaf, path) in leaves.into_iter().zip(&catalog.paths) {
            authenticate_leaf(&catalog.root, leaf, path).unwrap();
        }
        let reordered = FixedCatalog::from_leaves(leaves.into_iter().rev().collect()).unwrap();
        assert_eq!(catalog.root, reordered.root);
        assert_eq!(catalog.paths[0], reordered.paths[2]);

        let mut wrong_path = catalog.paths[0].clone();
        wrong_path[HEADER_BYTES] ^= 1;
        assert!(authenticate_leaf(&catalog.root, leaves[0], &wrong_path).is_err());
        assert!(authenticate_leaf(&catalog.root, leaves[1], &catalog.paths[0]).is_err());
        assert!(authenticate_leaf(&catalog.root, [4; DIGEST_BYTES], &catalog.paths[0]).is_err());
        assert!(authenticate_leaf(&catalog.root, leaves[0], &wrong_path[..HEADER_BYTES]).is_err());
        assert!(FixedCatalog::from_leaves(vec![leaves[0]; 2]).is_err());

        let singleton = FixedCatalog::from_leaves(vec![leaves[0]]).unwrap();
        assert_eq!(singleton.paths[0].len(), HEADER_BYTES);
        authenticate_leaf(&singleton.root, leaves[0], &singleton.paths[0]).unwrap();
    }

    /// Five entry encodings: the base, then four that each differ from it in one field (the
    /// release stamp, the ELF, the profile, the compression).
    fn entries() -> Vec<Vec<u8>> {
        use crate::lfm::last_level::ProofCompression;
        use crate::lfm::route2_routing::R2Profile;
        let base = crate::lfm::route2_key::tests::entry();
        let mut release = base.clone();
        release.chain_code = [0x5a; 32];
        let mut elf = base.clone();
        elf.elf_digest[0] ^= 1;
        let mut profile = base.clone();
        profile.profile = R2Profile::Overflow;
        let mut compression = base.clone();
        compression.compression = ProofCompression::Five;
        [base, release, elf, profile, compression]
            .iter()
            .map(|e| e.to_bytes())
            .collect()
    }

    /// ★ Fixed-key catalog forgeries (fk-integ refusal lane). A catalog of five real entries (one
    /// base and one each from another release stamp, ELF, profile and compression) authenticates
    /// every entry under its own path. Refused: a swapped entry (each other entry under each path),
    /// an entry the catalog does not hold (the base entry with one key byte changed, and entries
    /// from a catalog of another release), each path with one sibling, count or index byte changed,
    /// a truncated or extended path, and every byte of the root changed. Mutation (scratch,
    /// reverted): a leaf that hashes the bound fields without the whole entry's digest refuses to
    /// build this catalog (the base and the other-profile entries share every bound field, so their
    /// leaves collide): the whole-entry digest is what binds the profile and the key body.
    #[test]
    fn catalog_refuses_swapped_absent_and_foreign_entries_and_altered_paths_and_roots() {
        let entries = entries();
        let catalog = FixedCatalog::build(&entries).unwrap();
        for (entry, path) in entries.iter().zip(&catalog.paths) {
            authenticate_entry(&catalog.root, entry, path).expect("an enrolled entry");
        }
        // A swapped entry: every other enrolled entry under each path.
        for (i, path) in catalog.paths.iter().enumerate() {
            for (j, entry) in entries.iter().enumerate() {
                if i != j {
                    assert!(
                        authenticate_entry(&catalog.root, entry, path).is_err(),
                        "entry {j} under path {i}"
                    );
                }
            }
        }
        // An absent entry: the base with one byte of its key body changed (its recorded last
        // identity), every bound field unchanged; and a catalog of another release's entries.
        let mut body = crate::lfm::route2_key::tests::entry();
        body.last_id[0] ^= 1;
        let body = body.to_bytes();
        for path in &catalog.paths {
            assert!(authenticate_entry(&catalog.root, &body, path).is_err());
        }
        let foreign: Vec<Vec<u8>> = entries
            .iter()
            .map(|bytes| {
                let mut e = crate::lfm::route2_key::FixedKeyEntry::from_bytes(bytes).unwrap();
                e.chain_code[31] ^= 0x80;
                e.to_bytes()
            })
            .collect();
        let other = FixedCatalog::build(&foreign).unwrap();
        assert_ne!(other.root, catalog.root);
        for (entry, path) in foreign.iter().zip(&other.paths) {
            authenticate_entry(&other.root, entry, path).expect("its own catalog");
            for own in &catalog.paths {
                assert!(authenticate_entry(&catalog.root, entry, own).is_err());
            }
            assert!(authenticate_entry(&catalog.root, entry, path).is_err());
        }
        // A noncanonical encoding of an enrolled entry is refused before any hashing.
        let mut long = entries[0].clone();
        long.push(0);
        assert!(authenticate_entry(&catalog.root, &long, &catalog.paths[0]).is_err());
        // A wrong path: every byte flipped in turn, cut by one digest, extended by one.
        for (entry, path) in entries.iter().zip(&catalog.paths) {
            for at in 0..path.len() {
                let mut bad = path.clone();
                bad[at] ^= 1;
                assert!(
                    authenticate_entry(&catalog.root, entry, &bad).is_err(),
                    "path byte {at}"
                );
            }
            let cut = &path[..path.len() - DIGEST_BYTES];
            assert!(authenticate_entry(&catalog.root, entry, cut).is_err());
            let mut ext = path.clone();
            ext.extend_from_slice(&[0; DIGEST_BYTES]);
            assert!(authenticate_entry(&catalog.root, entry, &ext).is_err());
        }
        // An altered root: every byte.
        for at in 0..catalog.root.len() {
            let mut root = catalog.root;
            root[at] ^= 1;
            assert!(authenticate_entry(&root, &entries[0], &catalog.paths[0]).is_err());
        }
    }
}
