//! A release catalog of fixed keys. Leaves are sorted by digest, padded on the right,
//! and authenticated by the client-pinned root. Paths are returned in input order.

use std::io::Read;
use std::path::Path;

use crypto::hash::blake2b::Blake2b320;
use digest::Digest;

use super::route2_key::{FixedKeyEntry, KEY_VERSION, MAX_KEY_FILE_BYTES};

pub type CatalogDigest = [u8; 40];

const ENTRY_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/entry/v1\0";
const LEAF_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/leaf/v1\0";
const NODE_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/node/v1\0";
const EMPTY_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/empty/v1\0";
const ROOT_DOMAIN: &[u8] = b"lambda-vm/route2-catalog/root/v1\0";
const PATH_MAGIC: &[u8; 5] = b"R2CP\x01";
const HEADER_BYTES: usize = PATH_MAGIC.len() + 8;
const DIGEST_BYTES: usize = 40;
const MAX_PATH_BYTES: usize = HEADER_BYTES + 32 * DIGEST_BYTES;

pub struct FixedCatalog {
    pub root: CatalogDigest,
    /// One serialized membership path for each entry, in the caller's order.
    pub paths: Vec<Vec<u8>>,
}

fn hash(domain: &[u8], fields: &[&[u8]]) -> CatalogDigest {
    let mut hasher = Blake2b320::new();
    hasher.update(domain);
    for field in fields {
        hasher.update(field);
    }
    hasher.finalize().into()
}

fn entry_leaf(bytes: &[u8]) -> Result<CatalogDigest, String> {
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
            &[KEY_VERSION, entry.compression.code()],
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

/// Authenticate the same bytes the caller will give to the fixed-key loader.
pub fn authenticate_entry(root: &CatalogDigest, entry: &[u8], path: &[u8]) -> Result<(), String> {
    authenticate_leaf(root, entry_leaf(entry)?, path)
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
        let leaves = [[1; 40], [2; 40], [3; 40]];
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
        assert!(authenticate_leaf(&catalog.root, [4; 40], &catalog.paths[0]).is_err());
        assert!(authenticate_leaf(&catalog.root, leaves[0], &wrong_path[..HEADER_BYTES]).is_err());
        assert!(FixedCatalog::from_leaves(vec![leaves[0]; 2]).is_err());

        let singleton = FixedCatalog::from_leaves(vec![leaves[0]]).unwrap();
        assert_eq!(singleton.paths[0].len(), HEADER_BYTES);
        authenticate_leaf(&singleton.root, leaves[0], &singleton.paths[0]).unwrap();
    }
}
