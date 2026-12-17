//! An authenticated solo catalog used to choose a level-1 program for each block.

use super::last_level::ProofCompression;
use super::route2_ceiling::{CeilingTarget, placement};
use super::route2_key::{FixedKeyEntry, tuple_name};
use super::route2_key_catalog::{CatalogDigest, FixedCatalog};
use super::route2_routing::R2Profile;
use super::whir_block::WhirBlockPlan;

/// A proving catalog bound to one guest and requested compression.
pub struct ResidentCatalog {
    elf_digest: super::route2_key::Node,
    compression: ProofCompression,
    entries: Vec<Entry>,
}

struct Entry {
    profile: R2Profile,
    tuple: [u8; 6],
    ceiling: Option<CeilingTarget>,
}

impl ResidentCatalog {
    /// Authenticate the entire entry set under the trusted root before routing.
    pub fn load(
        entries: &[Vec<u8>],
        root: &CatalogDigest,
        elf: &[u8],
        compression: ProofCompression,
        ceilings_only: bool,
    ) -> Result<Self, String> {
        if FixedCatalog::build(entries)?.root != *root {
            return Err("the entries do not match the trusted catalog root".into());
        }
        let elf_digest = crate::statement::elf_digest(elf);
        let mut loaded = Vec::new();
        for bytes in entries {
            let entry = FixedKeyEntry::from_bytes(bytes)?;
            if entry.elf_digest != elf_digest {
                return Err("a catalog entry targets another guest".into());
            }
            let solo = !matches!(entry.profile, R2Profile::Pair | R2Profile::PairSix);
            let matching_compression = entry.compression == compression
                || (compression == ProofCompression::Five
                    && entry.compression == ProofCompression::FiveWide);
            if (ceilings_only && !entry.ceiling)
                || !entry.committed_final()
                || !solo
                || !matching_compression
                || !entry.leaf_cuts.is_empty()
            {
                continue;
            }
            let ceiling = entry
                .ceiling
                .then(|| CeilingTarget::from_entry(&entry))
                .transpose()?;
            loaded.push(Entry {
                profile: entry.profile,
                tuple: entry.tuple,
                ceiling,
            });
        }
        if loaded.is_empty() {
            return Err("the catalog has no solo committed entries for this compression".into());
        }
        // Order compatible ceilings by estimated circuit cost. The fixed front is common.
        loaded.sort_by_key(|entry| {
            const WEIGHTS: [u32; 6] = [140, 95, 264, 95, 291, 0];
            let rows: u32 = entry
                .tuple
                .iter()
                .zip(WEIGHTS)
                .map(|(&n, w)| u32::from(n) * w)
                .sum();
            (entry.ceiling.is_some(), rows, entry.tuple)
        });
        Ok(Self {
            elf_digest,
            compression,
            entries: loaded,
        })
    }

    pub(crate) fn check_context(
        &self,
        elf: &[u8],
        compression: ProofCompression,
    ) -> Result<(), String> {
        if self.elf_digest != crate::statement::elf_digest(elf) || self.compression != compression {
            return Err("the proving catalog is bound to another guest or compression".into());
        }
        Ok(())
    }

    pub(crate) fn select(&self, plan: &WhirBlockPlan) -> Result<Choice<'_>, String> {
        let classes = plan.r2_classes().ok_or("the block has no fixed route")?;
        let tuple = super::route2_descriptor::tuple_of(classes)?;
        let selected = self.entries.iter().find(|entry| {
            entry.profile == plan.r2_profile()
                && match &entry.ceiling {
                    Some(target) => placement(classes, target.classes()).is_ok(),
                    None => entry.tuple == tuple,
                }
        });
        let entry = selected.ok_or_else(|| {
            format!(
                "no catalog route for {:?} {}; pieces enrollment required",
                plan.r2_profile(),
                tuple_name(&tuple)
            )
        })?;
        Ok(Choice {
            profile: entry.profile,
            tuple: entry.tuple,
            ceiling: entry.ceiling.as_ref(),
        })
    }
}

pub(crate) struct Choice<'a> {
    profile: R2Profile,
    tuple: [u8; 6],
    pub(crate) ceiling: Option<&'a CeilingTarget>,
}

impl Choice<'_> {
    pub(crate) fn report(&self) {
        let route = if self.ceiling.is_some() {
            "masked"
        } else {
            "exact"
        };
        eprintln!(
            "CATALOG ROUTE {route} {:?} {}",
            self.profile,
            tuple_name(&self.tuple)
        );
    }
}
