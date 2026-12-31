//! What a prove of a run would state and what its package holds for it, with nothing proved: the
//! prover's half of `cli plan-check`.
//!
//! [`Planner::plan`] runs the program and takes the prove's own steps up to its commitments:
//! 1. the statement as a package is sized by it ([`estimate::counted_block`]);
//! 2. the statement the prove packs, and its prepared roots
//!    ([`packed_statement`](crate::block_whir::packed_statement));
//! 3. level 1's plan and program from that statement, and its plan from the package's key alone;
//! 4. the templates of level 1 that the package's files hold; its verifier derives the others;
//! 5. level 1's tier in the package's file.
//!
//! It ends in a file for the package's own verifier ([`Plan::file`]): a published proof with that
//! statement, points of the right shape and NO last proof. The verifier derives everything it
//! derives for a proof and refuses the file at the first byte of the last proof
//! ([`end_of_derivation`]); a refusal anywhere before is one a real proof of the run would meet.
//!
//! A refusal is collected, never passed over: each step runs under its own guard, and a later step runs
//! on what the earlier ones gave.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use super::*;
use crate::block_whir::{BlockFormat, GROUP_CAP_REFUSAL, PreparedRoots};
use crate::lfm::compiler::NUM_CHIPS;
use crate::lfm::designb_tier::{TierNeeds, level1_tier, release_tiers, tier_bytes, tier_rows};
use crate::lfm::l1_key::LastShape;
use crate::lfm::last_level::{
    BLOCK_WIRE_CODE, LAST_FILE_MAGIC, block_file_version, put_group_point_sets,
};
use crate::lfm::levels::{
    level_plan_with, level1_needs, level1_plan, level1_program, level1_shape_for_tiers,
};
use crate::lfm::verifier_key::KeyMode;
use crate::lfm::whir_block::{PartsOf, PreparedRootsFrom, WhirBlockPlan};
use crate::lfm::wlfm::{ProgramRows, WlfmArtifacts, group_point_shape};
use crate::tables::types::FEE;

/// A package as a prover without a card plans under it. The package is read, not bound: only a
/// binding holds it to a build's stamp, and the verifier that reads [`Plan::file`] binds it.
pub struct Planner {
    program: ProgramKey,
    key: VerifierKey,
    elf: Vec<u8>,
    parsed: Elf,
    /// The ids of the ROM's bodies, and of the program's own.
    held: [std::collections::HashSet<u128>; 2],
}

/// A step that refused, and what it said.
#[derive(Clone, Debug)]
pub struct Refusal {
    pub step: &'static str,
    pub said: String,
}

/// Level 1's tier under the package.
#[derive(Clone, Copy, Debug)]
pub struct TierFound {
    /// The rows of the run's own tier, and of the entry taken.
    pub own_rows: u64,
    pub entry_rows: u64,
    /// The file has the run's own tier.
    pub exact: bool,
}

/// The groups of tables an entry holds rows for, in its order: the instruction chips, then the lean
/// families.
pub const GROUPS: [&str; 16] = [
    "const",
    "balu",
    "xalu",
    "select",
    "bitdec",
    "lanes",
    "hint",
    "public",
    "range",
    "rounds",
    "heads",
    "muxes",
    "caps",
    "cap reads",
    "blake2b rounds",
    "blake2b heads",
];

/// The groups of `needs` that entry `t` has no room for, each with its need over the room. `None` for an
/// entry of another round form or count of groups, which no rows would fit.
fn over(needs: &TierNeeds, t: &LastShape) -> Option<Vec<(&'static str, f64)>> {
    if t.rounds != needs.rounds || t.lfm_chunks.len() != needs.lfm.len() {
        return None;
    }
    let room = t.lfm_chunks.iter().chain(&t.b3l);
    let room = room.map(|c| c.iter().map(|&n| u64::from(n)).sum::<u64>());
    let each = needs.lfm.iter().chain(&needs.lean).zip(room).zip(GROUPS);
    Some(
        each.filter(|((need, room), _)| *need > room)
            .map(|((need, room), name)| (name, *need as f64 / room as f64))
            .collect(),
    )
}

/// What [`Planner::plan`] found.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub cycles: usize,
    pub tables: usize,
    pub groups: usize,
    pub runtime_pages: u64,
    /// The counted tables by kind: how many, and their rows in all.
    pub kinds: std::collections::BTreeMap<String, (usize, u64)>,
    /// Level 1's rows by chip: the emitted program's, and the count pass's under the package's key.
    pub rows: Option<[usize; NUM_CHIPS]>,
    pub counted_rows: Option<[usize; NUM_CHIPS]>,
    pub tier: Option<TierFound>,
    /// The rows a covering entry must hold, by [`GROUPS`].
    pub needs: Option<[u64; GROUPS.len()]>,
    /// Where no entry covers: how far each group is above the entry it is least above, need over room.
    pub over: Vec<(&'static str, f64)>,
    /// Level 1's templates: needed, in the ROM, among the program's own.
    pub bodies: Option<[usize; 3]>,
    /// The statement ids of the count, of the prove's packing and of the plan under the package's key.
    pub ids: [Option<String>; 3],
    pub refusals: Vec<Refusal>,
    /// What the package-time count said of a run it can not count and the prove packs: no refusal of a
    /// proof. The run's cycles and tables by kind are the count's, and unknown then.
    pub count_refused: Option<String>,
    /// Where two plans differ, the first place of each comparison.
    pub differ: Vec<String>,
    /// The published file with no last proof.
    pub file: Option<Vec<u8>>,
    /// Seconds by step.
    pub seconds: Vec<(&'static str, f64)>,
}

/// How the verifier's refusal of [`Plan::file`] ends when it derived all it derives before the last
/// proof: the decoder's words at the proof's first byte.
pub fn end_of_derivation() -> String {
    Reader::new(&[]).take(4).expect_err("no byte is there")
}

impl Plan {
    /// `f`'s result, or its refusal (a panic is one) kept under `step`.
    fn step<T>(&mut self, step: &'static str, f: impl FnOnce() -> Result<T, String>) -> Option<T> {
        let t = Instant::now();
        let done = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|panic| {
            let said = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied());
            Err(format!("panicked: {}", said.unwrap_or("no message")))
        });
        self.seconds.push((step, t.elapsed().as_secs_f64()));
        done.map_err(|said| self.refusals.push(Refusal { step, said }))
            .ok()
    }
}

/// The first field two statements differ in.
fn difference(a: &OwnedBlockStatement, b: &OwnedBlockStatement) -> Option<String> {
    let at = |name: &str, a: String, b: String| (a != b).then(|| format!("{name}: {a} / {b}"));
    let first = |name: &str, a: &[String], b: &[String]| {
        if a.len() != b.len() {
            return Some(format!("{name}: {} / {} entries", a.len(), b.len()));
        }
        let i = (0..a.len()).find(|&i| a[i] != b[i])?;
        Some(format!("{name}[{i}]: {} / {}", a[i], b[i]))
    };
    let each = |v: &mut dyn Iterator<Item = String>| v.collect::<Vec<_>>();
    let pages = |s: &OwnedBlockStatement| {
        each(
            &mut s
                .runtime_page_ranges
                .iter()
                .map(|r| format!("{:#x}+{}", r.base, r.count)),
        )
    };
    let heights = |s: &OwnedBlockStatement| each(&mut s.table_num_vars.iter().map(u8::to_string));
    let groups = |s: &OwnedBlockStatement| each(&mut s.groups.iter().map(|g| format!("{g:?}")));
    let counts = |s: &OwnedBlockStatement| format!("{:?}", s.table_counts);
    at("table counts", counts(a), counts(b))
        .or_else(|| {
            let words = |s: &OwnedBlockStatement| {
                format!(
                    "{:?} {:?} {:?}",
                    s.fused_memory, s.word_memory, s.call_tables
                )
            };
            at("memory and call tables", words(a), words(b))
        })
        .or_else(|| first("table heights", &heights(a), &heights(b)))
        .or_else(|| first("runtime pages", &pages(a), &pages(b)))
        .or_else(|| {
            at(
                "private pages",
                a.num_private_input_pages.to_string(),
                b.num_private_input_pages.to_string(),
            )
        })
        .or_else(|| at("output", hex(&a.public_output), hex(&b.public_output)))
        .or_else(|| first("groups", &groups(a), &groups(b)))
}

impl Planner {
    /// Reads `package`: its key, and its files under the key's pins. The process takes the package's tier
    /// file, macro library and prover's bundle as its own, so one process plans for one package.
    pub fn open(package: &Path) -> Result<Self, String> {
        bound_files::none_yet()?;
        let program = ProgramKey::from_bytes(&read(&package.join("program.key"))?)?;
        program.vm.of_this_vm()?;
        let elf = read(&package.join("guest.elf"))?;
        let key = program.joined(false)?;
        key.check(&elf)?;
        let file = |name: &str| package.join("files").join(name);
        let tiers = read(&file(NAMES[TIERS]))?;
        if key.designb_tiers() != Some(TierFile::digest(&tiers)) {
            return Err("the tier file is not the one the program key pins: refused".into());
        }
        one_card_tiers(&tiers, program.compression)?;
        let ids = |path: PathBuf, pin: Option<super::KeyDigest>| {
            let index = host::rom_index(&read(&path)?)?;
            match pin == Some(index.digest) {
                true => Ok(index.bodies.into_iter().map(|b| b.0).collect()),
                false => Err(format!(
                    "{}: not the file the program key pins: refused",
                    path.display()
                )),
            }
        };
        let own = match program.own_bodies {
            Some(pin) => ids(file(OWN_BODIES), Some(pin))?,
            None => Default::default(),
        };
        let held = [ids(file(NAMES[ROM]), key.designb_rom())?, own];
        let parsed = Elf::load(&elf).map_err(|e| format!("ELF: {e}"))?;
        let macros = file(NAMES[MACROS]);
        let top = sched2::MacroTop::of_bytes(read(&macros)?)?;
        if key.designb_macros() != Some(top.digest) {
            return Err("the macro library is not the one the program key pins: refused".into());
        }
        // Level 1 is paged by the prover's bundle, which only the build it was made for reads. Its rows
        // and its templates are the same without it.
        let bundle = file(PROVER_BUNDLE);
        let bundled = program.vm.held(true).is_ok() && program.prover_bundle.is_some();
        if bundled && Some(super::key_digest(&read(&bundle)?)) != program.prover_bundle {
            return Err("the prover's bundle is not the one the program key pins: refused".into());
        }
        if !bundled {
            eprintln!(
                "PLAN CHECK: the package's prover is another build: its bundle is not read, and level \
                 1's page order is not the one it proves"
            );
        }
        // SAFETY: a plan's command opens its package before it starts a thread.
        unsafe {
            std::env::set_var(FILES[TIERS].1, file(NAMES[TIERS]));
            std::env::set_var(FILES[MACROS].1, &macros);
            if bundled {
                std::env::set_var(FILES[BUNDLE].1, &bundle);
            }
        }
        release_tiers()?.ok_or("the package's tier file was not taken")?;
        // The file is read a second time there: held to the key's pin as a verifier holds it.
        crate::lfm::designb_tier::check_tiers_pin(Some(&key))?;
        Ok(Self {
            program,
            key,
            elf,
            parsed,
            held,
        })
    }

    /// The application the package is made for: what a verify of its proofs has to be told.
    pub fn app(&self) -> App {
        self.program.app
    }

    /// The program key's digest ([`ProgramKey::digest`]).
    pub fn key(&self) -> super::KeyDigest {
        self.program.digest()
    }

    /// A verifier's plan of `statement` under the package's key, which builds no prepared column.
    fn keyed(&self, statement: &OwnedBlockStatement) -> Result<WhirBlockPlan, String> {
        let format = BlockFormat::DEFAULT;
        level_plan_with(
            self.elf.as_slice().into(),
            &crate::lfm::proof::block_base_options_under(&format.zf),
            &format,
            statement.view(),
            PreparedRootsFrom::Verifier(KeyMode::Strict(&self.key)),
            Some(crate::lfm::merkle_cap::CapMux::Packed),
            false,
        )
    }

    /// Plans the run on `input`. With `counted`, from the package-time count alone: the prove's packing and
    /// level 1's program are left out, and nothing says the prove packs what was counted.
    pub fn plan(&self, input: &[u8], counted: bool) -> Plan {
        let count_alone = counted;
        let mut out = Plan::default();
        let counted = out.step("count", || {
            estimate::counted_block(&self.parsed, input.to_vec()).map_err(|e| e.to_string())
        });
        let counted = counted.map(|(layout, statement)| {
            out.cycles = layout.cycles;
            for table in &layout.tables {
                let kind = table.name.split('[').next().unwrap_or(&table.name);
                let (tables, rows) = out.kinds.entry(kind.into()).or_default();
                *tables += 1;
                *rows += table.padded_rows as u64;
            }
            statement
        });
        let packed = match count_alone {
            true => None,
            false => out.step("pack", || {
                let (format, opts, options) = crate::lfm::levels::default_block_base()?;
                packed_statement(self.elf.as_slice().into(), input, &opts, &format, &options)
                    .map_err(|e| e.to_string())
            }),
        };
        if let (Some(a), Some((b, _))) = (&counted, &packed)
            && let Some(what) = difference(a, b)
        {
            out.differ.push(format!("count / prove: {what}"));
        }
        // A run past the cap on groups as counted, or whose call tables leave the slot plan, which the
        // prove packs another way: no proof of it is refused for that. Every other failure of the count is one of the run.
        let past = |r: &Refusal| r.step == "count" && r.said.contains(GROUP_CAP_REFUSAL);
        if let Some(i) = out.refusals.iter().position(past) {
            match &packed {
                Some(_) => out.count_refused = Some(out.refusals.remove(i).said),
                None if count_alone => out.refusals[i].said.push_str(
                    ". This is the count alone, and a prove packs such a run another way: plan it \
                     without --counted",
                ),
                None => {}
            }
        }
        // The statement a proof would make; without one, what the count gives.
        let (statement, roots) = match (packed, &counted) {
            (Some((statement, roots)), _) => (statement, Some(roots)),
            (None, Some(counted)) => (counted.clone(), None),
            (None, None) => return out,
        };
        out.tables = statement.table_num_vars.len();
        out.groups = statement.groups.len();
        out.runtime_pages = statement.runtime_page_ranges.iter().map(|r| r.count).sum();
        out.step("output", || self.program.takes(&statement.public_output));

        let keyed = out.step("plan under the key", || self.keyed(&statement));
        out.ids[2] = keyed.as_ref().map(|p| hex(p.id()));
        let proved = roots.and_then(|roots| {
            out.step("the prover's plan", || self.prover_plan(&statement, &roots))
        });
        out.ids[1] = proved.as_ref().map(|p| hex(p.id()));
        match counted {
            // Equal in every field: one statement, one id.
            Some(counted) if difference(&counted, &statement).is_none() => {
                out.ids[0] = out.ids[1].clone().or(out.ids[2].clone());
            }
            Some(counted) => {
                let plan = out.step("the count under the key", || self.keyed(&counted));
                out.ids[0] = plan.map(|p| hex(p.id()));
            }
            None => {}
        }
        if let (Some(a), Some(b)) = (&proved, &keyed) {
            let of = |p: &WhirBlockPlan| -> Vec<_> {
                let one = p.prepared().iter();
                one.map(|s| (s.group, s.tables.clone(), s.roots.clone()))
                    .collect()
            };
            if of(a) != of(b) {
                out.differ.push("prove / key: the prepared stacks".into());
            }
        }
        if let Some(plan) = &keyed {
            out.counted_rows = out.step("count of level 1", || {
                let workers = rayon::current_num_threads();
                let counts = plan.count_parts(PartsOf::Closed, workers)?;
                let lean = plan.closed_block_builder().b3_lean();
                Ok(crate::lfm::pieces::plan_pieces(&counts, lean)?.totals)
            });
        }
        let Some(plan) = proved.as_ref().or(keyed.as_ref()) else {
            return out;
        };
        if !count_alone {
            out.rows = out.step("level 1's program", || {
                let program = level1_program(plan)?.0;
                crate::lfm::designb_host::join_v3_checks()?;
                Ok(ProgramRows::of(&program).real)
            });
        }
        if let (Some(a), Some(b)) = (out.rows, out.counted_rows)
            && a != b
        {
            out.differ
                .push(format!("program / count: level 1's rows {a:?} / {b:?}"));
        }
        if let Some(needed) = out.step("level 1's bodies", || host::derived_bodies(plan)) {
            let of = |ids: &std::collections::HashSet<u128>| {
                needed.keys().filter(|h| ids.contains(h)).count()
            };
            out.bodies = Some([needed.len(), of(&self.held[0]), of(&self.held[1])]);
        }
        let Some(rows) = out.rows.or(out.counted_rows) else {
            return out;
        };
        let compression = self.program.compression;
        let own = out.step("level 1's own tier", || {
            crate::lfm::levels::on_own_tiers(|| level1_shape_for_tiers(plan, rows, compression))
        });
        let found = out.step("tier", || level1_shape_for_tiers(plan, rows, compression));
        if let (Some((_, own)), Some((_, found))) = (&own, &found) {
            let [own, found] = [own, found].map(|b| level1_tier(&b.artifacts));
            out.tier = Some(TierFound {
                own_rows: tier_rows(&own),
                entry_rows: tier_rows(&found),
                exact: tier_bytes(&own) == tier_bytes(&found),
            });
        }
        let needs = out.step("level 1's needs", || level1_needs(plan, rows, compression));
        if let Some(needs) = needs {
            let all: Vec<u64> = needs.lfm.iter().chain(&needs.lean).copied().collect();
            out.needs = all.try_into().ok();
            if let (None, Ok(Some(file))) = (&found, release_tiers()) {
                let worst = |o: &Vec<(&str, f64)>| o.iter().map(|o| o.1).fold(0.0, f64::max);
                let each = file.entries.iter().filter_map(|e| over(&needs, &e.l1));
                let least = each.min_by(|a, b| worst(a).total_cmp(&worst(b)));
                out.over = least.unwrap_or_default();
            }
        }
        if let Some((_, build)) = found.or(own) {
            out.file = out.step("the file", || {
                unproved_file(&statement, &build.artifacts, compression)
            });
        }
        out
    }

    /// Level 1's plan as the prove makes it, from its own prepared roots.
    fn prover_plan(
        &self,
        statement: &OwnedBlockStatement,
        roots: &[PreparedRoots],
    ) -> Result<WhirBlockPlan, String> {
        let format = BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = self.elf.as_slice();
        level1_plan(elf.into(), &opts, &format, statement.view(), roots)
    }
}

/// The published file of `statement` whose level 1 is `level1`, with a point for each of its groups and
/// no byte of a last proof.
fn unproved_file(
    statement: &OwnedBlockStatement,
    level1: &WlfmArtifacts,
    compression: ProofCompression,
) -> Result<Vec<u8>, String> {
    let points: Vec<Vec<FEE>> = group_point_shape(level1)?
        .iter()
        .enumerate()
        .map(|(g, heights)| {
            let most = heights.iter().copied().max().unwrap_or_default();
            // Any point does; no two coordinates alike.
            (0..most)
                .map(|i| FEE::from(((g as u64 + 1) << 32) + 7919 * (i as u64 + 1)))
                .collect()
        })
        .collect();
    let mut last = LAST_FILE_MAGIC.to_vec();
    last.extend([
        block_file_version(compression),
        compression.code(),
        BLOCK_WIRE_CODE,
    ]);
    put_group_point_sets(&mut last, &[points])?;
    BlockLevelsFile {
        statement: statement.clone(),
        last_level: last,
    }
    .to_published_bytes(compression)
}

/// The refusals of a package's statement by kind: words of each one's message, the words that open it in
/// its source, and that source.
const SITES: [(&str, [&str; 2], &str, &str); 9] = [
    (
        "tier",
        ["no entry covers its rows", "and no entry covers its rows"],
        "lfm/levels.rs",
        include_str!("levels.rs"),
    ),
    (
        "tier",
        [
            "LFM groups, the tier rule's",
            "program of {} LFM groups, the tier rule's",
        ],
        "lfm/levels.rs",
        include_str!("levels.rs"),
    ),
    (
        "body",
        [
            "templates the release key",
            "level 1 has {} templates the release key",
        ],
        "lfm/designb_host/verify.rs",
        include_str!("designb_host/verify.rs"),
    ),
    (
        "record",
        [
            "a macro or bundle record names",
            "verify: a macro or bundle record names the template",
        ],
        "lfm/designb_host/verify.rs",
        include_str!("designb_host/verify.rs"),
    ),
    (
        "prepared stack",
        [
            "is not in the release key",
            "the prepared stack [{}] (shapes {shapes:?}) is not in the release key",
        ],
        "lfm/whir_block.rs",
        include_str!("whir_block.rs"),
    ),
    (
        "group cap",
        [
            "groups; this one reached",
            "a block takes at most {} groups; this one reached",
        ],
        "block_whir.rs",
        include_str!("../block_whir.rs"),
    ),
    (
        "output",
        [
            "public bytes, the program's package",
            "the proof states {n} public bytes, the program's package",
        ],
        "lfm/program_key.rs",
        include_str!("program_key.rs"),
    ),
    (
        "file with no last proof",
        [
            "more were wanted",
            "the encoding ends at byte {} and {n} more were wanted",
        ],
        "lfm/wire.rs",
        include_str!("wire.rs"),
    ),
    (
        "package",
        [
            "a package made for another build's",
            "a package made for another build's VM key (its {what}",
        ],
        "lfm/program_key.rs",
        include_str!("program_key.rs"),
    ),
];

/// The kind of the refusal `said` and the place in this build's source that words it; `None` for one
/// not listed.
pub fn site(said: &str) -> Option<(&'static str, String)> {
    let (kind, [_, opens], file, text) = SITES.iter().find(|s| said.contains(s.1[0]))?;
    let at = text.lines().position(|line| line.contains(opens))?;
    Some((kind, format!("prover/src/{file}:{}", at + 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tool, no assertion: for each statement of `PCF_SPECS`, one a `;`, a file for a package's
    /// verifier in `PCF_OUT`, with that statement and no last proof. `mixed groups tables height seed`
    /// ([`designb::mixed_statement`]) or a list of tables ([`designb::listed_statement`]). Its tier is
    /// taken from the tier file the environment names. A line a file: `FILE name (chains, polynomials,
    /// tables) [level 1's rows] tier rows bodies: number, bytes`.
    #[test]
    #[ignore = "a tool: writes files"]
    fn files_of_statements() {
        use crate::lfm::designb_host::tests as designb;
        let elf: &[u8] = include_bytes!("testdata/basic-program.elf");
        let key = VerifierKey::from_elf(elf).unwrap();
        let format = BlockFormat::DEFAULT;
        let var = |name: &str| std::env::var(name).expect("given");
        let out = PathBuf::from(var("PCF_OUT"));
        for (i, spec) in var("PCF_SPECS").split(';').enumerate() {
            let made = || -> Result<String, String> {
                let words: Vec<&str> = spec.split_whitespace().collect();
                let n = |i: usize| words[i].parse::<usize>().expect("a number");
                let statement = match words[0] {
                    "mixed" => designb::mixed_statement(elf, (n(1), n(2), n(3)), n(4) as u64)?,
                    _ => designb::listed_statement(elf, spec)?,
                };
                let plan = level_plan_with(
                    elf.into(),
                    &crate::lfm::proof::block_base_options_under(&format.zf),
                    &format,
                    statement.view(),
                    PreparedRootsFrom::Verifier(KeyMode::Strict(&key)),
                    Some(crate::lfm::merkle_cap::CapMux::Packed),
                    false,
                )?;
                let counts = plan.count_parts(PartsOf::Closed, rayon::current_num_threads())?;
                let lean = plan.closed_block_builder().b3_lean();
                let rows = crate::lfm::pieces::plan_pieces(&counts, lean)?.totals;
                let bodies = host::derived_bodies(&plan)?;
                let bytes: usize = bodies
                    .values()
                    .map(|b| host::named_body_bytes(b, ("", 0)).len())
                    .sum();
                // Above every entry, the file has the points of the largest: the verifier refuses the
                // statement for its tier, after what it does before that.
                let level = ProofCompression::Four;
                let (_, build) = level1_shape_for_tiers(&plan, rows, level)
                    .or_else(|_| level1_shape_for_tiers(&plan, ladder::MOST_ROWS, level))?;
                let file = unproved_file(&statement, &build.artifacts, ProofCompression::Four)?;
                write(&out.join(format!("{i}.proof")), &file)?;
                let tier = tier_rows(&level1_tier(&build.artifacts));
                let size = plan.size();
                Ok(format!(
                    "{size:?} {rows:?} tier {tier} bodies {} {bytes}",
                    bodies.len()
                ))
            };
            match made() {
                Ok(line) => println!("FILE {i}.proof {line} {spec}"),
                Err(e) => println!("NOFILE {i} {spec}: {}", &e[..e.len().min(400)]),
            }
        }
    }

    /// Each listed refusal is still worded in its source.
    #[test]
    fn every_listed_refusal_has_a_place() {
        for (kind, [words, _], file, _) in SITES {
            let (found, at) =
                site(words).unwrap_or_else(|| panic!("{words}: in no line of {file}"));
            assert_eq!(found, kind, "{words}");
            assert!(at.starts_with(&format!("prover/src/{file}:")), "{at}");
        }
        assert_eq!(site("another"), None);
        let (end, _) = site(&end_of_derivation()).expect("the end of a planned file");
        assert_eq!(end, "file with no last proof");
    }
}
