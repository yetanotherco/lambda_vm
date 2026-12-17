//! Scratch driver for the 160-bit one-final experiment.

use std::io::BufRead;
use std::path::Path;

use multilinear::whir_commit::Commitment;

use super::*;
use crate::block_whir::{BlockFormat, OwnedBlockStatement};
use crate::lfm::compiler::NUM_CHIPS;
use crate::lfm::levels_file::{BlockLevelsFile, read_published_bounded};
use crate::lfm::route2_admit::{Desc, Enforce, EnforceLate, admit, admit_late};
use crate::lfm::route2_catalog::Entry;
use crate::lfm::route2_key::PrevShape;
use crate::lfm::wire::{Reader, TightShape};
use crate::lfm::wlfm::{self, ProgramRows, wlfm_shape};
use crate::lfm::wlfm_leg::leg_entry_of;
use executor::ethrex_output::EthrexOutput;

const COMPRESSION: ProofCompression = ProofCompression::Five;
const SUITE: BlockFormat = BlockFormat::DEFAULT;

struct Enrollment {
    catalog: RowCatalog,
    prev: PrevShape,
    prev_entry: Entry,
    last_id: Commitment,
    depth: usize,
    compression: ProofCompression,
}

impl Enrollment {
    fn encode(&self) -> Result<Vec<u8>, String> {
        let mut bytes = b"R2P2\x01".to_vec();
        for rows in self.catalog.capacity {
            let rows = u32::try_from(rows).map_err(|_| "catalog capacity exceeds u32")?;
            bytes.extend(rows.to_le_bytes());
        }
        for e in self.catalog.entries.iter().chain([&self.prev_entry]) {
            bytes.extend(e.id);
            bytes.push(u8::try_from(e.roots.len()).map_err(|_| "too many roots")?);
            for root in &e.roots {
                bytes.extend(root);
            }
        }
        bytes.extend(self.last_id);
        bytes.push(self.depth as u8);
        bytes.push(self.compression.code());
        self.prev.put(&mut bytes);
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut reader = Reader::new(bytes);
        if reader.take(5)? != b"R2P2\x01" {
            return Err("wrong enrollment header".into());
        }
        let mut capacity = [0; NUM_CHIPS];
        for rows in &mut capacity {
            let raw = reader.take(4)?.try_into().expect("four bytes");
            *rows = u32::from_le_bytes(raw) as usize;
        }
        let mut entry = || -> Result<Entry, String> {
            let id = digest(&mut reader)?;
            let n = reader.take(1)?[0];
            let roots = (0..n)
                .map(|_| digest(&mut reader))
                .collect::<Result<_, _>>()?;
            Ok(Entry { id, roots })
        };
        let entries = [entry()?, entry()?];
        let prev_entry = entry()?;
        let last_id = digest(&mut reader)?;
        let depth = reader.take(1)?[0] as usize;
        let compression = ProofCompression::from_fixed_compression_code(reader.take(1)?[0])?;
        let prev = PrevShape::get(&mut reader)?;
        if reader.left() != 0
            || !(3..=MAX_LEVELS).contains(&depth)
            || compression.requested() != COMPRESSION
        {
            return Err("invalid one-final enrollment".into());
        }
        Ok(Self {
            catalog: RowCatalog::new(capacity, entries),
            prev,
            prev_entry,
            last_id,
            depth,
            compression,
        })
    }
}

fn digest(reader: &mut Reader<'_>) -> Result<Commitment, String> {
    let size = multilinear::whir_hash::WHIR_DIGEST_BYTES;
    Ok(reader.take(size)?.try_into().expect("one node"))
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        write!(hex, "{byte:02x}").expect("write to String");
    }
    hex
}

fn read_enrollment() -> Result<Enrollment, String> {
    let line = std::io::stdin()
        .lock()
        .lines()
        .next()
        .ok_or("expected trusted enrollment on stdin")?
        .map_err(|e| e.to_string())?;
    if !line.is_ascii() || !line.len().is_multiple_of(2) || line.len() > 65536 {
        return Err("invalid one-final enrollment encoding".into());
    }
    let bytes: Vec<_> = (0..line.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&line[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    Enrollment::decode(&bytes)
}

fn rows(a: &WlfmArtifacts) -> usize {
    a.table_num_vars.iter().map(|&v| 1usize << v).sum()
}

fn compile_leaf(
    elf: &[u8],
    statement: &OwnedBlockStatement,
) -> Result<(WhirBlockPlan, LfmProgram), String> {
    let opts = super::super::proof::block_base_options_under(&SUITE.zf);
    let plan = level_plan_with(
        elf.into(),
        &opts,
        &SUITE,
        statement.view(),
        PreparedRootsFrom::KeyBuild,
        None,
        false,
    )?;
    fixed_plan_decision(&plan, statement.view())?;
    if plan.r2_profile() != super::super::route2_routing::R2Profile::Tight {
        return Err("the PoC enrolls only tight solo statements".into());
    }
    let (program, _, _) = plan.closed_block_program_marked_timed(true)?;
    fixed_level1_admitted(&program)?;
    Ok((plan, program))
}

fn enroll(elf: &[u8], files: [&str; 2]) -> Result<Enrollment, String> {
    let read_statement = |path| -> Result<OwnedBlockStatement, String> {
        let bytes = read_proof(path)?;
        let (_, file) = BlockLevelsFile::from_fixed_published(&bytes, None)?;
        Ok(file.statement)
    };
    let (p1, mut l1) = compile_leaf(elf, &read_statement(files[0])?)?;
    let (p2, mut l2) = compile_leaf(elf, &read_statement(files[1])?)?;
    let r1 = ProgramRows::of(&l1);
    let r2 = ProgramRows::of(&l2);
    if level_rounds(&p1) != level_rounds(&p2)
        || p1.top_layout().total() != p2.top_layout().total()
        || p1.cap_mux() != p2.cap_mux()
    {
        return Err("the level-1 candidates have different verifier parameters".into());
    }
    let capacity = std::array::from_fn(|i| r1.real[i].max(r2.real[i]));
    l1.row_capacity = Some(capacity);
    l2.row_capacity = Some(capacity);
    let stop = COMPRESSION.stop();
    let last = COMPRESSION.last();
    let kind = ChainKind::FixedClosing;
    for (i, (before, program)) in [(r1, &l1), (r2, &l2)].into_iter().enumerate() {
        let levers = levers_bound(last, kind, 1, false);
        let shape = |r| {
            wlfm_shape(
                r,
                level_rate(),
                &levers,
                level_rounds(&p1),
                wlfm::chunk_log(),
            )
        };
        let count = |s: wlfm::WlfmShape| -> usize { s.tables.iter().map(|t| t.padded).sum() };
        let natural = count(shape(&before)?);
        let padded = count(shape(&ProgramRows::of(program))?);
        eprintln!(
            "ONE FINAL leaf {} natural_rows {natural} padded_rows {padded}",
            i + 1
        );
    }
    let prep = |program: LfmProgram, plan: &WhirBlockPlan| {
        let pre = prepare_as_level_bound(stop, 1, last, kind, |rate, levers| {
            prepare_level_packs_as(&program, rate, levers, level_rounds(plan), false, false)
        })?;
        drop(program);
        commit_level(pre, 1)
    };
    let mut b1 = prep(l1, &p1)?;
    let child1 = child_of_build(&p1, &b1, 1);
    b1.release_prover_half();
    drop(b1);
    let mut b2 = prep(l2, &p2)?;
    let child2 = child_of_build(&p2, &b2, 1);
    b2.release_prover_half();
    drop(b2);
    if PrevShape::of(&child1.artifacts, child1.num_public_words, child1.cap_mux)
        != PrevShape::of(&child2.artifacts, child2.num_public_words, child2.cap_mux)
        || child1.artifacts.sizes != child2.artifacts.sizes
    {
        return Err("the padded children have different recursion shapes".into());
    }
    let entries = [
        leg_entry_of(&child1.artifacts),
        leg_entry_of(&child2.artifacts),
    ];
    if entries[0].id == entries[1].id {
        return Err("expected two different enrolled level-1 programs".into());
    }
    let catalog = RowCatalog::new(capacity, entries);
    let leg = catalog.leg();
    eprintln!(
        "ONE FINAL catalog depth {} root {}",
        leg.depth,
        hex(&leg.r1)
    );
    let mut child = child1;
    for index in 2..=MAX_LEVELS {
        let binding = (index == 2).then_some(&leg);
        let (program, pre, _) = prepare_next(child.clone(), stop, index, last, false, binding)?;
        drop(program);
        let mut build = commit_level(pre, index)?;
        build.release_prover_half();
        eprintln!(
            "ONE FINAL enroll level {index} rows {} groups {} id {}",
            rows(&build.artifacts),
            build.artifacts.sizes.len(),
            hex(&build.artifacts.program_id)
        );
        if !level_more(stop, index, &build) {
            return Ok(Enrollment {
                catalog,
                prev: PrevShape::of(&child.artifacts, child.num_public_words, child.cap_mux),
                prev_entry: leg_entry_of(&child.artifacts),
                last_id: build.artifacts.program_id,
                depth: index,
                compression: chain_compression(COMPRESSION, &build.artifacts),
            });
        }
        child = child_of_build(&p1, &build, index);
    }
    Err("no evaluated final found".into())
}

fn prove(elf: &[u8], input: &[u8], enrollment: &Enrollment) -> Result<Vec<u8>, String> {
    let (format, opts, options) = default_block_base()?;
    let program = elf.into();
    let over = prove_levels_with_base(
        program,
        &opts,
        &format,
        LevelsSteps {
            stop: COMPRESSION.stop(),
            last: COMPRESSION.last(),
            beside: true,
            build_beside: true,
            greedy_lean_tail: false,
            stream_wrap: true,
            fixed: FixedRequest::Require,
            catalog: Some(&enrollment.catalog),
        },
        |sinks| one_machine_base(program, input, &opts, &format, &options, sinks),
    )?;
    let final_artifacts = &over.levels.last().ok_or("no final proof")?.build.artifacts;
    if final_artifacts.program_id != enrollment.last_id || over.levels.len() != enrollment.depth {
        return Err("the prover did not reach the enrolled final".into());
    }
    let (base, _) = over.base;
    let count = |stacks: &[multilinear::stacked_eval::StackedProof<_, _>]| -> usize {
        stacks.iter().map(|s| s.polys.len()).sum()
    };
    let counts: Vec<_> = std::iter::once(count(&base.proof.columns) + count(&base.prepared))
        .chain(
            over.proofs
                .iter()
                .map(|p| count(&p.proof.columns) + count(&p.prepared)),
        )
        .collect();
    let m = counts.iter().sum::<usize>();
    for (i, clock) in over.times.levels.iter().enumerate() {
        eprintln!(
            "ONE FINAL level {} prove {:.3} s end {:.3} s rows {}",
            i + 1,
            clock.prove,
            clock.end,
            rows(&over.levels[i].build.artifacts)
        );
    }
    let proof = fixed_file_of(
        &over.plan,
        &base.statement().to_owned(),
        &over.levels,
        &over.proofs,
        enrollment.compression,
    )?;
    eprintln!(
        "ONE FINAL proved {} s depth {} chains {counts:?} M {m} floor {:.4} bytes {}",
        over.times.levels.last().ok_or("missing final clock")?.end,
        over.levels.len(),
        160.77 - (m as f64).log2(),
        proof.len()
    );
    Ok(proof)
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

fn read_proof(path: &str) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    read_published_bounded(file)
}

fn verify(elf: &[u8], enrollment: Enrollment, paths: &[String]) -> Result<(), String> {
    if paths.len() != 2 {
        return Err("the verifier expects the two PoC proofs".into());
    }
    super::super::route2_fixed::refuse_a_fault_build()?;
    let Enrollment {
        catalog,
        prev,
        prev_entry,
        last_id,
        depth,
        compression,
    } = enrollment;
    let artifacts = prev.last_artifacts(compression, depth, &prev_entry.id, prev_entry.roots)?;
    if artifacts.program_id != last_id {
        return Err("the resident final differs from the trusted enrollment".into());
    }
    let shape = TightShape::of(&artifacts)?;
    let proofs = paths
        .iter()
        .map(|path| read_proof(path))
        .collect::<Result<Vec<_>, _>>()?;
    let _ = crate::alloc_purge::purge_now();
    eprintln!(
        "ONE FINAL resident id {} compression {compression} entries {} depth {}",
        hex(&last_id),
        RowCatalog::SIZE,
        catalog.leg().depth
    );
    let opts = super::super::proof::block_base_options_under(&SUITE.zf);
    for (path, bytes) in paths.iter().zip(proofs) {
        let start = std::time::Instant::now();
        refuse_a_panic(|| {
            let (_, file) = BlockLevelsFile::from_fixed_published(&bytes, Some(compression))?;
            let statement = file.statement.view();
            if statement.split.is_some() {
                return Err("the one-final catalog is for solo proofs".into());
            }
            let output = EthrexOutput::decode(statement.public_output)?;
            output.check_chain_config(None)?;
            super::super::whir_block::r2_rules_0_to_2(&SUITE, statement.public_output, true, true)?;
            fixed_statement_decision(true, statement)?;
            let frame = crate::block_whir::block_frame(statement, elf, &opts, &SUITE)
                .map_err(|e| format!("statement frame: {e:?}"))?;
            let desc = Desc::of_frame(&frame)?;
            let admitted = admit(&desc, Enforce::ALL, None)
                .map_err(|(rule, e)| format!("rule {rule}: {e}"))?;
            admit_late(&desc, &admitted, EnforceLate::ALL)
                .map_err(|(rule, e)| format!("rule {rule}: {e}"))?;
            let words_shape = super::super::whir_block::FixedWordsShape::of_fixed_leaf();
            if admitted.profile != words_shape.profile {
                return Err("the statement is outside the enrolled class".into());
            }
            let (words, state) =
                super::super::whir_block::fixed_public_words(statement, &frame, words_shape)?;
            let body = super::super::last_level::fixed_file_body(&file.last_level, compression)?;
            let proof = super::super::wire::decode_tight(body, &shape, words, state)?;
            super::super::wlfm::verify_wlfm(&artifacts, &proof, &proof.public_words)
        })?;
        eprintln!(
            "ONE FINAL accepted {path} verify_ms {:.3} bytes {}",
            start.elapsed().as_secs_f64() * 1000.0,
            bytes.len()
        );
    }
    // Keep the physical catalog resident throughout the verification loop.
    eprintln!(
        "ONE FINAL root {} request_key_loads 0",
        hex(&catalog.leg().r1)
    );
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status
            .lines()
            .filter(|l| l.starts_with("VmHWM:") || l.starts_with("VmRSS:"))
        {
            eprintln!("ONE FINAL {line}");
        }
    }
    Ok(())
}

/// Driver entry for the isolated P2 example.
pub fn run(args: &[String]) -> Result<(), String> {
    ZfFormat::install(SUITE.zf)?;
    crate::base_only::refuse_recursion()?;
    match args {
        [mode, elf, a, b] if mode == "enroll" => {
            let manifest = enroll(&read(elf)?, [a, b])?;
            println!("ENROLLMENT {}", hex(&manifest.encode()?));
        }
        [mode, elf, input, output] if mode == "prove" => {
            let manifest = read_enrollment()?;
            let bytes = prove(&read(elf)?, &read(input)?, &manifest)?;
            std::fs::write(Path::new(output), bytes).map_err(|e| format!("{output}: {e}"))?;
        }
        [mode, elf, paths @ ..] if mode == "verify" => {
            verify(&read(elf)?, read_enrollment()?, paths)?;
        }
        _ => return Err(
            "expected enroll ELF BASE1 BASE2, prove ELF INPUT OUTPUT, or verify ELF PROOF1 PROOF2"
                .into(),
        ),
    }
    Ok(())
}
