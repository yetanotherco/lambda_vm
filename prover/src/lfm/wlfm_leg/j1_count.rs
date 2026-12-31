//! J-1 (scratch, a count): what level 2 pays when level 1's program is one fixed list of lines.
//! Emits the leg over level 1's tables as they are today (the columns digest and all), and over
//! the covered tables with the list as one closing stack against constant roots, and counts the
//! instructions of each chip. No trace, no proof: a leg is a function of the child's shapes.

use super::super::compiler::{NUM_CHIPS, chip_rows_of, emit_rows};
use super::super::levels::{self, ChainKind};
use super::super::wlfm::canon_tiers::{self as ct, Mode};
use super::super::wlfm::l1_cover::{self, BoxAir};
use super::super::wlfm::{self, ProgramRows, WlfmAirs, air_options};
use super::*;
use crate::lfm::b3l_tables::{B3lAirs, B3lShape};

type DynAir<'a> = dyn stark::traits::AIR<
        Field = GoldilocksField,
        FieldExtension = GoldilocksExtension,
        PublicInputs = (),
    > + 'a;

/// Each table of the measured small arm: its kind and heights in variables, from the logs of
/// 12-31 on New Jersey (`J1 TABLE`).
const BLOCKS: [(&str, &str); 3] = [
    (
        "25475471",
        "J1_CONST:16 J1_BALU:20 J1_XALU:20,20,20,17 J1_SELECT:18 J1_BITDEC:19,16 J1_LANES:20,14 J1_HINT:20,15 J1_PUBLIC:2 LFM_RANGE:16 B3L_ROUND:19,19,19,19 J1_HEAD:18,16 B3L_XOR:16 J1_MUX:20,18,15 J1_POINTER:16,14,11 J1_COPY:20,19,18,16,15,14 J1_LOCAL_CONST:18,14,14 J1_SITE:15,10 J1_CALL:4 J1_RANGE16:16 J1_CONST_LINES:14,13 J1_BALU_LINES:16,15,14 J1_XALU_LINES:18,17 J1_SELECT_LINES:12 J1_BITDEC_LINES:14,12 J1_LANES_LINES:15,14 J1_HINT_LINES:14 J1_PUBLIC_LINES:4 J1_HEAD_LINES:14 J1_MUX_LINES:15,14,9 J1_POINTER_LINES:13 J1_COPY_LINES:16 J1_LOCAL_CONST_LINES:12 J1_SITE_LINES:14,14",
    ),
    (
        "25481021",
        "J1_CONST:17 J1_BALU:20,20 J1_XALU:20,20,20,20,20,20,18 J1_SELECT:18,15 J1_BITDEC:20,17 J1_LANES:20,20,15 J1_HINT:21,16 J1_PUBLIC:2 LFM_RANGE:16 B3L_ROUND:19,19,19,19,19,19,19,19 J1_HEAD:19,16,11 B3L_XOR:16 J1_MUX:21,19,16 J1_POINTER:17,14 J1_COPY:20,20,20,19,14,13 J1_LOCAL_CONST:19,14,14 J1_SITE:16 J1_CALL:4 J1_RANGE16:16 J1_CONST_LINES:14,12 J1_BALU_LINES:17 J1_XALU_LINES:18,17,15,14,13 J1_SELECT_LINES:11 J1_BITDEC_LINES:14,13 J1_LANES_LINES:15,14,13 J1_HINT_LINES:14,12 J1_PUBLIC_LINES:4 J1_HEAD_LINES:14 J1_MUX_LINES:15,14 J1_POINTER_LINES:13 J1_COPY_LINES:16 J1_LOCAL_CONST_LINES:12 J1_SITE_LINES:15,14",
    ),
    (
        "26427147",
        "J1_CONST:17 J1_BALU:20,19,17 J1_XALU:20,20,20,20,20,18 J1_SELECT:18 J1_BITDEC:20 J1_LANES:20,19,18 J1_HINT:21 J1_PUBLIC:2 LFM_RANGE:16 B3L_ROUND:19,19,19,19,19,19,17 J1_HEAD:18,17,16,16 B3L_XOR:16 J1_MUX:21,17,15 J1_POINTER:17 J1_COPY:20,20,19,18,13 J1_LOCAL_CONST:19 J1_SITE:15,14,9 J1_CALL:4 J1_RANGE16:16 J1_CONST_LINES:14,13 J1_BALU_LINES:17,7 J1_XALU_LINES:19,14,12 J1_SELECT_LINES:12 J1_BITDEC_LINES:14,13 J1_LANES_LINES:15,14,13 J1_HINT_LINES:14,13 J1_PUBLIC_LINES:4 J1_HEAD_LINES:14 J1_MUX_LINES:16 J1_POINTER_LINES:13 J1_COPY_LINES:16,13 J1_LOCAL_CONST_LINES:13 J1_SITE_LINES:15,13",
    ),
];
/// Level 1's published words.
const WORDS: usize = 4;
/// The words an identity or a digest is published as.
fn dw_words() -> usize {
    super::DIGEST_PUBLIC_WORDS
}
const ROUNDS: Option<u8> = Some(multilinear::whir_chain::DEFAULT_SHRINK as u8);

struct Table<'a> {
    air: &'a DynAir<'a>,
    /// Width and height in variables.
    shape: (usize, usize),
    /// Its leading columns that are in no group's stack: the closing opening's.
    fixed: usize,
    /// Its leading columns the digest holds.
    digested: usize,
}

struct Count {
    rows: [usize; NUM_CHIPS],
    instrs: usize,
    parts: Vec<(&'static str, usize)>,
    groups: usize,
    closing_polys: usize,
}

/// The child whose leg is counted.
#[derive(Clone, Copy)]
struct Child {
    /// Level 1, whose identity is hinted cells, or level 2, whose identity is a constant.
    leaf: bool,
    words: usize,
    digest: bool,
}

fn last() -> super::super::last_level::LastLevel {
    super::super::last_level::ProofCompression::Three.last()
}

/// [`emit_wlfm_leg_entry`]'s walk over `tables`, in its order and with its own pieces.
fn count(tables: &[Table<'_>], child: Child) -> Result<Count, String> {
    let digest = child.digest;
    let levers = if child.leaf {
        levels::levers_bound(last(), ChainKind::Bound([7u8; 32]), 1, false)
    } else {
        levels::levers_bound(last(), ChainKind::TierClosing, 2, false)
    };
    let shapes: Vec<(usize, usize)> = tables.iter().map(|t| t.shape).collect();
    let fixed: Vec<usize> = tables.iter().map(|t| t.fixed).collect();
    let vars: Vec<u8> = shapes.iter().map(|s| s.1 as u8).collect();
    let config = wlfm::wlfm_config_levers(levels::LEVEL_RATE, &levers, ROUNDS, &shapes)?;
    let closing = fixed.iter().any(|&n| n > 0);
    let prep = if closing { WlfmPrep::Closing } else { WlfmPrep::Digested };
    let sizes = wlfm::group_sizes(prep, &shapes, &fixed, config.format.stack)?;
    let stacked = wlfm::stacked_shapes(prep, &shapes, &fixed)?;
    let (layouts, domains) = stacks(&stacked, &sizes, &config).map_err(|e| format!("{e:?}"))?;
    let refs: Vec<&DynAir<'_>> = tables.iter().map(|t| t.air).collect();
    let cap = child_planning(&config)?;

    let mut b = wlfm_leg_builder();
    if child.leaf {
        b = b.with_witness_mult();
    }
    let arena = b.declare_arena(0);
    let dw = super::super::edsl::digest_words(&b) as usize;
    let mut parts: Vec<(&'static str, usize)> = Vec::new();
    let mut from = 0usize;
    let mut part = |b: &LfmBuilder, name: &'static str| {
        let at = b.emitted();
        match parts.iter_mut().find(|p| p.0 == name) {
            Some(p) => p.1 += at - from,
            None => parts.push((name, at - from)),
        }
        from = at;
    };
    for id in 0..LEG_BUS_IDS {
        let _ = b.ext_const(&FEE::from(id));
    }
    let mut at = 0u32;
    let mut hint = |b: &mut LfmBuilder, n: usize| -> Vec<Cell> {
        (0..n)
            .map(|_| {
                let cell = b.hint_word(arena, at);
                at += 1;
                cell
            })
            .collect()
    };
    let publics: Vec<HintedPublicWord> = hint(&mut b, child.words)
        .into_iter()
        .enumerate()
        .map(|(index, cell)| HintedPublicWord {
            index: index as u32,
            halves: Vec::new(),
            lanes: b.unpack(cell).to_vec(),
        })
        .collect();
    let id = child
        .leaf
        .then(|| super::super::edsl::WrapDigest::from_cells(&hint(&mut b, dw)));
    let num_roots: usize = layouts.iter().map(|l| trees(l, &config).len()).sum();
    let num_answers: usize = layouts.iter().map(StackedLayout::num_polys).sum();
    let carried = hint(&mut b, num_roots * dw);
    let answers: Vec<Ext> = hint(&mut b, num_answers).iter().map(|c| c.as_ext()).collect();
    let mut transcript = WhirTranscript::for_builder(&mut b);
    let head = statement_head_for(&[7u8; 32], child.words);
    transcript.absorb_const_bytes(&head[0]);
    match id {
        Some(id) => transcript.absorb_root(&mut b, id),
        None => transcript.absorb_const_bytes(&head[1]),
    }
    transcript.absorb_const_bytes(&head[2]);
    for word in &publics {
        let lanes: [_; 4] = [word.lanes[0], word.lanes[1], word.lanes[2], word.lanes[3]];
        transcript.absorb_be_felts(&mut b, &lanes);
    }
    emit_absorb_roots(&mut b, &mut transcript, &carried, &[]);
    for answer in &answers {
        transcript.absorb_ext(&mut b, *answer);
    }
    let z = transcript.sample_ext(&mut b);
    let alpha = transcript.sample_ext(&mut b);
    let beta = transcript.sample_ext(&mut b);
    part(&b, "front");

    let num_digested = tables.iter().filter(|t| t.digested > 0).count();
    let mut d = digest.then(|| {
        let mut d = WhirTranscript::for_builder(&mut b);
        let head = digested_columns_head(&[7u8; 32], num_digested);
        let tag = head.len() - 32 - 8;
        d.absorb_const_bytes(&head[..tag]);
        d.absorb_root(&mut b, id.expect("a leaf's identity"));
        d.absorb_const_bytes(&head[tag + 32..]);
        d
    });
    let mut outputs: Vec<(Ext, Ext)> = Vec::new();
    let mut entries: Vec<(usize, u8, Vec<Ext>, Vec<Ext>)> = Vec::new();
    let (mut start, mut root_at, mut answer_at) = (0usize, 0usize, 0usize);
    for (g, &size) in sizes.iter().enumerate() {
        let group: Vec<usize> = (start..start + size).collect();
        let owned = Shapes::build(&refs, &shapes, &group)?;
        let table_shapes = owned.table_shapes();
        let plans: Vec<PreprocessedPlan<'_>> = group
            .iter()
            .map(|_| PreprocessedPlan {
                settled: 0,
                route: PreprocessedRoute::None,
            })
            .collect();
        let slots: Vec<&[usize]> = owned.layouts.iter().map(|l| l.slot_of()).collect();
        let ladder_len = table_shapes
            .iter()
            .map(|shape| super::super::whir_bus::alpha_powers_read(shape.bus))
            .max()
            .unwrap_or(1);
        let ladder = super::super::whir_poly::emit_challenge_powers(&mut b, alpha, ladder_len);
        let mut fork = transcript.clone();
        fork.absorb_const_bytes(&(g as u64).to_le_bytes());
        let argue_plan = owned.argue_plan(cap);
        let store = super::super::whir_batch::hint_batched_shaped(
            &mut b,
            arena,
            &mut at,
            &table_shapes,
            &argue_plan,
            cap.ladder(),
        );
        let walk = super::super::whir_batch::emit_batched_walk(
            &mut b,
            &mut fork,
            &store,
            &table_shapes,
            &argue_plan,
            cap.ladder(),
            &plans,
            &slots,
            z,
            &ladder,
            beta,
            None,
            None,
            None,
        );
        part(&b, "tables");
        let layout = &layouts[g];
        let polys = layout.num_polys();
        let group_trees = trees(layout, &config);
        let group_roots = &carried[dw * root_at..dw * (root_at + group_trees.len())];
        let point = emit_commit_ood_point(
            &mut b,
            &stark::multilinear_block::commit_ood_prefix(g, layout, &config),
            group_roots,
            layout.n_stack(),
            layout.n_stack() + config.log_blowup,
        );
        let chain = wlfm_chain_shape(&config, layout.n_stack());
        let held = hint_group_chains_shaped(&mut b, arena, &mut at, polys, &chain);
        let openings: Vec<_> = held
            .storage
            .iter()
            .map(super::super::whir_chain::RoundStorage::openings)
            .collect();
        let rounds: Vec<Vec<super::super::whir_chain::ChainRoundWires<'_>>> = held
            .storage
            .iter()
            .zip(&openings)
            .map(|(chain, (current, next))| chain.wires(current, next))
            .collect();
        let chains: Vec<StackedChainWires<'_>> = held
            .runs
            .iter()
            .enumerate()
            .map(|(i, run)| {
                let at = run_trees(&group_trees, run);
                StackedChainWires {
                    rounds: &rounds[i],
                    roots: &group_roots[dw * at.start..dw * at.end],
                    final_value: held.finals[i],
                }
            })
            .collect();
        let wires = GroupChainWires {
            layout,
            chains: &chains,
            shape: &chain,
            domain: &domains[g],
            ood: Some(OodWires {
                point: &point,
                answers: &answers[answer_at..answer_at + polys],
            }),
        };
        if closing {
            let kept: Vec<usize> = group.iter().map(|&t| fixed[t]).collect();
            super::super::whir_epoch::emit_group_walk_chains_kept(
                &mut b, &mut fork, &wires, &walk, &kept,
            )?;
        } else {
            emit_group_walk_chains(&mut b, &mut fork, &[wires], &[group.len()], &walk);
        }
        part(&b, "openings");
        for (slot, &t) in group.iter().enumerate() {
            let column_at = walk.column_at(slot);
            if let (Some(d), true) = (d.as_mut(), tables[t].digested > 0) {
                let count = tables[t].digested;
                let targets = wlfm::prefix_targets(&owned.layouts[slot], count)?;
                let keep =
                    wlfm::digested_columns(true, owned.layouts[slot].interactions(), count)?;
                d.absorb_const_bytes(&digested_table_head(t, vars[t], keep.len()));
                for coordinate in walk.points[slot].clone() {
                    d.absorb_ext(&mut b, coordinate);
                }
                for &c in &keep {
                    d.absorb_ext(&mut b, walk.values[column_at + targets[c]]);
                }
            }
            if fixed[t] > 0 {
                wlfm::check_closing_prefix(t, &owned.layouts[slot], fixed[t])?;
                entries.push((
                    t,
                    vars[t],
                    walk.points[slot].clone(),
                    walk.values[column_at..column_at + fixed[t]].to_vec(),
                ));
            }
        }
        part(&b, "digest");
        outputs.extend(walk.outputs.iter().copied());
        root_at += group_trees.len();
        answer_at += polys;
        start += size;
    }

    let mut closing_polys = 0;
    if closing {
        let (_, layout) = wlfm::closing_stack_layout(&fixed, &vars, &config)?;
        let domain = multilinear::whir::Domain::new(layout.n_stack() + config.log_blowup)
            .map_err(|e| format!("{e:?}"))?;
        closing_polys = layout.num_polys();
        let mut fork = transcript.clone();
        fork.absorb_const_bytes(&(sizes.len() as u64).to_le_bytes());
        fork.absorb_const_bytes(&closing_head(entries.len()));
        for (t, num_vars, point, values) in &entries {
            fork.absorb_const_bytes(&digested_table_head(*t, *num_vars, values.len()));
            for v in point.iter().chain(values) {
                fork.absorb_ext(&mut b, *v);
            }
        }
        let shape = wlfm_chain_shape(&config, layout.n_stack());
        let held = hint_group_chains_shaped(&mut b, arena, &mut at, closing_polys, &shape);
        let stack_trees = trees(&layout, &config);
        let roots: Vec<Cell> = (0..stack_trees.len())
            .flat_map(|k| {
                super::super::proof_arena::commitment_words_for(&[k as u8 + 1; 32], wlfm_wrap_hash())
            })
            .map(|word| b.digest_const(word).as_cell())
            .collect();
        let openings: Vec<_> = held
            .storage
            .iter()
            .map(super::super::whir_chain::RoundStorage::openings)
            .collect();
        let rounds: Vec<Vec<super::super::whir_chain::ChainRoundWires<'_>>> = held
            .storage
            .iter()
            .zip(&openings)
            .map(|(chain, (current, next))| chain.wires(current, next))
            .collect();
        let chains: Vec<StackedChainWires<'_>> = held
            .runs
            .iter()
            .enumerate()
            .map(|(i, run)| {
                let at = run_trees(&stack_trees, run);
                StackedChainWires {
                    rounds: &rounds[i],
                    roots: &roots[dw * at.start..dw * at.end],
                    final_value: held.finals[i],
                }
            })
            .collect();
        let mut points: Vec<&[Ext]> = Vec::new();
        let mut values: Vec<Ext> = Vec::new();
        for (_, _, point, vals) in &entries {
            points.extend(std::iter::repeat_n(point.as_slice(), vals.len()));
            values.extend_from_slice(vals);
        }
        super::super::whir_stacked::emit_stacked_verify_chains(
            &mut b, &mut fork, &layout, &chains, &points, &values, None, &shape, &domain,
        );
        part(&b, "closing");
    }

    let mut sum = b.ext_const(&FEE::zero());
    for (p, q) in &outputs {
        let share = emit_share(&mut b, *p, *q);
        sum = b.eadd(sum, share);
    }
    let target = emit_public_balance(&mut b, &publics, z, alpha);
    b.assert_eq_ext(sum, target);
    let digest = d.as_mut().map(|d| d.state_digest_wide(&mut b));
    b.set_arena_len(arena, at);
    let leg = LegCells {
        publics,
        z_alpha: (z, alpha),
    };
    publish_leg(&mut b, &leg, digest, id);
    part(&b, "tail");

    let source = b.finish();
    let mut rows = [0usize; NUM_CHIPS];
    for instr in &source.instrs {
        let (c, n) = chip_rows_of(instr);
        rows[c] += n;
    }
    Ok(Count {
        rows,
        instrs: source.instrs.len(),
        parts,
        groups: sizes.len(),
        closing_polys,
    })
}

/// Level `index`'s tables for a program of `rows` under the canonical mode `m`.
struct Upper {
    airs: WlfmAirs,
    shapes: Vec<(usize, usize)>,
    counts: Vec<usize>,
    polys: usize,
    groups: usize,
}

fn upper(rows: [usize; NUM_CHIPS], index: usize, m: Mode) -> Result<Upper, String> {
    let is_last = index == 3;
    let levers = levels::levers_bound(last(), ChainKind::TierClosing, index, is_last);
    let rate = if is_last {
        last().rate
    } else {
        levels::LEVEL_RATE
    };
    let rows = ProgramRows {
        real: rows,
        width: emit_rows(&[], 0, 0).into_array().map(|b| b.width),
        greedy_lean_tail: false,
        lean_tail: levels::level_lean_tail(index),
    };
    let f = ct::trial(m, || wlfm::wlfm_shape_facts(&rows, rate, &levers, ROUNDS))?;
    let (lfm_chunks, b3l) = wlfm::chunks_under(m, &rows, &levers.cuts)?;
    let stacked = wlfm::stacked_shapes(levers.prep, &f.shapes, &f.counts)?;
    let (layouts, _) = stacks(&stacked, &f.sizes, &f.config).map_err(|e| format!("{e:?}"))?;
    let airs = WlfmAirs {
        lfm: wlfm::whir_lfm_airs(&air_options()),
        lfm_chunks,
        b3l: B3lAirs::new(&b3l, &air_options()),
    };
    let widths: Vec<usize> = airs.air_refs().iter().map(|a| a.trace_layout().0).collect();
    if widths != f.shapes.iter().map(|s| s.0).collect::<Vec<_>>() {
        return Err(format!("level {index}: the tables are not the shape's"));
    }
    Ok(Upper {
        airs,
        polys: layouts.iter().map(StackedLayout::num_polys).sum(),
        groups: f.sizes.len(),
        shapes: f.shapes,
        counts: f.counts,
    })
}

impl Upper {
    fn line(&self) -> String {
        format!(
            "{} rows {} tables {} cells {} groups {} polys",
            self.shapes.iter().map(|s| 1usize << s.1).sum::<usize>(),
            self.shapes.len(),
            self.shapes.iter().map(|s| s.0 << s.1).sum::<usize>(),
            self.groups,
            self.polys
        )
    }
    /// The level above's program over this one, publishing `words`.
    fn next(&self, words: usize) -> Result<Count, String> {
        let refs = self.airs.air_refs();
        let tables: Vec<Table<'_>> = refs
            .iter()
            .zip(self.shapes.iter().zip(&self.counts))
            .map(|(&air, (&shape, &fixed))| Table {
                air,
                shape,
                fixed,
                digested: 0,
            })
            .collect();
        count(
            &tables,
            Child {
                leaf: false,
                words,
                digest: false,
            },
        )
    }
}

fn level1_name(name: &str) -> Option<&str> {
    Some(match name {
        "J1_CONST" => "LFM_CONST",
        "J1_BALU" => "LFM_BALU",
        "J1_XALU" => "LFM_XALU",
        "J1_SELECT" => "LFM_SELECT",
        "J1_BITDEC" => "LFM_BITDEC",
        "J1_LANES" => "LFM_LANES",
        "J1_HINT" => "LFM_HINT",
        "J1_PUBLIC" => "LFM_PUBLIC",
        "J1_HEAD" => "B3L_HEAD",
        "J1_MUX" => "LEAN_MUX",
        "LFM_RANGE" | "B3L_ROUND" | "B3L_XOR" => name,
        _ => return None,
    })
}

#[test]
fn j1_level_two_rows() {
    let lfm = wlfm::whir_lfm_airs_with(&air_options(), true);
    let airs = WlfmAirs {
        lfm_chunks: vec![vec![16]; lfm.air_refs().len()],
        lfm,
        b3l: B3lAirs::new(&B3lShape::one_of_each(), &air_options()),
    };
    let today = airs.air_refs();
    let find = |name: &str| -> &DynAir<'_> {
        *today
            .iter()
            .find(|a| a.name() == name)
            .unwrap_or_else(|| panic!("no table {name}"))
    };
    let only = std::env::var("LAMBDA_VM_J1").ok();
    for (block, text) in BLOCKS {
        if only.as_deref().is_some_and(|b| b != block) {
            continue;
        }
        let list: Vec<(&str, usize)> = text
            .split(' ')
            .flat_map(|e| {
                let (name, logs) = e.split_once(':').expect("a table");
                logs.split(',').map(move |l| (name, l.parse().expect("a height")))
            })
            .collect();
        let old: Vec<Table<'_>> = list
            .iter()
            .filter_map(|&(name, log)| {
                let air = find(level1_name(name)?);
                Some(Table {
                    air,
                    shape: (air.trace_layout().0, log),
                    fixed: 0,
                    digested: air.num_precomputed_columns(),
                })
            })
            .collect();
        let say = |what: &str, tables: usize, c: &Count, digest: bool| {
            eprintln!(
                "J1L2 {block} {what}: level 1 {tables} tables {} groups {} closing polys | instrs {} \
                 rows {:?} | {:?}",
                c.groups, c.closing_polys, c.instrs, c.rows, c.parts
            );
            match upper(c.rows, 2, Mode::Natural) {
                Ok(l) => eprintln!("J1L2 {block} {what}: level 2 natural {}", l.line()),
                Err(e) => eprintln!("J1L2 {block} {what}: level 2 natural: {e}"),
            }
            let two = match upper(c.rows, 2, Mode::Tier(0)) {
                Ok(l) => l,
                Err(e) => return eprintln!("J1L2 {block} {what}: level 2: {e}"),
            };
            eprintln!("J1L2 {block} {what}: level 2 primary {}", two.line());
            let words = WORDS + dw_words() + if digest { dw_words() } else { 0 };
            match two.next(words) {
                Ok(c) => {
                    eprintln!(
                        "J1L2 {block} {what}: level 3 instrs {} rows {:?} | {:?}",
                        c.instrs, c.rows, c.parts
                    );
                    for (name, m) in [("natural", Mode::Natural), ("primary", Mode::Tier(0))] {
                        match upper(c.rows, 3, m) {
                            Ok(l) => eprintln!("J1L2 {block} {what}: level 3 {name} {}", l.line()),
                            Err(e) => eprintln!("J1L2 {block} {what}: level 3 {name}: {e}"),
                        }
                    }
                }
                Err(e) => eprintln!("J1L2 {block} {what}: level 3: {e}"),
            }
        };
        let leaf = |digest: bool| Child {
            leaf: true,
            words: WORDS,
            digest,
        };
        let c = count(&old, leaf(true)).expect("today's leg");
        say("today", old.len(), &c, true);
        let c = count(&old, leaf(false)).expect("a leg");
        say("today, no digest", old.len(), &c, false);

        let run = |what: &str, plan: &dyn Fn(&str, usize) -> Option<(BoxAir, usize)>| {
            let own: Vec<(Option<BoxAir>, &str, usize)> = list
                .iter()
                .filter_map(|&(name, log)| match name {
                    "LFM_RANGE" | "B3L_ROUND" | "B3L_XOR" => Some((None, name, log)),
                    _ => plan(name, log).map(|(air, log)| (Some(air), name, log)),
                })
                .collect();
            let tables: Vec<Table<'_>> = own
                .iter()
                .map(|(air, name, log)| {
                    let air: &DynAir<'_> = match air {
                        Some(air) => &**air,
                        None => find(name),
                    };
                    let width = air.trace_layout().0;
                    Table {
                        air,
                        shape: (width, *log),
                        fixed: match *name {
                            n if n.ends_with("_LINES") => width - 1,
                            "J1_RANGE16" => 1,
                            _ => air.num_precomputed_columns(),
                        },
                        digested: 0,
                    }
                })
                .collect();
            let c = count(&tables, leaf(false)).expect("a leg");
            say(what, tables.len(), &c, false);
        };
        let is_list = |name: &str| name.ends_with("_LINES");
        run("measured arm, own list", &|name, log| {
            Some((l1_cover::air_named(name), log))
        });
        run("measured arm, list near 2^21", &|name, log| {
            Some((l1_cover::air_named(name), log + usize::from(is_list(name))))
        });
        run("measured arm, list near 2^22", &|name, log| {
            Some((l1_cover::air_named(name), log + 2 * usize::from(is_list(name))))
        });
        // The judge's rows: a copy of 15 columns and 9 terms, a pointer of 9 and 5, a control row
        // of 18 and 14 in the calls' place; copies at 3 % of the rows in one table.
        for (what, shared) in [("full, own frames", false), ("full, shared frames", true)] {
            run(what, &|name, log| {
                Some(match name {
                    "J1_COPY" if shared && log != 19 => return None,
                    "J1_CALL" => return None,
                    "J1_COPY" => (l1_cover::stand_in("J1_COPY15", 15, 9), log),
                    "J1_POINTER" => (l1_cover::stand_in("J1_PTR9", 9, 5), log),
                    "J1_SITE" if log >= 14 => (l1_cover::stand_in("J1_CONTROL", 18, 14), log + 4),
                    "J1_SITE" => return None,
                    _ => (l1_cover::air_named(name), log + usize::from(is_list(name))),
                })
            });
        }
    }
}
