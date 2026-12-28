//! Test-only items of the stacked openings.

use super::*;

/// What [`emit_bounded_run`] hands the differential.
pub(super) struct BoundedRunOut {
    pub(super) claimed: Ext,
    pub(super) gamma_p: Ext,
    pub(super) weight: Ext,
    pub(super) final_value: Ext,
    /// The chain's native point and round 0's `e_p` (empty for one polynomial).
    pub(super) at: Vec<Ext>,
    pub(super) eqs: Vec<Ext>,
    pub(super) k0m: (usize, usize),
}

/// Route 2, B7a (`-chain`): one variable-shape run's opening at data shape, closed. Round 0's
/// claim from the members' claim halves ([`super::super::l1_open::emit_member_claim`]: each member's
/// columns read from the group's ONE stream table at its ordinal) and the answers' share
/// ([`super::super::l1_open::emit_answer_share`], which draws `γ′`); the composed chain
/// ([`super::super::l1_open::emit_chain_bounded`]); the layout weight at the chain's data point from
/// the members' weight halves ([`super::super::l1_open::emit_member_weight`]) over an
/// [`super::super::l1_open::AtTable`] of that point (left-padded to the opening stack cap), the
/// answers' `eq(z, data)` and round 0's `e_p` ([`super::super::l1_open::emit_opening_closing`]); the
/// chain's final check. The member cells (presence, ordinal, pieces, unary height) are plan
/// constants here (per block); the tuple program reads them from the descriptor.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_bounded_run(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    layout: &StackedLayout,
    run: std::ops::Range<usize>,
    points: &[&[Ext]],
    values: &[Ext],
    gamma: Ext,
    ood: OodWires<'_>,
    roots: &[RootLanes],
    _chain: &StackedChainWires<'_>,
    shape: &ChainShape,
    bc: &BoundedChain<'_>,
) -> BoundedRunOut {
    let _cs = super::super::builder::census_hook::Scope::new("emit_bounded_run");
    use super::super::l1_open as r2;
    use crate::tables::types::FE;
    let run_shape = if run.len() > 1 {
        shape.run(run.len())
    } else {
        shape.clone()
    };
    assert_eq!(
        run,
        0..layout.num_polys(),
        "a variable-shape group is one run"
    );
    let heights: Vec<usize> = bc.cases.iter().map(|(h, _)| *h).collect();
    let (h_oh, t_oh) = match &bc.opening {
        // Review R-ROUTE2-CHAIN H1: the descriptor's opening cells (hashed by its digest). Its
        // t envelope can be narrower than 1..=4 (P: t = 1): the values outside it are zero.
        Some(o) => {
            let hs: Vec<usize> = o.h_onehot.iter().map(|&(v, _)| v).collect();
            assert_eq!(
                hs, heights,
                "route 2 chain: the descriptor's h envelope is the chain's cases"
            );
            (o.h_onehot.clone(), r2::chain_t_onehot(b, &o.t_onehot))
        }
        None => {
            let hc = b.felt_const(FE::from(layout.n_stack() as u64));
            let tc = b.felt_const(FE::from(run.len() as u64));
            (
                r2::emit_value_onehot(b, hc, &heights),
                r2::emit_value_onehot(b, tc, &[1, 2, 3, 4]),
            )
        }
    };
    assert_eq!(
        (shape.grind.0, shape.grind.1),
        (0, 0),
        "no folding or OOD grind"
    );
    // Review R-ROUTE2-CHAIN L1: the bounded chain authenticates ONE round-0 tree (the joint one).
    assert_eq!(roots.len(), 1, "route 2 chain: a joint round-0 tree");
    #[cfg(test)]
    super::super::whir_block::stage_marks::mark("r2-env-setup", b.emitted());
    let setup = r2::emit_chain_setup(b, &h_oh, &t_oh, &bc.cases, shape.grind.2);
    #[cfg(test)]
    super::super::whir_block::stage_marks::mark("r2-env-setup-end", b.emitted());
    // The replacing mode's envelope wires (no native layout read); otherwise placed from the
    // native wires at the run's shape.
    let hinted = bc.wires.borrow_mut().take();
    let owned = match hinted {
        Some(w) => w,
        None => r2::ChainWiresOwned::from_native_with(
            b,
            _chain.rounds,
            &run_shape,
            &bc.cases,
            &mut bc.dead.borrow_mut(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    };

    // The group's row point: every member's point is its first `n` coordinates (phase C reads a
    // table at `r[..n_T]`); zeros past it up to the height cap (read only under a zero unary cell).
    let np = r2::R0_MAX_POLYS;
    let cap = super::super::l1_kind_records::HEIGHT_CAP;
    let nstack_max = r2::OPENING_STACK_CAP;
    // Heights 0..=27: a one-row member (height 0) is real (P groups). (`LoOneNoFloor`: the
    // review's wrong-fix mutant, test only.)
    let lo = usize::from(bc.share == r2::ShareMutation::LoOneNoFloor);
    let r_full: &[Ext] = match &bc.row_point {
        Some(rp) => {
            assert!(
                bc.member_cells.is_some(),
                "route 2 chain: a slot-list row point without the descriptor's member cells"
            );
            rp
        }
        None => points
            .iter()
            .copied()
            .max_by_key(|p| p.len())
            .expect("a group has columns"),
    };
    for p in points {
        assert!(
            p.iter()
                .zip(r_full.iter())
                .all(|(x, y)| x.addr() == y.addr()),
            "route 2 chain: a member's point is not a prefix of the group's row point"
        );
    }
    let zero = b.ext_const(&FEE::zero());
    let mut r: Vec<Ext> = r_full.to_vec();
    assert!(r.len() <= cap, "the row point within the height cap");
    r.resize(cap, zero);
    let local;
    let stream = match bc.stream {
        Some(table) => table,
        None => {
            local = r2::emit_stream_table(b, values);
            &local
        }
    };
    // With the slot list the partition walk (phase C) ties the members to the stream; the native
    // walk's columns are the present ones only.
    if bc.row_point.is_none() {
        assert_eq!(
            bc.members.iter().sum::<usize>(),
            values.len(),
            "the members cover the group's columns"
        );
    }
    let one_f = b.felt_const(FE::one());
    let zero_f = b.felt_const(FE::zero());
    let mut claims = vec![zero; np];
    let mut members = Vec::with_capacity(bc.members.len());
    if let Some(mc) = &bc.member_cells {
        assert_eq!(
            mc.len(),
            bc.members.len(),
            "route 2 chain: descriptor cells a member"
        );
    }
    let mut ord = 0usize;
    for (mi, &w) in bc.members.iter().enumerate() {
        // The plan constants below are the composed test's (no descriptor cells); with the slot
        // list (SHARES H2) the descriptor's cells replace them and no present-table point is read.
        let slot_list = bc.row_point.is_some();
        let n = if slot_list { 0 } else { points[ord].len() };
        let pieces = if slot_list {
            Vec::new()
        } else {
            r2::member_pieces(layout, ord, w, n)
        };
        assert!(
            pieces.len() <= r2::MEMBER_PIECES,
            "route 2 chain: a member of {} pieces",
            pieces.len()
        );
        let mut cells: Vec<[crate::lfm::builder::Felt; 3]> = pieces
            .iter()
            .map(|&(poly, start, width)| {
                [poly, start, width].map(|x| b.felt_const(FE::from(x as u64)))
            })
            .collect();
        cells.resize(r2::MEMBER_PIECES, [zero_f; 3]);
        // Test mutants (review R-ROUTE2-SHARES L1) on a one-row member's cells.
        let drop = n == 0 && bc.share == r2::ShareMutation::DropHeightZero;
        if drop {
            cells = vec![[zero_f; 3]; r2::MEMBER_PIECES];
        }
        let member = r2::MemberOpenCells {
            present: if drop { zero_f } else { one_f },
            ord0: if drop {
                zero_f
            } else {
                b.felt_const(FE::from(ord as u64))
            },
            pieces: cells,
        };
        let n_cells = if n == 0 && bc.share == r2::ShareMutation::HeightZeroAsOne {
            1
        } else {
            n
        };
        let unary: Vec<crate::lfm::builder::Felt> = (0..cap)
            .map(|x| if x < n_cells { one_f } else { zero_f })
            .collect();
        // Item 3 (b): the descriptor's cells (ONE copy with phase C) replace the constants.
        let (member, unary) = match &bc.member_cells {
            Some(mc) => {
                let (cells, unary) = &mc[mi];
                assert_eq!(
                    unary.len(),
                    cap,
                    "route 2 chain: a member's unary at the cap"
                );
                assert_eq!(
                    cells.pieces.len(),
                    r2::MEMBER_PIECES,
                    "route 2 chain: a member record's pieces"
                );
                (cells.clone(), unary.clone())
            }
            None => (member, unary),
        };
        let columns = r2::emit_member_columns(b, stream, member.present, member.ord0, w);
        let claim = r2::emit_member_claim(
            b,
            np,
            (lo, cap),
            gamma,
            &columns,
            &unary,
            &member,
            bc.ord_bits,
            bc.share,
        );
        r2::emit_pieces_within_t(b, &claim, &member, &setup.leaf.live);
        for q in 0..np {
            claims[q] = b.eadd(claims[q], claim.claims[q]);
        }
        members.push((member, unary, claim));
        ord += w;
    }
    let mut answers: Vec<Ext> = bc.answer_slots.unwrap_or(ood.answers).to_vec();
    assert!(answers.len() <= np, "an answer a polynomial");
    answers.resize(np, zero);
    let (gamma_p, answer_share) = r2::emit_answer_share(b, tr, &answers, &setup.leaf);
    let claimed = r2::emit_opening_claimed(b, &claims, answer_share);
    #[cfg(test)]
    super::super::whir_block::stage_marks::mark("r2-env-chain", b.emitted());
    let out = r2::emit_chain_bounded(b, tr, claimed, roots[0].words(), &owned.wires(), &setup);
    #[cfg(test)]
    super::super::whir_block::stage_marks::mark("r2-env-chain-end", b.emitted());
    // Review R-ROUTE2-DESC-LEAF H1: the closing at the DATA (h, t): the data point from the
    // chain's fixed slots by the same one-hots (left-aligned, zero past h), the AtTable's rows
    // past t zeroed by round 0's `[t > q]`, its reads shifted by the h cell, and eq(z, data)
    // over the row's live slots. No (h, t) of the layout's below.
    let row = r2::emit_data_row(
        b,
        &r2::DataSlots::of(&out),
        &setup,
        &h_oh,
        &bc.cases,
        bc.data_row,
    );
    let h_cell = match &bc.opening {
        Some(o) => o.h,
        None => b.felt_const(FE::from(layout.n_stack() as u64)),
    };
    assert_eq!(row.row.len(), nstack_max, "the data row at the stack cap");
    let table = r2::emit_at_table_at_data(b, &row, &setup.leaf.live, lo, cap, h_cell, bc.data_row);
    let mut weights = vec![zero; np];
    for (member, unary, claim) in &members {
        let w = r2::emit_member_weight(
            b,
            &table,
            gamma,
            claim,
            &r,
            unary,
            member,
            bc.ord_bits,
            bc.share,
        );
        for q in 0..np {
            weights[q] = b.eadd(weights[q], w[q]);
        }
    }
    let eq_ood = r2::emit_eq_row(b, ood.point, &row, bc.data_row);
    let (_, weight) = r2::emit_opening_closing(
        b,
        &weights,
        &claims,
        answer_share,
        gamma_p,
        &out.eqs,
        eq_ood,
    );
    r2::emit_chain_final_check(b, &out, weight);
    // The differential (a per-block comparison against the native chain) reads the native point
    // at the layout's shape; the replacing mode never does.
    let (at, k0m) = if bc.differential {
        let at = r2::native_point_of(&out, &run_shape);
        (at, (run_shape.schedule[0], run_shape.index_vars()))
    } else {
        (Vec::new(), (0, 0))
    };
    BoundedRunOut {
        claimed,
        gamma_p,
        weight,
        final_value: out.final_value,
        eqs: if bc.differential && run.len() > 1 {
            out.eqs[..run.len()].to_vec()
        } else {
            Vec::new()
        },
        at,
        k0m,
    }
}

/// The layout's weight of a run at the chain's native point `at` (index coordinates at
/// `k0..k0 + m`) with round 0's `eqs` (empty for one polynomial): the native closures of
/// [`emit_one_run`] as one function, for the bounded chain's closing.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_layout_weight(
    b: &mut LfmBuilder,
    layout: &StackedLayout,
    run: std::ops::Range<usize>,
    claims: &[ColumnClaim<'_>],
    ood: Option<&(OodWires<'_>, Vec<Ext>)>,
    at: &[Ext],
    eqs: &[Ext],
    (k0, m): (usize, usize),
) -> Ext {
    if run.len() == 1 {
        let i = run.start;
        let weight = emit_weight_at(b, layout, i, claims, at);
        return match ood {
            Some((wires, scales)) => {
                let eq = emit_eq_eval(b, wires.point, at);
                b.emul_add(scales[i], eq, weight)
            }
            None => weight,
        };
    }
    let data: Vec<Ext> = at[..k0].iter().chain(&at[k0 + m..]).copied().collect();
    let mut total: Option<Ext> = None;
    for (eq, poly) in eqs.iter().zip(run.clone()) {
        let weight = emit_weight_at(b, layout, poly, claims, &data);
        total = Some(match total {
            None => b.emul(*eq, weight),
            Some(acc) => b.emul_add(*eq, weight, acc),
        });
    }
    let mut total = total.expect("a run of two or more");
    if let Some((wires, scales)) = ood {
        let eq = emit_eq_eval(b, wires.point, &data);
        let mut scale: Option<Ext> = None;
        for (index, poly) in eqs.iter().zip(run) {
            scale = Some(match scale {
                None => b.emul(*index, scales[poly]),
                Some(acc) => b.emul_add(*index, scales[poly], acc),
            });
        }
        let scale = scale.expect("a run of two or more");
        total = b.emul_add(scale, eq, total);
    }
    total
}
