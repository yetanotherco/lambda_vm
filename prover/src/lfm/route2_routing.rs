//! Route 2, piece B4b (D2 (i), R-ROUTE2-D2B-astra changes 1 and 4): which tree of a routed stream
//! sits at which bin position, and the versioned descriptor that carries it.
//!
//! A tuple program runs every global F and W stream as `B_cap` bins of `T_cap` tree positions
//! (rectangular caps, [`route_caps`]). Which tree sits where is data: first-fit can put a later
//! table in an earlier open bin. Level 1 takes the map as descriptor cells and routes on CAP /
//! CAP_READ; the verifier recomputes the map and compares one digest. This module is the host
//! side:
//!
//! - **The map** ([`stream_routes`]) comes from the native planner only: the admitted frame, the
//!   stream split (`ClassTables::split`; one table can feed both streams) and
//!   `argue_plan_packed` at the format's cap and pack, the very call the verifier's
//!   `verify_ladders` makes. Bins are whole-table chunk bundles in opening order, tables in order
//!   within a bin, a table's chunks adjacent. Nothing here restates first-fit.
//! - **Unit id** = the dense ordinal of the stream's trees in member order, then chunk order: the
//!   order of the proof's `bus_outputs`. A unit's member maps to its B1 slot through
//!   [`slot_plan::SlotSchedule::member_slots`].
//! - **Descriptor v2** ([`descriptor_v2`]): a new versioned prefix (version 2, the profile byte)
//!   over the admitted statement's identity, B1's records, then each routed stream's map: a header
//!   (group, class, units, bins), every position's (live, unit id, tree height), every unit's
//!   (present, position, slot, chunk, chunks, row height) and every bin's (live, trees, closed).
//!   Absent entries are zero. The caps are verifier constants; a stream past them is a named
//!   admission refusal.
#![allow(
    clippy::cloned_ref_to_slice_refs,
    reason = "tests: one-element slices kept as written"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]
#![allow(
    dead_code,
    reason = "route-2 PoC: items kept for the staged pieces and their tests"
)]

use stark::multilinear_table::batched::ClassTables;
use stark::multilinear_table::{ArgueShape, argue_plan_packed};

use super::builder::{Ext, Felt, LfmBuilder};
use super::route2_descriptor::DescDigest;
use super::whir_transcript::WhirTranscript;
use crate::block_whir::slot_plan;

/// The descriptor encoding's version under route 2's routing (prefix bytes `32..40`). A verifier
/// constant; [`super::route2_descriptor::DESCRIPTOR_VERSION`] (1) is B1's.
pub(crate) const DESCRIPTOR_V2: u64 = 2;

/// A routed stream's rectangular caps: units (trees), bins, positions a bin. Verifier constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteCaps {
    pub units: usize,
    pub bins: usize,
    pub trees: usize,
    /// Chunk-combine draws a bin, coordinates a table (`ℓ`), chunks a table (`≤ 2^ℓ`).
    pub draws: usize,
    pub coords: usize,
    pub chunks: usize,
    /// The bins' ladder slots `K`: the class's ladder STEP cap (`route2_counts::class_step_cap`),
    /// not B1's slot count; a leaf is `2K + 2` words.
    pub slots: usize,
    /// Positions a bin by bin index (D4's staircase; C1: the caps are a parameter of the catalog
    /// entry). `None` is the rectangle (`trees` in every bin); otherwise `bins` entries whose
    /// maximum is `trees`. Verifier constants of the entry, never read from a proof.
    pub stair: Option<&'static [usize]>,
}

impl RouteCaps {
    /// Bin `beta`'s positions.
    pub(crate) fn trees_at(&self, beta: usize) -> usize {
        self.stair.map_or(self.trees, |s| s[beta])
    }

    /// Every bin's positions.
    pub(crate) fn positions(&self) -> usize {
        (0..self.bins).map(|beta| self.trees_at(beta)).sum()
    }

    /// Position `(beta, pi)`'s index in bin-major order (its LEAF row).
    pub(crate) fn position_index(&self, beta: usize, pi: usize) -> usize {
        (0..beta).map(|x| self.trees_at(x)).sum::<usize>() + pi
    }
}

/// D4's per-bin F staircase: the v0.3.1 census envelope of trees a bin by bin index (51
/// statements, `route2_d4_completeness_census`), zero margin like the rectangle.
pub(crate) const F_STAIR: [usize; 7] = [15, 14, 20, 22, 18, 8, 3];

/// [`route_caps`] with F at the staircase [`F_STAIR`] (W unchanged: every census W stream fills
/// its rectangle). The same builder at another entry parameter; production passes [`route_caps`].
pub(crate) fn route_caps_stair(class: char) -> Option<RouteCaps> {
    route_caps(class).map(|c| match class {
        // Route 2 pair (piece 5 PoC): a pair statement's F at the pair's rectangle.
        'F' => RouteCaps {
            stair: Some(&F_STAIR),
            ..c
        },
        _ => c,
    })
}

/// The overflow profile's F rectangle. A bin can hold the entire stream's tree budget
/// because the native planner packs bins by cells.
pub(crate) const OVF_F_UNITS: usize = 48;
pub(crate) const OVF_F_TREES: usize = OVF_F_UNITS;

/// [`route_caps`] with F at the overflow rectangle ([`OVF_F_UNITS`], [`OVF_F_TREES`]); every
/// other class unchanged. The overflow profile's caps for both rule 5 and the leaf's arenas.
pub(crate) fn route_caps_overflow(class: char) -> Option<RouteCaps> {
    route_caps(class).map(|c| match class {
        'F' => RouteCaps {
            units: OVF_F_UNITS,
            trees: OVF_F_TREES,
            ..c
        },
        _ => c,
    })
}

/// The additional solo profile's eight-bin F descriptor and ladder arena.
fn route_caps_overflow_eight(class: char) -> Option<RouteCaps> {
    route_caps_overflow(class).map(|caps| match class {
        'F' => RouteCaps { bins: 8, ..caps },
        _ => caps,
    })
}

/// Route 2 pair (lane 123's PoC caps, the 160-bit pair port): a pair statement's F rectangle, 64
/// units in 7 bins of 32 trees for both rule 5 and the leaf's arenas (Astra's coverage design
/// suggested 8 bins of 32; 7 for now, the one-machine bin count). Its F groups take the single
/// carried cap ([`super::route2_open::column_cap`], 10,240). Verifier constants of the entry.
pub(crate) const PAIR_F_UNITS: usize = 64;
pub(crate) const PAIR_F_BINS: usize = 7;
pub(crate) const PAIR_F_TREES: usize = 32;

/// [`route_caps`] with F at the pair rectangle ([`PAIR_F_UNITS`], [`PAIR_F_BINS`],
/// [`PAIR_F_TREES`]); every other class unchanged.
pub(crate) fn route_caps_pair(class: char) -> Option<RouteCaps> {
    route_caps(class).map(|c| match class {
        'F' => RouteCaps {
            units: PAIR_F_UNITS,
            bins: PAIR_F_BINS,
            trees: PAIR_F_TREES,
            ..c
        },
        _ => c,
    })
}

/// Whether the statement carries a split record, as used by the Pair profile selector.
pub(crate) fn statement_pair(statement: &crate::block_whir::BlockStatement<'_>) -> bool {
    statement.split.is_some()
}

/// D-160-R2-COVERAGE piece 2: the fixed leaf's entry profile. TIGHT is the staircase entry (rule 5
/// at [`route_caps`] and rule 9 at [`route_caps_stair`]); OVERFLOW the margin entry (F at
/// [`route_caps_overflow`] for rules 5 and 9). Rule 6 uses [`super::route2_open::carried_caps_at`].
/// A statement's profile is a function of its
/// admitted frame ([`R2Profile::select`]): the first of [`R2_PROFILES`] whose rules 5, 6 and 9
/// admit it. The profile is a key-entry field and the descriptor prefix's profile byte; it is
/// never read from a proof.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum R2Profile {
    #[default]
    Tight,
    Overflow,
    /// A pair statement with F at [`route_caps_pair`] and a single carried cap for every F.
    Pair,
    /// The Pair routing geometry with six smaller carried F caps, in rank order.
    PairSix,
    /// Solo Overflow with an eighth F bin.
    OverflowEight,
}

/// Profiles admitted by this suite. PairSix is available in the 160-bit Route 2 suite.
pub(crate) const R2_PROFILES: &[R2Profile] = &[
    R2Profile::Tight,
    R2Profile::Overflow,
    R2Profile::Pair,
    #[cfg(feature = "route2-160")]
    R2Profile::PairSix,
    R2Profile::OverflowEight,
];

impl R2Profile {
    /// The descriptor prefix's and the key entry's profile byte (tight 0: today's prefix).
    pub(crate) const fn byte(self) -> u8 {
        match self {
            Self::Tight => 0,
            Self::Overflow => 1,
            Self::Pair => 2,
            Self::PairSix => 3,
            Self::OverflowEight => 4,
        }
    }

    /// The profile of a byte, with unknown bytes refused.
    pub(crate) fn from_byte(b: u8) -> Result<Self, String> {
        R2_PROFILES
            .iter()
            .copied()
            .find(|p| p.byte() == b)
            .ok_or_else(|| format!("route 2: profile byte {b} is not this suite's"))
    }

    pub(crate) fn is_pair(self) -> bool {
        matches!(self, Self::Pair | Self::PairSix)
    }

    /// Rule 5's caps (the rectangle).
    pub(crate) fn rect_caps(self) -> fn(char) -> Option<RouteCaps> {
        match self {
            Self::Tight => route_caps,
            Self::Overflow => route_caps_overflow,
            Self::OverflowEight => route_caps_overflow_eight,
            Self::Pair | Self::PairSix => route_caps_pair,
        }
    }

    /// The staircase leaf's caps: rule 9's arenas, the leaf's routed streams, the descriptor.
    pub(crate) fn stair_caps(self) -> fn(char) -> Option<RouteCaps> {
        match self {
            Self::Tight => route_caps_stair,
            Self::Overflow => route_caps_overflow,
            Self::OverflowEight => route_caps_overflow_eight,
            Self::Pair | Self::PairSix => route_caps_pair,
        }
    }

    /// A leaf geometry's caps (`stair` the fixed leaf's; the rectangle a test mode's).
    pub(crate) fn caps(self, stair: bool) -> fn(char) -> Option<RouteCaps> {
        if stair {
            self.stair_caps()
        } else {
            self.rect_caps()
        }
    }

    /// Rules 5, 6 and 9 at this profile: every routed stream within the rectangle and its arena
    /// within the staircase caps, every replaced group within its carried cap. `routes` are the
    /// routed (not fixed) streams; `group_cols` each group's member widths in member order.
    pub(crate) fn admits(
        self,
        classes: &[Option<char>],
        group_cols: &[Vec<usize>],
        routes: &[StreamRoute],
    ) -> Result<(), (usize, String)> {
        for route in routes {
            let rect = (self.rect_caps())(route.class)
                .ok_or_else(|| (5usize, format!("class {} has no caps", route.class)))?;
            check_caps(route, rect).map_err(|e| (5usize, e))?;
        }
        super::route2_open::carried_caps_at(classes, group_cols, self).map_err(|e| (6usize, e))?;
        for route in routes {
            let caps = (self.stair_caps())(route.class)
                .ok_or_else(|| (9usize, format!("class {} has no caps", route.class)))?;
            route_arena_at(route, caps).map_err(|e| (9usize, e))?;
        }
        Ok(())
    }

    /// A Pair statement takes [`Self::PairSix`] if all six carried ranks fit, or [`Self::Pair`].
    /// Solo statements take the first admitting solo profile. The last solo profile provides the
    /// named refusal when none admits. The caller enforces the rules on the selected profile.
    pub(crate) fn select(
        pair: bool,
        classes: &[Option<char>],
        group_cols: &[Vec<usize>],
        routes: &[StreamRoute],
    ) -> Self {
        if pair {
            if R2_PROFILES.contains(&Self::PairSix)
                && super::route2_open::carried_caps_at(classes, group_cols, Self::PairSix).is_ok()
            {
                return Self::PairSix;
            }
            return Self::Pair;
        }
        let one_machine = || R2_PROFILES.iter().copied().filter(|p| !p.is_pair());
        one_machine()
            .find(|p| p.admits(classes, group_cols, routes).is_ok())
            .or_else(|| one_machine().next_back())
            .unwrap_or(Self::Tight)
    }
}

const WALK_BINS: usize = 7;
const WALK_TREES: usize = 4;

/// The routed streams' caps: global F (40 units, 7 bins of 22), W (28 units, 7 bins of 4),
/// P (D11) at B1's page slot list in
/// one bin, and the last K at structural caps (five units, one bin). C, E and a full K have fixed
/// routes.
pub(crate) fn route_caps(class: char) -> Option<RouteCaps> {
    match class {
        'F' => Some(RouteCaps {
            units: 40,
            bins: 7,
            trees: 22,
            draws: 4,
            coords: 3,
            chunks: 8,
            slots: super::route2_counts::F_STEP_CAP,
            stair: None,
        }),
        'W' => Some(RouteCaps {
            units: WALK_BINS * WALK_TREES,
            bins: WALK_BINS,
            trees: WALK_TREES,
            draws: 4,
            coords: 3,
            chunks: 8,
            slots: super::route2_counts::W_STEP_CAP,
            stair: None,
        }),
        // D11 (the lead, 12-12): the page group is routed like F (its native tree order is member
        // order, not slot order). Census maxima, zero margin (`route2_p_route_shape_of_fresh_
        // statements`, 51 v0.3.1 statements, Oklahoma 21:46Z): one bin, no table ever chunked
        // (chunks 1, coords 0, draws 0), ladder steps 12; units / trees below. `draws` is 1,
        // not 0: the routed stream needs one draw slot a bin (`emit_routed_stream`; a bin of zero
        // combine draws keeps the state before it through the parity mux, as native).
        // Review R-ROUTE2-PAGE M1: units and trees come from B1's page slot list (`page_slots_total`),
        // so the routed stream takes every P group
        // admission takes (a page kind past its own list is refused there, `slot_schedule`). The
        // lists themselves are census maxima. `slots` is the ladder STEP cap, not B1 slots.
        'P' => {
            let page = slot_plan::page_slots_total();
            Some(RouteCaps {
                units: page,
                bins: 1,
                trees: page,
                draws: 1,
                coords: 0,
                chunks: 1,
                slots: super::route2_counts::P_STEP_CAP,
                stair: None,
            })
        }
        // The last-K piece: the tuple's LAST K group is routed like P; a full K before it keeps
        // its fixed route (`full_k_route`: `stream_routes` takes a fixed route before the caps,
        // and [`routed_caps_at`] skips it). Every cap is structural, from admission's own
        // constants, not a census: class K admits KECCAK_RND only at `FULL_K_ROW` (`class_of`)
        // and at most five a group (`slot_schedule`'s class-list check, `class_list('K')`; FULL's
        // count), so its plan is one bin of at most five unchunked trees (chunks 1, coords 0;
        // `draws` 1, the routed stream's one draw slot a bin) of height `FULL_K_ROW + 2` (as
        // `full_k_route`), i.e. `(FULL_K_ROW + 2) / 2` ladder steps (`check_caps` checks the
        // steps). Census (51 statements,
        // `route2_last_k_route_shape_of_fresh_statements` at 5eedaa18e): 1..=5 units, one bin,
        // trees <= 5, chunks 1, steps 9; LOCAL_BYTES is local-only (not a unit).
        'K' => {
            let k = slot_plan::FULL
                .iter()
                .find(|f| f.0 == "KECCAK_RND")
                .map_or(0, |f| f.1);
            Some(RouteCaps {
                units: k,
                bins: 1,
                trees: k,
                draws: 1,
                coords: 0,
                chunks: 1,
                slots: (FULL_K_ROW + 2).div_ceil(2),
                stair: None,
            })
        }
        _ => None,
    }
}

/// Group `g`'s routing caps under `caps_of` in the class string `classes`, `None` for a group on
/// a fixed route: a K group before the tuple's last is a full K (`full_k_route`); only the last K
/// is routed (its KECCAK_RND count is data).
pub(crate) fn routed_caps_at(
    classes: &str,
    g: usize,
    class: char,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Option<RouteCaps> {
    if class == 'K' && Some(g) != slot_plan::last_k(classes) {
        return None;
    }
    caps_of(class)
}

/// The routed groups of the class string `classes` under `caps_of` (group, class, caps), the ONE
/// list both descriptor sites read ([`descriptor_v2_with`], [`emit_descriptor_body`]). Emission-time
/// count assert (the last-K piece): among the K groups exactly the last one is routed when K is
/// a routed class, and no full K.
pub(crate) fn routed_groups(
    classes: &str,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<Vec<(usize, char, RouteCaps)>, String> {
    routed_groups_by(classes, caps_of, routed_caps_at)
}

/// [`routed_groups`] with the per-group selection as a parameter (production passes
/// [`routed_caps_at`]; a test passes a selector that also routes a full K, which the count check
/// refuses).
fn routed_groups_by(
    classes: &str,
    caps_of: fn(char) -> Option<RouteCaps>,
    select: fn(&str, usize, char, fn(char) -> Option<RouteCaps>) -> Option<RouteCaps>,
) -> Result<Vec<(usize, char, RouteCaps)>, String> {
    let out: Vec<(usize, char, RouteCaps)> = classes
        .chars()
        .enumerate()
        .filter_map(|(g, c)| select(classes, g, c, caps_of).map(|caps| (g, c, caps)))
        .collect();
    let ks: Vec<usize> = out.iter().filter(|x| x.1 == 'K').map(|x| x.0).collect();
    let want: Vec<usize> = match (slot_plan::last_k(classes), caps_of('K')) {
        (Some(g), Some(_)) => vec![g],
        _ => Vec::new(),
    };
    if ks != want {
        return Err(format!(
            "route 2: the routed K groups of {classes} are {ks:?}, not the last K {want:?}"
        ));
    }
    Ok(out)
}

/// The last-K piece: the tuple's last K group states at least one KECCAK_RND sender (B1 presence of
/// one of its first FULL-count slots); a K group of the closer alone (which `class_of` would
/// admit, and the native packer never states) is a named refusal here, before its routed stream
/// (one live bin of zero units has no execution at level 1).
pub(crate) fn check_last_k_senders(schedule: &slot_plan::SlotSchedule) -> Result<(), String> {
    let Some(g) = slot_plan::last_k(&schedule.classes) else {
        return Ok(());
    };
    let senders = slot_plan::FULL
        .iter()
        .find(|f| f.0 == "KECCAK_RND")
        .map_or(0, |f| f.1);
    let slots = group_slots(&schedule.classes, g)?;
    let present = slots.take(senders).any(|s| {
        schedule
            .records
            .get(slot_plan::RECORD_BYTES * s + 1)
            .is_some_and(|&p| p == 1)
    });
    if !present {
        return Err(format!(
            "route 2: the last K group (group {g}) has no KECCAK_RND sender (the closer alone)"
        ));
    }
    Ok(())
}

/// One tree of a routed stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Unit {
    /// Its table's index among the group's members.
    pub member: usize,
    /// Its table's B1 slot (record index in the block).
    pub slot: usize,
    /// Which chunk of its table, of how many.
    pub chunk: usize,
    pub chunks: usize,
    /// The tree's input variables, and its table's row variables.
    pub tree_vars: usize,
    pub row_vars: usize,
}

/// One routed stream's map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamRoute {
    pub group: usize,
    pub class: char,
    /// The trees in unit order (the proof's output order).
    pub units: Vec<Unit>,
    /// Per bin in opening order, its positions' unit ids.
    pub bins: Vec<Vec<usize>>,
    /// Per bin: one table at or over the bin cap (it sits alone).
    pub closed: Vec<bool>,
}

impl StreamRoute {
    /// Unit `u`'s position `(β, π)`.
    pub(crate) fn position_of(&self, u: usize) -> Option<(usize, usize)> {
        self.bins
            .iter()
            .enumerate()
            .find_map(|(beta, bin)| bin.iter().position(|&x| x == u).map(|pi| (beta, pi)))
    }
}

/// Every routed stream of an admitted frame (global F and W, in group order), from the native
/// planner. Refuses a stream past its class's caps (a named admission refusal: "route 2: a routed
/// stream past its caps").
pub(crate) fn stream_routes(
    frame: &crate::block_whir::BlockFrame,
    schedule: &slot_plan::SlotSchedule,
) -> Result<Vec<StreamRoute>, String> {
    stream_routes_checked(frame, schedule, true)
}

/// [`stream_routes`]; with `checked` false (a census) nothing is refused past the planner: the
/// kind degrees, fixed routes and caps are not checked, and the fixed classes' routes are returned
/// too.
pub(crate) fn stream_routes_checked(
    frame: &crate::block_whir::BlockFrame,
    schedule: &slot_plan::SlotSchedule,
    checked: bool,
) -> Result<Vec<StreamRoute>, String> {
    stream_routes_at(frame, schedule, checked, Some(route_caps))
}

/// Each group's member widths in member order (rule 6's and [`R2Profile::select`]'s input).
pub(crate) fn frame_group_cols(frame: &crate::block_whir::BlockFrame) -> Vec<Vec<usize>> {
    let mut at = 0usize;
    frame
        .sizes
        .iter()
        .map(|&size| {
            let cols = frame.order[at..at + size]
                .iter()
                .map(|&t| frame.shapes[t].0)
                .collect();
            at += size;
            cols
        })
        .collect()
}

/// D-160-R2-COVERAGE piece 2: the routed streams of an admitted frame and its profile
/// ([`R2Profile::select`]), every stream checked at that profile's rectangle.
pub(crate) fn stream_routes_profiled(
    frame: &crate::block_whir::BlockFrame,
    schedule: &slot_plan::SlotSchedule,
    pair: bool,
) -> Result<(Vec<StreamRoute>, R2Profile), String> {
    let routes = stream_routes_at(frame, schedule, true, None)?;
    let classes = slot_plan::frame_classes(frame);
    let profile = R2Profile::select(pair, &classes, &frame_group_cols(frame), &routes);
    for route in &routes {
        let caps = (profile.rect_caps())(route.class).ok_or("a routed class has caps")?;
        check_caps(route, caps)?;
    }
    Ok((routes, profile))
}

/// [`stream_routes`] checked at `profile`'s rectangle (rule 5 at the statement's profile).
pub(crate) fn stream_routes_of(
    frame: &crate::block_whir::BlockFrame,
    schedule: &slot_plan::SlotSchedule,
    profile: R2Profile,
) -> Result<Vec<StreamRoute>, String> {
    stream_routes_at(frame, schedule, true, Some(profile.rect_caps()))
}

/// [`stream_routes_checked`] with the rectangle `rect` (`None`: no caps check; the caller checks
/// them at the statement's profile).
fn stream_routes_at(
    frame: &crate::block_whir::BlockFrame,
    schedule: &slot_plan::SlotSchedule,
    checked: bool,
    rect: Option<fn(char) -> Option<RouteCaps>>,
) -> Result<Vec<StreamRoute>, String> {
    let multilinear::whir_chain::ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ..
    } = frame.config.format.argue
    else {
        return Err("route 2 routes a batched argue only".to_string());
    };
    if checked {
        super::route2_phase_c::check_kind_degrees(frame)?;
        check_full_k(schedule)?;
        check_last_k_senders(schedule)?;
        super::route2_open::check_opening_shapes(frame)?;
    }
    let last_k = slot_plan::last_k(&schedule.classes);
    let buses: &[u64] = if frame.local_base.is_some() {
        &crate::tables::local_bytes::LOCAL_BUSES
    } else {
        &[]
    };
    let refs = frame.airs.air_refs();
    let classes = slot_plan::frame_classes(frame);
    let mut out = Vec::new();
    let mut at = 0usize;
    for (g, &size) in frame.sizes.iter().enumerate() {
        let members = &frame.order[at..at + size];
        at += size;
        let class = classes[g].ok_or_else(|| format!("group {g}: no class"))?;
        let fixed = if class == 'K' && Some(g) != last_k {
            Some(full_k_route())
        } else {
            fixed_route(class)
        };
        let caps = route_caps(class);
        if caps.is_none() && fixed.is_none() {
            continue;
        }
        let layouts: Vec<_> = members
            .iter()
            .map(|&air| {
                let (w, v) = frame.shapes[air];
                crate::multilinear_prove::layout_of(refs[air], w, v)
                    .map_err(|e| format!("group {g}: layout {e:?}"))
            })
            .collect::<Result<_, _>>()?;
        let statements: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
        let split = if stark::multilinear_block::group_is_local(&statements, buses) {
            ClassTables::split(&statements, buses, false)
        } else {
            ClassTables::all(&statements)
        };
        let cs = split
            .statements(&statements)
            .map_err(|e| format!("group {g}: class statements {e:?}"))?;
        let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
        let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
        let slots = schedule
            .member_slots
            .get(g)
            .ok_or_else(|| format!("group {g}: no slot map"))?;
        let route = route_of_plan(g, class, &plan, &split.members, slots, bin_log_cells);
        if !checked {
            out.push(route);
            continue;
        }
        if let Some(f) = fixed {
            check_fixed_route(&route, &f)?;
            continue;
        }
        let caps = caps.expect("a routed class");
        if let Some(rect) = rect {
            check_caps(&route, rect(class).unwrap_or(caps))?;
        }
        check_route(&route)?;
        out.push(route);
    }
    Ok(out)
}

/// One routed stream's map from its class's argue plan (the native planner's bins): `members[t]`
/// is class table `t`'s index among the group's members, `slots[m]` member `m`'s B1 slot. Units
/// in plan order (each table's chunks), bins as the plan's, a bin closed when one table at or over
/// the bin cap sits alone.
pub(crate) fn route_of_plan(
    group: usize,
    class: char,
    plan: &stark::multilinear_table::ArguePlan,
    members: &[usize],
    slots: &[usize],
    bin_log_cells: u8,
) -> StreamRoute {
    let mut units = Vec::with_capacity(plan.trees());
    for (t, chunking) in plan.chunks.iter().enumerate() {
        let member = members[t];
        for chunk in 0..chunking.count {
            units.push(Unit {
                member,
                slot: slots[member],
                chunk,
                chunks: chunking.count,
                tree_vars: plan.tree_vars(t),
                row_vars: plan.shapes[t].num_vars,
            });
        }
    }
    let cap_cells = 1u128 << bin_log_cells.min(127);
    let bins: Vec<Vec<usize>> = plan
        .bins
        .iter()
        .map(|bin| {
            bin.iter()
                .flat_map(|&t| {
                    let first = plan.first_tree(t);
                    first..first + plan.chunks[t].count
                })
                .collect()
        })
        .collect();
    let closed = plan
        .bins
        .iter()
        .map(|bin| {
            bin.len() == 1
                && (plan.chunks[bin[0]].count as u128) << plan.tree_vars(bin[0]).min(120)
                    >= cap_cells
        })
        .collect();
    StreamRoute {
        group,
        class,
        units,
        bins,
        closed,
    }
}

/// Route 2, B7a (the real packer): a routed stream's proof words in [`hint_routed_wires`]' order.
/// The bus outputs in unit order (the proof's), zeros to `caps.units`; then per bin `β <
/// caps.bins`, per ladder slot `k < caps.slots`: its `2k` rounds of five values (a degree-3
/// round's 4th and 5th are zeros), then `2·T_β` half pieces (the step's live halves in native order,
/// zeros after). A dead bin, a dead slot and every unused value are canonical zeros (lever-B
/// review condition 4 (b)): level 1 refuses anything else there.
pub(crate) fn push_routed_words(
    words: &mut Vec<super::word::LfmWord>,
    bus_outputs: &[(crate::tables::types::FEE, crate::tables::types::FEE)],
    gkr: &[multilinear::gkr_lockstep::LockstepProof<crate::tables::types::GoldilocksExtension>],
    caps: RouteCaps,
) -> Result<(), String> {
    use super::word::ext_word;
    use crate::tables::types::FEE;
    let z = ext_word(&FEE::zero());
    if bus_outputs.len() > caps.units || gkr.len() > caps.bins {
        return Err(format!(
            "route 2: a routed stream's proof past its caps ({} outputs, {} bins; caps {} / {})",
            bus_outputs.len(),
            gkr.len(),
            caps.units,
            caps.bins
        ));
    }
    for (p, q) in bus_outputs {
        words.extend([ext_word(p), ext_word(q)]);
    }
    words.extend(std::iter::repeat_n(z, 2 * (caps.units - bus_outputs.len())));
    for beta in 0..caps.bins {
        let proof = gkr.get(beta);
        if proof.is_some_and(|p| p.layers.len() > caps.slots) {
            return Err(format!(
                "route 2: bin {beta}'s ladder past {} slots",
                caps.slots
            ));
        }
        let trees = caps.trees_at(beta);
        for k in 0..caps.slots {
            let layer = proof.and_then(|p| p.layers.get(k));
            let rounds = layer.map_or(&[][..], |l| l.sumcheck.rounds.as_slice());
            if layer.is_some() && rounds.len() != 2 * k {
                return Err(format!(
                    "route 2: bin {beta} step {k} has {} rounds, not {}",
                    rounds.len(),
                    2 * k
                ));
            }
            for r in 0..2 * k {
                let evals = rounds.get(r).map_or(&[][..], |x| x.evaluations.as_slice());
                if evals.len() > 5 {
                    return Err(format!(
                        "route 2: bin {beta} step {k}: a round of {}",
                        evals.len()
                    ));
                }
                words.extend(evals.iter().map(ext_word));
                words.extend(std::iter::repeat_n(z, 5 - evals.len()));
            }
            let halves = layer.map_or(&[][..], |l| l.halves.as_slice());
            if halves.len() > 2 * trees {
                return Err(format!(
                    "route 2: bin {beta} step {k}: {} halves past 2·{trees}",
                    halves.len()
                ));
            }
            for h in halves {
                words.extend([&h.p_lo, &h.p_hi, &h.q_lo, &h.q_hi].map(ext_word));
            }
            words.extend(std::iter::repeat_n(z, 4 * (2 * trees - halves.len())));
        }
    }
    Ok(())
}

/// Replays the native first-fit planner for one-tree local members. The authenticated unary
/// heights give each unit's cell count, saturated at the bin capacity. The descriptor
/// enforces boolean presence and height bits. A full or oversized unit consumes a new bin.
/// Bin positions are compacted in member order for the transcript.
pub(crate) fn emit_local_first_fit(
    b: &mut LfmBuilder,
    presence: &[Felt],
    unary: &[Vec<Felt>],
    bin_log_cells: u8,
    caps: RouteCaps,
) -> (Vec<(Felt, Vec<RoutedPosition>, Vec<Felt>)>, Vec<Felt>) {
    use crate::tables::types::FE;
    assert!(
        bin_log_cells <= 62,
        "local first-fit counts fit in the base field"
    );
    assert_eq!(presence.len(), caps.units, "one presence per local slot");
    assert_eq!(unary.len(), caps.units, "one height per local slot");
    assert_eq!(caps.bins, caps.units, "enough bins for all singletons");
    assert_eq!(caps.trees, caps.units, "enough positions for one full bin");
    assert!(caps.stair.is_none(), "rectangular local route");
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    let boundary = b.felt_const(FE::from(3u64 << bin_log_cells));
    let width = 2 * caps.slots + 2;
    let sentinel = caps.positions() * width;
    let mut starts = vec![b.felt_const(FE::from(sentinel as u64)); caps.units];
    let mut used = vec![zero; caps.bins];
    let mut positions = (0..caps.bins)
        .map(|_| {
            (0..caps.trees)
                .map(|_| RoutedPosition {
                    live: zero,
                    id: zero,
                    unary: vec![zero; 2 * caps.slots],
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    for (unit, (&present, height)) in presence.iter().zip(unary).enumerate() {
        assert_eq!(
            height.len(),
            2 * caps.slots,
            "the local height's unary width"
        );
        // 2^h = 1 + sum_{i<h} 2^i. Truncating the sum at the cap saturates the count.
        let size = height
            .iter()
            .take(usize::from(bin_log_cells))
            .enumerate()
            .fold(present, |size, (i, &live)| {
                let weight = b.felt_const(FE::from(1u64 << i));
                b.mul_add(live, weight, size)
            });
        let unit_id = b.felt_const(FE::from(unit as u64));
        let mut pending = present;
        for (bin, (used, row)) in used.iter_mut().zip(&mut positions).enumerate() {
            let total = b.add(*used, size);
            // With total in [0, 2*cap], the bit at 2*cap is set iff total <= cap.
            let slack = b.sub(boundary, total);
            let bit = usize::from(bin_log_cells) + 1;
            let fits = b.bit_dec(slack, bit + 1)[bit].as_felt();
            let place = b.mul(pending, fits);
            pending = b.sub(pending, place);
            *used = b.mul_add(place, size, *used);
            // Go backwards so each slot reads the previous occupancy of its predecessor.
            for i in (0..row.len()).rev() {
                let before = i.checked_sub(1).map_or(one, |j| row[j].live);
                let pos = &mut row[i];
                let free = b.sub(before, pos.live);
                let take = b.mul(place, free);
                pos.live = b.add(pos.live, take);
                pos.id = b.mul_add(take, unit_id, pos.id);
                for (cell, &live) in pos.unary.iter_mut().zip(height) {
                    *cell = b.mul_add(take, live, *cell);
                }
                let index = caps.position_index(bin, i) * width;
                let offset = b.felt_const(-FE::from((sentinel - index) as u64));
                starts[unit] = b.mul_add(take, offset, starts[unit]);
            }
        }
        b.assert_eq(pending, zero);
    }
    let heads = positions
        .into_iter()
        .map(|bin| (bin[0].live, bin, vec![zero]))
        .collect();
    (heads, starts)
}

/// Route 2, B7a: a routed stream's proof wires from `arena` at `*at` ([`push_routed_words`]'
/// order) over the descriptor's bin heads ([`emit_route_cells`]): `caps.units` outputs, then each
/// bin's slots (bin β at `T_β` positions).
#[allow(clippy::type_complexity)]
pub(crate) fn hint_routed_wires(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    heads: Vec<(Felt, Vec<RoutedPosition>, Vec<Felt>)>,
    caps: RouteCaps,
) -> (Vec<(Ext, Ext)>, Vec<RoutedBin>) {
    use super::route2_bin::BinSlotWires;
    let mut ext = |b: &mut LfmBuilder| {
        *at += 1;
        b.hint_word(arena, *at - 1).as_ext()
    };
    let outputs: Vec<(Ext, Ext)> = (0..caps.units).map(|_| (ext(b), ext(b))).collect();
    let bins = heads
        .into_iter()
        .map(|(live, positions, draws)| {
            let trees = positions.len();
            let slots = (0..caps.slots)
                .map(|k| BinSlotWires {
                    rounds: (0..2 * k)
                        .map(|_| core::array::from_fn(|_| ext(b)))
                        .collect(),
                    stream: (0..2 * trees)
                        .map(|_| core::array::from_fn(|_| ext(b)))
                        .collect(),
                })
                .collect();
            RoutedBin {
                live,
                positions,
                slots,
                draws,
            }
        })
        .collect();
    (outputs, bins)
}

/// Route 2, B7a: one routed group's phase G in the real leaf. [`emit_routed_stream`] on the group's
/// fork, then each class table `t`'s claim in the native form (its `s'` without the front padding,
/// then its chunks' point at the tree's variables) and its output (its tree's, or its chunks'
/// fractions added, as [`super::whir_batch::emit_ladders`] returns them). `route` gives each
/// table's chunk count and tree height: the per-block plan's constants, until phase C is at data
/// shape. Returns the claims, the outputs and the transcript pair after the stream.
#[allow(clippy::type_complexity)]
pub(crate) fn emit_routed_group_g(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    outputs: &[(Ext, Ext)],
    bins: &[RoutedBin],
    members: &[RoutedMember],
    route: &StreamRoute,
) -> (
    Vec<super::whir_batch::ClassClaim>,
    Vec<(Ext, Ext)>,
    DualState,
) {
    let (claims, outputs, dual, _) = emit_routed_group_g_members(
        b,
        transcript,
        outputs,
        bins,
        members,
        route,
        &StreamEntry::default(),
    );
    (claims, outputs, dual)
}

/// [`emit_routed_group_g`], also returning the routed stream's per-member claims (route 2's
/// phase C at data shape reads them: [`super::route2_phase_c::emit_phase_c_in_leaf`]).
#[allow(clippy::type_complexity)]
pub(crate) fn emit_routed_group_g_members(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    outputs: &[(Ext, Ext)],
    bins: &[RoutedBin],
    members: &[RoutedMember],
    route: &StreamRoute,
    entry: &StreamEntry,
) -> (
    Vec<super::whir_batch::ClassClaim>,
    Vec<(Ext, Ext)>,
    DualState,
    Vec<MemberClaim>,
) {
    let (claims, dual) = emit_routed_stream_entry(
        b,
        transcript,
        outputs,
        bins,
        members,
        RouteMutation::Honest,
        entry,
    );
    let mut out_claims = Vec::new();
    let mut out_outputs = Vec::new();
    let fold = !entry.positions_only;
    for (u, unit) in route.units.iter().enumerate() {
        if unit.chunk != 0 {
            continue;
        }
        let m = out_claims.len();
        let c = &claims[m];
        let l = coords_of(unit.chunks);
        let point: Vec<Ext> = c.combine[c.combine.len() - l..]
            .iter()
            .chain(&c.point[..unit.tree_vars])
            .copied()
            .collect();
        out_claims.push((point, c.p, c.q));
        // Lane r2e2e-25 (the leaf tail's group side): with `positions_only` the per-table folds
        // (one a present multi-chunk table: per-block instructions) are not emitted; the caller
        // takes the bus fractions per routed POSITION ([`emit_position_fractions`]).
        if fold {
            out_outputs.push(if unit.chunks == 1 {
                outputs[u]
            } else {
                super::whir_batch::emit_add_fractions(b, &outputs[u..u + unit.chunks])
            });
        }
    }
    (out_claims, out_outputs, dual, claims)
}

/// Lever A (D-ROUTE2-COST): the classes whose ladder is the entry's constant, emitted on today's
/// straight ladder (no bounded machinery): C (six CPU tables at row height 21, each three chunks of
/// tree height 24, a bin each) and E (seven ECDAS tables at row height 17, tree height 25, in bins of
/// 2, 2, 2, 1). The host route a group of the class must have; admission refuses any other
/// ([`check_fixed_route`]). MEASURED on the 51 v0.3.1 statements
/// (`route2_b4b_routes_of_fresh_statements`). The B1 slot cells of these groups are the same
/// constants in the program ([`emit_fixed_class_cells`]).
pub(crate) fn fixed_route(class: char) -> Option<StreamRoute> {
    let (tables, chunks, row_vars, tree_vars, bins): (usize, usize, usize, usize, Vec<Vec<usize>>) =
        match class {
            'C' => (
                6,
                3,
                21,
                24,
                (0..6).map(|t| (3 * t..3 * t + 3).collect()).collect(),
            ),
            'E' => (
                7,
                1,
                17,
                25,
                vec![vec![0, 1], vec![2, 3], vec![4, 5], vec![6]],
            ),
            _ => return None,
        };
    let units = (0..tables)
        .flat_map(|m| {
            (0..chunks).map(move |c| Unit {
                member: m,
                slot: 0,
                chunk: c,
                chunks,
                tree_vars,
                row_vars,
            })
        })
        .collect();
    Some(StreamRoute {
        group: 0,
        class,
        units,
        closed: vec![false; bins.len()],
        bins,
    })
}

/// The B1 row height and slot count a fixed class's slots state (every slot present).
pub(crate) fn fixed_slots(class: char) -> Option<(usize, usize)> {
    fixed_route(class).map(|r| {
        let tables = r.units.iter().filter(|u| u.chunk == 0).count();
        (r.units[0].row_vars, tables)
    })
}

/// Admission: a fixed class's group has exactly its class's route (members, chunks, tree and row
/// heights, bins), ignoring the group index and the members' B1 slots. A named refusal otherwise.
pub(crate) fn check_fixed_route(route: &StreamRoute, fixed: &StreamRoute) -> Result<(), String> {
    fn strip(r: &StreamRoute) -> (Vec<(usize, usize, usize, usize, usize)>, &Vec<Vec<usize>>) {
        (
            r.units
                .iter()
                .map(|u| (u.member, u.chunk, u.chunks, u.tree_vars, u.row_vars))
                .collect(),
            &r.bins,
        )
    }
    if strip(route) != strip(fixed) || route.closed != fixed.closed {
        return Err(format!(
            "route 2: a {} group off its class's fixed ladder (group {}: {} trees in bins {:?})",
            route.class,
            route.group,
            route.units.len(),
            route.bins
        ));
    }
    Ok(())
}

/// Level 1: a fixed class's B1 slot cells are the program's constants (every slot present, at the
/// class's row height), so the straight ladder compiled for those heights verifies the statement
/// the digest names. A statement with another height has no execution. `None` for other classes.
pub(crate) fn emit_fixed_class_cells(
    b: &mut LfmBuilder,
    slots: &[super::route2_descriptor::SlotCells],
    class: char,
) -> Option<()> {
    use crate::tables::types::FE;
    let (row_vars, tables) = fixed_slots(class)?;
    assert_eq!(slots.len(), tables, "the class's slots");
    let one = b.felt_const(FE::one());
    let h = b.felt_const(FE::from(row_vars as u64));
    for s in slots {
        b.assert_eq(s.presence, one);
        b.assert_eq(s.height, h);
    }
    Some(())
}

/// Lever A, typed full K: the row height of every slot of a full K group (five KECCAK_RND senders
/// and the LOCAL_BYTES closer, all present). MEASURED: every K group but the tuple's last is full on
/// the 51 v0.3.1 statements (246 / 246, `route2_lever_a_k_shapes_of_fresh_statements`).
pub(crate) const FULL_K_ROW: usize = 16;

/// The global route of a full K group: the five senders' trees (row 16 + 2 interaction bits) in
/// one bin. The local stream (five single-tree bins at 26 and the closer at 18) is the same
/// deterministic plan of the same shapes.
pub(crate) fn full_k_route() -> StreamRoute {
    StreamRoute {
        group: 0,
        class: 'K',
        units: (0..5)
            .map(|member| Unit {
                member,
                slot: 0,
                chunk: 0,
                chunks: 1,
                tree_vars: FULL_K_ROW + 2,
                row_vars: FULL_K_ROW,
            })
            .collect(),
        bins: vec![(0..5).collect()],
        closed: vec![false],
    }
}

/// Admission, lever A typed full K: every K group but the tuple's last has all its slots present
/// at [`FULL_K_ROW`] (B1 records: presence byte 1, height byte 2). A named refusal otherwise.
pub(crate) fn check_full_k(schedule: &slot_plan::SlotSchedule) -> Result<(), String> {
    let last_k = slot_plan::last_k(&schedule.classes);
    for (g, class) in schedule.classes.chars().enumerate() {
        if class != 'K' || Some(g) == last_k {
            continue;
        }
        for s in group_slots(&schedule.classes, g)? {
            let rec =
                &schedule.records[slot_plan::RECORD_BYTES * s..slot_plan::RECORD_BYTES * (s + 1)];
            if rec[1] != 1 || usize::from(rec[2]) != FULL_K_ROW {
                return Err(format!(
                    "route 2: a K group before the last is not full (group {g}, slot {s}: present {}, height {}; a full K group has every slot present at {FULL_K_ROW})",
                    rec[1], rec[2]
                ));
            }
        }
    }
    Ok(())
}

/// Level 1: a full K group's B1 slot cells are the program's constants (every slot present at
/// [`FULL_K_ROW`]), so the straight ladder compiled for those heights verifies it. Another
/// presence or height has no execution.
pub(crate) fn emit_full_k_cells(b: &mut LfmBuilder, slots: &[super::route2_descriptor::SlotCells]) {
    use crate::tables::types::FE;
    assert_eq!(slots.len(), 6, "a K group's six slots");
    let one = b.felt_const(FE::one());
    let h = b.felt_const(FE::from(FULL_K_ROW as u64));
    for s in slots {
        b.assert_eq(s.presence, one);
        b.assert_eq(s.height, h);
    }
}

/// A routed stream within `caps` (inclusive): at most `caps.units` units, `caps.bins` bins and
/// `caps.trees_at(β)` trees in bin β. A named admission refusal otherwise.
pub(crate) fn check_caps(route: &StreamRoute, caps: RouteCaps) -> Result<(), String> {
    let widest = route.bins.iter().map(Vec::len).max().unwrap_or(0);
    let over_stair = route.bins.len() <= caps.bins
        && route
            .bins
            .iter()
            .enumerate()
            .any(|(beta, bin)| bin.len() > caps.trees_at(beta));
    // Review R-ROUTE2-LASTK L3: the ladder steps a bin (a tree of `v` variables takes `⌈v/2⌉`)
    // within the caps' slots, by name, never truncated by the route arena's height cells.
    let steps = route
        .units
        .iter()
        .map(|u| u.tree_vars.div_ceil(2))
        .max()
        .unwrap_or(0);
    if steps > caps.slots {
        return Err(format!(
            "route 2: a routed stream past its step cap (group {}, class {}: {steps} ladder steps, cap {})",
            route.group, route.class, caps.slots
        ));
    }
    if route.units.len() > caps.units || route.bins.len() > caps.bins || over_stair {
        return Err(format!(
            "route 2: a routed stream past its caps (group {}, class {}: {} units, {} bins, {widest} trees a bin; caps {}/{}/{})",
            route.group,
            route.class,
            route.units.len(),
            route.bins.len(),
            caps.units,
            caps.bins,
            caps.stair
                .map_or(caps.trees.to_string(), |x| format!("{x:?}"))
        ));
    }
    Ok(())
}

/// The route invariants level 1 relies on (named admission refusals): every unit at exactly one
/// position, a bin's tables in member order with a table's chunks adjacent and in order in one
/// bin (a split bundle is refused), live bins non-empty, and a unit's chunk fields consistent.
pub(crate) fn check_route(r: &StreamRoute) -> Result<(), String> {
    let refuse = |why: String| {
        Err(format!(
            "route 2: a malformed route (group {}): {why}",
            r.group
        ))
    };
    let mut seen = vec![0usize; r.units.len()];
    for (beta, bin) in r.bins.iter().enumerate() {
        if bin.is_empty() {
            return refuse(format!("bin {beta} is empty"));
        }
        for &u in bin {
            match seen.get_mut(u) {
                Some(n) => *n += 1,
                None => return refuse(format!("unit id {u} past the units")),
            }
        }
        for w in bin.windows(2) {
            let (a, b) = (&r.units[w[0]], &r.units[w[1]]);
            let same = a.member == b.member;
            if (same && b.chunk != a.chunk + 1) || (!same && a.member > b.member) {
                return refuse(format!(
                    "bin {beta}: order broken at units {} {}",
                    w[0], w[1]
                ));
            }
        }
    }
    if let Some(u) = seen.iter().position(|&n| n != 1) {
        return refuse(format!("unit {u} not at exactly one position"));
    }
    for (u, unit) in r.units.iter().enumerate() {
        if unit.chunk >= unit.chunks {
            return refuse(format!("unit {u}: chunk {} of {}", unit.chunk, unit.chunks));
        }
        if unit.chunk + 1 < unit.chunks {
            let Some(next) = r.units.get(u + 1) else {
                return refuse(format!("unit {u}: a table's last chunks missing"));
            };
            let (pa, pb) = (r.position_of(u), r.position_of(u + 1));
            if next.member != unit.member
                || next.chunk != unit.chunk + 1
                || pa.map(|p| p.0) != pb.map(|p| p.0)
                || pb.map(|p| p.1) != pa.map(|p| p.1 + 1)
            {
                return refuse(format!("unit {u}: a table's chunks split (a split bundle)"));
            }
        }
    }
    Ok(())
}

/// `ℓ`: a table's combine coordinates.
fn coords_of(chunks: usize) -> usize {
    chunks.next_power_of_two().trailing_zeros() as usize
}

/// One routed stream's descriptor cells at its class's caps, in level 1's hint order
/// ([`emit_route_cells`]), and the words hashed (all but the positions' unary height cells):
/// - header: group, class, units, bins;
/// - per bin: live, the combine draw count in unary (`draws` cells);
/// - per position `(β, π)`: live, unit id, tree height (then its `2K` unary cells, not hashed);
/// - per table (member, `units` of them): present, its B1 slot, chunks `c`, `c` in unary
///   (`chunks` cells), each chunk's LEAF start (`pos·w`, else the sentinel `B·T·w`), each
///   coordinate's DRAWS index (`coords − ℓ` sentinels `B·D`, then its draws).
///
/// Refuses a table past the combine caps (a named admission refusal).
pub(crate) fn route_arena(route: &StreamRoute) -> Result<(Vec<u64>, Vec<u64>), String> {
    route_arena_at(route, route_caps(route.class).ok_or("not a routed class")?)
}

/// [`route_arena`] at the caps `caps` (the production caps are [`route_caps`]; tests shrink them).
/// Refuses a route past `caps` or malformed ([`check_caps`], [`check_route`]).
/// Test only: the chunk-presence assert of [`emit_route_cells`] dropped (the twin of its
/// refusal test).
#[cfg(test)]
pub(crate) mod chunk_presence {
    std::thread_local! {
        static DROPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    pub(crate) fn get() -> bool {
        DROPPED.with(std::cell::Cell::get)
    }
    pub(crate) fn set(on: bool) {
        DROPPED.with(|c| c.set(on));
    }
}

/// Where routed member `u`'s first word (its presence; the slot word follows) sits in
/// [`route_arena_at`]'s arena: the header, every bin's live bit and draw unary, every position's
/// three words and unary height, then `3 + 2·chunks + coords` words a member.
pub(crate) fn route_member_word(caps: RouteCaps, u: usize) -> usize {
    4 + caps.bins * (1 + caps.draws)
        + caps.positions() * (3 + 2 * caps.slots)
        + u * (3 + 2 * caps.chunks + caps.coords)
}

pub(crate) fn route_arena_at(
    route: &StreamRoute,
    caps: RouteCaps,
) -> Result<(Vec<u64>, Vec<u64>), String> {
    check_caps(route, caps)?;
    check_route(route)?;
    let (mut arena, mut hashed) = (Vec::new(), Vec::new());
    let mut both = |arena: &mut Vec<u64>, w: &[u64]| {
        arena.extend_from_slice(w);
        hashed.extend_from_slice(w);
    };
    both(
        &mut arena,
        &[
            route.group as u64,
            u64::from(route.class as u8),
            route.units.len() as u64,
            route.bins.len() as u64,
        ],
    );
    // Tables in member order: (first unit, chunks).
    let tables: Vec<(usize, usize)> = route
        .units
        .iter()
        .enumerate()
        .filter(|(_, u)| u.chunk == 0)
        .map(|(i, u)| (i, u.chunks))
        .collect();
    let bin_of = |u: usize| route.position_of(u).map(|p| p.0);
    for beta in 0..caps.bins {
        let draws: usize = tables
            .iter()
            .filter(|t| bin_of(t.0) == Some(beta))
            .map(|t| coords_of(t.1))
            .sum();
        if draws > caps.draws {
            return Err(format!(
                "route 2: a routed stream past its combine caps (group {}, bin {beta}: {draws} draws, cap {})",
                route.group, caps.draws
            ));
        }
        both(&mut arena, &[u64::from(beta < route.bins.len())]);
        let unary: Vec<u64> = (0..caps.draws).map(|d| u64::from(draws > d)).collect();
        both(&mut arena, &unary);
    }
    for beta in 0..caps.bins {
        for pi in 0..caps.trees_at(beta) {
            let (live, id, h) = match route.bins.get(beta).and_then(|b| b.get(pi)) {
                Some(&u) => (1, u, route.units[u].tree_vars),
                None => (0, 0, 0),
            };
            both(&mut arena, &[live, id as u64, h as u64]);
            arena.extend((1..=2 * caps.slots).map(|j| u64::from(h >= j)));
        }
    }
    let width = 2 * caps.slots + 2;
    let leaf_sentinel = (caps.positions() * width) as u64;
    let draw_sentinel = (caps.bins * caps.draws) as u64;
    for m in 0..caps.units {
        let Some(&(first, c)) = tables.get(m) else {
            both(&mut arena, &[0, 0, 0]);
            both(&mut arena, &vec![0; caps.chunks]);
            both(&mut arena, &vec![leaf_sentinel; caps.chunks]);
            both(&mut arena, &vec![draw_sentinel; caps.coords]);
            continue;
        };
        let l = coords_of(c);
        if c > caps.chunks || l > caps.coords {
            return Err(format!(
                "route 2: a routed stream past its combine caps (group {}, a table of {c} chunks)",
                route.group
            ));
        }
        both(&mut arena, &[1, route.units[first].slot as u64, c as u64]);
        let unary: Vec<u64> = (0..caps.chunks).map(|j| u64::from(c > j)).collect();
        both(&mut arena, &unary);
        let starts: Vec<u64> = (0..caps.chunks)
            .map(|j| {
                if j < c {
                    route
                        .position_of(first + j)
                        .map_or(leaf_sentinel, |(beta, pi)| {
                            (caps.position_index(beta, pi) * width) as u64
                        })
                } else {
                    leaf_sentinel
                }
            })
            .collect();
        both(&mut arena, &starts);
        let beta = bin_of(first).ok_or("a table in no bin")?;
        let before: usize = tables[..m]
            .iter()
            .filter(|t| bin_of(t.0) == Some(beta))
            .map(|t| coords_of(t.1))
            .sum();
        let at: Vec<u64> = (0..caps.coords)
            .map(|i| {
                if i < caps.coords - l {
                    draw_sentinel
                } else {
                    (beta * caps.draws + before + i - (caps.coords - l)) as u64
                }
            })
            .collect();
        both(&mut arena, &at);
    }
    Ok((arena, hashed))
}

/// The descriptor v2 prefix: B1's, version 2, the profile byte at 54.
pub(crate) fn descriptor_v2_prefix(classes: &str, profile: u8) -> Result<[u8; 64], String> {
    let mut prefix = super::route2_descriptor::descriptor_prefix(classes)?;
    prefix[32..40]
        .copy_from_slice(&super::route2_descriptor::suite_version(DESCRIPTOR_V2).to_be_bytes());
    prefix[54] = profile;
    Ok(prefix)
}

/// Descriptor v2: the version-2 prefix, then the admitted statement's identity
/// ([`super::route2_descriptor::identity_words`]: four big-endian words of its 32 bytes; its ten
/// `u32` limbs in a 40-byte build), B1's record words and every routed stream's hashed words
/// ([`route_arena`]); its digest ([`super::route2_descriptor::desc_hash`]); and the arena level 1
/// reads ([`emit_descriptor_v2`]).
pub(crate) fn descriptor_v2(
    statement_id: &DescDigest,
    profile: u8,
    schedule: &slot_plan::SlotSchedule,
    routes: &[StreamRoute],
) -> Result<(Vec<u64>, DescDigest, Vec<u64>), String> {
    descriptor_v2_with(statement_id, profile, schedule, routes, route_caps)
}

/// [`descriptor_v2`] under the caps `caps_of` (production: [`route_caps`]). `routes` must be the
/// schedule's routed streams in group order, one for each group `caps_of` routes.
pub(crate) fn descriptor_v2_with(
    statement_id: &DescDigest,
    profile: u8,
    schedule: &slot_plan::SlotSchedule,
    routes: &[StreamRoute],
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<(Vec<u64>, DescDigest, Vec<u64>), String> {
    let b1 = super::route2_descriptor::descriptor_of(schedule)?;
    let prefix = descriptor_v2_prefix(&schedule.classes, profile)?;
    let mut words: Vec<u64> = super::route2_descriptor::identity_words(statement_id);
    let mut arena = words.clone();
    arena.extend(super::route2_descriptor::descriptor_arena(&b1.words));
    words.extend_from_slice(&b1.words);
    let routed: Vec<(usize, char)> = routed_groups(&schedule.classes, caps_of)?
        .into_iter()
        .map(|(g, c, _)| (g, c))
        .collect();
    let stated: Vec<(usize, char)> = routes.iter().map(|r| (r.group, r.class)).collect();
    if routed != stated {
        return Err(format!(
            "route 2: the routed streams {stated:?} are not the tuple's {routed:?}"
        ));
    }
    for r in routes {
        let (a, h) = route_arena_at(r, caps_of(r.class).ok_or("not a routed class")?)?;
        arena.extend(a);
        words.extend(h);
    }
    let digest = super::route2_descriptor::desc_hash(&prefix, &words);
    Ok((words, digest, arena))
}

/// One routed stream's cells at level 1, from `arena` words `*at..` in [`route_arena`]'s order:
/// the header checked against the tuple's constants (group, class), the live bits, the unary
/// cells and the chunk masks held boolean (unary non-increasing), each position's height cells
/// summing to its height word. Everything else is bound by the digest. Returns the bins' heads
/// (live, positions, draw cells), the tables, and the words to hash.
#[allow(clippy::type_complexity)]
pub(crate) fn emit_route_cells(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    group: usize,
    class: char,
    caps: RouteCaps,
) -> Result<
    (
        Vec<(Felt, Vec<RoutedPosition>, Vec<Felt>)>,
        Vec<RoutedMember>,
        Vec<Felt>,
    ),
    String,
> {
    use super::mask;
    use crate::tables::types::FE;
    let mut hint = |b: &mut LfmBuilder| {
        *at += 1;
        b.hint_felt(arena, *at - 1)
    };
    // Review R-ROUTE2-D10 I1: fail closed. Each unit's chunk-presence tie reads its first chunk
    // cell; a class with units and no chunk cells would skip it silently.
    if caps.units > 0 && caps.chunks == 0 {
        return Err(format!(
            "route 2: class {class}: {} units and no chunk cells (the chunk-presence tie)",
            caps.units
        ));
    }
    let mut hashed = Vec::new();
    let header: Vec<Felt> = (0..4).map(|_| hint(b)).collect();
    for (cell, v) in header[..2]
        .iter()
        .zip([group as u64, u64::from(class as u8)])
    {
        let c = b.felt_const(FE::from(v));
        b.assert_eq(*cell, c);
    }
    hashed.extend_from_slice(&header);
    let boolean = |b: &mut LfmBuilder, x: Felt| match mask::presence_cell(b, x) {
        mask::Presence::Cell(p) => p,
        mask::Presence::Const(_) => unreachable!("a cell"),
    };
    let unary = |b: &mut LfmBuilder, cells: Vec<Felt>| match mask::height_cells(b, cells) {
        mask::Height::Cell(c) => c,
        mask::Height::Const { .. } => unreachable!("cells"),
    };
    let mut lives = Vec::with_capacity(caps.bins);
    for _ in 0..caps.bins {
        let live = hint(b);
        let live = boolean(b, live);
        let cells: Vec<Felt> = (0..caps.draws).map(|_| hint(b)).collect();
        let draws = unary(b, cells);
        hashed.push(live);
        hashed.extend_from_slice(&draws);
        lives.push((live, draws));
    }
    let zero = b.felt_const(FE::zero());
    let mut heads = Vec::with_capacity(caps.bins);
    for (beta, (live, draws)) in lives.into_iter().enumerate() {
        let positions = (0..caps.trees_at(beta))
            .map(|_| {
                let w: Vec<Felt> = (0..3).map(|_| hint(b)).collect();
                let l = boolean(b, w[0]);
                hashed.extend_from_slice(&w);
                let cells: Vec<Felt> = (0..2 * caps.slots).map(|_| hint(b)).collect();
                let cells = unary(b, cells);
                let mut sum = zero;
                for &u in &cells {
                    sum = b.add(sum, u);
                }
                b.assert_eq(sum, w[2]);
                RoutedPosition {
                    live: l,
                    id: w[1],
                    unary: cells,
                }
            })
            .collect();
        heads.push((live, positions, draws));
    }
    let members = (0..caps.units)
        .map(|_| {
            let w: Vec<Felt> = (0..3).map(|_| hint(b)).collect();
            let present = boolean(b, w[0]);
            hashed.extend_from_slice(&w);
            let cells: Vec<Felt> = (0..caps.chunks).map(|_| hint(b)).collect();
            let chunks = unary(b, cells);
            // Review R-ROUTE2-WALK L4: a unit's chunk count (which gates phase G) is at least one
            // exactly when it is present: `[c ≥ 1] = present`.
            #[cfg(test)]
            let tie = !chunk_presence::get();
            #[cfg(not(test))]
            let tie = true;
            // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the
            // `routed-present-flip-nochunk*` arms drop this assert.
            #[cfg(feature = "r2-fault")]
            let tie = tie
                && !super::route2_open::r2_fault_word().is_some_and(|w| {
                    w.starts_with("routed-present-flip-nochunk")
                        || w.starts_with("routed-local-present-flip-nochunk")
                });
            if tie {
                b.assert_eq(chunks[0], present);
            }
            hashed.extend_from_slice(&chunks);
            let leaf_at: Vec<Felt> = (0..caps.chunks).map(|_| hint(b)).collect();
            hashed.extend_from_slice(&leaf_at);
            let draw_at: Vec<Felt> = (0..caps.coords).map(|_| hint(b)).collect();
            hashed.extend_from_slice(&draw_at);
            RoutedMember {
                present,
                slot: w[1],
                chunks,
                leaf_at,
                draw_at,
            }
        })
        .collect();
    Ok((heads, members, hashed))
}

/// Level 1's descriptor v2 for the class sequence `classes` from `arena` words `base..`
/// ([`descriptor_v2`]'s arena): the statement identity's four words, B1's slot cells
/// ([`super::route2_descriptor::read_slot_cells`]), each F and W group's routed-stream cells
/// ([`emit_route_cells`]), hashed under the v2 prefix (a program constant); the digest is
/// published. Returns the slot cells, each routed stream's cells and the digest.
#[allow(clippy::type_complexity)]
pub(crate) fn emit_descriptor_v2(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
) -> Result<
    (
        Vec<super::route2_descriptor::SlotCells>,
        Vec<(
            Vec<(Felt, Vec<RoutedPosition>, Vec<Felt>)>,
            Vec<RoutedMember>,
        )>,
        super::edsl::Blake3Digest,
    ),
    String,
> {
    emit_descriptor_v2_with(b, arena, base, classes, profile, route_caps)
        .map(|v| (v.slots, v.routes, v.digest))
}

/// Descriptor v2's level-1 cells ([`emit_descriptor_v2_with`]).
pub(crate) struct DescriptorV2Cells {
    pub slots: Vec<super::route2_descriptor::SlotCells>,
    /// Each routed stream's (group, bins' heads, members), in group order.
    pub routes: Vec<(
        Vec<(Felt, Vec<RoutedPosition>, Vec<Felt>)>,
        Vec<RoutedMember>,
    )>,
    pub groups: Vec<(usize, char)>,
    pub digest: super::edsl::Blake3Digest,
    /// The arena word after the descriptor's.
    pub end: u32,
}

/// [`emit_descriptor_v2`] under the caps `caps_of` (production: [`route_caps`]), also returning
/// the routed streams' groups and the arena word after the descriptor.
pub(crate) fn emit_descriptor_v2_with(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<DescriptorV2Cells, String> {
    let prefix = descriptor_v2_prefix(classes, profile)?;
    let (hashed, body) = emit_descriptor_body(b, arena, base, classes, caps_of)?;
    let digest = super::route2_descriptor::emit_desc_hash(b, &prefix, &hashed);
    for &cell in digest.cells() {
        b.public(cell);
    }
    Ok(body.with_digest(digest))
}

/// The descriptor version that adds the opening record (D-ROUTE2-OPENINGS section 2).
pub(crate) const DESCRIPTOR_V3: u64 = 3;

/// Descriptor v3: v2's words, then the opening record ([`super::route2_open::opening_record`])
/// under the version-3 prefix; its digest; and the arena level 1 reads
/// ([`emit_descriptor_v3_with`]). `openings` is every group's `(h, t)`
/// ([`super::route2_open::check_opening_shapes`]).
pub(crate) fn descriptor_v3_with(
    statement_id: &DescDigest,
    profile: u8,
    schedule: &slot_plan::SlotSchedule,
    routes: &[StreamRoute],
    caps_of: fn(char) -> Option<RouteCaps>,
    openings: &[(usize, usize)],
) -> Result<(Vec<u64>, DescDigest, Vec<u64>), String> {
    let (mut words, _, mut arena) =
        descriptor_v2_with(statement_id, profile, schedule, routes, caps_of)?;
    let record = super::route2_open::opening_record(&schedule.classes, openings)?;
    words.extend_from_slice(&record);
    arena.extend_from_slice(&record);
    let prefix = versioned_prefix(&schedule.classes, profile, DESCRIPTOR_V3)?;
    let digest = super::route2_descriptor::desc_hash(&prefix, &words);
    Ok((words, digest, arena))
}

/// Descriptor v2's prefix under the version `v` (v3, v4, v5 share its layout), in the build's
/// version space ([`super::route2_descriptor::suite_version`]).
pub(crate) fn versioned_prefix(classes: &str, profile: u8, v: u64) -> Result<[u8; 64], String> {
    let mut prefix = descriptor_v2_prefix(classes, profile)?;
    prefix[32..40].copy_from_slice(&super::route2_descriptor::suite_version(v).to_be_bytes());
    Ok(prefix)
}

/// The descriptor encoding with the member record (D-ROUTE2-OPENINGS piece 8b): v3 and every
/// slot's member ordinal and pieces ([`super::route2_open::member_record`]).
pub(crate) const DESCRIPTOR_V4: u64 = 4;

/// Descriptor v4: v3's words, then the member record ([`super::route2_open::member_record`] of
/// the admitted frame), hashed under the version-4 prefix; the arena level 1 reads
/// ([`emit_descriptor_v4_with`]).
pub(crate) fn descriptor_v4_with(
    statement_id: &DescDigest,
    profile: u8,
    schedule: &slot_plan::SlotSchedule,
    routes: &[StreamRoute],
    caps_of: fn(char) -> Option<RouteCaps>,
    openings: &[(usize, usize)],
    members: &[u64],
) -> Result<(Vec<u64>, DescDigest, Vec<u64>), String> {
    let (mut words, _, mut arena) =
        descriptor_v3_with(statement_id, profile, schedule, routes, caps_of, openings)?;
    words.extend_from_slice(members);
    arena.extend_from_slice(members);
    let prefix = versioned_prefix(&schedule.classes, profile, DESCRIPTOR_V4)?;
    let digest = super::route2_descriptor::desc_hash(&prefix, &words);
    Ok((words, digest, arena))
}

/// Descriptor v4's level-1 cells: v3's and every slot's member record cells.
pub(crate) struct DescriptorV4Cells {
    pub v3: DescriptorV3Cells,
    pub members: Vec<super::route2_open::MemberRecordCells>,
}

/// Level 1's descriptor v4 ([`descriptor_v4_with`]'s arena from `base`): v2's cells, the opening
/// record and the member record, all hashed under the v4 prefix; the digest is published.
pub(crate) fn emit_descriptor_v4_with(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<DescriptorV4Cells, String> {
    let cells = emit_descriptor_v4_cells(b, arena, base, classes, profile, caps_of)?;
    for &cell in cells.v3.v2.digest.cells() {
        b.public(cell);
    }
    Ok(cells)
}

/// The ONE site that binds level 1's descriptor v4 (review R-ROUTE2-LEVERB condition 4a; the lead's
/// ruling 12-12 18:30Z): in the per-block leaf its digest is asserted equal to `host`, the digest
/// the verifier rebuilds from the admitted statement ([`descriptor_v4_with`]); with D2 (the
/// fixed-key verifier, the tuple program) this site publishes the digest instead and the outer
/// verifier compares it. Every descriptor cell a consumer reads is bound by this digest alone.
pub(crate) fn bind_descriptor_v4(
    b: &mut LfmBuilder,
    digest: super::edsl::WrapDigest,
    host: &DescDigest,
) {
    use crate::tables::types::FE;
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR): the bind dropped.
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_desc().2 {
        eprintln!("R2FAULT descriptor bind dropped");
        return;
    }
    // Every lane of every word, a 40-byte digest's two spare lanes (zero) included.
    let lanes = super::route2_descriptor::desc_lanes(host);
    assert_eq!(digest.len(), lanes.len(), "a node-width digest");
    let lanes: Vec<[Felt; 4]> = lanes
        .iter()
        .map(|w| w.map(|l| b.felt_const(FE::from(u64::from(l)))))
        .collect();
    super::edsl::assert_digest_eq_lanes(b, digest, &lanes);
}

/// [`emit_descriptor_v4_with`]'s cells and digest, unpublished: the leaf binds the digest at
/// [`bind_descriptor_v4`].
pub(crate) fn emit_descriptor_v4_cells(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<DescriptorV4Cells, String> {
    let prefix = versioned_prefix(classes, profile, DESCRIPTOR_V4)?;
    let (hashed, records) = emit_v4_records(
        b,
        arena,
        base,
        classes,
        caps_of,
        super::route2_descriptor::IDENTITY_WORDS as u32,
    )?;
    let digest = super::route2_descriptor::emit_desc_hash(b, &prefix, &hashed);
    Ok(records.with_digest(digest))
}

/// Descriptor v4's records from arena words `base..`, after `identity` identity words (v4:
/// [`super::route2_descriptor::IDENTITY_WORDS`]; v5: the identity's `u32` limbs): the slot cells, the routed streams, the opening record and
/// the member record, with the cells to hash in that order. The caller hashes them under its
/// prefix (v4's: [`emit_descriptor_v4_cells`]; v5's: `route2_front::emit_descriptor_v5_cells`).
pub(crate) fn emit_v4_records(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    caps_of: fn(char) -> Option<RouteCaps>,
    identity: u32,
) -> Result<(Vec<Felt>, V4Records), String> {
    let (mut hashed, mut body) =
        emit_descriptor_body_after(b, arena, base, classes, caps_of, identity)?;
    let mut at = body.end;
    let (openings, words) = super::route2_open::emit_opening_cells(b, arena, &mut at, classes)?;
    hashed.extend(words);
    let (members, words) = super::route2_open::emit_member_record_cells(b, arena, &mut at, classes);
    hashed.extend(words);
    body.end = at;
    Ok((
        hashed,
        V4Records {
            body,
            openings,
            members,
        },
    ))
}

/// [`emit_v4_records`]' cells before their digest.
pub(crate) struct V4Records {
    body: DescriptorBody,
    openings: Vec<super::route2_open::OpeningCells>,
    members: Vec<super::route2_open::MemberRecordCells>,
}

impl V4Records {
    /// The arena word after the records.
    pub(crate) fn end(&self) -> u32 {
        self.body.end
    }

    /// The cells under the digest that hashes them.
    pub(crate) fn with_digest(self, digest: super::edsl::Blake3Digest) -> DescriptorV4Cells {
        DescriptorV4Cells {
            v3: DescriptorV3Cells {
                v2: self.body.with_digest(digest),
                openings: self.openings,
            },
            members: self.members,
        }
    }
}

/// Descriptor v3's level-1 cells: v2's and each variable group's opening cells.
pub(crate) struct DescriptorV3Cells {
    pub v2: DescriptorV2Cells,
    pub openings: Vec<super::route2_open::OpeningCells>,
}

/// Level 1's descriptor v3 ([`descriptor_v3_with`]'s arena from `base`): v2's cells
/// ([`emit_descriptor_v2_with`]'s, unhashed there), then the opening record
/// ([`super::route2_open::emit_opening_cells`]), all hashed under the v3 prefix; the digest is
/// published.
pub(crate) fn emit_descriptor_v3_with(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    profile: u8,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<DescriptorV3Cells, String> {
    let prefix = versioned_prefix(classes, profile, DESCRIPTOR_V3)?;
    let (mut hashed, mut body) = emit_descriptor_body(b, arena, base, classes, caps_of)?;
    let mut at = body.end;
    let (openings, words) = super::route2_open::emit_opening_cells(b, arena, &mut at, classes)?;
    hashed.extend(words);
    body.end = at;
    let digest = super::route2_descriptor::emit_desc_hash(b, &prefix, &hashed);
    for &cell in digest.cells() {
        b.public(cell);
    }
    Ok(DescriptorV3Cells {
        v2: body.with_digest(digest),
        openings,
    })
}

/// [`emit_descriptor_body`]'s cells, before the digest.
struct DescriptorBody {
    slots: Vec<super::route2_descriptor::SlotCells>,
    #[allow(clippy::type_complexity)]
    routes: Vec<(
        Vec<(Felt, Vec<RoutedPosition>, Vec<Felt>)>,
        Vec<RoutedMember>,
    )>,
    groups: Vec<(usize, char)>,
    end: u32,
}

impl DescriptorBody {
    fn with_digest(self, digest: super::edsl::Blake3Digest) -> DescriptorV2Cells {
        DescriptorV2Cells {
            slots: self.slots,
            routes: self.routes,
            groups: self.groups,
            digest,
            end: self.end,
        }
    }
}

/// The descriptor's cells before its digest: the felts to hash and the cells (digest unset).
#[cfg_attr(not(test), allow(dead_code))]
fn emit_descriptor_body(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<(Vec<Felt>, DescriptorBody), String> {
    emit_descriptor_body_after(
        b,
        arena,
        base,
        classes,
        caps_of,
        super::route2_descriptor::IDENTITY_WORDS as u32,
    )
}

/// [`emit_descriptor_body`] after `identity` hinted identity words (v2-v4:
/// [`super::route2_descriptor::IDENTITY_WORDS`]; v5: the identity's `u32` limbs).
fn emit_descriptor_body_after(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    base: u32,
    classes: &str,
    caps_of: fn(char) -> Option<RouteCaps>,
    identity: u32,
) -> Result<(Vec<Felt>, DescriptorBody), String> {
    use super::route2_descriptor::{SLOT_ARENA_WORDS, read_slot_cells, slots_of};
    let mut hashed: Vec<Felt> = (0..identity)
        .map(|i| b.hint_felt(arena, base + i))
        .collect();
    let (cells, words) = read_slot_cells(b, arena, base + identity, classes)?;
    hashed.extend(words);
    let mut at = base + identity + (slots_of(classes)?.len() * SLOT_ARENA_WORDS) as u32;
    let mut routes = Vec::new();
    let mut groups = Vec::new();
    for (g, class, caps) in routed_groups(classes, caps_of)? {
        let (heads, members, words) = emit_route_cells(b, arena, &mut at, g, class, caps)?;
        hashed.extend(words);
        routes.push((heads, members));
        groups.push((g, class));
    }
    Ok((
        hashed,
        DescriptorBody {
            slots: cells,
            routes,
            groups,
            end: at,
        },
    ))
}

/// Descriptor v2's level-1 rows by chip for the class sequence `classes` (its code is the
/// tuple's, the same for every statement of it): what the gate-B pricing harness adds (`T2_DESC`).
#[cfg(test)]
pub(crate) fn descriptor_v2_rows(
    classes: &str,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<[usize; super::compiler::NUM_CHIPS], String> {
    use super::compiler::{NUM_CHIPS, chip_rows_of, compile};
    let mut b = LfmBuilder::new()
        .with_wrap_hash(super::edsl::WrapHash::Blake3)
        .with_b3_lean(true);
    let a = b.declare_arena(0);
    emit_descriptor_v2_with(&mut b, a, 0, classes, 0, caps_of)?;
    let program = compile(b.finish());
    let mut rows = [0usize; NUM_CHIPS];
    for i in &program.instrs {
        let (c, n) = chip_rows_of(i);
        rows[c] += n;
    }
    Ok(rows)
}

/// Descriptor v4's level-1 rows by chip for the class sequence `classes` (v2's cells, the opening
/// record and the member record, hashed under the v4 prefix): the gate-B harness's `T2_DESC=4`.
#[cfg(test)]
pub(crate) fn descriptor_v4_rows(
    classes: &str,
    caps_of: fn(char) -> Option<RouteCaps>,
) -> Result<[usize; super::compiler::NUM_CHIPS], String> {
    use super::compiler::{NUM_CHIPS, chip_rows_of, compile};
    let mut b = LfmBuilder::new()
        .with_wrap_hash(super::edsl::WrapHash::Blake3)
        .with_b3_lean(true);
    let a = b.declare_arena(0);
    emit_descriptor_v4_with(&mut b, a, 0, classes, 0, caps_of)?;
    let program = compile(b.finish());
    let mut rows = [0usize; NUM_CHIPS];
    for i in &program.instrs {
        let (c, n) = chip_rows_of(i);
        rows[c] += n;
    }
    Ok(rows)
}

/// The admitted statement's identity: the descriptor hash
/// ([`super::route2_descriptor::desc_hash_bytes`]: `Blake3Std`; BLAKE2b at the node width in a
/// BLAKE2b build) over its absorb calls, each framed by its length (eight big-endian bytes). The
/// calls are `block_statement_calls`' (the verifier's own).
pub(crate) fn statement_identity(calls: &[Vec<u8>]) -> DescDigest {
    let mut framed = Vec::with_capacity(calls.iter().map(|c| 8 + c.len()).sum());
    for c in calls {
        framed.extend_from_slice(&(c.len() as u64).to_be_bytes());
        framed.extend_from_slice(c);
    }
    super::route2_descriptor::desc_hash_bytes(&framed)
}

/// A routed stream's bin position as level 1 reads it: the descriptor's live bit and unit id, and
/// the position's tree height as unary cells (`2K`, B1's form). All descriptor cells.
#[derive(Clone, Debug)]
pub(crate) struct RoutedPosition {
    pub live: Felt,
    pub id: Felt,
    pub unary: Vec<Felt>,
}

/// One bin of a routed stream: its live bit, `T_cap` positions, `K` step slots' wires, and its
/// chunk-combine draw count in unary (`D_cap` cells `[D_β > d]`, a descriptor field).
#[derive(Clone, Debug)]
pub(crate) struct RoutedBin {
    pub live: Felt,
    pub positions: Vec<RoutedPosition>,
    pub slots: Vec<super::route2_bin::BinSlotWires>,
    pub draws: Vec<Felt>,
}

/// A table (member) of a routed stream as level 1 reads it, all descriptor cells: present; its
/// chunks in unary (`C_cap` cells `[c > j]`); each chunk's leaf start in LEAF (`pos·w`, the
/// sentinel past its chunks); each coordinate of its combine point `s'` front-padded to `L_cap`
/// (`L_cap − ℓ` sentinel reads, then its `ℓ` draws' indices in DRAWS).
#[derive(Clone, Debug)]
pub(crate) struct RoutedMember {
    pub present: Felt,
    /// Its hashed B1 slot word (the table's record index; zero for a unit with no table).
    pub slot: Felt,
    pub chunks: Vec<Felt>,
    pub leaf_at: Vec<Felt>,
    pub draw_at: Vec<Felt>,
}

/// A table's claim after its chunks are combined: `s'` front-padded to `L_cap` (zeros first), its
/// chunks' common point (zero-padded to `2K`), `p`, `q`. The native claim's point is `s' ‖ point`
/// with the padding removed. An absent member's is zeros, `p = 0`, `q = 1`.
#[derive(Clone, Debug)]
pub(crate) struct MemberClaim {
    pub combine: Vec<Ext>,
    pub point: Vec<Ext>,
    pub p: Ext,
    pub q: Ext,
}

/// Whether an extension draw leaves the replay's output cursor where it found it: its
/// `2·EXT_DEGREE` candidates are whole squeezes (the quartic's 64 bytes; the cubic's 48 are not).
pub(crate) const DRAW_KEEPS_CURSOR: bool =
    (2 * crate::tables::types::EXT_DEGREE * 8).is_multiple_of(super::keccak_host::SQUEEZE_LEN);

/// The transcript after a routed stream's last bin. On the cubic its combine draws leave the
/// replay's output cursor at one of two places by the parity of their count (a draw reads 48
/// bytes, a squeeze gives 32), so the state is carried once at each: `even` (cursor at the
/// buffer's end) and `odd` (16 bytes left), and `odd_bit` says which is real. An append forgets
/// the cursor ([`DualState::collapse`]); a draw before it must be taken from both (the consumer's
/// piece). On the quartic ([`DRAW_KEEPS_CURSOR`]) every state after a bin's draws shares one
/// cursor, so count parity selects nothing: the real state (the one after the live count) is
/// selected outright and carried ONCE ([`DualState::single`]: `even` the state, `odd` its copy,
/// `odd_bit` the constant zero), and a following draw is taken once.
#[derive(Clone)]
pub(crate) struct DualState {
    pub even: super::transcript_replay::SqueezedState,
    pub odd: super::transcript_replay::SqueezedState,
    pub odd_bit: Felt,
}

impl DualState {
    /// The one real state when draws keep the cursor ([`DRAW_KEEPS_CURSOR`]).
    pub(crate) fn single(
        b: &mut LfmBuilder,
        state: super::transcript_replay::SqueezedState,
    ) -> Self {
        use crate::tables::types::FE;
        if !DRAW_KEEPS_CURSOR {
            panic!("one state only where a draw keeps the cursor");
        }
        Self {
            even: state.clone(),
            odd: state,
            odd_bit: b.felt_const(FE::zero()),
        }
    }

    /// The transcript for a following append: the pending segment (the last squeeze's digest) of
    /// the real state; the cursor does not matter once bytes are appended.
    pub(crate) fn collapse(&self, b: &mut LfmBuilder) -> WhirTranscript {
        use super::builder::Bit;
        if DRAW_KEEPS_CURSOR {
            return WhirTranscript::from_squeezed_state(super::transcript_replay::SqueezedState {
                halves: self.even.halves.clone(),
                buf: None,
                out_pos: super::keccak_host::SQUEEZE_LEN,
            });
        }
        let halves = self
            .even
            .halves
            .iter()
            .zip(&self.odd.halves)
            .map(|(e, o)| {
                Felt(
                    b.select(Bit(self.odd_bit.addr()), e.as_cell(), o.as_cell())
                        .0
                        .addr(),
                )
            })
            .collect();
        WhirTranscript::from_squeezed_state(super::transcript_replay::SqueezedState {
            halves,
            buf: None,
            out_pos: super::keccak_host::SQUEEZE_LEN,
        })
    }

    /// A draw before the next append (route 2, B5: phase C's first ξ follows phase G with no
    /// append between). Drawn at both cursors and selected by `odd_bit`. A draw reads 48 bytes,
    /// so each cursor's draw leaves the other's (32 → 16 → 32): the pair swaps and `odd_bit`
    /// flips. The pair is carried until the next append ([`DualState::collapse`]). The draw at
    /// the unreal cursor is speculative (its sampler may miss: a completeness loss of at most
    /// three coordinates' double miss, about `2^-62`, per speculative draw).
    pub(crate) fn sample_ext(&mut self, b: &mut LfmBuilder) -> Ext {
        self.sample_ext_mutated(b, RouteMutation::Honest)
    }

    pub(crate) fn sample_ext_mutated(
        &mut self,
        b: &mut LfmBuilder,
        mutation: RouteMutation,
    ) -> Ext {
        use super::builder::Bit;
        use crate::tables::types::FE;
        let draw = |b: &mut LfmBuilder, s: &super::transcript_replay::SqueezedState| {
            let mut t = WhirTranscript::from_squeezed_state(s.clone());
            let r = t.sample_ext(b);
            (r, t.squeezed_state().expect("a draw squeezes"))
        };
        if DRAW_KEEPS_CURSOR {
            // One real state, one draw: it leaves the cursor where it was.
            let (r, after) = draw(b, &self.even);
            assert_eq!(
                after.out_pos, self.even.out_pos,
                "a quartic draw keeps the cursor"
            );
            *self = Self::single(b, after);
            return r;
        }
        let (re, after_even) = draw(b, &self.even);
        let (ro, after_odd) = draw(b, &self.odd);
        assert_eq!(
            (after_even.out_pos, after_odd.out_pos),
            (self.odd.out_pos, self.even.out_pos),
            "a draw moves each cursor to the other's"
        );
        let r = match mutation {
            RouteMutation::XiEvenOnly => re,
            _ => Ext(b
                .select(Bit(self.odd_bit.addr()), re.as_cell(), ro.as_cell())
                .0
                .addr()),
        };
        let one = b.felt_const(FE::one());
        let odd_bit = b.sub(one, self.odd_bit);
        *self = Self {
            even: after_odd,
            odd: after_even,
            odd_bit,
        };
        r
    }

    fn mux(b: &mut LfmBuilder, a: Felt, old: &Self, new: &Self) -> Self {
        use super::builder::Bit;
        use super::route2_counts::mux_squeezed_state;
        if DRAW_KEEPS_CURSOR {
            let state = mux_squeezed_state(b, Bit(a.addr()), &old.even, &new.even);
            return Self::single(b, state);
        }
        Self {
            even: mux_squeezed_state(b, Bit(a.addr()), &old.even, &new.even),
            odd: mux_squeezed_state(b, Bit(a.addr()), &old.odd, &new.odd),
            odd_bit: Felt(
                b.select(Bit(a.addr()), old.odd_bit.as_cell(), new.odd_bit.as_cell())
                    .0
                    .addr(),
            ),
        }
    }
}

/// A bin's combine draws at their native site: `more.len()` (`D_cap`) draws in sequence from the
/// transcript's post-squeeze state, and the state after the live count `D` (`more[d] = [D > d]`,
/// unary). On the cubic the state is kept at its parity's cursor (states after an even count share
/// one cursor, after an odd count the other: [`DualState`]); on the quartic every state shares the
/// entry's cursor and the one after `D` draws is selected outright ([`DualState::single`]).
/// Returns the `D_cap` draws (the first `D` live) and the state.
pub(crate) fn emit_counted_draws(
    b: &mut LfmBuilder,
    transcript: &WhirTranscript,
    more: &[Felt],
) -> (Vec<Ext>, DualState) {
    use super::builder::Bit;
    use super::route2_counts::mux_squeezed_state;
    assert!(!more.is_empty(), "a draw slot a bin at least");
    let mut cur = transcript
        .squeezed_state()
        .expect("a bin ends post-squeeze");
    let mut states = vec![cur.clone()];
    let mut draws = Vec::with_capacity(more.len());
    for _ in more {
        let mut td = WhirTranscript::from_squeezed_state(cur);
        draws.push(td.sample_ext(b));
        cur = td.squeezed_state().expect("a draw squeezes");
        states.push(cur.clone());
    }
    let after = if DRAW_KEEPS_CURSOR {
        // `more[n − 1] = [D ≥ n]`, non-increasing: the chain ends at the state after `D` draws.
        let mut real = states[0].clone();
        for (n, state) in states.iter().enumerate().skip(1) {
            real = mux_squeezed_state(b, Bit(more[n - 1].addr()), &real, state);
        }
        DualState::single(b, real)
    } else {
        let mut even = states[0].clone();
        let mut odd = states[1].clone();
        for (n, state) in states.iter().enumerate().skip(2) {
            let slot = if n % 2 == 0 { &mut even } else { &mut odd };
            *slot = mux_squeezed_state(b, Bit(more[n - 1].addr()), slot, state);
        }
        // D mod 2 from the unary cells: Σ (−1)^d [D > d].
        let mut odd_bit = more[0];
        for (d, &m) in more.iter().enumerate().skip(1) {
            odd_bit = if d % 2 == 0 {
                b.add(odd_bit, m)
            } else {
                b.sub(odd_bit, m)
            };
        }
        DualState { even, odd, odd_bit }
    };
    (draws, after)
}

/// The record range of group `g`'s B1 slots in a class sequence's slot records
/// ([`super::route2_descriptor::slots_of`]: each class's list, in group order).
pub(crate) fn group_slots(classes: &str, g: usize) -> Result<std::ops::Range<usize>, String> {
    let mut at = 0usize;
    for (k, class) in classes.chars().enumerate() {
        let n: usize = slot_plan::class_list(class).iter().map(|x| x.1).sum();
        if k == g {
            return Ok(at..at + n);
        }
        at += n;
    }
    Err(format!("{classes}: no group {g}"))
}

/// A group's tallest table's row variables in unary (`HEIGHT_CAP` cells, `[max_s h_s ≥ k]`): the
/// elementwise OR of its B1 slots' unary heights (absent slots are height zero). Boolean and
/// non-increasing, as each input is. Natively `num_vars_max` of the group's statements.
pub(crate) fn group_height_unary(
    b: &mut LfmBuilder,
    slots: &[super::route2_descriptor::SlotCells],
) -> Vec<Felt> {
    use crate::tables::types::FE;
    let one = b.felt_const(FE::one());
    let cap = super::route2_descriptor::HEIGHT_CAP;
    (0..cap)
        .map(|k| {
            let mut none = one;
            for s in slots {
                let not = b.sub(one, s.unary[k]);
                none = b.mul(none, not);
            }
            b.sub(one, none)
        })
        .collect()
}

/// Route 2, B5: phase C's entry after a routed stream's phase G, natively `verify_batched`'s
/// "C" up to `λ`: `ξ` (`num_vars_max` draws, with no append after phase G, so on the
/// [`DualState`]), then each present table's claim `(p, q)` in member order (the stream's tables
/// are a prefix of the members), then `λ`. `nv` is `num_vars_max` in unary
/// ([`group_height_unary`]): `HEIGHT_CAP` draws run and the state after `nv`'s count is kept.
/// Returns the `HEIGHT_CAP` draws (the first `nv` are `ξ`), `λ` and the transcript after it.
pub(crate) fn emit_phase_c_entry(
    b: &mut LfmBuilder,
    dual: &DualState,
    nv: &[Felt],
    members: &[RoutedMember],
    claims: &[MemberClaim],
    mutation: RouteMutation,
) -> (Vec<Ext>, Ext, WhirTranscript) {
    emit_phase_c_entry_local(b, dual, nv, members, claims, &[], mutation)
}

/// [`emit_phase_c_entry`] in a group that argues local lookups (route 2, item 1 (b)): natively
/// the claims absorb is every global pair in table order, then every local pair; one bounded
/// tail ends a segment, so both go in ONE segment: the present members' global pairs (a prefix:
/// the first `present` members), then `local` (the local pairs' `p, q`, a constant count per
/// block), then the absent members' zeros past the count. Per block `present` is the plan's
/// member count (the tuple program gathers the local pairs at `2·Σ presence`: not built).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_phase_c_entry_local(
    b: &mut LfmBuilder,
    dual: &DualState,
    nv: &[Felt],
    members: &[RoutedMember],
    claims: &[MemberClaim],
    local: &[(Ext, Ext, Felt)],
    mutation: RouteMutation,
) -> (Vec<Ext>, Ext, WhirTranscript) {
    use crate::tables::types::FE;
    let mut d = dual.clone();
    let mut kept = dual.clone();
    let mut xis = Vec::with_capacity(nv.len());
    for &live in nv {
        let x = d.sample_ext(b);
        xis.push(x);
        kept = if mutation == RouteMutation::XiAllDraws {
            d.clone()
        } else {
            DualState::mux(b, live, &kept, &d)
        };
    }
    let mut t = kept.collapse(b);
    // An absent table's claim (`p = 0`, `q = 1`) is past the count: zeroed, as the bounded
    // segment's zero tail requires.
    let mut values: Vec<Ext> = claims
        .iter()
        .zip(members)
        .flat_map(|(c, m)| [c.p, c.q].map(|v| b.emul_base(v, m.present)))
        .collect();
    let mut present = members[0].present;
    for m in &members[1..] {
        present = b.add(present, m.present);
    }
    let two = b.felt_const(FE::from(2u64));
    let count = b.mul(present, two);
    let (count, reachable) = emit_local_gather(b, &mut values, count, members.len(), local);
    t.absorb_exts_bounded(b, &values, count, &reachable);
    let lambda = t.sample_ext(b);
    (xis, lambda, t)
}

/// Review R-ROUTE2-DESC-LEAF M4 and R-ROUTE2-D10 M3: phase C's absorb values of a group with
/// local pairs. `values` holds the `U` routed members' gated `(p, q)` pairs (zero past the present
/// prefix `2P`), `count = 2P`. The local pairs, compacted to the present ones in list order
/// ([`emit_compact_local_pairs`]: an absent local table before a present one leaves no hole, as
/// the native absorb lists the present local tables' values contiguously), are gathered right
/// after the present global pairs, at `2P` (data, not a Rust count):
/// `out[j] = G[j] + T[j − 2P + 2U]`, `T` the compacted pairs between `2U` zeros on each side (every
/// index in range; `G` is zero past `2P`), and the count adds `2·Σ` local presence. Every value
/// past the count is zero (the bounded segment's zero tail). Returns the count and its reachable
/// lengths.
pub(crate) fn emit_local_gather(
    b: &mut LfmBuilder,
    values: &mut Vec<Ext>,
    count: Felt,
    members: usize,
    local: &[(Ext, Ext, Felt)],
) -> (Felt, Vec<usize>) {
    use crate::tables::types::FE;
    if local.is_empty() {
        return (count, (0..=members).map(|k| 2 * k).collect());
    }
    let two = b.felt_const(FE::from(2u64));
    let u2 = 2 * members;
    let zero = b.ext_const(&crate::tables::types::FEE::zero());
    let mut nodes = vec![zero.as_cell(); u2];
    let mut local_present = b.felt_const(FE::zero());
    let compacted = if local_compaction_dropped() {
        local
            .iter()
            .map(|&(p, q, pr)| (b.emul_base(p, pr), b.emul_base(q, pr)))
            .collect()
    } else {
        emit_compact_local_pairs(b, local)
    };
    for (&(_, _, pr), &(p, q)) in local.iter().zip(&compacted) {
        nodes.push(p.as_cell());
        nodes.push(q.as_cell());
        local_present = b.add(local_present, pr);
    }
    nodes.extend(std::iter::repeat_n(zero.as_cell(), u2));
    let table = b.cap_table(&nodes);
    let total = u2 + 2 * local.len();
    values.resize(total, zero);
    for (j, v) in values.iter_mut().enumerate() {
        let c = b.felt_const(FE::from((j + u2) as u64));
        let idx = b.sub(c, count);
        let read = b.cap_read_at(table, idx).as_ext();
        *v = b.eadd(*v, read);
    }
    let l = b.mul(local_present, two);
    let count = b.add(count, l);
    let reachable: Vec<usize> = (0..=members + local.len()).map(|k| 2 * k).collect();
    (count, reachable)
}

/// Review R-ROUTE2-D10 M3: the present local pairs compacted to a prefix, in list order: entry `j`
/// is the `(p, q)` of the `j`-th present local table, zero from `Σ presence` on. Each table's rank
/// among the present ones is a one-hot carried down the list (`h' = (1 − a)·h + a·(h ≫ 1)`, exact
/// for boolean presences `a`), and its pair lands at its rank when present. Entry `j` can only be
/// reached from the `j`-th table on, so the sums are triangular.
pub(crate) fn emit_compact_local_pairs(
    b: &mut LfmBuilder,
    local: &[(Ext, Ext, Felt)],
) -> Vec<(Ext, Ext)> {
    use crate::tables::types::{FE, FEE};
    let n = local.len();
    let zero_e = b.ext_const(&FEE::zero());
    let one = b.felt_const(FE::one());
    let zero = b.felt_const(FE::zero());
    let mut out = vec![(zero_e, zero_e); n];
    let mut hot: Vec<Felt> = (0..n).map(|j| if j == 0 { one } else { zero }).collect();
    for (s, &(p, q, a)) in local.iter().enumerate() {
        // Ranks reachable at table `s`: `0..=s`.
        for j in 0..=s.min(n - 1) {
            let w = b.mul(hot[j], a);
            let wp = b.emul_base(p, w);
            let wq = b.emul_base(q, w);
            out[j].0 = b.eadd(out[j].0, wp);
            out[j].1 = b.eadd(out[j].1, wq);
        }
        if s + 1 == n {
            break;
        }
        let na = b.sub(one, a);
        let top = (s + 1).min(n - 1);
        let mut next = hot.clone();
        for j in 0..=top {
            let keep = b.mul(na, hot[j]);
            next[j] = if j == 0 {
                keep
            } else {
                let moved = b.mul(a, hot[j - 1]);
                b.add(keep, moved)
            };
        }
        hot = next;
    }
    out
}

/// The front at data shape (H1-CLOSING's answer slice): the LIVE values of `items` compacted to a
/// prefix in list order (entry `j` is the `j`-th live value, zero from the live count on), and the
/// live count. `live` is `None` for a slot live in every statement of the tuple (moved
/// statically: no instructions) or `Some(a)`, a boolean cell the caller holds (a variable group's
/// `[t > p]`). Each item's rank among the live ones is a one-hot carried down the list
/// (`h' = (1 − a)·h + a·(h ≫ 1)`, exact for boolean `a`), tracked as a static position until the
/// first data-dependent item, and only over the ranks reachable so far.
pub(crate) fn emit_compact_exts(
    b: &mut LfmBuilder,
    items: &[(Ext, Option<Felt>)],
) -> (Vec<Ext>, Felt) {
    use crate::tables::types::{FE, FEE};
    let n = items.len();
    let zero_e = b.ext_const(&FEE::zero());
    let one = b.felt_const(FE::one());
    let zero = b.felt_const(FE::zero());
    let mut out = vec![zero_e; n];
    // `Static(k)`: the next live item lands at rank k for sure; `Hot(lo, cells)`: rank j with
    // weight cells[j - lo] (a one-hot over lo..lo + cells.len()).
    enum Rank {
        Static(usize),
        Hot(usize, Vec<Felt>),
    }
    let mut rank = Rank::Static(0);
    let mut count = zero;
    let mut static_count = 0u64;
    for &(v, live) in items {
        rank = match (rank, live) {
            (Rank::Static(k), None) => {
                out[k] = b.eadd(out[k], v);
                Rank::Static(k + 1)
            }
            (Rank::Hot(lo, hot), None) => {
                for (i, &h) in hot.iter().enumerate() {
                    let t = b.emul_base(v, h);
                    out[lo + i] = b.eadd(out[lo + i], t);
                }
                Rank::Hot(lo + 1, hot)
            }
            (Rank::Static(k), Some(a)) => {
                let t = b.emul_base(v, a);
                out[k] = b.eadd(out[k], t);
                let na = b.sub(one, a);
                Rank::Hot(k, vec![na, a])
            }
            (Rank::Hot(lo, hot), Some(a)) => {
                for (i, &h) in hot.iter().enumerate() {
                    let w = b.mul(h, a);
                    let t = b.emul_base(v, w);
                    out[lo + i] = b.eadd(out[lo + i], t);
                }
                let na = b.sub(one, a);
                let mut next = Vec::with_capacity(hot.len() + 1);
                for i in 0..=hot.len() {
                    let keep = match hot.get(i) {
                        Some(&h) => b.mul(na, h),
                        None => zero,
                    };
                    next.push(match i.checked_sub(1).and_then(|j| hot.get(j)) {
                        Some(&h) => {
                            let moved = b.mul(a, h);
                            b.add(keep, moved)
                        }
                        None => keep,
                    });
                }
                Rank::Hot(lo, next)
            }
        };
        match live {
            Some(a) => count = b.add(count, a),
            None => static_count += 1,
        }
    }
    let base = b.felt_const(FE::from(static_count));
    let count = b.add(count, base);
    (out, count)
}

/// Test only (review R-ROUTE2-D10 M3's mutant): the local pairs gathered in place, gated but not
/// compacted (the M4 gather before the fix).
#[cfg(test)]
pub(crate) mod local_compaction {
    std::thread_local! {
        static DROPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    pub(crate) fn get() -> bool {
        DROPPED.with(std::cell::Cell::get)
    }
    pub(crate) fn set(on: bool) {
        DROPPED.with(|c| c.set(on));
    }
}
#[cfg(test)]
fn local_compaction_dropped() -> bool {
    local_compaction::get()
}
#[cfg(not(test))]
fn local_compaction_dropped() -> bool {
    false
}

/// A test-only deviation (see `route2_sponge::Mutation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum RouteMutation {
    Honest,
    /// A dead bin's transcript state is kept (not muxed back to the state before it).
    DeadBinAdvances,
    /// A dead position reads its unit id's outputs instead of the sentinel.
    NoSentinel,
    /// The bin's state after its draws ignores the draw count (always `D_cap` draws).
    AllDraws,
    /// A table's `q` without the padding chunks' term.
    NoPaddingTerm,
    /// A draw before the next append taken at the even cursor whatever the parity (B5).
    XiEvenOnly,
    /// Phase C's state after every `ξ` slot instead of `num_vars_max`'s count (B5).
    XiAllDraws,
}

/// D2 (i) at level 1: one routed stream's phase G over `B_cap` bins, with the chunk-combine draws
/// at their native sites. `outputs` are the proof's bus outputs in unit order,
/// `U_cap` of them (zeros past `U`), already bound by the caller where the native transcript binds
/// them, which is here: each bin absorbs its positions' outputs, read from one CAP table (OUT)
/// at `2·id`, `2·id + 1` (a dead position at the zero sentinel pair `2·U_cap`), as one bounded segment of
/// `2·T_β` values, then runs [`super::route2_bin::emit_tuple_bin_gated`] on those same read cells.
/// A dead bin (past `B`) runs on junk and its transcript state is muxed back to the state before
/// it (bin 0 must be live). After a live bin's ladder come its tables' combine draws, natively
/// `ℓ_t` a multi-chunk table in table order: level 1 draws `D_cap` in sequence and keeps the state
/// after the bin's `D_β` (the descriptor's unary count); the draws go into one CAP table (DRAWS).
/// Returns each table's claim ([`MemberClaim`]): its chunks' leaves read from one CAP table of
/// the bins' position leaves (LEAF, `w = 2K + 2` words a position) at the descriptor's starts,
/// combined at `s'` read from DRAWS: `p = Σ_{j<c} eq(s', j)·p_j`,
/// `q = Σ_{j<c} eq(s', j)·(q_j − 1) + 1` (the padding chunks' `q ≡ 1`; the weights sum to one).
/// The transcript after the stream is the returned [`DualState`] (`transcript` is left at the
/// last bin's working state and must not be read again).
pub(crate) fn emit_routed_stream(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    outputs: &[(Ext, Ext)],
    bins: &[RoutedBin],
    members: &[RoutedMember],
    mutation: RouteMutation,
) -> (Vec<MemberClaim>, DualState) {
    emit_routed_stream_entry(
        b,
        transcript,
        outputs,
        bins,
        members,
        mutation,
        &StreamEntry::default(),
    )
}

/// Route 2, D12.3b: how a routed stream starts. `first_live`: the cell bin 0's liveness must
/// equal (`None`: one; a group's OPTIONAL local stream passes its `any_local`, so a stream with
/// every unit absent executes, its transcript discarded by its caller). `prefix`: `(bit, halves)`
/// enter bin 0's bounded absorb FIRST iff the boolean `bit` (the caller binds it): the bytes are
/// `[halves if bit] ‖ bin 0's outputs`, one bounded tail of length `4·|halves|·bit + 24·count`
/// (the native fork's conditional `append_bytes(local state)` followed, with no draw between, by
/// bin 0's output appends: one contiguous byte string).
#[derive(Default)]
pub(crate) struct StreamEntry {
    pub first_live: Option<Felt>,
    pub prefix: Option<(Felt, Vec<Felt>)>,
    /// Lane r2e2e-25: no per-table output folds ([`emit_routed_group_g_members`]); the caller
    /// takes the bus fractions per routed position.
    pub positions_only: bool,
}

/// Lane r2e2e-25 (the leaf tail's group side): a routed stream's bus fractions per POSITION of
/// every bin, `B_cap · T_cap` of them whatever the block: a live position's unit output (read at
/// `2·id`, `2·id + 1` as [`emit_routed_stream_entry`] reads it for the absorb), a dead one the
/// pair `(0, 1)` (this table's own sentinel), so its share `p/q` is zero. The descriptor's route
/// cells (digest-bound, the verifier's route) map the live positions one-to-one onto the units,
/// so the shares sum to the units' (= the tables' folded) fractions. A dead bin's positions are
/// dead.
pub(crate) fn emit_position_fractions(
    b: &mut LfmBuilder,
    outputs: &[(Ext, Ext)],
    bins: &[RoutedBin],
) -> Vec<(Ext, Ext)> {
    use super::builder::Cell;
    use crate::tables::types::{FE, FEE};
    let zero_e = b.ext_const(&FEE::zero());
    let one_e = b.ext_const(&FEE::one());
    let mut nodes: Vec<Cell> = outputs
        .iter()
        .flat_map(|&(p, q)| [p.as_cell(), q.as_cell()])
        .collect();
    nodes.extend([zero_e.as_cell(), one_e.as_cell()]);
    let out = b.cap_table(&nodes);
    let sentinel = b.felt_const(FE::from(2 * outputs.len() as u64));
    let one = b.felt_const(FE::one());
    let two = b.felt_const(FE::from(2u64));
    let mut fractions = Vec::new();
    for bin in bins {
        for pos in &bin.positions {
            // A dead bin's positions: live gated by the bin's liveness too.
            let live = b.mul(pos.live, bin.live);
            // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR), review
            // R-ROUTE2-ROUNDS L2: `pos-frac-live-move` reads the FIRST position (live on every
            // group with a unit) at the next unit's id in the fractions only: must be refused.
            #[cfg(feature = "r2-fault")]
            let id = if fractions.is_empty()
                && super::route2_open::r2_fault_word().as_deref() == Some("pos-frac-live-move")
            {
                eprintln!("R2FAULT pos-frac-live-move: position 0 read at its id plus one");
                b.add(pos.id, one)
            } else {
                pos.id
            };
            #[cfg(not(feature = "r2-fault"))]
            let id = pos.id;
            let at = b.mul(id, two);
            let off = b.sub(at, sentinel);
            let idx = b.mul_add(live, off, sentinel);
            let p = b.cap_read_at(out, idx).as_ext();
            let idx1 = b.add(idx, one);
            let q = b.cap_read_at(out, idx1).as_ext();
            fractions.push((p, q));
        }
    }
    // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR):
    // `pos-frac-last-one` sets the LAST position's fraction (a dead position on real blocks: the
    // positions past the live ones) to (1, 1): its share is 1, so the bus sum moves and the
    // block's bus closure must refuse.
    #[cfg(feature = "r2-fault")]
    if super::route2_open::r2_fault_word().as_deref() == Some("pos-frac-last-one")
        && let Some(last) = fractions.last_mut()
    {
        eprintln!(
            "R2FAULT pos-frac-last-one: position {} of {} set to (1, 1)",
            bins.iter().map(|x| x.positions.len()).sum::<usize>() - 1,
            bins.iter().map(|x| x.positions.len()).sum::<usize>()
        );
        *last = (one_e, one_e);
    }
    fractions
}

/// [`emit_routed_stream`] from `entry` ([`StreamEntry`]).
pub(crate) fn emit_routed_stream_entry(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    outputs: &[(Ext, Ext)],
    bins: &[RoutedBin],
    members: &[RoutedMember],
    mutation: RouteMutation,
    entry: &StreamEntry,
) -> (Vec<MemberClaim>, DualState) {
    use super::builder::Cell;
    use super::route2_bin::{BinMutation, emit_tuple_bin_gated};
    use crate::tables::types::{FE, FEE};
    let u_cap = outputs.len();
    // Bin β has `T_β` positions: the entry's rectangle or staircase (`RouteCaps::trees_at`).
    let positions: usize = bins.iter().map(|x| x.positions.len()).sum();
    let k_cap = bins.first().map_or(0, |x| x.slots.len());
    assert!(
        bins.iter().all(|x| !x.positions.is_empty()) && k_cap >= 1,
        "a routed stream has positions and slots"
    );
    let zero_e = b.ext_const(&FEE::zero());
    let one = b.felt_const(FE::one());
    let two = b.felt_const(FE::from(2u64));
    b.assert_eq(bins[0].live, entry.first_live.unwrap_or(one));
    // OUT: the outputs in unit order, then the zero sentinel.
    let mut nodes: Vec<Cell> = outputs
        .iter()
        .flat_map(|&(p, q)| [p.as_cell(), q.as_cell()])
        .collect();
    nodes.extend([zero_e.as_cell(); 2]);
    let out = b.cap_table(&nodes);
    let sentinel = b.felt_const(FE::from(2 * u_cap as u64));
    let width = 2 * k_cap + 2;
    let mut draw_nodes: Vec<Cell> = Vec::new();
    let mut leaf_nodes: Vec<Cell> = Vec::with_capacity(positions * width + width);
    let mut dual: Option<DualState> = None;
    for (beta, bin) in bins.iter().enumerate() {
        let t_cap = bin.positions.len();
        assert!(!bin.draws.is_empty(), "a draw slot a bin at least");
        if let Some(d) = &dual {
            *transcript = d.collapse(b);
        }
        let reads: Vec<(Ext, Ext)> = bin
            .positions
            .iter()
            .map(|pos| {
                let at = b.mul(pos.id, two);
                let idx = match mutation {
                    RouteMutation::NoSentinel => at,
                    _ => {
                        let off = b.sub(at, sentinel);
                        b.mul_add(pos.live, off, sentinel)
                    }
                };
                let p = b.cap_read_at(out, idx).as_ext();
                let idx1 = b.add(idx, one);
                let q = b.cap_read_at(out, idx1).as_ext();
                (p, q)
            })
            .collect();
        let mut live_count = bin.positions[0].live;
        for pos in &bin.positions[1..] {
            live_count = b.add(live_count, pos.live);
        }
        let count = b.mul(live_count, two);
        let values: Vec<Ext> = reads.iter().flat_map(|&(p, q)| [p, q]).collect();
        let reachable: Vec<usize> = (0..=t_cap).map(|t| 2 * t).collect();
        match entry.prefix.as_ref().filter(|_| beta == 0) {
            None => transcript.absorb_exts_bounded(b, &values, count, &reachable),
            Some((bit, pre)) => {
                // D12.3b: `[pre if bit] ‖ values` as one bounded tail (StreamEntry). `pre` is the
                // local state's node bytes (32; 40 under `blake2b-320`), a value its coordinates'
                // big-endian bytes (24 on the cubic, 32 on the quartic).
                use crate::tables::types::EXT_DEGREE;
                const PER_EXT: usize = 8 * EXT_DEGREE;
                let mut vals = Vec::with_capacity(2 * EXT_DEGREE * values.len());
                for v in &values {
                    let lanes = b.unpack(v.as_cell());
                    for c in &lanes[..EXT_DEGREE] {
                        vals.extend(super::transcript_replay::felt_be_halves(b, *c));
                    }
                }
                let not = b.sub(one, *bit);
                let zero = b.felt_const(FE::zero());
                let total = pre.len() + vals.len();
                let halves: Vec<Felt> = (0..total)
                    .map(|i| {
                        let with = if i < pre.len() {
                            pre[i]
                        } else {
                            vals[i - pre.len()]
                        };
                        let without = vals.get(i).copied().unwrap_or(zero);
                        let w = b.mul(*bit, with);
                        b.mul_add(not, without, w)
                    })
                    .collect();
                let per = b.felt_const(FE::from(PER_EXT as u64));
                let pre_len = b.felt_const(FE::from((4 * pre.len()) as u64));
                let len = b.mul(count, per);
                let len = b.mul_add(*bit, pre_len, len);
                let bytes: Vec<usize> = [0, 4 * pre.len()]
                    .into_iter()
                    .flat_map(|a| reachable.iter().map(move |c| a + PER_EXT * c))
                    .collect();
                // B2CTR: a bounded tail (its length a cell): lane 118's data-counter head.
                transcript.absorb_halves_bounded(&halves, len, &bytes);
            }
        }
        let unary: Vec<Vec<Felt>> = bin.positions.iter().map(|p| p.unary.clone()).collect();
        let leaves = emit_tuple_bin_gated(
            b,
            transcript,
            &unary,
            &reads,
            &bin.slots,
            bin.live,
            BinMutation::Honest,
        );
        let more: Vec<Felt> = bin
            .draws
            .iter()
            .map(|&d| {
                if mutation == RouteMutation::AllDraws {
                    one
                } else {
                    d
                }
            })
            .collect();
        let (draws, after) = emit_counted_draws(b, transcript, &more);
        draw_nodes.extend(draws.iter().map(Ext::as_cell));
        dual = Some(match (&dual, beta) {
            (Some(before), _) if mutation != RouteMutation::DeadBinAdvances => {
                DualState::mux(b, bin.live, before, &after)
            }
            _ => after,
        });
        for leaf in &leaves {
            leaf_nodes.extend(leaf.point.iter().map(Ext::as_cell));
            leaf_nodes.push(leaf.p.as_cell());
            leaf_nodes.push(leaf.q.as_cell());
        }
    }
    leaf_nodes.extend(std::iter::repeat_n(zero_e.as_cell(), width));
    let leaf_table = b.cap_table(&leaf_nodes);
    draw_nodes.push(zero_e.as_cell());
    let draw_table = b.cap_table(&draw_nodes);
    let one_e = b.ext_const(&FEE::one());
    let read_leaf = |b: &mut LfmBuilder, start: Felt, j: usize| {
        let idx = if j == 0 {
            start
        } else {
            let jc = b.felt_const(FE::from(j as u64));
            b.add(start, jc)
        };
        b.cap_read_at(leaf_table, idx).as_ext()
    };
    let claims = members
        .iter()
        .map(|m| {
            assert!(m.chunks.len() <= 1 << m.draw_at.len(), "C_cap ≤ 2^L_cap");
            let combine: Vec<Ext> = m
                .draw_at
                .iter()
                .map(|&idx| b.cap_read_at(draw_table, idx).as_ext())
                .collect();
            // eq(s', ·) over `L_cap` variables, the native table's order (variable 0 the index's
            // top bit); the front padding's zeros keep the first `2^ℓ` entries.
            let mut weights = vec![one_e];
            for &r in combine.iter().rev() {
                let not_r = b.esub(one_e, r);
                let hi: Vec<Ext> = weights.iter().map(|&w| b.emul(w, r)).collect();
                let lo: Vec<Ext> = weights.iter().map(|&w| b.emul(w, not_r)).collect();
                weights = lo.into_iter().chain(hi).collect();
            }
            let point: Vec<Ext> = (0..2 * k_cap)
                .map(|i| read_leaf(b, m.leaf_at[0], i))
                .collect();
            let mut p = zero_e;
            let mut q = zero_e;
            for (j, (&start, &live)) in m.leaf_at.iter().zip(&m.chunks).enumerate() {
                let pj = read_leaf(b, start, 2 * k_cap);
                let qj = read_leaf(b, start, 2 * k_cap + 1);
                let w = b.emul_base(weights[j], live);
                p = b.emul_add(w, pj, p);
                let qm = if mutation == RouteMutation::NoPaddingTerm {
                    qj
                } else {
                    b.esub(qj, one_e)
                };
                q = b.emul_add(w, qm, q);
            }
            let q = if mutation == RouteMutation::NoPaddingTerm {
                q
            } else {
                b.eadd(q, one_e)
            };
            let _ = m.present;
            MemberClaim {
                combine,
                point,
                p,
                q,
            }
        })
        .collect();
    (claims, dual.expect("a bin"))
}

#[cfg(test)]
#[test]
fn route2_local_first_fit_binds_the_grouped_ladder_positions() {
    use crate::lfm::{compiler::compile, executor::execute, word::base_word};
    use crate::tables::types::FE;
    use multilinear::whir_chain::ArgueFormat;

    let config = crate::block_whir::BlockFormat::DEFAULT.group_chain_config(&[(1, 27)]);
    let ArgueFormat::Batched {
        bin_log_cells,
        pack,
        ..
    } = config.format.argue
    else {
        panic!("the route uses the batched planner");
    };
    let cap = usize::from(bin_log_cells);
    // Empty slots surround a full singleton. The small member must go back to the first bin.
    let heights = [cap - 1, 0, cap, cap - 2, 0, cap + 1];
    let units = heights.len();
    let present: Vec<_> = (0..units).filter(|&i| heights[i] != 0).collect();
    let shapes: Vec<_> = present
        .iter()
        .map(|&i| ArgueShape {
            num_vars: heights[i] - 1,
            input_vars: heights[i],
            degree: 2,
            shifted: false,
            interactions: 2,
        })
        .collect();
    let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
    assert_eq!(plan.bins, [vec![0, 2], vec![1], vec![3]]);
    assert!(plan.chunks.iter().all(|c| c.count == 1));
    let caps = RouteCaps {
        units,
        bins: units,
        trees: units,
        draws: 1,
        coords: 0,
        chunks: 1,
        slots: (cap + 1).div_ceil(2),
        stair: None,
    };
    let mut b = LfmBuilder::new();
    let arena = b.declare_arena(units as u32);
    let one = b.felt_const(FE::one());
    let zero = b.felt_const(FE::zero());
    let presence: Vec<_> = heights
        .iter()
        .map(|&h| if h == 0 { zero } else { one })
        .collect();
    let unary = heights
        .iter()
        .map(|&h| {
            (0..2 * caps.slots)
                .map(|i| if i < h { one } else { zero })
                .collect()
        })
        .collect::<Vec<_>>();
    let (heads, starts) = emit_local_first_fit(&mut b, &presence, &unary, bin_log_cells, caps);
    let width = 2 * caps.slots + 2;
    let mut expected = vec![caps.positions() * width; units];
    for (bin, members) in plan.bins.iter().enumerate() {
        for (pos, &member) in members.iter().enumerate() {
            let unit = present[member];
            let id = b.felt_const(FE::from(unit as u64));
            b.assert_eq(heads[bin].1[pos].id, id);
            b.assert_eq(heads[bin].1[pos].live, one);
            expected[unit] = caps.position_index(bin, pos) * width;
        }
    }
    for (bin, (_, row, _)) in heads.iter().enumerate() {
        let live = plan.bins.get(bin).map_or(0, Vec::len);
        for pos in &row[live..] {
            b.assert_eq(pos.live, zero);
        }
    }
    for (i, start) in starts.into_iter().enumerate() {
        let claim = b.hint_felt(arena, i as u32);
        b.assert_eq(start, claim);
    }
    let program = compile(b.finish());
    let run = |starts: &[usize]| {
        let words = starts
            .iter()
            .map(|&i| base_word(FE::from(i as u64)))
            .collect();
        execute(&program, &[words])
    };
    assert!(run(&expected).is_ok());
    expected.swap(2, 3);
    assert!(
        run(&expected).is_err(),
        "the grouped bin can't borrow another bin's position"
    );
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;

    /// ★ The front at data shape against the HOST transcript, in ONE program: the main sponge
    /// (a constant prefix, then the answer slots of four groups: fixed t_cap 4, a variable group
    /// at t = 1, P at 1, a variable group at t = 4, each variable `t` a hinted cell through its
    /// one-hot) absorbs the live answers as one bounded tail, and two local sponges (the
    /// variable groups' continuations at t = 1 and t = 4) absorb `answers[..t] ‖ label ‖
    /// digests` as one muxed bounded tail: `z, α, β` and each `(z_g, α_g)` equal the host's.
    /// Mutants (each executes to other draws): the live bits from a second copy of `t`
    /// (`ShadowT`), the count at `Σ t_cap` (`CapCount`), the gapped absorb (`NoCompaction`), the
    /// local mux selected by a second copy (`ShadowLocal`). The real entry state is the card's
    /// (X proves and verifies against the prover's native transcript).
    #[test]
    fn the_front_at_data_shape_is_the_host_transcript() {
        use crate::lfm::builder::{Ext, LfmBuilder};
        use crate::lfm::compiler::compile;
        use crate::lfm::edsl::WrapHash;
        use crate::lfm::executor::execute;
        use crate::lfm::whir_block::{emit_front_answer_tail, emit_r2_local_tail};
        use crate::lfm::word::{base_word, ext_word, word_as_ext};
        use crate::tables::types::{FE, FEE, GoldilocksExtension};
        use crypto::fiat_shamir::default_transcript::DefaultTranscript;
        use crypto::fiat_shamir::is_transcript::IsTranscript;
        use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
        type Host = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum M {
            Honest,
            ShadowT,
            CapCount,
            NoCompaction,
            ShadowLocal,
        }
        // (variable, t_cap, t): the groups' answer slots.
        let groups: [(bool, usize, usize); 4] =
            [(false, 4, 4), (true, 4, 1), (false, 1, 1), (true, 4, 4)];
        let prefix = *b"front-prefix-16b";
        let lprefix = *b"local-prefix-16b";
        let suffix: Vec<u8> = b"LOCAL_LOGUP_lbl!"
            .iter()
            .copied()
            .chain((0..64u8).map(|i| i.wrapping_mul(37)))
            .collect();
        let fee = |k: u64| FEE::new([FE::from(k), FE::from(k + 11), FE::from(5 * k + 3)]);
        // Arena: each group's slots (zeros past t), then each variable group's t and a shadow t.
        let mut words = Vec::new();
        let mut slots: Vec<Vec<FEE>> = Vec::new();
        let mut k = 0u64;
        for &(_, cap, t) in &groups {
            let mut g = Vec::new();
            for p in 0..cap {
                k += 1;
                g.push(if p < t { fee(k) } else { FEE::zero() });
            }
            words.extend(g.iter().map(ext_word));
            slots.push(g);
        }
        for &(variable, _, t) in &groups {
            if variable {
                words.push(base_word(FE::from(t as u64)));
                words.push(base_word(FE::from(if t == 4 { 3u64 } else { t as u64 })));
            }
        }
        let build = |m: M| {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(words.len() as u32);
            let mut at = 0u32;
            let mut cells: Vec<Vec<Ext>> = Vec::new();
            for &(_, cap, _) in &groups {
                cells.push(
                    (0..cap)
                        .map(|_| {
                            at += 1;
                            b.hint_word(a, at - 1).as_ext()
                        })
                        .collect(),
                );
            }
            let mut onehots = Vec::new();
            for &(variable, _, _) in &groups {
                if variable {
                    let t = b.hint_felt(a, at);
                    let shadow = b.hint_felt(a, at + 1);
                    at += 2;
                    let oh = super::super::route2_open::emit_value_onehot(&mut b, t, &[1, 2, 3, 4]);
                    let sh =
                        super::super::route2_open::emit_value_onehot(&mut b, shadow, &[1, 2, 3, 4]);
                    onehots.push(Some((oh, sh)));
                } else {
                    onehots.push(None);
                }
            }
            let mut answers = Vec::new();
            let mut live = Vec::new();
            for ((&(_, cap, _), c), oh) in groups.iter().zip(&cells).zip(&onehots) {
                answers.extend(c.iter().copied());
                for p in 0..cap {
                    live.push(match oh {
                        None => None,
                        Some(_) if p == 0 => None,
                        Some((oh, sh)) => {
                            let src = if m == M::ShadowT { sh } else { oh };
                            let mut bit = None;
                            for &(v, cell) in src {
                                if v > p {
                                    bit = Some(match bit {
                                        None => cell,
                                        Some(acc) => b.add(acc, cell),
                                    });
                                }
                            }
                            bit
                        }
                    });
                }
            }
            let mut tr = WhirTranscript::for_builder(&mut b);
            tr.absorb_const_bytes(&prefix);
            match m {
                M::CapCount | M::NoCompaction => {
                    let items: Vec<(Ext, Option<Felt>)> =
                        answers.iter().copied().zip(live.iter().copied()).collect();
                    let (packed, count) = emit_compact_exts(&mut b, &items);
                    let n = b.felt_const(FE::from(answers.len() as u64));
                    let (vals, cnt) = if m == M::CapCount {
                        (packed, n)
                    } else {
                        (answers.clone(), count)
                    };
                    let fixed = live.iter().filter(|l| l.is_none()).count();
                    let reachable: Vec<usize> = (fixed..=live.len()).collect();
                    tr.absorb_exts_bounded(&mut b, &vals, cnt, &reachable);
                }
                _ => emit_front_answer_tail(&mut b, &mut tr, &answers, &live),
            }
            for _ in 0..3 {
                let d = tr.sample_ext(&mut b);
                b.public(d.as_cell());
            }
            for (c, oh) in cells.iter().zip(&onehots) {
                let Some((oh, sh)) = oh else { continue };
                let mut own = WhirTranscript::for_builder(&mut b);
                own.absorb_const_bytes(&lprefix);
                let _ = own.sample_ext(&mut b);
                let src = if m == M::ShadowLocal { sh } else { oh };
                emit_r2_local_tail(&mut b, &mut own, c, &suffix, src).expect("tail");
                for _ in 0..2 {
                    let d = own.sample_ext(&mut b);
                    b.public(d.as_cell());
                }
            }
            compile(b.finish())
        };
        let host = || -> Vec<FEE> {
            let mut out = Vec::new();
            let mut h = Host::new(&[]);
            h.append_bytes(&prefix);
            for (g, &(_, _, t)) in slots.iter().zip(&groups) {
                for v in &g[..t] {
                    h.append_field_element(v);
                }
            }
            for _ in 0..3 {
                out.push(h.sample_field_element());
            }
            for (g, &(variable, _, t)) in slots.iter().zip(&groups) {
                if !variable {
                    continue;
                }
                let mut l = Host::new(&[]);
                l.append_bytes(&lprefix);
                let _ = l.sample_field_element();
                for v in &g[..t] {
                    l.append_field_element(v);
                }
                l.append_bytes(&suffix);
                out.push(l.sample_field_element());
                out.push(l.sample_field_element());
            }
            out
        };
        let run = |m: M| -> Vec<FEE> {
            execute(&build(m), &[words.clone()])
                .unwrap_or_else(|e| panic!("{m:?} executes: {e:?}"))
                .public_words
                .iter()
                .map(|(_, w)| word_as_ext(w).expect("ext"))
                .collect()
        };
        let want = host();
        assert_eq!(
            run(M::Honest),
            want,
            "z, α, β and each (z_g, α_g) are the host's"
        );
        for m in [M::ShadowT, M::CapCount, M::NoCompaction] {
            let got = run(m);
            assert_ne!(got[..3], want[..3], "{m:?} moves the main draws");
        }
        let got = run(M::ShadowLocal);
        assert_eq!(got[..3], want[..3], "the local mutant keeps the main draws");
        assert_ne!(
            got[5..7],
            want[5..7],
            "ShadowLocal moves the t = 4 group's (z_g, α_g)"
        );
    }

    /// The front at data shape: `emit_compact_exts` lists the live answers in order (static slots,
    /// a variable group at t = 1 and at t = 4, an absent slot BEFORE a present one is impossible
    /// inside a group, so the dead slots are each group's tail), zeros from the count on, and the
    /// count; a static slot moves no instruction. The values are the Rust compaction's.
    #[test]
    fn the_front_answers_compact_to_the_live_prefix() {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::compiler::compile;
        use crate::lfm::edsl::WrapHash;
        use crate::lfm::executor::execute;
        use crate::lfm::word::{base_word, ext_word, word_as_base, word_as_ext};
        use crate::tables::types::{FE, FEE};
        // Groups: fixed (4 static slots), variable t = 1, fixed P (1 static), variable t = 4,
        // variable t = 2.
        let groups: [(bool, usize, usize); 5] = [
            (false, 4, 4),
            (true, 4, 1),
            (false, 1, 1),
            (true, 4, 4),
            (true, 4, 2),
        ];
        let fee = |k: u64| FEE::new([FE::from(k), FE::from(k + 7), FE::from(3 * k + 1)]);
        let mut words = Vec::new();
        let mut want = Vec::new();
        let mut k = 0u64;
        for &(variable, cap, t) in &groups {
            for p in 0..cap {
                k += 1;
                let live = p < t;
                words.push(ext_word(&if live { fee(k) } else { FEE::zero() }));
                if variable {
                    words.push(base_word(FE::from(u64::from(live))));
                }
                if live {
                    want.push(fee(k));
                }
            }
        }
        let n: usize = groups.iter().map(|g| g.1).sum();
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena(words.len() as u32);
        let mut at = 0u32;
        let mut items = Vec::new();
        for &(variable, cap, _) in &groups {
            for _ in 0..cap {
                let v = b.hint_word(a, at).as_ext();
                at += 1;
                let live = variable.then(|| {
                    at += 1;
                    b.hint_felt(a, at - 1)
                });
                items.push((v, live));
            }
        }
        let (out, count) = emit_compact_exts(&mut b, &items);
        assert_eq!(out.len(), n);
        for v in &out {
            b.public(v.as_cell());
        }
        b.public(count.as_cell());
        let program = compile(b.finish());
        let got: Vec<_> = execute(&program, &[words])
            .expect("executes")
            .public_words
            .iter()
            .map(|(_, w)| *w)
            .collect();
        let values: Vec<FEE> = got[..n]
            .iter()
            .map(|w| word_as_ext(w).expect("ext"))
            .collect();
        let mut padded = want.clone();
        padded.resize(n, FEE::zero());
        assert_eq!(
            values, padded,
            "the live answers, in order, zeros past the count"
        );
        assert_eq!(
            word_as_base(&got[n]).expect("count"),
            FE::from(want.len() as u64)
        );
    }

    /// Review R-ROUTE2-D10 M3 (and DESC-LEAF M4's per-block case P < U): phase C's absorb values
    /// with two of four routed members present and five local pairs, the first absent (an absent
    /// local table before present ones) and one more absent between. The gather lists the present
    /// global pairs, then the present local pairs contiguously, zero past the count, and the count
    /// is `2P + 2·Σ` local presence = 10. The uncompacted gather (the mutant) executes to other
    /// values. All presences are hinted cells.
    #[test]
    fn the_local_gather_compacts_absent_local_tables() {
        use crate::lfm::builder::{Ext, LfmBuilder};
        use crate::lfm::compiler::compile;
        use crate::lfm::edsl::WrapHash;
        use crate::lfm::executor::execute;
        use crate::lfm::word::{base_word, ext_word, word_as_ext};
        use crate::tables::types::{FE, FEE};
        let (u, l) = (4usize, 5usize);
        let member_present = [1u64, 1, 0, 0];
        let local_present = [0u64, 1, 1, 0, 1];
        let fee = |k: u64| FEE::new([FE::from(k), FE::from(k + 7), FE::from(3 * k + 1)]);
        let gp = |m: usize| (fee(100 + 2 * m as u64), fee(101 + 2 * m as u64));
        let lp = |s: usize| (fee(500 + 2 * s as u64), fee(501 + 2 * s as u64));
        let build = |dropped: bool| {
            local_compaction::set(dropped);
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena((3 * u + 3 * l) as u32);
            let mut values: Vec<Ext> = Vec::new();
            let mut present = Vec::new();
            for m in 0..u {
                let at = (3 * m) as u32;
                let (p, q) = (b.hint_word(a, at).as_ext(), b.hint_word(a, at + 1).as_ext());
                let pr = b.hint_felt(a, at + 2);
                values.push(b.emul_base(p, pr));
                values.push(b.emul_base(q, pr));
                present.push(pr);
            }
            let mut local = Vec::new();
            for s in 0..l {
                let at = (3 * (u + s)) as u32;
                let (p, q) = (b.hint_word(a, at).as_ext(), b.hint_word(a, at + 1).as_ext());
                let pr = b.hint_felt(a, at + 2);
                local.push((p, q, pr));
            }
            let two = b.felt_const(FE::from(2u64));
            let mut sum = present[0];
            for &x in &present[1..] {
                sum = b.add(sum, x);
            }
            let count = b.mul(sum, two);
            let (count, reachable) = emit_local_gather(&mut b, &mut values, count, u, &local);
            local_compaction::set(false);
            assert_eq!(reachable.last(), Some(&(2 * (u + l))));
            for v in &values {
                b.public(v.as_cell());
            }
            b.public(count.as_cell());
            compile(b.finish())
        };
        let mut words = Vec::new();
        for m in 0..u {
            words.extend([ext_word(&gp(m).0), ext_word(&gp(m).1)]);
            words.push(base_word(FE::from(member_present[m])));
        }
        for s in 0..l {
            words.extend([ext_word(&lp(s).0), ext_word(&lp(s).1)]);
            words.push(base_word(FE::from(local_present[s])));
        }
        let run = |p: &crate::lfm::compiler::LfmProgram| -> Vec<FEE> {
            execute(p, &[words.clone()])
                .expect("executes")
                .public_words
                .iter()
                .map(|(_, w)| {
                    word_as_ext(w).unwrap_or_else(|| {
                        FEE::new([
                            crate::lfm::word::word_as_base(w).expect("base"),
                            FE::zero(),
                            FE::zero(),
                        ])
                    })
                })
                .collect()
        };
        let mut want: Vec<FEE> = Vec::new();
        for m in 0..u {
            if member_present[m] == 1 {
                want.extend([gp(m).0, gp(m).1]);
            }
        }
        for s in 0..l {
            if local_present[s] == 1 {
                want.extend([lp(s).0, lp(s).1]);
            }
        }
        let count = want.len() as u64;
        want.resize(2 * (u + l), FEE::zero());
        want.push(FEE::new([FE::from(count), FE::zero(), FE::zero()]));
        assert_eq!(count, 10);
        let honest = run(&build(false));
        assert_eq!(
            honest, want,
            "present global pairs, then present local pairs, zero tail"
        );
        let mutant = run(&build(true));
        assert_ne!(
            mutant, want,
            "the uncompacted gather executes to other values"
        );
        assert_eq!(mutant.last(), want.last(), "the same count");
    }

    /// Review R-ROUTE2-D10 I1: a routed class with units and no chunk cells is refused at emission
    /// (each unit's chunk-presence tie reads its first chunk cell); the production caps emit.
    #[test]
    fn the_chunk_tie_fails_closed_without_chunk_cells() {
        use crate::lfm::builder::LfmBuilder;
        // Review R-ROUTE2-PAGE L2: P too (every routed class), and the last K.
        for class in ['F', 'W', 'P', 'K'] {
            let caps = route_caps(class).expect("a routed class");
            assert!(caps.units > 0 && caps.chunks > 0);
            let mut b = LfmBuilder::new();
            let arena = b.declare_arena(0);
            let e = emit_route_cells(
                &mut b,
                arena,
                &mut 0,
                0,
                class,
                RouteCaps { chunks: 0, ..caps },
            )
            .expect_err("refused");
            assert!(e.contains("no chunk cells"), "{class}: {e}");
            let mut b = LfmBuilder::new();
            let arena = b.declare_arena(0);
            assert!(emit_route_cells(&mut b, arena, &mut 0, 0, class, caps).is_ok());
        }
    }

    /// Review R-ROUTE2-PAGE L2: every routed class's production caps (rectangle and staircase)
    /// emit the route cells, the routed wires and the routed stream, so a cap of 0 or 1 (page run
    /// 1's "a draw slot a bin at least") is caught on the laptop before a card run.
    #[test]
    fn every_routed_class_emits_its_routed_stream_at_its_caps() {
        use crate::lfm::builder::LfmBuilder;
        for (class, caps) in ['F', 'W', 'P', 'K']
            .into_iter()
            .flat_map(|c| [(c, route_caps(c)), (c, route_caps_stair(c))])
        {
            let caps = caps.expect("a routed class");
            let mut b = LfmBuilder::new()
                .with_wrap_hash(super::super::edsl::WrapHash::Blake3)
                .with_b3_lean(true);
            let arena = b.declare_arena(0);
            let mut at = 0u32;
            let (heads, members, _) =
                emit_route_cells(&mut b, arena, &mut at, 0, class, caps).expect("cells");
            let cells_at = b.instrs().len();
            let (outputs, bins) = hint_routed_wires(&mut b, arena, &mut at, heads, caps);
            assert_eq!(bins.len(), caps.bins, "{class}: a bin a cap");
            let mut t = WhirTranscript::for_builder(&mut b);
            t.absorb_const_bytes(b"routed-stream-ca");
            let (claims, _) = emit_routed_stream(
                &mut b,
                &mut t,
                &outputs,
                &bins,
                &members,
                RouteMutation::Honest,
            );
            assert_eq!(claims.len(), members.len(), "{class}: a claim a member");
            // Rows (the pricing the D11 (ii) lever quotes): the route cells alone, then all.
            let total = b.instrs().len();
            let program = super::super::compiler::compile(b.finish());
            let rows: usize = program
                .instrs
                .iter()
                .map(|i| super::super::compiler::chip_rows_of(i).1)
                .sum();
            println!(
                "R2CAPS {class} {}: {cells_at} / {total} instrs (route cells / all); compiled rows {rows}",
                caps.stair.map_or("rect", |_| "stair"),
            );
        }
    }

    /// Review R-ROUTE2-PAGE M1: P's routed caps are B1's page slot list (one source): a P route of
    /// `page_slots_total()` units in one bin is within the caps and lays out; one more unit is a
    /// named refusal. Admission never reaches it: a page kind past its own list is refused by
    /// `slot_schedule` (route2_admit) and by the packer (`slot_pack`, shown here).
    #[test]
    fn the_p_route_caps_are_b1s_page_slot_list() {
        let caps = route_caps('P').expect("P caps");
        let page = slot_plan::page_slots_total();
        assert_eq!((caps.units, caps.trees, caps.bins), (page, page, 1));
        assert_eq!(
            page,
            slot_plan::PAGE_SLOTS.iter().map(|s| s.1).sum::<usize>()
        );
        let route = |n: usize| StreamRoute {
            group: 0,
            class: 'P',
            units: (0..n)
                .map(|m| Unit {
                    member: m,
                    slot: m,
                    chunk: 0,
                    chunks: 1,
                    tree_vars: 18,
                    row_vars: 16,
                })
                .collect(),
            bins: vec![(0..n).collect()],
            closed: vec![false],
        };
        let at_max = route(page);
        check_route(&at_max).expect("well formed");
        check_caps(&at_max, caps).expect("the slot list's maximum is within the caps");
        route_arena_at(&at_max, caps).expect("lays out");
        let e = check_caps(&route(page + 1), caps).expect_err("one past the list");
        assert!(e.contains("past its caps"), "{e}");
        let over: Vec<slot_plan::Tab> = (0..slot_plan::PAGE_SLOTS[0].1 + 1)
            .map(|air| slot_plan::Tab {
                air,
                kind: slot_plan::PAGE_SLOTS[0].0.to_string(),
                width: 5,
                vars: 18,
            })
            .collect();
        let e = slot_plan::slot_pack(&over).expect_err("a page kind past its list");
        assert!(e.contains("page slot PAGE_W"), "{e}");
    }

    /// Level 1's descriptor v2 over `arena` publishes the host's digest; a routed stream's map
    /// forged in the arena (two positions' unit ids swapped, a table's chunk moved to another
    /// LEAF start, a bin's draw count lowered) publishes another, which the verifier's comparison
    /// refuses.
    fn level1_v2_check(classes: &str, arena: &[u64], digest: &[u8; 32], routes: &[StreamRoute]) {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::compiler::compile;
        use crate::lfm::edsl::WrapHash;
        use crate::lfm::executor::execute;
        use crate::lfm::word::base_word;
        use crate::tables::types::FE;
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena(arena.len() as u32);
        emit_descriptor_v2(&mut b, a, 0, classes, 0).expect("v2 cells");
        let program = compile(b.finish());
        let mut rows = [0usize; crate::lfm::compiler::NUM_CHIPS];
        for i in &program.instrs {
            let (c, n) = crate::lfm::compiler::chip_rows_of(i);
            rows[c] += n;
        }
        let b3l = rows[crate::lfm::compiler::chip::B3L];
        println!(
            "R2B4B v2 {classes}: {} arena words, level-1 rows by chip {rows:?} = {} (+{} lean rows for {b3l} compressions)",
            arena.len(),
            rows.iter().sum::<usize>(),
            7 * b3l
        );
        let published = |words: &[u64]| -> Result<[u8; 32], String> {
            let arena: Vec<_> = words.iter().map(|&w| base_word(FE::from(w))).collect();
            let exec = execute(&program, &[arena]).map_err(|e| format!("{e:?}"))?;
            let mut out = [0u8; 32];
            for (k, (_, word)) in exec.public_words.iter().enumerate() {
                for (l, lane) in word.iter().enumerate() {
                    let v = u32::try_from(lane.canonical()).expect("a lane");
                    out[16 * k + 4 * l..16 * k + 4 * l + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            Ok(out)
        };
        assert_eq!(
            &published(arena).expect("executes"),
            digest,
            "{classes}: v2 digest"
        );
        let Some(r) = routes.first() else { return };
        // Offsets of the first routed stream's sections in the arena.
        let caps = route_caps(r.class).expect("caps");
        let b1 = crate::lfm::route2_descriptor::slots_of(classes)
            .expect("slots")
            .len()
            * crate::lfm::route2_descriptor::SLOT_ARENA_WORDS;
        let bins_at = 4 + b1 + 4;
        let pos_at = bins_at + caps.bins * (1 + caps.draws);
        let pos_words = 3 + 2 * caps.slots;
        let members_at = pos_at + caps.bins * caps.trees * pos_words;
        let member_words = 3 + 2 * caps.chunks + caps.coords;
        let mut forged = arena.to_vec();
        forged.swap(pos_at + 1, pos_at + pos_words + 1);
        let swapped_differs = forged == arena || published(&forged).map_or(true, |d| &d != digest);
        assert!(swapped_differs, "{classes}: two positions' ids swapped");
        let mut forged = arena.to_vec();
        forged[members_at + 3 + caps.chunks] += 1;
        assert!(
            published(&forged).map_or(true, |d| &d != digest),
            "{classes}: a chunk's LEAF start moved"
        );
        let mut forged = arena.to_vec();
        let last = (0..caps.draws)
            .rev()
            .find(|&d| forged[bins_at + 1 + d] == 1);
        if let Some(d) = last {
            forged[bins_at + 1 + d] = 0;
            assert!(
                published(&forged).map_or(true, |x| &x != digest),
                "{classes}: a bin's draw count lowered"
            );
        }
        let _ = member_words;
    }

    /// ★ Lever A: a fixed class's route and slots. The fixed routes pass the route checks; a C
    /// route with one tree height changed, a chunk moved to another bin, or an E route with one
    /// table fewer is a named admission refusal. In the program, the B1 cells of a C group at the
    /// class constants execute; a C slot at another height (its unary cells consistent) or absent
    /// has no execution.
    #[test]
    fn lever_a_fixed_classes_are_constants() {
        use crate::lfm::route2_descriptor::{
            HEIGHT_CAP, RECORD_WORDS, SLOT_ARENA_WORDS, descriptor_arena, descriptor_of,
            emit_descriptor, slots_of,
        };
        use crate::lfm::word::{LfmWord, base_word};
        use crate::tables::types::FE;
        for class in ['C', 'E'] {
            let f = fixed_route(class).expect("fixed");
            check_route(&f).expect("a well-formed route");
            check_fixed_route(&f, &f).expect("itself");
        }
        assert!(fixed_route('F').is_none() && fixed_route('K').is_none());
        let c = fixed_route('C').expect("C");
        let mut r = c.clone();
        r.units[4].tree_vars = 23;
        let e = check_fixed_route(&r, &c).expect_err("a tree height");
        assert!(e.contains("off its class's fixed ladder"), "{e}");
        let mut r = c.clone();
        r.bins[0] = vec![0, 1];
        r.bins[1] = vec![2, 3, 4, 5];
        assert!(check_fixed_route(&r, &c).is_err(), "a chunk in another bin");
        let ef = fixed_route('E').expect("E");
        let mut r = ef.clone();
        r.units.pop();
        r.bins[3].clear();
        assert!(check_fixed_route(&r, &ef).is_err(), "an E table fewer");
        // In the program: tuple CP (one C group, the page group).
        const CLASSES: &str = "CP";
        let slots = slots_of(CLASSES).expect("slots");
        let (row, n) = fixed_slots('C').expect("C slots");
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena((slots.len() * SLOT_ARENA_WORDS) as u32);
        let (cells, _) = emit_descriptor(&mut b, a, 0, CLASSES).expect("B1");
        emit_fixed_class_cells(&mut b, &cells[..n], 'C').expect("C is fixed");
        let program = crate::lfm::compiler::compile(b.finish());
        let arena_for = |height: usize, present: bool| -> Vec<LfmWord> {
            let mut records = Vec::new();
            for (s, &(class, kind)) in slots.iter().enumerate() {
                let (on, h) = if s < n {
                    if s == 2 {
                        (present, if present { height } else { 0 })
                    } else {
                        (true, row)
                    }
                } else {
                    (false, 0)
                };
                records.extend([kind, u8::from(on), h as u8, class as u8]);
                records.extend([0u8; 8]);
            }
            let schedule = slot_plan::SlotSchedule {
                classes: CLASSES.into(),
                records,
                digest: [0; 32],
                member_slots: Vec::new(),
            };
            let words = descriptor_arena(&descriptor_of(&schedule).expect("B1").words);
            words.iter().map(|&w| base_word(FE::from(w))).collect()
        };
        let run = |arena: Vec<LfmWord>| crate::lfm::executor::execute(&program, &[arena]);
        run(arena_for(row, true)).expect("the class constants execute");
        assert!(
            run(arena_for(row - 1, true)).is_err(),
            "a C slot at another height"
        );
        assert!(run(arena_for(0, false)).is_err(), "an absent C slot");
        let _ = (HEIGHT_CAP, RECORD_WORDS);
    }

    /// The last-K piece: only the tuple's LAST K group is routed (a full K keeps its fixed route),
    /// at structural caps (FULL's five KECCAK_RND, one bin, steps `(FULL_K_ROW + 2) / 2`), through
    /// the ONE routed-group list both descriptor sites read; a last K of the closer alone is a named
    /// refusal; a tuple with no K routes none.
    #[test]
    fn only_the_last_k_group_is_routed_at_structural_caps() {
        use crate::lfm::route2_descriptor::slots_of;
        let caps = route_caps('K').expect("the last K is routed");
        assert_eq!(
            (
                caps.units,
                caps.trees,
                caps.bins,
                caps.chunks,
                caps.coords,
                caps.draws
            ),
            (5, 5, 1, 1, 0, 1)
        );
        assert_eq!(
            caps.slots, 9,
            "a KECCAK_RND tree at FULL_K_ROW + 2 = 18 vars"
        );
        for (classes, want) in [
            ("KKP", vec![(1, 'K'), (2, 'P')]),
            (
                "KKKCCWFFP",
                vec![(2, 'K'), (5, 'W'), (6, 'F'), (7, 'F'), (8, 'P')],
            ),
            ("KFFP", vec![(0, 'K'), (1, 'F'), (2, 'F'), (3, 'P')]),
            ("CFP", vec![(1, 'F'), (2, 'P')]),
        ] {
            let got: Vec<(usize, char)> = routed_groups(classes, route_caps)
                .expect("routed groups")
                .into_iter()
                .map(|(g, c, _)| (g, c))
                .collect();
            assert_eq!(got, want, "{classes}");
            let stair: Vec<(usize, char)> = routed_groups(classes, route_caps_stair)
                .expect("stair")
                .into_iter()
                .map(|(g, c, _)| (g, c))
                .collect();
            assert_eq!(stair, want, "{classes} (stair)");
        }
        // Review R-ROUTE2-LASTK L4: the count check refuses a selection that routes a full K.
        let every_k =
            |classes: &str, _g: usize, c: char, caps_of: fn(char) -> Option<RouteCaps>| {
                let _ = classes;
                caps_of(c)
            };
        let e = routed_groups_by("KKP", route_caps, every_k).expect_err("a full K routed");
        assert!(e.contains("not the last K"), "{e}");
        // The steps cap: a tree one step taller than the last K's is refused by name.
        let mut tall = full_k_route();
        tall.units[0].tree_vars = 2 * caps.slots + 1;
        let e = check_caps(&tall, caps).expect_err("a taller tree");
        assert!(e.contains("step cap"), "{e}");
        check_caps(&full_k_route(), caps)
            .expect("a full five-unit route is within the last K's caps");
        // The last K's senders: present slots `on` of its six (five KECCAK_RND, the closer).
        const CLASSES: &str = "KKP";
        let slots = slots_of(CLASSES).expect("slots");
        let last = group_slots(CLASSES, 1).expect("group 1");
        let schedule_for = |on: &[usize]| -> slot_plan::SlotSchedule {
            let mut records = Vec::new();
            for (s, &(class, kind)) in slots.iter().enumerate() {
                let present = !last.contains(&s) || on.contains(&(s - last.start));
                let h = if present { FULL_K_ROW } else { 0 };
                records.extend([kind, u8::from(present), h as u8, class as u8]);
                records.extend([0u8; 8]);
            }
            slot_plan::SlotSchedule {
                classes: CLASSES.into(),
                records,
                digest: [0; 32],
                member_slots: Vec::new(),
            }
        };
        check_last_k_senders(&schedule_for(&[0, 5])).expect("one sender and the closer");
        check_last_k_senders(&schedule_for(&[0, 1, 2, 3, 4, 5])).expect("five senders");
        let e = check_last_k_senders(&schedule_for(&[5])).expect_err("the closer alone");
        assert!(e.contains("no KECCAK_RND sender"), "{e}");
    }

    /// ★ Lever A, typed full K: admission and the program's constants. Tuple `KKP`: the first K group
    /// must be full (every slot present at row 16), the last K group's sender count is data.
    /// - host: `check_full_k` passes a full first group with a partial last one, and refuses by name
    ///   an absent first-group slot or one at another height; `full_k_route` is a well-formed route
    ///   that passes `check_fixed_route` against itself and refuses a sender fewer;
    /// - program: `emit_full_k_cells` on the first group's B1 cells executes for the full group and
    ///   has no execution for an absent slot or a slot at another height.
    #[test]
    fn lever_a_full_k_groups_are_constants() {
        use crate::lfm::route2_descriptor::{
            SLOT_ARENA_WORDS, descriptor_arena, descriptor_of, emit_descriptor, slots_of,
        };
        use crate::lfm::word::{LfmWord, base_word};
        use crate::tables::types::FE;
        const CLASSES: &str = "KKP";
        let slots = slots_of(CLASSES).expect("slots");
        let first = group_slots(CLASSES, 0).expect("group 0");
        let last = group_slots(CLASSES, 1).expect("group 1");
        // `tamper`: (slot, present, height) for one slot of the first group.
        let schedule_for = |tamper: Option<(usize, bool, usize)>| -> slot_plan::SlotSchedule {
            let mut records = Vec::new();
            for (s, &(class, kind)) in slots.iter().enumerate() {
                let (on, h) = if first.contains(&s) {
                    match tamper {
                        Some((t, on, h)) if t == s => (on, h),
                        _ => (true, FULL_K_ROW),
                    }
                } else if last.contains(&s) {
                    // A partial last K: two senders and the closer.
                    let k = s - last.start;
                    if k < 2 || k == 5 {
                        (true, FULL_K_ROW)
                    } else {
                        (false, 0)
                    }
                } else {
                    (false, 0)
                };
                records.extend([kind, u8::from(on), h as u8, class as u8]);
                records.extend([0u8; 8]);
            }
            slot_plan::SlotSchedule {
                classes: CLASSES.into(),
                records,
                digest: [0; 32],
                member_slots: Vec::new(),
            }
        };
        check_full_k(&schedule_for(None)).expect("a full first K, a partial last K");
        for (tamper, why) in [
            ((2, false, 0), "an absent sender"),
            ((5, false, 0), "an absent closer"),
            ((1, true, 15), "a sender at row 15"),
        ] {
            let e = check_full_k(&schedule_for(Some(tamper))).expect_err(why);
            assert!(e.contains("is not full"), "{why}: {e}");
        }
        let k = full_k_route();
        check_route(&k).expect("a well-formed route");
        check_fixed_route(&k, &k).expect("itself");
        let mut r = k.clone();
        r.units.pop();
        r.bins[0].pop();
        assert!(check_fixed_route(&r, &k).is_err(), "a sender fewer");
        // In the program.
        let mut b = LfmBuilder::new()
            .with_wrap_hash(crate::lfm::edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena((slots.len() * SLOT_ARENA_WORDS) as u32);
        let (cells, _) = emit_descriptor(&mut b, a, 0, CLASSES).expect("B1");
        emit_full_k_cells(&mut b, &cells[first.clone()]);
        let program = crate::lfm::compiler::compile(b.finish());
        let arena_for = |tamper: Option<(usize, bool, usize)>| -> Vec<LfmWord> {
            let words = descriptor_arena(&descriptor_of(&schedule_for(tamper)).expect("B1").words);
            words.iter().map(|&w| base_word(FE::from(w))).collect()
        };
        let run = |arena: Vec<LfmWord>| crate::lfm::executor::execute(&program, &[arena]);
        run(arena_for(None)).expect("the full K constants execute");
        assert!(
            run(arena_for(Some((2, false, 0)))).is_err(),
            "an absent sender"
        );
        assert!(
            run(arena_for(Some((5, false, 0)))).is_err(),
            "an absent closer"
        );
        assert!(
            run(arena_for(Some((1, true, 15)))).is_err(),
            "a sender at row 15"
        );
    }

    /// D3 / D4 completeness census (tolerant: one line a statement, nothing panics): admission, the
    /// kind-degree table, the C / E constants, the K shapes (every K group but the last full: five
    /// KECCAK_RND senders and the closer at row 16), the rectangular caps and the per-bin staircase
    /// Route 2, B7a: the level-1 leaf program of each statement in `CENSUS_FILES` (the verifier's
    /// plan: no proving) under today's leaf and under `ZF_R2_LEAF=rect` and `=stair`: instructions
    /// by kind (the executor's work) and real rows by chip (what the card proves). Sets the env var
    /// itself: run alone.
    #[test]
    #[ignore = "route-2 B7a: needs CENSUS_ELF + CENSUS_FILES; sets ZF_R2_LEAF"]
    fn route2_b7a_leaf_instruction_census() {
        use crate::lfm::compiler::{NUM_CHIPS, chip_rows_of};
        use crate::lfm::levels_file::BlockLevelsFile;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let presets = crate::lfm::whir_block::verifier_presets(format);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let names = [
            "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX",
            "CAP", "CAP_READ",
        ];
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .expect("decode")
                .1
                .statement;
            // Review R-ROUTE2-SLOTS H1: `R2B7A_MODES` (comma list; `today` = unset) picks the
            // modes, e.g. `stair-replace-chain` (emission must not panic on any tuple).
            let modes: Vec<Option<String>> = match std::env::var("R2B7A_MODES") {
                Ok(list) => list
                    .split(',')
                    .map(|m| (m != "today").then(|| m.to_string()))
                    .collect(),
                Err(_) => vec![None, Some("rect".into()), Some("stair".into())],
            };
            for mode in modes.iter().map(Option::as_deref) {
                // SAFETY: the test runs alone (ignored, named filter); nothing else reads the env.
                unsafe {
                    match mode {
                        Some(m) => std::env::set_var("ZF_R2_LEAF", m),
                        None => std::env::remove_var("ZF_R2_LEAF"),
                    }
                }
                let t = std::time::Instant::now();
                let plan =
                    crate::lfm::whir_block::verifier_plan(&elf, st.view(), &presets).expect("plan");
                let derive = t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let program = crate::lfm::whir_block::leaf_program_with(
                    &plan,
                    0,
                    crate::lfm::whir_block::LeafChecks::ALL,
                )
                .expect("leaf");
                let emit = t.elapsed().as_secs_f64();
                let mut rows = [0usize; NUM_CHIPS];
                let mut kinds = [0usize; NUM_CHIPS];
                for i in &program.instrs {
                    let (c, n) = chip_rows_of(i);
                    rows[c] += n;
                    kinds[c] += 1;
                }
                let arena: usize = program.arena_schema.lens.iter().map(|&l| l as usize).sum();
                println!(
                    "R2B7A {} {:?}: instrs {} | by kind {:?} | rows {:?} = {:.3} M | arena words {arena} | derive {derive:.2}s emit {emit:.2}s",
                    std::path::Path::new(path)
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    mode.unwrap_or("today"),
                    program.instrs.len(),
                    names
                        .iter()
                        .zip(&kinds)
                        .filter(|x| *x.1 > 0)
                        .collect::<Vec<_>>(),
                    names
                        .iter()
                        .zip(&rows)
                        .filter(|x| *x.1 > 0)
                        .collect::<Vec<_>>(),
                    rows.iter().sum::<usize>() as f64 / 1e6,
                );
            }
        }
        // SAFETY: as above.
        unsafe { std::env::remove_var("ZF_R2_LEAF") };
    }

    /// Route 2 (review R-ROUTE2-8C, point b): the no-shift rule (a statement rule of governance
    /// since D14; it refused at the DEFAULT verifier before) never refuses an honest release statement: every table of every statement
    /// in `CENSUS_FILES` passes `check_no_shift`, every AIR (by name and width) is checked, and the
    /// kinds seen cover every record kind (`RECORD_KINDS`) or the test names the ones it did not
    /// see. Statement only.
    #[test]
    #[ignore = "route-2 no-shift census: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_no_release_air_reads_a_shifted_row() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use stark::multilinear_table::ArgueShape;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut kinds: std::collections::BTreeSet<String> = Default::default();
        let mut airs: std::collections::BTreeSet<(String, usize)> = Default::default();
        let mut statements = 0usize;
        let (mut pages_ok, mut max_low, mut top_pages, mut min_top) =
            (0usize, 0u64, 0usize, u64::MAX);
        let mut committed: std::collections::BTreeSet<usize> = Default::default();
        let mut governed = 0usize;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            crate::lfm::route2_phase_c::check_no_shift(&frame)
                .unwrap_or_else(|e| panic!("{path}: {e}"));
            // D10 (PAGE_*, the lead's condition (4)): the page-base rule's census, and REGISTER's
            // committed_bytes (FINI's x254 = the public output's length) over the statements.
            let bad: Vec<u64> = frame
                .page_tables
                .iter()
                .map(|t| t.base)
                .filter(|&b| slot_plan::page_base_admitted(b).is_err())
                .collect();
            if bad.is_empty() {
                pages_ok += 1;
            } else {
                println!("R2CENSUS {path}: page bases refused by the rule: {bad:#x?}");
            }
            for t in &frame.page_tables {
                if t.base >> 43 == 0 {
                    max_low = max_low.max(t.base);
                } else {
                    top_pages += 1;
                    min_top = min_top.min(t.base);
                }
            }
            committed.insert(st.view().public_output.len());
            slot_plan::route2_admit(&frame, &format).unwrap_or_else(|e| panic!("{path}: {e}"));
            // D14: governance per statement (the census count the lead asked for).
            match crate::lfm::whir_block::r2_leaf_governs(
                elf.as_slice().into(),
                &frame,
                &st.view(),
                &format,
                &opts,
            ) {
                Ok(_) => {
                    governed += 1;
                    println!("R2GOV {path}: governed");
                }
                Err(reason) => println!("R2GOV {path}: NOT governed: {reason}"),
            }
            let refs = frame.airs.air_refs();
            for &air in &frame.order {
                let (w, v) = frame.shapes[air];
                if airs.insert((refs[air].name().to_string(), w)) {
                    let layout =
                        crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout");
                    assert!(
                        !ArgueShape::of(&layout.statement()).shifted,
                        "{}: shifted",
                        refs[air].name()
                    );
                }
                kinds.insert(slot_plan::kind_of(refs[air].name()));
            }
            statements += 1;
        }
        let unseen: Vec<&str> = slot_plan::RECORD_KINDS
            .iter()
            .copied()
            .filter(|k| !kinds.contains(*k))
            .collect();
        println!(
            "R2NOSHIFT {statements} statements: {} AIRs (name, width) unshifted, {} kinds; record kinds not seen: {unseen:?}",
            airs.len(),
            kinds.len()
        );
        println!(
            "R2CENSUS page bases: {pages_ok}/{statements} statements admitted by the sign-extension \
             rule; largest low base {max_low:#x}; {top_pages} top-region page tables (lowest \
             {min_top:#x}); committed_bytes values {committed:?}"
        );
        println!("R2GOV summary: {governed}/{statements} statements governed");
    }

    /// The census statements (`CENSUS_FILES`, `:`-joined `.proof` paths), decoded.
    fn census_statements() -> Vec<(String, crate::block_whir::OwnedBlockStatement)> {
        use crate::lfm::levels_file::BlockLevelsFile;
        std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
            .map(|path| {
                let bytes = std::fs::read(path).expect("proof");
                let st = BlockLevelsFile::from_published(&bytes, None)
                    .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                    .expect("decode")
                    .1
                    .statement;
                (path.to_string(), st)
            })
            .collect()
    }

    /// Route 2 (review R-ROUTE2-8C-R2, medium (b)): the release's concrete AIR variants. One
    /// (name, width) key can denote several source programs (CPU's AIR carries its timestamp base,
    /// REGISTER's its final PC timestamp), so the census keys each AIR by its full program: the
    /// constraint program (nodes, roots, constants) and its bus interactions. Every distinct
    /// variant is checked unshifted; table names are unique within a frame; and the admission's
    /// no-shift check (every table, no key skipped) is timed per statement. Statement only.
    #[test]
    #[ignore = "route-2 AIR variant census: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_no_shift_over_every_air_variant() {
        use stark::multilinear_table::ArgueShape;
        use std::hash::{Hash, Hasher};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        // (name, width) -> the distinct (program hash, interactions) seen.
        type Variants = Vec<(u64, Vec<stark::lookup::BusInteraction>)>;
        let mut variants: std::collections::BTreeMap<(String, usize), Variants> =
            Default::default();
        let mut tables = 0usize;
        let mut ms: Vec<f64> = Vec::new();
        let statements = census_statements();
        for (path, st) in &statements {
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let t = std::time::Instant::now();
            crate::lfm::route2_phase_c::check_no_shift(&frame)
                .unwrap_or_else(|e| panic!("{path}: {e}"));
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            let refs = frame.airs.air_refs();
            let mut names = std::collections::HashSet::new();
            for &air in &frame.order {
                assert!(
                    names.insert(refs[air].name()),
                    "{path}: table name {} twice in one frame",
                    refs[air].name()
                );
                let (w, v) = frame.shapes[air];
                let program = refs[air].constraint_program();
                let mut h = std::collections::hash_map::DefaultHasher::new();
                program.nodes.hash(&mut h);
                program.roots.hash(&mut h);
                for c in &program.base_consts {
                    format!("{c:?}").hash(&mut h);
                }
                for c in &program.ext_consts {
                    format!("{c:?}").hash(&mut h);
                }
                let key = h.finish();
                let interactions = refs[air].bus_interactions().to_vec();
                let seen = variants
                    .entry((refs[air].name().to_string(), w))
                    .or_default();
                if !seen.iter().any(|(k, i)| *k == key && *i == interactions) {
                    let layout =
                        crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout");
                    let shifted = ArgueShape::of(&layout.statement()).shifted;
                    assert!(
                        !shifted,
                        "{path}: {} (variant {}) shifted",
                        refs[air].name(),
                        seen.len()
                    );
                    assert_eq!(
                        crate::lfm::route2_phase_c::reads_shifted_row(refs[air]),
                        shifted,
                        "{path}: {}: the admission predicate and the layout differ",
                        refs[air].name()
                    );
                    seen.push((key, interactions));
                }
                tables += 1;
            }
        }
        let total: usize = variants.values().map(Vec::len).sum();
        let multi: Vec<String> = variants
            .iter()
            .filter(|(_, v)| v.len() > 1)
            .map(|((n, w), v)| format!("{n}/{w}:{}", v.len()))
            .collect();
        let programs: std::collections::BTreeSet<u64> =
            variants.values().flatten().map(|(k, _)| *k).collect();
        ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "R2VARIANTS {} statements, {tables} tables: {} (name, width) keys, {total} distinct \
             (program, interactions) variants, {} distinct constraint programs, every variant \
             unshifted; keys with several variants: {}: {multi:?}",
            statements.len(),
            variants.len(),
            programs.len(),
            multi.len(),
        );
        println!(
            "R2NOSHIFTMS check_no_shift (every table) per statement: min {:.2} median {:.2} max {:.2} ms",
            ms[0],
            ms[ms.len() / 2],
            ms[ms.len() - 1]
        );
    }

    /// A dummy block proof around `statement`: every statement field, empty proof parts, as many
    /// batched argues and local argues as the format reads. Route-2 admission runs before any
    /// proof part is read, so this reaches it on the host verifier's own path.
    fn proof_around(
        statement: &crate::block_whir::OwnedBlockStatement,
        format: &crate::block_whir::BlockFormat,
    ) -> crate::block_whir::BlockWhirProof {
        let groups = statement.groups.len();
        let argue = || stark::multilinear_table::batched::BatchedArgue {
            bus_outputs: Vec::new(),
            gkr: Vec::new(),
            constraint: multilinear::sumcheck::SumcheckProof { rounds: Vec::new() },
            factor_values: Vec::new(),
            reduces: Vec::new(),
        };
        crate::block_whir::BlockWhirProof {
            proof: stark::multilinear_table::MultiProof {
                roots: Vec::new(),
                tables: Vec::new(),
                columns: Vec::new(),
                preprocessed: None,
            },
            table_num_vars: statement.table_num_vars.clone(),
            runtime_page_ranges: statement.runtime_page_ranges.clone(),
            table_counts: statement.table_counts.clone(),
            public_output: statement.public_output.clone(),
            num_private_input_pages: statement.num_private_input_pages,
            groups: statement.groups.clone(),
            prepared: Vec::new(),
            argues: (0..groups).map(|_| argue()).collect(),
            commit_ood: Vec::new(),
            fused_memory: statement.fused_memory,
            word_memory: statement.word_memory,
            call_tables: statement.call_tables.clone(),
            local: if format.local_lookups() {
                (0..groups).map(|_| Default::default()).collect()
            } else {
                Vec::new()
            },
            split: None,
        }
    }

    /// Route 2 (review R-ROUTE2-8C-R2, medium (b)), under D14: a concrete shifted AIR (HALT with
    /// a next-row transition, `table_airs::create_shifted_halt_air`) in a real release statement
    /// is ADMITTED on both verifier paths (the host's and the recursion plan's) and NOT GOVERNED,
    /// by the no-shift rule's name. Load-bearing: with the shifted HALT, the statement's other
    /// statement rules (`slot_schedule`, `check_f_degrees`) pass, so the no-shift rule alone
    /// refuses it. Control: the release HALT on the same statement passes admission on both
    /// paths (the host path then fails on the dummy proof body, never on a shift). Statement
    /// only (the first `CENSUS_FILES` entry).
    #[test]
    #[ignore = "route-2 no-shift paths: needs CENSUS_ELF + CENSUS_FILES"]
    fn a_shifted_air_is_refused_by_name_on_both_verifier_paths() {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        assert!(
            slot_plan::route2_governs(&format),
            "the default format is governed"
        );
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let statements = census_statements();
        let (path, st) = &statements[0];
        let proof = proof_around(st, &format);
        let presets = crate::lfm::whir_block::verifier_presets(format);
        let shifted_refusal =
            |e: &str| e.contains("table HALT") && e.contains("reads a shifted row");
        let host = || {
            crate::block_whir::verify_block_whir_traced(
                &proof,
                &elf,
                &opts,
                &format,
                stark::multilinear_table::batched::VerifierChecks::ALL,
            )
        };
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::SHIFTED_HALT_FOR_TEST.with(|c| c.set(false));
            }
        }
        let _reset = Reset;
        crate::SHIFTED_HALT_FOR_TEST.with(|c| c.set(true));
        // The frame holds the shifted HALT, and only the no-shift rule refuses it.
        let frame = crate::block_whir::block_frame(st.view(), &elf, &opts, &format).expect("frame");
        let refs = frame.airs.air_refs();
        let halt = refs
            .iter()
            .position(|a| a.name() == "HALT")
            .expect("a HALT table");
        let (w, v) = frame.shapes[halt];
        let layout = crate::multilinear_prove::layout_of(refs[halt], w, v).expect("layout");
        assert!(
            stark::multilinear_table::ArgueShape::of(&layout.statement()).shifted,
            "the variant reads a shifted row"
        );
        let schedule = slot_plan::slot_schedule(&frame).expect("schedule passes");
        slot_plan::check_f_degrees(&frame, &schedule.classes).expect("degrees pass");
        // D14: both paths ADMIT the shifted HALT (route-2 admission refuses nothing); governance
        // does not govern it, by the no-shift rule's name (today's leaf, with claim reduction).
        let g = crate::lfm::whir_block::r2_leaf_governs(
            elf.as_slice().into(),
            &frame,
            &st.view(),
            &format,
            &opts,
        )
        .err()
        .expect("not governed");
        assert!(
            g.starts_with(crate::lfm::whir_block::R2_GOV_RULES[3]) && shifted_refusal(&g),
            "{path}: governance: {g}"
        );
        println!("R2SHIFTPATH governance: {g}");
        drop(refs);
        // Host path: past admission (it then fails on the dummy proof body, never on a shift).
        match host() {
            Err(crate::Error::InvalidTableCounts(e)) if shifted_refusal(&e) => {
                panic!("{path}: host refused the shift at admission: {e}")
            }
            other => println!("R2SHIFTPATH host (past admission): {other:?}"),
        }
        // Recursion plan path: derives (not governed: today's leaf).
        crate::lfm::whir_block::verifier_plan(&elf, st.view(), &presets)
            .unwrap_or_else(|e| panic!("{path}: plan: the shifted HALT's plan derives: {e}"));
        println!("R2SHIFTPATH plan: derived (not governed)");
        // Control: the release HALT.
        crate::SHIFTED_HALT_FOR_TEST.with(|c| c.set(false));
        match host() {
            Err(crate::Error::InvalidTableCounts(e)) if e.contains("route 2") => {
                panic!("{path}: control host refused at admission: {e}")
            }
            other => println!("R2SHIFTPATH control host (past admission): {other:?}"),
        }
        let plan = crate::lfm::whir_block::verifier_plan(&elf, st.view(), &presets);
        assert!(plan.is_ok(), "{path}: control plan: {:?}", plan.err());
        println!("R2SHIFTPATH control plan: derived");
    }

    /// Route 2, the held tiered F column cap: each F group's opened column count `C` (its members'
    /// widths) by the group's F position in the statement's class string, one line a group
    /// (`R2FCAP <file> pos <i> of <nF> C <c>`), for the lead's per-position table. Statement only.
    #[test]
    #[ignore = "route-2 F cap census: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_f_columns_by_position() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let name = std::path::Path::new(path)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let nf = schedule.classes.chars().filter(|&c| c == 'F').count();
            let mut at = 0usize;
            let mut pos = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let class = schedule.classes.chars().nth(g).unwrap_or('?');
                let c: usize = frame.order[at..at + size]
                    .iter()
                    .map(|&a| frame.shapes[a].0)
                    .sum();
                at += size;
                if class == 'F' {
                    println!(
                        "R2FCAP {name} pos {pos} of {nf} C {c} classes {}",
                        schedule.classes
                    );
                    pos += 1;
                }
            }
        }
    }

    /// caps, with the worst overshoot. `CENSUS_ELF`, `CENSUS_FILES` as the other censuses.
    #[test]
    #[ignore = "route-2 D3/D4: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_d4_completeness_census() {
        use crate::lfm::levels_file::BlockLevelsFile;
        const STAIR: [usize; 7] = F_STAIR;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (mut n, mut ok_all) = (0usize, 0usize);
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            n += 1;
            let block = std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let bytes = std::fs::read(path).expect("proof");
            let st = match BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
            {
                Ok(x) => x.1.statement,
                Err(e) => {
                    println!("R2D4C {block} DECODE {e:?}");
                    continue;
                }
            };
            let frame =
                match crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format) {
                    Ok((f, _)) => f,
                    Err(e) => {
                        println!("R2D4C {block} ADMIT {e:?}");
                        continue;
                    }
                };
            let schedule = match slot_plan::slot_schedule(&frame) {
                Ok(s) => s,
                Err(e) => {
                    println!("R2D4C {block} SCHEDULE {e}");
                    continue;
                }
            };
            let mut fails: Vec<String> = Vec::new();
            if let Err(e) = super::super::route2_phase_c::check_kind_degrees(&frame) {
                fails.push(format!("DEGREE {e}"));
            }
            if let Err(e) = check_full_k(&schedule) {
                fails.push(format!("FULLK {e}"));
            }
            let routes = match stream_routes_checked(&frame, &schedule, false) {
                Ok(r) => r,
                Err(e) => {
                    println!("R2D4C {block} ROUTES {e}");
                    continue;
                }
            };
            let last_k = slot_plan::last_k(&schedule.classes);
            for r in &routes {
                let fixed = if r.class == 'K' && Some(r.group) != last_k {
                    Some(full_k_route())
                } else {
                    fixed_route(r.class)
                };
                if r.class == 'K' && fixed.is_none() {
                    continue; // the last K group: its sender count is data
                }
                if let Some(f) = fixed {
                    if let Err(e) = check_fixed_route(r, &f) {
                        fails.push(format!("FIXED {e}"));
                    }
                    continue;
                }
                let caps = route_caps(r.class).expect("routed");
                let widest = r.bins.iter().map(Vec::len).max().unwrap_or(0);
                let tallest = r.units.iter().map(|u| u.tree_vars).max().unwrap_or(0);
                let slots = super::super::route2_counts::class_step_cap(r.class).unwrap_or(0);
                if r.units.len() > caps.units || r.bins.len() > caps.bins || widest > caps.trees {
                    fails.push(format!(
                        "RECT {}{}: {} units {} bins {} trees (caps {}/{}/{})",
                        r.class,
                        r.group,
                        r.units.len(),
                        r.bins.len(),
                        widest,
                        caps.units,
                        caps.bins,
                        caps.trees
                    ));
                }
                if tallest.div_ceil(2) > slots {
                    fails.push(format!(
                        "SLOTS {}{}: tree {} vars > {} slots",
                        r.class, r.group, tallest, slots
                    ));
                }
                if r.class == 'F' {
                    let over: Vec<(usize, usize)> = r
                        .bins
                        .iter()
                        .enumerate()
                        .filter(|(i, b)| *i >= STAIR.len() || b.len() > STAIR[*i])
                        .map(|(i, b)| (i, b.len()))
                        .collect();
                    if !over.is_empty() {
                        fails.push(format!("STAIR F{}: (bin, trees) {over:?}", r.group));
                    }
                }
            }
            if fails.is_empty() {
                ok_all += 1;
                println!("R2D4C {block} OK {}", schedule.classes);
            } else {
                println!("R2D4C {block} FAIL {} {fails:?}", schedule.classes);
            }
        }
        println!("R2D4C total {n}, within every check {ok_all}");
    }

    /// Lever A, K census: every K group's B1 slots (kind, presence, height) and its local and
    /// global bins' tree heights, over the fresh statements; which shapes occur, the last K group's
    /// apart.
    #[test]
    #[ignore = "route-2 lever A: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_lever_a_k_shapes_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut shapes: BTreeMap<(bool, String), usize> = BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let bins = crate::lfm::route2_counts::counted_bins(&frame, &format).expect("bins");
            let last_k = slot_plan::last_k(&schedule.classes);
            let slots = crate::lfm::route2_descriptor::slots_of(&schedule.classes).expect("slots");
            for (g, class) in schedule.classes.chars().enumerate() {
                if class != 'K' {
                    continue;
                }
                let r = group_slots(&schedule.classes, g).expect("range");
                let recs: Vec<String> = r
                    .clone()
                    .map(|s| {
                        let rec = &schedule.records[12 * s..12 * s + 12];
                        format!(
                            "{}:{}:{}",
                            crate::block_whir::slot_plan::RECORD_KINDS[slots[s].1 as usize],
                            rec[1],
                            rec[2]
                        )
                    })
                    .collect();
                let streams: Vec<String> = bins
                    .iter()
                    .filter(|x| x.group == g)
                    .map(|x| format!("{}{:?}", if x.local { "L" } else { "G" }, x.input_vars))
                    .collect();
                *shapes
                    .entry((Some(g) == last_k, format!("{recs:?} {streams:?}")))
                    .or_default() += 1;
            }
        }
        for ((last, shape), n) in &shapes {
            println!("R2KA last {last} x{n}: {shape}");
        }
    }

    /// Route-2 B5 census: each table's batched-rule degree (`ArgueShape::degree`) by its record
    /// kind over the fresh statements (`CENSUS_ELF`, `CENSUS_FILES`): one value a kind, and each
    /// class's reachable `degree_max`.
    #[test]
    #[ignore = "route-2 B5: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_b5_kind_degrees_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use stark::multilinear_table::ArgueShape;
        use std::collections::{BTreeMap, BTreeSet};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut by_kind: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        let mut by_class: BTreeMap<char, BTreeSet<usize>> = BTreeMap::new();
        let mut shifted: BTreeSet<String> = BTreeSet::new();
        let mut tables = 0usize;
        let mut files = 0usize;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            files += 1;
            let refs = frame.airs.air_refs();
            let classes = slot_plan::frame_classes(&frame);
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let mut most = 0usize;
                for &air in &frame.order[at..at + size] {
                    let (w, v) = frame.shapes[air];
                    let layout =
                        crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout");
                    let argue = ArgueShape::of(&layout.statement());
                    let d = argue.degree;
                    if argue.shifted {
                        shifted.insert(slot_plan::kind_of(refs[air].name()));
                    }
                    tables += 1;
                    most = most.max(d);
                    by_kind
                        .entry(slot_plan::kind_of(refs[air].name()))
                        .or_default()
                        .insert(d);
                }
                at += size;
                if let Some(c) = classes[g] {
                    by_class.entry(c).or_default().insert(most);
                }
            }
        }
        println!("R2B5 statements {files}, tables {tables}, shifted kinds {shifted:?}");
        assert!(shifted.is_empty(), "shifted kinds: {shifted:?}");
        println!("R2B5 degree by kind: {by_kind:?}");
        println!("R2B5 degree_max by class: {by_class:?}");
        let multi: Vec<_> = by_kind.iter().filter(|(_, d)| d.len() > 1).collect();
        assert!(
            multi.is_empty(),
            "kinds with more than one degree: {multi:?}"
        );
    }

    /// Route-2 typed-body census: each kind's lowest and tallest log height by class over the
    /// fresh statements (`CENSUS_ELF`, `CENSUS_FILES`): the prototype profile of phase C's
    /// capacity bodies (`route2_phase_c::kind_capacity`).
    #[test]
    #[ignore = "route-2 phase C: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_kind_heights_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut by: BTreeMap<(char, String), (usize, usize, usize)> = BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let refs = frame.airs.air_refs();
            let classes = slot_plan::frame_classes(&frame);
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                for &air in &frame.order[at..at + size] {
                    let kind = slot_plan::kind_of(refs[air].name());
                    let h = frame.shapes[air].1;
                    let e =
                        by.entry((classes[g].unwrap_or('?'), kind))
                            .or_insert((usize::MAX, 0, 0));
                    e.0 = e.0.min(h);
                    e.1 = e.1.max(h);
                    e.2 += 1;
                }
                at += size;
            }
        }
        // Against the prototype profile's capacities (`kind_capacity`): a table above its kind's
        // capacity is a route-2 refusal (completeness), counted here.
        let mut over = 0usize;
        for ((c, k), (lo, hi, n)) in &by {
            let cap = super::super::route2_phase_c::kind_capacity(k);
            let flag = match cap {
                Some(cap) if *hi > cap => {
                    over += 1;
                    "OVER CAPACITY"
                }
                Some(_) => "ok",
                None => {
                    over += 1;
                    "NO CAPACITY"
                }
            };
            println!("R2KH class {c} kind {k}: lo {lo} hi {hi} tables {n} capacity {cap:?} {flag}");
        }
        println!("R2KH kinds over their capacity: {over}");
    }

    /// Review R-ROUTE2-TYPED M1: what varies between a kind's AIR instances over the fresh
    /// statements (`CENSUS_ELF`, `CENSUS_FILES`): per kind, the distinct (constraint program,
    /// bus) fingerprints, the blocks of each, and for a variant of the same token length as the
    /// kind's first instance the differing tokens (the constants), else the length difference.
    #[test]
    #[ignore = "route-2 typed bodies: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_kind_instance_variants_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let tokens = |s: &str| -> Vec<String> {
            s.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect()
        };
        // kind -> [(program text, bus text, width, blocks)]
        let mut by: BTreeMap<String, Vec<(String, String, usize, Vec<String>)>> = BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let block = path.rsplit('/').next().unwrap_or(path).to_string();
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let refs = frame.airs.air_refs();
            for &air in &frame.order {
                let a = refs[air];
                let kind = slot_plan::kind_of(a.name());
                let prog = format!("{:?}", a.constraint_program());
                let bus: String = a
                    .bus_interactions()
                    .iter()
                    .map(|i| {
                        format!(
                            "[{} {:?} {:?} {}]",
                            i.bus_id, i.multiplicity, i.values, i.is_sender
                        )
                    })
                    .collect();
                let width = frame.shapes[air].0;
                let list = by.entry(kind).or_default();
                match list
                    .iter_mut()
                    .find(|(p, b, w, _)| *p == prog && *b == bus && *w == width)
                {
                    Some(v) => {
                        if v.3.last() != Some(&block) {
                            v.3.push(block.clone());
                        }
                    }
                    None => list.push((prog, bus, width, vec![block.clone()])),
                }
            }
        }
        for (kind, list) in &by {
            println!("R2KV kind {kind}: {} variants", list.len());
            if list.len() < 2 {
                continue;
            }
            let (p0, b0) = (tokens(&list[0].0), tokens(&list[0].1));
            for (i, (p, b, w, blocks)) in list.iter().enumerate().take(6) {
                let (pt, bt) = (tokens(p), tokens(b));
                let diff = |x: &[String], y: &[String]| -> String {
                    if x.len() != y.len() {
                        return format!("length {} vs {}", y.len(), x.len());
                    }
                    let d: Vec<String> = x
                        .iter()
                        .zip(y)
                        .enumerate()
                        .filter(|(_, (a, b))| a != b)
                        .take(6)
                        .map(|(j, (a, b))| format!("@{j} {b}->{a}"))
                        .collect();
                    format!(
                        "{} tokens differ: {}",
                        x.iter().zip(y).filter(|(a, b)| a != b).count(),
                        d.join(", ")
                    )
                };
                println!(
                    "R2KV   {kind} variant {i} width {w} blocks {} (first {}): program {} | bus {}",
                    blocks.len(),
                    blocks[0],
                    diff(&pt, &p0),
                    diff(&bt, &b0)
                );
            }
        }
    }

    /// Route-2 stacked-opening census: each group's stack variables (`n_stack`, the format's
    /// `stack_height` rule over its tables' shapes) and polynomial count by class over the fresh
    /// statements (`CENSUS_ELF`, `CENSUS_FILES`): what a chain at the entry's stack cap meets.
    #[test]
    #[ignore = "route-2 openings: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_stack_shapes_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        // (class, n_stack, polys) -> groups; per class, groups below the cap by position.
        let mut by: BTreeMap<(char, usize, usize), usize> = BTreeMap::new();
        let mut below: BTreeMap<char, BTreeMap<String, usize>> = BTreeMap::new();
        let mut cases: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        let mut cap_seen = 0usize;
        // Per block: the class string (the tuple's classes), the classes with each group's stack
        // variables, and with its polynomial count too.
        let mut few: BTreeMap<char, BTreeMap<String, usize>> = BTreeMap::new();
        let mut per_tuple: BTreeMap<String, usize> = BTreeMap::new();
        let mut tuples = std::collections::BTreeSet::new();
        let mut with_stack = std::collections::BTreeSet::new();
        let mut with_polys = std::collections::BTreeSet::new();
        let mut p_by_h: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        let mut zero_rows: BTreeMap<(char, String), (usize, std::collections::BTreeSet<String>)> =
            BTreeMap::new();
        let mut blocks = 0usize;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let cap = frame.config.format.stack;
            cap_seen = cap.get();
            blocks += 1;
            // D-ROUTE2-OPENINGS piece 1: every group inside its class's envelope, and the frame's
            // own chain at each group's (h, t) is the oracle's at the pinned format.
            let admitted = crate::lfm::route2_open::check_opening_shapes(&frame)
                .unwrap_or_else(|e| panic!("{path}: {e}"));
            for &(h, t) in &admitted {
                let own = crate::lfm::route2_open::chain_case(&frame.config, h, t);
                let pinned = crate::lfm::route2_open::chain_case(
                    &crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, h)]),
                    h,
                    t,
                );
                assert_eq!(own, pinned, "{path}: the frame's chain at ({h}, {t})");
                cases.insert((h, t));
            }

            let classes = slot_plan::frame_classes(&frame);
            let mut sig_stack = String::new();
            let mut sig_polys = String::new();
            let mut at = 0usize;
            let n_groups = frame.sizes.len();
            for (g, &size) in frame.sizes.iter().enumerate() {
                let shapes: Vec<(usize, usize)> = frame.order[at..at + size]
                    .iter()
                    .map(|&a| frame.shapes[a])
                    .collect();
                at += size;
                let layout = stark::multilinear_table::global_layout(&shapes, cap).expect("layout");
                let c = classes[g].unwrap_or('?');
                // Review R-ROUTE2-SHARES M1 (c) and the one-row finding: P groups by height (with
                // the blocks at 27), and groups / blocks with a one-row (height 0) member by class
                // and kind.
                if c == 'P' {
                    p_by_h
                        .entry(layout.n_stack())
                        .or_default()
                        .push(path.rsplit('/').next().unwrap_or(path).to_string());
                }
                for &a in &frame.order[at - size..at] {
                    if frame.shapes[a].1 == 0 {
                        let kind = slot_plan::kind_of(frame.airs.air_refs()[a].name());
                        let e = zero_rows
                            .entry((c, kind))
                            .or_insert((0, Default::default()));
                        e.0 += 1;
                        e.1.insert(path.to_string());
                    }
                }
                sig_stack.push_str(&format!("{c}{} ", layout.n_stack()));
                sig_polys.push_str(&format!("{c}{}x{} ", layout.n_stack(), layout.num_polys()));
                *by.entry((c, layout.n_stack(), layout.num_polys()))
                    .or_default() += 1;
                if layout.num_polys() < 4 {
                    let last_of_class = classes[g + 1..].iter().all(|&x| x != classes[g]);
                    *few.entry(c)
                        .or_default()
                        .entry(format!(
                            "{} x{}",
                            if last_of_class {
                                "last of class"
                            } else {
                                "inside"
                            },
                            layout.num_polys()
                        ))
                        .or_default() += 1;
                }
                if layout.n_stack() < cap.get() {
                    let last_of_class = classes[g + 1..].iter().all(|&x| x != classes[g]);
                    let place = if g + 1 == n_groups {
                        "last group"
                    } else if last_of_class {
                        "last of its class"
                    } else {
                        "inside its class"
                    };
                    *below
                        .entry(c)
                        .or_default()
                        .entry(format!("{place} @{}", layout.n_stack()))
                        .or_default() += 1;
                }
            }
            *per_tuple
                .entry(classes.iter().map(|c| c.unwrap_or('?')).collect::<String>())
                .or_default() += 1;
            tuples.insert(classes.iter().map(|c| c.unwrap_or('?')).collect::<String>());
            with_stack.insert(sig_stack);
            with_polys.insert(sig_polys);
        }
        println!(
            "R2ST blocks: tuples (class strings) {}, with each group's n_stack {}, with n_stack and polys {}",
            tuples.len(),
            with_stack.len(),
            with_polys.len()
        );
        println!(
            "R2ST tuples with two or more blocks: {} (blocks in them {})",
            per_tuple.values().filter(|&&n| n >= 2).count(),
            per_tuple.values().filter(|&&n| n >= 2).sum::<usize>()
        );
        println!("R2ST groups under four polynomials by class and place: {few:?}");
        println!("R2ST admitted opening cases (h, t), each the oracle's: {cases:?}");
        let prepared = crate::lfm::route2_open::chain_case(
            &crate::block_whir::BlockFormat::DEFAULT.chain_config(&[(1, 25)]),
            25,
            1,
        );
        println!("R2ST prepared stack chain (25, 1): {prepared:?}");
        println!("R2ST stack cap {cap_seen}");
        for ((c, n, p), k) in &by {
            println!("R2ST class {c} n_stack {n} polys {p}: {k} groups");
        }
        println!("R2ST below the cap by class and place: {below:?}");
        for (h, v) in &p_by_h {
            println!(
                "R2ST P groups at h {h}: {} ({})",
                v.len(),
                if *h == 27 { v.join(" ") } else { String::new() }
            );
        }
        for ((c, kind), (n, files)) in &zero_rows {
            println!(
                "R2ST one-row members: class {c} kind {kind}: {n} members in {} of {blocks} blocks",
                files.len()
            );
        }
        if zero_rows.is_empty() {
            println!("R2ST one-row members: none in {blocks} blocks");
        }
    }

    /// Route-2 prepared-stack census: each statement's prepared stacks (DECODE and the dense
    /// pages, `prepared_table_list` grouped by the admitted partition): the holding group's class
    /// and index, each table's position in its group, kind and prepared shape, and the stack's
    /// variables and polynomials; how many distinct signatures over the statements and over each
    /// tuple. What a tuple program's prepared openings meet.
    /// D-ROUTE2-OPENINGS piece 8 census: in how many groups the native member order (the
    /// layout's column order: canonical, height-descending) differs from B1's kind-major slot
    /// order (`member_slots` not increasing). Where it differs, the opening's column absorb (and
    /// phase C's factor absorb) cannot follow slot order.
    #[test]
    #[ignore = "route-2 member order census: needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_member_order_vs_slot_order() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (mut groups, mut permuted, mut statements, mut with) = (0usize, 0usize, 0usize, 0usize);
        let mut by_class: std::collections::BTreeMap<char, (usize, usize)> = Default::default();
        // Columns a group opens (C), by class, and each kind's width as seen.
        let mut cols: std::collections::BTreeMap<char, Vec<usize>> = Default::default();
        let mut width: std::collections::BTreeMap<String, usize> = Default::default();
        let mut per_block: Vec<(usize, usize)> = Vec::new();
        let mut pieces: std::collections::BTreeMap<char, usize> = Default::default();
        let mut slots_seen: Vec<usize> = Vec::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            statements += 1;
            let refs = frame.airs.air_refs();
            let mut at = 0usize;
            let mut fwp = (0usize, 0usize);
            for (g, &size) in frame.sizes.iter().enumerate() {
                let class = schedule.classes.chars().nth(g).unwrap_or('?');
                let c: usize = frame.order[at..at + size]
                    .iter()
                    .map(|&a| {
                        width.insert(slot_plan::kind_of(refs[a].name()), frame.shapes[a].0);
                        frame.shapes[a].0
                    })
                    .sum();
                at += size;
                cols.entry(class).or_default().push(c);
                if matches!(class, 'F' | 'W' | 'P') {
                    fwp.0 += 1;
                    fwp.1 += c;
                }
            }
            per_block.push(fwp);
            // Pieces a member (its columns cut at polynomial boundaries) and slots a statement.
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let class = schedule.classes.chars().nth(g).unwrap_or('?');
                let layout = &frame.stack_layouts[g];
                let mut ord = 0usize;
                for &a in &frame.order[at..at + size] {
                    let (w, n) = frame.shapes[a];
                    let k = crate::lfm::route2_open::member_pieces(layout, ord, w, n).len();
                    let e = pieces.entry(class).or_default();
                    *e = (*e).max(k);
                    ord += w;
                }
                at += size;
            }
            slots_seen.push(schedule.member_slots.iter().map(Vec::len).sum::<usize>());
            let mut any = false;
            for (g, slots) in schedule.member_slots.iter().enumerate() {
                let class = schedule.classes.chars().nth(g).unwrap_or('?');
                groups += 1;
                let e = by_class.entry(class).or_default();
                e.0 += 1;
                if slots.windows(2).any(|w| w[0] > w[1]) {
                    permuted += 1;
                    e.1 += 1;
                    any = true;
                }
            }
            with += usize::from(any);
        }
        println!(
            "MEMBERORDER {statements} statements ({with} with a permuted group), {groups} groups, \
             {permuted} whose member order is not slot order; by class (groups, permuted): {by_class:?}"
        );
        for (class, v) in &mut cols {
            v.sort_unstable();
            let cap: Option<usize> = slot_plan::class_list(*class)
                .iter()
                .map(|(k, n)| width.get(*k).map(|w| w * n))
                .sum();
            let mean = v.iter().sum::<usize>() as f64 / v.len() as f64;
            println!(
                "MEMBERCOLS {class}: {} groups, C min {} median {} mean {mean:.0} max {}, class-list capacity {cap:?}",
                v.len(),
                v[0],
                v[v.len() / 2],
                v[v.len() - 1]
            );
        }
        println!(
            "MEMBERPIECES most pieces a member by class {pieces:?}; present members a statement {:?}..{:?}",
            slots_seen.iter().min(),
            slots_seen.iter().max()
        );
        let fwp_groups: Vec<usize> = per_block.iter().map(|x| x.0).collect();
        let fwp_cols: Vec<usize> = per_block.iter().map(|x| x.1).collect();
        println!(
            "MEMBERCOLS per block F+W+P: groups {:?}..{:?}, columns {:?}..{:?}",
            fwp_groups.iter().min(),
            fwp_groups.iter().max(),
            fwp_cols.iter().min(),
            fwp_cols.iter().max()
        );
    }

    #[test]
    #[ignore = "route-2 prepared stacks: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_prepared_stacks_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::{BTreeMap, BTreeSet};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut admitted: BTreeSet<String> = BTreeSet::new();
        let mut offsets: BTreeSet<usize> = BTreeSet::new();
        let mut shapes_only: BTreeMap<String, usize> = BTreeMap::new();
        let mut positions: BTreeMap<String, usize> = BTreeMap::new();
        let mut sigs: BTreeMap<String, usize> = BTreeMap::new();
        let mut by_tuple: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let refs = frame.airs.air_refs();
            let classes = slot_plan::frame_classes(&frame);
            let tuple: String = classes.iter().map(|c| c.unwrap_or('?')).collect();
            let mut groups: Vec<Vec<u32>> = Vec::new();
            let mut at = 0usize;
            for &size in &frame.sizes {
                groups.push(
                    frame.order[at..at + size]
                        .iter()
                        .map(|&a| a as u32)
                        .collect(),
                );
                at += size;
            }
            let list =
                crate::block_whir::prepared_table_list(&frame.airs, &frame.page_configs, &format)
                    .expect("prepared tables");
            let stacks = crate::block_whir::group_prepared(list, &groups).expect("stacks");
            let decode_vars = frame.decoded.num_vars();
            let mut sig = String::new();
            let mut shape_sig = String::new();
            for stack in &stacks {
                let start: usize = frame.sizes[..stack.group].iter().sum();
                let shapes: Vec<(usize, usize)> = stack
                    .tables
                    .iter()
                    .map(|(_, _, t)| t.shape(decode_vars))
                    .collect();
                let layout =
                    stark::multilinear_table::global_layout(&shapes, frame.config.format.stack)
                        .expect("layout");
                sig.push_str(&format!(
                    "[g{} {} n_stack {} polys {}:",
                    stack.group,
                    classes[stack.group].unwrap_or('?'),
                    layout.n_stack(),
                    layout.num_polys()
                ));
                shape_sig.push_str(&format!(
                    "[{} n_stack {} polys {}: {} tables, shapes {:?}]",
                    classes[stack.group].unwrap_or('?'),
                    layout.n_stack(),
                    layout.num_polys(),
                    stack.tables.len(),
                    shapes.iter().collect::<BTreeSet<_>>()
                ));
                let poss: Vec<usize> = stack.tables.iter().map(|(p, _, _)| p - start).collect();
                let contiguous = poss.windows(2).skip(1).all(|w| w[1] == w[0] + 1);
                *positions
                    .entry(format!(
                        "first page at {} of {} in the group, pages contiguous {contiguous}",
                        poss.get(1).copied().unwrap_or(0),
                        frame.sizes[stack.group]
                    ))
                    .or_default() += 1;
                for ((pos, air, _), (w, v)) in stack.tables.iter().zip(&shapes) {
                    sig.push_str(&format!(
                        " {}@{} {w}x2^{v}",
                        slot_plan::kind_of(refs[*air].name()),
                        pos - start
                    ));
                }
                sig.push(']');
            }
            let rows: Vec<(usize, char, Vec<(usize, String, (usize, usize))>)> = stacks
                .iter()
                .map(|stack| {
                    let start: usize = frame.sizes[..stack.group].iter().sum();
                    (
                        stack.group,
                        classes[stack.group].unwrap_or('?'),
                        stack
                            .tables
                            .iter()
                            .map(|(p, a, t)| {
                                (
                                    p - start,
                                    slot_plan::kind_of(refs[*a].name()),
                                    t.shape(decode_vars),
                                )
                            })
                            .collect(),
                    )
                })
                .collect();
            let stack_shapes: Vec<(usize, usize)> =
                rows.iter().flat_map(|r| r.2.iter().map(|t| t.2)).collect();
            let layout =
                stark::multilinear_table::global_layout(&stack_shapes, frame.config.format.stack)
                    .expect("layout");
            let (shape, first) = crate::lfm::route2_open::check_prepared_stacks(
                &rows,
                frame.sizes.len(),
                layout.n_stack(),
                layout.num_polys(),
            )
            .expect("admitted prepared stack");
            admitted.insert(format!("{shape:?}"));
            offsets.insert(first);
            *shapes_only.entry(shape_sig).or_default() += 1;
            *sigs.entry(sig.clone()).or_default() += 1;
            by_tuple.entry(tuple).or_default().insert(sig);
        }
        for (sig, n) in &shapes_only {
            println!("R2PS SHAPE {n} blocks: {sig}");
        }
        println!("R2PS admitted prepared shapes {admitted:?}; first-page offsets {offsets:?}");
        assert_eq!(admitted.len(), 1, "one prepared shape an ELF");
        let firsts: BTreeSet<&String> = positions.keys().collect();
        println!("R2PS positions: {} variants: {firsts:?}", firsts.len());
        let varying = by_tuple.values().filter(|s| s.len() > 1).count();
        println!(
            "R2PS signatures {}, tuples {}, tuples with more than one signature {varying}",
            sigs.len(),
            by_tuple.len()
        );
    }

    /// D-ROUTE2-OPENINGS piece 1: descriptor v3 (v2 plus the opening record) on the fresh
    /// statements (`CENSUS_ELF`, `CENSUS_FILES`). One level-1 program a tuple (it reads only the
    /// class string) publishes each statement's own host digest; two same-tuple statements publish
    /// different digests (the verifier, comparing with the digest it rebuilds from the admitted
    /// statement, refuses the other's proof); a statement's arena with another same-tuple
    /// statement's opening record spliced in publishes another digest.
    /// ★ D-ROUTE2-OPENINGS piece 8b on the 51 v0.3.1 statements: every statement's member record
    /// (each slot's ordinal and pieces from its group's layout) is within the entry's piece budget;
    /// a present slot's pieces cover exactly its kind's width and an absent slot's record is zero;
    /// ONE level-1 program a tuple publishes each statement's own descriptor v4 digest; same-tuple
    /// statements publish different digests, and one statement's arena with another's member record
    /// spliced in publishes another digest (where the records differ). Prints the record's words.
    #[test]
    #[ignore = "route-2 openings: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_v4_member_records_of_fresh_statements() {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::compiler::compile;
        use crate::lfm::edsl::WrapHash;
        use crate::lfm::executor::execute;
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::route2_open::{MEMBER_RECORD_WORDS, member_record};
        use crate::lfm::word::base_word;
        use crate::tables::types::FE;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut by_tuple: BTreeMap<String, Vec<(String, [u8; 32], Vec<u64>, usize)>> =
            BTreeMap::new();
        let (mut words_min, mut words_max) = (usize::MAX, 0usize);
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let routes = stream_routes(&frame, &schedule).expect("within the caps");
            let openings = crate::lfm::route2_open::check_opening_shapes(&frame).expect("envelope");
            let members = member_record(&frame, &schedule).expect("within the member piece budget");
            // Every present slot's pieces cover its kind's width; absent slots are zero.
            let b1 = crate::lfm::route2_descriptor::descriptor_of(&schedule).expect("b1");
            assert_eq!(
                b1.words.len() / 6 * MEMBER_RECORD_WORDS,
                members.len(),
                "a record a slot"
            );
            let refs = frame.airs.air_refs();
            let mut width_of: BTreeMap<String, usize> = BTreeMap::new();
            for (a, r) in refs.iter().enumerate() {
                width_of.insert(slot_plan::kind_of(r.name()), frame.shapes[a].0);
            }
            for (k, rec) in members.chunks(MEMBER_RECORD_WORDS).enumerate() {
                let present = b1.words[6 * k + 1] == 1;
                let covered: u64 = rec[1..].chunks(3).map(|p| p[2]).sum();
                if present {
                    let kind = slot_plan::RECORD_KINDS[b1.words[6 * k] as usize];
                    assert_eq!(covered as usize, width_of[kind], "slot {k}: its width");
                } else {
                    assert!(rec.iter().all(|&x| x == 0), "slot {k}: absent, zero");
                }
            }
            words_min = words_min.min(members.len());
            words_max = words_max.max(members.len());
            let id = statement_identity(&[bytes.clone()]);
            let (_, digest, arena) =
                descriptor_v4_with(&id, 0, &schedule, &routes, route_caps, &openings, &members)
                    .expect("v4");
            let block = std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            by_tuple.entry(schedule.classes.clone()).or_default().push((
                block,
                digest,
                arena,
                members.len(),
            ));
        }
        let publish = |program: &crate::lfm::compiler::LfmProgram, words: &[u64]| {
            let arena: Vec<_> = words.iter().map(|&w| base_word(FE::from(w))).collect();
            let exec = execute(program, &[arena]).map_err(|e| format!("{e:?}"))?;
            let mut out = [0u8; 32];
            for (k, (_, word)) in exec.public_words.iter().enumerate() {
                for (l, lane) in word.iter().enumerate() {
                    let v = u32::try_from(lane.canonical()).expect("a lane");
                    out[16 * k + 4 * l..16 * k + 4 * l + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            Ok::<_, String>(out)
        };
        let (mut programs, mut statements, mut pairs, mut spliced_differ) = (0, 0, 0, 0);
        for (classes, blocks) in &by_tuple {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(blocks[0].2.len() as u32);
            let cells =
                emit_descriptor_v4_with(&mut b, a, 0, classes, 0, route_caps).expect("v4 cells");
            assert_eq!(
                cells.v3.v2.end as usize,
                blocks[0].2.len(),
                "{classes}: the arena's end"
            );
            let program = compile(b.finish());
            programs += 1;
            for (block, digest, arena, _) in blocks {
                assert_eq!(
                    &publish(&program, arena).expect("executes"),
                    digest,
                    "{block}"
                );
                statements += 1;
            }
            for i in 0..blocks.len() {
                for j in i + 1..blocks.len() {
                    pairs += 1;
                    assert_ne!(
                        blocks[i].1, blocks[j].1,
                        "{classes}: two statements, one digest"
                    );
                    let n = blocks[i].3;
                    let mut spliced = blocks[i].2.clone();
                    let len = spliced.len();
                    spliced[len - n..].copy_from_slice(&blocks[j].2[len - n..]);
                    if spliced != blocks[i].2 {
                        spliced_differ += 1;
                        let got = publish(&program, &spliced).expect("executes");
                        assert_ne!(got, blocks[i].1, "{classes}: another statement's members");
                    }
                }
            }
        }
        println!(
            "R2V4 programs (tuples) {programs}, statements {statements} each publishing its own digest, \
             same-tuple pairs {pairs} (digests differ), pairs whose member records differ \
             {spliced_differ} (spliced record refused); member record {words_min}..{words_max} words"
        );
    }

    /// ★ Item 3 (a), review R-ROUTE2-CHAIN H1, on the 51 v0.3.1 statements: ONE level-1
    /// instruction stream a tuple: descriptor v4's cells from arena 0 ([`emit_descriptor_v4_cells`],
    /// the leaf front's), its digest asserted equal to arena 1's lanes (the digest as an INPUT of
    /// the run: the per-block leaf binds a constant at [`bind_descriptor_v4`], the tuple program
    /// the published digest), then every variable group's chain setup
    /// ([`super::super::route2_open::emit_chain_setup`], the bounded chain's) driven by THAT
    /// group's descriptor one-hots (`t` padded by `chain_t_onehot`, as `emit_bounded_run` does).
    /// Every statement of a tuple runs on the one program and publishes its own `[h = v]`,
    /// round 0's `[t = v]` and `[t > p]`; so does a synthetic statement of the tuple at another
    /// in-envelope `(h, t)` (its own digest; only its opening record differs). Mutants: the honest
    /// program REFUSES a statement's arena with another `(h, t)` in its opening record under the
    /// true digest; the SHADOW program (the setup's one-hots from a second, unhashed copy of
    /// `(h, t)` in arena 2) EXECUTES on the true descriptor and digest with the shadow `(h, t)` and
    /// publishes the shadow's selectors (a successful wrong execution: the binding is
    /// load-bearing).
    #[test]
    #[ignore = "route-2 openings: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_h1_chain_selectors_from_the_descriptor_of_fresh_statements() {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::compiler::{LfmProgram, compile};
        use crate::lfm::edsl::WrapHash;
        use crate::lfm::executor::execute;
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::route2_open::{
            chain_case, chain_t_onehot, emit_chain_setup, emit_value_onehot, member_record,
            opening_groups,
        };
        use crate::lfm::word::{base_word, word_as_base};
        use crate::tables::types::FE;
        use std::collections::BTreeMap;
        struct St {
            block: String,
            id: [u8; 32],
            schedule: slot_plan::SlotSchedule,
            routes: Vec<StreamRoute>,
            members: Vec<u64>,
            openings: Vec<(usize, usize)>,
            arena: Vec<u64>,
            digest: [u8; 32],
        }
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut by_tuple: BTreeMap<String, Vec<St>> = BTreeMap::new();
        let mut config = None;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let routes = stream_routes(&frame, &schedule).expect("within the caps");
            let openings = crate::lfm::route2_open::check_opening_shapes(&frame).expect("envelope");
            let members = member_record(&frame, &schedule).expect("within the member piece budget");
            let id = statement_identity(&[bytes.clone()]);
            let (_, digest, arena) =
                descriptor_v4_with(&id, 0, &schedule, &routes, route_caps, &openings, &members)
                    .expect("v4");
            config.get_or_insert(frame.config);
            let block = std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            by_tuple
                .entry(schedule.classes.clone())
                .or_default()
                .push(St {
                    block,
                    id,
                    schedule,
                    routes,
                    members,
                    openings,
                    arena,
                    digest,
                });
        }
        let config = config.expect("a statement");
        let grind = crate::lfm::whir_chain::ChainShape::for_hash(&config, 27, WrapHash::Blake3)
            .grind
            .2;
        // One program a tuple; `shadow`: the setup reads a second (h, t) copy from arena 2.
        let program = |classes: &str, words: usize, shadow: bool| -> LfmProgram {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(words as u32);
            let d = b.declare_arena(8);
            let groups = opening_groups(classes);
            let sa = b.declare_arena(2 * groups.len() as u32);
            let cells =
                emit_descriptor_v4_cells(&mut b, a, 0, classes, 0, route_caps).expect("v4 cells");
            assert_eq!(
                cells.v3.v2.end as usize, words,
                "{classes}: the arena's end"
            );
            let lanes: Vec<[Felt; 4]> = (0..cells.v3.v2.digest.len())
                .map(|w| core::array::from_fn(|l| b.hint_felt(d, (4 * w + l) as u32)))
                .collect();
            super::super::edsl::assert_digest_eq_lanes(&mut b, cells.v3.v2.digest, &lanes);
            assert_eq!(cells.v3.openings.len(), groups.len(), "a cell set a group");
            for (k, (o, (g, _, hs, ts))) in cells.v3.openings.iter().zip(&groups).enumerate() {
                assert_eq!(o.group, *g, "group order");
                let hs: Vec<usize> = hs.clone().collect();
                let (h_oh, t_oh) = if shadow {
                    let h = b.hint_felt(sa, 2 * k as u32);
                    let t = b.hint_felt(sa, 2 * k as u32 + 1);
                    let ts: Vec<usize> = ts.clone().collect();
                    (
                        emit_value_onehot(&mut b, h, &hs),
                        emit_value_onehot(&mut b, t, &ts),
                    )
                } else {
                    (o.h_onehot.clone(), o.t_onehot.clone())
                };
                let t_oh = chain_t_onehot(&mut b, &t_oh);
                let cases: Vec<_> = hs.iter().map(|&h| (h, chain_case(&config, h, 1))).collect();
                let setup = emit_chain_setup(&mut b, &h_oh, &t_oh, &cases, grind);
                for (_, c) in &h_oh {
                    b.public(c.as_cell());
                }
                for c in setup.leaf.oh.iter().chain(&setup.leaf.live) {
                    b.public(c.as_cell());
                }
            }
            compile(b.finish())
        };
        let lanes_of = |digest: &[u8; 32]| -> Vec<_> {
            crate::lfm::route2_catalog::digest_lanes(digest)
                .iter()
                .flatten()
                .map(|&l| base_word(FE::from(u64::from(l))))
                .collect()
        };
        let run = |p: &LfmProgram,
                   arena: &[u64],
                   digest: &[u8; 32],
                   shadow: &[(usize, usize)]|
         -> Result<Vec<u64>, String> {
            let a = arena.iter().map(|&w| base_word(FE::from(w))).collect();
            let s = shadow
                .iter()
                .flat_map(|&(h, t)| [h, t])
                .map(|v| base_word(FE::from(v as u64)))
                .collect();
            execute(p, &[a, lanes_of(digest), s])
                .map(|e| {
                    e.public_words
                        .iter()
                        .map(|(_, w)| word_as_base(w).expect("base").canonical())
                        .collect()
                })
                .map_err(|e| format!("{e:?}"))
        };
        // What the setup publishes at the record `rec` (each variable group's (h, t)).
        let want = |classes: &str, rec: &[(usize, usize)]| -> Vec<u64> {
            opening_groups(classes)
                .iter()
                .zip(rec)
                .flat_map(|((_, _, hs, _), &(h, t))| {
                    hs.clone()
                        .map(move |v| u64::from(v == h))
                        .chain((1..=4).map(move |v| u64::from(v == t)))
                        .chain((0..4).map(move |p| u64::from(t > p)))
                })
                .collect()
        };
        // Another in-envelope (h, t) for a group's envelope.
        let other = |hs: &std::ops::RangeInclusive<usize>,
                     ts: &std::ops::RangeInclusive<usize>,
                     (h, t): (usize, usize)| {
            let h2 = hs.clone().find(|&x| x != h).unwrap_or(h);
            let t2 = ts.clone().find(|&x| x != t).unwrap_or(t);
            (h2, t2)
        };
        let (
            mut programs,
            mut statements,
            mut real_pairs,
            mut synthetic,
            mut refused,
            mut shadowed,
        ) = (0, 0, 0, 0, 0, 0);
        for (classes, sts) in &by_tuple {
            let words = sts[0].arena.len();
            let honest = program(classes, words, false);
            let shadow = program(classes, words, true);
            programs += 1;
            let groups = opening_groups(classes);
            let rec_of = |st: &St| -> Vec<(usize, usize)> {
                groups.iter().map(|(g, ..)| st.openings[*g]).collect()
            };
            for st in sts {
                assert_eq!(
                    st.arena.len(),
                    words,
                    "{}: one arena length a tuple",
                    st.block
                );
                let rec = rec_of(st);
                assert_eq!(
                    run(&honest, &st.arena, &st.digest, &rec).expect("executes"),
                    want(classes, &rec),
                    "{}",
                    st.block
                );
                statements += 1;
            }
            for i in 0..sts.len() {
                for j in i + 1..sts.len() {
                    if rec_of(&sts[i]) != rec_of(&sts[j]) {
                        real_pairs += 1;
                    }
                }
            }
            // A synthetic statement of the tuple: the first one's, every variable group moved to
            // another in-envelope (h, t) (its own digest).
            let a = &sts[0];
            let rec = rec_of(a);
            let moved: Vec<(usize, usize)> = groups
                .iter()
                .zip(&rec)
                .map(|((_, _, hs, ts), &ht)| other(hs, ts, ht))
                .collect();
            if moved == rec {
                continue;
            }
            let mut openings = a.openings.clone();
            for ((g, ..), &ht) in groups.iter().zip(&moved) {
                openings[*g] = ht;
            }
            let (_, digest_b, arena_b) = descriptor_v4_with(
                &a.id,
                0,
                &a.schedule,
                &a.routes,
                route_caps,
                &openings,
                &a.members,
            )
            .expect("v4 at the moved openings");
            assert_ne!(
                digest_b, a.digest,
                "{classes}: another (h, t), another digest"
            );
            assert_eq!(
                run(&honest, &arena_b, &digest_b, &moved).expect("the synthetic executes"),
                want(classes, &moved),
                "{classes}: the synthetic statement's selectors"
            );
            synthetic += 1;
            // Mutant 1: the true digest over another opening record is refused.
            assert!(
                run(&honest, &arena_b, &a.digest, &moved).is_err(),
                "{classes}: another record under the true digest"
            );
            refused += 1;
            // Mutant 2 (shadow): the setup's (h, t) from an unhashed copy executes on the true
            // descriptor with the moved (h, t) and publishes the moved selectors.
            let got = run(&shadow, &a.arena, &a.digest, &moved).expect("the shadow executes");
            assert_eq!(
                got,
                want(classes, &moved),
                "{classes}: the shadow's selectors"
            );
            assert_ne!(got, want(classes, &rec), "{classes}: a wrong execution");
            assert_eq!(
                run(&shadow, &a.arena, &a.digest, &rec).expect("the shadow at the truth"),
                want(classes, &rec),
                "{classes}: the shadow program at the true (h, t)"
            );
            shadowed += 1;
        }
        assert!(synthetic > 0, "a tuple with a movable opening");
        println!(
            "R2H1 programs (tuples) {programs}, statements {statements} on their tuple's one program \
             (selectors = own (h, t)); same-tuple pairs at different (h, t) {real_pairs}; synthetic \
             statements at moved (h, t) {synthetic} (own digest, own selectors); refused (moved \
             record, true digest) {refused}; shadow wrong executions {shadowed}"
        );
    }

    /// ★ Review R-ROUTE2-DESC-LEAF H1, on the 51 v0.3.1 statements: ONE instruction stream a
    /// tuple runs, for every variable group, the commit-OOD entry
    /// ([`super::super::route2_open::emit_commit_ood_entry`]: the descriptor's h / t cells
    /// absorbed, z0 refused in the domain by h's one-hot), round 0's answer share and the bounded
    /// run's CLOSING at the descriptor's (h, t): the data row from the chain's fixed slots
    /// (`emit_data_row`), the AtTable at data shape (rows past t zeroed, reads shifted by the h
    /// cell, h − n range-checked), every B1 slot's member claim and weight from the descriptor's
    /// cells (presence, unary height, member record) and eq(z, data) (`emit_eq_row`). Each
    /// statement's publics equal a per-statement REFERENCE program built the per-block way at its
    /// (h, t) as constants (the native prefix and point of h coordinates, a right-aligned row,
    /// rows q < t, eq over h coordinates). Mutants: the SHADOW closing (setup, row and shift from a
    /// second copy of h) and the SHADOW entry (a second copy of (h, t) absorbed) each execute
    /// wrong on the true descriptor; a live piece moved to the polynomial t (a dead row) and a
    /// member's height moved past h (no bind) are refused; the unranged shift's twin; the tail's
    /// dead challenges kept and the rows past t kept execute unchanged (nothing past h or t enters
    /// a weight); the optional round's alphas ungated execute wrong where h has no optional round.
    #[test]
    #[ignore = "route-2 openings: box CPU only (5.1 GB RSS); needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_h1_closing_and_entry_from_the_descriptor_of_fresh_statements() {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::compiler::{LfmProgram, compile};
        use crate::lfm::edsl::{WrapDigest, WrapHash};
        use crate::lfm::executor::execute;
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::route2_descriptor::{RECORD_WORDS, SLOT_ARENA_WORDS, slots_of};
        use crate::lfm::route2_open::{
            DataRowMutation, DataSlots, LeafMutation, MEMBER_RECORD_WORDS, MemberOpenCells,
            ShareMutation, Site, chain_case, chain_t_onehot, emit_answer_share, emit_at_table,
            emit_at_table_at_data, emit_chain_setup, emit_commit_ood_entry, emit_data_row,
            emit_eq_row, emit_member_claim, emit_member_columns, emit_member_weight,
            emit_pieces_within_t, emit_round0_setup, emit_stream_table, emit_value_onehot,
            member_record, opening_groups,
        };
        use crate::lfm::word::{LfmWord, base_word, ext_word};
        use crate::tables::types::{FE, FEE};
        use std::collections::BTreeMap;
        struct St {
            block: String,
            openings: Vec<(usize, usize)>,
            arena: Vec<u64>,
            digest: [u8; 32],
            members: usize,
        }
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum Mode {
            Data,
            Reference,
            ShadowClosing,
            ShadowEntry,
            NoBind,
            Unranged,
            Row(DataRowMutation),
        }
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut by_tuple: BTreeMap<String, Vec<St>> = BTreeMap::new();
        let mut width_of: BTreeMap<String, usize> = BTreeMap::new();
        let mut config = None;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            for (a, r) in frame.airs.air_refs().iter().enumerate() {
                width_of.insert(slot_plan::kind_of(r.name()), frame.shapes[a].0);
            }
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let routes = stream_routes(&frame, &schedule).expect("within the caps");
            let openings = crate::lfm::route2_open::check_opening_shapes(&frame).expect("envelope");
            let members = member_record(&frame, &schedule).expect("within the member piece budget");
            let id = statement_identity(&[bytes.clone()]);
            let (_, digest, arena) =
                descriptor_v4_with(&id, 0, &schedule, &routes, route_caps, &openings, &members)
                    .expect("v4");
            config.get_or_insert(frame.config);
            let block = std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            by_tuple
                .entry(schedule.classes.clone())
                .or_default()
                .push(St {
                    block,
                    openings,
                    arena,
                    digest,
                    members: members.len(),
                });
        }
        let config = config.expect("a statement");
        let grind = crate::lfm::whir_chain::ChainShape::for_hash(&config, 27, WrapHash::Blake3)
            .grind
            .2;
        const CAP: usize = 27;
        // Each slot's width (its kind's; 1 for a kind no statement carries: always absent).
        let widths_of = |classes: &str| -> Vec<usize> {
            slots_of(classes)
                .expect("slots")
                .iter()
                .map(|&(_, kind)| {
                    let name = slot_plan::RECORD_KINDS[kind as usize];
                    width_of.get(name).copied().unwrap_or(1)
                })
                .collect()
        };
        // A group's stream bound: the sum of its slots' widths.
        let stream_len = |classes: &str, g: usize| -> usize {
            let w = widths_of(classes);
            group_slots(classes, g).expect("slots").map(|s| w[s]).sum()
        };
        // Per group of `opening_groups`: root (2 words), 27 slot challenges, r (27), gamma, four
        // answers, the stream.
        let group_words = |classes: &str, g: usize| 2 + 27 + CAP + 1 + 4 + stream_len(classes, g);
        let fee = |seed: u64| {
            let f =
                |k: u64| FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k) >> 3);
            FEE::new([f(1), f(2), f(3)])
        };
        let inputs = |classes: &str, rec: &[(usize, usize)]| -> Vec<LfmWord> {
            let mut words = Vec::new();
            for (k, (g, ..)) in opening_groups(classes).iter().enumerate() {
                let seed = 1000 * (k as u64 + 1);
                for w in 0..2u64 {
                    words.push(core::array::from_fn(|l| {
                        FE::from(0x0102_0304 + 0x1111 * (seed + w) + l as u64)
                    }));
                }
                for i in 0..(27 + CAP + 1) as u64 {
                    words.push(ext_word(&fee(seed + 10 + i)));
                }
                for p in 0..4 {
                    let a = if p < rec[k].1 {
                        fee(seed + 900 + p as u64)
                    } else {
                        FEE::zero()
                    };
                    words.push(ext_word(&a));
                }
                for i in 0..stream_len(classes, *g) as u64 {
                    words.push(ext_word(&fee(seed + 2000 + i)));
                }
            }
            words
        };
        let program = |classes: &str,
                       words: usize,
                       mode: Mode,
                       rec: &[(usize, usize)]|
         -> LfmProgram {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(words as u32);
            let d = b.declare_arena(8);
            let groups = opening_groups(classes);
            let total: usize = groups.iter().map(|(g, ..)| group_words(classes, *g)).sum();
            let ia = b.declare_arena(total as u32);
            let sa = b.declare_arena(2 * groups.len() as u32);
            let cells =
                emit_descriptor_v4_cells(&mut b, a, 0, classes, 0, route_caps).expect("v4 cells");
            if !matches!(mode, Mode::NoBind | Mode::Unranged) {
                let lanes: Vec<[Felt; 4]> = (0..cells.v3.v2.digest.len())
                    .map(|w| core::array::from_fn(|l| b.hint_felt(d, (4 * w + l) as u32)))
                    .collect();
                super::super::edsl::assert_digest_eq_lanes(&mut b, cells.v3.v2.digest, &lanes);
            }
            let widths = widths_of(classes);
            let share_mut = if mode == Mode::Unranged {
                ShareMutation::ShiftUnranged
            } else {
                ShareMutation::Honest
            };
            let row_mut = match mode {
                Mode::Row(m) => m,
                _ => DataRowMutation::Honest,
            };
            let zero = b.ext_const(&FEE::zero());
            let mut at = 0u32;
            for (k, (o, (g, _, hs, _))) in cells.v3.openings.iter().zip(&groups).enumerate() {
                assert_eq!(o.group, *g, "group order");
                let hs: Vec<usize> = hs.clone().collect();
                let cases: Vec<_> = hs.iter().map(|&h| (h, chain_case(&config, h, 1))).collect();
                let mut next_word = |b: &mut LfmBuilder| {
                    let c = b.hint_word(ia, at);
                    at += 1;
                    c
                };
                let root = WrapDigest::from_pair(next_word(&mut b), next_word(&mut b));
                let slots: Vec<Ext> = (0..27).map(|_| next_word(&mut b).as_ext()).collect();
                let r: Vec<Ext> = (0..CAP).map(|_| next_word(&mut b).as_ext()).collect();
                let gamma = next_word(&mut b).as_ext();
                let answers: Vec<Ext> = (0..4).map(|_| next_word(&mut b).as_ext()).collect();
                let n_stream = stream_len(classes, *g);
                let values: Vec<Ext> = (0..n_stream).map(|_| next_word(&mut b).as_ext()).collect();
                let doubled: Vec<Ext> = values.iter().chain(&values).copied().collect();
                let ord_bits = (usize::BITS - n_stream.leading_zeros()) as usize;
                let (point, next, g2, share, eq, table, live, row_eq);
                if mode == Mode::Reference {
                    let (h, t) = rec[k];
                    let layout = multilinear::stacking::StackedLayout::build(&vec![h; t], h)
                        .expect("layout");
                    let prefix = stark::multilinear_block::commit_ood_prefix(*g, &layout, &config);
                    let (pt, mut tr) = crate::lfm::whir_block::emit_commit_ood_transcript(
                        &mut b,
                        &prefix,
                        root.cells(),
                        h,
                        h + config.log_blowup,
                    );
                    next = tr.sample_ext(&mut b);
                    g2 = tr.sample_ext(&mut b);
                    let mut scale = g2;
                    let mut acc = zero;
                    for &x in &answers[..t] {
                        acc = b.emul_add(scale, x, acc);
                        scale = b.emul(scale, g2);
                    }
                    share = acc;
                    let case = chain_case(&config, h, 1);
                    let (_, v) = case.final_at.expect("a final round");
                    let has_opt = case.site_round(Site::Optional).is_some();
                    let mut data: Vec<Ext> = slots[..10].to_vec();
                    if has_opt {
                        data.extend_from_slice(&slots[10..14]);
                    }
                    data.extend_from_slice(&slots[14..18]);
                    data.extend_from_slice(&slots[18..18 + v]);
                    assert_eq!(data.len(), h, "the native data point");
                    let mut row = vec![zero; CAP - h];
                    row.extend_from_slice(&data);
                    let rows: Vec<Vec<Ext>> = (0..4)
                        .map(|q| if q < t { row.clone() } else { vec![zero; CAP] })
                        .collect();
                    table = emit_at_table(&mut b, &rows, CAP, 0, CAP);
                    let tc = b.felt_const(FE::from(t as u64));
                    let t_oh = emit_value_onehot(&mut b, tc, &[1, 2, 3, 4]);
                    live = emit_round0_setup(&mut b, &t_oh, LeafMutation::Honest).live;
                    eq = crate::lfm::whir_poly::emit_eq_eval(&mut b, &pt, &data);
                    point = pt;
                    row_eq = None;
                } else {
                    let shadow_h = |b: &mut LfmBuilder| b.hint_felt(sa, 2 * k as u32);
                    let (h_e, t_e, h_oh_e) = if mode == Mode::ShadowEntry {
                        let h = shadow_h(&mut b);
                        let t = b.hint_felt(sa, 2 * k as u32 + 1);
                        let oh = emit_value_onehot(&mut b, h, &hs);
                        (h, t, oh)
                    } else {
                        (o.h, o.t, o.h_onehot.clone())
                    };
                    let (h_c, h_oh_c) = if mode == Mode::ShadowClosing {
                        let h = shadow_h(&mut b);
                        let oh = emit_value_onehot(&mut b, h, &hs);
                        (h, oh)
                    } else {
                        (o.h, o.h_onehot.clone())
                    };
                    let t_oh = chain_t_onehot(&mut b, &o.t_onehot);
                    let setup = emit_chain_setup(&mut b, &h_oh_c, &t_oh, &cases, grind);
                    let (pt, mut tr) = emit_commit_ood_entry(
                        &mut b,
                        crate::lfm::route2_open::CommitLabel::Const(*g as u64),
                        h_e,
                        &h_oh_e,
                        t_e,
                        config.log_blowup,
                        config.fold_word(),
                        root,
                    );
                    next = tr.sample_ext(&mut b);
                    (g2, share) = emit_answer_share(&mut b, &mut tr, &answers, &setup.leaf);
                    let ds = DataSlots {
                        data0: &slots[..6],
                        first: &slots[6..10],
                        optional: &slots[10..14],
                        final_alphas: &slots[14..18],
                        tail: &slots[18..27],
                    };
                    let row = emit_data_row(&mut b, &ds, &setup, &h_oh_c, &cases, row_mut);
                    table =
                        emit_at_table_at_data(&mut b, &row, &setup.leaf.live, 0, CAP, h_c, row_mut);
                    live = setup.leaf.live.clone();
                    eq = emit_eq_row(&mut b, &pt, &row, row_mut);
                    point = pt;
                    row_eq = Some(());
                }
                let _ = row_eq;
                let stream = emit_stream_table(&mut b, &doubled);
                let mut weights = vec![zero; 4];
                let mut claims = vec![zero; 4];
                for s in group_slots(classes, *g).expect("slots") {
                    let sc = &cells.v3.v2.slots[s];
                    let mr = &cells.members[s];
                    let member = MemberOpenCells {
                        present: sc.presence,
                        ord0: mr.ord0,
                        pieces: mr.pieces.clone(),
                    };
                    let columns = emit_member_columns(
                        &mut b,
                        &stream,
                        member.present,
                        member.ord0,
                        widths[s],
                    );
                    let claim = emit_member_claim(
                        &mut b,
                        4,
                        (0, CAP),
                        gamma,
                        &columns,
                        &sc.unary,
                        &member,
                        ord_bits,
                        share_mut,
                    );
                    emit_pieces_within_t(&mut b, &claim, &member, &live);
                    let w = emit_member_weight(
                        &mut b, &table, gamma, &claim, &r, &sc.unary, &member, ord_bits, share_mut,
                    );
                    for q in 0..4 {
                        weights[q] = b.eadd(weights[q], w[q]);
                        claims[q] = b.eadd(claims[q], claim.claims[q]);
                    }
                }
                for x in [point[0], next, g2, share, eq]
                    .iter()
                    .chain(&weights)
                    .chain(&claims)
                {
                    b.public(x.as_cell());
                }
            }
            assert_eq!(at as usize, total, "the inputs' words");
            compile(b.finish())
        };
        let lanes_of = |digest: &[u8; 32]| -> Vec<LfmWord> {
            crate::lfm::route2_catalog::digest_lanes(digest)
                .iter()
                .flatten()
                .map(|&l| base_word(FE::from(u64::from(l))))
                .collect()
        };
        let run = |p: &LfmProgram,
                   classes: &str,
                   arena: &[u64],
                   digest: &[u8; 32],
                   rec: &[(usize, usize)],
                   shadow: &[(usize, usize)]|
         -> Result<Vec<LfmWord>, String> {
            let a = arena.iter().map(|&w| base_word(FE::from(w))).collect();
            let sh = shadow
                .iter()
                .flat_map(|&(h, t)| [h, t])
                .map(|v| base_word(FE::from(v as u64)))
                .collect();
            execute(p, &[a, lanes_of(digest), inputs(classes, rec), sh])
                .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
                .map_err(|e| format!("{e:?}"))
        };
        let other = |hs: &std::ops::RangeInclusive<usize>,
                     ts: &std::ops::RangeInclusive<usize>,
                     (h, t): (usize, usize)| {
            let h2 = hs.clone().find(|&x| x != h).unwrap_or(h);
            let t2 = ts.clone().find(|&x| x != t).unwrap_or(t);
            (h2, t2)
        };
        let (mut programs, mut statements, mut real_pairs) = (0, 0, 0);
        let (mut shadow_closing, mut shadow_entry) = ((0, 0), (0, 0));
        let (mut dead_row, mut past_h, mut unranged_exec, mut unranged_refused) = (0, 0, 0, 0);
        let mut twin = 0;
        let (mut tail_equal, mut rows_equal, mut opt_differ, mut opt_equal) = (0, 0, 0, 0);
        let (mut eq_differ, mut eq_equal) = (0, 0);
        for (classes, sts) in &by_tuple {
            let words = sts[0].arena.len();
            let groups = opening_groups(classes);
            let rec_of = |st: &St| -> Vec<(usize, usize)> {
                groups.iter().map(|(g, ..)| st.openings[*g]).collect()
            };
            let data = program(classes, words, Mode::Data, &[]);
            programs += 1;
            let mut outs = Vec::new();
            for st in sts {
                assert_eq!(
                    st.arena.len(),
                    words,
                    "{}: one arena length a tuple",
                    st.block
                );
                let rec = rec_of(st);
                let got = run(&data, classes, &st.arena, &st.digest, &rec, &rec)
                    .unwrap_or_else(|e| panic!("{}: the data program: {e}", st.block));
                let reference = program(classes, words, Mode::Reference, &rec);
                let want = run(&reference, classes, &st.arena, &st.digest, &rec, &rec)
                    .unwrap_or_else(|e| panic!("{}: the reference: {e}", st.block));
                assert_eq!(got, want, "{}: data shape against the reference", st.block);
                statements += 1;
                outs.push(got);
            }
            for i in 0..sts.len() {
                for j in i + 1..sts.len() {
                    if rec_of(&sts[i]) != rec_of(&sts[j]) {
                        real_pairs += 1;
                    }
                }
            }
            // Mutants on the first statement.
            let st = &sts[0];
            let rec = rec_of(st);
            let moved: Vec<(usize, usize)> = groups
                .iter()
                .zip(&rec)
                .map(|((_, _, hs, ts), &ht)| other(hs, ts, ht))
                .collect();
            let moved_h: Vec<(usize, usize)> =
                moved.iter().zip(&rec).map(|(m, r)| (m.0, r.1)).collect();
            if moved_h != rec {
                let p = program(classes, words, Mode::ShadowClosing, &[]);
                let at_truth = run(&p, classes, &st.arena, &st.digest, &rec, &rec)
                    .expect("the shadow closing at the truth");
                assert_eq!(
                    at_truth, outs[0],
                    "{classes}: the shadow closing at the truth"
                );
                match run(&p, classes, &st.arena, &st.digest, &rec, &moved_h) {
                    Ok(x) => {
                        assert_ne!(x, outs[0], "{classes}: the shadow closing changes nothing");
                        shadow_closing.0 += 1;
                    }
                    Err(_) => shadow_closing.1 += 1,
                }
            }
            if moved != rec {
                let p = program(classes, words, Mode::ShadowEntry, &[]);
                let at_truth = run(&p, classes, &st.arena, &st.digest, &rec, &rec)
                    .expect("the shadow entry at the truth");
                assert_eq!(
                    at_truth, outs[0],
                    "{classes}: the shadow entry at the truth"
                );
                match run(&p, classes, &st.arena, &st.digest, &rec, &moved) {
                    Ok(x) => {
                        assert_ne!(x, outs[0], "{classes}: the shadow entry changes nothing");
                        shadow_entry.0 += 1;
                    }
                    Err(_) => shadow_entry.1 += 1,
                }
            }
            // Honest data under the row mutants.
            for (m, equal, mut differ) in [
                (DataRowMutation::TailUngated, &mut tail_equal, None),
                (DataRowMutation::RowsUngated, &mut rows_equal, None),
                (
                    DataRowMutation::OptionalUngated,
                    &mut opt_equal,
                    Some(&mut opt_differ),
                ),
                (
                    DataRowMutation::EqUngated,
                    &mut eq_equal,
                    Some(&mut eq_differ),
                ),
            ] {
                let p = program(classes, words, Mode::Row(m), &[]);
                for (st, want) in sts.iter().zip(&outs) {
                    let rec = rec_of(st);
                    let got = run(&p, classes, &st.arena, &st.digest, &rec, &rec)
                        .unwrap_or_else(|e| panic!("{}: {m:?}: {e}", st.block));
                    if &got == want {
                        *equal += 1;
                    } else {
                        match differ {
                            Some(ref mut d) => **d += 1,
                            None => panic!("{}: {m:?} changed a weight", st.block),
                        }
                        // Where the optional round's select bites: the groups at an h with no
                        // optional round.
                        let inert: Vec<(usize, char, usize, usize)> = groups
                            .iter()
                            .zip(&rec)
                            .filter(|(_, (h, _))| {
                                chain_case(&config, *h, 1)
                                    .site_round(Site::Optional)
                                    .is_none()
                            })
                            .map(|((g, c, ..), &(h, t))| (*g, *c, h, t))
                            .collect();
                        println!(
                            "R2H1C {m:?} wrong on {} ({classes}): groups (g, class, h, t) at an \
                             h with no optional round {inert:?}",
                            st.block
                        );
                    }
                }
            }
            // Negatives on the descriptor words (no bind): a live piece on the polynomial t, a
            // present member's height past h.
            let nobind = program(classes, words, Mode::NoBind, &[]);
            let unranged = program(classes, words, Mode::Unranged, &[]);
            let slots = slots_of(classes).expect("slots");
            for st in sts {
                let rec = rec_of(st);
                assert!(
                    run(&nobind, classes, &st.arena, &st.digest, &rec, &rec).is_ok(),
                    "{}: no bind, honest",
                    st.block
                );
                let len = st.arena.len();
                for (k, (g, ..)) in groups.iter().enumerate() {
                    let (h, t) = rec[k];
                    for s in group_slots(classes, *g).expect("slots") {
                        let rec_at = len - st.members + s * MEMBER_RECORD_WORDS;
                        let b1_at = 4 + s * SLOT_ARENA_WORDS;
                        if st.arena[b1_at + 1] != 1 {
                            continue;
                        }
                        let n = st.arena[b1_at + 2] as usize;
                        let pieces: Vec<(usize, u64)> = (0..2)
                            .filter(|&p| st.arena[rec_at + 1 + 3 * p + 2] > 0)
                            .map(|p| (p, st.arena[rec_at + 1 + 3 * p]))
                            .collect();
                        if t < 4 && dead_row < 4 {
                            let mut bad = st.arena.clone();
                            bad[rec_at + 1 + 3 * pieces[0].0] = t as u64;
                            assert!(
                                run(&nobind, classes, &bad, &st.digest, &rec, &rec).is_err(),
                                "{}: slot {s} ({:?}): a piece on polynomial {t}",
                                st.block,
                                slots[s]
                            );
                            dead_row += 1;
                        }
                        if n < h && h < CAP && past_h < 8 {
                            // Height h + 1: the record word and the unary bits up to it.
                            let mut bad = st.arena.clone();
                            bad[b1_at + 2] = (h + 1) as u64;
                            for x in n..=h {
                                bad[b1_at + RECORD_WORDS + x] = 1;
                            }
                            assert!(
                                run(&nobind, classes, &bad, &st.digest, &rec, &rec).is_err(),
                                "{}: slot {s}: height past h refused",
                                st.block
                            );
                            past_h += 1;
                            match run(&unranged, classes, &bad, &st.digest, &rec, &rec) {
                                Ok(_) => unranged_exec += 1,
                                Err(_) => unranged_refused += 1,
                            }
                        }
                        // The range check's twin (non-vacuous): every piece of the member on
                        // polynomial 1 (t >= 2; a width-0 piece reads too), so no read leaves
                        // the table, and the group's record h at most 26 (F: a stack of 27 is
                        // recorded at 26; no bind): alone it executes; with the height past h the
                        // ranged program refuses and the unranged one EXECUTES (a wrong weight).
                        let (_, _, hs, _) = &groups[k];
                        let ht = h.min(CAP - 1);
                        if t >= 2 && n < ht && hs.contains(&ht) && twin < 4 {
                            let mut moved = st.arena.clone();
                            let rec_h = len - st.members - 2 * groups.len() + 2 * k;
                            assert_eq!(moved[rec_h] as usize, h, "the record's h word");
                            moved[rec_h] = ht as u64;
                            let mut rec_t = rec.clone();
                            rec_t[k].0 = ht;
                            for p in 0..2 {
                                moved[rec_at + 1 + 3 * p] = 1;
                            }
                            run(&nobind, classes, &moved, &st.digest, &rec_t, &rec_t)
                                .unwrap_or_else(|e| {
                                    panic!("{}: slot {s}: pieces on polynomial 1: {e}", st.block)
                                });
                            moved[b1_at + 2] = (ht + 1) as u64;
                            for x in n..=ht {
                                moved[b1_at + RECORD_WORDS + x] = 1;
                            }
                            let rec = rec_t;
                            assert!(
                                run(&nobind, classes, &moved, &st.digest, &rec, &rec).is_err(),
                                "{}: slot {s}: the ranged program at a height past h",
                                st.block
                            );
                            let got = run(&unranged, classes, &moved, &st.digest, &rec, &rec)
                                .unwrap_or_else(|e| {
                                    panic!("{}: slot {s}: the unranged twin: {e}", st.block)
                                });
                            assert_eq!(got.len(), 13 * groups.len(), "the publics");
                            twin += 1;
                        }
                    }
                }
            }
        }
        println!(
            "R2H1C programs (tuples) {programs}; statements {statements} on their tuple's one program \
             = their per-block reference; same-tuple pairs at different (h, t) {real_pairs}; shadow \
             closing (executed wrong, refused) {shadow_closing:?}; shadow entry {shadow_entry:?}; dead \
             row refused {dead_row}; height past h refused {past_h} (unranged executed \
             {unranged_exec}, refused by a read {unranged_refused}); range-check twins (pieces on \
             polynomial 1: ranged refused, unranged executed) {twin}; tail ungated equal {tail_equal}; rows \
             ungated equal {rows_equal}; optional ungated wrong {opt_differ} / equal {opt_equal}; eq ungated wrong \
             {eq_differ} / equal {eq_equal}"
        );
        assert!(real_pairs > 0, "same-tuple pairs at different (h, t)");
        assert!(
            shadow_closing.0 + shadow_closing.1 > 0,
            "a shadow closing arm"
        );
        assert!(shadow_entry.0 + shadow_entry.1 > 0, "a shadow entry arm");
        assert!(dead_row > 0 && past_h > 0, "both negatives ran");
        assert!(twin > 0, "the range check shown load-bearing");
        assert!(
            opt_differ > 0,
            "the optional round's select is load-bearing somewhere"
        );
        assert!(eq_differ > 0, "eq's gate past h is load-bearing somewhere");
    }

    /// ★ Review R-ROUTE2-DESC-LEAF M1 (the walk tie's premise), on the 51 v0.3.1 statements: in
    /// every NON-LOCAL routed group the routed member order is the walk's (member) order: the
    /// route's `m`-th table is member `m` at its B1 record (`member_slots`). In every LOCAL routed
    /// group (LOCALC M2's tie) the route's `k`-th table is the `k`-th global-class table in member
    /// order, at its record. Counted apart; any other order panics. Box CPU (admission).
    #[test]
    #[ignore = "route-2 M1: box CPU; needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_m1_routed_member_order_is_the_walk_order_on_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (mut statements, mut holds, mut local_holds, mut local_differs) = (0, 0, 0, 0);
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let routes = stream_routes(&frame, &schedule).expect("within the caps");
            let buses: &[u64] = if frame.local_base.is_some() {
                &crate::tables::local_bytes::LOCAL_BUSES
            } else {
                &[]
            };
            let refs = frame.airs.air_refs();
            for route in &routes {
                let g = route.group;
                let at: usize = frame.sizes[..g].iter().sum();
                let members = &frame.order[at..at + frame.sizes[g]];
                let layouts: Vec<_> = members
                    .iter()
                    .map(|&air| {
                        let (w, v) = frame.shapes[air];
                        crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
                    })
                    .collect();
                let statements_g: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
                let local = stark::multilinear_block::group_is_local(&statements_g, buses);
                let firsts: Vec<&Unit> = route.units.iter().filter(|u| u.chunk == 0).collect();
                let slots = &schedule.member_slots[g];
                let order: Vec<usize> = if local {
                    stark::multilinear_table::batched::ClassTables::split(
                        &statements_g,
                        buses,
                        false,
                    )
                    .members
                } else {
                    (0..members.len()).collect()
                };
                let ok = firsts.len() == order.len()
                    && firsts
                        .iter()
                        .zip(&order)
                        .all(|(u, &m)| u.member == m && u.slot == slots[m]);
                match (local, ok) {
                    (false, true) => holds += 1,
                    (true, true) => local_holds += 1,
                    (_, false) => local_differs += 1,
                }
            }
            statements += 1;
        }
        println!(
            "R2M1 statements {statements}: non-local routed groups with routed member order = walk \
             order {holds}; local routed groups with routed member order = the global class's walk \
             order {local_holds}; other {local_differs} (must be 0)"
        );
        assert!(
            holds > 0 && local_holds > 0,
            "a non-local and a local routed group"
        );
        assert_eq!(local_differs, 0, "every routed group in its walk order");
    }

    /// The page-group piece's sizing (route 2, census max per kind, zero margin): the P group's
    /// route over the 51 v0.3.1 statements as `stream_routes` would build it if P were routed
    /// (`route_of_plan` over the native planner's plan): units, bins, trees a bin, each table's
    /// chunk count and `ℓ`, the chunk-combine draws a bin (`Σ ℓ_t` over its multi-chunk tables)
    /// and the counted ladder steps a bin (`⌈tallest tree / 2⌉`). Prints the maxima and which kinds
    /// are ever chunked. Box CPU (admission).
    #[test]
    #[ignore = "route-2 page group: box CPU; needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_p_route_shape_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use multilinear::whir_chain::ArgueFormat;
        use stark::multilinear_table::{ArgueShape, argue_plan_packed};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (
            mut statements,
            mut units,
            mut bins,
            mut trees,
            mut chunks,
            mut coords,
            mut draws,
            mut steps,
            mut tables,
        ) = (
            0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize,
        );
        let mut chunked: std::collections::BTreeMap<String, usize> = Default::default();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let ArgueFormat::Batched {
                bin_log_cells,
                pack,
                ..
            } = frame.config.format.argue
            else {
                panic!("a batched argue");
            };
            let refs = frame.airs.air_refs();
            let g = schedule.classes.find('P').expect("one P group");
            let at: usize = frame.sizes[..g].iter().sum();
            let members = &frame.order[at..at + frame.sizes[g]];
            let layouts: Vec<_> = members
                .iter()
                .map(|&air| {
                    let (w, v) = frame.shapes[air];
                    crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
                })
                .collect();
            let st_g: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
            let buses: &[u64] = if frame.local_base.is_some() {
                &crate::tables::local_bytes::LOCAL_BUSES
            } else {
                &[]
            };
            assert!(
                !stark::multilinear_block::group_is_local(&st_g, buses),
                "{path}: the P group argues local lookups"
            );
            let split = ClassTables::all(&st_g);
            let cs = split.statements(&st_g).expect("class statements");
            let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
            let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
            let route = route_of_plan(
                g,
                'P',
                &plan,
                &split.members,
                &schedule.member_slots[g],
                bin_log_cells,
            );
            check_route(&route).expect("a well-formed P route");
            // D11: P's caps (zero margin) take every statement; above a cap is a named refusal.
            let caps = route_caps('P').expect("P caps");
            let fit =
                check_caps(&route, caps).and_then(|()| route_arena_at(&route, caps).map(|_| ()));
            let st_chunks = plan.chunks.iter().map(|c| c.count).max().unwrap_or(0);
            println!(
                "R2P {path}: tables {}, units {}, bins {}, trees {}, chunks {st_chunks} | caps {}/{}/{} \
                 chunks {} coords {} draws {} | {}",
                members.len(),
                route.units.len(),
                route.bins.len(),
                route.bins.iter().map(Vec::len).max().unwrap_or(0),
                caps.units,
                caps.bins,
                caps.trees,
                caps.chunks,
                caps.coords,
                caps.draws,
                fit.as_ref()
                    .map_or_else(|e| format!("REFUSED: {e}"), |()| "within".into())
            );
            fit.unwrap_or_else(|e| panic!("{path}: {e}"));
            units = units.max(route.units.len());
            bins = bins.max(route.bins.len());
            trees = trees.max(route.bins.iter().map(Vec::len).max().unwrap_or(0));
            tables = tables.max(members.len());
            for (t, c) in plan.chunks.iter().enumerate() {
                chunks = chunks.max(c.count);
                let ell = c.count.next_power_of_two().trailing_zeros() as usize;
                coords = coords.max(ell);
                if c.count > 1 {
                    *chunked
                        .entry(slot_plan::kind_of(refs[members[split.members[t]]].name()))
                        .or_default() += 1;
                }
            }
            for bin in &plan.bins {
                let d: usize = bin
                    .iter()
                    .filter(|&&t| plan.chunks[t].count > 1)
                    .map(|&t| plan.chunks[t].count.next_power_of_two().trailing_zeros() as usize)
                    .sum();
                draws = draws.max(d);
                let tall = bin.iter().map(|&t| plan.tree_vars(t)).max().unwrap_or(0);
                steps = steps.max(tall.div_ceil(2));
            }
            statements += 1;
        }
        println!(
            "R2P MAX statements {statements}: P tables <= {tables}; route units <= {units}, bins <= {bins}, \
             trees a bin <= {trees}; chunks a table <= {chunks}, coords <= {coords}, draws a bin <= \
             {draws}, ladder steps a bin <= {steps}; chunked kinds {chunked:?}"
        );
        assert_eq!(statements, 51);
    }

    /// Route 2 piece A (8t A.1), the emission check over the census: every table of each of the
    /// 51 statements but the instance kinds (CPU: D10; REGISTER, PAGE_*: piece B) is its kind's
    /// canonical AIR ([`crate::lfm::whir_block::r2_check_kind_airs`]); prints the kinds seen and
    /// the tables checked a kind. Box CPU.
    #[test]
    #[ignore = "route-2 piece A: box CPU; needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_kind_airs_of_census_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        let mut statements = 0usize;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let kinds = crate::lfm::whir_block::canonical_kind_airs(
                elf.as_slice().into(),
                &frame.decoded,
                &opts,
                &format,
            )
            .expect("kind AIRs");
            if let Err(e) = crate::lfm::whir_block::r2_check_kind_airs(&frame, &kinds) {
                println!("R2KIND REFUSED {path}: {e}");
                panic!("{path}: {e}");
            }
            for air in frame.airs.air_refs() {
                *seen.entry(slot_plan::kind_of(air.name())).or_default() += 1;
            }
            statements += 1;
        }
        println!(
            "R2KIND MAX statements {statements}: every table its kind's canonical AIR (instance kinds \
             {:?} skipped); tables a kind {seen:?}",
            crate::lfm::whir_block::R2_INSTANCE_KINDS
        );
        assert_eq!(statements, 51);
    }

    /// Review R-ROUTE2-FRONT M1 (the tuple slot iteration's local suffix): the local continuation
    /// absorbs one table digest per table of a LOCAL group, and a digest hashes the table's
    /// num_vars, width, preprocessed count and interactions (`table_digest_with`), so it is a
    /// function of (kind instance, height). Over the census statements: the distinct (class,
    /// kind, height) of local groups' tables, the distinct digests, and every (kind, height)
    /// with more than one digest (an instance constant in the bus: D10's kinds). Box CPU.
    #[test]
    #[ignore = "route-2 front M1: box CPU; needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_local_digest_kinds_heights_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::tables::types::GoldilocksExtension;
        use crypto::fiat_shamir::default_transcript::DefaultTranscript;
        use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
        use std::collections::{BTreeMap, BTreeSet};
        type T = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let mut pairs: BTreeMap<(char, String, usize), BTreeSet<[u8; 32]>> = BTreeMap::new();
        let mut kind_heights: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
        let (mut statements, mut local_groups, mut max_tables) = (0usize, 0usize, 0usize);
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            statements += 1;
            let buses: &[u64] = if frame.local_base.is_some() {
                &crate::tables::local_bytes::LOCAL_BUSES
            } else {
                &[]
            };
            let refs = frame.airs.air_refs();
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let members = &frame.order[at..at + size];
                at += size;
                let layouts: Vec<_> = members
                    .iter()
                    .map(|&air| {
                        let (w, v) = frame.shapes[air];
                        crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
                    })
                    .collect();
                let st_g: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
                if !stark::multilinear_block::group_is_local(&st_g, buses) {
                    continue;
                }
                local_groups += 1;
                max_tables = max_tables.max(members.len());
                let class = schedule.classes.chars().nth(g).unwrap_or('?');
                for &air in members {
                    let a = refs[air];
                    let (width, num_vars) = frame.shapes[air];
                    let pre = if a.is_preprocessed() {
                        a.num_precomputed_columns()
                    } else {
                        0
                    };
                    let digest = stark::multilinear_block::table_digest::<GoldilocksExtension, T>(
                        num_vars,
                        width,
                        pre,
                        a.bus_interactions(),
                    );
                    let kind = slot_plan::kind_of(a.name()).to_string();
                    kind_heights
                        .entry(kind.clone())
                        .or_default()
                        .insert(num_vars);
                    pairs
                        .entry((class, kind, num_vars))
                        .or_default()
                        .insert(digest);
                }
            }
        }
        let digests: BTreeSet<[u8; 32]> = pairs.values().flatten().copied().collect();
        let multi: Vec<String> = pairs
            .iter()
            .filter(|(_, d)| d.len() > 1)
            .map(|((c, k, h), d)| format!("{c} {k}@{h}: {}", d.len()))
            .collect();
        let per_kind: Vec<String> = kind_heights
            .iter()
            .map(|(k, hs)| format!("{k} {hs:?}"))
            .collect();
        println!(
            "R2LD MAX statements {statements}, local groups {local_groups}, tables a local group <= \
             {max_tables}; distinct (class, kind, height) {} and digests {}; kinds {}; with more \
             than one digest: {multi:?}; heights by kind: {per_kind:?}",
            pairs.len(),
            digests.len(),
            kind_heights.len()
        );
        assert_eq!(statements, 51);
    }

    /// Route 2, the last-K piece's sizing: the tuple's LAST K group's route shape over the census
    /// statements, built as [`stream_routes`] would if that group were routed (its global class
    /// when the group argues local lookups, `route_of_plan` over the native plan). Prints, per
    /// statement and as maxima: tables (global / local), units, bins, trees a bin, chunks and
    /// coords a table, chunk-combine draws a bin, counted ladder steps a bin, the members' kinds
    /// and row heights, and whether the group is local. Box CPU (admission).
    #[test]
    #[ignore = "route-2 last-K piece: box CPU; needs CENSUS_ELF + CENSUS_FILES"]
    fn route2_last_k_route_shape_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use multilinear::whir_chain::ArgueFormat;
        use stark::multilinear_table::{ArgueShape, argue_plan_packed};
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (mut statements, mut with_k, mut local_groups) = (0usize, 0usize, 0usize);
        let (mut units, mut bins, mut trees, mut chunks, mut coords, mut draws, mut steps) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut tables, mut globals, mut locals) = (0usize, 0usize, 0usize);
        let mut units_min = usize::MAX;
        let mut heights: std::collections::BTreeMap<(String, usize), usize> = Default::default();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            statements += 1;
            let Some(g) = slot_plan::last_k(&schedule.classes) else {
                println!("R2LK {path}: no K group ({})", schedule.classes);
                continue;
            };
            with_k += 1;
            let ArgueFormat::Batched {
                bin_log_cells,
                pack,
                ..
            } = frame.config.format.argue
            else {
                panic!("a batched argue");
            };
            let refs = frame.airs.air_refs();
            let at: usize = frame.sizes[..g].iter().sum();
            let members = &frame.order[at..at + frame.sizes[g]];
            let layouts: Vec<_> = members
                .iter()
                .map(|&air| {
                    let (w, v) = frame.shapes[air];
                    crate::multilinear_prove::layout_of(refs[air], w, v).expect("layout")
                })
                .collect();
            let st_g: Vec<_> = layouts.iter().map(|l| l.statement()).collect();
            let buses: &[u64] = if frame.local_base.is_some() {
                &crate::tables::local_bytes::LOCAL_BUSES
            } else {
                &[]
            };
            let is_local = stark::multilinear_block::group_is_local(&st_g, buses);
            local_groups += usize::from(is_local);
            let split = if is_local {
                ClassTables::split(&st_g, buses, false)
            } else {
                ClassTables::all(&st_g)
            };
            let cs = split.statements(&st_g).expect("class statements");
            let shapes: Vec<ArgueShape> = cs.iter().map(ArgueShape::of).collect();
            let plan = argue_plan_packed(&shapes, bin_log_cells, pack);
            let route = route_of_plan(
                g,
                'K',
                &plan,
                &split.members,
                &schedule.member_slots[g],
                bin_log_cells,
            );
            check_route(&route).expect("a well-formed last-K route");
            let kinds: Vec<String> = members
                .iter()
                .map(|&air| {
                    let k = slot_plan::kind_of(refs[air].name()).to_string();
                    let v = frame.shapes[air].1;
                    *heights.entry((k.clone(), v)).or_default() += 1;
                    format!("{k}@{v}")
                })
                .collect();
            let st_chunks = plan.chunks.iter().map(|c| c.count).max().unwrap_or(0);
            println!(
                "R2LK {path}: group {g} of {}, local {is_local}, tables {} (global {}), units {}, \
                 bins {}, trees {}, chunks {st_chunks}, closed {:?} | {kinds:?}",
                schedule.classes,
                members.len(),
                split.members.len(),
                route.units.len(),
                route.bins.len(),
                route.bins.iter().map(Vec::len).max().unwrap_or(0),
                route.closed,
            );
            units = units.max(route.units.len());
            units_min = units_min.min(route.units.len());
            bins = bins.max(route.bins.len());
            trees = trees.max(route.bins.iter().map(Vec::len).max().unwrap_or(0));
            tables = tables.max(members.len());
            globals = globals.max(split.members.len());
            locals = locals.max(members.len() - split.members.len());
            for c in &plan.chunks {
                chunks = chunks.max(c.count);
                coords = coords.max(c.count.next_power_of_two().trailing_zeros() as usize);
            }
            for bin in &plan.bins {
                let d: usize = bin
                    .iter()
                    .filter(|&&t| plan.chunks[t].count > 1)
                    .map(|&t| plan.chunks[t].count.next_power_of_two().trailing_zeros() as usize)
                    .sum();
                draws = draws.max(d);
                let tall = bin.iter().map(|&t| plan.tree_vars(t)).max().unwrap_or(0);
                steps = steps.max(tall.div_ceil(2));
            }
        }
        println!(
            "R2LK MAX statements {statements} (with a K group {with_k}, local {local_groups}): \
             tables <= {tables} (global <= {globals}, local-only <= {locals}); route units \
             {units_min}..={units}, bins <= {bins}, trees a bin <= {trees}; chunks a table <= \
             {chunks}, coords <= {coords}, draws a bin <= {draws}, ladder steps a bin <= {steps}; \
             (kind, height) counts {heights:?}"
        );
        assert_eq!(statements, 51);
    }

    /// ★ Item 3 (d), D10 obligation (3), on the 51 v0.3.1 statements: the CPU tables' native
    /// timestamp order (`timestamp_bases`: CPU[i] by AIR index) is the canonical (group, B1 record)
    /// order of their slots, so `ts_base` of a CPU slot = 4 x the sum of 2^h over the CPU slots
    /// before it in that order (heights = 2^(stated vars): `block_cpu_heights`). Counts the
    /// statements with CPU tables in both full C groups and F tail groups (the case the
    /// obligation names) and prints each class's CPU count.
    #[test]
    #[ignore = "route-2 D10: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_cpu_slot_order_is_the_timestamp_order_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (mut statements, mut both, mut cpus) = (0, 0, 0);
        let mut by_class: BTreeMap<char, usize> = BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let refs = frame.airs.air_refs();
            // Each CPU table: (its AIR-order index i, its group's class, (group, record)).
            let mut found: Vec<(usize, char, (usize, usize))> = Vec::new();
            let mut at = 0usize;
            for (g, &size) in frame.sizes.iter().enumerate() {
                let class = schedule.classes.chars().nth(g).expect("a class");
                for (m, &air) in frame.order[at..at + size].iter().enumerate() {
                    let name = refs[air].name();
                    if let Some(i) = name.strip_prefix("CPU[").and_then(|r| r.strip_suffix(']')) {
                        let i: usize = i.parse().expect("a CPU index");
                        found.push((i, class, (g, schedule.member_slots[g][m])));
                    }
                }
                at += size;
            }
            let mut by_slot = found.clone();
            by_slot.sort_by_key(|f| f.2);
            let order: Vec<usize> = by_slot.iter().map(|f| f.0).collect();
            assert_eq!(
                order,
                (0..found.len()).collect::<Vec<_>>(),
                "{path}: the CPU slots' canonical order is not the timestamp order"
            );
            let classes: std::collections::BTreeSet<char> = found.iter().map(|f| f.1).collect();
            if classes.contains(&'C') && classes.contains(&'F') {
                both += 1;
            }
            for f in &found {
                *by_class.entry(f.1).or_default() += 1;
            }
            cpus += found.len();
            statements += 1;
        }
        assert!(both > 0, "a statement with CPU in both C and F groups");
        println!(
            "R2D10 statements {statements}: CPU slots in canonical (group, record) order = the \
             timestamp order in all; {cpus} CPU tables by class {by_class:?}; statements with CPU in \
             both C and F groups: {both}"
        );
    }

    #[test]
    #[ignore = "route-2 openings: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_v3_descriptors_of_fresh_statements() {
        use crate::lfm::builder::LfmBuilder;
        use crate::lfm::compiler::compile;
        use crate::lfm::edsl::WrapHash;
        use crate::lfm::executor::execute;
        use crate::lfm::levels_file::BlockLevelsFile;
        use crate::lfm::word::base_word;
        use crate::tables::types::FE;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        // Per tuple: (block, digest, arena, record length).
        let mut by_tuple: BTreeMap<String, Vec<(String, [u8; 32], Vec<u64>, usize)>> =
            BTreeMap::new();
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let routes = stream_routes(&frame, &schedule).expect("within the caps");
            let openings = crate::lfm::route2_open::check_opening_shapes(&frame).expect("envelope");
            let record = crate::lfm::route2_open::opening_record(&schedule.classes, &openings)
                .expect("record");
            let id = statement_identity(&[bytes.clone()]);
            let (_, digest, arena) =
                descriptor_v3_with(&id, 0, &schedule, &routes, route_caps, &openings).expect("v3");
            let (_, v2, _) = descriptor_v2(&id, 0, &schedule, &routes).expect("v2");
            assert_ne!(v2, digest, "v3 is another digest than v2");
            let block = std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            by_tuple.entry(schedule.classes.clone()).or_default().push((
                block,
                digest,
                arena,
                record.len(),
            ));
        }
        let publish = |program: &crate::lfm::compiler::LfmProgram, words: &[u64]| {
            let arena: Vec<_> = words.iter().map(|&w| base_word(FE::from(w))).collect();
            let exec = execute(program, &[arena]).map_err(|e| format!("{e:?}"))?;
            let mut out = [0u8; 32];
            for (k, (_, word)) in exec.public_words.iter().enumerate() {
                for (l, lane) in word.iter().enumerate() {
                    let v = u32::try_from(lane.canonical()).expect("a lane");
                    out[16 * k + 4 * l..16 * k + 4 * l + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            Ok::<_, String>(out)
        };
        let (mut programs, mut statements, mut pairs, mut spliced_differ) = (0, 0, 0, 0);
        for (classes, blocks) in &by_tuple {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let a = b.declare_arena(blocks[0].2.len() as u32);
            let cells =
                emit_descriptor_v3_with(&mut b, a, 0, classes, 0, route_caps).expect("v3 cells");
            assert_eq!(
                cells.v2.end as usize,
                blocks[0].2.len(),
                "{classes}: the arena's end"
            );
            let program = compile(b.finish());
            programs += 1;
            for (block, digest, arena, _) in blocks {
                assert_eq!(
                    &publish(&program, arena).expect("executes"),
                    digest,
                    "{block}"
                );
                statements += 1;
            }
            for i in 0..blocks.len() {
                for j in i + 1..blocks.len() {
                    pairs += 1;
                    assert_ne!(
                        blocks[i].1, blocks[j].1,
                        "{classes}: two statements, one digest"
                    );
                    let n = blocks[i].3;
                    let mut spliced = blocks[i].2.clone();
                    let len = spliced.len();
                    spliced[len - n..].copy_from_slice(&blocks[j].2[len - n..]);
                    if spliced != blocks[i].2 {
                        spliced_differ += 1;
                        let got = publish(&program, &spliced).expect("an admitted record");
                        assert_ne!(got, blocks[i].1, "{classes}: another statement's record");
                    }
                }
            }
        }
        println!(
            "R2V3 programs (tuples) {programs}, statements {statements} each publishing its own digest, \
             same-tuple pairs {pairs} (digests differ), pairs whose opening records differ {spliced_differ} (spliced record refused)"
        );
    }

    /// Route-2 B4b census: every global F / W stream of the fresh statements (`CENSUS_ELF`,
    /// `CENSUS_FILES`) routes within the caps and keeps the invariants; counts the streams where a
    /// later member sits in an earlier bin, multi-chunk tables, closed bins, the most units, bins
    /// and trees a bin, and the descriptor v2 sizes; finds same-tuple pairs whose maps differ.
    #[test]
    #[ignore = "route-2 B4b: needs CENSUS_ELF + CENSUS_FILES (fresh route-2 proofs)"]
    fn route2_b4b_routes_of_fresh_statements() {
        use crate::lfm::levels_file::BlockLevelsFile;
        use std::collections::BTreeMap;
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = crate::lfm::proof::block_base_options_under(&format.zf);
        let elf = std::fs::read(std::env::var("CENSUS_ELF").expect("CENSUS_ELF")).expect("elf");
        let (mut back, mut multi, mut closed, mut streams) = (0usize, 0usize, 0usize, 0usize);
        let mut most = (0usize, 0usize, 0usize);
        let mut by_tuple: BTreeMap<String, Vec<(String, Vec<StreamRoute>)>> = BTreeMap::new();
        let mut words_max = 0usize;
        // (most chunks a table, most combine coordinates a table, most combine draws a bin)
        let mut combine = (0usize, 0usize, 0usize);
        let mut members_max = 0usize;
        let mut checked = 0usize;
        for path in std::env::var("CENSUS_FILES")
            .expect("CENSUS_FILES")
            .split(':')
        {
            let bytes = std::fs::read(path).expect("proof");
            let st = BlockLevelsFile::from_published(&bytes, None)
                .or_else(|_| BlockLevelsFile::from_range_published(&bytes, None))
                .expect("decode")
                .1
                .statement;
            let (frame, _) =
                crate::block_whir::admit_block_statement(st.view(), &elf, &opts, &format)
                    .expect("admitted");
            let schedule = slot_plan::slot_schedule(&frame).expect("schedule");
            let routes = stream_routes(&frame, &schedule).expect("within the caps");
            for r in &routes {
                check_route(r).unwrap_or_else(|e| panic!("{path}: group {}: {e}", r.group));
                streams += 1;
                // D4 census: one line a routed stream (units, bins, most trees a bin, tallest tree).
                eprintln!(
                    "R2D4 {} {} {} u={} b={} t={} v={} per={:?}",
                    std::path::Path::new(path)
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    r.group,
                    r.class,
                    r.units.len(),
                    r.bins.len(),
                    r.bins.iter().map(Vec::len).max().unwrap_or(0),
                    r.units.iter().map(|u| u.tree_vars).max().unwrap_or(0),
                    r.bins.iter().map(Vec::len).collect::<Vec<_>>(),
                );
                let bin_of: Vec<usize> = (0..r.units.len())
                    .map(|u| r.position_of(u).expect("placed").0)
                    .collect();
                back += usize::from(bin_of.windows(2).any(|w| w[1] < w[0]));
                multi += usize::from(r.units.iter().any(|u| u.chunks > 1));
                closed += r.closed.iter().filter(|&&c| c).count();
                most.0 = most.0.max(r.units.len());
                most.1 = most.1.max(r.bins.len());
                most.2 = most.2.max(r.bins.iter().map(Vec::len).max().unwrap_or(0));
                // Chunk-combine draws: per table its chunks and `ℓ`, per bin the draws.
                for bin in &r.bins {
                    let mut draws = 0usize;
                    for &u in bin {
                        let unit = &r.units[u];
                        if unit.chunk == 0 && unit.chunks > 1 {
                            let l = unit.chunks.next_power_of_two().trailing_zeros() as usize;
                            combine.0 = combine.0.max(unit.chunks);
                            combine.1 = combine.1.max(l);
                            draws += l;
                        }
                    }
                    combine.2 = combine.2.max(draws);
                }
                members_max = members_max.max(r.units.iter().filter(|u| u.chunk == 0).count());
            }
            let id = statement_identity(&[bytes.clone()]);
            let (words, digest, arena) = descriptor_v2(&id, 0, &schedule, &routes).expect("v2");
            words_max = words_max.max(words.len());
            if checked < 3 {
                checked += 1;
                level1_v2_check(&schedule.classes, &arena, &digest, &routes);
                // Under identical routes, another statement's identity or another profile is
                // another digest (the swapped-proof refusal at the verifier's comparison).
                let (_, other, _) = descriptor_v2(&[7; 32], 0, &schedule, &routes).expect("v2");
                assert_ne!(other, digest, "another statement under the same routes");
                let (_, other, _) = descriptor_v2(&id, 1, &schedule, &routes).expect("v2");
                assert_ne!(other, digest, "another profile");
            }
            let block = std::path::Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            by_tuple
                .entry(schedule.classes.clone())
                .or_default()
                .push((block, routes));
        }
        let mut differ = 0usize;
        let mut example = None;
        for (classes, blocks) in &by_tuple {
            for i in 0..blocks.len() {
                for j in i + 1..blocks.len() {
                    if blocks[i].1 != blocks[j].1 {
                        differ += 1;
                        example.get_or_insert((
                            classes.clone(),
                            blocks[i].0.clone(),
                            blocks[j].0.clone(),
                        ));
                    }
                }
            }
        }
        println!(
            "R2B4B routed streams {streams}: later member in an earlier bin {back}, multi-chunk tables {multi}, closed bins {closed}; most units/bins/trees {most:?}; descriptor v2 words at most {words_max} ({} bytes)",
            8 * words_max
        );
        println!(
            "R2B4B combine: most chunks a table {}, most coordinates a table {}, most draws a bin {}; most tables a routed stream {members_max}",
            combine.0, combine.1, combine.2
        );
        println!(
            "R2B4B tuples {}: same-tuple pairs whose maps differ {differ}; e.g. {example:?}",
            by_tuple.len()
        );
        assert!(streams > 0, "routed streams");
    }
}

/// D-160-R2-COVERAGE piece 2: the entry profiles' caps and selection.
#[cfg(test)]
mod profile_tests {
    use super::*;

    /// Every suite profile's byte round-trips; a byte no profile of the suite has is refused; the
    /// tight profile's byte is 0 (today's descriptor prefix).
    #[test]
    fn profile_bytes_round_trip() {
        for &p in R2_PROFILES {
            assert_eq!(R2Profile::from_byte(p.byte()), Ok(p));
        }
        assert_eq!(R2Profile::Tight.byte(), 0);
        assert!(R2Profile::from_byte(7).is_err());
    }

    /// The overflow profile changes F's rectangle for both rules. Other classes use tight caps.
    #[test]
    fn overflow_caps_move_f_only() {
        let f = route_caps_overflow('F').expect("F");
        assert_eq!((f.units, f.bins, f.trees, f.stair), (48, 7, 48, None));
        for c in ['W', 'P', 'K'] {
            assert_eq!(route_caps_overflow(c), route_caps(c), "{c}");
        }
        assert_eq!((R2Profile::Tight.rect_caps())('F'), route_caps('F'));
        assert_eq!((R2Profile::Tight.stair_caps())('F'), route_caps_stair('F'));
        assert_eq!(
            (R2Profile::Overflow.stair_caps())('F'),
            route_caps_overflow('F')
        );
        assert_eq!(
            (R2Profile::Overflow.rect_caps())('F'),
            route_caps_overflow('F')
        );
    }

    #[test]
    fn route2_overflow_finish_bin_can_hold_its_entire_tree_budget() {
        let route = StreamRoute {
            group: 0,
            class: 'F',
            units: (0..48)
                .map(|m| Unit {
                    member: m,
                    slot: m,
                    chunk: 0,
                    chunks: 1,
                    tree_vars: 17,
                    row_vars: 16,
                })
                .collect(),
            bins: vec![(0..48).collect()],
            closed: vec![false],
        };
        let classes = [Some('F')];
        let group_cols = [vec![1; 48]];
        let routes = std::slice::from_ref(&route);
        assert_eq!(
            R2Profile::select(false, &classes, &group_cols, routes),
            R2Profile::Overflow
        );
        R2Profile::Overflow
            .admits(&classes, &group_cols, routes)
            .expect("one F bin can hold all 48 units");

        let mut over = route.clone();
        over.units.push(Unit {
            member: 48,
            slot: 48,
            ..over.units[47]
        });
        over.bins.push(vec![48]);
        over.closed.push(false);
        check_route(&over).expect("well-formed F route");
        let (rule, why) = R2Profile::Overflow
            .admits(&classes, &[vec![1; 49]], &[over])
            .expect_err("F route over its unit cap");
        assert_eq!(rule, 5, "{why}");
        assert!(why.contains("49 units, 2 bins"), "{why}");
    }

    #[test]
    fn route2_eighth_finish_bin_selects_the_wider_profile() {
        let route = |bins| StreamRoute {
            group: 0,
            class: 'F',
            units: (0..bins)
                .map(|member| Unit {
                    member,
                    slot: member,
                    chunk: 0,
                    chunks: 1,
                    tree_vars: 22,
                    row_vars: 21,
                })
                .collect(),
            bins: (0..bins).map(|member| vec![member]).collect(),
            closed: vec![false; bins],
        };
        let classes = [Some('F')];
        let cols = [vec![1; 9]];
        let seven = [route(7)];
        assert_eq!(
            R2Profile::select(false, &classes, &cols, &seven),
            R2Profile::Tight
        );

        let eight = [route(8)];
        let profile = R2Profile::select(false, &classes, &cols, &eight);
        assert_eq!(profile, R2Profile::OverflowEight);
        profile
            .admits(&classes, &cols, &eight)
            .expect("eight F bins fit");
        assert_eq!(R2Profile::from_byte(profile.byte()), Ok(profile));

        let nine = [route(9)];
        let err = profile.admits(&classes, &cols, &nine).unwrap_err();
        assert_eq!(err.0, 5);
        assert!(err.1.contains("9 units, 9 bins"), "{}", err.1);
        assert!(route_arena_at(&nine[0], (profile.stair_caps())('F').unwrap()).is_err());
    }

    #[test]
    fn route2_refusal_regression_seventh_walk_bin_fits() {
        // Five bins each hold one two-chunk member and two single-chunk members.
        // The last two bins hold four single-chunk members each, for 23 members in all.
        let units = [2, 1, 1]
            .into_iter()
            .cycle()
            .take(15)
            .chain([1; 8])
            .enumerate()
            .flat_map(|(member, chunks)| {
                (0..chunks).map(move |chunk| Unit {
                    member,
                    slot: member,
                    chunk,
                    chunks,
                    tree_vars: 22,
                    row_vars: 21,
                })
            })
            .collect();
        let route = StreamRoute {
            group: 10,
            class: 'W',
            units,
            bins: (0..7).map(|b| (4 * b..4 * b + 4).collect()).collect(),
            closed: vec![false; 7],
        };
        let mut over_bins = route.clone();
        let split = over_bins.bins[6].split_off(2);
        over_bins.bins.push(split);
        over_bins.closed.push(false);
        let mut over_units = route.clone();
        let tail = over_units.bins[6].pop().unwrap();
        over_units.units[tail].chunks = 2;
        over_units.units.push(Unit {
            chunk: 1,
            ..over_units.units[tail]
        });
        over_units.bins.push(vec![tail, 28]);
        over_units.closed.push(false);
        check_route(&over_units).expect("well-formed W route");

        // Exercise the walk limit with a carried shape that also admits PairSix.
        let mut classes = [Some('F'); 7];
        classes[0] = Some('W');
        let mut cols = vec![vec![1]; classes.len()];
        cols[0] = vec![1; 23];
        for profile in R2_PROFILES {
            profile
                .admits(&classes, &cols, std::slice::from_ref(&route))
                .expect("all 28 walk positions can carry trees");
            check_route(&over_bins).expect("well-formed W route");
            let (rule, why) = profile
                .admits(&classes, &cols, std::slice::from_ref(&over_bins))
                .expect_err("W route over its bin cap");
            assert_eq!(rule, 5, "{profile:?}: {why}");
            assert!(why.contains("28 units, 8 bins"), "{profile:?}: {why}");
            let (rule, why) = profile
                .admits(&classes, &cols, std::slice::from_ref(&over_units))
                .expect_err("W route with 29 units");
            assert_eq!(rule, 5, "{profile:?}: {why}");
            assert!(why.contains("29 units, 8 bins"), "{profile:?}: {why}");
        }
        let caps = route_caps('W').unwrap();
        assert_eq!((caps.units, caps.bins, caps.trees), (28, 7, 4));
        // Seven four-tree bins cannot contain 29 units. Allow an eighth bin
        // in this check to exercise the unit limit independently.
        let why = check_caps(&over_units, RouteCaps { bins: 8, ..caps })
            .expect_err("29 units exceed the W unit cap alone");
        assert!(why.contains("29 units, 8 bins"), "{why}");
    }

    #[test]
    fn route2_refusal_regression_late_finish_positions_get_the_full_cap() {
        let classes = [Some('F'); 8];
        let mut cols = vec![vec![26]; classes.len()];
        // The old caps at F positions 6 and 7 were 13 columns.
        cols[6] = vec![3_305];
        cols[7] = vec![10_240];
        for profile in [R2Profile::Tight, R2Profile::Overflow] {
            profile
                .admits(&classes, &cols, &[])
                .expect("late F groups fit");
        }
        cols[7].push(1);
        for profile in [R2Profile::Tight, R2Profile::Overflow] {
            let (rule, why) = profile
                .admits(&classes, &cols, &[])
                .expect_err("past the F cap");
            assert_eq!(rule, 6);
            assert!(why.contains("column cap 10240"), "{why}");
        }
    }

    /// Selection takes Tight when the common column cap admits a group. A group above the
    /// cap reaches the last one-machine profile and its rule 6 refuses the group.
    #[test]
    fn selection_takes_tight_first_then_overflow() {
        let classes = vec![Some('F'); 4];
        let fits = vec![vec![3_000], vec![3_000], vec![3_000], vec![1_000]];
        assert_eq!(
            R2Profile::select(false, &classes, &fits, &[]),
            R2Profile::Tight
        );
        let wide = vec![vec![3_600, 3_586], vec![3_000], vec![3_000], vec![1_000]];
        assert_eq!(
            R2Profile::select(false, &classes, &wide, &[]),
            R2Profile::Tight
        );
        let last = *R2_PROFILES
            .iter()
            .rfind(|p| !p.is_pair())
            .expect("a one-machine profile");
        let over = vec![vec![10_241], vec![3_000], vec![3_000], vec![1_000]];
        assert_eq!(R2Profile::select(false, &classes, &over, &[]), last);
        assert!(last.admits(&classes, &over, &[]).is_err());
    }

    /// The pair profile: F at the 64 x 7 x 32 rectangle for both rules, every other class at
    /// the tight caps, the single F carried cap (10,240) at every position; its byte is 2.
    #[test]
    fn pair_caps_move_f_only_and_take_the_single_carried_cap() {
        let f = route_caps_pair('F').expect("F");
        assert_eq!((f.units, f.bins, f.trees, f.stair), (64, 7, 32, None));
        for c in ['W', 'P', 'K'] {
            assert_eq!(route_caps_pair(c), route_caps(c), "{c}");
        }
        assert_eq!((R2Profile::Pair.rect_caps())('F'), route_caps_pair('F'));
        assert_eq!((R2Profile::Pair.stair_caps())('F'), route_caps_pair('F'));
        assert_eq!(R2Profile::Pair.byte(), 2);
        assert_eq!(R2Profile::from_byte(2), Ok(R2Profile::Pair));
    }

    #[cfg(feature = "route2-160")]
    #[test]
    fn six_f_pair_requires_each_carried_rank_to_fit() {
        use super::super::route2_open::carried_caps_at;

        let classes = [Some('F'); 6];
        let limits = [4_096, 5_120, 5_120, 4_096, 5_120, 5_120];
        let cols: Vec<_> = limits.into_iter().map(|cap| vec![cap]).collect();
        assert_eq!(
            R2Profile::select(true, &classes, &cols, &[]),
            R2Profile::PairSix
        );
        let caps = carried_caps_at(&classes, &cols, R2Profile::PairSix).unwrap();
        assert_eq!(caps, limits.map(Some));
        for (rank, cap) in limits.into_iter().enumerate() {
            let mut over = cols.clone();
            over[rank][0] += 1;
            let (rule, why) = R2Profile::PairSix.admits(&classes, &over, &[]).unwrap_err();
            assert_eq!(rule, 6);
            assert!(why.contains(&format!("F position {rank} of 6")));
            assert!(why.contains(&format!("column cap {cap}")));
            assert_eq!(
                R2Profile::select(true, &classes, &over, &[]),
                R2Profile::Pair
            );
            R2Profile::Pair.admits(&classes, &over, &[]).unwrap();
        }
        assert_eq!(
            R2Profile::select(true, &classes[..5], &cols[..5], &[]),
            R2Profile::Pair
        );
        assert!(!R2Profile::select(false, &classes, &cols, &[]).is_pair());
    }

    /// Selection: a pair statement takes the pair profile whatever its shape (one the pair caps
    /// refuse too: its rules then refuse it by name); a one-machine statement never takes it, even
    /// one only the pair caps would admit.
    #[test]
    fn a_pair_statement_selects_the_pair_profile_and_only_it_does() {
        let classes = vec![Some('F'); 4];
        let fits = vec![vec![3_000], vec![3_000], vec![3_000], vec![1_000]];
        let wide = vec![vec![9_000], vec![3_000], vec![3_000], vec![1_000]];
        let huge = vec![vec![20_000], vec![3_000], vec![3_000], vec![1_000]];
        assert_ne!(
            R2Profile::select(false, &classes, &wide, &[]),
            R2Profile::Pair
        );
        assert_eq!(
            R2Profile::select(false, &classes, &wide, &[]),
            R2Profile::Tight
        );
        for cols in [&fits, &wide, &huge] {
            assert_eq!(
                R2Profile::select(true, &classes, cols, &[]),
                R2Profile::Pair
            );
        }
        assert!(
            R2Profile::Pair.admits(&classes, &wide, &[]).is_ok(),
            "9,000 <= 10,240"
        );
        assert!(
            R2Profile::Pair.admits(&classes, &huge, &[]).is_err(),
            "20,000 > 10,240"
        );
    }
}
