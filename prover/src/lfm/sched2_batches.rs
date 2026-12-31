//! Level 1 of a program with more leaves than a walk may hold ([`MOST_LEAVES`]), derived in batches of
//! consecutive groups: a batch's records, items and pages are made, used and dropped before the next
//! batch's, so the memory follows a batch (and the largest group), not the program.
//!
//! A page's row follows from the sizes of every page of its chip, and the front's selects from what
//! every later part reads, so nothing can be evaluated before the whole program was walked once. The
//! groups are therefore walked twice:
//! * [`first_sweep`] gives the rows by chip (level 1's shape), how many pages of each size there are,
//!   where each batch starts, and the front and the tail;
//! * [`Swept::again`] derives each batch again, in program order, and hands it on to be evaluated.
//!
//! Both derive a batch by the functions a whole walk takes ([`walk_parts`], [`units::v2_of`],
//! [`items::verifier_v3`]) and make every check it makes. What the first sweep told of a group to the
//! rest of the program ([`edge`]) is held to the second's.

use super::super::PageCounts;
use super::super::verify::ReleaseKey;
use super::*;
use crate::lfm::verifier_key::VerifyMemory;

/// The most leaves a walk holds at once, when the verifier's memory is left to it
/// ([`VerifyMemory::Auto`]): half as many again as the largest of 224 blocks of mainnet (6.67 M), so that
/// a block is walked once.
pub(crate) const MOST_LEAVES: usize = 10_000_000;

/// The leaves of a batch, about: at least this many, and enough for each thread to have some groups.
const BATCH_LEAVES: usize = 1 << 20;
const BATCH_LEAVES_A_THREAD: usize = 1 << 16;

/// A group's leaves, at the least of what blocks and heavy runs have on average (36 to 120 thousand),
/// and a table's, under what statements of thousands of small tables have (1,700 to 2,850).
const LEAVES_A_GROUP: usize = 30_000;
const LEAST_LEAVES_A_TABLE: usize = 1_500;

/// The most groups of a batch: a walk makes the key of every group it may take.
const BATCH_GROUPS: usize = 128;

/// How a program is walked: which way, never the verdict.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    /// The most leaves a walk holds at once.
    pub(crate) most: usize,
    /// Whether a whole walk is begun, to be given up past `most`; not where the groups or their tables are
    /// sure enough to have more.
    pub(crate) begin_whole: bool,
    /// About how many leaves a batch has.
    pub(crate) batch: usize,
}

/// [`Limits`] of a walk of `of` on `workers` threads. A range file's leaves are derived beside each other:
/// they share the most. The plan says what the verifier may take ([`VerifyMemory`]). The full check holds a
/// whole walk to the full emission's, so it takes one unless batches are asked for ([`VerifyMemory::Low`]);
/// level 1's columns are held to the whole program's either way.
pub(crate) fn limits(plan: &WhirBlockPlan, of: PartsOf, workers: usize) -> Result<Limits, String> {
    #[cfg(test)]
    if let Some(given) = *FOR_TEST.lock().unwrap() {
        return Ok(given);
    }
    let (most, batch) = match plan.memory {
        VerifyMemory::Low => (BATCH_LEAVES, BATCH_LEAVES),
        _ if items::full_check() => (usize::MAX, 0),
        VerifyMemory::OnePass => (usize::MAX, 0),
        VerifyMemory::Auto => {
            let a_thread = workers.saturating_mul(BATCH_LEAVES_A_THREAD);
            (MOST_LEAVES, BATCH_LEAVES.max(a_thread))
        }
    };
    let most = match of {
        PartsOf::Closed => most,
        _ => most / plan.partition().num_leaves().max(1),
    };
    let groups = plan.s2_groups_of(of)?;
    let tables: usize = groups.iter().map(|&g| plan.tables_of_group(g)).sum();
    let least = (groups.len() * LEAVES_A_GROUP).max(tables * LEAST_LEAVES_A_TABLE);
    Ok(Limits {
        most,
        begin_whole: least <= most,
        batch,
    })
}

/// Tests: [`limits`] of this process.
#[cfg(test)]
pub(crate) static FOR_TEST: Mutex<Option<Limits>> = Mutex::new(None);

/// The derivations of a range file's leaves beside each other hold one batch among them.
///
/// The guard is held across parallel work, which is safe on a thread outside the pool alone: a pool's
/// thread that waits for its parallel work may take up another derivation, and wait here for itself. The
/// leaves derive on threads of their own (`cluster_levels::check_range_compression`). On a pool's thread
/// nothing is held, which costs memory and never a verdict.
fn alone(of: PartsOf) -> Option<std::sync::MutexGuard<'static, ()>> {
    static BATCH: Mutex<()> = Mutex::new(());
    (!matches!(of, PartsOf::Closed) && rayon::current_thread_index().is_none()).then(|| {
        BATCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    })
}

/// Gives the pages of what was dropped back: the next batch's allocations, on other threads, would not
/// take them, and would come on top.
fn give_back() {
    let _ = crate::alloc_purge::purge_now();
}

/// A stretch of the program: its units and its items.
pub(crate) struct Stretch {
    pub(crate) v2: units::V2,
    pub(crate) v3: items::V3,
}

/// A batch: its groups `from..to`, where the first starts.
struct Batch {
    from: usize,
    to: usize,
    at: Bases,
}

/// What [`first_sweep`] found.
pub(crate) struct Swept {
    front: Stretch,
    tail: Stretch,
    batches: Vec<Batch>,
    /// Each group's [`edge`].
    edges: Vec<[u8; 32]>,
    /// Where the tail starts, and the addresses it reads below itself.
    end: Bases,
    tail_reads: Vec<u64>,
    /// Level 1's leaves, its rows and its pages by chip.
    pub(crate) leaves: usize,
    pub(crate) totals: [usize; NUM_CHIPS],
    pub(crate) pages: [PageCounts; NUM_CHIPS],
}

/// A walk's bodies and their facts.
type Bodies = (RomMap, FactsMap);

/// [`first_sweep`]'s result, with the templates [`EntryWalk::missing`] and [`EntryWalk::local`] are of a
/// whole walk. No sweep: a template is missing.
pub(crate) struct First {
    pub(crate) swept: Option<Swept>,
    pub(crate) missing: Vec<u128>,
    pub(crate) local: Option<Bodies>,
}

/// What a group tells the rest of the program: its sizes, its leaves, the addresses of its bus outputs
/// and the front's cells it reads.
fn edge(g: &GroupPart, front_end: u64) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let mut word = |x: u64| {
        h.update(&x.to_le_bytes());
    };
    [g.f, g.b3, g.b2, g.rec.addrs, g.rec.b3, g.rec.b2]
        .into_iter()
        .for_each(&mut word);
    word(g.leaves() as u64);
    word(g.rec.outputs.len() as u64);
    for &(n, d) in &g.rec.outputs {
        word(n);
        word(d);
    }
    front_reads_of(&g.rec, &g.args, front_end).for_each(word);
    *h.finalize().as_bytes()
}

/// One walk's fixed inputs.
pub(crate) struct Walker<'a> {
    ctx: &'a Ctx<'a>,
    plan: &'a WhirBlockPlan,
    of: PartsOf,
    workers: usize,
    preps: &'a units::PrepCache,
    /// The K / C bundle of the walk's context, whose closed items a batch may take.
    shipped: Option<&'static crate::lfm::kc_bundle::KcBundle>,
}

impl<'a> Walker<'a> {
    pub(crate) fn new(
        ctx: &'a Ctx<'a>,
        plan: &'a WhirBlockPlan,
        of: PartsOf,
        preps: &'a units::PrepCache,
    ) -> Self {
        #[cfg(feature = "parallel")]
        let shipped = ctx.kc.bundle();
        #[cfg(not(feature = "parallel"))]
        let shipped = None;
        Self {
            ctx,
            plan,
            of,
            workers: rayon::current_num_threads(),
            preps,
            shipped,
        }
    }

    fn span(&self, st: &mut Stats, span: Span<'_>) -> Result<WalkParts, String> {
        walk_of_pass(self.ctx, self.plan, self.of, self.workers, st, span)
    }

    /// `parts`, which hold the groups `groups`, with their units and their items under the bodies `with`.
    fn stretch(
        &self,
        parts: WalkParts,
        groups: std::ops::Range<usize>,
        (rom, facts): (&RomMap, &FactsMap),
    ) -> Result<Stretch, String> {
        let paged = super::super::L1_ORDER_VERSION != 3;
        let mut v2 = units::v2_of(&parts, rom, facts, self.preps, paged)?;
        v2.parts = Some(parts);
        let at = (self.of, groups);
        let table = self.ctx.table;
        let (v3, _) =
            items::verifier_v3(self.plan, at, table, &v2, rom, self.workers, self.shipped)?;
        Ok(Stretch { v2, v3 })
    }
}

/// The bodies a sweep takes from its own derivation, and what it counts.
struct Counting<'a> {
    release: &'a std::collections::HashSet<u128>,
    held: (&'a RomMap, &'a FactsMap),
    local: Option<Bodies>,
    leaves: usize,
    totals: [usize; NUM_CHIPS],
    pages: [PageCounts; NUM_CHIPS],
}

impl Counting<'_> {
    fn bodies(&self) -> (&RomMap, &FactsMap) {
        self.local.as_ref().map_or(self.held, |(r, f)| (r, f))
    }

    /// [`local_bodies`] of a stretch, added to those of the stretches before. The templates still
    /// missing: a record that names one the release lacks is in the stretch that uses it, so none is
    /// missed for being looked at a stretch at a time.
    fn take_bodies(&mut self, ctx: &Ctx<'_>, parts: &WalkParts) -> Vec<u128> {
        let mut lacking: IdMap<u128, ()> = IdMap::default();
        units::bodies_of(parts, |h| {
            if !self.release.contains(&h) {
                lacking.insert(h, ());
            }
        });
        let mut lacking: Vec<u128> = lacking.into_keys().collect();
        lacking.sort_unstable();
        let (more, missing) = local_bodies(ctx.rom, parts, lacking, self.bodies());
        if more.is_some() {
            self.local = more;
        }
        missing
    }

    fn count(&mut self, s: &Stretch) -> Result<(), String> {
        let rows = s.v2.totals()?;
        for (t, n) in self.totals.iter_mut().zip(rows) {
            *t = t
                .checked_add(n)
                .ok_or("design B verify: level 1's rows overflow")?;
        }
        self.leaves += s.v2.leaves;
        let layout = s.v3.layout();
        for (c, pages) in self.pages.iter_mut().enumerate() {
            super::super::count_pages(&layout, c, pages);
        }
        Ok(())
    }
}

/// ★ The first sweep: every group walked in batches of about `leaves` leaves, each batch's items made and
/// checked as a whole walk's are ([`items::verifier_v3`]), counted and dropped; then the front and the
/// tail. `release` and `held` as [`schedule_entries`]' `release` and `units_with`.
pub(crate) fn first_sweep(
    w: &Walker<'_>,
    release: &std::collections::HashSet<u128>,
    held: (&RomMap, &FactsMap),
    leaves: usize,
    st: &mut Stats,
) -> Result<First, String> {
    let n = w.plan.s2_groups_of(w.of)?.len();
    let mut count = Counting {
        release,
        held,
        local: None,
        leaves: 0,
        totals: [0; NUM_CHIPS],
        pages: [[0; 64]; NUM_CHIPS],
    };
    let refused = |missing| First {
        swept: None,
        missing,
        local: None,
    };
    let mut batches: Vec<Batch> = Vec::new();
    let mut edges = Vec::with_capacity(n);
    let mut outputs: Vec<(u64, u64)> = Vec::new();
    let mut reads: std::collections::HashSet<u64> = Default::default();
    let mut at: Option<Bases> = None;
    let mut from = 0;
    while from < n {
        let _alone = alone(w.of);
        give_back();
        let span = Span::Groups {
            from,
            to: None,
            most: BATCH_GROUPS,
            leaves,
            at,
        };
        let parts = w.span(st, span)?;
        // A report's, and a third of a megabyte a group.
        st.keys.clear();
        let to = from + parts.groups.len();
        let first = parts.groups.first().ok_or("a batch of no group")?;
        batches.push(Batch {
            from,
            to,
            at: (first.f, first.b3, first.b2),
        });
        for g in &parts.groups {
            edges.push(edge(g, parts.front_end));
            let out = |x: u64| {
                g.f.checked_add(x)
                    .ok_or("a group's output leaves [0, 2^64)")
            };
            for &(n, d) in &g.rec.outputs {
                outputs.push((out(n)?, out(d)?));
            }
            reads.extend(front_reads_of(&g.rec, &g.args, parts.front_end));
        }
        at = Some(parts.end);
        let missing = count.take_bodies(w.ctx, &parts);
        if !missing.is_empty() {
            return Ok(refused(missing));
        }
        count.count(&w.stretch(parts, from..to, count.bodies())?)?;
        from = to;
    }
    let end = at.ok_or("a program of no group in batches")?;
    let mut front = w.span(
        st,
        Span::Ends {
            at: end,
            outputs: &outputs,
            reads: &reads,
        },
    )?;
    let missing = count.take_bodies(w.ctx, &front);
    if !missing.is_empty() {
        return Ok(refused(missing));
    }
    let tail_reads = std::mem::take(&mut front.tail_reads);
    let tail = WalkParts {
        front: Flat::default(),
        groups: Vec::new(),
        tail: std::mem::take(&mut front.tail),
        front_end: front.front_end,
        absolute: Arc::clone(&front.absolute),
        keys: Vec::new(),
        end,
        tail_reads: Vec::new(),
    };
    let front = w.stretch(front, 0..0, count.bodies())?;
    count.count(&front)?;
    let tail = w.stretch(tail, n..n, count.bodies())?;
    count.count(&tail)?;
    st.leaves += count.leaves;
    Ok(First {
        swept: Some(Swept {
            front,
            tail,
            batches,
            edges,
            end,
            tail_reads,
            leaves: count.leaves,
            totals: count.totals,
            pages: count.pages,
        }),
        missing: Vec::new(),
        local: count.local,
    })
}

impl Swept {
    /// How many batches the groups are walked in.
    pub(crate) fn batches(&self) -> usize {
        self.batches.len()
    }

    /// ★ The second sweep: the front, every batch derived again and the tail, in program order, each
    /// handed to `each` after its checks: the memory premises after the writes of the stretches before
    /// it, every group's [`edge`] the first sweep's, no select output the tail reads decided unread.
    /// `key` holds every body the first sweep used. Returns the reads checked one by one.
    pub(crate) fn again(
        &self,
        w: &Walker<'_>,
        key: &ReleaseKey,
        mut each: impl FnMut(&Stretch) -> Result<(), String>,
    ) -> Result<usize, String> {
        let (mut progs, mut end) = (Vec::new(), 0u64);
        let mut one_by_one = 0;
        let mut hand_on = |s: &Stretch| {
            one_by_one += units::check_premises_after(key, &s.v2, &mut progs, &mut end)?;
            each(s)
        };
        hand_on(&self.front)?;
        for (k, b) in self.batches.iter().enumerate() {
            let _alone = alone(w.of);
            give_back();
            let span = Span::Groups {
                from: b.from,
                to: Some(b.to),
                most: usize::MAX,
                leaves: 0,
                at: Some(b.at),
            };
            let of = |e: String| format!("groups {}..{}: {e}", b.from, b.to);
            let parts = w.span(&mut Stats::default(), span).map_err(of)?;
            let after = self.batches.get(k + 1).map_or(self.end, |b| b.at);
            let edges = parts.groups.iter().map(|g| edge(g, parts.front_end));
            if parts.end != after || !edges.eq(self.edges[b.from..b.to].iter().copied()) {
                return Err(of(
                    "walked again, they are not what they were: refused".into()
                ));
            }
            for (i, g) in (b.from..).zip(&parts.groups) {
                tail_reads_no_unread(self.tail_reads.iter().copied(), i, g.f, &g.rec)?;
            }
            let bodies = (&key.rom, &key.facts);
            let s = w.stretch(parts, b.from..b.to, bodies).map_err(of)?;
            hand_on(&s).map_err(of)?;
        }
        hand_on(&self.tail)?;
        Ok(one_by_one)
    }
}

/// Tests: changes of what the first sweep told, one a batch at least, each with words of the refusal the
/// second gives it.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) const CHANGES: [(&str, fn(&mut Swept), &str); 6] = [
    (
        "a group's sizes, outputs or reads",
        |s| s.edges.last_mut().unwrap()[0] ^= 1,
        "they are not what they were",
    ),
    (
        "where a batch starts",
        |s| s.batches[1].at.0 += 1,
        "they are not what they were",
    ),
    (
        "where the tail starts",
        |s| s.end.1 += 1,
        "they are not what they were",
    ),
    (
        "the tail reads every address of the groups",
        |s| s.tail_reads = (s.batches[0].at.0..s.end.0).collect(),
        "decided unread",
    ),
    (
        "a page more",
        |s| s.pages[super::super::compiler::chip::MUX][63] += 1,
        "not those its layout was made for",
    ),
    (
        "the front does not write a cell",
        |s| {
            let v = &mut s.front.v2;
            v.entries.remove(0);
            v.n_front -= 1;
        },
        "before it writes",
    ),
];
