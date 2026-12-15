//! Route 2 (cut 2, PoC): the typed bodies' per-position staircase. A typed group's phase C lays a
//! body out for every slot of its class list (84 for F); a census statement fills 1 to 49 of them,
//! and which kinds depends on the group's position among its class's groups. The staircase keeps,
//! per (class, the class's group count in the tuple, the group's rank among them), the census
//! maximum of each kind's tables (the first that many records of the kind's run, where the slot
//! plan puts a group's tables): bodies are emitted for those records only. ENTRY DATA, a function
//! of the tuple's class string alone (never of the block): every statement of the tuple gets the
//! same program. A statement with a table on a record past the staircase is refused by name, by
//! the fixed route's admission and the leaf's plan alike (its descriptor still binds every record
//! of the class list, the dropped ones absent); it proves on today's chain.
//!
//! DERIVED from the census of the 51 v0.3.1 statements (`route2_stair_tests::route2_stair_census`)
//! where a cell holds 5 samples or more (3 and 4 F groups, 1 and 2 W groups): the tables below are
//! the census maxima; a kind keeps `ceil(1.25·max)` records, at most its run (the lead's margin, as
//! D7's tight F column caps); every other cell keeps the whole class list. An F group keeps its
//! whole LOCAL_BYTES run and at least one KECCAK_RND record whatever the census (its speculative
//! local argue's units are KECCAK_RND x n, n >= 1, then LOCAL_BYTES: D12.3).

use crate::block_whir::slot_plan::class_list;

type Caps = &'static [(&'static str, usize)];

const F3: [Caps; 3] = [
    &[
        ("COPY_W", 3),
        ("CPU", 5),
        ("KECCAK_RND", 3),
        ("LOCAL_BYTES", 1),
        ("LT", 1),
        ("MEMW_W", 3),
        ("MEM_LOAD8", 5),
        ("MEM_LOADW", 1),
        ("MEM_STORE8", 3),
        ("SHIFT", 2),
    ],
    &[
        ("ARITH256", 1),
        ("ARITH256_DIV", 1),
        ("BN254", 1),
        ("BRANCH", 3),
        ("BSWAP64", 1),
        ("BYTEWISE", 3),
        ("COPY_W", 2),
        ("CPU", 2),
        ("CPU32", 1),
        ("DVRM", 1),
        ("ECDAS", 1),
        ("ECDAS_BN254", 1),
        ("ECREC_W", 1),
        ("EQ", 3),
        ("FP254", 1),
        ("FP2_254", 1),
        ("FP2_381", 1),
        ("FP381", 1),
        ("JUMPDEST", 1),
        ("JUMPDEST_STEP", 1),
        ("KECCAK_RND", 2),
        ("KECCAK_W", 1),
        ("LOCAL_BYTES", 1),
        ("LT", 1),
        ("MEMW_R", 1),
        ("MEMW_W", 1),
        ("MEM_LOAD2W", 1),
        ("MEM_LOAD8", 1),
        ("MEM_LOADW", 1),
        ("MEM_STORE2W", 1),
        ("MEM_STORE8", 1),
        ("MEM_STOREW", 1),
        ("MUL", 1),
        ("SHA256", 1),
        ("SHA256_ROUND", 1),
        ("SHA256_SCHEDULE", 1),
        ("SHIFT", 1),
    ],
    &[
        ("ARITH256", 1),
        ("ARITH256_DIV", 1),
        ("BN254", 1),
        ("BRANCH", 3),
        ("BSWAP64", 1),
        ("BYTEWISE", 3),
        ("CPU", 1),
        ("CPU32", 1),
        ("DVRM", 1),
        ("ECDAS", 3),
        ("ECDAS_BN254", 1),
        ("EQ", 3),
        ("FP254", 1),
        ("FP2_254", 1),
        ("FP2_381", 1),
        ("FP381", 1),
        ("JUMPDEST", 1),
        ("JUMPDEST_STEP", 1),
        ("LT", 1),
        ("MEMW_R", 1),
        ("MEMW_W", 1),
        ("MEM_LOAD2W", 1),
        ("MEM_LOAD8", 1),
        ("MEM_LOADW", 1),
        ("MEM_STORE2W", 1),
        ("MEM_STORE8", 1),
        ("MEM_STOREW", 1),
        ("MUL", 1),
        ("SHA256", 1),
        ("SHA256_ROUND", 1),
        ("SHA256_SCHEDULE", 1),
        ("SHIFT", 1),
    ],
];

const F4: [Caps; 4] = [
    &[
        ("COPY_W", 2),
        ("CPU", 5),
        ("KECCAK_RND", 2),
        ("LOCAL_BYTES", 1),
        ("LT", 1),
        ("MEMW_R", 1),
        ("MEMW_W", 3),
        ("MEM_LOAD8", 5),
        ("MEM_LOADW", 1),
        ("MEM_STORE8", 3),
        ("SHIFT", 2),
    ],
    &[
        ("BRANCH", 4),
        ("BYTEWISE", 3),
        ("COPY_W", 3),
        ("CPU", 3),
        ("DVRM", 1),
        ("ECREC_W", 1),
        ("EQ", 4),
        ("KECCAK_RND", 3),
        ("KECCAK_W", 1),
        ("LOCAL_BYTES", 1),
        ("LT", 1),
        ("MEMW_R", 1),
        ("MUL", 1),
        ("SHIFT", 1),
    ],
    &[
        ("ARITH256", 1),
        ("ARITH256_DIV", 1),
        ("BN254", 1),
        ("BRANCH", 4),
        ("BSWAP64", 1),
        ("BYTEWISE", 4),
        ("COPY_W", 2),
        ("CPU", 1),
        ("CPU32", 1),
        ("DVRM", 1),
        ("ECDAS", 2),
        ("ECDAS_BN254", 1),
        ("ECREC_W", 1),
        ("EQ", 4),
        ("FP254", 1),
        ("FP2_254", 1),
        ("FP2_381", 1),
        ("FP381", 1),
        ("JUMPDEST", 1),
        ("JUMPDEST_STEP", 1),
        ("KECCAK_RND", 1),
        ("KECCAK_W", 1),
        ("LOCAL_BYTES", 1),
        ("LT", 1),
        ("MEMW_R", 1),
        ("MEMW_W", 1),
        ("MEM_LOAD2W", 1),
        ("MEM_LOAD8", 1),
        ("MEM_LOADW", 1),
        ("MEM_STORE2W", 1),
        ("MEM_STORE8", 1),
        ("MEM_STOREW", 1),
        ("MUL", 1),
        ("SHA256", 1),
        ("SHA256_ROUND", 1),
        ("SHA256_SCHEDULE", 1),
        ("SHIFT", 2),
    ],
    &[
        ("ARITH256", 1),
        ("ARITH256_DIV", 1),
        ("BN254", 1),
        ("BSWAP64", 1),
        ("BYTEWISE", 3),
        ("CPU32", 1),
        ("ECDAS", 4),
        ("ECDAS_BN254", 1),
        ("EQ", 1),
        ("FP254", 1),
        ("FP2_254", 1),
        ("FP2_381", 1),
        ("FP381", 1),
        ("JUMPDEST", 1),
        ("JUMPDEST_STEP", 1),
        ("MEMW_W", 1),
        ("MEM_LOAD2W", 1),
        ("MEM_LOAD8", 1),
        ("MEM_LOADW", 1),
        ("MEM_STORE2W", 1),
        ("MEM_STORE8", 1),
        ("MEM_STOREW", 1),
        ("SHA256", 1),
        ("SHA256_ROUND", 1),
        ("SHA256_SCHEDULE", 1),
    ],
];

const W1: [Caps; 1] = [&[
    ("LT", 1),
    ("MEMW_W", 3),
    ("MEM_LOAD8", 5),
    ("MEM_LOADW", 1),
    ("MEM_STORE8", 3),
    ("SHIFT", 2),
]];

const W2_ANY: Caps = &[
    ("LT", 1),
    ("MEMW_R", 1),
    ("MEMW_W", 6),
    ("MEM_LOAD8", 5),
    ("MEM_LOADW", 1),
    ("MEM_STORE8", 3),
    ("SHIFT", 2),
];

/// A census maximum with the staircase's margin: `ceil(1.25·max)`.
pub(crate) fn margin(max: usize) -> usize {
    (5 * max).div_ceil(4)
}

/// The staircase's per-kind census maxima of the group at `rank` among the tuple's `n` groups of `class`;
/// `None`: the whole class list.
pub(crate) fn body_caps(class: char, n: usize, rank: usize) -> Option<Caps> {
    match (class, n) {
        ('F', 3) => F3.get(rank).copied(),
        ('F', 4) => F4.get(rank).copied(),
        ('W', 1) => W1.get(rank).copied(),
        ('W', 2) if rank < 2 => Some(W2_ANY),
        _ => None,
    }
}

/// How many of a kind's `slots` records the group at `rank` among the tuple's `n` groups of `class`
/// keeps: `ceil(1.25·census max)`, at most `slots`; all of them off the staircase.
pub(crate) fn kind_keep(class: char, n: usize, rank: usize, kind: &str, slots: usize) -> usize {
    let Some(caps) = body_caps(class, n, rank) else {
        return slots;
    };
    let census = caps
        .iter()
        .find(|c| c.0 == kind)
        .map_or(0, |c| margin(c.1));
    match (class, kind) {
        // The speculative local argue's units (D12.3): KECCAK_RND x n (n >= 1) then the
        // LOCAL_BYTES closer, in every local-capable (F) group.
        ('F', "LOCAL_BYTES") => slots,
        ('F', "KECCAK_RND") => census.max(1).min(slots),
        _ => census.min(slots),
    }
}

/// The records of group `g`'s class range (`range`, B1's kind-major records) that its typed bodies
/// lay out: for each kind's run of the class list, its first `min(run, cap)` records (the whole
/// range off the staircase). A function of the tuple's class string (`classes`) and `g`.
pub(crate) fn stair_records(
    classes: &str,
    g: usize,
    range: std::ops::Range<usize>,
) -> Result<Vec<usize>, String> {
    let chars: Vec<char> = classes.chars().collect();
    let class = *chars
        .get(g)
        .ok_or_else(|| format!("route 2: group {g} past the tuple {classes:?}"))?;
    let n = chars.iter().filter(|&&c| c == class).count();
    let rank = chars[..g].iter().filter(|&&c| c == class).count();
    let list = class_list(class);
    let full: usize = list.iter().map(|l| l.1).sum();
    if full != range.len() {
        return Err(format!(
            "route 2: group {g}: a {class} range of {} records for a list of {full}",
            range.len()
        ));
    }
    let mut out = Vec::new();
    let mut at = range.start;
    for (kind, slots) in list {
        let keep = kind_keep(class, n, rank, kind, slots);
        out.extend(at..at + keep);
        at += slots;
    }
    Ok(out)
}

/// The staircase's admission rule: every group's member records (`member_slots`, the slot
/// schedule's) lie on its staircase records, by name otherwise (the statement proves on today's
/// chain). A completeness rule of the fixed route; the dropped records stay in the descriptor,
/// absent.
pub(crate) fn check_body_staircase(
    classes: &str,
    member_slots: &[Vec<usize>],
) -> Result<(), String> {
    for (g, records) in member_slots.iter().enumerate() {
        let range = super::route2_routing::group_slots(classes, g)?;
        let kept = stair_records(classes, g, range.clone())?;
        if let Some(r) = records.iter().find(|r| kept.binary_search(r).is_err()) {
            let class = classes.chars().nth(g).unwrap_or('?');
            return Err(format!(
                "route 2 refuses the statement: group {g} class {class} has a table on record {} \
                 past the typed-body staircase (records kept {} of {})",
                r - range.start,
                kept.len(),
                range.len()
            ));
        }
    }
    Ok(())
}
