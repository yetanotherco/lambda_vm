use super::{Key, PackPlan, StreamTable};

#[test]
fn prepared_run_stays_canonical_at_every_leftover_fill() {
    use crate::tables::trace_builder::{hand_on_order_first, prepared_handout};

    let cap = multilinear::whir_chain::StackVars::new(27).expect("a cap");
    let pages = [3, 4, 5, 6, 7, 8, 9];
    let mut first = Vec::new();
    let prepared = prepared_handout(&mut first, &pages, &[1, 3, 5], 1, true, true);
    let order = hand_on_order_first(10, &first, Some(0));
    let shapes = [
        (8, 20),
        (6, 20),
        (2, 20),
        (4, 26),
        (8, 15),
        (4, 26),
        (8, 15),
        (4, 26),
        (8, 15),
        (4, 26),
    ];
    let prepared = super::PreparedRun {
        first: first[prepared.start],
        tables: first[prepared.clone()].to_vec(),
        shapes: first[prepared].iter().map(|&i| shapes[i]).collect(),
    };
    for fill in 0..=4 * 512 {
        let mut plan = PackPlan::new(cap, 4, 16, true, true);
        if fill > 0 {
            plan.place(Key::Air(10), (fill, 18), false)
                .expect("leftover fill");
        }
        plan.reserve_prepared(&prepared)
            .expect("the prepared run fits");
        for &i in &order {
            plan.place(Key::Air(i), shapes[i], false).expect("placed");
        }
        let groups =
            super::group_indices(plan.finish().expect("finished"), &Default::default(), 11)
                .expect("AIR indices");
        assert!(
            super::canonical_prepared(&groups, &[4, 6, 8, 1]),
            "fill {fill}/512 polynomials: {groups:?}"
        );
    }
}

/// A run of tables as they reach the packer: streamed chunks
/// (KECCAK_RND's and another family's) first, then the rest's tables; a
/// table's shape and whether it sends locally from a simple generator.
fn run(seed: u64, n: usize) -> Vec<(Key, (usize, usize), bool)> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let streamed = n / 3;
    (0..n)
        .map(|i| {
            let r = next();
            let shape = (1 + (r % 40) as usize, 4 + (r >> 8) as usize % 7);
            let local = (r >> 20) % 3 == 0;
            let key = if i < streamed {
                match r % 2 {
                    0 => Key::Streamed(StreamTable::KeccakRnd, i),
                    _ => Key::Streamed(StreamTable::Cpu, i),
                }
            } else {
                Key::Air(i)
            };
            (key, shape, local)
        })
        .collect()
}

fn plan(own: bool, local: bool, max_groups: usize) -> PackPlan {
    let cap = multilinear::whir_chain::StackVars::new(12).expect("a cap");
    PackPlan::new(cap, 6, max_groups, local, own)
}

fn label(key: &Key) -> String {
    match key {
        Key::Streamed(t, i) => format!("{t:?}{i}"),
        Key::Air(i) => format!("A{i}"),
        Key::Local(j) => format!("L{j}"),
    }
}

fn groups(keys: &[Vec<Key>]) -> Vec<Vec<String>> {
    keys.iter().map(|g| g.iter().map(label).collect()).collect()
}

/// ★ The plan is a function of the run: a clone taken after any prefix
/// and fed the rest gives the whole run's groups; every table lands in
/// exactly one group, in order within the main and own groups; each group
/// with a local sender ends with its LOCAL_BYTES key, numbered in closing
/// order; KECCAK_RND's own chunks never share a group with another table;
/// and a group past the most is refused.
#[test]
fn the_pack_plan_is_a_function_of_the_run() {
    for seed in 0..30u64 {
        let tables = run(seed, 10 + (seed as usize % 40));
        for (own, local) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut whole = plan(own, local, usize::MAX);
            for &(key, shape, sends) in &tables {
                whole.place(key, shape, sends && local).expect("placed");
            }
            let want = whole.clone().finish().expect("finished");
            for cut in [0, 1, tables.len() / 2, tables.len()] {
                let mut head = plan(own, local, usize::MAX);
                for &(key, shape, sends) in &tables[..cut] {
                    head.place(key, shape, sends && local).expect("placed");
                }
                let mut tail = head.clone();
                for &(key, shape, sends) in &tables[cut..] {
                    tail.place(key, shape, sends && local).expect("placed");
                }
                assert_eq!(
                    groups(&tail.finish().expect("finished")),
                    groups(&want),
                    "seed {seed} own {own} local {local} cut {cut}"
                );
            }
            let flat: Vec<String> = want
                .iter()
                .flatten()
                .filter(|k| !matches!(k, Key::Local(_)))
                .map(label)
                .collect();
            assert_eq!(flat.len(), tables.len(), "seed {seed}: every table once");
            let mut seen = std::collections::HashSet::new();
            assert!(flat.iter().all(|k| seen.insert(k.clone())), "seed {seed}");
            let locals: Vec<usize> = want
                .iter()
                .flat_map(|g| {
                    g.iter().enumerate().filter_map(move |(at, k)| match k {
                        Key::Local(j) => {
                            assert_eq!(at + 1, g.len(), "LOCAL_BYTES closes its group");
                            Some(*j)
                        }
                        _ => None,
                    })
                })
                .collect();
            assert_eq!(locals, (0..locals.len()).collect::<Vec<_>>());
            assert!(
                local || locals.is_empty(),
                "no local lookups, no LOCAL_BYTES"
            );
            if own {
                for g in &want {
                    let own_keys = g
                        .iter()
                        .filter(|k| matches!(k, Key::Streamed(StreamTable::KeccakRnd, _)))
                        .count();
                    let others = g
                        .iter()
                        .filter(|k| {
                            !matches!(k, Key::Streamed(StreamTable::KeccakRnd, _) | Key::Local(_))
                        })
                        .count();
                    assert!(
                        own_keys == 0 || others == 0,
                        "seed {seed}: {:?}",
                        groups(std::slice::from_ref(g))
                    );
                }
            }
            if want.len() > 1 {
                let mut few = plan(own, local, want.len() - 1);
                let refused = tables
                    .iter()
                    .try_for_each(|&(key, shape, sends)| few.place(key, shape, sends && local))
                    .and_then(|()| few.finish().map(|_| ()));
                assert!(refused.is_err(), "seed {seed}: one group past the most");
            }
        }
    }
}

/// A local sender outside the format's local lookups is refused, as the
/// packer refuses it.
#[test]
fn a_local_sender_without_local_lookups_is_refused() {
    let mut p = plan(false, false, usize::MAX);
    assert!(p.place(Key::Air(0), (3, 5), true).is_err());
}
