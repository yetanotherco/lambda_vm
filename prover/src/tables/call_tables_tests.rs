//! The call tables' statement rule (`crate::call_tables`): the kinds and their
//! ids, the verifier's reading of a stated list (one test a refusal), the
//! encoding's canonical form (round trip and a reader fuzz), the rules between
//! kinds, the frame's refusals (a kind's tables found by their names among
//! them), and the census's timestamp bound on a chip's word messages.

use stark::lookup::{BusInteraction, BusValue, LinearTerm, Packing};

use super::types::BusId;
use super::word_memory_tests::{
    CPU_WORD_TABLES, census_table, chip_free_counts, frame_of, words_statement,
};
use crate::block_whir::{self, OwnedBlockStatement};
use crate::call_tables::{
    CALL_TABLES_UNCHECKED, CALL_TABLES_WORD, CallTable, KIND_RELATIONS, KindRelation,
    STAND_IN_NAME, StandInName, bus_interactions_of, call_tables_of, check_kind_relations,
    parse_statement_bytes, parse_statement_words, stated_pairs, statement_bytes, statement_words,
};

/// The word memory format the frame tests read, one table a page.
fn words_format() -> block_whir::BlockFormat {
    block_whir::BlockFormat::pinned().with_page_run(0)
}

/// `body` with the landed rule taken out (the control mutant).
fn unchecked<T>(body: impl FnOnce() -> T) -> T {
    CALL_TABLES_UNCHECKED.with(|c| c.set(true));
    let out = body();
    CALL_TABLES_UNCHECKED.with(|c| c.set(false));
    out
}

/// `statement` stating one table of each of `kinds`, at 2^2 rows or its fixed
/// height, after every other table. Each table has its own group.
fn with_kinds(statement: &OwnedBlockStatement, kinds: &[CallTable]) -> OwnedBlockStatement {
    let mut stated = statement.clone();
    stated.call_tables = kinds.iter().map(|k| [k.id(), 1]).collect();
    for &kind in kinds {
        let at = stated.table_num_vars.len() as u32;
        let height = match kind {
            CallTable::Sha256K => crate::tables::sha256_k::NUM_ROWS.trailing_zeros() as u8,
            CallTable::JumpdestStep => {
                crate::tables::jumpdest_step::NUM_ROWS.trailing_zeros() as u8
            }
            _ => 2,
        };
        stated.table_num_vars.push(height);
        stated.groups.push(vec![at]);
    }
    stated
}

/// `kind` and the kinds a rule between kinds makes it come with
/// ([`KIND_RELATIONS`]), in increasing order: what a list naming `kind`
/// must name to be taken.
fn with_partners(kind: CallTable) -> Vec<CallTable> {
    let mut kinds = vec![kind];
    for relation in KIND_RELATIONS {
        match *relation {
            KindRelation::OneWhenAny { table, of } if kind == table || kind == of => {
                kinds.extend([table, of]);
            }
            KindRelation::Needs { table, needs } if kind == table => kinds.push(needs),
            KindRelation::SomeWhenAny { table, of } if kind == table || kind == of => {
                kinds.extend([table, of]);
            }
            _ => {}
        }
    }
    kinds.sort();
    kinds.dedup();
    kinds
}

/// The count refusal `result` is, or a panic.
fn refusal<T>(result: Result<T, crate::Error>) -> String {
    match result {
        Err(crate::Error::InvalidTableCounts(why)) => why,
        Err(other) => panic!("not a count refusal: {other:?}"),
        Ok(_) => panic!("accepted"),
    }
}

const SHA256_KINDS: [CallTable; 4] = [
    CallTable::Sha256,
    CallTable::Sha256Round,
    CallTable::Sha256Schedule,
    CallTable::Sha256K,
];

/// ★ The kinds are the format's constants: ids 1 to 20 in `ALL`'s order (no
/// id skipped, the newest last), each read back by its id and named once; no
/// other id is a kind and the list's word reads as its name. Only the
/// SHA-256, arithmetic, bn254, field, JUMPDEST, BSWAP64 and BLAKE2b kinds have caps, AIRs and
/// interactions; each field kind at most 128 tables of `2^18` rows, the bn254
/// steps 256 of `2^18` and its calls 64 of `2^16`, JUMPDEST 128 of `2^17` and
/// its step table 128 of `2^14`, BSWAP64 the arithmetic kinds' caps, BLAKE2B
/// 64 of `2^16` and BLAKE2B_ROUND 1024 of `2^18`.
#[test]
fn the_kinds_are_the_formats_constants() {
    let names = [
        "SHA256",
        "SHA256_ROUND",
        "SHA256_SCHEDULE",
        "SHA256_K",
        "ARITH256",
        "ARITH256_WIDE",
        "ECDAS_BN254",
        "BN254",
        "ECDAS_P256",
        "P256V",
        "BLAKE2B",
        "BLAKE2B_ROUND",
        "ARITH256_DIV",
        "FP381",
        "FP2_381",
        "FP254",
        "FP2_254",
        "JUMPDEST",
        "JUMPDEST_STEP",
        "BSWAP64",
    ];
    assert_eq!(CallTable::ALL.len(), names.len());
    for (k, (kind, name)) in CallTable::ALL.into_iter().zip(names).enumerate() {
        assert_eq!(kind.id(), k as u64 + 1, "{name}");
        assert_eq!(kind.name(), name);
        assert_eq!(CallTable::from_id(kind.id()), Some(kind));
        let interactions = match kind {
            CallTable::Sha256 => 97,
            CallTable::Sha256Round => 29,
            CallTable::Sha256Schedule => 8,
            CallTable::Sha256K => 1,
            CallTable::Arith256 => 161,
            CallTable::Arith256Wide => 164,
            CallTable::Arith256Div => 159,
            CallTable::Bn254Steps => 170,
            CallTable::Bn254 => 545,
            CallTable::Fp381 => 215,
            CallTable::Fp2Bls381 => 424,
            CallTable::Fp254 => 145,
            CallTable::Fp2Bn254 => 284,
            CallTable::Jumpdest => 84,
            CallTable::JumpdestStep => 1,
            CallTable::Bswap64 => 6,
            CallTable::Blake2b => 241,
            CallTable::Blake2bRound => 266,
            _ => 0,
        };
        assert_eq!(kind.landed(), interactions > 0, "{name}");
        assert_eq!(bus_interactions_of(kind), interactions, "{name}");
        if !kind.landed() {
            assert_eq!(kind.caps(), None, "{name} has not landed");
        }
    }
    assert_eq!(SHA256_KINDS.map(bus_interactions_of), [97, 29, 8, 1]);
    assert_eq!(
        SHA256_KINDS.map(|kind| kind.caps().map(|c| (c.max_tables, c.max_vars))),
        [
            Some((64, 17)),
            Some((4096, 17)),
            Some((4096, 17)),
            Some((1, 6))
        ]
    );
    for kind in [
        CallTable::Fp381,
        CallTable::Fp2Bls381,
        CallTable::Fp254,
        CallTable::Fp2Bn254,
    ] {
        assert_eq!(
            kind.caps(),
            Some(crate::call_tables::CallCaps {
                max_tables: 128,
                max_vars: 18,
            }),
            "{}",
            kind.name()
        );
    }
    assert_eq!(
        [CallTable::Bn254Steps, CallTable::Bn254].map(|kind| kind.caps()),
        [
            Some(crate::call_tables::CallCaps {
                max_tables: 256,
                max_vars: 18,
            }),
            Some(crate::call_tables::CallCaps {
                max_tables: 64,
                max_vars: 16,
            })
        ]
    );
    assert_eq!(
        [CallTable::Blake2b, CallTable::Blake2bRound].map(|kind| kind.caps()),
        [
            Some(crate::call_tables::CallCaps {
                max_tables: 64,
                max_vars: 16,
            }),
            Some(crate::call_tables::CallCaps {
                max_tables: 1024,
                max_vars: 18,
            })
        ]
    );
    assert_eq!(
        [CallTable::Jumpdest, CallTable::JumpdestStep].map(|kind| kind.caps()),
        [
            Some(crate::call_tables::CallCaps {
                max_tables: 128,
                max_vars: 17,
            }),
            Some(crate::call_tables::CallCaps {
                max_tables: 128,
                max_vars: 14,
            })
        ]
    );
    assert_eq!(CallTable::Bswap64.caps(), CallTable::Arith256.caps());
    for id in [0u64, 21, 255, u64::MAX] {
        assert_eq!(CallTable::from_id(id), None, "{id}");
    }
    assert_eq!(CALL_TABLES_WORD.to_le_bytes(), *b"CALLTABS");
    assert_ne!(CALL_TABLES_WORD, block_whir::WORD_MEMORY_WORD);
    assert_eq!(
        KIND_RELATIONS,
        &[
            KindRelation::OneWhenAny {
                table: CallTable::Sha256K,
                of: CallTable::Sha256
            },
            KindRelation::Needs {
                table: CallTable::Bn254Steps,
                needs: CallTable::Bn254
            },
            KindRelation::SomeWhenAny {
                table: CallTable::JumpdestStep,
                of: CallTable::Jumpdest
            },
            KindRelation::Needs {
                table: CallTable::Blake2bRound,
                needs: CallTable::Blake2b
            }
        ]
    );
}

/// ★ Every unlanded kind is refused by name. The control mutant takes it
/// with the kinds its relations require.
fn a_kind_that_has_not_landed_is_refused_by_name() {
    assert_eq!(call_tables_of(&[]).expect("none"), vec![]);
    let landed = [
        CallTable::Fp381,
        CallTable::Fp2Bls381,
        CallTable::Fp254,
        CallTable::Fp2Bn254,
    ];
    for stated in landed
        .into_iter()
        .map(|kind| vec![kind])
        .chain([landed.to_vec()])
    {
        let pairs: Vec<[u64; 2]> = stated.iter().map(|k| [k.id(), 3]).collect();
        assert_eq!(
            call_tables_of(&pairs).expect("a landed kind is taken"),
            stated.iter().map(|&k| (k, 3)).collect::<Vec<_>>()
        );
    }
    for kind in CallTable::ALL.into_iter().filter(|kind| !kind.landed()) {
        let name = kind.name();
        let why =
            format!("the word memory format takes no {name} call yet: no {name} table, not 1");
        assert_eq!(refusal(call_tables_of(&[[kind.id(), 1]])), why);
        let kinds = with_partners(kind);
        let stated: Vec<[u64; 2]> = kinds.iter().map(|k| [k.id(), 1]).collect();
        assert_eq!(
            unchecked(|| call_tables_of(&stated)).expect("the mutant takes it"),
            kinds.iter().map(|&k| (k, 1)).collect::<Vec<_>>(),
            "{name}"
        );
    }
}

/// ★ An id no kind has is refused by name (with the landed rule taken out
/// too, so no other rule is what refuses it).
fn an_unknown_kind_is_refused_by_name() {
    for id in [0u64, 21, 22, u64::MAX] {
        for result in [
            call_tables_of(&[[id, 1]]),
            unchecked(|| call_tables_of(&[[id, 1]])),
        ] {
            assert_eq!(
                refusal(result),
                format!("call table kind {id} is none this build knows")
            );
        }
    }
}

/// ★ A list of more kinds than this build knows is refused by name before any
/// entry is read (its entries would each be refused otherwise).
fn more_kinds_than_known_are_refused_by_name() {
    let known = CallTable::ALL.len();
    let stated: Vec<[u64; 2]> = (1..=known as u64 + 1).map(|id| [id, 1]).collect();
    for result in [
        call_tables_of(&stated),
        unchecked(|| call_tables_of(&stated)),
    ] {
        assert_eq!(
            refusal(result),
            format!(
                "the statement states {} call-table kinds, this build knows {known}",
                known + 1
            )
        );
    }
}

/// ★ A list out of increasing order, or naming a kind twice, is refused by name
/// (the landed rule taken out, so each kind is taken and order is what refuses).
fn a_list_out_of_order_or_naming_a_kind_twice_is_refused_by_name() {
    for (stated, why) in [
        (
            [[6u64, 1], [5, 1]],
            "the call tables name ARITH256 after ARITH256_WIDE: each kind once, in increasing order",
        ),
        (
            [[5, 1], [5, 1]],
            "the call tables name ARITH256 after ARITH256: each kind once, in increasing order",
        ),
    ] {
        assert_eq!(
            refusal(unchecked(|| call_tables_of(&stated))),
            why,
            "{stated:?}"
        );
    }
}

/// ★ A kind stated with no table is refused by name: none is stated by
/// leaving the kind out, so `K = 0` is the one encoding of none.
fn a_kind_with_no_table_is_refused_by_name() {
    assert_eq!(
        refusal(unchecked(|| call_tables_of(&[[5, 0]]))),
        "ARITH256 is stated with no table: a kind with none is left out"
    );
}

/// ★ More tables of a landed kind than its cap is refused by name, up to
/// the largest count.
fn a_count_over_its_kinds_cap_is_refused_by_name() {
    // The field kinds alone: SHA-256's need each other (`KIND_RELATIONS`).
    // The same function refuses a prover's plan over the cap (the finish's
    // header), so an over-cap block stops with this error, not a panic.
    for kind in CallTable::ALL.into_iter().filter(|k| k.field().is_some()) {
        let cap = kind.caps().expect("a landed kind's caps").max_tables as u64;
        assert!(call_tables_of(&[[kind.id(), cap]]).is_ok());
        for count in [cap + 1, u64::MAX] {
            assert_eq!(
                refusal(call_tables_of(&[[kind.id(), count]])),
                format!(
                    "{} count is {count} — a block takes at most {cap}",
                    kind.name()
                )
            );
        }
    }
    // A guest using 353 FP254 rows per BNADD doubling, 94,000 of them.
    let shards = (94_000u64 * 353).div_ceil(1 << 18);
    assert_eq!(shards, 127);
    assert!(call_tables_of(&[[CallTable::Fp254.id(), shards]]).is_ok());
    let kind = CallTable::Arith256;
    let max = kind.caps().expect("ARITH256 caps").max_tables;
    assert_eq!(
        call_tables_of(&[[kind.id(), max as u64]]).expect("at cap"),
        vec![(kind, max)]
    );
    for count in [max as u64 + 1, 1 << 32, u64::MAX] {
        assert_eq!(
            refusal(call_tables_of(&[[kind.id(), count]])),
            format!("ARITH256 count is {count} — a block takes at most {max}")
        );
    }
}

/// ★ The rules between kinds, each refused by name: SHA256_K is one table
/// when SHA256 holds any and none otherwise (the mutant takes both kinds, so
/// the rule is what refuses); the bn254 steps are refused without the bn254
/// calls (`bn_steps_stated_without_calls_refused`), and the calls are taken
/// without steps (`bn_calls_stated_without_steps_accepted`: a block whose
/// calls all have `k = 1`); the relation reversed is a mutant that refuses
/// that block. JUMPDEST_STEP holds one to as many tables as JUMPDEST when
/// it holds any (one a range of a cluster), none otherwise.
fn the_rules_between_kinds_are_refused_by_name() {
    let (sha, k) = (CallTable::Sha256.id(), CallTable::Sha256K.id());
    assert_eq!(
        refusal(unchecked(|| call_tables_of(&[[sha, 1]]))),
        "SHA256_K holds 1 table when SHA256 holds any, not 0"
    );
    assert_eq!(
        refusal(unchecked(|| call_tables_of(&[[k, 1]]))),
        "SHA256_K holds 0 tables when SHA256 holds none, not 1"
    );
    unchecked(|| call_tables_of(&[[sha, 1], [k, 1]])).expect("both");
    let (steps, calls) = (CallTable::Bn254Steps.id(), CallTable::Bn254.id());
    assert_eq!(
        refusal(call_tables_of(&[[steps, 2]])),
        "ECDAS_BN254 is stated without BN254: its rows chain from its calls"
    );
    assert_eq!(
        call_tables_of(&[[calls, 1]]).expect("calls without steps"),
        vec![(CallTable::Bn254, 1)]
    );
    assert_eq!(
        call_tables_of(&[[steps, 2], [calls, 1]]).expect("both"),
        vec![(CallTable::Bn254Steps, 2), (CallTable::Bn254, 1)]
    );
    let reversed = [KindRelation::Needs {
        table: CallTable::Bn254,
        needs: CallTable::Bn254Steps,
    }];
    assert!(check_kind_relations(&[(CallTable::Bn254, 1)], &reversed).is_err());
    // JUMPDEST_STEP: one a range that makes calls, so one to as many as the
    // JUMPDEST tables when there are any, none otherwise.
    let (core, step) = (CallTable::Jumpdest.id(), CallTable::JumpdestStep.id());
    for (stated, why) in [
        (
            vec![[core, 2]],
            "JUMPDEST_STEP holds 0 tables when JUMPDEST holds 2: one to as many when it holds \
             any, none otherwise",
        ),
        (
            vec![[step, 1]],
            "JUMPDEST_STEP holds 1 tables when JUMPDEST holds 0: one to as many when it holds \
             any, none otherwise",
        ),
        (
            vec![[core, 2], [step, 3]],
            "JUMPDEST_STEP holds 3 tables when JUMPDEST holds 2: one to as many when it holds \
             any, none otherwise",
        ),
    ] {
        assert_eq!(refusal(call_tables_of(&stated)), why);
    }
    for steps in [1, 2] {
        call_tables_of(&[[core, 2], [step, steps]]).expect("one to as many");
    }
}

/// ★ The word memory format's statement words close with the call tables:
/// `MEMWORDS`, the seven word counts, `CALLTABS`, the number of kinds, then
/// each kind's id and count. A block that states none absorbs the two words
/// `[CALLTABS, 0]`.
#[test]
fn the_word_statement_words_close_with_the_call_tables() {
    let words = [1u64, 2, 3, 4, 5, 6, 7];
    let head = [block_whir::WORD_MEMORY_WORD, 1, 2, 3, 4, 5, 6, 7];
    assert_eq!(
        statement_words(&[]).collect::<Vec<_>>(),
        vec![CALL_TABLES_WORD, 0]
    );
    assert_eq!(
        block_whir::fused_statement_words(words, &[]),
        [&head[..], &[CALL_TABLES_WORD, 0]].concat()
    );
    assert_eq!(
        block_whir::fused_statement_words(words, &[[1, 2], [5, 3]]),
        [&head[..], &[CALL_TABLES_WORD, 2, 1, 2, 5, 3]].concat()
    );
}

/// ★ The encoding round-trips, exhaustively over the kinds: every subset of
/// the kinds at one table each (the mutant takes every kind) is either read
/// back from its encoding as itself, or refused by a rule between kinds
/// exactly when it breaks it (SHA256 and SHA256_K; the bn254 steps without
/// the bn254 calls; JUMPDEST and its step table; BLAKE2B_ROUND without
/// BLAKE2B). So no two lists the reader
/// takes share an encoding.
#[test]
fn the_encoding_round_trips_over_every_set_of_kinds() {
    let n = CallTable::ALL.len();
    let mut taken = 0usize;
    unchecked(|| {
        for mask in 0u32..1 << n {
            let list: Vec<(CallTable, usize)> = CallTable::ALL
                .into_iter()
                .enumerate()
                .filter(|(i, _)| mask >> i & 1 == 1)
                .map(|(_, k)| (k, 1))
                .collect();
            let pairs = stated_pairs(&list);
            let bytes = statement_bytes(&pairs);
            assert_eq!(bytes.len(), 16 + 16 * list.len());
            let has = |k: CallTable| list.iter().any(|&(x, _)| x == k);
            match parse_statement_bytes(&bytes) {
                Ok(back) => {
                    assert_eq!(back, list, "{mask:#x}");
                    taken += 1;
                }
                Err(crate::Error::InvalidTableCounts(why)) => {
                    if has(CallTable::Sha256) != has(CallTable::Sha256K) {
                        assert!(why.starts_with("SHA256_K holds "), "{mask:#x}: {why}");
                    } else if has(CallTable::Bn254Steps) && !has(CallTable::Bn254) {
                        assert!(
                            why.starts_with("ECDAS_BN254 is stated "),
                            "{mask:#x}: {why}"
                        );
                    } else if has(CallTable::Jumpdest) != has(CallTable::JumpdestStep) {
                        assert!(why.starts_with("JUMPDEST_STEP holds "), "{mask:#x}: {why}");
                    } else {
                        assert!(
                            has(CallTable::Blake2bRound) && !has(CallTable::Blake2b),
                            "{mask:#x}: {why}"
                        );
                        assert!(
                            why.starts_with("BLAKE2B_ROUND is stated "),
                            "{mask:#x}: {why}"
                        );
                    }
                }
                Err(other) => panic!("{other:?}"),
            }
        }
    });
    assert_eq!(
        taken,
        9 << (n - 6),
        "half the sets break the SHA256_K rule, a quarter the bn254 one, half the JUMPDEST \
         one, a quarter the BLAKE2B one"
    );
}

/// A small deterministic generator for the reader fuzz.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// ★ The reader takes only canonical encodings: over arbitrary byte strings
/// (random bytes, and near-encodings: the list's word, a count, pairs of small
/// ids and counts in any order, a word too many or too few), every string the
/// reader takes (the mutant takes every kind) re-encodes to itself. A good
/// share of the near-encodings are taken, so the check is not vacuous; the
/// refusals of a short list, a trailing word, a wrong first word and a byte
/// length that is no whole number of words are each by name.
#[test]
fn every_string_the_reader_takes_re_encodes_to_itself() {
    let mut rng = SplitMix64(0x5EED_CA11_7AB1_E5A5);
    let mut taken = 0usize;
    unchecked(|| {
        for case in 0..60_000u32 {
            let bytes: Vec<u8> = if case % 4 == 0 {
                let len = rng.below(56) as usize;
                (0..len).map(|_| rng.next() as u8).collect()
            } else {
                let k = rng.below(5);
                let mut words = vec![
                    if rng.below(16) == 0 {
                        rng.next()
                    } else {
                        CALL_TABLES_WORD
                    },
                    k,
                ];
                for _ in 0..k {
                    words.push(rng.below(15));
                    words.push(rng.below(3));
                }
                match rng.below(10) {
                    0 => words.push(rng.below(3)),
                    1 => {
                        words.pop();
                    }
                    _ => {}
                }
                words.iter().flat_map(|w| w.to_le_bytes()).collect()
            };
            if let Ok(list) = parse_statement_bytes(&bytes) {
                assert_eq!(statement_bytes(&stated_pairs(&list)), bytes, "case {case}");
                taken += 1;
            }
        }
    });
    assert!(taken > 1_000, "only {taken} strings taken");
    for (words, why) in [
        (
            vec![CALL_TABLES_WORD],
            "the call-table list is 1 words: its word and its count come first",
        ),
        (
            vec![CALL_TABLES_WORD, 1, 5],
            "the call-table list states 1 kinds in 1 words after its count, not 2",
        ),
        (
            vec![CALL_TABLES_WORD, 0, 5],
            "the call-table list states 0 kinds in 1 words after its count, not 0",
        ),
        (
            vec![block_whir::WORD_MEMORY_WORD, 0],
            "the call-table list opens with 0x5344524f574d454d, not CALLTABS",
        ),
        (
            vec![CALL_TABLES_WORD, 21],
            "the statement states 21 call-table kinds, this build knows 20",
        ),
    ] {
        assert_eq!(refusal(parse_statement_words(&words)), why, "{words:?}");
    }
    assert_eq!(
        refusal(parse_statement_bytes(&[0u8; 17])),
        "the call-table list is 17 bytes: no whole number of words"
    );
    assert_eq!(
        parse_statement_words(&[CALL_TABLES_WORD, 0]).expect("none"),
        vec![]
    );
}

/// ★ The frame refuses each unlanded kind by name. The control mutant frames
/// the same statement using stand-in AIRs for unlanded kinds.
fn the_frame_refuses_every_kind_until_its_table_lands() {
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    frame_of(&chip_free, &format).expect("the call-free statement frames");
    for kind in CallTable::ALL.into_iter().filter(|kind| !kind.landed()) {
        let name = kind.name();
        let kinds = with_partners(kind);
        let stated = with_kinds(&chip_free, &kinds);
        let first = kinds[0].name();
        let frame = if kind.landed() {
            frame_of(&stated, &format).unwrap_or_else(|e| panic!("{name}: {e:?}"))
        } else {
            assert_eq!(
                refusal(frame_of(&stated, &format)),
                format!(
                    "the word memory format takes no {first} call yet: no {first} table, not 1"
                )
            );
            unchecked(|| frame_of(&stated, &format))
                .unwrap_or_else(|e| panic!("{name}: the mutant frames: {e:?}"))
        };
        let names: Vec<String> = frame
            .airs
            .air_refs()
            .iter()
            .map(|air| air.name().to_string())
            .collect();
        let tail: Vec<String> = kinds.iter().map(|k| format!("{}[0]", k.name())).collect();
        assert_eq!(
            names[names.len() - tail.len()..],
            tail[..],
            "{name}: the call tables after every other, in id order"
        );
    }
}

/// ★ The frame refuses, by name and before deriving anything from the list, an
/// unknown kind, more kinds than this build knows, a count over a kind's cap,
/// and a kind's table stated taller than its cap; one at the cap frames.
fn the_frame_refuses_a_bad_list_by_name() {
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    let one = with_kinds(&chip_free, &[CallTable::Arith256]);
    let mut unknown = one.clone();
    unknown.call_tables = vec![[21, 1]];
    assert_eq!(
        refusal(unchecked(|| frame_of(&unknown, &format))),
        "call table kind 21 is none this build knows"
    );
    let mut many = one.clone();
    many.call_tables = (1..=21).map(|id| [id, 1]).collect();
    assert_eq!(
        refusal(frame_of(&many, &format)),
        "the statement states 21 call-table kinds, this build knows 20"
    );
    let mut over = one.clone();
    let caps = CallTable::Arith256.caps().expect("ARITH256 caps");
    let over_count = caps.max_tables as u64 + 1;
    over.call_tables = vec![[CallTable::Arith256.id(), over_count]];
    assert_eq!(
        refusal(frame_of(&over, &format)),
        format!(
            "ARITH256 count is {over_count} — a block takes at most {}",
            caps.max_tables
        )
    );
    let mut tall = one.clone();
    let last = tall.table_num_vars.len() - 1;
    let over_vars = caps.max_vars as u8 + 1;
    tall.table_num_vars[last] = over_vars;
    assert_eq!(
        refusal(frame_of(&tall, &format)),
        format!(
            "ARITH256[0] states 2^{over_vars} rows — a block takes at most 2^{}",
            caps.max_vars
        )
    );
    tall.table_num_vars[last] = caps.max_vars as u8;
    frame_of(&tall, &format).expect("at the cap it frames");
}

/// ★ The frame refuses, by name, the list rules the reading refuses (each
/// with the landed rule taken out, so the kinds are taken and the rule named
/// is what refuses): a list out of increasing order or naming a kind twice,
/// a kind stated with no table, and each form of SHA256_K's rule with
/// SHA256. The two kinds together frame.
fn the_frame_refuses_order_zero_counts_and_the_rules_between_kinds_by_name() {
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    let (arith, wide) = (CallTable::Arith256, CallTable::Arith256Wide);
    for (kinds, why) in [
        (
            [wide, arith],
            "the call tables name ARITH256 after ARITH256_WIDE: each kind once, in increasing order",
        ),
        (
            [arith, arith],
            "the call tables name ARITH256 after ARITH256: each kind once, in increasing order",
        ),
    ] {
        let stated = with_kinds(&chip_free, &kinds);
        assert_eq!(
            refusal(unchecked(|| frame_of(&stated, &format))),
            why,
            "{kinds:?}"
        );
    }
    let mut zero = chip_free.clone();
    zero.call_tables = vec![[arith.id(), 0]];
    assert_eq!(
        refusal(unchecked(|| frame_of(&zero, &format))),
        "ARITH256 is stated with no table: a kind with none is left out"
    );
    for (kinds, why) in [
        (
            vec![CallTable::Sha256],
            "SHA256_K holds 1 table when SHA256 holds any, not 0",
        ),
        (
            vec![CallTable::Sha256K],
            "SHA256_K holds 0 tables when SHA256 holds none, not 1",
        ),
    ] {
        let stated = with_kinds(&chip_free, &kinds);
        assert_eq!(
            refusal(unchecked(|| frame_of(&stated, &format))),
            why,
            "{kinds:?}"
        );
    }
    let both = with_kinds(&chip_free, &[CallTable::Sha256, CallTable::Sha256K]);
    unchecked(|| frame_of(&both, &format)).expect("SHA256 with its constants frames");
}

/// ★ The recursion's plan derivation and the levels verifier's plan refuse a
/// statement naming a kind whose table has not landed, by the frame's
/// refusal, before any program is emitted: the block tree's plan
/// (`WhirBlockPlan::derive`) under the word format, and the default
/// verifier's level-1 plan (`levels::verifier_level_plan`, the default
/// block's BLAKE3 word format).
fn the_plan_derivations_refuse_a_kind_that_has_not_landed_by_name() {
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let why = "the word memory format takes no P256V call yet: no P256V table, not 1";
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    let stated = with_kinds(&chip_free, &[CallTable::P256Verify]);
    let refused = crate::lfm::whir_block::WhirBlockPlan::derive(
        &elf,
        &stark::proof::options::ProofOptions::default_test_options(),
        &format,
        stated.view(),
        None,
    );
    assert!(
        matches!(&refused, Err(e) if e.contains(why)),
        "{:?}",
        refused.err()
    );
    let default = crate::block_whir::BlockFormat::DEFAULT;
    let chip_free = words_statement(&default, &chip_free_counts(), CPU_WORD_TABLES);
    let stated = with_kinds(&chip_free, &[CallTable::P256Verify]);
    let refused = crate::lfm::levels::verifier_level_plan(
        &elf,
        &default,
        stated.view(),
        crate::lfm::merkle_cap::CapMux::Packed,
    );
    assert!(
        matches!(&refused, Err(e) if e.contains(why)),
        "{:?}",
        refused.err()
    );
}

/// ★ The early statement (a streamed prover's, read before its tables are
/// built) and the final one differ when their call tables differ, named as
/// the call tables; the same statement does not differ.
#[test]
fn the_early_statement_differs_when_the_call_tables_differ() {
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    assert_eq!(
        block_whir::early_differs(chip_free.view(), &[], chip_free.view(), &[]),
        None
    );
    let mut stated = chip_free.clone();
    stated.call_tables = vec![[CallTable::Arith256.id(), 1]];
    for (early, fin) in [(&chip_free, &stated), (&stated, &chip_free)] {
        assert_eq!(
            block_whir::early_differs(early.view(), &[], fin.view(), &[]),
            Some("the call tables".to_string())
        );
    }
    let mut more = stated.clone();
    more.call_tables = vec![[CallTable::Arith256.id(), 2]];
    assert_eq!(
        block_whir::early_differs(stated.view(), &[], more.view(), &[]),
        Some("the call tables".to_string())
    );
}

/// A kind's `i`-th stand-in named with a suffix on its kind's name.
fn suffixed(kind: CallTable, i: usize) -> String {
    format!("{}_STAND_IN[{i}]", kind.name())
}

/// A kind's `i`-th stand-in named as its `i + 1`-th.
fn next_index(kind: CallTable, i: usize) -> String {
    format!("{}[{}]", kind.name(), i + 1)
}

/// ★ A stated kind's tables are the ones named `<NAME>[i]`, as many as the
/// kind states: a kind's table named otherwise is refused by name, never
/// left out of its kind's height cap. The frame refuses a kind's AIR not
/// named `<NAME>[i]` when it builds the AIR set (the stand-in renamed, under
/// the control mutant so the kind is taken); the height check alone refuses
/// a layout that names fewer or more of a kind's tables than it states, and
/// takes one at its cap.
fn a_call_table_not_named_by_its_kind_is_refused_by_name() {
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    let one = with_kinds(&chip_free, &[CallTable::P256Verify]);
    let namings: [(StandInName, &str); 2] =
        [(suffixed, "P256V_STAND_IN[0]"), (next_index, "P256V[1]")];
    for (named, got) in namings {
        STAND_IN_NAME.with(|c| c.set(Some(named)));
        let refused = unchecked(|| frame_of(&one, &format));
        STAND_IN_NAME.with(|c| c.set(None));
        assert_eq!(
            refusal(refused),
            format!("the P256V table 0 is named {got}, not P256V[0]")
        );
    }
    unchecked(|| frame_of(&one, &format)).expect("named by its kind it frames");

    let p256v = [(CallTable::P256Verify, 1)];
    for (tables, n) in [
        (vec![("P256V_STAND_IN[0]", 2u8)], 0),
        (vec![("P256V", 2)], 0),
        (vec![("CPU[0]", 2), ("P256V[0]", 2), ("P256V[1]", 2)], 2),
    ] {
        assert_eq!(
            refusal(unchecked(move || block_whir::check_call_heights(
                &p256v, tables
            ))),
            format!("P256V tables: 1 stated, {n} in the layout named P256V[i]")
        );
    }
    assert_eq!(
        refusal(unchecked(|| block_whir::check_call_heights(
            &p256v,
            [("P256V[0]", 22)]
        ))),
        "P256V[0] states 2^22 rows — a block takes at most 2^21"
    );
    unchecked(|| block_whir::check_call_heights(&p256v, [("CPU[0]", 2), ("P256V[0]", 21)]))
        .expect("one table at its cap");
}

/// `value` plus `by`, as a linear form (a constant term added to, or merged
/// with, the form's own).
fn shifted(value: &BusValue, by: i64) -> BusValue {
    let mut terms = match value {
        BusValue::Linear(terms) => terms.clone(),
        BusValue::Packed {
            start_column,
            packing: Packing::Direct,
        } => vec![LinearTerm::Column {
            coefficient: 1,
            column: *start_column,
        }],
        other => panic!("a timestamp of another form: {other:?}"),
    };
    match terms
        .iter_mut()
        .find(|t| matches!(t, LinearTerm::Constant(_)))
    {
        Some(LinearTerm::Constant(c)) => *c += by,
        _ => terms.push(LinearTerm::Constant(by)),
    }
    BusValue::Linear(terms)
}

/// ★ A chip's word messages use its call's timestamps `T`, `T + 1` and `T + 2`
/// only (the census's rule c10; every access of the last CPU row stays below
/// HALT's `2^32 − 1`, `tables::cpu::MAX_CPU_ROWS`): ECREC_W's messages (its
/// reads at `T` and `T + 1`, its writes at `T + 2`) pass the census; each moved
/// one timestamp later passes while it stays within `T + 2` and is refused by
/// the census once it reaches `T + 3`, and a read moved to `T + 3` is refused
/// too.
fn a_chip_word_message_past_its_calls_t_plus_2_is_refused_by_the_census() {
    let honest = crate::tables::ecrec_w::bus_interactions();
    census_table("ECREC_W[0]", &honest, 0).unwrap_or_else(|e| panic!("{e}"));
    let messages: Vec<usize> = honest
        .iter()
        .enumerate()
        .filter(|(_, bi)| bi.is_sender && bi.bus_id == u64::from(BusId::MemWordMsg))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(messages.len(), 21, "ECREC_W's 21 word messages");
    let moved = |i: usize, by: i64| -> Result<(), String> {
        let mut mutant: Vec<BusInteraction> = honest.clone();
        mutant[i].values[3] = shifted(&mutant[i].values[3], by);
        census_table("ECREC_W[0]", &mutant, 0)
    };
    let c10 = "a word message's timestamp or multiplicity is not its call's";
    let (mut within, mut past) = (0, 0);
    for &i in &messages {
        match moved(i, 1) {
            Ok(()) => within += 1,
            Err(why) => {
                assert!(why.contains(c10), "{why}");
                past += 1;
            }
        }
        let why = moved(i, 3).expect_err("three later is past T + 2 for every message");
        assert!(why.contains(c10), "{why}");
    }
    assert_eq!(
        (within, past),
        (12, 9),
        "the reads stay within T + 2, the writes pass it"
    );
}

/// ★ A block that states no call table states what the statement before the
/// call tables stated, but for the tag and the two words `[CALLTABS, 0]`
/// right after the word counts: the statement's bytes under the test switch
/// to the old statement ([`block_whir::STATEMENT_BEFORE_CALL_TABLES`]: the
/// `…_V2` tag, no call-table words) are these bytes with the tag `…_V3`
/// written back and the sixteen bytes taken out, the padding unchanged. A
/// stated kind moves the bytes.
#[test]
fn a_call_free_statement_is_the_old_one_but_for_the_tag_and_two_words() {
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let digest = crate::statement::elf_digest(&elf);
    {
        let format = words_format();
        let words = CPU_WORD_TABLES;
        let statement = words_statement(&format, &chip_free_counts(), words);
        let frame = frame_of(&statement, &format).expect("frames");
        let bytes = |s: &OwnedBlockStatement, tag: &[u8]| {
            block_whir::block_statement_bytes(s.view(), tag, &digest, &frame.config)
        };
        let tag = block_whir::block_format_tag(&format);
        let now = bytes(&statement, &tag);
        block_whir::STATEMENT_BEFORE_CALL_TABLES.with(|c| c.set(true));
        let old_tag = block_whir::block_format_tag(&format);
        let old = bytes(&statement, &old_tag);
        block_whir::STATEMENT_BEFORE_CALL_TABLES.with(|c| c.set(false));

        let v3 = b"LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V3";
        let v2 = b"LAMBDAVM_MULTILINEAR_BLOCK_STATEMENT_V2";
        assert!(tag.starts_with(v3), "{:?}", String::from_utf8_lossy(&tag));
        assert_eq!(
            old_tag,
            [&v2[..], &tag[v3.len()..]].concat(),
            "the old tag: the same suffixes"
        );
        let mut expected = tag.clone();
        {
            let word_section: Vec<u8> = std::iter::once(block_whir::WORD_MEMORY_WORD)
                .chain(words)
                .flat_map(u64::to_le_bytes)
                .collect();
            let at = old
                .windows(word_section.len())
                .position(|w| w == word_section)
                .expect("the old statement holds the word counts")
                + word_section.len();
            expected.extend_from_slice(&old[old_tag.len()..at]);
            expected.extend_from_slice(&CALL_TABLES_WORD.to_le_bytes());
            expected.extend_from_slice(&0u64.to_le_bytes());
            expected.extend_from_slice(&old[at..]);
        }
        assert_eq!(now, expected);
        assert_eq!(now.len() % 8, 0, "the run ends on a felt boundary");

        {
            let mut stated = statement.clone();
            stated.call_tables = vec![[CallTable::Sha256.id(), 1]];
            assert_ne!(bytes(&stated, &tag), now, "a stated kind moves the bytes");
        }
    }
}

/// Each malformed call-table list, frame or chip message is refused by name. One case per forgery above (its doc comment says
/// which check refuses it); a failure names every case that failed.
#[test]
fn call_table_refusals_hold() {
    crate::tables::run_cases!(
        a_kind_that_has_not_landed_is_refused_by_name,
        an_unknown_kind_is_refused_by_name,
        more_kinds_than_known_are_refused_by_name,
        a_list_out_of_order_or_naming_a_kind_twice_is_refused_by_name,
        a_kind_with_no_table_is_refused_by_name,
        a_count_over_its_kinds_cap_is_refused_by_name,
        the_rules_between_kinds_are_refused_by_name,
        the_frame_refuses_every_kind_until_its_table_lands,
        the_frame_refuses_a_bad_list_by_name,
        the_frame_refuses_order_zero_counts_and_the_rules_between_kinds_by_name,
        the_plan_derivations_refuse_a_kind_that_has_not_landed_by_name,
        a_call_table_not_named_by_its_kind_is_refused_by_name,
        a_chip_word_message_past_its_calls_t_plus_2_is_refused_by_the_census,
    );
}
