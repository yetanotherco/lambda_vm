//! The call tables' statement rule (`crate::call_tables`): the kinds and their
//! ids, the verifier's reading of a stated list, the block statement's words,
//! and the frame's refusal of every kind until its table lands.

use super::fused_memory::MemoryFormat;
use super::word_memory_tests::{CPU_WORD_TABLES, chip_free_counts, frame_of, words_statement};
use crate::block_whir::{self, OwnedBlockStatement};
use crate::call_tables::{
    CALL_TABLES_UNCHECKED, CALL_TABLES_WORD, CallTable, bus_interactions_of, call_tables_under,
    statement_words,
};

/// The word memory format the frame tests read, one table a page.
fn words_format() -> block_whir::BlockFormat {
    block_whir::BlockFormat::pinned()
        .with_memory(MemoryFormat::Words)
        .with_page_run(0)
}

/// `body` with the landed rule taken out (the control mutant).
fn unchecked<T>(body: impl FnOnce() -> T) -> T {
    CALL_TABLES_UNCHECKED.with(|c| c.set(true));
    let out = body();
    CALL_TABLES_UNCHECKED.with(|c| c.set(false));
    out
}

/// `statement` stating one `kind` table of 2^2 rows, after every other table
/// (the format holds no LOCAL_BYTES table here), a group of its own.
fn with_one(statement: &OwnedBlockStatement, kind: CallTable) -> OwnedBlockStatement {
    let mut stated = statement.clone();
    stated.call_tables = vec![[kind.id(), 1]];
    let at = stated.table_num_vars.len() as u32;
    stated.table_num_vars.push(2);
    stated.groups.push(vec![at]);
    stated
}

/// The count refusal `result` is, or a panic.
fn refusal<T>(result: Result<T, crate::Error>) -> String {
    match result {
        Err(crate::Error::InvalidTableCounts(why)) => why,
        Err(other) => panic!("not a count refusal: {other:?}"),
        Ok(_) => panic!("accepted"),
    }
}

/// The split memory format, one table a page.
fn split_format() -> block_whir::BlockFormat {
    block_whir::BlockFormat::pinned()
        .with_memory(MemoryFormat::Split)
        .with_page_run(0)
}

/// ★ The kinds are the format's constants: ids 1 to 12 in `ALL`'s order, each
/// read back by its id and named once; no other id is a kind; the list's word
/// reads as its name; and no kind's table has landed in this build, so every
/// kind is refused until its own wiring sets its caps.
#[test]
fn the_kinds_are_the_formats_constants_and_none_has_landed() {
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
    ];
    assert_eq!(CallTable::ALL.len(), names.len());
    for (k, (kind, name)) in CallTable::ALL.into_iter().zip(names).enumerate() {
        assert_eq!(kind.id(), k as u64 + 1, "{name}");
        assert_eq!(kind.name(), name);
        assert_eq!(CallTable::from_id(kind.id()), Some(kind));
        assert_eq!(kind.caps(), None, "{name} has not landed");
        assert_eq!(bus_interactions_of(kind), 0, "{name}");
    }
    for id in [0u64, 13, 255, u64::MAX] {
        assert_eq!(CallTable::from_id(id), None, "{id}");
    }
    assert_eq!(CALL_TABLES_WORD.to_le_bytes(), *b"CALLTABS");
    assert_ne!(CALL_TABLES_WORD, block_whir::WORD_MEMORY_WORD);
    assert_ne!(CALL_TABLES_WORD, block_whir::FUSED_MEMORY_WORD);
}

/// ★ The verifier's reading of a stated list refuses each rule by name: under
/// the word memory format every kind whose table has not landed (each of the
/// twelve), an id no kind has, and with the landed rule taken out (the
/// control mutant, which then takes the kind) a list out of order, a kind
/// named twice, a kind with no table and more tables than the cap. Under the
/// split and fused formats any stated kind is refused, the mutant or not; an
/// empty list reads as none everywhere.
#[test]
fn the_reading_refuses_each_rule_by_name() {
    let words = MemoryFormat::Words;
    assert_eq!(call_tables_under(words, &[]).expect("none"), vec![]);
    for kind in CallTable::ALL {
        let name = kind.name();
        assert_eq!(
            refusal(call_tables_under(words, &[[kind.id(), 1]])),
            format!("the word memory format takes no {name} call yet: no {name} table, not 1")
        );
        assert_eq!(
            unchecked(|| call_tables_under(words, &[[kind.id(), 1]])).expect("the mutant takes it"),
            vec![(kind, 1)],
            "{name}"
        );
    }
    for id in [0u64, 13, u64::MAX] {
        assert_eq!(
            refusal(unchecked(|| call_tables_under(words, &[[id, 1]]))),
            format!("call table kind {id} is none this build knows")
        );
    }
    let cases: [(&[[u64; 2]], &str); 5] = [
        (
            &[[2, 1], [1, 1]],
            "the call tables name SHA256 after SHA256_ROUND: each kind once, in increasing order",
        ),
        (
            &[[1, 1], [1, 1]],
            "the call tables name SHA256 after SHA256: each kind once, in increasing order",
        ),
        (
            &[[1, 0]],
            "SHA256 is stated with no table: a kind with none is left out",
        ),
        (&[[1, 2]], "SHA256 count is 2 — a block takes at most 1"),
        (
            &[[1, u64::MAX]],
            "SHA256 count is 18446744073709551615 — a block takes at most 1",
        ),
    ];
    for (stated, why) in cases {
        assert_eq!(
            refusal(unchecked(|| call_tables_under(words, stated))),
            why,
            "{stated:?}"
        );
    }
    assert_eq!(
        unchecked(|| call_tables_under(words, &[[1, 1], [5, 1], [12, 1]])).expect("in order"),
        vec![
            (CallTable::Sha256, 1),
            (CallTable::Arith256, 1),
            (CallTable::Blake2bRound, 1)
        ]
    );
    for memory in [MemoryFormat::Split, MemoryFormat::Fused] {
        assert_eq!(call_tables_under(memory, &[]).expect("none"), vec![]);
        for refused in [
            call_tables_under(memory, &[[1, 1]]),
            unchecked(|| call_tables_under(memory, &[[1, 1]])),
        ] {
            assert_eq!(
                refusal(refused),
                format!("the {memory:?} memory format states no call table, not [[1, 1]]")
            );
        }
    }
}

/// ★ The word memory format's statement words close with the call tables:
/// `MEMWORDS`, the seven word counts, `CALLTABS`, the number of kinds, then
/// each kind's id and count. A block that states none absorbs the two words
/// `[CALLTABS, 0]`; the split and fused formats absorb no call-table word.
#[test]
fn the_word_statement_words_close_with_the_call_tables() {
    let words = [1u64, 2, 3, 4, 5, 6, 7];
    let head = [block_whir::WORD_MEMORY_WORD, 1, 2, 3, 4, 5, 6, 7];
    assert_eq!(
        statement_words(&[]).collect::<Vec<_>>(),
        vec![CALL_TABLES_WORD, 0]
    );
    assert_eq!(
        block_whir::fused_statement_words(MemoryFormat::Words, [0, 0], words, &[]),
        [&head[..], &[CALL_TABLES_WORD, 0]].concat()
    );
    assert_eq!(
        block_whir::fused_statement_words(MemoryFormat::Words, [0, 0], words, &[[1, 2], [5, 3]]),
        [&head[..], &[CALL_TABLES_WORD, 2, 1, 2, 5, 3]].concat()
    );
    let calls = [[1u64, 2]];
    assert!(
        block_whir::fused_statement_words(MemoryFormat::Split, [3, 4], words, &calls).is_empty()
    );
    assert_eq!(
        block_whir::fused_statement_words(MemoryFormat::Fused, [3, 4], words, &calls),
        vec![block_whir::FUSED_MEMORY_WORD, 3, 4]
    );
}

/// ★ The frame refuses a word statement stating any kind's table, by name,
/// for each of the twelve kinds; with the landed rule taken out (the control
/// mutant: the kind's AIR a stand-in) the same statement frames, so the rule
/// is what refuses it. A split statement stating a call table is refused
/// under the mutant too (the format absorbs no call-table word).
#[test]
fn the_frame_refuses_every_kind_until_its_table_lands() {
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    frame_of(&chip_free, &format).expect("the call-free statement frames");
    for kind in CallTable::ALL {
        let name = kind.name();
        let stated = with_one(&chip_free, kind);
        assert_eq!(
            refusal(frame_of(&stated, &format)),
            format!("the word memory format takes no {name} call yet: no {name} table, not 1")
        );
        let frame = unchecked(|| frame_of(&stated, &format))
            .unwrap_or_else(|e| panic!("{name}: the mutant frames: {e:?}"));
        let names: Vec<String> = frame
            .airs
            .air_refs()
            .iter()
            .map(|air| air.name().to_string())
            .collect();
        assert_eq!(
            names.last().map(String::as_str),
            Some(format!("{name}[0]").as_str()),
            "{name}: the call table after every other"
        );
    }
    let split = split_format();
    let split_statement = words_statement(&split, &chip_free_counts(), [0; 7]);
    frame_of(&split_statement, &split).expect("the split statement frames");
    let stated = with_one(&split_statement, CallTable::Sha256);
    for refused in [
        frame_of(&stated, &split),
        unchecked(|| frame_of(&stated, &split)),
    ] {
        assert_eq!(
            refusal(refused),
            "the Split memory format states no call table, not [[1, 1]]"
        );
    }
}

/// ★ A call table stated taller than its kind's cap is refused by name (under
/// the mutant, whose cap is 2^21 rows), and one at the cap frames.
#[test]
fn the_frame_holds_each_call_table_under_its_cap() {
    let format = words_format();
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    let mut stated = with_one(&chip_free, CallTable::Arith256);
    let last = stated.table_num_vars.len() - 1;
    stated.table_num_vars[last] = 22;
    assert_eq!(
        refusal(unchecked(|| frame_of(&stated, &format))),
        "ARITH256[0] states 2^22 rows — a block takes at most 2^21"
    );
    stated.table_num_vars[last] = 21;
    unchecked(|| frame_of(&stated, &format)).expect("at the cap it frames");
}

/// ★ A block that states no call table states what the statement before the
/// call tables stated, but for the tag and the two words `[CALLTABS, 0]`
/// right after the word counts: the statement's bytes under the test switch
/// to the old statement ([`block_whir::STATEMENT_BEFORE_CALL_TABLES`]: the
/// `…_V2` tag, no call-table words) are these bytes with the tag `…_V3`
/// written back and the sixteen bytes taken out, the padding unchanged. A
/// stated kind moves the bytes. Under the split format the old statement and
/// the new differ by the tag alone.
#[test]
fn a_call_free_statement_is_the_old_one_but_for_the_tag_and_two_words() {
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let digest = crate::statement::elf_digest(&elf);
    for format in [words_format(), split_format()] {
        let words = if format.memory == MemoryFormat::Words {
            CPU_WORD_TABLES
        } else {
            [0; 7]
        };
        let statement = words_statement(&format, &chip_free_counts(), words);
        let frame = frame_of(&statement, &format).expect("frames");
        let bytes = |s: &OwnedBlockStatement, tag: &[u8]| {
            block_whir::block_statement_bytes(s.view(), tag, &digest, &frame.config, format.memory)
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
        if format.memory == MemoryFormat::Words {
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
        } else {
            expected.extend_from_slice(&old[old_tag.len()..]);
        }
        assert_eq!(now, expected, "{:?}", format.memory);
        assert_eq!(
            now.len() % 8,
            0,
            "{:?}: the run ends on a felt boundary",
            format.memory
        );

        if format.memory == MemoryFormat::Words {
            let mut stated = statement.clone();
            stated.call_tables = vec![[CallTable::Sha256.id(), 1]];
            assert_ne!(bytes(&stated, &tag), now, "a stated kind moves the bytes");
        }
    }
}
