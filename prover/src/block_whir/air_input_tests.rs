use super::*;

/// A block statement's CPU heights are read at the CPU tables' positions,
/// each at most 2^21 rows.
#[test]
fn a_block_statement_states_cpu_tables_of_at_most_2_21_rows() {
    let mut counts = crate::TableCounts {
        cpu: 2,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 0,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 0,
        keccak_rnd: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 3,
        blake3: 1,
        is_wh: 1,
        ecrec: 0,
    };
    let start = crate::cpu_proof_start(true, &counts);
    let mut vars = vec![5u8; start + counts.cpu + 4];
    vars[start] = 21;
    vars[start + 1] = 2;
    assert_eq!(
        block_cpu_heights(&counts, &vars).expect("in bounds"),
        vec![1 << 21, 4]
    );
    vars[start + 1] = 22;
    assert!(matches!(
        block_cpu_heights(&counts, &vars),
        Err(Error::InvalidTableCounts(_))
    ));
    counts.cpu = vars.len();
    assert!(matches!(
        block_cpu_heights(&counts, &vars),
        Err(Error::InvalidTableCounts(_))
    ));
}

/// A block's AIR inputs refuse CPU heights the clock cannot take, and a
/// public output whose byte count leaves x254's word, before either sizes
/// anything; the block's own 2^21-row tables are taken.
#[test]
fn block_air_inputs_refuse_what_the_clock_cannot_take() {
    let opts = ProofOptions::default_test_options();
    let program =
        Elf::load(&crate::test_utils::asm_elf_bytes("all_instructions_64")).expect("the ELF loads");
    let take = |heights: Vec<usize>| BlockAirInputs::new(&opts, &program, heights, &[]);
    assert!(take(vec![1 << 21, 1 << 21, 4]).is_ok());
    assert!(take(vec![crate::tables::cpu::MAX_TABLE_ROWS]).is_ok());
    let past_the_clock = vec![1 << 21; 1 << 9];
    for bad in [
        vec![3],
        vec![6],
        vec![1 << 21, 12],
        vec![crate::tables::cpu::MAX_TABLE_ROWS * 2],
        past_the_clock,
    ] {
        assert!(
            matches!(take(bad.clone()), Err(Error::InvalidTableCounts(_))),
            "heights {:?}",
            &bad[..bad.len().min(4)]
        );
    }
}
