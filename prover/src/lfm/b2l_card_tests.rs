//! ★ The card fills the `B2L_ROUND` chunks and `B2L_SPREAD` from their round records
//! (`b3l_tables::b2l_fill_records`) with the words the narrow host fill writes, word for word:
//! every round chunk of a chain cut into several (a chunk's offset into the compressions, its
//! padding rows) and the spread table's preprocessed columns and counts, at a 32- and a 40-byte
//! digest; each table alone and all of them as one group's upload.
//!
//! Card only: without a device every upload is declined, and the test says so instead of
//! passing.

use math::field::goldilocks::GoldilocksField as F;
use multilinear::gpu::{TableColumns, upload_tables};

use super::b3l_tables::{B3lHold, HeldTable, b2l_fill_narrow, b2l_fill_records, b2l_spread_table};
use super::blake2b_lean_tests::b2l_chain;

/// A narrow table's columns as canonical words.
fn host_words(t: &HeldTable) -> Vec<Vec<u64>> {
    match t {
        HeldTable::Narrow(p) => (0..p.cols()).map(|c| p.column(c)).collect(),
        _ => panic!("the host path holds narrow"),
    }
}

/// A records table filled on the card and read back.
fn card_words(what: &str, t: &HeldTable) -> Vec<Vec<u64>> {
    let HeldTable::Records(r) = t else {
        panic!("{what}: held as records");
    };
    upload_tables::<F>(&[TableColumns::Records(r)])
        .and_then(|store| store.download())
        .unwrap_or_else(|| panic!("{what}: the card takes it"))
}

fn same(what: &str, card: &[Vec<u64>], host: &[Vec<u64>]) {
    assert_eq!(card.len(), host.len(), "{what}: columns");
    for (c, (a, b)) in card.iter().zip(host).enumerate() {
        if a != b {
            let row = a.iter().zip(b).position(|(x, y)| x != y).expect("a row");
            panic!(
                "{what}: column {c} differs first at row {row}: card {} host {}",
                a[row], b[row]
            );
        }
    }
}

#[test]
#[ignore = "card: fills the B2L tables on the GPU; run on the box with --ignored"]
fn the_card_fills_the_b2l_records_word_for_word() {
    let (card_before, _) = multilinear::records::fills();
    let mut tables = 0u64;
    // One digest length per build (`LfmBuilder::b2_compress` refuses the other); every other
    // block of the chain in the data-counter mode.
    for (outlen, n) in [(32u8, 600usize), (40, 377)]
        .into_iter()
        .filter(|&(l, _)| usize::from(l) == super::b3l_tables::b2l_outlen())
    {
        let (program, records) = b2l_chain(n, outlen, 7 + u32::from(outlen));
        let (rounds, _, _) = b2l_fill_narrow(&program, &records).expect("fits");
        let (c_rounds, _, _, c_spread) =
            b2l_fill_records(&program, &records).expect("the records path takes it");
        assert!(rounds.len() > 1, "several round chunks");
        let mut group_host = Vec::new();
        for (i, (a, b)) in rounds.iter().zip(&c_rounds).enumerate() {
            let what = format!("{outlen}-byte digest, round chunk {i} of {}", rounds.len());
            let host = host_words(a);
            same(&what, &card_words(&what, b), &host);
            group_host.extend(host);
            tables += 1;
        }
        let spread = host_words(&b2l_spread_table(&program, &records, B3lHold::Narrow));
        let what = format!("{outlen}-byte digest, B2L_SPREAD");
        assert!(spread[2].iter().sum::<u64>() > 0 && spread[3].iter().sum::<u64>() > 0);
        same(&what, &card_words(&what, &c_spread), &spread);
        group_host.extend(spread);
        tables += 1;
        // Every table in one group's upload: each at its place in the store.
        let group: Vec<TableColumns<'_, F>> = c_rounds
            .iter()
            .chain(std::iter::once(&c_spread))
            .map(|t| match t {
                HeldTable::Records(r) => TableColumns::Records(r),
                _ => panic!("held as records"),
            })
            .collect();
        let card = upload_tables::<F>(&group)
            .and_then(|store| store.download())
            .expect("the card takes the group");
        same(
            &format!("{outlen}-byte digest, the group"),
            &card,
            &group_host,
        );
    }
    let (card_after, _) = multilinear::records::fills();
    assert!(
        card_after - card_before >= 2 * tables,
        "every upload filled on the card: {} fills",
        card_after - card_before
    );
}
