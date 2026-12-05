//! The socket's lean upload kernel: the `LFM_HASH` trace of the width-16
//! socket crosses to the card as each row's preprocessed prefix and sixteen
//! input lanes, and the card rebuilds the round witness
//! (`stark::trace::MainDevProducer::poseidon1_w16_rows`).
//!
//! On the card (ignored; run on the box with `--ignored --test-threads=1`):
//! the card's trace equals the host fill (`p1w16_socket::fill_row`) word for
//! word, raw `u64`s, padding rows included.

use crate::tables::types::FE;

use super::p1w16_socket::{SOCKET_FORM, cols, fill_row, lean_upload_producer};

fn word(seed: u64) -> FE {
    FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5EED)
}

/// A socket table of `rows` rows, the first `real` of them permutation rows
/// over inputs drawn from their row, the prefix's addresses and multiplicities
/// arbitrary and `IS_REAL` set; the rest all-zero padding. Row-major.
fn host_socket_trace(real: usize, rows: usize) -> Vec<FE> {
    let width = SOCKET_FORM.num_columns();
    let mut data = vec![FE::zero(); rows * width];
    for (r, row) in data.chunks_exact_mut(width).take(real).enumerate() {
        for (c, cell) in row.iter_mut().enumerate().take(cols::IS_REAL) {
            *cell = FE::from((r * width + c) as u64);
        }
        row[cols::IS_REAL] = FE::one();
        for (c, cell) in row
            .iter_mut()
            .enumerate()
            .take(cols::PREP_WIDTH)
            .skip(cols::MULT0)
        {
            *cell = FE::from((c + r % 3) as u64);
        }
        let input = core::array::from_fn(|i| word((16 * r + i) as u64));
        fill_row(SOCKET_FORM, input, row);
    }
    data
}

/// The card's trace for a socket table of `2^12` rows, `3000` of them real, is
/// the host fill's, word for word.
#[test]
#[ignore = "card: rebuilds the socket witness on the GPU; run on the box with --ignored"]
fn the_card_rebuilds_the_host_socket_trace_word_for_word() {
    let (real, rows) = (3000, 1 << 12);
    let cols = SOCKET_FORM.num_columns();
    let data = host_socket_trace(real, rows);
    // SAFETY: `FE` is `#[repr(transparent)]` over `u64`.
    let words: &[u64] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u64, data.len()) };

    let producer = lean_upload_producer(SOCKET_FORM, real);
    let card = (producer.0)(words, rows, cols).expect("the card builds the trace");
    let stream = math_cuda::device::backend().expect("card").next_stream();
    let back = stream.clone_dtoh(&card).expect("download");
    stream.synchronize().expect("sync");
    assert_eq!(back.len(), words.len());
    let first = back.iter().zip(words).position(|(a, b)| a != b);
    assert_eq!(
        first.map(|i| (i / cols, i % cols, back[i], words[i])),
        None,
        "(row, column, card word, host word) of the first difference"
    );
}
