//! Host packing of a byte stream for the machine's byte hash. Pack four little-endian bytes per
//! felt: a BLAKE3 message word is a little-endian `u32` of four consecutive message bytes.

use crate::tables::types::FE;

/// Bytes carried by one `u32`-half felt.
pub const BYTES_PER_HALF: usize = 4;

/// Pack four bytes per felt and zero-pad a partial final half.
pub fn pack_stream(bytes: &[u8]) -> Vec<FE> {
    bytes
        .chunks(BYTES_PER_HALF)
        .map(|chunk| {
            let mut half = [0u8; BYTES_PER_HALF];
            half[..chunk.len()].copy_from_slice(chunk);
            FE::from(u64::from(u32::from_le_bytes(half)))
        })
        .collect()
}

/// Number of halves [`pack_stream`] produces for `len_bytes`.
pub const fn num_stream_halves(len_bytes: usize) -> usize {
    len_bytes.div_ceil(BYTES_PER_HALF)
}

/// Bytes in one `DefaultTranscript` squeeze; the duplex output buffer hands them out 8 at a time.
pub const SQUEEZE_LEN: usize = 32;
