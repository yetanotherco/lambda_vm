//! Re-export [`crypto::hash::blake3`] so the commitment backends, LFM chips and CUDA parity
//! reference use the same compression and round count. The tests exercise the re-export the chips
//! actually call.

pub use crypto::hash::blake3::*;

#[cfg(test)]
mod tests {
    use super::*;

    /// The conventions a wrong port could get wrong, as data.
    ///
    /// [`CANONICAL_VECTORS`] is supposed to pin every one of these. Naming them
    /// in a struct is what lets the negative control break exactly one at a time.
    #[derive(Clone, Copy)]
    struct Conventions {
        /// The four rotation amounts of `G`, in application order.
        rot: [u32; 4],
        /// The message-schedule permutation applied between rounds.
        perm: [usize; 16],
        rounds: usize,
    }

    /// The conventions [`CANONICAL_OUT_7ROUND`] were generated under: standard
    /// BLAKE3.
    const CANONICAL: Conventions = Conventions {
        rot: [16, 12, 8, 7],
        perm: BLAKE3_MSG_PERMUTATION,
        rounds: BLAKE3_STANDARD_ROUNDS,
    };

    /// A deliberately *parameterised* compression, used only to build negative
    /// controls: the same dataflow with [`Conventions`] as an input.
    ///
    /// It is NOT what [`blake3_compress_rounds`] calls. Keeping the two apart
    /// costs a duplicated loop and buys the thing rule 7 is about: the control
    /// tests below compare this function's output against [`CANONICAL_OUT_7ROUND`]
    /// — a constant that came from outside this file — so they stay meaningful
    /// no matter how the real function is later refactored.
    fn compress_variant(v: &Vector, c: Conventions) -> [u32; 16] {
        let g = |s: &mut [u32; 16], a: usize, b: usize, cc: usize, d: usize, mx: u32, my: u32| {
            s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
            s[d] = (s[d] ^ s[a]).rotate_right(c.rot[0]);
            s[cc] = s[cc].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[cc]).rotate_right(c.rot[1]);
            s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
            s[d] = (s[d] ^ s[a]).rotate_right(c.rot[2]);
            s[cc] = s[cc].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[cc]).rotate_right(c.rot[3]);
        };
        let h = v.h;
        let mut s: [u32; 16] = [
            h[0],
            h[1],
            h[2],
            h[3],
            h[4],
            h[5],
            h[6],
            h[7],
            BLAKE3_IV[0],
            BLAKE3_IV[1],
            BLAKE3_IV[2],
            BLAKE3_IV[3],
            v.t as u32,
            (v.t >> 32) as u32,
            v.block_len,
            v.flags,
        ];
        let mut m = v.m;
        for r in 0..c.rounds {
            g(&mut s, 0, 4, 8, 12, m[0], m[1]);
            g(&mut s, 1, 5, 9, 13, m[2], m[3]);
            g(&mut s, 2, 6, 10, 14, m[4], m[5]);
            g(&mut s, 3, 7, 11, 15, m[6], m[7]);
            g(&mut s, 0, 5, 10, 15, m[8], m[9]);
            g(&mut s, 1, 6, 11, 12, m[10], m[11]);
            g(&mut s, 2, 7, 8, 13, m[12], m[13]);
            g(&mut s, 3, 4, 9, 14, m[14], m[15]);
            if r < c.rounds - 1 {
                let prev = m;
                for (i, &p) in c.perm.iter().enumerate() {
                    m[i] = prev[p];
                }
            }
        }
        let mut out = [0u32; 16];
        for i in 0..8 {
            out[i] = s[i] ^ s[i + 8];
            out[i + 8] = s[i + 8] ^ h[i];
        }
        out
    }

    /// The parameterised control, at canonical parameters, IS the port — so a
    /// negative control below differs from the real thing in exactly the one
    /// convention it names, and nothing else.
    #[test]
    fn the_variant_at_canonical_parameters_is_the_port() {
        for (i, v) in CANONICAL_VECTORS.iter().enumerate() {
            assert_eq!(
                compress_variant(v, CANONICAL),
                CANONICAL_OUT_7ROUND[i],
                "the control must reproduce the vectors at canonical parameters"
            );
        }
    }

    /// NEGATIVE CONTROL (rule 9): each convention the vectors are supposed to
    /// pin, broken one at a time, must stop reproducing them.
    ///
    /// Without this, "the vectors pass" would be evidence only that the vectors
    /// are *reachable*, not that they discriminate. Each case names what would
    /// silently be unpinned if it ever started passing.
    #[test]
    fn breaking_one_convention_at_a_time_breaks_the_vectors() {
        // The message permutation transposed (its own inverse composition):
        // same multiset of indices, same round count, different schedule.
        let mut transposed = [0usize; 16];
        for (i, &p) in BLAKE3_MSG_PERMUTATION.iter().enumerate() {
            transposed[p] = i;
        }
        let cases: [(&str, Conventions); 4] = [
            // rotr12 -> rotr13: the one rotation amount that is NOT a byte
            // relabel in the chip, so a wrong value here is the wrong-rotation
            // bug in its most consequential place.
            (
                "rotr12 -> rotr13",
                Conventions {
                    rot: [16, 13, 8, 7],
                    ..CANONICAL
                },
            ),
            // rotr16 and rotr8 swapped: both ARE free byte relabels in the
            // chip, so transposing them costs no columns and no constraints —
            // the cheapest possible way to be wrong.
            (
                "rotr16 <-> rotr8",
                Conventions {
                    rot: [8, 12, 16, 7],
                    ..CANONICAL
                },
            ),
            (
                "message schedule transposed",
                Conventions {
                    perm: transposed,
                    ..CANONICAL
                },
            ),
            (
                "one round short",
                Conventions {
                    rounds: BLAKE3_STANDARD_ROUNDS - 1,
                    ..CANONICAL
                },
            ),
        ];
        for (what, c) in cases {
            let v = &CANONICAL_VECTORS[0];
            assert_ne!(
                compress_variant(v, c),
                CANONICAL_OUT_7ROUND[0],
                "{what} still reproduces the canonical vector — the vector does not pin it"
            );
        }
    }

    /// The port reproduces all ten canonical vectors.
    ///
    /// [`CANONICAL_OUT_7ROUND`] came from two independently-written Python
    /// references that agree on all ten, and whose 7-round paths are pinned by
    /// the official BLAKE3 vectors.
    #[test]
    fn the_compression_matches_the_canonical_vectors_at_seven_rounds() {
        for (i, v) in CANONICAL_VECTORS.iter().enumerate() {
            assert_eq!(
                blake3_compress_rounds(
                    &v.h,
                    &v.m,
                    v.t,
                    v.block_len,
                    v.flags,
                    BLAKE3_STANDARD_ROUNDS
                ),
                CANONICAL_OUT_7ROUND[i],
                "7-round canonical vector {i}"
            );
        }
    }

    /// `canonical_expected_out` is the 7-round table. This is the accessor
    /// `blake3_probe` asserts the chip's `OUT` columns against.
    #[test]
    fn canonical_expected_out_is_the_seven_round_table() {
        for (i, v) in CANONICAL_VECTORS.iter().enumerate() {
            assert_eq!(
                canonical_expected_out(i),
                CANONICAL_OUT_7ROUND[i],
                "vector {i}"
            );
            assert_eq!(
                canonical_expected_out(i),
                blake3_compress_rounds(&v.h, &v.m, v.t, v.block_len, v.flags, BLAKE3_ROUNDS),
                "the accessor must agree with the primitive at the compiled round count"
            );
        }
    }

    /// The counter split is load-bearing and full-width: `t` reaches the state
    /// as two 32-bit halves in low-then-high order, so swapping them must move
    /// the output. Six of the ten canonical vectors have distinct halves.
    #[test]
    fn the_counter_halves_are_not_interchangeable() {
        let mut checked = 0;
        for (i, v) in CANONICAL_VECTORS.iter().enumerate() {
            let swapped = v.t.rotate_left(32);
            if swapped == v.t {
                continue;
            }
            checked += 1;
            assert_ne!(
                blake3_compress_rounds(&v.h, &v.m, swapped, v.block_len, v.flags, BLAKE3_ROUNDS),
                CANONICAL_OUT_7ROUND[i],
                "swapping the counter halves must change the output"
            );
        }
        assert!(
            checked >= 8,
            "expected most vectors to have distinct halves, got {checked}"
        );
    }
}
