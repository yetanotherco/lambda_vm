//! Tests for the trace builder module.

// =============================================================================
// Phase 2 Tests: CPU ops → MEMW, LOAD, LT, Bitwise
// =============================================================================

// =============================================================================
// Phase 3 Tests: MEMW → LT (timestamp ordering)
// =============================================================================

// =============================================================================
// Phase 4 Tests: LT, MEMW → Bitwise lookups
// =============================================================================

mod keccak_tests {
    use crate::tables::bitwise::BitwiseOperationType;

    use crate::tables::keccak::KeccakOperation;

    use crate::tables::keccak_rnd::KeccakRoundOperation;
    use crate::tables::trace_builder::*;

    use executor::vm::instruction::execution::keccak_f1600;

    fn make_keccak_ops() -> (KeccakOperation, KeccakRoundOperation) {
        let input = [0u64; 25];
        let mut output = input;
        keccak_f1600(&mut output);
        let kop = KeccakOperation {
            timestamp: 42,
            state_addr: 0x1000,
            input,
            output,
            sponge: None,
        };
        let rop = KeccakRoundOperation {
            timestamp: 42,
            input,
            output,
        };
        (kop, rop)
    }

    #[test]
    fn test_keccak_bitwise_ops_count() {
        let (kop, _) = make_keccak_ops();
        let ops = collect_bitwise_from_keccak(&[kop]);

        let xor = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::ByteAluXor)
            .count();
        let and = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::ByteAluAnd)
            .count();
        let are_bytes = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::AreBytes)
            .count();
        let hwsl = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::Hwsl)
            .count();
        let is_half = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::IsHalf)
            .count();

        assert_eq!(xor, 24 * 608, "ByteAluXor count");
        assert_eq!(and, 24 * 200, "ByteAluAnd count");
        // Cxz_right Byte→Bit (spec d75944ee): drops 40 ARE_BYTES per round.
        // Spec emits one IS_BYTE template per byte; ops pair adjacent bytes
        // into ARE_BYTES (20 cxz_left + 200 rho per round).
        assert_eq!(are_bytes, 24 * 220, "AreBytes count");
        // θ/ρ halfword shifts are enforced by inline μ-gated identities on the
        // keccak_rnd chip, so no HWSL lookups are emitted (was 24 * 120).
        assert_eq!(hwsl, 0, "Hwsl count");
        // A bare permutation (no sponge row) sends only its rounds' lookups:
        // no address checks.
        assert_eq!(is_half, 0, "IsHalf count");
        assert_eq!(ops.len(), 24 * 1028, "Total bitwise ops");
    }
}
