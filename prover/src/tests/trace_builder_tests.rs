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
        assert_eq!(and, 24 * 200 + 1, "ByteAluAnd count");
        // Cxz_right Byte→Bit (spec d75944ee): drops 40 ARE_BYTES per round.
        // Spec emits one IS_BYTE template per byte; ops pair adjacent bytes
        // into ARE_BYTES (20 cxz_left + 200 rho per round, 4 addr per call).
        assert_eq!(are_bytes, 24 * 220 + 4, "AreBytes count");
        // θ/ρ halfword shifts are enforced by inline μ-gated identities on the
        // keccak_rnd chip, so no HWSL lookups are emitted (was 24 * 120).
        assert_eq!(hwsl, 0, "Hwsl count");
        // IS_HALF only on each lane's state_ptr half_lo; the top 48 bits go to
        // IS_WH (IS_WHH template), whose own checks the IS_WH collector counts.
        assert_eq!(is_half, 25, "IsHalf count");
        assert_eq!(ops.len(), 30 + 24 * 1028, "Total bitwise ops");
    }
}

mod routing_tests {
    use crate::tables::memw::MemwOperation;
    use crate::tables::trace_builder::*;

    fn make_register_op(timestamp: u64, old_timestamp: u64) -> MemwOperation {
        MemwOperation::new(true, 2, [1, 0, 0, 0, 0, 0, 0, 0], timestamp, 2, false)
            .with_old([0; 8], [old_timestamp, old_timestamp, 0, 0, 0, 0, 0, 0])
    }

    #[test]
    fn test_is_register_op_delta_zero_falls_back() {
        // delta = 0: ts[0] not strictly greater than old_ts[0]
        let op = make_register_op(5, 5);
        assert!(!is_register_op(&op), "delta = 0 should not route to MEMW_R");
    }

    #[test]
    fn test_is_register_op_upper_limb_mismatch_falls_back() {
        // ts_hi != old_ts_hi: shared upper limb assumption violated
        let op = make_register_op(0x1_0000_0001, 0x0_0000_0000);
        assert!(
            !is_register_op(&op),
            "different upper limbs should not route to MEMW_R"
        );
    }
}
