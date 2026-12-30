//! Public output of the LambdaVM ethrex L1 guest.
//!
//! Six 32-byte fields, in order: initial state root, final state root, last
//! block hash, chain ID (big-endian u256), transaction count (big-endian u256),
//! and the Keccak-256 of the canonical chain configuration. The first five
//! fields are ethrex's original output. This format requires the final field.

use std::{fmt, str::FromStr};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChainConfigHash(pub [u8; 32]);

impl fmt::Display for ChainConfigHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x")?;
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

impl FromStr for ChainConfigHash {
    type Err = &'static str;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        const ERROR: &str = "expected a 32-byte hexadecimal chain configuration hash";
        let hex = text.strip_prefix("0x").unwrap_or(text);
        if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(ERROR);
        }

        let mut hash = [0; 32];
        for (i, byte) in hash.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|_| ERROR)?;
        }
        Ok(Self(hash))
    }
}

/// Public networks shipped with the pinned ethrex version. The detached
/// ethrex tests recompute these hashes from ethrex's genesis configurations.
pub const KNOWN_CHAINS: [(u64, &str, ChainConfigHash); 3] = [
    (
        1,
        "mainnet",
        ChainConfigHash([
            0xde, 0x80, 0x54, 0xa5, 0xfc, 0xe1, 0xe2, 0x45, 0x0d, 0xb9, 0x59, 0x1c, 0xf7, 0xe5,
            0x4c, 0x07, 0xa7, 0x72, 0x00, 0x84, 0x9e, 0x01, 0x4b, 0xc2, 0x11, 0xd6, 0x7d, 0xef,
            0x16, 0xf2, 0x65, 0x86,
        ]),
    ),
    (
        11_155_111,
        "sepolia",
        ChainConfigHash([
            0x6c, 0xc3, 0xa5, 0x3b, 0x0a, 0x27, 0x95, 0xa2, 0x75, 0x21, 0x99, 0xb3, 0xa9, 0xc2,
            0x13, 0x82, 0x84, 0xbd, 0x89, 0xe1, 0x46, 0xd1, 0x51, 0x45, 0x67, 0x53, 0x62, 0x11,
            0x06, 0xce, 0xbc, 0x36,
        ]),
    ),
    (
        560_048,
        "hoodi",
        ChainConfigHash([
            0xf3, 0xed, 0xc6, 0x09, 0x96, 0x90, 0x88, 0x6a, 0xa5, 0xcc, 0x30, 0x25, 0xcc, 0xad,
            0x51, 0x40, 0xd9, 0x75, 0x8a, 0x52, 0x80, 0xb9, 0xd1, 0x7c, 0x3e, 0xed, 0xe0, 0xb5,
            0x93, 0xaf, 0x0b, 0xee,
        ]),
    ),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EthrexOutput {
    pub initial_state_hash: [u8; 32],
    pub final_state_hash: [u8; 32],
    pub last_block_hash: [u8; 32],
    pub chain_id: u64,
    pub transaction_count: [u8; 32],
    pub chain_config_hash: ChainConfigHash,
}

impl EthrexOutput {
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let bytes: &[u8; 192] = bytes.try_into().map_err(|_| {
            format!(
                "ethrex public output must be 192 bytes including the chain configuration hash (got {})",
                bytes.len()
            )
        })?;
        if bytes[96..120] != [0; 24] {
            return Err("ethrex public output has a chain ID outside the u64 range".into());
        }
        Ok(Self {
            initial_state_hash: bytes[..32].try_into().unwrap(),
            final_state_hash: bytes[32..64].try_into().unwrap(),
            last_block_hash: bytes[64..96].try_into().unwrap(),
            chain_id: u64::from_be_bytes(bytes[120..128].try_into().unwrap()),
            transaction_count: bytes[128..160].try_into().unwrap(),
            chain_config_hash: ChainConfigHash(bytes[160..].try_into().unwrap()),
        })
    }

    /// The network of the output's chain ID in [`KNOWN_CHAINS`], if it is one: its name and its hash,
    /// which the output must carry, whatever hash a caller trusts. A prover asks this before it hands
    /// its proof on; the rest of [`Self::check_chain_config`] is the verifying caller's.
    pub fn check_known_chain(&self) -> Result<Option<(&'static str, ChainConfigHash)>, String> {
        let (actual, id) = (self.chain_config_hash, self.chain_id);
        let Some(&(_, name, canonical)) = KNOWN_CHAINS.iter().find(|chain| chain.0 == id) else {
            return Ok(None);
        };
        if actual != canonical {
            return Err(format!(
                "{name} (chain ID {id}) chain configuration hash mismatch: {name}'s is {canonical}, the proof's is {actual}"
            ));
        }
        Ok(Some((name, canonical)))
    }

    /// Check the proof's chain configuration hash: a chain ID in
    /// [`KNOWN_CHAINS`] must carry that network's hash (and `expected`, when
    /// given, must be that hash too); any other chain ID must carry
    /// `expected`, the hash the caller trusts, and is refused without it.
    /// `expected` is computed from the chain's genesis file
    /// (`tooling/ethrex-tests/examples/chain_config_hash.rs`), never read from
    /// a proof. This policy check must be paired with proof verification
    /// against the trusted ethrex ELF to authenticate the output.
    pub fn check_chain_config(&self, expected: Option<ChainConfigHash>) -> Result<(), String> {
        let actual = self.chain_config_hash;
        let id = self.chain_id;
        if let Some((name, canonical)) = self.check_known_chain()? {
            if let Some(expected) = expected
                && expected != canonical
            {
                return Err(format!(
                    "{name} (chain ID {id}) requires the canonical chain configuration hash {canonical}; supplied {expected}"
                ));
            }
            return Ok(());
        }

        match expected {
            Some(expected) if expected == actual => Ok(()),
            Some(expected) => Err(format!(
                "unknown chain ID {id} chain configuration hash mismatch: the trusted hash is {expected}, the proof's is {actual}"
            )),
            None => Err(format!(
                "unknown chain ID {id}: the proof's chain configuration hash is {actual}; \
                 pass the hash you trust with --chain-config-hash, computed from the chain's \
                 genesis file (tooling/ethrex-tests: cargo run --release --example \
                 chain_config_hash -- <genesis.json>), not copied from the proof"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAINNET: ChainConfigHash = KNOWN_CHAINS[0].2;

    fn output(chain_id: u64, hash: ChainConfigHash) -> Vec<u8> {
        let mut bytes = vec![0x11; 96];
        bytes.extend_from_slice(&[0; 24]);
        bytes.extend_from_slice(&chain_id.to_be_bytes());
        bytes.extend_from_slice(&[0x22; 32]);
        bytes.extend_from_slice(&hash.0);
        bytes
    }

    fn other(hash: ChainConfigHash) -> ChainConfigHash {
        let mut moved = hash;
        moved.0[31] ^= 1;
        moved
    }

    #[test]
    fn decode_reads_the_six_fields_and_refuses_other_lengths() {
        let bytes = output(1, MAINNET);
        let decoded = EthrexOutput::decode(&bytes).unwrap();
        assert_eq!(decoded.initial_state_hash, [0x11; 32]);
        assert_eq!(decoded.chain_id, 1);
        assert_eq!(decoded.transaction_count, [0x22; 32]);
        assert_eq!(decoded.chain_config_hash, MAINNET);
        // ethrex's own 160-byte output, without the hash, is refused.
        let error = EthrexOutput::decode(&bytes[..160]).unwrap_err();
        assert!(error.contains("192 bytes"), "{error}");
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(EthrexOutput::decode(&longer).is_err());
        let mut wide = bytes;
        wide[100] = 1;
        let error = EthrexOutput::decode(&wide).unwrap_err();
        assert!(error.contains("u64"), "{error}");
    }

    #[test]
    fn a_known_chain_takes_only_its_canonical_hash_and_is_refused_by_name() {
        for (id, name, canonical) in KNOWN_CHAINS {
            let honest = EthrexOutput::decode(&output(id, canonical)).unwrap();
            honest.check_chain_config(None).unwrap();
            honest.check_chain_config(Some(canonical)).unwrap();
            let error = honest
                .check_chain_config(Some(other(canonical)))
                .unwrap_err();
            assert!(
                error.starts_with(&format!("{name} (chain ID {id})")),
                "{error}"
            );

            let doctored = EthrexOutput::decode(&output(id, other(canonical))).unwrap();
            for flag in [None, Some(other(canonical)), Some(canonical)] {
                let error = doctored.check_chain_config(flag).unwrap_err();
                assert!(
                    error.starts_with(&format!(
                        "{name} (chain ID {id}) chain configuration hash mismatch"
                    )),
                    "{error}"
                );
                assert!(error.contains(&canonical.to_string()), "{error}");
            }
        }
    }

    #[test]
    fn an_unknown_chain_needs_the_trusted_hash() {
        let hash = ChainConfigHash([0x5a; 32]);
        let unknown = EthrexOutput::decode(&output(65_536_999, hash)).unwrap();
        let error = unknown.check_chain_config(None).unwrap_err();
        assert!(error.contains("unknown chain ID 65536999"), "{error}");
        assert!(error.contains("--chain-config-hash"), "{error}");
        assert!(
            error.contains(&format!("the proof's chain configuration hash is {hash}")),
            "{error}"
        );
        assert!(!error.contains("trusted hash is"), "{error}");
        unknown.check_chain_config(Some(hash)).unwrap();
        let error = unknown.check_chain_config(Some(other(hash))).unwrap_err();
        assert!(error.contains("mismatch"), "{error}");
        // A known network's hash does not admit an unknown chain ID.
        let error = unknown.check_chain_config(Some(MAINNET)).unwrap_err();
        assert!(error.contains("mismatch"), "{error}");
    }

    #[test]
    fn the_hash_parses_with_or_without_its_prefix_and_prints_back() {
        let text = MAINNET.to_string();
        assert!(text.starts_with("0x") && text.len() == 66, "{text}");
        assert_eq!(text.parse::<ChainConfigHash>(), Ok(MAINNET));
        assert_eq!(text[2..].parse::<ChainConfigHash>(), Ok(MAINNET));
        assert_eq!(
            text.to_uppercase()
                .replacen("0X", "0x", 1)
                .parse::<ChainConfigHash>(),
            Ok(MAINNET)
        );
        for bad in [
            "",
            "0x",
            &text[..65],
            &format!("{text}0"),
            &text.replace('d', "g"),
        ] {
            assert!(bad.parse::<ChainConfigHash>().is_err(), "{bad}");
        }
    }

    /// The ethrex guest's committed output for two real mainnet blocks,
    /// recorded from the guest ELF on each block's fixture (25475471: 249
    /// transactions; 25368371: 29), next to the values read from the blocks'
    /// own headers: the final state root and the block hash. Decoded here and
    /// accepted by the policy with no flag and with mainnet's hash, refused
    /// with any other flag and with any other configuration hash: honest
    /// mainnet proofs pass the table without a box.
    #[test]
    fn recorded_mainnet_block_outputs_pass_the_policy() {
        fn unhex(hex: &str) -> Vec<u8> {
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        }
        let blocks = [
            (
                "a9b79bd8b9c8202a916469069e3d54d094ef3f642907f8cb21cd0db14c67fb82\
                 d75d21fa31a4958e8e6bf9ee511f288dfcde59cd672028db4c286f95419889d2\
                 dd2860aae8f646b75e7969739a43d3a32009c4c0880800838349cd802c7524fc\
                 0000000000000000000000000000000000000000000000000000000000000001\
                 00000000000000000000000000000000000000000000000000000000000000f9\
                 de8054a5fce1e2450db9591cf7e54c07a77200849e014bc211d67def16f26586",
                "d75d21fa31a4958e8e6bf9ee511f288dfcde59cd672028db4c286f95419889d2",
                "dd2860aae8f646b75e7969739a43d3a32009c4c0880800838349cd802c7524fc",
                249u8,
            ),
            (
                "5d442ba039edfbb5edfb01fe024ebd6a4ca3c93b16f5448b483267dcb7d2906a\
                 8c852cfec692ac16db0935c14b963f7e3492813b4d61b62b0db1066954da0988\
                 588a70a715ab19021ed488d1db84201c88f4fbd34428497875914f4aec82fcd2\
                 0000000000000000000000000000000000000000000000000000000000000001\
                 000000000000000000000000000000000000000000000000000000000000001d\
                 de8054a5fce1e2450db9591cf7e54c07a77200849e014bc211d67def16f26586",
                "8c852cfec692ac16db0935c14b963f7e3492813b4d61b62b0db1066954da0988",
                "588a70a715ab19021ed488d1db84201c88f4fbd34428497875914f4aec82fcd2",
                29,
            ),
        ];
        for (committed, state_root, block_hash, transactions) in blocks {
            let bytes = unhex(committed);
            let output = EthrexOutput::decode(&bytes).unwrap();
            assert_eq!(output.final_state_hash.to_vec(), unhex(state_root));
            assert_eq!(output.last_block_hash.to_vec(), unhex(block_hash));
            assert_eq!(output.chain_id, 1);
            assert_eq!(output.transaction_count[31], transactions);
            assert_eq!(output.transaction_count[..31], [0; 31]);
            assert_eq!(output.chain_config_hash, MAINNET);
            output.check_chain_config(None).unwrap();
            output.check_chain_config(Some(MAINNET)).unwrap();
            let error = output.check_chain_config(Some(other(MAINNET))).unwrap_err();
            assert!(error.starts_with("mainnet (chain ID 1)"), "{error}");
            let mut doctored = bytes.clone();
            doctored[191] ^= 1;
            let error = EthrexOutput::decode(&doctored)
                .unwrap()
                .check_chain_config(None)
                .unwrap_err();
            assert!(
                error.starts_with("mainnet (chain ID 1) chain configuration hash mismatch"),
                "{error}"
            );
        }
    }
}
