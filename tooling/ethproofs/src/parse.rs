//! The lines this client reads from the tools it drives.

/// `cli prove --time`: `Proving time: 8.912s (...)`, in milliseconds.
pub fn proving_time_ms(stdout: &str) -> Option<u64> {
    let line = stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("Proving time: "))?;
    let seconds: f64 = line.split('s').next()?.trim().parse().ok()?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    let ms = (seconds * 1000.0).round() as u64;
    (ms > 0).then_some(ms)
}

/// `cli prove --time`: `Cycles: 20296269`.
pub fn cycles(stdout: &str) -> Option<u64> {
    stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("Cycles: "))?
        .trim()
        .parse()
        .ok()
}

/// What `gp2-input` says it wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Converted {
    pub blocks: u64,
    pub network: String,
    pub first_block: u64,
}

/// `wrote <path> (<n> bytes): 1 block(s) from mainnet starting at #25368371, ...`
pub fn converted(stdout: &str) -> Option<Converted> {
    let line = stdout.lines().find(|l| l.starts_with("wrote "))?;
    let (_, rest) = line.rsplit_once("): ")?;
    let (blocks, rest) = rest.split_once(" block(s) from ")?;
    let (network, rest) = rest.split_once(" starting at #")?;
    let first_block = rest.split(',').next()?.trim().parse().ok()?;
    Some(Converted {
        blocks: blocks.trim().parse().ok()?,
        network: network.trim().to_owned(),
        first_block,
    })
}

pub type BlockHash = [u8; 32];

pub fn block_hash(hex: &str) -> Option<BlockHash> {
    let hex = hex.strip_prefix("0x").unwrap_or(hex);
    let mut hash = [0; 32];
    if hex.len() != 64 || !hex.is_ascii() {
        return None;
    }
    for (i, byte) in hash.iter_mut().enumerate() {
        let pair = &hex[2 * i..2 * i + 2];
        if !pair.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        *byte = u8::from_str_radix(pair, 16).ok()?;
    }
    Some(hash)
}

pub fn hex(hash: &BlockHash) -> String {
    hash.iter().fold(String::from("0x"), |mut text, byte| {
        text.push_str(&format!("{byte:02x}"));
        text
    })
}

pub(crate) fn converted_hash(stdout: &str) -> Option<BlockHash> {
    let line = stdout
        .lines()
        .find_map(|line| line.strip_prefix("block hash "))?;
    block_hash(line.split_once(" state root ")?.0)
}

/// The compression profile in a published proof's header (1 to 4).
pub(crate) fn proof_profile(proof: &[u8]) -> Option<u8> {
    match proof.strip_prefix(b"LVBLOCK3")? {
        [5 | 0x83, profile, ..] => Some(*profile),
        _ => None,
    }
}

/// The flat LVBLOCK3 statement prefix (prover/src/lfm/levels_file.rs).
/// Version 5 and the range envelope share this layout.
pub(crate) fn proved_hash(proof: &[u8]) -> Option<BlockHash> {
    fn varint(input: &mut &[u8]) -> Option<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let (byte, rest) = input.split_first()?;
            *input = rest;
            let bits = u64::from(byte & 0x7f);
            if shift == 63 && bits > 1 {
                return None;
            }
            value |= bits << shift;
            if byte & 0x80 == 0 {
                return (shift == 0 || bits != 0).then_some(value);
            }
        }
        None
    }

    fn count(input: &mut &[u8]) -> Option<usize> {
        usize::try_from(varint(input)?).ok()
    }

    let input = &mut proof.strip_prefix(b"LVBLOCK3")?;
    if !matches!(input.first(), Some(5 | 0x83)) {
        return None;
    }
    *input = input.get(2..)?; // Version and compression profile.
    let table_vars = count(input)?;
    *input = input.get(table_vars..)?;
    let ranges = count(input)?;
    for _ in 0..ranges {
        varint(input)?; // Base page.
        varint(input)?; // Page count.
    }
    for _ in 0..23 {
        varint(input)?; // Table counts.
    }
    let output_len = count(input)?;
    let output: &[u8; 192] = input.get(..output_len)?.try_into().ok()?;
    output[64..96].try_into().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_proving_time() {
        let out = "Output: 00ff\nProving time: 8.912s (the levels driver's clock, base and recursion levels)\n";
        assert_eq!(proving_time_ms(out), Some(8912));
        assert_eq!(proving_time_ms("Proving time: 0.0004s"), None);
        assert_eq!(proving_time_ms("Proving time: nan s"), None);
        assert_eq!(proving_time_ms("no time here"), None);
    }

    #[test]
    fn reads_the_cycles() {
        assert_eq!(cycles("Execution done\nCycles: 20296269\n"), Some(20296269));
        assert_eq!(cycles("Cycles: many"), None);
        assert_eq!(cycles(""), None);
    }

    #[test]
    fn reads_the_converter_line() {
        let out = "wrote out.bin (1110183 bytes): 1 block(s) from mainnet starting at #25368371, \
                   29 transaction(s), 2428684 gas\n";
        assert_eq!(
            converted(out),
            Some(Converted {
                blocks: 1,
                network: "mainnet".into(),
                first_block: 25368371,
            })
        );
        assert_eq!(converted("something else"), None);
    }

    /// neon L3: the parser against the real LVBLOCK3 layout. The fixture is
    /// the first 512 bytes of a version-5, profile-4 proof of mainnet block
    /// 26587400 written by the prover (`BlockLevelsFile::to_published_bytes`)
    /// in a 12-08 run; its GP2 output names that block's canonical hash.
    #[test]
    fn reads_a_real_published_proof() {
        let proof = include_bytes!("../tests/fixtures/proof_26587400.prefix");
        let canonical =
            block_hash("0x9e3ceece872a9df5252499ab7c8b424145aa7bf6abadb3b6bfc0aea93d6f348f");
        assert_eq!(proof_profile(proof), Some(4));
        assert_eq!(proved_hash(proof), canonical);
        // The range envelope shares the statement layout.
        let mut range = proof.to_vec();
        range[8] = 0x83;
        assert_eq!(proved_hash(&range), canonical);
        // Another version, or a statement cut short, names no block.
        range[8] = 6;
        assert_eq!(proved_hash(&range), None);
        assert_eq!(proof_profile(&range), None);
        assert_eq!(proved_hash(&proof[..400]), None);
    }
}
