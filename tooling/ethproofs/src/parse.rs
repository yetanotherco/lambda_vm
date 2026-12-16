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

/// What a published proof's LVBLOCK3 version byte says it is
/// (prover/src/lfm/last_level.rs). Every kind shares the flat statement
/// prefix; the verifier, not this parser, decides whether a file verifies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileKind {
    /// One machine's file: version 5 (the format before route 2) or 7.
    Block,
    /// A range archive: 0x83 (the format before route 2) or 0x84.
    Range,
    /// Route 2's fixed-chain file: one machine's (version 6) or the pair's
    /// (version 8, its statement carries the split), verified under an
    /// enrolled fixed-key entry. Only a client with fixed keys takes it.
    Fixed,
}

/// The kind a published proof's header names; `None` for any other version.
pub(crate) fn file_kind(proof: &[u8]) -> Option<FileKind> {
    match proof.strip_prefix(b"LVBLOCK3")?.first()? {
        5 | 7 => Some(FileKind::Block),
        0x83 | 0x84 => Some(FileKind::Range),
        6 | 8 => Some(FileKind::Fixed),
        _ => None,
    }
}

/// The compression profile in a published proof's header (1 to 5).
pub(crate) fn proof_profile(proof: &[u8]) -> Option<u8> {
    file_kind(proof)?;
    match proof.strip_prefix(b"LVBLOCK3")? {
        [_, profile, ..] => Some(*profile),
        _ => None,
    }
}

/// The flat LVBLOCK3 statement prefix (prover/src/lfm/levels_file.rs).
/// Every [`FileKind`] shares this layout.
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

    file_kind(proof)?;
    let input = &mut proof.strip_prefix(b"LVBLOCK3")?;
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

/// `cli prove --fixed`: `Fixed entry: 6-8-2-1-5-1-tight`, the catalog name of
/// the fixed-key entry the file verifies under. Only six decimal counts and a
/// known profile pass, so the name is safe as a file name.
pub(crate) fn fixed_entry(stdout: &str) -> Option<String> {
    let name = stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("Fixed entry: "))?
        .trim();
    let (counts, profile) = name.rsplit_once('-')?;
    let counts: Vec<&str> = counts.split('-').collect();
    let ok = matches!(profile, "tight" | "overflow" | "pair")
        && counts.len() == 6
        && counts
            .iter()
            .all(|c| !c.is_empty() && c.len() <= 3 && c.bytes().all(|b| b.is_ascii_digit()));
    ok.then(|| name.to_owned())
}

/// `cli verify --fixed-key`: the block hash in the verified `Output:` (the
/// 192-byte ethrex output, its hash at bytes 64..96). Printed only after the
/// proof verified.
pub(crate) fn verified_hash(stdout: &str) -> Option<BlockHash> {
    let hex = stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("Output: "))?
        .trim();
    if hex.len() != 2 * 192 {
        return None;
    }
    block_hash(&hex[128..192])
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
        // Route 2's versions share it too: 7 (one machine), 0x84 (range),
        // 6 (the fixed chain).
        for (version, kind) in [
            (5, FileKind::Block),
            (7, FileKind::Block),
            (0x83, FileKind::Range),
            (0x84, FileKind::Range),
            (6, FileKind::Fixed),
            (8, FileKind::Fixed),
        ] {
            range[8] = version;
            assert_eq!(file_kind(&range), Some(kind), "{version:#x}");
            assert_eq!(proved_hash(&range), canonical, "{version:#x}");
            assert_eq!(proof_profile(&range), Some(4), "{version:#x}");
        }
        // Another version, or a statement cut short, names no block.
        for version in [4, 9, 0x82, 0x85] {
            range[8] = version;
            assert_eq!(file_kind(&range), None, "{version:#x}");
            assert_eq!(proved_hash(&range), None, "{version:#x}");
            assert_eq!(proof_profile(&range), None, "{version:#x}");
        }
        assert_eq!(proved_hash(&proof[..400]), None);
    }

    /// The fixed verifier's `Output:` line: the 192 output bytes in hex, the
    /// block hash at 64..96, the same bytes the statement prefix carries.
    #[test]
    fn reads_the_verified_output() {
        let proof = include_bytes!("../tests/fixtures/proof_26587400.prefix");
        let canonical = proved_hash(proof).unwrap();
        let mut output = [0u8; 192];
        output[64..96].copy_from_slice(&canonical);
        let line = format!(
            "FIXED VERIFY ACCEPTED (1 B) p\nOutput: {}\n",
            output
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        assert_eq!(verified_hash(&line), Some(canonical));
        assert_eq!(verified_hash("Output: 00ff"), None);
        assert_eq!(verified_hash("no output"), None);
    }

    #[test]
    fn reads_the_fixed_entry_line() {
        let out = "G0 RESULT: x\nFixed entry: 6-8-2-1-5-1-tight\n";
        assert_eq!(fixed_entry(out).as_deref(), Some("6-8-2-1-5-1-tight"));
        assert_eq!(fixed_entry("Fixed entry: ../x"), None);
        assert_eq!(
            fixed_entry("Fixed entry: 6-8-2-1-5-1-pair").as_deref(),
            Some("6-8-2-1-5-1-pair")
        );
        assert_eq!(fixed_entry("Fixed entry: 6-8-2-1-5-1-loose"), None);
        assert_eq!(fixed_entry("Fixed entry: 6-8-2-1-5-tight"), None);
        assert_eq!(fixed_entry("nothing"), None);
    }
}
