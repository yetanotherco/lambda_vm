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

/// `cli execute --cycles`: `Cycles: 20296269`.
pub fn cycles(stdout: &str) -> Option<u64> {
    stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("Cycles: "))?
        .trim()
        .parse()
        .ok()
}

/// What `ethrex-block-converter` says it wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Converted {
    pub blocks: u64,
    pub network: String,
    pub first_block: u64,
}

/// `wrote <path> (<n> bytes): 1 block(s) from mainnet starting at #25368371, ...`
pub fn converted(stdout: &str) -> Option<Converted> {
    // gp2-input emits one validated mainnet block.
    if let Some(number) = stdout.lines().find_map(|line| {
        let (number, _) = line.strip_prefix("block ")?.split_once(" with ")?;
        number.parse().ok()
    }) {
        return Some(Converted {
            blocks: 1,
            network: "mainnet".into(),
            first_block: number,
        });
    }
    let line = stdout.lines().find(|l| l.starts_with("wrote "))?;
    let (_, rest) = line.split_once("): ")?;
    let (blocks, rest) = rest.split_once(" block(s) from ")?;
    let (network, rest) = rest.split_once(" starting at #")?;
    let first_block = rest.split(',').next()?.trim().parse().ok()?;
    Some(Converted {
        blocks: blocks.trim().parse().ok()?,
        network: network.trim().to_owned(),
        first_block,
    })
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
}
