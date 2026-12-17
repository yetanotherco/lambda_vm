//! Linux benchmark for a resident authenticated committed-final catalog.
//! Build with `blake2b-320,ext4,security-160,route2-160` and set RAYON_NUM_THREADS=12.
//! Pass ELF CHAIN_CONFIG_HASH ROOT PATH_DIR [UNKNOWN=PROOF] [BLOCK[@INDEX]=PROOF=OUTPUT_HEX ...]
//! [REFUSE=INDEX=PROOF ...] -- INDEX[@ELF]=ENTRY ...
//! Masked proofs and proofs using an alternate ELF select an authenticated entry by index.
//! Omit proofs to measure startup and shuffled dispatch alone.

prover::require_production_build!();

#[cfg(feature = "route2-160")]
#[path = "../src/proof_process.rs"]
mod proof_process;

#[cfg(feature = "route2-160")]
mod benchmark {
    use std::cell::Cell;
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::fs::{self, File};
    use std::hint::black_box;
    use std::io::Read;
    use std::path::Path;
    use std::time::Instant;

    use executor::ethrex_output::ChainConfigHash;
    use prover::lfm::levels_file::MAX_PUBLISHED_BYTES;
    use prover::lfm::route2_fixed::{FixedDispatch, LoadedFixedKey, read_fixed_key_file};
    use prover::lfm::route2_key_catalog::{authenticate_entry, read_path};

    type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

    type Proofs = BTreeMap<(u64, Option<usize>), Vec<Proof>>;
    type Refusals = Vec<(usize, Vec<u8>)>;

    struct Proof {
        bytes: Vec<u8>,
        expected: [u8; 192],
    }

    #[derive(Default)]
    struct CatalogLoads {
        entry_reads: Cell<usize>,
        path_reads: Cell<usize>,
        keyed_loads: Cell<usize>,
    }

    impl CatalogLoads {
        fn load(
            &self,
            filename: &Path,
            membership: &Path,
            root: &[u8; 40],
            elf: &[u8],
        ) -> BenchResult<(LoadedFixedKey, usize, f64)> {
            self.entry_reads.set(self.entry_reads.get() + 1);
            let bytes = read_fixed_key_file(filename)?;
            self.path_reads.set(self.path_reads.get() + 1);
            let path = read_path(membership)?;
            authenticate_entry(root, &bytes, &path)?;
            self.keyed_loads.set(self.keyed_loads.get() + 1);
            let start = Instant::now();
            let key = LoadedFixedKey::load_resident_committed(&bytes, elf)?;
            Ok((key, bytes.len(), start.elapsed().as_secs_f64() * 1000.0))
        }

        fn counts(&self) -> [usize; 3] {
            [
                self.entry_reads.get(),
                self.path_reads.get(),
                self.keyed_loads.get(),
            ]
        }
    }

    fn hex<const N: usize>(encoded: &str) -> BenchResult<[u8; N]> {
        if encoded.len() != N * 2 || !encoded.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(format!("expected {N} hex-encoded bytes").into());
        }
        let mut bytes = [0; N];
        for (out, pair) in bytes.iter_mut().zip(encoded.as_bytes().chunks_exact(2)) {
            *out = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
        }
        Ok(bytes)
    }

    fn memory_bytes(status: &str, field: &str) -> BenchResult<u64> {
        let kib = status
            .lines()
            .find_map(|line| line.strip_prefix(field))
            .and_then(|line| line.split_whitespace().next())
            .ok_or("missing Linux process memory statistic")?;
        Ok(kib.parse::<u64>()? * 1024)
    }

    fn memory(stage: &str) -> BenchResult<()> {
        let status = fs::read_to_string("/proc/self/status")?;
        let stats = prover::alloc_purge::stats().ok_or("missing jemalloc statistics")?;
        println!(
            "MEM {stage} RSS={} B HWM={} B allocated={} B active={} B resident={} B retained={} B",
            memory_bytes(&status, "VmRSS:")?,
            memory_bytes(&status, "VmHWM:")?,
            stats.allocated,
            stats.active,
            stats.resident,
            stats.retained,
        );
        Ok(())
    }

    fn read_proof(path: &str) -> BenchResult<Vec<u8>> {
        let mut bytes = Vec::new();
        File::open(path)?
            .take(MAX_PUBLISHED_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_PUBLISHED_BYTES {
            return Err("proof exceeds the published size limit".into());
        }
        Ok(bytes)
    }

    fn read_proofs(specs: &[String]) -> BenchResult<(Proofs, Refusals)> {
        let mut proofs = Proofs::new();
        let mut refusals = Vec::new();
        for spec in specs {
            let (block, rest) = spec
                .split_once('=')
                .ok_or("expected BLOCK[@INDEX]=PROOF=OUTPUT_HEX or REFUSE=INDEX=PROOF")?;
            if block == "REFUSE" {
                let (index, path) = rest.split_once('=').ok_or("expected INDEX=PROOF")?;
                refusals.push((index.parse()?, read_proof(path)?));
                continue;
            }
            let (block, index) = if let Some((block, index)) = block.split_once('@') {
                (block, Some(index.parse()?))
            } else {
                (block, None)
            };
            let (path, expected) = rest.rsplit_once('=').ok_or("expected PROOF=OUTPUT_HEX")?;
            proofs
                .entry((block.parse()?, index))
                .or_default()
                .push(Proof {
                    bytes: read_proof(path)?,
                    expected: hex(expected)?,
                });
        }
        Ok((proofs, refusals))
    }

    fn shuffle<T>(items: &mut [T]) {
        let mut state = 125_u64;
        for i in (1..items.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            items.swap(i, state as usize % (i + 1));
        }
    }

    pub(super) fn run() -> BenchResult<()> {
        if cfg!(feature = "cuda") || std::env::var("RAYON_NUM_THREADS").as_deref() != Ok("12") {
            return Err("run a CUDA-less build with RAYON_NUM_THREADS=12".into());
        }
        let args: Vec<String> = std::env::args().skip(1).collect();
        let [elf_path, chain_hash, root_hex, path_dir, rest @ ..] = args.as_slice() else {
            return Err("usage: fixed_catalog_preload ELF CHAIN_CONFIG_HASH ROOT PATH_DIR [UNKNOWN=PROOF] [BLOCK[@INDEX]=PROOF=OUTPUT_HEX ...] [REFUSE=INDEX=PROOF ...] -- INDEX[@ELF]=ENTRY ...".into());
        };
        let separator = rest
            .iter()
            .position(|arg| arg == "--")
            .ok_or("missing --")?;
        let (proof_specs, entries) = rest.split_at(separator);
        let entries = &entries[1..];
        if entries.is_empty() {
            return Err("provide at least one INDEX[@ELF]=ENTRY".into());
        }
        let root = hex::<40>(root_hex)?;
        let chain_hash = chain_hash.parse::<ChainConfigHash>()?;

        prover::alloc_purge::install(super::proof_process::allocator::HOOKS);
        for line in super::proof_process::posture_lines() {
            println!("{line}");
        }
        memory("launch")?;
        let elf = fs::read(elf_path)?;
        let (unknown, proof_specs) = match proof_specs {
            [first, remaining @ ..] if first.starts_with("UNKNOWN=") => {
                (Some(read_proof(&first["UNKNOWN=".len()..])?), remaining)
            }
            _ => (None, proof_specs),
        };
        let (proofs, refusals) = read_proofs(proof_specs)?;
        let mut keys = HashMap::with_capacity(entries.len());
        let mut dispatch = HashMap::<FixedDispatch, usize>::with_capacity(entries.len());
        let mut order = Vec::with_capacity(entries.len());
        let loads = CatalogLoads::default();
        let start = Instant::now();
        for spec in entries {
            let (selection, filename) = spec.split_once('=').ok_or("expected INDEX[@ELF]=ENTRY")?;
            let (index, alternate_elf) = selection
                .split_once('@')
                .map_or((selection, None), |(index, path)| (index, Some(path)));
            let index: usize = index.parse()?;
            if keys.contains_key(&index) {
                return Err(format!("duplicate membership path {index}").into());
            }
            let selected_elf = alternate_elf.map(fs::read).transpose()?;
            let (key, bytes, elapsed_ms) = loads.load(
                Path::new(filename),
                &Path::new(path_dir).join(format!("{index}.r2cp")),
                &root,
                selected_elf.as_deref().unwrap_or(&elf),
            )?;
            let route = key.dispatch_index();
            println!(
                "LOAD {index} {route:?} {bytes} B {} cells {elapsed_ms:.3} ms",
                key.final_cells(),
            );
            if alternate_elf.is_none() && dispatch.insert(route, index).is_some() {
                return Err(format!("duplicate dispatch index {route:?}").into());
            }
            keys.insert(index, key);
            order.push(index);
        }
        shuffle(&mut order);
        for index in &order {
            let key = keys.get(index).ok_or("missing preloaded entry")?;
            black_box((key.dispatch_index(), key.compression(), key.final_cells()));
        }
        let shared = dispatch.values().next().and_then(|index| keys.get(index));
        let discover = |proof: &[u8]| -> BenchResult<FixedDispatch> {
            let key = shared.ok_or("no default ELF entry for statement dispatch")?;
            Ok(key.proof_dispatch(proof)?)
        };
        let ready_counts = loads.counts();
        let [entry_reads, path_reads, keyed_loads] = ready_counts;
        println!(
            "READY {} entries {:.6} s entry_reads={entry_reads} path_reads={path_reads} keyed_loads={keyed_loads} dispatch_probes={} dense_final_entries=0",
            keys.len(),
            start.elapsed().as_secs_f64(),
            order.len(),
        );
        memory("ready")?;

        let mut block_order: Vec<_> = proofs.keys().copied().collect();
        shuffle(&mut block_order);
        let mut first = HashSet::new();
        let mut max_ms = 0.0_f64;
        let mut verified = 0;
        let mut over = 0;
        let refuse_unknown = || -> BenchResult<()> {
            if let Some(proof) = &unknown {
                let route = discover(proof)?;
                if dispatch.contains_key(&route) {
                    return Err(format!(
                        "the unknown-key specimen matches a resident route {route:?}"
                    )
                    .into());
                }
                println!("REFUSED unenrolled route {route:?}");
            }
            Ok(())
        };
        refuse_unknown()?;
        for run in 0..=20 {
            for &(block, index) in &block_order {
                let draws = &proofs[&(block, index)];
                let proof = &draws[run % draws.len()];
                let clock = Instant::now();
                let index = match index {
                    Some(index) => index,
                    None => {
                        let route = discover(&proof.bytes)?;
                        *dispatch
                            .get(&route)
                            .ok_or_else(|| format!("unenrolled route {route:?}"))?
                    }
                };
                let key = keys.get(&index).ok_or("missing requested catalog index")?;
                let route = key.dispatch_index();
                let accepted = key.verify(&proof.bytes, Some(chain_hash))?;
                if accepted.output != proof.expected {
                    return Err(format!("block {block} returned unexpected public output").into());
                }
                let ms = clock.elapsed().as_secs_f64() * 1000.0;
                first.insert(index);
                let stage = if run == 0 { "first" } else { "warm" };
                let rss = memory_bytes(&fs::read_to_string("/proc/self/status")?, "VmRSS:")?;
                println!(
                    "VERIFY {stage} block={block} draw={} run={run} {route:?} {:.3} ms chain={} rss={rss} B",
                    run % draws.len(),
                    ms,
                    accepted.chain_config_hash,
                );
                verified += 1;
                max_ms = max_ms.max(ms);
                over += usize::from(ms > 105.0);
            }
            if run == 0 {
                for (index, proof) in &refusals {
                    let key = keys.get(index).ok_or("missing refusal catalog index")?;
                    let clock = Instant::now();
                    let Err(error) = key.verify(proof, Some(chain_hash)) else {
                        return Err(format!("refusal specimen accepted under key {index}").into());
                    };
                    let ms = clock.elapsed().as_secs_f64() * 1000.0;
                    println!("REFUSED key={index} {ms:.3} ms {error}");
                }
            }
        }
        refuse_unknown()?;
        let [entry_reads, path_reads, keyed_loads] =
            std::array::from_fn(|i| loads.counts()[i] - ready_counts[i]);
        println!(
            "DONE verifies={verified} first_keys={} max_ms={max_ms:.3} over_105_ms={over} request_entry_reads={entry_reads} request_path_reads={path_reads} request_key_loads={keyed_loads}",
            first.len(),
        );
        memory("after sweeps")?;
        if [entry_reads, path_reads, keyed_loads] != [0; 3] {
            return Err("the resident benchmark loaded a key after readiness".into());
        }
        Ok(())
    }
}

#[cfg(feature = "route2-160")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    benchmark::run()
}

#[cfg(not(feature = "route2-160"))]
fn main() -> std::process::ExitCode {
    eprintln!("Build with --features blake2b-320,ext4,security-160,route2-160");
    std::process::ExitCode::FAILURE
}
