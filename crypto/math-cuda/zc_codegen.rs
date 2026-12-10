//! Build-time CUDA for the fused zerocheck's grid pass (`zc_grid01`) of the
//! tables exported under `zc_programs/`: each lowered program becomes one
//! straight-line base-field walk, so a thread holds its values in registers
//! instead of the interpreter's global slot file. Later rounds stay on the
//! interpreter. The runtime dispatches a session to these functions only when
//! its live program equals the exported one word for word
//! (`src/argue_fused/compiled.rs`).

use std::fmt::Write;
use std::fs;
use std::path::Path;

struct Walk {
    slots: usize,
    nodes: Vec<u64>,
    constants: Vec<u64>,
}

impl Walk {
    fn parse(text: &str) -> Self {
        let mut lines = text.trim_matches('\n').splitn(3, '\n');
        let slots = lines.next().unwrap().trim().parse().unwrap();
        let words = |line: Option<&str>| -> Vec<u64> {
            line.unwrap_or("")
                .split_ascii_whitespace()
                .map(|word| u64::from_str_radix(word, 16).unwrap())
                .collect()
        };
        let nodes = words(lines.next());
        let constants = words(lines.next());
        assert!(slots > 0 && nodes.len().is_multiple_of(2));
        Self {
            slots,
            nodes,
            constants,
        }
    }

    /// The base-field walk: the interpreter's `zc_grid01` switch unrolled.
    /// Op tags and packing are `sumcheck.cu`'s (`OP_FIXED` .. `OP_ACC`).
    fn emit(&self, out: &mut String, symbol: &str) {
        writeln!(
            out,
            "struct {symbol}_walk {{\n    __device__ __forceinline__ Fe3 operator()(const ZcGridPoint &args) const {{\n        Fe3 acc = ext3::zero();"
        )
        .unwrap();
        // The interpreter reuses a slot once its last reader has run: name each
        // definition separately so ptxas sees single assignments.
        let mut slots: Vec<Option<(usize, Option<u64>)>> = vec![None; self.slots];
        for (i, node) in self.nodes.chunks_exact(2).enumerate() {
            let (op, a) = (node[0] as u32, (node[0] >> 32) as usize);
            let (b, dst) = (node[1] as u32, (node[1] >> 32) as usize);
            let val = |slot: usize| {
                let (def, constant) = slots[slot].expect("slot read before definition");
                match constant {
                    Some(k) => format!("0x{k:x}ull"),
                    None => format!("v{def}"),
                }
            };
            match op {
                0 => {
                    slots[dst] = Some((i, Some(self.constants[a])));
                    continue;
                }
                6 => {
                    let v = if b == u32::MAX {
                        val(a)
                    } else {
                        format!("goldilocks::mul({}, args.factor({b}))", val(a))
                    };
                    writeln!(
                        out,
                        "        acc = ext3::add(acc, ext3::mul_base(args.beta({dst}), {v}));"
                    )
                    .unwrap();
                    continue;
                }
                _ => {}
            }
            let b = b as usize;
            let expr = match op {
                1 => format!("args.factor({a})"),
                2 => format!("goldilocks::add({}, {})", val(a), val(b)),
                3 => format!("goldilocks::sub({}, {})", val(a), val(b)),
                4 => format!("goldilocks::mul({}, {})", val(a), val(b)),
                5 => format!("goldilocks::neg({})", val(a)),
                _ => panic!("unknown fused opcode {op}"),
            };
            writeln!(out, "        const uint64_t v{i} = {expr};").unwrap();
            slots[dst] = Some((i, None));
        }
        writeln!(
            out,
            "        return acc;\n    }}\n}};\nZC_COMPILED_GRID({symbol})"
        )
        .unwrap();
    }

    fn rust(&self) -> String {
        format!(
            "Walk {{ nodes: &{:?}, constants: &{:?}, slots: {} }}",
            self.nodes, self.constants, self.slots
        )
    }
}

/// Emits `zc_grid_generated.cuh` (the walks) and `zc_programs.rs` (the
/// programs they were made from, for the runtime's exact match) into
/// `out_dir`. Returns the number of programs.
pub fn generate(manifest_dir: &Path, out_dir: &Path) -> usize {
    let dir = manifest_dir.join("zc_programs");
    println!("cargo:rerun-if-changed=zc_codegen.rs");
    println!("cargo:rerun-if-changed=zc_programs");
    let mut specs = String::from("static PROGRAMS: &[CompiledProgram] = &[\n");
    let mut cuda = String::new();
    let mut emitted = 0;
    let mut entries: Vec<_> = fs::read_dir(&dir)
        .map(|d| d.map(Result::unwrap).collect())
        .unwrap_or_default();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        if path.extension().is_none_or(|ext| ext != "zc") {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        assert!(
            name.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        );
        let text = fs::read_to_string(&path).unwrap();
        let mut walks = text.split("\n---\n").map(Walk::parse);
        let full = walks.next().unwrap();
        let split = walks.next().map(|low| [low, walks.next().unwrap()]);
        assert!(walks.next().is_none());
        full.emit(&mut cuda, &format!("zc_grid_{name}"));
        let rust_split = match &split {
            Some([low, high]) => {
                low.emit(&mut cuda, &format!("zc_grid_{name}_low"));
                high.emit(&mut cuda, &format!("zc_grid_{name}_high"));
                format!("Some([{}, {}])", low.rust(), high.rust())
            }
            None => "None".to_owned(),
        };
        writeln!(
            specs,
            "    CompiledProgram {{ name: {name:?}, full: {}, split: {rust_split} }},",
            full.rust()
        )
        .unwrap();
        emitted += 1;
    }
    specs.push_str("];\n");
    fs::write(out_dir.join("zc_programs.rs"), specs).unwrap();
    fs::write(out_dir.join("zc_grid_generated.cuh"), cuda).unwrap();
    emitted
}
