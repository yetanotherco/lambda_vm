//! The K / C body crate's gates (stage 2): `prover/kc-body` has no features, no dependencies, no
//! `cfg`, no `static`, no `unsafe`, no `std`; its public API is the snapshot in `API.txt`; its
//! builder trait returns only its own opaque associated types.

use std::path::PathBuf;

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kc-body")
}

fn sources() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = std::fs::read_dir(crate_dir().join("src"))
        .expect("kc-body/src")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read_to_string(&p).expect("source"),
            )
        })
        .collect();
    v.sort();
    v
}

/// The public API, one item a line: every `pub` line, and every item of the builder trait.
fn api() -> String {
    let mut out = String::new();
    for (name, src) in sources() {
        let mut in_trait = false;
        for line in src.lines() {
            let t = line.trim();
            if t.starts_with("pub trait ") {
                in_trait = true;
            }
            let item = t.starts_with("pub ")
                || (in_trait && (t.starts_with("fn ") || t.starts_with("type ")));
            if item {
                out.push_str(&format!("{name}: {t}\n"));
            }
            if in_trait && t == "}" {
                in_trait = false;
            }
        }
    }
    out
}

#[test]
fn kc_body_crate_gates() {
    let toml = std::fs::read_to_string(crate_dir().join("Cargo.toml")).expect("Cargo.toml");
    assert!(!toml.contains("[features]"), "kc-body declares features");
    let deps = toml
        .split("[dependencies]")
        .nth(1)
        .expect("a [dependencies] section");
    let listed: Vec<&str> = deps
        .lines()
        .map(str::trim)
        .take_while(|l| !l.starts_with('['))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    assert!(
        listed.is_empty(),
        "kc-body depends on {listed:?} (allowlist: none)"
    );
    for section in ["[dev-dependencies]", "[build-dependencies]", "[target"] {
        assert!(!toml.contains(section), "kc-body has {section}");
    }
    let srcs = sources();
    assert!(srcs.iter().any(|(n, _)| n == "lib.rs"));
    for (name, src) in &srcs {
        for banned in [
            "#[cfg",
            "cfg!(",
            "cfg_attr",
            "static mut",
            "unsafe ",
            "unsafe{",
            "unsafe(",
            "thread_local",
            "std::",
            "extern crate std",
            "include!",
            "env!(",
            "Cell<",
            "RefCell",
            "Atomic",
            "as usize as",
            "as *",
        ] {
            assert!(
                !src.contains(banned),
                "kc-body/src/{name} contains `{banned}`"
            );
        }
    }
    // No `static` item (a `'static` lifetime is not one).
    for (name, src) in &srcs {
        for line in src.lines() {
            let t = line.trim_start();
            let t = t.strip_prefix("pub ").unwrap_or(t);
            let t = t.strip_prefix("pub(crate) ").unwrap_or(t);
            assert!(
                !t.starts_with("static "),
                "kc-body/src/{name} declares a static: {line}"
            );
        }
    }
    let lib = &srcs.iter().find(|(n, _)| n == "lib.rs").unwrap().1;
    assert!(lib.contains("#![no_std]") && lib.contains("#![forbid(unsafe_code)]"));
    let tr = &srcs.iter().find(|(n, _)| n == "tr.rs").expect("tr.rs").1;
    let mut bad = op_violations(&trait_ops(lib, "pub trait KcBuild"), &KCBUILD_EXCEPTIONS);
    bad.extend(op_violations(
        &trait_ops(tr, "pub trait Transcript<B: KcBuild>"),
        &TRANSCRIPT_EXCEPTIONS,
    ));
    assert!(
        bad.is_empty(),
        "builder / transcript operations that can hand the body something it could read:\n{}",
        bad.join("\n")
    );
    let want = std::fs::read_to_string(crate_dir().join("API.txt")).expect("API.txt");
    let got = api();
    assert_eq!(
        want, got,
        "kc-body's public API moved: review it, then make kc-body/API.txt exactly this:\n{got}"
    );
}

/// The named exceptions to the operation rules, each `op: item` (an item is a parameter, or
/// `-> return type`). Both builder exceptions are length-preserving or opaque: a run of hinted
/// words and a bit decomposition are exactly as many opaque wires as the count the body passed in
/// (the adapter asserts `len == count`), and that count is the plan's (the shapes and the format,
/// never the builder or instance data), so the length carries nothing the body did not hold and
/// nothing but wires flows back; the arena cursor is the builder's own opaque type, advanced by
/// the count the body passed (an out-parameter of an opaque type is as opaque as its return).
const KCBUILD_EXCEPTIONS: [&str; 4] = [
    "hint_run: -> Vec<Self::Ext>",
    "bit_dec: -> Vec<Self::Bit>",
    "hint_run: at: &mut Self::Cursor",
    "hint_word: at: &mut Self::Cursor",
];

/// The transcript's: every operation takes the builder it emits through (`b: &mut B`, whose own
/// operations the builder rules hold to opaque wires), and a query index is exactly `nbits`
/// opaque bits (the count the body passed, length-preserving as above).
const TRANSCRIPT_EXCEPTIONS: [&str; 1] = ["sample_index: -> Vec<B::Bit>"];

/// A trait's operations, one normalised signature each (`fn name(params) -> ret`, whitespace
/// collapsed, comments dropped): the trait starting at `header` in `src`.
fn trait_ops(src: &str, header: &str) -> Vec<String> {
    let body = src.split(header).nth(1).expect("the trait");
    let body = &body[..body.find("\n}").expect("trait end")];
    let code: String = body
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    code.split("fn ")
        .skip(1)
        .map(|it| {
            // The signature ends at the first `;` outside brackets (an array type holds one).
            let mut depth = 0i32;
            let end = it
                .char_indices()
                .find(|&(_, c)| {
                    match c {
                        '(' | '[' => depth += 1,
                        ')' | ']' => depth -= 1,
                        _ => {}
                    }
                    c == ';' && depth == 0
                })
                .map_or(it.len(), |(i, _)| i);
            format!(
                "fn {}",
                it[..end].split_whitespace().collect::<Vec<_>>().join(" ")
            )
        })
        .collect()
}

/// Every way an operation could hand its caller something readable, but the named `exceptions`:
/// a return that is not one of the trait's own opaque types (or an array of one), a mutable
/// reference parameter (an out-parameter: a `&mut usize`, a `&mut Vec<_>`, a `&mut bool` flows a
/// value back as surely as a return), a callback parameter (`impl` / `dyn` / `Fn*`: the
/// implementor could call it with a value), and a generic operation (its type parameter could be
/// either).
fn op_violations(ops: &[String], exceptions: &[&str]) -> Vec<String> {
    let mut bad = Vec::new();
    for line in ops {
        let name = line["fn ".len()..]
            .split(['(', '<'])
            .next()
            .unwrap_or("")
            .trim();
        if line["fn ".len()..]
            .trim_start_matches(name)
            .starts_with('<')
        {
            bad.push(format!("generic operation: {line}"));
        }
        // The parameters: between the first `(` and its match, split at top-level commas.
        let open = line.find('(').expect("a parameter list");
        let mut depth = 0i32;
        let mut close = open;
        let mut params = Vec::new();
        let mut at = open + 1;
        for (i, c) in line[open..].char_indices().map(|(i, c)| (open + i, c)) {
            match c {
                '(' | '[' | '<' => depth += 1,
                ')' | ']' | '>' if !(c == '>' && line[..i].ends_with('-')) => depth -= 1,
                _ => {}
            }
            if depth == 1 && c == ',' {
                params.push(line[at..i].trim());
                at = i + 1;
            }
            if depth == 0 {
                close = i;
                params.push(line[at..i].trim());
                break;
            }
        }
        for param in params {
            if param.is_empty() || ["&mut self", "&self", "self", "mut self"].contains(&param) {
                continue;
            }
            let ty = param.split_once(':').map_or(param, |(_, t)| t.trim());
            let named = exceptions.contains(&format!("{name}: {param}").as_str());
            let callback = ["impl ", "dyn ", "Fn(", "FnMut(", "FnOnce("]
                .iter()
                .any(|c| ty.contains(c));
            if callback {
                bad.push(format!("callback parameter `{param}`: {line}"));
            } else if ty.contains("&mut") && !named && param != "b: &mut B" {
                bad.push(format!("out-parameter `{param}`: {line}"));
            }
        }
        // The return: after the parameter list, up to a `where` clause.
        let rest = line[close + 1..].trim();
        let Some(ret) = rest.strip_prefix("->") else {
            // No return: nothing flows back to the body.
            continue;
        };
        let ret = ret.split(" where ").next().unwrap_or(ret).trim();
        if exceptions.contains(&format!("{name}: -> {ret}").as_str()) {
            continue;
        }
        // An array of the trait's own wires is as opaque as one.
        let inner = ret
            .strip_prefix('[')
            .and_then(|r| r.split_once(';'))
            .map_or(Some(ret), |(t, n)| {
                n.trim()
                    .trim_end_matches(']')
                    .parse::<usize>()
                    .is_ok()
                    .then_some(t.trim())
            });
        let opaque = inner.is_some_and(|t| {
            (t == "Self" || t.starts_with("Self::") || t.starts_with("B::"))
                && !t.contains(['(', '<', '[', ','])
        });
        if !opaque {
            bad.push(format!("returns `{ret}`: {line}"));
        }
    }
    bad
}

/// The operation rules are load-bearing: each way to hand the body a readable value is caught,
/// and today's exceptions pass only under their names.
#[test]
fn kc_gate_rejects_readable_channels() {
    let ops = trait_ops(
        "pub trait T {
    /// A doc line that says fn nothing.
    fn ok(&mut self, a: Self::Felt, xs: &[Self::Bit]) -> Self::Ext;
    fn ok_array(&mut self, a: Self::Felt) -> [Self::Bit; 32];
    fn ok_none(&mut self, label: &'static str);
    fn out_count(&mut self, a: Self::Felt, n: &mut usize) -> Self::Felt;
    fn out_vec(&mut self, out: &mut Vec<usize>);
    fn out_flag(&mut self, flag: &mut bool);
    fn back(&mut self, f: impl FnMut(u64));
    fn back_dyn(&mut self, f: &dyn Fn(u64));
    fn generic<T: From<u64>>(&mut self) -> Self::Felt;
    fn reads(&mut self, a: Self::Felt) -> bool;
    fn sized(&mut self, a: Self::Felt) -> Vec<Self::Bit>;
    fn tuple(&mut self) -> (Self::Felt, usize);
    fn named(&mut self, at: &mut Self::Cursor, count: usize) -> Vec<Self::Ext>;
}",
        "pub trait T",
    );
    assert_eq!(ops.len(), 13, "{ops:?}");
    let bad = op_violations(
        &ops,
        &["named: at: &mut Self::Cursor", "named: -> Vec<Self::Ext>"],
    );
    let flagged = |op: &str| {
        bad.iter()
            .any(|b| b.contains(&format!("fn {op}(")) || b.contains(&format!("fn {op}<")))
    };
    for op in ["ok", "ok_array", "ok_none", "named"] {
        assert!(!flagged(op), "{op} is fine: {bad:?}");
    }
    for op in [
        "out_count",
        "out_vec",
        "out_flag",
        "back",
        "back_dyn",
        "generic",
        "reads",
        "sized",
        "tuple",
    ] {
        assert!(flagged(op), "{op} must be refused: {bad:?}");
    }
    // Without its names the exception is refused like any other.
    let bare = op_violations(&ops, &[]);
    assert!(
        bare.iter().filter(|b| b.contains("fn named(")).count() == 2,
        "{bare:?}"
    );
}

/// The builder operations whose lowering asks a literal itself (one pooled zero each), every one
/// a [`kc_body::KcBuild`] op: a request made inside one is the op's, declared here.
const DECLARED_BUILDER_OPS: [&str; 3] = ["assert_eq", "assert_eq_ext", "pack_ext"];

/// The builder function holding line `line` of `builder.rs` (its innermost `fn` at or above it).
fn builder_fn_at(src: &str, line: u32) -> Option<String> {
    src.lines()
        .take(line as usize)
        .collect::<Vec<_>>()
        .iter()
        .rev()
        .find_map(|l| {
            let t = l.trim_start();
            let t = t.strip_prefix("pub ").unwrap_or(t);
            let t = t.strip_prefix("pub(crate) ").unwrap_or(t);
            t.strip_prefix("fn ")
                .map(|rest| rest.split(['(', '<']).next().unwrap_or("").to_string())
        })
}

/// ★ The census tripwire: every literal or pooled-constant request a K / C group body makes is
/// asked from the body crate (`kc-body/src`) or inside a declared builder operation
/// ([`DECLARED_BUILDER_OPS`]), so a new literal site on the K / C path outside the crate fails
/// here. Over every admitted K and C group of the hand-built default plans' closed blocks.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
#[test]
fn kc_literal_sites_are_declared() {
    use super::whir_block::words_tests;
    let builder = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/lfm/builder.rs"),
    )
    .expect("builder.rs");
    let mut groups: std::collections::BTreeMap<char, usize> = Default::default();
    let mut undeclared = Vec::new();
    for plan in [
        kc_fixture_plan(),
        words_tests::default_level_1_fixture_plan(),
    ] {
        for (class, sites) in plan.kc_literal_sites().expect("the closed block emits") {
            *groups.entry(class).or_default() += 1;
            assert!(
                !sites.is_empty(),
                "a {class} body asks no literal: the census is off"
            );
            for &(file, line, kind) in sites.keys() {
                let declared = if file.contains("kc-body/src/") {
                    true
                } else if file.ends_with("lfm/builder.rs") {
                    builder_fn_at(&builder, line)
                        .is_some_and(|f| DECLARED_BUILDER_OPS.contains(&f.as_str()))
                } else {
                    false
                };
                if !declared {
                    undeclared.push(format!("{class} {file}:{line} kind {kind}"));
                }
            }
        }
    }
    println!("KC TRIPWIRE groups by class {groups:?}");
    assert!(
        groups.contains_key(&'C') && groups.contains_key(&'K'),
        "an admitted K and C group each: {groups:?}"
    );
    undeclared.sort();
    undeclared.dedup();
    assert!(
        undeclared.is_empty(),
        "literal sites on the K / C path outside kc-body (port them, or declare a builder op):\n{}",
        undeclared.join("\n")
    );
}

/// The tripwire's plan: a hand-built default statement with one full C group (the slot's CPU
/// tables at its height) and one K group (KECCAK_RND tables at their height, closed by
/// LOCAL_BYTES), every other table packed as the prover packs.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
fn kc_fixture_plan() -> super::whir_block::WhirBlockPlan {
    use crate::block_whir::slot_plan::{SLOT_CPU_GROUP, SLOT_CPU_VARS, kind_of};
    let elf: &'static [u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let cpu: &[(usize, usize)] = &[(1 << SLOT_CPU_VARS, SLOT_CPU_GROUP)];
    let rnd: &[(usize, usize)] = &[(1 << 16, 2)];
    let one: &[(usize, usize)] = &[(1 << 4, 1)];
    let mix: Vec<(&str, &[(usize, usize)])> = vec![
        ("CPU", cpu),
        ("LT", &[(1 << 10, 1)]),
        ("BRANCH", &[(1 << 9, 1)]),
        ("MEMW_R", &[(1 << 10, 1)]),
        ("MEMW_W", &[(1 << 9, 1)]),
        (crate::tables::keccak_w::NAME, one),
        ("KECCAK_RND", rnd),
    ];
    let owned = super::whir_block::words_tests::mix_statement_with_groups(
        elf,
        &opts,
        &format,
        &mix,
        Vec::new(),
        1,
        &[],
        |airs, shapes| {
            let refs = airs.air_refs();
            let of = |kind: &str| -> Vec<usize> {
                (0..shapes.len())
                    .filter(|&i| kind_of(refs[i].name()) == kind)
                    .collect()
            };
            let (cpus, rnds) = (of("CPU"), of("KECCAK_RND"));
            let rest: Vec<usize> = (0..shapes.len())
                .filter(|i| !cpus.contains(i) && !rnds.contains(i))
                .collect();
            let rest_shapes: Vec<(usize, usize)> = rest.iter().map(|&i| shapes[i]).collect();
            let config = format.chain_config(shapes);
            let sizes = stark::multilinear_block::block_groups(
                &rest_shapes,
                config.format.stack,
                format.group_polys,
            )
            .expect("the rest packs");
            let mut groups: Vec<Vec<u32>> = Vec::new();
            let mut at = 0;
            for size in sizes {
                groups.push(rest[at..at + size].iter().map(|&i| i as u32).collect());
                at += size;
            }
            groups.push(cpus.iter().map(|&i| i as u32).collect());
            groups.push(rnds.iter().map(|&i| i as u32).collect());
            groups
        },
    );
    super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::merkle_cap::CapMux::Packed,
    )
    .expect("the tripwire's plan derives from its hand-built statement")
}

/// kcsound stage 2: every admitted K / C body of the hand-built default plans' closed blocks,
/// emitted through the value-blind pieces that dispatch (the local argue), is the pre-port
/// emission instruction for instruction and scope mark for scope mark.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
#[test]
fn kc_bodies_match_the_legacy_ones() {
    use super::whir_block::{KC_LEGACY, words_tests};
    let mut classes = Vec::new();
    for plan in [
        kc_fixture_plan(),
        words_tests::default_level_1_fixture_plan(),
    ] {
        let run = |legacy: bool| {
            KC_LEGACY.with(|l| l.set(legacy));
            let bodies = plan.kc_bodies().expect("the closed block emits");
            KC_LEGACY.with(|l| l.set(false));
            bodies
        };
        let (old, new) = (run(true), run(false));
        classes.extend(old.iter().map(|body| body.0));
        assert_eq!(old.len(), new.len(), "the same admitted groups");
        for (a, b) in old.iter().zip(&new) {
            assert!(
                a.1 == b.1 && a.3 == b.3,
                "a {} body's arena words or scope marks differ from its pre-port emission",
                a.0
            );
            assert!(
                a.2 == b.2,
                "a {} body's instructions differ from its pre-port emission ({} vs {}; first at {:?})",
                a.0,
                a.2.len(),
                b.2.len(),
                a.2.iter().zip(&b.2).position(|(x, y)| x != y)
            );
        }
    }
    assert!(
        classes.contains(&'K') && classes.contains(&'C'),
        "an admitted K and C body each: {classes:?}"
    );
}
