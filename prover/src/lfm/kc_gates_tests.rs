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

/// The older emitters of `src`, the ones the `ported_` tests compare the body crate with: every item
/// named `legacy_` at the top level or kept for tests and the 160-bit suite alone, each from its
/// first line to its closing one.
fn older_emitters(src: &str) -> String {
    const KEPT: &str = "#[cfg(any(test, feature = \"blake2b-256\", feature = \"blake2b-320\"))]";
    let mut out = String::new();
    let mut lines = src.lines().peekable();
    let mut kept = false;
    while let Some(line) = lines.next() {
        if line == KEPT {
            kept = true;
            continue;
        }
        // An attribute or a doc line between the two leaves the mark on the item it belongs to.
        if line.starts_with("#[") || line.starts_with("///") {
            continue;
        }
        let item = line
            .split(['(', ' ', '<', '{'])
            .any(|w| w.starts_with("legacy_"));
        if !line.starts_with([' ', '/', '}']) && (kept || item) && line.contains("fn ")
            || line.contains("mod legacy_") && !line.starts_with(' ')
        {
            out.push_str(line);
            out.push('\n');
            for l in lines.by_ref() {
                out.push_str(l);
                out.push('\n');
                if l == "}" {
                    break;
                }
            }
        }
        kept = false;
    }
    out
}

/// ★ The older emitters are the ones of the base the body crate was ported from. A `ported_` test
/// proves nothing when both of its sides move: a scope mark moved in both once left every K / C
/// group without its release record, with the test green. A change here needs its own argument that
/// the emission, marks included, is the same.
#[test]
fn the_older_emitters_have_not_moved() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/lfm");
    let mut h = blake3::Hasher::new();
    let mut found = Vec::new();
    for file in [
        "edsl.rs",
        "epoch.rs",
        "merkle_cap.rs",
        "preprocessed.rs",
        "transcript_replay.rs",
        "whir_air.rs",
        "whir_batch.rs",
        "whir_block.rs",
        "whir_bus.rs",
        "whir_chain.rs",
        "whir_fold.rs",
        "whir_poly.rs",
        "whir_program.rs",
        "whir_stacked.rs",
    ] {
        let src = std::fs::read_to_string(dir.join(file)).expect("source");
        let text = older_emitters(&src);
        for what in text.lines().filter(|l| !l.starts_with(' ') && *l != "}") {
            found.extend(
                what.split(['(', ' ', '<', '{'])
                    .find(|w| w.contains("emit_") || w.starts_with("legacy_"))
                    .map(str::to_owned),
            );
        }
        h.update(file.as_bytes());
        h.update(text.as_bytes());
    }
    for want in [
        "legacy_b3",
        "legacy_tr",
        "legacy_emit_grinding_check_live",
        "legacy_pack_digest",
        "legacy_emit_offset_ramp",
        "legacy_emit_combine",
        "legacy_emit_commit_ood_transcript",
        "legacy_emit_interaction",
        "legacy_emit_steps_for_air",
        "legacy_emit_chain",
        "legacy_ladders",
        "legacy_emit_weight_at",
        "legacy_emit_sumcheck_round",
        "emit_final_poly_phase",
        "emit_shift_claims",
        "emit_claim_queries",
        "emit_query_phase",
    ] {
        assert!(
            found.iter().any(|f| f == want),
            "{want} is not read: {found:?}"
        );
    }
    assert_eq!(h.finalize().to_hex().as_str(), OLDER_EMITTERS);
}

/// [`the_older_emitters_have_not_moved`]'s digest, taken on 38d1a8244 and moved on zf/designB-simplify:
/// the legacy batched hint lost the route 2 leaf's stream tail field (the same hints, `take` still runs),
/// its text form that field, and one path names `l1_counts` for `route2_counts`. The emission is the
/// same: the K / C bundles made from the release recordings are the release's but for the stamp.
const OLDER_EMITTERS: &str = "9f0e1ef16bdfff9c344b1542e955adf19b4e40b22fa7302cd8a08cc6f5b852e8";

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
///
/// `piece` (generic, a callback, a generic return) hands the body nothing it did not hold: the
/// callback is the body itself, called with the builder (whose operations these rules hold) and
/// the ports the body built (unchanged); the return is the body's own output or, replayed, the
/// template's out-wires rebuilt by the body crate's [`kc_body::piece::PieceOut::take`] in the
/// shape the body's own output had (opaque wires and the structure words a record of the same
/// key wrote). The type parameter is bound to `PieceOut`, a carrier trait (below).
const KCBUILD_EXCEPTIONS: [&str; 7] = [
    "hint_run: -> Vec<Self::Ext>",
    "bit_dec: -> Vec<Self::Bit>",
    "hint_run: at: &mut Self::Cursor",
    "hint_word: at: &mut Self::Cursor",
    "piece: <generic>",
    "piece: body: impl FnOnce(&mut Self, &piece::Ports<Self>) -> O",
    "piece: -> O",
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
            && !exceptions.contains(&format!("{name}: <generic>").as_str())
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
            if callback && !named {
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

/// The piece op passes only under its three names: without them it is refused as a generic
/// operation, a callback parameter and a non-opaque return.
#[test]
fn kc_gate_refuses_an_unnamed_piece() {
    let lib = &sources()
        .into_iter()
        .find(|(n, _)| n == "lib.rs")
        .unwrap()
        .1;
    let ops = trait_ops(lib, "pub trait KcBuild");
    let piece: Vec<String> = ops
        .iter()
        .filter(|o| o.starts_with("fn piece<"))
        .cloned()
        .collect();
    assert_eq!(piece.len(), 1, "{ops:?}");
    assert!(op_violations(&piece, &KCBUILD_EXCEPTIONS).is_empty());
    let bare = op_violations(&piece, &[]);
    assert_eq!(bare.len(), 3, "{bare:?}");
    for want in ["generic operation", "callback parameter", "returns `O`"] {
        assert!(bare.iter().any(|b| b.starts_with(want)), "{want}: {bare:?}");
    }
}

/// The crate's traits by role. The builder and the transcript follow [`op_violations`]; an input
/// trait ([`INPUT_TRAITS`]: the shapes the host hands in) takes `&self` and never names the
/// builder; every other trait is a probe and follows [`probe_violations`]. A trait in none of the
/// lists fails [`kc_traits_are_classified`]: a new trait is classified before it lands.
const BUILDER_TRAITS: [&str; 2] = ["KcBuild", "Transcript"];
/// A carrier moves wires across a piece boundary and nothing else: exactly `put` (its wires and
/// structure words appended) and `take` (rebuilt from them).
const CARRIER_TRAITS: [&str; 1] = ["PieceOut"];
const CARRIER_OPS: [&str; 2] = [
    "fn put(&self, w: &mut Wires<B>)",
    "fn take(w: &mut Wires<B>) -> Self",
];
const INPUT_TRAITS: [&str; 3] = ["TableIn", "BusIn", "AffineIn"];
const PROBE_TRAITS: [&str; 3] = ["ArgueProbe", "ChainProbe", "BodyProbe"];

/// Every `pub trait` of `srcs`: its name and its header (the declaration up to its `{`).
fn pub_traits(srcs: &[(String, String)]) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for (file, src) in srcs {
        for line in src.lines() {
            let Some(rest) = line.trim_start().strip_prefix("pub trait ") else {
                continue;
            };
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let header = line.trim_start().split('{').next().unwrap_or("").trim_end();
            out.push((file.clone(), name, header.to_string()));
        }
    }
    out
}

/// An operation's signature split: its name, whether it is generic, its parameters (top-level
/// commas) and its return type (`None`: no `->`).
fn split_sig(line: &str) -> (String, bool, Vec<String>, Option<String>) {
    let name = line["fn ".len()..]
        .split(['(', '<'])
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    let generic = line["fn ".len()..]
        .trim_start_matches(name.as_str())
        .starts_with('<');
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
            params.push(line[at..i].trim().to_string());
            at = i + 1;
        }
        if depth == 0 {
            close = i;
            params.push(line[at..i].trim().to_string());
            break;
        }
    }
    params.retain(|p| !p.is_empty());
    let ret = line[close + 1..]
        .trim()
        .strip_prefix("->")
        .map(|r| r.split(" where ").next().unwrap_or(r).trim().to_string());
    (name, generic, params, ret)
}

/// Every way a probe operation could feed something back into the body: a return (a probe
/// returns `()`: not even an opaque wire, which the body would then wire in), a generic
/// operation, a mutable reference parameter other than its own `&mut self` (the builder included:
/// a probe reads `&B`, it never emits through it), and a callback parameter. What a probe
/// receives (`&B`, wires, plan counts, the host's own read-only shapes) flows one way.
fn probe_violations(ops: &[String]) -> Vec<String> {
    let mut bad = Vec::new();
    for line in ops {
        let (_, generic, params, ret) = split_sig(line);
        if generic {
            bad.push(format!("generic probe: {line}"));
        }
        for param in &params {
            if ["&mut self", "&self"].contains(&param.as_str()) {
                continue;
            }
            let ty = param
                .split_once(':')
                .map_or(param.as_str(), |(_, t)| t.trim());
            if ["impl ", "dyn ", "Fn(", "FnMut(", "FnOnce("]
                .iter()
                .any(|c| ty.contains(c))
            {
                bad.push(format!("callback parameter `{param}`: {line}"));
            } else if ty.contains("&mut") || param.starts_with("mut ") || param == "self" {
                bad.push(format!("mutable parameter `{param}`: {line}"));
            }
        }
        if let Some(ret) = ret
            && ret != "()"
        {
            bad.push(format!("returns `{ret}`: {line}"));
        }
    }
    bad
}

/// Every way an input trait could depend on the builder: an operation not on `&self`, or one
/// that names the builder (`B` / `KcBuild`) or takes a mutable reference.
fn input_violations(ops: &[String]) -> Vec<String> {
    let mut bad = Vec::new();
    for line in ops {
        let (_, _, params, ret) = split_sig(line);
        if params.first().map(String::as_str) != Some("&self") {
            bad.push(format!("not on `&self`: {line}"));
        }
        let names_builder = |t: &str| {
            t.contains("KcBuild")
                || t.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .any(|w| w == "B")
        };
        for param in params.iter().skip(1) {
            if param.contains("&mut") || names_builder(param) {
                bad.push(format!("parameter `{param}`: {line}"));
            }
        }
        if ret.as_deref().is_some_and(names_builder) {
            bad.push(format!("returns the builder's type: {line}"));
        }
    }
    bad
}

/// The role rules over `srcs`' traits: an unclassified trait, a probe that can feed the body, an
/// input trait that can read the builder.
fn trait_role_violations(srcs: &[(String, String)]) -> Vec<String> {
    let mut bad = Vec::new();
    for (file, name, header) in pub_traits(srcs) {
        let src = &srcs.iter().find(|(f, _)| *f == file).expect("its file").1;
        if PROBE_TRAITS.contains(&name.as_str()) {
            bad.extend(
                probe_violations(&trait_ops(src, &header))
                    .into_iter()
                    .map(|v| format!("{file} {name}: {v}")),
            );
        } else if INPUT_TRAITS.contains(&name.as_str()) {
            bad.extend(
                input_violations(&trait_ops(src, &header))
                    .into_iter()
                    .map(|v| format!("{file} {name}: {v}")),
            );
        } else if CARRIER_TRAITS.contains(&name.as_str()) {
            for op in trait_ops(src, &header) {
                if !CARRIER_OPS.contains(&op.as_str()) {
                    bad.push(format!(
                        "{file} {name}: a carrier op other than put / take: {op}"
                    ));
                }
            }
        } else if !BUILDER_TRAITS.contains(&name.as_str()) {
            bad.push(format!(
                "{file}: trait `{name}` has no role (builder, input or probe)"
            ));
        }
    }
    bad
}

/// ★ The probe gate: every trait of the body crate has a role, every probe (each of
/// [`PROBE_TRAITS`], today the argue's, the chain's and the body's stage marks) receives the
/// builder as `&B` and returns nothing, and every input trait is `&self` without the builder. A
/// probe cannot feed anything back into the body.
#[test]
fn kc_traits_are_classified() {
    let srcs = sources();
    let found: Vec<String> = pub_traits(&srcs).into_iter().map(|t| t.1).collect();
    for name in PROBE_TRAITS
        .iter()
        .chain(&INPUT_TRAITS)
        .chain(&BUILDER_TRAITS)
        .chain(&CARRIER_TRAITS)
    {
        assert!(
            found.iter().any(|f| f == name),
            "trait {name} is gone: {found:?}"
        );
    }
    let bad = trait_role_violations(&srcs);
    assert!(bad.is_empty(), "trait role violations:\n{}", bad.join("\n"));
}

/// The probe gate is load-bearing: each way a probe could feed the body, each way an input trait
/// could read the builder, and an unclassified trait are refused.
#[test]
fn kc_probe_gate_rejects_feedback() {
    let probe = "pub trait BodyProbe<B: KcBuild> {
    /// fn in a doc line.
    fn ok(&mut self, b: &B);
    fn ok_plan(&mut self, b: &B, round: usize, padded: bool, global: Option<&U>);
    fn ok_wires(&mut self, e: B::Ext, bits: &[B::Bit]);
    fn ok_unit(&self) -> ();
    fn wire_back(&mut self, b: &B) -> B::Ext;
    fn flag_back(&mut self) -> bool;
    fn emits(&mut self, b: &mut B);
    fn out(&mut self, n: &mut usize);
    fn cb(&mut self, f: impl FnMut(u64));
    fn cb_dyn(&mut self, f: &dyn Fn(u64));
    fn generic<T>(&mut self, t: T);
    fn by_value(self);
}";
    let ops = trait_ops(probe, "pub trait BodyProbe<B: KcBuild>");
    assert_eq!(ops.len(), 12, "{ops:?}");
    let bad = probe_violations(&ops);
    let flagged = |op: &str| {
        bad.iter()
            .any(|b| b.contains(&format!("fn {op}(")) || b.contains(&format!("fn {op}<")))
    };
    for op in ["ok", "ok_plan", "ok_wires", "ok_unit"] {
        assert!(!flagged(op), "{op} is fine: {bad:?}");
    }
    for op in [
        "wire_back",
        "flag_back",
        "emits",
        "out",
        "cb",
        "cb_dyn",
        "generic",
        "by_value",
    ] {
        assert!(flagged(op), "{op} must be refused: {bad:?}");
    }
    let input = "pub trait TableIn<L> {
    fn ok(&self) -> usize;
    fn ok_iter(&self, j: usize) -> impl Iterator<Item = L>;
    fn reads(&self, b: &B) -> usize;
    fn wire(&self) -> B::Ext;
    fn mutates(&mut self) -> usize;
    fn out(&self, n: &mut usize);
}";
    let bad = input_violations(&trait_ops(input, "pub trait TableIn<L>"));
    for op in ["ok", "ok_iter"] {
        assert!(
            !bad.iter().any(|b| b.contains(&format!("fn {op}("))),
            "{op}: {bad:?}"
        );
    }
    for op in ["reads", "wire", "mutates", "out"] {
        assert!(
            bad.iter().any(|b| b.contains(&format!("fn {op}("))),
            "{op}: {bad:?}"
        );
    }
    let srcs = vec![
        ("a.rs".to_string(), probe.to_string()),
        (
            "b.rs".to_string(),
            "pub trait Sneak<B: KcBuild> {\n    fn give(&mut self) -> B::Ext;\n}".to_string(),
        ),
    ];
    let bad = trait_role_violations(&srcs);
    assert!(
        bad.iter().any(|b| b.contains("trait `Sneak` has no role")),
        "{bad:?}"
    );
    assert!(bad.iter().any(|b| b.contains("fn wire_back(")), "{bad:?}");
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
    use super::whir_block::{KC_AFF_FLIP, KC_DECODED, KC_ENTRY_FLIP, KC_LEGACY, words_tests};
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
        // The K / C arm on its key's bytes, decoded (head, tables from the release by kind and
        // checked against their digests, rows, config), emits the same.
        KC_DECODED.with(|d| d.set(true));
        let decoded = plan.kc_bodies();
        KC_DECODED.with(|d| d.set(false));
        let decoded = decoded.expect("the closed block emits on its decoded keys");
        assert_eq!(decoded.len(), new.len(), "the same admitted groups");
        for (a, b) in decoded.iter().zip(&new) {
            assert!(
                a.1 == b.1 && a.3 == b.3,
                "a {} body's arena words or scope marks differ on its decoded key",
                a.0
            );
            let first = a.2.iter().zip(&b.2).position(|(x, y)| x != y);
            assert!(
                a.2 == b.2,
                "a {} body's instructions differ on its decoded key ({} vs {}; first at {first:?}: {:?})",
                a.0,
                a.2.len(),
                b.2.len(),
                first.map(|i| (&a.2[i], &b.2[i]))
            );
        }
        // The decoded arm's affine branches are its key's: one flipped unit flag moves its body.
        if !new.is_empty() {
            KC_DECODED.with(|d| d.set(true));
            KC_AFF_FLIP.with(|f| f.set(true));
            let flipped = plan.kc_bodies();
            KC_AFF_FLIP.with(|f| f.set(false));
            KC_DECODED.with(|d| d.set(false));
            assert!(
                flipped.as_ref() != Ok(&new),
                "a K / C body ignores its key's affine decisions"
            );
            // Its fork entry is its key's: a prologue digest or an entry transcript the builder
            // and the front do not hold is refused; its commit label moves its body.
            for (flip, what) in [(1u8, "prologue"), (2, "entry transcript")] {
                KC_DECODED.with(|d| d.set(true));
                KC_ENTRY_FLIP.with(|f| f.set(flip));
                let flipped = plan.kc_bodies();
                KC_ENTRY_FLIP.with(|f| f.set(0));
                KC_DECODED.with(|d| d.set(false));
                assert!(
                    flipped.is_err(),
                    "a K / C body on a key whose {what} differs was emitted"
                );
            }
            KC_DECODED.with(|d| d.set(true));
            KC_ENTRY_FLIP.with(|f| f.set(3));
            let flipped = plan.kc_bodies();
            KC_ENTRY_FLIP.with(|f| f.set(0));
            KC_DECODED.with(|d| d.set(false));
            assert!(
                flipped.as_ref() != Ok(&new),
                "a K / C body ignores its key's commit label"
            );
        }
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

/// ★ The classifier's cached digests are the computed ones (kcsound item 3): on the hand-built
/// default plan derived and classified under its release shape table, every local split whose
/// buses are its release entries' names its source ([`super::whir_block::ClassSrc`]), and every
/// admitted K / C group's key and literal lanes, taken twice with the caches (the second from
/// them), are the ones taken with every digest computed (`KC_CACHE_OFF`): the class buses' (tag
/// 7), the own buses' (8), the DAGs' (12) and the fixed rows' (13). A group with an instance-kind
/// table (the C group's CPU tables, held by the release table) names no source.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
#[test]
fn kc_cached_keys_are_the_computed_ones() {
    use super::whir_block::KC_CACHE_OFF;
    use super::whir_block::s2::SHAPES;
    let elf: &'static [u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let table = super::whir_block::lean_plan::release_table(elf).expect("the release table");
    SHAPES.with(|s| s.set(Some(table)));
    let plan = kc_fixture_plan();
    let (sources, instances) = plan.kc_class_sources();
    let calls = |off: bool| {
        KC_CACHE_OFF.with(|c| c.set(off));
        let calls = plan.kc_calls();
        KC_CACHE_OFF.with(|c| c.set(false));
        calls.expect("the closed block classifies")
    };
    let (computed, first, second) = (calls(true), calls(false), calls(false));
    SHAPES.with(|s| s.set(None));
    assert!(
        sources.iter().any(|&(_, src)| src),
        "no local split names its source: {sources:?}"
    );
    // An instance kind's bus is its block's: a group with one, its shape held, names no source.
    assert!(
        !instances.is_empty(),
        "a group with a held instance-kind table"
    );
    for (g, src) in &instances {
        assert!(
            src.is_none(),
            "group {g} (an instance kind) names a source: {src:?}"
        );
    }
    assert!(!computed.is_empty(), "an admitted K / C group");
    for taken in [&first, &second] {
        assert_eq!(taken.len(), computed.len(), "the same admitted groups");
        for (a, b) in taken.iter().zip(&computed) {
            assert!(
                a.0 == b.0 && a.1 == b.1,
                "group {}: a cached key differs",
                a.0
            );
            assert!(a.2 == b.2, "group {}: cached literal lanes differ", a.0);
        }
    }
}

/// ★ The K / C body's inputs from the format and the frame are in its key (key tag 11): for every
/// admitted K / C group of the hand-built default plans' closed blocks the key's last section
/// ([`super::kc_shape::KcShape::config_section`]) is [`super::whir_block::kc::put_config_in`] of the
/// group's [`super::whir_block::KcConfigIn`], the one the K / C arm reads, and decodes back to it
/// ([`super::whir_block::kc::decode_config_in`]); the encoding separates a change of any field.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
#[test]
fn kc_key_holds_the_body_config() {
    use super::kc_shape::{KC_SHAPE_DOMAIN, KeyW};
    use super::whir_block::kc::{decode_config_in, decode_head, put_config_in};
    use super::whir_block::{KcConfigIn, kc_config_variants, words_tests};
    let enc = |c: &KcConfigIn| {
        let mut w = KeyW::new();
        w.tag(11);
        put_config_in(&mut w, c);
        w.finish().as_bytes()[KC_SHAPE_DOMAIN.len()..].to_vec()
    };
    let mut seen = 0;
    for plan in [
        kc_fixture_plan(),
        words_tests::default_level_1_fixture_plan(),
    ] {
        for (g, key) in plan.kc_keys().expect("the closed block classifies") {
            let config = plan.kc_config_in(g).expect("a batched argue");
            let tail = enc(&config);
            let section = key.config_section().expect("a config section");
            assert_eq!(
                section, tail,
                "group {g}: its key's last section is not its body's config inputs"
            );
            // The section decodes to the same inputs (the encoding is canonical, so equal bytes).
            let decoded = decode_config_in(section).expect("the section decodes");
            assert_eq!(
                enc(&decoded),
                tail,
                "group {g}: decode is not encode's inverse"
            );
            assert_eq!(decoded.chain, config.chain);
            // The head (tags 1-6) decodes to the arm's layout, counts and table count.
            let head = decode_head(key.as_bytes()).expect("the head decodes");
            let (layout, dw, cap, tables) = plan.kc_head_expect(g);
            assert_eq!(head.layout.placements(), layout.placements());
            assert_eq!(head.layout.num_polys(), layout.num_polys());
            assert_eq!(head.layout.n_stack(), layout.n_stack());
            assert_eq!((head.digest_words, head.ladder_cap), (dw, cap));
            assert_eq!(head.tables.len(), tables);
            assert!(
                decode_head(&key.as_bytes()[..64]).is_none(),
                "a cut head decodes"
            );
            // A malformed section is refused: cut short, or with a byte too many.
            assert!(decode_config_in(&section[..section.len() - 1]).is_none());
            assert!(decode_config_in(&[section, &[0]].concat()).is_none());
            let variants = kc_config_variants(&config);
            assert_eq!(variants.len(), 20);
            for (name, v) in variants {
                assert_ne!(
                    enc(&v),
                    tail,
                    "group {g}: a change of `{name}` leaves the key"
                );
            }
            seen += 1;
        }
    }
    assert!(seen >= 2, "admitted K / C groups: {seen}");
    // A head whose layout its columns' heights do not rebuild is refused.
    let head = |offset: usize| {
        let mut w = KeyW::new();
        w.tag(1);
        w.tag(b'K');
        w.tag(2);
        for byte in [0, 1, 1, 1, 0, 0] {
            w.tag(byte);
        }
        w.tag(3);
        w.bool(false);
        w.tag(4);
        w.usize(0);
        w.tag(5);
        for x in [4, 1, 2, 0, 0, 3, 4, 0, offset, 3, 4] {
            w.usize(x);
        }
        w.tag(6);
        for x in [1, 1, 2] {
            w.usize(x);
        }
        w.opt_usize(None);
        w.tag(7);
        w.finish()
    };
    assert!(decode_head(head(8).as_bytes()).is_some());
    assert!(decode_head(head(9).as_bytes()).is_none());
}

/// ★ Each table's constraint DAG, as the body reads it, is in its group's key (tag 12, a digest):
/// for every admitted K / C group of the hand-built default plans' closed blocks the key holds each
/// table's [`super::whir_block::kc::table_in_digest`]; and the digest separates a change of one
/// step, one root, one selector tail or one factor.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
#[test]
fn kc_key_holds_the_table_irs() {
    use kc_body::air::Step;
    use kc_body::argue::{Source, TableIn};

    use super::whir_block::kc::table_in_digest;
    use super::whir_block::{KC_DECODED, KC_IR_FLIP, words_tests};
    use crate::tables::types::FEE;

    #[derive(Clone)]
    struct Fake {
        steps: Vec<Step<FEE>>,
        roots: Vec<(u32, Option<usize>)>,
        selectors: Vec<usize>,
        kinds: Vec<Option<Source>>,
    }
    impl TableIn<FEE> for Fake {
        fn num_vars(&self) -> usize {
            4
        }
        fn num_columns(&self) -> usize {
            2
        }
        fn steps(&self) -> impl ExactSizeIterator<Item = Step<FEE>> {
            self.steps.clone().into_iter()
        }
        fn roots(&self) -> impl ExactSizeIterator<Item = (u32, Option<usize>)> {
            self.roots.clone().into_iter()
        }
        fn selectors(&self) -> impl ExactSizeIterator<Item = usize> {
            self.selectors.clone().into_iter()
        }
        fn kinds(&self) -> impl ExactSizeIterator<Item = Option<Source>> + Clone {
            self.kinds.clone().into_iter()
        }
    }
    let base = Fake {
        steps: vec![
            Step::Var(0),
            Step::Fixed(kc_body::ConstUse::Pool(FEE::from(3u64))),
            Step::Mul(0, 1),
            Step::Neg(2),
        ],
        roots: vec![(3, Some(0))],
        selectors: vec![1],
        kinds: vec![
            Some(Source {
                column: 0,
                offset: 0,
            }),
            None,
        ],
    };
    let d = table_in_digest(&base);
    let mut variants = Vec::new();
    let mut v = base.clone();
    v.steps[1] = Step::Fixed(kc_body::ConstUse::Pool(FEE::from(4u64)));
    variants.push(("constant", v));
    let mut v = base.clone();
    v.steps[2] = Step::Add(0, 1);
    variants.push(("op", v));
    let mut v = base.clone();
    v.roots[0].1 = None;
    variants.push(("root selector", v));
    let mut v = base.clone();
    v.selectors[0] = 2;
    variants.push(("selector tail", v));
    let mut v = base.clone();
    v.kinds[0] = Some(Source {
        column: 0,
        offset: 1,
    });
    variants.push(("factor offset", v));
    for (name, v) in variants {
        assert_ne!(
            table_in_digest(&v),
            d,
            "a change of the {name} leaves the digest"
        );
    }
    let mut seen = 0;
    for plan in [
        kc_fixture_plan(),
        words_tests::default_level_1_fixture_plan(),
    ] {
        for (g, key, digests) in plan
            .kc_keys_with_irs()
            .expect("the closed block classifies")
        {
            for d in digests {
                assert!(
                    key.as_bytes().windows(d.len()).any(|w| w == d),
                    "group {g}: a table's DAG digest is not in its key"
                );
            }
            seen += 1;
        }
    }
    // The arm on its decoded key refuses a table whose DAG differs from its keyed digest.
    let plan = kc_fixture_plan();
    KC_DECODED.with(|d| d.set(true));
    KC_IR_FLIP.with(|f| f.set(true));
    let refused = plan.kc_bodies();
    KC_IR_FLIP.with(|f| f.set(false));
    KC_DECODED.with(|d| d.set(false));
    assert!(
        refused
            .as_ref()
            .is_err_and(|e| e.contains("differs from its key's digest")),
        "a table off its keyed DAG digest was taken: {:?}",
        refused.map(|b| b.len())
    );
    assert!(seen >= 2, "admitted K / C groups: {seen}");
}

/// ★ A K / C body leaves no pooled request to the pool (item 3(b)): for every admitted K / C group
/// of the hand-built default plans' closed blocks (a closed pool, as the admission requires) the
/// body asks every bus id, DAG constant and opening constant as a decided row (`Release` /
/// `Fresh`, the builder asserting each), none as `Pool`; the rows it takes are its key's tag-13
/// section ([`super::kc_shape::KcShape::rows_section`]) and decode back from it (a malformed
/// section is refused); and a body on one flipped row is refused.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
#[test]
fn kc_bodies_take_their_keys_pool_rows() {
    use super::kc_shape::{KC_SHAPE_DOMAIN, KeyW};
    use super::whir_block::kc::{decode_rows, put_rows};
    use super::whir_block::{KC_PROLOGUE_DROP, KC_ROW_FLIP, KC_ROWS_TAKEN, KcRows, words_tests};
    let enc = |r: &KcRows| {
        let mut w = KeyW::new();
        w.tag(13);
        put_rows(&mut w, r);
        w.finish().as_bytes()[KC_SHAPE_DOMAIN.len()..].to_vec()
    };
    let (mut seen, mut decided, mut release) = (0, 0u64, 0u64);
    for plan in [
        kc_fixture_plan(),
        words_tests::default_level_1_fixture_plan(),
    ] {
        for (g, class, asks) in plan.kc_body_asks().expect("the closed block emits") {
            println!(
                "KC ASKS group {g} {class}: pool / release / fresh / code held / code lacked / code keyed {asks:?}"
            );
            assert_eq!(
                asks[0], 0,
                "group {g}: a {class} body left a request to the pool"
            );
            assert_eq!(
                (asks[4], asks[5]),
                (0, asks[3]),
                "group {g}: a {class} body's code constants are not all its key's prologue rows"
            );
            decided += asks[1] + asks[2] + asks[5];
            release += asks[1];
        }
        KC_ROWS_TAKEN.with(|t| t.borrow_mut().clear());
        let bodies = plan.kc_bodies().expect("the closed block emits");
        let taken = KC_ROWS_TAKEN.with(|t| std::mem::take(&mut *t.borrow_mut()));
        let keys = plan.kc_keys().expect("the closed block classifies");
        assert_eq!(keys.len(), bodies.len(), "a key per admitted body");
        assert_eq!(taken.len(), keys.len(), "every admitted body takes rows");
        for ((g, key), (tg, rows)) in keys.iter().zip(&taken) {
            assert_eq!(g, tg, "the same group");
            let section = key.rows_section().expect("a rows section");
            assert_eq!(
                section,
                enc(rows),
                "group {g}: its key's rows are not the ones its body took"
            );
            assert_eq!(
                decode_rows(section).as_ref(),
                Some(rows),
                "group {g}: the rows do not decode back"
            );
            assert!(decode_rows(&section[..section.len() - 1]).is_none());
            assert!(decode_rows(&[section, &[0]].concat()).is_none());
            // The first table's fixed-rows digest (after the tag, the table count and the digest's
            // length), one bit off: a digest no classifier took names no rows.
            let mut unknown = section.to_vec();
            unknown[1 + 8 + 8] ^= 1;
            assert!(
                decode_rows(&unknown).is_none(),
                "group {g}: an unknown fixed-rows digest decoded"
            );
            assert!(
                rows.fixed.iter().flatten().next().is_some(),
                "group {g}: no DAG constant"
            );
            assert_eq!(rows.admit(), Ok(()), "group {g}: admitted rows");
            let mut fresh = rows.clone();
            fresh.codes[0].1 = None;
            assert!(fresh.admit().is_err(), "group {g}: a fresh code admitted");
            let mut fresh = rows.clone();
            *fresh
                .own
                .iter_mut()
                .flatten()
                .next()
                .expect("an own bus id") = None;
            assert!(fresh.admit().is_err(), "group {g}: a fresh bus id admitted");
            seen += 1;
        }
        if keys.is_empty() {
            continue;
        }
        KC_ROW_FLIP.with(|f| f.set(true));
        let flipped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| plan.kc_bodies()));
        KC_ROW_FLIP.with(|f| f.set(false));
        assert!(
            !matches!(flipped, Ok(Ok(_))),
            "a K / C body on a flipped row was emitted"
        );
        // A code constant's row off the pool's: the body is refused.
        KC_PROLOGUE_DROP.with(|d| d.set(3));
        let moved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| plan.kc_bodies()));
        KC_PROLOGUE_DROP.with(|d| d.set(0));
        assert!(
            !matches!(moved, Ok(Ok(_))),
            "a K / C body on a moved code row was emitted"
        );
        // A prologue lacking one code constant or one bus id: no group is replay-eligible, and
        // each body takes today's emission (its requests the pool's).
        for drop in [1u8, 2] {
            KC_PROLOGUE_DROP.with(|d| d.set(drop));
            let keys = plan.kc_keys();
            let asks = plan.kc_body_asks();
            KC_PROLOGUE_DROP.with(|d| d.set(0));
            assert!(
                keys.expect("the closed block classifies").is_empty(),
                "drop {drop}: a group admitted over a prologue lacking its constant"
            );
            for (g, class, asks) in asks.expect("the closed block emits") {
                assert!(
                    asks[0] > 0 && asks[1] + asks[2] + asks[5] == 0,
                    "drop {drop}: group {g} {class} took decided rows: {asks:?}"
                );
            }
        }
    }
    assert!(seen >= 2, "admitted K / C groups: {seen}");
    assert!(
        decided > 0 && release > 0,
        "decided requests {decided}, release rows {release}"
    );
}

/// kcsound9: every code constant a K / C body can take is a release constant, so the admission's
/// prologue fact ([`super::whir_block::KcRows::admit`]) holds on every closed block whose prologue
/// is the release's.
#[test]
fn kc_code_catalog_is_released() {
    use super::kc_adapter::{canonical, kc_code_catalog};
    let release: std::collections::HashSet<[u64; 4]> = super::l1_release::release_words()
        .into_iter()
        .map(canonical)
        .collect();
    let catalog = kc_code_catalog();
    assert!(catalog.len() >= 16, "the catalog: {}", catalog.len());
    assert!(
        catalog.windows(2).all(|w| w[0] < w[1]),
        "ascending, distinct"
    );
    for w in catalog {
        assert!(
            release.contains(w),
            "a code constant {w:?} is not a release constant"
        );
    }
}

/// kcsound9: the K / C key's prologue (tag 10) as the decoded arm reads it, from the builder's
/// closed pool, is the harness's: the release constants' digest in program order.
#[cfg(all(feature = "parallel", not(feature = "blake2b-320")))]
#[test]
fn kc_key_prologue_is_the_closed_pool() {
    use super::builder::census_hook as hook;
    use super::designb_host::sched2::{prologue_digest, prologue_digest_of};
    let plan = kc_fixture_plan();
    let mut b = plan.closed_block_builder();
    let mut at = 0u32;
    hook::ON.with(|x| x.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let front = plan.s2_emit_front_of(super::whir_block::PartsOf::Closed, &mut b, &mut at);
    hook::ON.with(|x| x.set(false));
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    front.expect("the front emits");
    let piece = b.seal();
    let end = marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .expect("the release prologue's end");
    let pool = b.closed_prologue().expect("a closed pool");
    assert!(pool.len() >= 500, "the release prologue: {}", pool.len());
    assert_eq!(
        prologue_digest_of(&pool),
        prologue_digest(&piece.instrs[..end]),
        "the closed pool is not the release prologue"
    );
}

/// ★ The prologue's digest is its layout: programs whose prepared roots differ share it, and a moved
/// constant, another word of the VM's list, a root in the place of one, or a root more does not. The
/// macros' key suffix ([`super::designb_host::sched2::release_rel`]) follows the same rule.
#[cfg(all(feature = "parallel", any(not(feature = "blake2b-320"), feature = "canon-tiers")))]
#[test]
fn the_prologues_digest_holds_no_programs_root() {
    use super::builder::LfmBuilder;
    use super::designb_host::sched2::{prologue_digest_of, release_rel};
    use super::word::LfmWord;
    let word = |x: u64| -> LfmWord { core::array::from_fn(|i| (x + i as u64).into()) };
    let vm = super::l1_release::release_words();
    let of = |words: &[LfmWord]| {
        let mut b = LfmBuilder::new().with_uniform_literals(true);
        b.intern_release(words);
        let end = b.instrs().len();
        let rel = release_rel(b.instrs(), end);
        b.close_pool();
        (
            prologue_digest_of(&b.closed_prologue().expect("closed")),
            rel,
        )
    };
    let with =
        |roots: &[u64]| [&vm[..], &roots.iter().map(|&r| word(r)).collect::<Vec<_>>()].concat();
    let a = of(&with(&[1_000_003, 2_000_003]));
    assert_eq!(a, of(&with(&[5_000_011, 7_000_003])), "two programs' roots");
    let mut other = with(&[1_000_003, 2_000_003]);
    other[3] = word(9_000_001);
    let mut swapped = with(&[1_000_003, 2_000_003]);
    swapped.swap(3, 4);
    for (what, words) in [
        ("a root more", with(&[1_000_003, 2_000_003, 3_000_003])),
        ("a root less", with(&[1_000_003])),
        ("a word of the list replaced", other),
        ("two words of the list swapped", swapped),
    ] {
        let b = of(&words);
        assert!(a.0 != b.0 && a.1 != b.1, "{what}");
    }
}

/// Every piece body's names: per call of `piece`, the function that makes it and each lowercase name its closure
/// mentions that is not a method, a field, a function, a macro or a path, sorted. The closure's own
/// locals are among them: a name more is a change either way.
fn piece_body_names(src: &str) -> Vec<(String, Vec<String>)> {
    let code: String = src
        .lines()
        .map(|l| l.split("//").next().unwrap_or("").to_string() + "\n")
        .collect();
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = [".piece(", "::piece("]
        .iter()
        .filter_map(|call| {
            code[at..]
                .find(call)
                .map(|i| at + i + call.len() - "piece(".len())
        })
        .min()
    {
        let emitter = code[..i]
            .rfind("fn ")
            .map(|f| &code[f + 3..])
            .and_then(|f| f.split(['<', '(']).next())
            .expect("a piece is called in a function")
            .to_string();
        let open = i + "piece".len();
        let mut depth = 0usize;
        let end = code[open..]
            .char_indices()
            .find_map(|(k, c)| {
                match c {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    _ => {}
                }
                (depth == 0).then_some(open + k)
            })
            .expect("a call ends");
        let call = &code[open + 1..end];
        let body = &call[call.find('|').expect("a piece's body is a closure")..];
        let bytes = body.as_bytes();
        let mut names = std::collections::BTreeSet::new();
        let mut k = 0;
        while k < bytes.len() {
            if !(bytes[k].is_ascii_alphabetic() || bytes[k] == b'_') {
                k += 1;
                continue;
            }
            let from = k;
            while k < bytes.len() && (bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_') {
                k += 1;
            }
            let name = &body[from..k];
            let before = body[..from].trim_end();
            let after = body[k..].trim_start();
            let member = before.ends_with('.') && !before.ends_with("..");
            let called = after.starts_with('(') || after.starts_with('!');
            let path = after.starts_with("::") || before.ends_with("::");
            let number = from > 0 && bytes[from - 1].is_ascii_digit();
            let word = [
                "as", "else", "false", "for", "if", "in", "let", "match", "move", "mut", "ref",
                "return", "true", "usize", "u64", "while", "_",
            ];
            if name.starts_with(|c: char| c.is_ascii_lowercase() || c == '_')
                && !(member || called || path || number || word.contains(&name))
            {
                names.insert(name.to_string());
            }
        }
        out.push((emitter, names.into_iter().collect()));
        at = end;
    }
    out
}

/// ★ What each piece's body mentions is pinned. A template stands for its body at every call of its
/// key, for any program, so a body may read its key's words and literals and its ports alone: a
/// closure can capture anything else in scope and no compiler error says so. A name that appears
/// here for the first time must be a key word, a key literal, a port, a value made in the body from
/// them, or a value the emission does not read.
#[test]
fn a_pieces_body_names_what_its_key_and_ports_hold() {
    let mut found: Vec<String> = Vec::new();
    let batch = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/lfm/whir_batch.rs"),
    )
    .expect("source");
    for (file, src) in sources()
        .into_iter()
        .chain([("whir_batch.rs".into(), batch)])
    {
        for (emitter, names) in piece_body_names(&src) {
            found.push(format!("{file} {emitter}: {}", names.join(" ")));
        }
    }
    let want: Vec<&str> = include_str!("testdata/piece_body_names.txt")
        .lines()
        .collect();
    assert_eq!(found, want, "\n{}\n", found.join("\n"));
}

/// The reader of a piece's names sees a captured value, and takes no method, field or function.
#[test]
fn a_captured_name_is_seen() {
    let src = r#"fn emit<B>(b: &mut B) {
        let key = PieceKey { label: "p", words: vec![n as u64] };
        let OutExt(x) = b.piece(&key, &ports, |b, _| {
            let y = b.emul(plan.height, make(w)); // not_a_name
            OutExt(B::Ext::from(y))
        });
        let other = outside; }"#;
    let names = piece_body_names(src);
    let want: Vec<String> = ["b", "plan", "w", "y"].map(String::from).into();
    assert_eq!(names, vec![("emit".to_string(), want)]);
}
