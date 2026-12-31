//! `cli plan-check`: whether a package's proofs of some inputs would be refused, with nothing proved.
//! The prover's half is [`prover::lfm::program_key::plan_check`]; the verifier's is `verify-program`
//! itself, run on the planned file with no last proof.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use prover::lfm::program_key::App;
use prover::lfm::program_key::plan_check::{Plan, Planner, end_of_derivation, site};

use super::{hex, read_private_input};
use executor::ethrex_output::ChainConfigHash;

/// What the verifier's process said of a planned file.
#[derive(Default)]
struct Said {
    /// It derived everything a proof is checked against, and stopped at the missing last proof.
    derived: bool,
    refusal: Option<String>,
    rows: Option<String>,
    /// The walk's groups: all, emitted in full, captured by a macro, replayed from the bundle.
    walk: Option<[u64; 4]>,
    /// The bodies the walk derived that the files lack.
    own_derived: u64,
    /// The full check's line, where asked.
    cross: Option<String>,
    seconds: f64,
}

/// The number before `word` in `line`.
fn before(line: &str, word: &str) -> Option<u64> {
    let head = &line[..line.find(word)?];
    head.split(|c: char| !c.is_ascii_digit())
        .rfind(|s| !s.is_empty())?
        .parse()
        .ok()
}

/// How the package's verifier is run on a planned file.
struct Verifier<'a> {
    program: &'a Path,
    package: &'a Path,
    /// The package is of a program in digest mode, whose output is not at hand here.
    digest_only: bool,
    chain: Option<ChainConfigHash>,
    /// It also derives level 1 whole and compares.
    full: bool,
}

/// Runs the verifier's `verify-program` on `file` in a process of its own.
fn verify(verifier: &Verifier<'_>, file: &[u8]) -> Result<Said, String> {
    let Verifier {
        program,
        package,
        digest_only,
        chain,
        full,
    } = *verifier;
    let mut at = tempfile::NamedTempFile::new().map_err(|e| format!("a temporary file: {e}"))?;
    at.write_all(file)
        .map_err(|e| format!("a temporary file: {e}"))?;
    let t = Instant::now();
    let mut run = Command::new(program);
    run.arg("verify-program")
        .arg(package)
        .arg(at.path())
        .arg("--time");
    if digest_only {
        run.arg("--digest-only");
    }
    if let Some(chain) = chain {
        run.args(["--chain-config-hash", &chain.to_string()]);
    }
    // The release words are this process's own: the verifier takes the package's files.
    for (word, _) in std::env::vars_os() {
        if word.to_string_lossy().starts_with("LAMBDA_DESIGNB_") {
            run.env_remove(word);
        }
    }
    if full {
        run.env("DBV_CROSS", "1");
    }
    let done = run
        .output()
        .map_err(|e| format!("{}: {e}", program.display()))?;
    let mut said = Said {
        seconds: t.elapsed().as_secs_f64(),
        ..Said::default()
    };
    let text = [&done.stdout[..], &done.stderr[..]].map(String::from_utf8_lossy);
    let (mut emitted, mut captured, mut all, mut replayed) = (0, 0, 0, 0);
    let mut checked = false;
    for line in text.iter().flat_map(|t| t.lines()) {
        if line.starts_with("VERIFY STEP: level 1 digested check ") {
            checked = true;
        } else if let Some((_, rows)) = line.split_once("rows by chip (the schedule's): ") {
            said.rows = Some(rows.into());
        } else if line.starts_with("DBV WALK: ") {
            all = before(line, " groups: ").unwrap_or(0);
            emitted = before(line, " emitted (").unwrap_or(0);
            captured = before(line, " captured by the").unwrap_or(0);
        } else if line.starts_with("DBV KC REPLAY: ") {
            replayed = before(line, " K / C groups taken").unwrap_or(0);
        } else if line.starts_with("DBV LOCAL BODIES: ") {
            said.own_derived = before(line, " templates").unwrap_or(0);
        } else if line.starts_with("DBV CROSS: ") {
            said.cross = Some(line.into());
        } else if let Some((_, why)) = line.split_once("Verification failed: ") {
            said.refusal = Some(why.into());
        }
    }
    if all > 0 {
        said.walk = Some([all, emitted, captured, replayed]);
    }
    if done.status.success() {
        return Err("THE VERIFIER ACCEPTED A FILE WITH NO LAST PROOF".into());
    }
    if said.refusal.is_none() {
        let last = text[1].lines().last().unwrap_or("no output");
        said.refusal = Some(format!("({}) {last}", done.status));
    }
    // Both signs: the step after the whole derivation, and the decoder's own words at byte 0.
    let ended = |why: &String| *why == end_of_derivation();
    if checked && said.refusal.as_ref().is_some_and(ended) {
        said.derived = true;
        said.refusal = None;
    }
    Ok(said)
}

fn text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out + "\""
}

fn list(items: impl Iterator<Item = String>) -> String {
    format!("[{}]", items.collect::<Vec<_>>().join(","))
}

fn or_null<T>(value: Option<T>, f: impl FnOnce(T) -> String) -> String {
    value.map_or("null".into(), f)
}

fn refusal(side: &str, step: &str, said: &str) -> String {
    let (kind, at) = site(said).unwrap_or(("other", String::new()));
    format!(
        "{{\"side\":\"{side}\",\"step\":{},\"kind\":{},\"at\":{},\"said\":{}}}",
        text(step),
        text(kind),
        text(&at),
        text(said)
    )
}

/// One input's line, and whether nothing in it is refused or differs. `counted`: the prove was not planned,
/// so its id is not asked for. `full`: the verifier was asked for its full check.
fn line(
    name: &str,
    plan: &Plan,
    said: Option<&Result<Said, String>>,
    (full, counted): (bool, bool),
) -> (String, bool) {
    let mut refused: Vec<String> = plan
        .refusals
        .iter()
        .map(|r| refusal("prover", r.step, &r.said))
        .collect();
    let mut differ = plan.differ.clone();
    let [count, prove, key] = &plan.ids;
    let counts = plan.count_refused.is_some() || count == key;
    let same = key.is_some() && counts && (counted || prove == key);
    if !same && plan.differ.is_empty() && plan.refusals.is_empty() {
        differ.push("the statement ids".into());
    }
    let mut verifier = String::from("null");
    match said {
        None => refused.push(refusal("verifier", "not run", "no file was planned")),
        Some(Err(e)) => refused.push(refusal("verifier", "run", e)),
        Some(Ok(said)) => {
            if let Some(why) = &said.refusal {
                refused.push(refusal("verifier", "derive", why));
            }
            let rows = plan.rows.or(plan.counted_rows);
            let rows = rows.map(|r| format!("{r:?}"));
            if let (Some(ours), Some(theirs)) = (&rows, &said.rows)
                && ours != theirs
            {
                differ.push(format!(
                    "prover / verifier: level 1's rows {ours} / {theirs}"
                ));
            }
            if said.derived && said.rows.is_none() {
                differ.push("the verifier printed no rows".into());
            }
            if full && said.derived && said.cross.is_none() {
                differ.push("the verifier printed no line of its full check".into());
            }
            verifier = format!(
                "{{\"derived\":{},\"groups\":{},\"bodies_derived\":{},\"cross\":{},\"s\":{:.3}}}",
                said.derived,
                or_null(said.walk, |[all, emitted, captured, replayed]| format!(
                    "{{\"all\":{all},\"emitted\":{emitted},\"captured\":{captured},\
                     \"replayed\":{replayed}}}"
                )),
                said.own_derived,
                or_null(said.cross.as_deref(), text),
                said.seconds
            );
        }
    }
    let ok = refused.is_empty() && differ.is_empty();
    let seconds = plan
        .seconds
        .iter()
        .map(|(s, t)| format!("{}:{t:.3}", text(s)));
    let out = format!(
        "{{\"input\":{},\"ok\":{ok},\"cycles\":{},\"tables\":{},\"groups\":{},\"runtime_pages\":{},\"kinds\":{{{}}},\
         \"rows\":{},\"tier\":{},\"needs\":{},\"over\":{{{}}},\"bodies\":{},\"id\":{{\"count\":{},\"prove\":{},\"key\":{}}},\
         \"verifier\":{verifier},\"count_refused\":{},\"refused\":{},\"differ\":{},\"s\":{{{}}}}}",
        text(name),
        or_null(plan.count_refused.is_none().then_some(plan.cycles), |c| c
            .to_string()),
        plan.tables,
        plan.groups,
        plan.runtime_pages,
        plan.kinds
            .iter()
            .map(|(kind, (tables, rows))| format!("{}:[{tables},{rows}]", text(kind)))
            .collect::<Vec<_>>()
            .join(","),
        or_null(plan.rows.or(plan.counted_rows), |r| format!("{r:?}")),
        or_null(plan.tier, |t| format!(
            "{{\"exact\":{},\"own_rows\":{},\"entry_rows\":{},\"padding_pct\":{:.2}}}",
            t.exact,
            t.own_rows,
            t.entry_rows,
            (t.entry_rows as f64 / t.own_rows as f64 - 1.0) * 100.0
        )),
        or_null(plan.needs, |n| format!("{n:?}")),
        plan.over
            .iter()
            .map(|(name, by)| format!("{}:{by:.3}", text(name)))
            .collect::<Vec<_>>()
            .join(","),
        or_null(plan.bodies, |[needed, rom, own]| format!(
            "{{\"needed\":{needed},\"rom\":{rom},\"own\":{own},\"missing\":{}}}",
            needed.saturating_sub(rom + own)
        )),
        or_null(count.as_deref(), text),
        or_null(prove.as_deref(), text),
        or_null(key.as_deref(), text),
        or_null(plan.count_refused.as_deref(), text),
        list(refused.into_iter()),
        list(differ.iter().map(|d| text(d))),
        seconds.collect::<Vec<_>>().join(",")
    );
    (out, ok)
}

/// Where each input's planned file is kept under `files`: none without it. Refused before anything is
/// planned: a place that is no directory, and two inputs whose files would have one name.
fn kept_files(inputs: &[PathBuf], files: Option<&Path>) -> Result<Vec<PathBuf>, String> {
    let Some(dir) = files else {
        return Ok(Vec::new());
    };
    if !dir.is_dir() {
        return Err(format!("--files {}: no such directory", dir.display()));
    }
    let mut kept: Vec<PathBuf> = Vec::new();
    for path in inputs {
        let name = path.file_stem().unwrap_or_default().to_string_lossy();
        let at = dir.join(format!("{name}.plan"));
        if kept.contains(&at) {
            return Err(format!(
                "two inputs whose planned files would both be {}: give them in two runs: refused",
                at.display()
            ));
        }
        kept.push(at);
    }
    Ok(kept)
}

/// Checks each input against `package`; an error if one would be refused or two plans of it differ.
pub fn run(
    package: &Path,
    inputs: &[PathBuf],
    verifier: Option<PathBuf>,
    chain: Option<ChainConfigHash>,
    (full, counted): (bool, bool),
    files: Option<&Path>,
) -> Result<(), String> {
    if cfg!(feature = "cuda") {
        return Err(
            "a card build commits the prepared stacks on its card: plan with the host build \
                    (--verifier names the build that verifies): refused"
                .into(),
        );
    }
    let kept = kept_files(inputs, files)?;
    let program = match verifier {
        Some(path) => path,
        None => std::env::current_exe().map_err(|e| format!("this program's own path: {e}"))?,
    };
    let planner = Planner::open(package)?;
    eprintln!("Program key: {}", hex(&planner.key()));
    let verifier = Verifier {
        program: &program,
        package,
        digest_only: planner.app() == App::Digest,
        chain,
        full,
    };
    let mut bad = 0;
    for (i, path) in inputs.iter().enumerate() {
        let plan = planner.plan(&read_private_input(Some(path))?, counted);
        let file = plan.file.as_deref();
        if let (Some(at), Some(file)) = (kept.get(i), file) {
            std::fs::write(at, file).map_err(|e| format!("{}: {e}", at.display()))?;
        }
        let said = file.map(|file| verify(&verifier, file));
        let name = path.display().to_string();
        let (line, ok) = line(&name, &plan, said.as_ref(), (full, counted));
        println!("PLAN {line}");
        bad += usize::from(!ok);
    }
    println!(
        "PLAN CHECK: {} inputs, {bad} refused or not agreed",
        inputs.len()
    );
    match bad {
        0 => Ok(()),
        n => Err(format!(
            "{n} of {} inputs would be refused or have plans that differ",
            inputs.len()
        )),
    }
}
