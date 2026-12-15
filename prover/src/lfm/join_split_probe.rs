//! Box probe for the split final join (design D-160-JOIN-SPLIT): a real
//! block's two-range reference at compression 1 on one process, with each
//! final-join group's phase A and phase B seconds printed, the join's own
//! verification timed against its artifacts, and the file's digest printed so
//! two cards' runs can be compared byte for byte. Then the same join again
//! with its groups split into owner subsets (`ZF_JS_SPLIT`, default
//! `0,2,3;1`): each subset committed and opened on its own at the replica
//! boundary, the parts assembled in group order; the proof and the file must
//! equal the whole join's byte for byte. Test builds only; the
//! ignored test reads its block from `ZF_JS_ELF` / `ZF_JS_INPUT` and writes
//! under `ZF_JS_OUT` (harness inputs, not prover settings).

use super::*;
use digest::Digest;

/// One line per group of a proved W-LFM level (`stage` = leaf / join).
pub(super) fn print_groups(stage: &str, groups: &[stark::multilinear_block::GroupStamps]) {
    for (g, s) in groups.iter().enumerate() {
        eprintln!(
            "JS GROUP {stage} g={g} tables={} polys={} cells={} commit_card={} card={} \
             wait_a={:.6} upload_a={:.6} upload_paid={:.6} commit={:.6} retire={:.6} committed_at={:.6} \
             upload_b={:.6} argue={:.6} encode={:.6} open={:.6} start_b={:.6} end_b={:.6} overlapped={}",
            s.tables,
            s.polys,
            s.cells,
            s.commit_card,
            s.card,
            s.wait_a,
            s.upload_a,
            s.upload_paid,
            s.commit,
            s.retire,
            s.committed_at,
            s.upload_b,
            s.argue,
            s.encode,
            s.open,
            s.start_b,
            s.end_b,
            s.overlapped,
        );
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
#[ignore = "box probe: a real block's final join, per group"]
fn join_split_probe() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} unset"));
    let elf = std::fs::read(var("ZF_JS_ELF")).unwrap();
    let input = std::fs::read(var("ZF_JS_INPUT")).unwrap();
    let out = std::path::PathBuf::from(var("ZF_JS_OUT"));
    let windows = std::env::var("ZF_JS_WINDOWS").unwrap_or_else(|_| "auto".into());
    let verifies: usize = std::env::var("ZF_JS_VERIFIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let compression = ProofCompression::One;
    let options = BlockOptions::production();
    let program: BlockProgram<'_> = elf.as_slice().into();

    let text = format!(
        "coordinator 127.0.0.1:1\nworker 127.0.0.1:2 0 {:064x}\nwindows {windows}\n",
        1
    );
    let topology = Topology::parse(&text).unwrap();
    let t = Instant::now();
    let cuts = topology.resolved_cuts(program, &input, &options).unwrap();
    eprintln!(
        "JS CUTS {cuts:?} windows={windows} secs={:.3}",
        t.elapsed().as_secs_f64()
    );

    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let clock = Clock::reference();
    let t = Instant::now();
    let (base, prepared, (map, owners), cycles) = crate::block_whir::prove_range_reference_program(
        program, &input, &opts, &format, &options, &cuts, clock,
    )
    .unwrap();
    eprintln!(
        "JS BASE secs={:.3} cycles={cycles}",
        t.elapsed().as_secs_f64()
    );
    let statement = base.statement();
    let map = map.expect("two ranges give a leaf map");
    let plan = cluster_plan_from(
        program,
        &opts,
        &format,
        statement,
        Some(prepared.as_slice()).into(),
        Some(&map),
    )
    .unwrap();
    let bounds = cluster_bounds(&plan).unwrap();
    let mut leaves = Vec::new();
    for (leaf, _owner) in owners.into_iter().enumerate() {
        let t = Instant::now();
        let arena = block_leaf_arena(&plan, &base, leaf).unwrap();
        let words: usize = arena.iter().map(Vec::len).sum();
        leaves.push(prove_leaf_staged(&plan, leaf, &arena, clock).unwrap());
        eprintln!(
            "JS LEAF {leaf} arena_pieces={} arena_words={words} secs={:.3}",
            arena.len(),
            t.elapsed().as_secs_f64()
        );
    }

    let format_j = JoinFormat::compression(compression);
    let (children, proofs): (Vec<_>, Vec<_>) = leaves.into_iter().unzip();
    // Mode A: the whole join on this card (the reference). Mode B: the join's
    // groups split into owner subsets (`ZF_JS_SPLIT`, `;` between subsets),
    // each committed and opened on its own, assembled in group order.
    let split: Option<Vec<Vec<usize>>> = match std::env::var("ZF_JS_SPLIT")
        .unwrap_or_else(|_| "0,2,3;1".into())
        .as_str()
    {
        "none" => None,
        spec => Some(
            spec.split(';')
                .map(|s| s.split(',').map(|g| g.trim().parse().unwrap()).collect())
                .collect(),
        ),
    };
    // ZF_OVLP_SEQ (e.g. `on,off,off,on`): the whole join again and again,
    // phase B's overlap on or off; each run's file must be the same.
    let seq: Option<Vec<bool>> = std::env::var("ZF_OVLP_SEQ")
        .ok()
        .map(|s| s.split(',').map(|w| w.trim() == "on").collect());
    let modes: Vec<(Option<Vec<Vec<usize>>>, Option<bool>)> = match &seq {
        Some(seq) => seq.iter().map(|&on| (None, Some(on))).collect(),
        None => std::iter::once((None, None))
            .chain(split.map(|s| (Some(s), None)))
            .collect(),
    };
    let mut digests = Vec::new();
    for (run, (mode, ovlp)) in modes.into_iter().enumerate() {
        let tag = match ovlp {
            Some(true) => format!("on{run}"),
            Some(false) => format!("off{run}"),
            None if mode.is_some() => "split".to_string(),
            None => "full".to_string(),
        };
        crate::lfm::wlfm::PHASE_B_OVERLAP_OFF_FOR_TEST.store(
            ovlp == Some(false),
            std::sync::atomic::Ordering::Relaxed,
        );
        let t = Instant::now();
        let level = build_join(
            &children,
            &plan.child_layout(),
            level_rounds(&plan),
            format_j,
            Some(bounds.join),
            clock,
        )
        .unwrap();
        eprintln!(
            "JS JOIN BUILD mode={tag} secs={:.3}",
            t.elapsed().as_secs_f64()
        );
        if let Some(subsets) = &mode {
            *crate::lfm::wlfm::JOIN_SUBSETS.lock().unwrap() = Some(subsets.clone());
        }
        let t = Instant::now();
        let (proof, points, streamed) =
            prove_built_join(&level, &children, proofs.clone(), clock, format_j).unwrap();
        assert!(
            crate::lfm::wlfm::JOIN_SUBSETS.lock().unwrap().is_none(),
            "the join took the split"
        );
        eprintln!(
            "JS JOIN PROVE mode={tag} secs={:.3} groups={} sizes={:?}",
            t.elapsed().as_secs_f64(),
            level.build.artifacts.sizes.len(),
            level.build.artifacts.sizes
        );
        let proof_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).unwrap();
        let proof_digest = hex(&sha2::Sha256::digest(&proof_bytes));
        eprintln!(
            "JS JOIN PROOF mode={tag} archived_bytes={} sha256={proof_digest}",
            proof_bytes.len()
        );
        // C's check of the join against its own artifacts: every group's argue
        // and opening and the public balance (the stock W-LFM verifier).
        for r in 0..verifies {
            let t = Instant::now();
            verify_wlfm(&level.build.artifacts, &proof, &proof.public_words).unwrap();
            eprintln!(
                "JS JOIN VERIFY mode={tag} r={r} secs={:.6}",
                t.elapsed().as_secs_f64()
            );
        }
        let mut retained = None;
        finish_join_level(level, clock, &mut retained, streamed);
        let t = Instant::now();
        let shipment = compressed_join_shipment(
            program,
            statement.to_owned(),
            &plan,
            map.clone(),
            compression,
            proof,
            JoinPoints::ready(points),
            retained,
            clock,
            cycles,
        )
        .unwrap();
        eprintln!(
            "JS SHIPMENT mode={tag} secs={:.3}",
            t.elapsed().as_secs_f64()
        );
        let t = Instant::now();
        let checked = check_shipment(shipment).unwrap();
        eprintln!(
            "JS FILE CHECK mode={tag} secs={:.6}",
            t.elapsed().as_secs_f64()
        );
        let digest = hex(&sha2::Sha256::digest(&checked.file));
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join(format!("join-c1-{tag}.file")), &checked.file).unwrap();
        eprintln!(
            "JS FILE mode={tag} bytes={} sha256={digest}",
            checked.file.len()
        );
        digests.push((proof_digest, digest));
    }
    crate::lfm::wlfm::PHASE_B_OVERLAP_OFF_FOR_TEST
        .store(false, std::sync::atomic::Ordering::Relaxed);
    if seq.is_some() {
        let same = digests.iter().all(|d| d == &digests[0]);
        eprintln!("JS OVLP IDENTITY all_equal={same} runs={}", digests.len());
        assert!(same, "a run's proof or file differs");
        return;
    }
    if let [full, split] = digests.as_slice() {
        eprintln!(
            "JS SPLIT IDENTITY proof_equal={} file_equal={}",
            full.0 == split.0,
            full.1 == split.1
        );
        assert_eq!(full, split, "the split join's proof or file differs");
    }
}
