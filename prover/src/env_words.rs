//! Every environment word the workspace reads under the `BLOCK_WHIR_`,
//! `LAMBDA_VM_` and `LFM_` prefixes, each with one line saying what it does.
//!
//! A word under those prefixes set in the environment that is not in
//! [`WORDS`] refuses the block prove and the CLI's block commands
//! ([`check_environment`]), naming the closest registered word: a typo, or a
//! word a change removed, fails at once instead of running the default under
//! the word's name. In the same pass, a switch or number word ([`VALUES`])
//! set to a value it does not take refuses, naming what it takes, so a bad
//! value fails before any work rather than where the word is first read.
//! Diagnostics-only, test-only and other crates' words are
//! listed too, since they reach the same processes. A new word is added here
//! with its line; `every_word_read_or_set_in_the_workspace_is_registered`
//! fails until it is.

/// The prefixes the registry covers.
pub const PREFIXES: [&str; 3] = ["BLOCK_WHIR_", "LAMBDA_VM_", "LFM_"];

/// The registered words, sorted, each with its one-line description.
#[rustfmt::skip]
pub const WORDS: &[(&str, &str)] = &[
    ("BLOCK_WHIR_ARGUE", "the block's argue: `per-table` or `batched`"),
    ("BLOCK_WHIR_ARGUE_CAP", "number: the batched argue's cap"),
    ("BLOCK_WHIR_ARGUE_PACK", "the batched argue's pack: `off` or a count in 0..=40"),
    ("BLOCK_WHIR_COPY_LOG2", "number: COPY's chunk rows (log2)"),
    ("BLOCK_WHIR_ECDAS", "ECDAS's form: `halves` or `bytes`"),
    ("BLOCK_WHIR_ECSM_LOG2", "number: ECSM's chunk rows (log2)"),
    ("BLOCK_WHIR_ELF", "test only: the guest ELF a block test proves"),
    ("BLOCK_WHIR_INPUT", "test only: the private input a block test proves"),
    ("BLOCK_WHIR_KECCAK_LOG2", "number: KECCAK's chunk rows (log2)"),
    ("BLOCK_WHIR_KECCAK_RND", "KECCAK_RND's form: `full` or `lean`"),
    ("BLOCK_WHIR_LAYOUT_AHEAD", "the layout's look-ahead"),
    ("BLOCK_WHIR_LAYOUT_WORKERS", "number: the layout's workers"),
    ("BLOCK_WHIR_MEMORY", "the memory format: `split`, `fused` or `words`"),
    ("BLOCK_WHIR_MEMW_A", "MEMW_A's order: `limbs` or `lt`"),
    ("BLOCK_WHIR_NARROW", "where the narrowing runs: `wide`, `card` or `host`"),
    ("BLOCK_WHIR_PAGE_RUN", "number: the page run (log2)"),
    ("BLOCK_WHIR_PREPARED", "test only: the prepared openings on (default) or `0` off, for a pricing arm"),
    ("BLOCK_WHIR_REGISTERS", "the register format: `tokens32` or `in-row`"),
    ("BLOCK_WHIR_REST_BUILD", "number: the rest's build budget in MiB"),
    ("BLOCK_WHIR_REST_LAYOUT", "the rest's layout"),
    ("LAMBDA_VM_ALLOC_PURGE", "jemalloc purge points: `auto` (default), `off`, or a comma list of points that always purge"),
    ("LAMBDA_VM_ALLOC_PURGE_ROOM", "`auto` (default) lets a no-disk block with room skip `auto`'s purges; `off` purges whenever memory is short"),
    ("LAMBDA_VM_ALLOC_WATERMARK", "the allocator's watermark purge: `auto` (default) fires past the memory target's share, `off` never"),
    ("LAMBDA_VM_ARGUE_FUSED_MUTATE", "test only: a mutation of the fused argue's reference, to show its test is load-bearing"),
    ("LAMBDA_VM_ARGUE_FUSED_XCHECK", "diagnostics: recompute the fused zerocheck rounds on the host and compare"),
    ("LAMBDA_VM_ARGUE_GKR_GRUEN_TAIL", "the cube a Gruen GKR layer hands to the host"),
    ("LAMBDA_VM_ARGUE_GKR_GRUEN_XCHECK", "diagnostics: check the Gruen GKR rounds against the host's"),
    ("LAMBDA_VM_ARGUE_HOST_TREE_LEAN", "switch: a declined argue tree is built on the host from only the factors it reads (same tree)"),
    ("LAMBDA_VM_ARGUE_INPUT_REAL", "the GKR input layers kept without padding: unset or `1` (default), `check` also compares"),
    ("LAMBDA_VM_ARGUE_ROUND_SLOT", "the GKR rounds' sums read from a slot: unset or `1` (default), `check` also compares"),
    ("LAMBDA_VM_ARGUE_SCOPED_RULES", "switch: the argue's rule setup on scoped threads (default on)"),
    ("LAMBDA_VM_ARGUE_XCHECK", "diagnostics: recompute every value the card handed back to the argue and compare"),
    ("LAMBDA_VM_B3L_RECORDS", "switch: the lean BLAKE3 round chunks held as records and filled on the card"),
    ("LAMBDA_VM_B3_BASE_CAP", "measurement: the BLAKE3 base's binary cap height"),
    ("LAMBDA_VM_B3_BASE_FINAL", "measurement: the BLAKE3 base's chains with or without their final polynomial"),
    ("LAMBDA_VM_B3_BASE_GKR", "measurement: the GKR ladder of the BLAKE3 base's batched argues"),
    ("LAMBDA_VM_B3_BASE_GROUP", "measurement: polynomials per group in the BLAKE3 base"),
    ("LAMBDA_VM_B3_BASE_LOCAL", "the BLAKE3 base's KECCAK_RND byte lookups argued locally per group"),
    ("LAMBDA_VM_B3_BASE_ROUNDS", "measurement: the BLAKE3 base's WHIR round form"),
    ("LAMBDA_VM_BASE_SPLIT", "switch: print the WHIR base's stage timings"),
    ("LAMBDA_VM_BLOCK_CARD_FILL", "which families' tables the card fills from records"),
    ("LAMBDA_VM_BLOCK_KEEP_BACK_G", "partial drops' keep budget relative to the target, in G cells, or `off`"),
    ("LAMBDA_VM_BLOCK_KEEP_CELLS_G", "partial drops' keep budget at arming, in G cells, or `off`"),
    ("LAMBDA_VM_BLOCK_MEMORY_RESERVE_PER_G", "number: GiB of host reserve per G trace cells"),
    ("LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB", "number: the host memory target in GiB (unset: cgroup or MemTotal less 10 GiB)"),
    ("LAMBDA_VM_BLOCK_REGEN", "live regeneration of dropped tables: `auto` (default), `off`, or a forced mode"),
    ("LAMBDA_VM_BLOCK_REGEN_AHEAD_GIB", "number: bytes the regenerator may build ahead, in GiB"),
    ("LAMBDA_VM_BLOCK_REGEN_GENERATORS", "number: the streamed chunks' regenerator threads (1 to 16)"),
    ("LAMBDA_VM_BLOCK_REGEN_LEAD", "number: chunks the regenerator leads by (0 to 64)"),
    ("LAMBDA_VM_BLOCK_REGEN_RESERVE_GIB", "number: host GiB the regenerator leaves free"),
    ("LAMBDA_VM_BLOCK_REGEN_REST_AHEAD_GIB", "number: GiB the rest's regenerator may build ahead"),
    ("LAMBDA_VM_BLOCK_REGEN_REST_GENERATORS", "number: the rest's regenerator threads (1 to 16)"),
    ("LAMBDA_VM_BLOCK_TREE_DROP_LEVELS", "tree levels dropped on the device and the host: `<device>` or `<device>,<host>`"),
    ("LAMBDA_VM_BLOCK_WALKERS", "number: the window walkers of a streamed build (0: none)"),
    ("LAMBDA_VM_CARDS", "the ordered list of CUDA ordinals the process uses"),
    ("LAMBDA_VM_CARD_ALIASES", "switch: let LAMBDA_VM_CARDS name one physical card twice"),
    ("LAMBDA_VM_CARD_ROWS", "how the card keeps CPU logs: `off`, `order` or `words` (default)"),
    ("LAMBDA_VM_CARD_ROWS_CACHE_MIB", "number: the card rows cache budget in MiB"),
    ("LAMBDA_VM_CHECK_TIGHT_ROUNDTRIP", "build time: compile the tight last-level file's round-trip check"),
    ("LAMBDA_VM_CLAIMS_TILED", "switch: the round form's shift claims tiled by rows on the card (default on)"),
    ("LAMBDA_VM_CLOSE_BEFORE_BITWISE", "switch: close the build's groups before BITWISE is counted"),
    ("LAMBDA_VM_CLUSTER", "the in-process cluster mode of a test run (`inproc:<n>`)"),
    ("LAMBDA_VM_CLUSTER_ALONE", "switch: a small range runs alone on the coordinator"),
    ("LAMBDA_VM_CLUSTER_ALONE_BELOW", "number: the window count below which a range runs alone"),
    ("LAMBDA_VM_CLUSTER_ASSIGN_AT_RANGE_READY", "cluster: send each assignment as its range is ready"),
    ("LAMBDA_VM_CLUSTER_ASSIGN_SENT_BESIDE", "cluster: send assignments on a thread beside the build"),
    ("LAMBDA_VM_CLUSTER_CHAIN_AT_ASSIGN", "cluster: start the chain at assignment"),
    ("LAMBDA_VM_CLUSTER_CHECK_ELF", "test only: the ELF a cluster check child verifies against"),
    ("LAMBDA_VM_CLUSTER_CHECK_ON_CARD", "switch: the coordinator checks a range file on the card before the host"),
    ("LAMBDA_VM_CLUSTER_CHECK_OUTPUT", "test only: the output a cluster check child reads"),
    ("LAMBDA_VM_CLUSTER_COMPACT_COUNTS", "cluster: send compact table counts"),
    ("LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH", "cluster: send the counts at the finish"),
    ("LAMBDA_VM_CLUSTER_EARLY_BIND", "cluster: bind leaves early (default on, `0` off)"),
    ("LAMBDA_VM_CLUSTER_EARLY_COMMITS", "cluster: commit early (default on, `0` off)"),
    ("LAMBDA_VM_CLUSTER_EARLY_JOIN", "cluster: derive the join early"),
    ("LAMBDA_VM_CLUSTER_FINISH_COMMITS_AT_BUILD", "cluster: finish commits at the build"),
    ("LAMBDA_VM_CLUSTER_GLOBAL_COMMITS_AT_COUNTS", "cluster: global commits at the counts"),
    ("LAMBDA_VM_CLUSTER_INPUT_BESIDE", "cluster: send the input beside the build"),
    ("LAMBDA_VM_CLUSTER_INPUT_ON_WORKER", "cluster: workers read the input themselves"),
    ("LAMBDA_VM_CLUSTER_JOIN_PROOFS_AFTER_FILL", "cluster: prove the join after its fill"),
    ("LAMBDA_VM_CLUSTER_LEAF_AT_ASSIGN", "cluster: start leaves at assignment"),
    ("LAMBDA_VM_CLUSTER_LEAF_AT_BIND", "cluster: start leaves at bind"),
    ("LAMBDA_VM_CLUSTER_LEAF_CHECKS_BESIDE_JOIN", "cluster: check leaves beside the join"),
    ("LAMBDA_VM_CLUSTER_LEAF_DEDUP", "cluster: deduplicate leaf artifacts"),
    ("LAMBDA_VM_CLUSTER_LEAF_FILL_EARLY", "cluster: fill leaves early on the workers"),
    ("LAMBDA_VM_CLUSTER_LEAF_LANE_THREADS", "number: the leaf lane's threads (1 to 16)"),
    ("LAMBDA_VM_CLUSTER_LEAF_PIECES", "cluster: send leaves in pieces"),
    ("LAMBDA_VM_CLUSTER_LEAF_PROOF_FIRST", "cluster: prove the leaf first"),
    ("LAMBDA_VM_CLUSTER_OWNER_GROUPS", "switch: label each range's groups by owner (default on)"),
    ("LAMBDA_VM_CLUSTER_OWN_LEAF_AT_ASSIGN", "cluster: the coordinator's own leaf at assignment"),
    ("LAMBDA_VM_CLUSTER_OWN_LEAF_PIECES", "cluster: the coordinator's own leaf in pieces"),
    ("LAMBDA_VM_CLUSTER_PREFIXES_PREBUILT", "cluster: workers prebuild program prefixes"),
    ("LAMBDA_VM_CLUSTER_PREPARED_ON_OWN_CARD", "cluster: prepare on the coordinator's own card"),
    ("LAMBDA_VM_CLUSTER_PREPARED_ROOTS_BESIDE", "cluster: prepared roots beside the build"),
    ("LAMBDA_VM_CLUSTER_PUBLISH_FIRST", "cluster: publish the file before checking it"),
    ("LAMBDA_VM_CLUSTER_RECEIPT_PREP_BESIDE", "cluster: prepare receipts beside the build"),
    ("LAMBDA_VM_CLUSTER_ROOTS_FROM_BIND", "cluster: take the roots from the bind"),
    ("LAMBDA_VM_CLUSTER_STREAM_JOIN", "cluster: stream the join"),
    ("LAMBDA_VM_CLUSTER_STREAM_LEAF", "cluster: stream the leaves"),
    ("LAMBDA_VM_CLUSTER_TEST_FAULT", "test only: a named cluster fault to inject"),
    ("LAMBDA_VM_CLUSTER_TEST_LOGS", "test only: print the cluster children's logs"),
    ("LAMBDA_VM_CLUSTER_VALIDATE_BESIDE", "cluster: validate beside the build"),
    ("LAMBDA_VM_CLUSTER_WINDOWS", "the cluster's range cuts in windows (`-` for none)"),
    ("LAMBDA_VM_CLUSTER_WORKER_ELF", "cluster: the ELF path a worker reads"),
    ("LAMBDA_VM_CLUSTER_WORKER_INPUT", "cluster: the input path a worker reads"),
    ("LAMBDA_VM_COMPRESSION", "the published proof's compression level (the CLI's --compression)"),
    ("LAMBDA_VM_DETERMINISTIC_GRIND", "switch: the grind returns the smallest valid nonce, for byte-identical proofs"),
    ("LAMBDA_VM_DISABLE_DEVICE_ONLY", "diagnostics: turn the device-only LDE envelope off"),
    ("LAMBDA_VM_DISABLE_GPU_COMPOSITION", "diagnostics: compute the composition on the host"),
    ("LAMBDA_VM_ENCODE_MOBIUS_IN_NTT", "switch: fold the Mobius step into the NTT (default on)"),
    ("LAMBDA_VM_EXEC_AOT", "switch: translate the fast engine's stream ahead of time (Linux x86-64)"),
    ("LAMBDA_VM_EXEC_ENGINE", "the executor engine: `fast` (default) or `reference`"),
    ("LAMBDA_VM_EXEC_HISTORY", "switch: the executor's record mode for the walkers"),
    ("LAMBDA_VM_EXEC_HISTORY_CHECK", "number: in record mode, a thread re-checks every N-th window"),
    ("LAMBDA_VM_EXEC_PAD_PROBE", "diagnostics: a byte pad the walkers write and read, to price memory traffic"),
    ("LAMBDA_VM_EXEC_SHADOW", "number: check every N-th window against the reference engine (0: off)"),
    ("LAMBDA_VM_EXEC_STREAM", "the executor's stream: `lean` or `full` (default: lean where it runs)"),
    ("LAMBDA_VM_FINISH_BITWISE_DIRECT", "switch: build BITWISE directly at the finish"),
    ("LAMBDA_VM_FINISH_EARLY", "the finish parts started early, as a list"),
    ("LAMBDA_VM_FINISH_HEAD_PARALLEL", "switch: the finish's head in parallel"),
    ("LAMBDA_VM_FINISH_KECCAK_W_SPLIT", "the KECCAK_W fill split at the finish"),
    ("LAMBDA_VM_FINISH_LATE_FIRST", "switch: hand on the late families' tables first at the finish"),
    ("LAMBDA_VM_FINISH_PAGE_DIRECT", "switch: build PAGE directly at the finish (default on)"),
    ("LAMBDA_VM_FINISH_SEED_CPU", "where CPU's seed goes at the finish (`base`)"),
    ("LAMBDA_VM_FINISH_SEED_ECDAS_HALVES", "switch: seed ECDAS halves at the finish (default on, `0` the rollback)"),
    ("LAMBDA_VM_FINISH_SEED_WIDTHS", "switch: seed table widths at the finish (default on, `0` the rollback)"),
    ("LAMBDA_VM_FINISH_SEED_WORDS", "switch: seed the word tables at the finish (default on, `0` the rollback)"),
    ("LAMBDA_VM_FIXED_TRACE_HASH", "switch: a fixed trace hash seed, for byte-identical proofs"),
    ("LAMBDA_VM_GKR_TREE_SKIP_MIDDLE", "switch: skip the GKR tree's middle levels (default on)"),
    ("LAMBDA_VM_GKR_TWO_LEVEL_FOLDS", "switch: fold two GKR levels a pass (default on)"),
    ("LAMBDA_VM_GPU_BARY_THRESHOLD", "number: the smallest domain the barycentric evaluation runs on the card"),
    ("LAMBDA_VM_GPU_DEVICE_ONLY_THRESHOLD", "number: the smallest LDE the device-only envelope takes"),
    ("LAMBDA_VM_GPU_FORCE_DOWNGRADE", "test only: force the card's commit back to the host"),
    ("LAMBDA_VM_GPU_LDE_THRESHOLD", "number: the smallest LDE committed on the card"),
    ("LAMBDA_VM_GPU_SERIALIZE_R2", "switch: serialize the card's composition step (default on)"),
    ("LAMBDA_VM_GPU_XCHECK", "diagnostics: recompute the card's composition and OOD values on the host"),
    ("LAMBDA_VM_GRIND_GRID", "number: the card grind's blocks per launch (default 1024)"),
    ("LAMBDA_VM_GRIND_SCAN_FACTOR", "number: expected hit distances one grind launch covers (default 8)"),
    ("LAMBDA_VM_HOST_HOIST", "the host work hoisted out of the walk, as a list"),
    ("LAMBDA_VM_INROW_SIDES_PINNED", "where the in-row side records are walked into"),
    ("LAMBDA_VM_KECCAK256_BOX_ALONE", "test only: the box test runs alone"),
    ("LAMBDA_VM_KECCAK_RND_ARRIVALS", "measurement: record KECCAK_RND's arrivals"),
    ("LAMBDA_VM_KECCAK_RND_OWN_GROUPS", "KECCAK_RND in groups of its own"),
    ("LAMBDA_VM_LAST_LEVEL_BLOWUP", "the host-verified last level's blowup"),
    ("LAMBDA_VM_LAST_LEVEL_EVALUATED", "switch: the last level's evaluated form"),
    ("LAMBDA_VM_LAST_LEVEL_FINAL", "the last level's final polynomial degree, or `off`"),
    ("LAMBDA_VM_LAST_LEVEL_FIRST_FOLD", "the last level's first fold, or `off`"),
    ("LAMBDA_VM_LAST_LEVEL_SHRINK", "the domain shrink of the last level's WHIR rounds"),
    ("LAMBDA_VM_LAST_LEVEL_WIRE", "the last level's wire encoding: `dedup` (default), `compact` or `rkyv`"),
    ("LAMBDA_VM_LEVELS_BESIDE_NICE", "switch: level 1's work beside the base runs at a lower priority"),
    ("LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL", "switch: level 1's builder takes the whole pool once the base returns"),
    ("LAMBDA_VM_LEVELS_CARD_BUDGET_PCT", "number: the levels' share of the card budget, 50 to 95"),
    ("LAMBDA_VM_LEVELS_CARD_PAD_MB", "number: MiB the levels keep under the card budget during the base"),
    ("LAMBDA_VM_LEVELS_COLUMNS_TILED", "switch: a level's host columns built a tile of rows at a time (default on two cards)"),
    ("LAMBDA_VM_LEVELS_COMMITS_BY_CARD", "switch: the levels' commits on lanes, one a card (default on)"),
    ("LAMBDA_VM_LEVELS_FREE_BESIDE", "switch: drop level 1's filled program beside the prove (default on)"),
    ("LAMBDA_VM_LEVELS_FREE_L2_BESIDE", "switch: drop level 2's filled program beside the prove"),
    ("LAMBDA_VM_LEVELS_NARROW_COMMIT", "the levels' narrow commit: `0`, `1` or `2` (staged)"),
    ("LAMBDA_VM_LEVELS_NARROW_STORE", "switch: the levels' upload store sent narrow (default on)"),
    ("LAMBDA_VM_LEVELS_PACKS_BESIDE", "switch: level 1's packs made beside the base (default on)"),
    ("LAMBDA_VM_LEVELS_PREPARE_PAR", "switch: prepare a level's tables a table and a column at a time in parallel"),
    ("LAMBDA_VM_LEVELS_PREPARE_PARALLEL", "switch: prepare a filled level's proof tables in parallel (default on)"),
    ("LAMBDA_VM_LEVELS_PROGRAM_POOL", "number: threads of level 1's pool beside the base (0: the shared pool)"),
    ("LAMBDA_VM_LEVELS_SETTLE_LATE", "switch: commit level 1's stacks at the base's end, trim the pool after"),
    ("LAMBDA_VM_LEVELS_STACKS", "where the levels' stacks are held: `held`, `retired` or `host`"),
    ("LAMBDA_VM_LEVELS_STACKS_BY_CARD", "switch: the levels' stacks split by card (default on)"),
    ("LAMBDA_VM_LEVELS_TAIL", "switch: the levels' tail off the path, lean fill beside and untrimmed readings (default on)"),
    ("LAMBDA_VM_LEVELS_UNTRIMMED", "switch: the levels' card readings without trimming the pool"),
    ("LAMBDA_VM_LEVELS_VALIDATE_AFTER_FILL", "switch: validate level 1's program after its fill, before the prove"),
    ("LAMBDA_VM_LEVELS_VALIDATE_AT_ONCE", "switch: run level 1's validator checks at once"),
    ("LAMBDA_VM_LFM_CAP_MUX", "how a BLAKE3 opening is checked against its cap"),
    ("LAMBDA_VM_LFM_HASH_SPLIT", "switch: split LFM_HASH by rows"),
    ("LAMBDA_VM_LFM_KEEP_BITWISE", "switch: keep BITWISE in every recursion program"),
    ("LAMBDA_VM_LIGHT_WALK", "the walkers' light walk: `1` or `2` (default)"),
    ("LAMBDA_VM_LOCAL_LANE", "under local lookups, phase A's lane runs the local argues beside the commits"),
    ("LAMBDA_VM_LOCAL_LANE_RETRY", "a commit lane retries local argues deferred for memory"),
    ("LAMBDA_VM_LOGUP_TIMING", "switch: time the card's LogUp phases (synchronizes)"),
    ("LAMBDA_VM_MAX_ROWS_LOG2", "number: the epoch pipeline's table row cap, 5 to 26"),
    ("LAMBDA_VM_MEMPOOL_RELEASE_MB", "number: the device memory pool's release threshold in MiB"),
    ("LAMBDA_VM_NO_GPU_COLUMNS", "diagnostics: build the argue's columns on the host"),
    ("LAMBDA_VM_NO_GPU_FACTORS", "diagnostics: build the argue's factors on the host"),
    ("LAMBDA_VM_NO_GPU_GKR", "diagnostics: run the GKR on the host"),
    ("LAMBDA_VM_NO_GPU_GRIND", "diagnostics: run the grind on the host"),
    ("LAMBDA_VM_NO_GPU_LOGUP", "diagnostics: run the LogUp on the host"),
    ("LAMBDA_VM_NO_GPU_MLE_EVAL", "diagnostics: evaluate MLEs on the host"),
    ("LAMBDA_VM_NO_GPU_OPEN", "diagnostics: open on the host"),
    ("LAMBDA_VM_NO_GPU_SUMCHECK", "diagnostics: run the sumchecks on the host"),
    ("LAMBDA_VM_NO_GPU_WHIR_COMMIT", "diagnostics: commit WHIR on the host"),
    ("LAMBDA_VM_NO_GPU_WHIR_FOLD", "diagnostics: fold WHIR on the host"),
    ("LAMBDA_VM_NSYS_CAPTURE_SPAN", "the span that gates an nsys capture range"),
    ("LAMBDA_VM_NTT_LAST_PASS_HASHES", "switch: hash in the NTT's last pass (default on)"),
    ("LAMBDA_VM_NVCC_LINEINFO", "build time: compile the CUDA kernels with line info"),
    ("LAMBDA_VM_NVTX_LIB", "the NVTX library's path"),
    ("LAMBDA_VM_PAGES_FIRST", "PAGE's tables handed on first"),
    ("LAMBDA_VM_PHASE_A_CS_PROBE", "measurement: phase A's constraint-sumcheck probe"),
    ("LAMBDA_VM_PHASE_B_MANY_FIRST", "phase B starts with the groups of many tables"),
    ("LAMBDA_VM_PHASE_B_MERGE_PROBE", "measurement: phase B's merge probe"),
    ("LAMBDA_VM_PHASE_B_OVERLAP", "phase B's overlap on the card"),
    ("LAMBDA_VM_PINNED_POOL_GIB", "number: the page-locked pool's size in GiB (0: off; unset: sized from the host)"),
    ("LAMBDA_VM_PINNED_POOL_PREFAULT", "switch: prefault the page-locked pool (default on)"),
    ("LAMBDA_VM_PINNED_PRODUCER_TEST_CHILD", "test only: the pinned producer test's child process"),
    ("LAMBDA_VM_POOL_EXEC_LOGS", "switch: the executor's window logs in the page-locked pool (default on)"),
    ("LAMBDA_VM_PROBE_SKIP_REG_CHECK", "measurement: skip the walk's register check on non-ECALL cycles"),
    ("LAMBDA_VM_REST_AIRS_BESIDE", "the rest's AIRs built beside the build"),
    ("LAMBDA_VM_RPX_MAXRREGCOUNT", "build time: the RPX kernels' register cap"),
    ("LAMBDA_VM_STREAM_CLASSES", "the card's background stream pool: `priority` (default) or `off`"),
    ("LAMBDA_VM_STREAM_KECCAK_RND", "KECCAK_RND's records streamed"),
    ("LAMBDA_VM_TEST_CLUSTER_BASE_ONLY", "test only: the cluster test proves the base alone"),
    ("LAMBDA_VM_TEST_CLUSTER_BOUNDARY_WORDS", "test only: the cluster test checks its boundary words"),
    ("LAMBDA_VM_TEST_CLUSTER_ETHREX_ELF", "test only: the ethrex ELF for the cluster test"),
    ("LAMBDA_VM_TEST_CLUSTER_ETHREX_INPUT", "test only: the ethrex input for the cluster test"),
    ("LAMBDA_VM_TEST_CLUSTER_ETHREX_LEVELS", "test only: the ethrex cluster test proves its levels"),
    ("LAMBDA_VM_TEST_CLUSTER_ETHREX_WINDOW_LOG2", "test only: the ethrex cluster test's window size"),
    ("LAMBDA_VM_TEST_CLUSTER_ETHREX_WORDS", "test only: the ethrex cluster test checks its words"),
    ("LAMBDA_VM_TEST_CLUSTER_RANGE_FIXTURE", "test only: the cluster test writes its range fixture"),
    ("LAMBDA_VM_TEST_CLUSTER_RUNNER", "test only: a `cli` binary for the cluster runner gate"),
    ("LAMBDA_VM_TEST_CLUSTER_SERIAL_HASH", "test only: hash serially in the cluster test"),
    ("LAMBDA_VM_TEST_CLUSTER_TOPOLOGY", "test only: the cluster test's topology file"),
    ("LAMBDA_VM_TEST_CLUSTER_WORKER", "test only: the cluster test worker's id"),
    ("LAMBDA_VM_TEST_FAULT_CARD_FILL_SKIP", "test faults: records the card fill skips"),
    ("LAMBDA_VM_TEST_FAULT_CARD_FILL_SWAP", "test faults: two CPU columns the card fill swaps (`<a>,<b>`)"),
    ("LAMBDA_VM_TEST_ONLY_HOST_FALLBACK", "test only: the card commit's abort falls back to the host"),
    ("LAMBDA_VM_TEST_OWN_PROCESS", "test only: the one test a test's own process runs"),
    ("LAMBDA_VM_TEST_POSTURE_PROOFS", "test only: the directory of the cross-posture proofs"),
    ("LAMBDA_VM_TEST_PROOF_DIR", "test only: a directory for a test's proofs"),
    ("LAMBDA_VM_TEST_RANGE_CUTS", "test only: the range cuts a fixture test proves"),
    ("LAMBDA_VM_TEST_RANGE_ELF", "test only: the ELF a range fixture test proves"),
    ("LAMBDA_VM_TEST_RANGE_FILE", "test only: a range file a test verifies"),
    ("LAMBDA_VM_TEST_RANGE_FIXTURE_DIR", "test only: where a range fixture is written"),
    ("LAMBDA_VM_TEST_RANGE_INPUT", "test only: the input a range fixture test proves"),
    ("LAMBDA_VM_TEST_RANGE_PROFILE", "test only: the compression profile of a range fixture"),
    ("LAMBDA_VM_TEST_REPEAT_TOPOLOGY", "test only: the topology of the repeat runner test"),
    ("LAMBDA_VM_TEST_VERIFY_IDENTITY_ARCHIVES", "test only: verify the identity archives"),
    ("LAMBDA_VM_TEST_WRAP_ELF", "test only: the ELF of the wrap fixture"),
    ("LAMBDA_VM_TEST_WRAP_FIXTURE", "test only: the wrap fixture's path"),
    ("LAMBDA_VM_TEST_WRAP_FIXTURE_ACTION", "test only: what to do with the wrap fixture (`prove`)"),
    ("LAMBDA_VM_TEST_WRAP_INPUT", "test only: the input of the wrap fixture"),
    ("LAMBDA_VM_TIMELINE_JSON", "a path the instruments write a span timeline to"),
    ("LAMBDA_VM_TOP_PATHS_HOST", "diagnostics: open the kept-top paths on the host"),
    ("LAMBDA_VM_TRACE", "the optional reports, a comma list (`math::trace`)"),
    ("LAMBDA_VM_TREE_LEVEL_PURGE", "purge the allocator between recursion levels"),
    ("LAMBDA_VM_TREE_PROGRAM_BUDGET", "the recursion programs admitted past the room"),
    ("LAMBDA_VM_TREE_PROGRAM_BUDGET_SHARE", "number: the room share of the recursion programs' budget"),
    ("LAMBDA_VM_TWO_CARD_LEVELS", "the recursion levels on a second card: `auto`, `on` or `off`"),
    ("LAMBDA_VM_TWO_CARD_OPENINGS", "phase B's openings on a second card"),
    ("LAMBDA_VM_TWO_CARD_SPLIT", "phase B's groups split over two cards: `auto`, `on` or `off`"),
    ("LAMBDA_VM_VRAM_BUDGET_MB", "number: the card's memory budget in MiB"),
    ("LAMBDA_VM_WALK_CUTS", "the walk's cuts, as a list"),
    ("LAMBDA_VM_WHIR_GROUP", "the WHIR grouping: `indexed` (default) or `per-poly` (the harness's; the CLI takes --group)"),
    ("LAMBDA_VM_WHIR_LEAF_QUERY", "the WHIR leaf query form"),
    ("LAMBDA_VM_WHIR_LEAN_ROUNDS", "the stacked opening's lean rounds (`auto` by default)"),
    ("LAMBDA_VM_WHIR_LEAN_TILES", "the tiles of a stacked opening's lean rounds"),
    ("LAMBDA_VM_WLFM_CHIP_RECORDS", "switch: the W-LFM chips held as records (default on)"),
    ("LAMBDA_VM_WLFM_LEAN_BESIDE", "switch: fill the lean round tables as execution waves finish"),
    ("LAMBDA_VM_WLFM_NARROW_CHIPS", "switch: pack chip columns before upload"),
    ("LAMBDA_VM_WORD_CHUNKS", "the word tables' chunks"),
    ("LAMBDA_VM_WORD_STREAM", "switch: stream the word tables (default on, `0` builds them at the finish)"),
    ("LAMBDA_VM_WRAP_STREAM", "switch: stream the last level's wrap"),
    ("LAMBDA_VM_ZC_BUS_FROM_ROWS", "switch: the zerocheck's bus sum made from rows (default on)"),
    ("LAMBDA_VM_ZC_GRID_SPLIT", "the zerocheck grid's split (default on, `0` off)"),
    ("LAMBDA_VM_ZF_CAP", "proof format: the Merkle cap of every univariate STARK tree"),
    ("LAMBDA_VM_ZF_FRI", "proof format: the FRI fold schedule (`dp` or `pair`)"),
    ("LAMBDA_VM_ZF_LFM_MERGE", "proof format: equal-height LFM chips merged into one AIR"),
    ("LAMBDA_VM_ZF_ONE_ROW", "proof format: one-row trace openings"),
    ("LAMBDA_VM_ZF_WHIR_BLOWUP", "proof format: the WHIR base code's blowup"),
    ("LAMBDA_VM_ZF_WHIR_CAP", "proof format: the Merkle cap of every WHIR chain tree"),
    ("LAMBDA_VM_ZF_WHIR_FOLDS", "proof format: the WHIR first-round fold"),
    ("LAMBDA_VM_ZF_WHIR_GRIND", "proof format: the WHIR proof of work before the queries or everywhere"),
    ("LAMBDA_VM_ZF_WHIR_GRIND_BITS", "proof format: the WHIR proof-of-work bits"),
    ("LAMBDA_VM_ZF_WHIR_LEAVES", "proof format: the WHIR round-0 leaf order"),
    ("LAMBDA_VM_ZF_WHIR_STACK", "proof format: the WHIR stack cap in variables"),
    ("LAMBDA_VM_ZF_WHIR_TREES", "proof format: the WHIR round-0 trees of a block group's run"),
    ("LFM_BALU_MAX_CHUNK_ROWS_LOG2", "number: the BALU chunk's row cap (log2)"),
    ("LFM_BLAKE3_MAX_CHUNK_ROWS_LOG2", "number: the BLAKE3 chunk's row cap (log2)"),
    ("LFM_EXEC_PARALLEL", "switch: execute LFM programs level-parallel (default on)"),
    ("LFM_PRECOMPUTED_TREE_CACHE_CAP", "number: entries of the precomputed-tree cache (default: the posture's)"),
    ("LFM_TRACE_PROBE_LOG_ROWS", "test only: the trace probe's rows (log2)"),
    ("LFM_WHIR_RETENTION", "switch: keep WHIR leaf layers for reuse (default on)"),
    ("LFM_WHIR_SHARE_INVERSE", "switch: the share form's inverse (default on)"),
];

/// Whether `name` is under a registered prefix ([`PREFIXES`]).
pub fn covered(name: &str) -> bool {
    PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Whether `name` is registered.
pub fn registered(name: &str) -> bool {
    WORDS.binary_search_by(|(w, _)| w.cmp(&name)).is_ok()
}

/// The registered word closest to `name` by edit distance.
pub fn closest(name: &str) -> &'static str {
    WORDS
        .iter()
        .map(|&(w, _)| (distance(name, w), w))
        .min()
        .map(|(_, w)| w)
        .unwrap_or("")
}

fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let next = (prev + usize::from(ca != cb))
                .min(row[j] + 1)
                .min(row[j + 1] + 1);
            prev = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

/// The first covered word in `names` that is not registered, as the
/// refusal's text naming the closest registered word.
pub fn check_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    let mut unknown: Vec<&str> = names
        .into_iter()
        .filter(|n| covered(n) && !registered(n))
        .collect();
    unknown.sort_unstable();
    match unknown.first() {
        None => Ok(()),
        Some(name) => Err(format!(
            "{name} is not a word this build reads (did you mean {}?); unset it. \
             The words are listed in prover/src/env_words.rs",
            closest(name)
        )),
    }
}

/// What a switch or number word takes ([`math::env_word`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// `0`, `1`, `off` or `on`.
    Switch,
    /// A whole number.
    Count,
    /// A decimal number.
    Decimal,
}

impl Value {
    fn accepts(self, name: &str, word: &str) -> bool {
        use math::env_word::{number_word, switch_word};
        match self {
            Self::Switch => switch_word(name, Some(word)).is_ok(),
            Self::Count => number_word::<u64>(name, Some(word)).is_ok(),
            Self::Decimal => number_word::<f64>(name, Some(word)).is_ok(),
        }
    }

    fn accepted(self) -> &'static str {
        match self {
            Self::Switch => "0, 1, off or on",
            Self::Count => "a whole number",
            Self::Decimal => "a decimal number",
        }
    }
}

/// The words read through [`math::env_word`]'s switch and number readers,
/// sorted, with what each takes. Their values are checked before any work
/// starts ([`check_vars`]), so the readers' own refusal, which can come
/// mid-proof, is a guard that never fires. A few have no registered prefix
/// (`TABLE_PARALLELISM`, test words); the other words name a form and keep
/// their own parsers.
pub const VALUES: &[(&str, Value)] = &[
    ("BLOCK_WHIR_ARGUE_CAP", Value::Count),
    ("BLOCK_WHIR_LAYOUT_WORKERS", Value::Count),
    ("DEBUG_BUS_ID", Value::Count),
    ("LAMBDA_VM_ARGUE_FUSED_XCHECK", Value::Switch),
    ("LAMBDA_VM_ARGUE_GKR_GRUEN_XCHECK", Value::Switch),
    ("LAMBDA_VM_ARGUE_HOST_TREE_LEAN", Value::Switch),
    ("LAMBDA_VM_ARGUE_XCHECK", Value::Switch),
    ("LAMBDA_VM_B3L_RECORDS", Value::Switch),
    ("LAMBDA_VM_BASE_SPLIT", Value::Switch),
    ("LAMBDA_VM_BLOCK_MEMORY_RESERVE_PER_G", Value::Decimal),
    ("LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB", Value::Decimal),
    ("LAMBDA_VM_BLOCK_REGEN_GENERATORS", Value::Count),
    ("LAMBDA_VM_BLOCK_REGEN_LEAD", Value::Count),
    ("LAMBDA_VM_BLOCK_REGEN_RESERVE_GIB", Value::Decimal),
    ("LAMBDA_VM_BLOCK_REGEN_REST_AHEAD_GIB", Value::Decimal),
    ("LAMBDA_VM_BLOCK_REGEN_REST_GENERATORS", Value::Count),
    ("LAMBDA_VM_CARD_ALIASES", Value::Switch),
    ("LAMBDA_VM_CARD_ROWS_CACHE_MIB", Value::Count),
    ("LAMBDA_VM_CLAIMS_TILED", Value::Switch),
    ("LAMBDA_VM_CLUSTER_CHECK_ON_CARD", Value::Switch),
    ("LAMBDA_VM_CLUSTER_LEAF_LANE_THREADS", Value::Count),
    ("LAMBDA_VM_CLUSTER_OWNER_GROUPS", Value::Switch),
    ("LAMBDA_VM_DETERMINISTIC_GRIND", Value::Switch),
    ("LAMBDA_VM_DISABLE_DEVICE_ONLY", Value::Switch),
    ("LAMBDA_VM_DISABLE_GPU_COMPOSITION", Value::Switch),
    ("LAMBDA_VM_ENCODE_MOBIUS_IN_NTT", Value::Switch),
    ("LAMBDA_VM_FINISH_HEAD_PARALLEL", Value::Switch),
    ("LAMBDA_VM_FIXED_TRACE_HASH", Value::Switch),
    ("LAMBDA_VM_GKR_TWO_LEVEL_FOLDS", Value::Switch),
    ("LAMBDA_VM_GPU_BARY_THRESHOLD", Value::Count),
    ("LAMBDA_VM_GPU_DEVICE_ONLY_THRESHOLD", Value::Count),
    ("LAMBDA_VM_GPU_FORCE_DOWNGRADE", Value::Switch),
    ("LAMBDA_VM_GPU_LDE_THRESHOLD", Value::Count),
    ("LAMBDA_VM_GPU_SERIALIZE_R2", Value::Switch),
    ("LAMBDA_VM_GPU_XCHECK", Value::Switch),
    ("LAMBDA_VM_GRIND_GRID", Value::Count),
    ("LAMBDA_VM_GRIND_SCAN_FACTOR", Value::Count),
    ("LAMBDA_VM_LEVELS_BESIDE_NICE", Value::Switch),
    ("LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL", Value::Switch),
    ("LAMBDA_VM_LEVELS_COLUMNS_TILED", Value::Switch),
    ("LAMBDA_VM_LEVELS_FREE_BESIDE", Value::Switch),
    ("LAMBDA_VM_LEVELS_FREE_L2_BESIDE", Value::Switch),
    ("LAMBDA_VM_LEVELS_NARROW_STORE", Value::Switch),
    ("LAMBDA_VM_LEVELS_PACKS_BESIDE", Value::Switch),
    ("LAMBDA_VM_LEVELS_PREPARE_PAR", Value::Switch),
    ("LAMBDA_VM_LEVELS_PREPARE_PARALLEL", Value::Switch),
    ("LAMBDA_VM_LEVELS_SETTLE_LATE", Value::Switch),
    ("LAMBDA_VM_LEVELS_STACKS_BY_CARD", Value::Switch),
    ("LAMBDA_VM_LEVELS_TAIL", Value::Switch),
    ("LAMBDA_VM_LEVELS_UNTRIMMED", Value::Switch),
    ("LAMBDA_VM_LEVELS_VALIDATE_AFTER_FILL", Value::Switch),
    ("LAMBDA_VM_LEVELS_VALIDATE_AT_ONCE", Value::Switch),
    ("LAMBDA_VM_LFM_HASH_SPLIT", Value::Switch),
    ("LAMBDA_VM_LFM_KEEP_BITWISE", Value::Switch),
    ("LAMBDA_VM_LOGUP_TIMING", Value::Switch),
    ("LAMBDA_VM_MAX_ROWS_LOG2", Value::Count),
    ("LAMBDA_VM_MEMPOOL_RELEASE_MB", Value::Count),
    ("LAMBDA_VM_NO_GPU_COLUMNS", Value::Switch),
    ("LAMBDA_VM_NO_GPU_FACTORS", Value::Switch),
    ("LAMBDA_VM_NO_GPU_GKR", Value::Switch),
    ("LAMBDA_VM_NO_GPU_GRIND", Value::Switch),
    ("LAMBDA_VM_NO_GPU_LOGUP", Value::Switch),
    ("LAMBDA_VM_NO_GPU_MLE_EVAL", Value::Switch),
    ("LAMBDA_VM_NO_GPU_OPEN", Value::Switch),
    ("LAMBDA_VM_NO_GPU_SUMCHECK", Value::Switch),
    ("LAMBDA_VM_NO_GPU_WHIR_COMMIT", Value::Switch),
    ("LAMBDA_VM_NO_GPU_WHIR_FOLD", Value::Switch),
    ("LAMBDA_VM_NTT_LAST_PASS_HASHES", Value::Switch),
    ("LAMBDA_VM_PINNED_POOL_GIB", Value::Count),
    ("LAMBDA_VM_PINNED_POOL_PREFAULT", Value::Switch),
    ("LAMBDA_VM_POOL_EXEC_LOGS", Value::Switch),
    ("LAMBDA_VM_TEST_CLUSTER_SERIAL_HASH", Value::Switch),
    ("LAMBDA_VM_TEST_FAULT_CARD_FILL_SKIP", Value::Count),
    ("LAMBDA_VM_TEST_ONLY_HOST_FALLBACK", Value::Switch),
    ("LAMBDA_VM_TOP_PATHS_HOST", Value::Switch),
    ("LAMBDA_VM_VRAM_BUDGET_MB", Value::Count),
    ("LAMBDA_VM_WLFM_CHIP_RECORDS", Value::Switch),
    ("LAMBDA_VM_WLFM_LEAN_BESIDE", Value::Switch),
    ("LAMBDA_VM_WLFM_NARROW_CHIPS", Value::Switch),
    ("LAMBDA_VM_ZC_BUS_FROM_ROWS", Value::Switch),
    ("LFM_EXEC_PARALLEL", Value::Switch),
    ("LFM_PRECOMPUTED_TREE_CACHE_CAP", Value::Count),
    ("LFM_WHIR_RETENTION", Value::Switch),
    ("LFM_WHIR_SHARE_INVERSE", Value::Switch),
    ("LV_CUT_PASS_REFUSES", Value::Switch),
    ("TABLE_PARALLELISM", Value::Count),
];

/// What `name` takes, when it is a switch or number word.
pub fn value_of(name: &str) -> Option<Value> {
    VALUES
        .binary_search_by(|(w, _)| w.cmp(&name))
        .ok()
        .map(|i| VALUES[i].1)
}

/// [`check_names`] over the names of `vars`, then each switch or number
/// word's value ([`VALUES`]): the first refusal, naming the word, its value
/// and what it takes.
pub fn check_vars<'a>(vars: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<(), String> {
    let mut vars: Vec<(&str, &str)> = vars.into_iter().collect();
    vars.sort_unstable();
    check_names(vars.iter().map(|&(n, _)| n))?;
    for (name, word) in vars {
        if let Some(value) = value_of(name)
            && !value.accepts(name, word)
        {
            return Err(format!(
                "{name}={word:?} is refused: it takes {}",
                value.accepted()
            ));
        }
    }
    Ok(())
}

/// [`check_vars`] over this process's environment. A word or value that is
/// not unicode is refused by name.
pub fn check_environment() -> Result<(), String> {
    let mut vars = Vec::new();
    for (name, word) in std::env::vars_os() {
        let Ok(name) = name.into_string() else {
            continue;
        };
        match word.into_string() {
            Ok(word) => vars.push((name, word)),
            Err(word) if covered(&name) || value_of(&name).is_some() => {
                return Err(format!("{name}={word:?} is refused: not unicode"));
            }
            Err(_) => {}
        }
    }
    check_vars(vars.iter().map(|(n, w)| (n.as_str(), w.as_str())))
}

#[cfg(test)]
mod tests;
