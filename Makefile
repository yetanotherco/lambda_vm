.PHONY: deps deps-linux deps-macos compile-programs-asm compile-programs-rust compile-bench \
compile-programs compile-recursion-elfs clean-asm clean-rust clean-bench clean-shared \
clean-recursion-elfs clean test test-asm \
test-rust test-ethrex test-ethrex-offline test-executor test-syscalls test-flamegraph flamegraph-prover test-profile-recursion test-profile-recursion-single test-profile-recursion-multi \
test-profile-recursion-block recursion-profile-block-input \
test-fast test-prover test-prover-all test-prover-debug test-math-cuda test-blake3-host-kat test-rpx-host-kat test-p1w16-host-kat test-ntt-cm-host-kat test-whir-host-kat test-gkr-host-kat test-gkr2-host-kat test-eq-dot-host-kat test-round-slot-host-kat test-fill-host-kat test-blake3-second-source test-cuda-integration test-cuda-d1 test-cuda-fallback \
test-prover-cuda test-prover-comprehensive-cuda test-prover-identities-cuda test-cluster-cuda test-cluster-host test-cross-posture test-cross-posture-cuda \
bench-math-cuda bench-prover bench-prover-cuda build check clippy fmt lint regen-ethrex-fixtures \
update-ethrex-fixture-checksums check-ethrex-fixture-checksums ethrex-real-block-fixture \
ethrex-real-block-cache ethrex-real-block-converter-cache print-real-block-fixture \
print-real-block-fixture-url \
test-ethrex-real-block-converter regen-real-block-fixture

UNAME := $(shell uname)

deps:
ifeq ($(UNAME), Linux)
deps: deps-linux
endif
ifeq ($(UNAME), Darwin)
deps: deps-macos
endif

deps-linux:
	@# TODO
	@echo "not yet implemented"
	@exit 1

deps-macos:
	brew tap riscv-software-src/riscv
	brew install riscv-software-src/riscv/riscv-gnu-toolchain

ASM_PROGRAMS_DIR=./executor/programs/asm
ASM_ARTIFACTS_DIR=./executor/program_artifacts/asm

RUST_PROGRAMS_DIR=./executor/programs/rust
RUST_ARTIFACTS_DIR=./executor/program_artifacts/rust

BENCH_PROGRAMS_DIR=./executor/programs/bench
BENCH_ARTIFACTS_DIR=./executor/program_artifacts/bench

SHARED_TARGET_DIR=./executor/shared_target

ASM_PROGRAMS := $(wildcard $(ASM_PROGRAMS_DIR)/*.s)
ASM_ARTIFACTS := $(patsubst $(ASM_PROGRAMS_DIR)/%.s,$(ASM_ARTIFACTS_DIR)/%.elf,$(ASM_PROGRAMS))

RUST_PROGRAM_DIRS := $(dir $(wildcard $(RUST_PROGRAMS_DIR)/*/Cargo.toml))
RUST_PROGRAMS := $(notdir $(basename $(RUST_PROGRAM_DIRS:%/=%)))
RUST_ARTIFACTS := $(addprefix $(RUST_ARTIFACTS_DIR)/, $(addsuffix .elf, $(RUST_PROGRAMS)))

BENCH_PROGRAM_DIRS := $(dir $(wildcard $(BENCH_PROGRAMS_DIR)/*/Cargo.toml))
BENCH_PROGRAMS := $(notdir $(basename $(BENCH_PROGRAM_DIRS:%/=%)))
BENCH_ARTIFACTS := $(addprefix $(BENCH_ARTIFACTS_DIR)/, $(addsuffix .elf, $(BENCH_PROGRAMS)))

# Recursion smoke-test guests, in bench_vs/lambda/ (shared with bench_vs/run.sh)
# rather than executor/programs/. The recursion guest is the in-VM STARK verifier.
#
# `continuation-fixture` is the exception and the reason this comment grew: it has
# no benchmark arm and run.sh does not build it. It lives here anyway because
# `proof_fixture::read_inner_elf` reads the recursion artifact directory, and
# because it is a sibling of `fibonacci` in everything but its tail — which is
# precisely what must not be added to the benchmarked one, whose whole job is to
# run the same program as bench_vs/sp1/fibonacci. See its own main.rs.
RECURSION_GUESTS_DIR=./bench_vs/lambda
RECURSION_ARTIFACTS_DIR=./executor/program_artifacts/recursion
RECURSION_GUESTS := empty fibonacci continuation-fixture
RECURSION_ARTIFACTS := $(addprefix $(RECURSION_ARTIFACTS_DIR)/, $(addsuffix .elf, $(RECURSION_GUESTS)))

# The recursion verifier itself (bench_vs/lambda/recursion) requires picking
# exactly one of its preset Cargo features at build time (fixes the inner
# ProofOptions — see main.rs). Each preset builds its own distinctly named
# [[bin]] (recursion-<preset>-bench) to its own artifact, via the
# define/foreach/eval below rather than the generic %.elf pattern rule.
# `required-features` is a subset match, so e.g. `--features "continuation min"`
# also satisfies plain `recursion-min-bench`'s `required-features = ["min"]`,
# racing a concurrent `make -j` build of `recursion-min.elf` for the same
# shared-target-dir path. `--bin $(2)` in build_guest_elf pins each invocation
# to its one target bin.
RECURSION_VERIFIER_PRESETS := min blowup2 blowup4 blowup8
# `continuation` feature: verify a multi-epoch ContinuationProof bundle instead
# of a monolithic VmProof. Only the presets the benchmarks actually measure.
RECURSION_CONT_PRESETS := min blowup2 blowup4
RECURSION_VERIFIER_ARTIFACTS := $(addprefix $(RECURSION_ARTIFACTS_DIR)/recursion-, $(addsuffix .elf, $(RECURSION_VERIFIER_PRESETS))) \
	$(addprefix $(RECURSION_ARTIFACTS_DIR)/recursion-cont-, $(addsuffix .elf, $(RECURSION_CONT_PRESETS)))

# Override with: make ... SYSROOT_DIR=$HOME/.lambda-vm-sysroot
# to install the sysroot in a user-writable location and avoid sudo.
SYSROOT_DIR ?= /opt/lambda-vm-sysroot
SYSROOT_URL := https://lambda.alignedlayer.com/lambda-vm-sysroot-rv64im.tar.gz
SYSROOT_SHA256 := 420e394a096f3859235e3a8121a8d5a10f995ac48e636e8d700f17d50803a0e7
# CFLAGS for guest programs with C dependencies: overrides the hardcoded `/opt/lambda-vm-sysroot`
# in their .cargo/config.toml so cargo picks up our $(SYSROOT_DIR) instead.
# $(abspath ...) because the build rule cd's into the program dir before invoking cargo.
SYSROOT_CFLAGS := --target=riscv64 -march=rv64im -mabi=lp64 --sysroot=$(abspath $(SYSROOT_DIR))

CLANG ?= clang
ASM_CFLAGS ?= --target=riscv64 -march=rv64im -mabi=lp64
ASM_LDFLAGS ?= -fuse-ld=lld -nostdlib -Wl,-e,main

# Custom RV64IM target spec location
RV64_TARGET_SPEC=$(CURDIR)/executor/programs/riscv64im-lambda-vm-elf.json

.PHONY: test test-syscalls test-ethrex-crypto prepare-sysroot

# The guard checks for include/stdlib.h (not just the include/ dir) so that a PARTIAL
# sysroot — directories present but missing the C standard library headers — is detected
# as incomplete and re-provisioned, instead of being mistaken for a complete one. When it
# re-provisions, it first removes any existing $(SYSROOT_DIR) and re-extracts from scratch,
# so a partial/stale/corrupt sysroot self-heals without manual intervention on the runner.
# A basename allowlist guards the rm -rf: SYSROOT_DIR must end in lambda-vm-sysroot or
# .lambda-vm-sysroot, so an accidental override (e.g. SYSROOT_DIR=/opt) can't be wiped,
# especially via the sudo fallback. This is typo/misconfig prevention, NOT a security
# boundary — a caller that controls SYSROOT_DIR can still point it at any */lambda-vm-sysroot.
prepare-sysroot:
	@set -e; \
	if [ -f "$(SYSROOT_DIR)/include/stdlib.h" ] && [ -d "$(SYSROOT_DIR)/lib" ]; then \
		echo "Sysroot already exists at $(SYSROOT_DIR)"; \
	else \
		case "$$(basename "$(SYSROOT_DIR)")" in \
			lambda-vm-sysroot|.lambda-vm-sysroot) : ;; \
			*) echo "prepare-sysroot: refusing to (sudo) rm -rf SYSROOT_DIR=$(SYSROOT_DIR) - expected a path ending in lambda-vm-sysroot or .lambda-vm-sysroot"; exit 1 ;; \
		esac; \
		tmp_dir=""; \
		cleanup() { if [ -n "$$tmp_dir" ]; then rm -rf "$$tmp_dir"; fi; }; \
		trap 'cleanup' EXIT; \
		trap 'cleanup; exit 130' INT; \
		trap 'cleanup; exit 143' TERM; \
		tmp_dir="$$(mktemp -d /tmp/lambda-vm-sysroot.XXXXXX)"; \
		tarball="$$tmp_dir/lambda-vm-sysroot-rv64im.tar.gz"; \
		echo "Provisioning sysroot at $(SYSROOT_DIR) (downloading lambda-vm-sysroot-rv64im.tar.gz)..."; \
		curl -fL --proto '=https' "$(SYSROOT_URL)" -o "$$tarball"; \
		echo "Verifying sysroot checksum..."; \
		checksum_ok=false; \
		if command -v sha256sum >/dev/null 2>&1; then \
			printf '%s  %s\n' "$(SYSROOT_SHA256)" "$$tarball" | sha256sum -c - >/dev/null && checksum_ok=true; \
		elif command -v shasum >/dev/null 2>&1; then \
			actual="$$(shasum -a 256 "$$tarball" | awk '{print $$1}')"; \
			[ "$$actual" = "$(SYSROOT_SHA256)" ] && checksum_ok=true; \
		else \
			echo "prepare-sysroot: missing sha256sum or shasum for checksum verification" >&2; \
			exit 1; \
		fi; \
		if [ "$$checksum_ok" != true ]; then \
			echo "prepare-sysroot: checksum mismatch for $(SYSROOT_URL)" >&2; \
			exit 1; \
		fi; \
		echo "Extracting sysroot to $(SYSROOT_DIR)..."; \
		if mkdir -p "$(SYSROOT_DIR)" 2>/dev/null && [ -w "$(SYSROOT_DIR)" ]; then \
			rm -rf "$(SYSROOT_DIR)" && mkdir -p "$(SYSROOT_DIR)" \
				&& tar -xzf "$$tarball" -C "$(SYSROOT_DIR)" --strip-components=1 --no-same-owner \
				|| { rm -rf "$(SYSROOT_DIR)"; exit 1; }; \
		else \
			echo "$(SYSROOT_DIR) is not writable; using sudo."; \
			echo "Tip: re-run with SYSROOT_DIR=\$$HOME/.lambda-vm-sysroot to avoid sudo."; \
			sudo rm -rf "$(SYSROOT_DIR)" && sudo mkdir -p "$(SYSROOT_DIR)" \
				&& sudo tar -xzf "$$tarball" -C "$(SYSROOT_DIR)" --strip-components=1 --no-same-owner \
				|| { sudo rm -rf "$(SYSROOT_DIR)"; exit 1; }; \
		fi; \
	fi

compile-programs-asm: $(ASM_ARTIFACTS)

$(ASM_ARTIFACTS_DIR):
	mkdir -p $@

$(ASM_ARTIFACTS_DIR)/%.elf: $(ASM_PROGRAMS_DIR)/%.s | $(ASM_ARTIFACTS_DIR)
	$(CLANG) $(ASM_CFLAGS) $(ASM_LDFLAGS) $< -o $@

compile-programs-rust: prepare-sysroot $(RUST_ARTIFACTS)

compile-bench: prepare-sysroot $(BENCH_ARTIFACTS)

# NOTE: the recursion smoke tests read these prebuilt guest ELFs. The fast ones
# run on every `cargo test` (so `make test`, which depends on this target, needs
# them); the slow ones stay #[ignore]d (only `test-prover-all` runs them). We
# compile the guest ELFs on every build so the tests always have them ready.
compile-programs: compile-programs-asm compile-programs-rust compile-bench compile-recursion-elfs

compile-recursion-elfs: prepare-sysroot $(RECURSION_ARTIFACTS) $(RECURSION_VERIFIER_ARTIFACTS)

$(RECURSION_ARTIFACTS_DIR):
	mkdir -p $@


$(RUST_ARTIFACTS_DIR):
	mkdir -p $@

$(BENCH_ARTIFACTS_DIR):
	mkdir -p $@

# The guest .elf rules depend on FORCE so their recipe always runs: cargo already
# tracks the full dependency graph, so we let it decide what to rebuild (a fast
# no-op when nothing changed) rather than re-encode that in Make prereqs.
.PHONY: FORCE
FORCE:

# The guest .elf rules all share one canned recipe: the cargo build invocation is
# identical across the rust, bench, and recursion guests. They differ in the
# crate directory ($(1), the full path — callers interpolate $* themselves, so
# a target's stem needn't match its crate dir name, e.g. the recursion-verifier
# presets below), the built binary's filename ($(2)), and optional extra cargo
# args ($(3), e.g. `--features min`). cargo owns the dep graph (see FORCE
# above), so the recipe always runs and lets cargo decide what to rebuild.
define build_guest_elf
cd $(1) && \
	CARGO_TARGET_DIR=$(abspath $(SHARED_TARGET_DIR)) \
	CFLAGS_riscv64im_lambda_vm_elf="$(SYSROOT_CFLAGS)" \
	rustup run nightly-2026-02-01 cargo build --release \
		--target $(RV64_TARGET_SPEC) \
		-Z build-std=core,alloc,std,compiler_builtins,panic_abort \
		-Z build-std-features=compiler-builtins-mem \
		-Z json-target-spec \
		--bin $(2) \
		$(3)
cp $(SHARED_TARGET_DIR)/riscv64im-lambda-vm-elf/release/$(2) $@
endef

# Compile rust (64-bit)
# Order-only `| prepare-sysroot` so a direct `make .../foo.elf` provisions the sysroot
# first (the aggregate compile-programs-rust/compile-bench targets already do, but a
# bare pattern-rule invocation like `make -B .../ethrex.elf` would otherwise skip it
# and fail to compile guest C dependencies). Order-only because prepare-sysroot is
# .PHONY — a normal prereq would force a rebuild every time; its recipe is idempotent.
$(RUST_ARTIFACTS_DIR)/%.elf: FORCE | prepare-sysroot $(RUST_ARTIFACTS_DIR)
	$(call build_guest_elf,$(RUST_PROGRAMS_DIR)/$*,$*)

# Compile rust benches (64-bit)
$(BENCH_ARTIFACTS_DIR)/%.elf: FORCE | prepare-sysroot $(BENCH_ARTIFACTS_DIR)
	$(call build_guest_elf,$(BENCH_PROGRAMS_DIR)/$*,$*)

# Recursion-suite guests (bench_vs/lambda/): the crate's binary is <name>-bench, so
# copy <name>-bench -> <name>.elf. std-inclusive build-std covers both the no_std
# inner guests and the std recursion verifier. Prover tests read these prebuilt
# artifacts like every other program (see prover/src/tests/recursion_smoke_test.rs).
$(RECURSION_ARTIFACTS_DIR)/%.elf: FORCE | prepare-sysroot $(RECURSION_ARTIFACTS_DIR)
	$(call build_guest_elf,$(RECURSION_GUESTS_DIR)/$*,$*-bench)

# One differently named [[bin]] per preset (recursion-<preset>-bench, gated on
# that preset's Cargo feature) -> a differently named artifact. define/foreach/
# eval rather than a pattern rule (stem "recursion-min" wouldn't match crate
# dir "recursion") or copy-paste (presets list is the single source of truth).
# $(1) is the preset; the recipe uses $$ so `$$(call build_guest_elf,...)`
# expands at recipe-run time (where $@ is defined).
#
# No preset enables `absorb`. That feature routes the verifier legs' coalesced
# leaf hashing through the chained-absorb ecall, whose accelerator implements
# six rounds only, so it turns `crypto/blake3-6round` on; every BLAKE3 in a
# default build is standard 7-round now, and `stark::config` refuses a build of
# the commitment configuration at six. Add `absorb` here only together with a
# six-round configuration.
RECURSION_GUEST_FEATURES :=
define recursion_verifier_rule
$(RECURSION_ARTIFACTS_DIR)/recursion-$(1).elf: FORCE | prepare-sysroot $(RECURSION_ARTIFACTS_DIR)
	$$(call build_guest_elf,$$(RECURSION_GUESTS_DIR)/recursion,recursion-$(1)-bench,--features "$(1) $$(RECURSION_GUEST_FEATURES)")
endef
$(foreach preset,$(RECURSION_VERIFIER_PRESETS),$(eval $(call recursion_verifier_rule,$(preset))))

# Continuation variants: same crate, `continuation` feature on top of the preset
# feature -> recursion-cont-<preset>-bench -> recursion-cont-<preset>.elf.
define recursion_cont_verifier_rule
$(RECURSION_ARTIFACTS_DIR)/recursion-cont-$(1).elf: FORCE | prepare-sysroot $(RECURSION_ARTIFACTS_DIR)
	$$(call build_guest_elf,$$(RECURSION_GUESTS_DIR)/recursion,recursion-cont-$(1)-bench,--features "continuation $(1) $$(RECURSION_GUEST_FEATURES)")
endef
$(foreach preset,$(RECURSION_CONT_PRESETS),$(eval $(call recursion_cont_verifier_rule,$(preset))))

clean-asm:
	-rm -rf $(ASM_ARTIFACTS_DIR)

clean-rust:
	-rm -rf $(RUST_ARTIFACTS_DIR)

clean-bench:
	-rm -rf $(BENCH_ARTIFACTS_DIR)

clean-shared:
	-rm -rf $(SHARED_TARGET_DIR)

clean-recursion-elfs:
	-rm -rf $(RECURSION_ARTIFACTS_DIR)

clean: clean-asm clean-rust clean-bench clean-shared clean-recursion-elfs

test-executor: compile-programs
	cargo test -p executor

test-asm: compile-programs-asm
	cargo test -p executor --test asm

test-rust: compile-programs-rust
	cargo test -p executor --test rust

# ===== Real block: the benchmark workload =====
#
# A genuine Ethereum block, as opposed to the synthetic N-plain-transfer blocks
# from tooling/ethrex-fixtures. Two artifacts, both gitignored and both FETCHED
# rather than built:
#
#   the fixture   the rkyv ProgramInput the benchmarks prove (~1 MB)
#   the cache     the ethrex-replay JSON it was converted from (~2 MB), read only
#                 by `regen-real-block-fixture`. The converter's TESTS read a
#                 different, upstream-pinned cache — see below.
#
# Fetching a verified binary is the same contract as prepare-sysroot above, and it
# keeps the converter, the ~335-package ethrex host dependency tree and an
# ethrex-replay `rev` pin off the path of everyone who just wants to run a
# benchmark. It also decouples the block from what upstream happens to host:
# ethrex-replay publishes a cache for Hoodi and nothing else, so any mainnet block
# is unreachable by the convert-locally route (its cache takes ~4 minutes and ~700
# calls against an archive RPC to produce) and trivial by this one.
#
# The converter still exists and is still tested — see "Real-block converter"
# below. It is a regeneration tool for ethrex rev bumps, not a build step.
#
# ---- Repointing to a different block ----
# These SIX lines and nothing else. Every path below derives from them, the
# benchmark scripts and CI resolve the fixture through
# `make -s print-real-block-fixture`, and no workflow, script or env var anywhere
# names a block. Outside this file the repoint touches only REAL_BLOCK_FIXTURE in
# tooling/ethrex-tests, which points the usability screen at the block actually
# being proven. The converter's own pins do NOT move — see below.
# tooling/ethrex-block-converter/README.md carries the procedure and each candidate's
# measured cost.
ETHREX_REAL_BLOCK_NETWORK := mainnet
ETHREX_REAL_BLOCK := 25368371
# The asset name carries the ethrex rev because the bytes are a function of it: the
# archived ProgramInput layout moves with the pin, so one block has one fixture per rev.
# Uploading under a new name rather than replacing the old one keeps `main` — which still
# expects the pre-bump sha256 — fetching its own artifact while this branch is open.
ETHREX_REAL_BLOCK_FIXTURE_URL := https://github.com/yetanotherco/lambda_vm/releases/download/bench-fixtures-v1/ethrex_mainnet_25368371_797df554.bin
ETHREX_REAL_BLOCK_FIXTURE_SHA256 := 573004e62e3680a00d3cdbae19dc4897e2ec60d6ec0c1d05d9ef118cb8aef17f
# The block's source cache, hosted in the same release. Only `regen-real-block-fixture`
# reads it — the converter's TESTS use a different, upstream-pinned cache (below).
ETHREX_REAL_BLOCK_CACHE_URL := https://github.com/yetanotherco/lambda_vm/releases/download/bench-fixtures-v1/cache_mainnet_25368371.json
ETHREX_REAL_BLOCK_CACHE_SHA256 := 7aa88a5f7c5755b7575870f95e6c5c26186947f5e9e0d52199148c74e2a2736b

ETHREX_REAL_BLOCK_ID := $(ETHREX_REAL_BLOCK_NETWORK)_$(ETHREX_REAL_BLOCK)
ETHREX_REAL_BLOCK_FIXTURE := executor/tests/ethrex_$(ETHREX_REAL_BLOCK_ID).bin
ETHREX_REAL_BLOCK_CACHE := tooling/ethrex-block-converter/caches/cache_$(ETHREX_REAL_BLOCK_ID).json

# $(call ensure_verified,url,sha256,dest,label,url-var-name)
#
# Guard-then-fetch, the same shape as prepare-sysroot above: the digest of whatever
# is already on disk is checked on EVERY invocation, so this catches the three ways
# a wrong artifact gets there — a stale copy from before a re-upload under the same
# block number, a corrupted file, and a hand-placed one — not just an absent file.
# That is why these are phony targets rather than file rules: a file rule does not
# run when its target exists, which is exactly the case that needs checking.
# (It replaces the ethrex-replay rev stamp, which guarded the same class of
# staleness for the one input that used to be pinned by rev.)
#
# On a miss it downloads to a temp file and verifies BEFORE moving into place, so an
# interrupted or corrupted transfer cannot leave a file that later reads as valid and
# silently changes what every benchmark measures. The "neither sha256sum nor shasum"
# case is a hard error, as in prepare-sysroot — a skipped check would defeat the
# point of fetching a binary at all.
define ensure_verified
	@set -e; \
	dest="$(3)"; want="$(2)"; \
	if command -v sha256sum >/dev/null 2>&1; then shacmd="sha256sum"; \
	elif command -v shasum >/dev/null 2>&1; then shacmd="shasum -a 256"; \
	else echo "$(4): missing sha256sum or shasum for checksum verification" >&2; exit 1; fi; \
	sha_of() { $$shacmd "$$1" | awk '{print $$1}'; }; \
	if [ -f "$$dest" ] && [ "$$(sha_of "$$dest")" = "$$want" ]; then \
		exit 0; \
	fi; \
	if [ -f "$$dest" ]; then \
		echo "$(4) $$dest does not match $$want - refetching."; \
	fi; \
	if [ -z "$(1)" ]; then \
		echo "$(4): $(5) is unset." >&2; \
		echo "  The $(ETHREX_REAL_BLOCK_ID) $(4) is fetched, not built. Set $(5) in the" >&2; \
		echo "  Makefile to wherever the artifact is hosted; see" >&2; \
		echo "  tooling/ethrex-block-converter/README.md for how to produce and host one." >&2; \
		exit 1; \
	fi; \
	mkdir -p $(dir $(3)); \
	tmp="$$dest.tmp"; \
	cleanup() { rm -f "$$tmp"; }; \
	trap 'cleanup' EXIT; \
	trap 'cleanup; exit 130' INT; \
	trap 'cleanup; exit 143' TERM; \
	echo "Downloading $(4) $(ETHREX_REAL_BLOCK_ID)..."; \
	curl -fL --proto '=https' --retry 3 --retry-delay 2 --retry-all-errors "$(1)" -o "$$tmp"; \
	echo "Verifying $(4) checksum..."; \
	if [ "$$(sha_of "$$tmp")" != "$$want" ]; then \
		echo "$(4): checksum mismatch for $(1)" >&2; \
		exit 1; \
	fi; \
	mv "$$tmp" "$$dest"; \
	trap - EXIT
endef

ethrex-real-block-fixture:
	$(call ensure_verified,$(ETHREX_REAL_BLOCK_FIXTURE_URL),$(ETHREX_REAL_BLOCK_FIXTURE_SHA256),$(ETHREX_REAL_BLOCK_FIXTURE),fixture,ETHREX_REAL_BLOCK_FIXTURE_URL)

ethrex-real-block-cache:
	$(call ensure_verified,$(ETHREX_REAL_BLOCK_CACHE_URL),$(ETHREX_REAL_BLOCK_CACHE_SHA256),$(ETHREX_REAL_BLOCK_CACHE),cache,ETHREX_REAL_BLOCK_CACHE_URL)

# Single source of truth for the benchmark tooling. scripts/bench_verify.sh,
# scripts/bench_abba.sh, scripts/perf_diff.sh and
# .github/workflows/benchmark-pr.yml read the fixture path from here instead of
# hardcoding it, so repointing the block above moves every benchmark at once.
# `-s` on the caller's side keeps the output clean.
print-real-block-fixture:
	@echo $(ETHREX_REAL_BLOCK_FIXTURE)

# Lets CI ask "is the fixture hosted yet?" without parsing the Makefile. Prints
# nothing while the URL is unset, which is the condition callers branch on.
print-real-block-fixture-url:
	@echo $(ETHREX_REAL_BLOCK_FIXTURE_URL)

# ===== Real-block converter (regeneration tool, off the build path) =====
#
# Only needed when the guest's ethrex `rev` moves and the fixture has to be
# rebuilt, or when validating a candidate block. Nothing in the benchmark or test
# path builds this crate.
#
# Its TEST input is pinned to Hoodi 1265656, independently of whichever block the
# benchmarks currently prove, and stays there across a repoint. What these tests
# exercise is the CONVERSION — cache JSON in, correctly-laid-out rkyv out — which
# any real block demonstrates equally well. Hoodi's is the one cache ethrex-replay
# publishes, so pinning there costs us no hosting, cannot drift, and leaves the
# benchmark block free to change without touching this crate.
#
# Pinned by immutable `rev`, as the guest pins ethrex itself: a branch ref would let
# the converter's reproducibility digest drift under a fixed input.
ETHREX_REPLAY_REV := 2693e0182a8734117151d8ea2891eda5afc60383
ETHREX_CONVERTER_TEST_BLOCK := hoodi_1265656
ETHREX_CONVERTER_CACHE := tooling/ethrex-block-converter/caches/cache_$(ETHREX_CONVERTER_TEST_BLOCK).json
# The cache filename is keyed on the block only, and its download rule has no other
# prerequisite, so make would treat an already-present cache as up to date across an
# `ETHREX_REPLAY_REV` bump and silently keep reading the old input. Depending on a
# rev-stamped marker makes a re-pin discard the stale cache; without it the mismatch
# only surfaces downstream as a `conversion_is_reproducible` digest failure, which
# reads as "regenerate the fixture" and points at the wrong thing.
ETHREX_REPLAY_REV_STAMP := tooling/ethrex-block-converter/caches/.replay-rev-$(ETHREX_REPLAY_REV)

$(ETHREX_REPLAY_REV_STAMP):
	mkdir -p $(dir $@)
	rm -f $(ETHREX_CONVERTER_CACHE) $(dir $@).replay-rev-*
	touch $@

$(ETHREX_CONVERTER_CACHE): $(ETHREX_REPLAY_REV_STAMP)
	mkdir -p $(dir $@)
	curl -fsSL --retry 3 --retry-delay 2 --retry-all-errors -o $@.tmp \
		https://raw.githubusercontent.com/lambdaclass/ethrex-replay/$(ETHREX_REPLAY_REV)/caches/cache_$(ETHREX_CONVERTER_TEST_BLOCK).json
	mv $@.tmp $@

ethrex-real-block-converter-cache: $(ETHREX_CONVERTER_CACHE)

# Converter correctness: host-side parity through the guest's own Crypto impl, the
# network-rejection guard, and the reproducibility digest. Runs on changes to the
# converter (see .github/workflows/ethrex-block-converter.yml), not on every PR.
test-ethrex-real-block-converter: $(ETHREX_CONVERTER_CACHE)
	cd tooling/ethrex-block-converter && cargo test --locked --release

# Manual regeneration of the BENCHMARK fixture (not the converter's test block):
# fetches that block's own cache and re-converts it, overwriting the fixture in
# place so you can hash the result and upload it. That upload, plus SHA256/URL at
# the top, is how the fixture is actually replaced.
regen-real-block-fixture: ethrex-real-block-cache
	cd tooling/ethrex-block-converter && \
		cargo run --release -- ../../$(ETHREX_REAL_BLOCK_CACHE) ../../$(ETHREX_REAL_BLOCK_FIXTURE)

# ethrex host-reference tests live in the detached `tooling/ethrex-tests`
# workspace (ethrex pins rkyv's `unaligned` feature; isolated Cargo.lock).
# Needs the real-block fixture, so it needs the fixture URL to be set. This is a
# local convenience target: no workflow invokes it. The PR gate spells out the
# `-offline` variant below inline (pr_main.yaml), and ethrex-block-converter.yml's
# block-usability job fetches the fixture and runs
# `test_ethrex_real_block_native` on its own.
test-ethrex: compile-programs-rust ethrex-real-block-fixture
	cd tooling/ethrex-tests && cargo test --release -- --include-ignored --skip test_ethrex_real_block_vm

# Offline variant: no network, and what the PR gate runs. `--skip
# test_ethrex_real_block` is a substring match, so it drops both real-block tests —
# the `_vm` one and the `_native` one, which reads the fetched fixture and would
# otherwise fail on a clean checkout. The committed synthetic fixtures and
# `kzg_backend_linked` still run.
test-ethrex-offline: compile-programs-rust
	cd tooling/ethrex-tests && cargo test --locked --release -- --include-ignored --skip test_ethrex_real_block

test-flamegraph:
	cargo test -p executor --test flamegraph

test-profile-recursion: test-profile-recursion-single test-profile-recursion-multi

test-profile-recursion-single: compile-recursion-elfs
	cargo test --package lambda-vm-prover --lib test_recursion_profile_1query -- --ignored --nocapture

test-profile-recursion-multi: compile-recursion-elfs
	cargo test --package lambda-vm-prover --lib test_recursion_profile_multiquery -- --ignored --nocapture

# Pre-proved continuation input for test_recursion_profile_blowup4_block: proving
# a real ethrex block is real prover work, not the verifier-guest cost the test
# profiles, so it's built ONCE here rather than re-proven on every test run.
# Epoch=2^21 matches scripts/bench_recursion_scaling.sh's default.
RECURSION_PROFILE_BLOCK_INPUT := $(RECURSION_ARTIFACTS_DIR)/recursion-cont-blowup4-block4.bin

recursion-profile-block-input: $(RECURSION_PROFILE_BLOCK_INPUT)

$(RECURSION_PROFILE_BLOCK_INPUT): $(RUST_ARTIFACTS_DIR)/ethrex.elf executor/tests/ethrex_bench_4.bin | $(RECURSION_ARTIFACTS_DIR)
	rm -f /tmp/recursion_input.bin /tmp/recursion_input.bin.expected
	RECURSION_DUMP_PRESET=blowup4 RECURSION_DUMP_EPOCH_LOG2=21 \
		RECURSION_DUMP_INNER_ELF=$(CURDIR)/$(RUST_ARTIFACTS_DIR)/ethrex.elf \
		RECURSION_DUMP_INNER_INPUT=$(CURDIR)/executor/tests/ethrex_bench_4.bin \
		cargo test --release -p lambda-vm-prover --lib test_dump_recursion_input -- --ignored --nocapture
	mv /tmp/recursion_input.bin $@
	mv /tmp/recursion_input.bin.expected $@.expected

# Real-block profile (ethrex, blowup=4/4 transfers), via the `continuation` guest.
test-profile-recursion-block: compile-recursion-elfs $(RECURSION_PROFILE_BLOCK_INPUT)
	cargo test --package lambda-vm-prover --lib --release test_recursion_profile_blowup4_block -- --ignored --nocapture

# Regenerate the committed ethrex block fixtures (see tooling/ethrex-fixtures).
# Run after bumping the ethrex rev; README checksums are refreshed automatically.
regen-ethrex-fixtures:
	cd tooling/ethrex-fixtures && \
		cargo run --release -- 0  ../../executor/tests/ethrex_empty_block.bin && \
		cargo run --release -- 1  ../../executor/tests/ethrex_simple_tx.bin && \
		cargo run --release -- 10 ../../executor/tests/ethrex_10_transfers.bin && \
		cargo run --release -- 4  ../../executor/tests/ethrex_bench_4.bin distinct
	$(MAKE) update-ethrex-fixture-checksums

update-ethrex-fixture-checksums:
	python3 tooling/ethrex-fixtures/update_readme_checksums.py

check-ethrex-fixture-checksums:
	python3 tooling/ethrex-fixtures/update_readme_checksums.py --check

# The syscalls crate is excluded from the workspace (riscv-only bare-metal
# entrypoints/allocator that assemble only for the guest target — see the root
# Cargo.toml exclude), so the root `cargo test` never reaches its host
# differential tests (the keccak sponge vs sha3 reference). Run them explicitly
# in the crate dir; wired into `test` below and run as a dedicated step
# in CI's cli-test job (pr_main.yaml).
# Release too: the allocator's `init` guard degrades to an early return once
# `debug_assert!` is compiled out, which is the configuration guests are built in,
# and the test for that path is `#[cfg(not(debug_assertions))]`.
test-syscalls:
	cd syscalls && cargo test
	cd syscalls && cargo test --release

# ethrex-crypto is a detached workspace (excluded from the root members), so a
# root `cargo test` never runs it. Run it explicitly, like test-syscalls.
# Run BOTH profiles deliberately. k256 swaps its FieldElement implementation on
# `debug_assertions` (k256 0.13.4 arithmetic/field.rs): debug uses the
# magnitude-tracking `field_impl` wrapper, release uses the raw FieldElement5x52.
# The guest ELF is built with --release, so a release run is the only one that
# exercises the implementation that actually ships; the debug run is kept because
# its magnitude debug_asserts turn a contract violation into a loud panic instead
# of a silently wrong value.
# `--locked` because this is the only target that builds that workspace: without it
# cargo re-resolves and REWRITES the committed lock on a manifest/lock mismatch, so
# the job passes while the lock describes a different build than the one that ran.
# That is how the ethrex rev bump left this lock a rev behind the manifest.
test-ethrex-crypto:
	cd crypto/ethrex-crypto && cargo test --locked
	cd crypto/ethrex-crypto && cargo test --locked --release

test: compile-programs test-syscalls test-ethrex-crypto
	cargo test
	# The hash counters compile to nothing unless the feature is on, so their
	# own tests only execute here. See the `lint` target for why an instrument
	# nobody runs is worth a line in the build.
	cargo test -p crypto --features hash-metrics
	# The transcript counters answer "which sponge ran". Their own integration
	# binary, because the counters are process-global and a parallel neighbour's
	# reset lands inside another test's measurement window — moving them out of
	# the lib binary left four of five failing until they also took a lock.
	cargo test -p crypto --features hash-metrics --test transcript_counters
	# And the system test that reads them through a real prove: it is the one
	# that says the PROVER picked the configuration's sponge, which the
	# type-level test next to it cannot observe.
	cargo test -p lambda-vm-prover --features hash-metrics --test whir_transcript_configuration
	$(MAKE) test-rpx-host-kat
	$(MAKE) test-ntt-cm-host-kat
	$(MAKE) test-whir-host-kat
	$(MAKE) test-gkr-host-kat
	$(MAKE) test-gkr2-host-kat
	$(MAKE) test-eq-dot-host-kat
	$(MAKE) test-round-slot-host-kat

# === Quick test shortcuts ===

# Fast prover tests (skips ignored slow tests). Recursion smoke/PoC tests read
# prebuilt guest ELFs, so build them first.
test-fast: compile-recursion-elfs
	cargo test -p lambda-vm-prover -p stark -p executor -F stark/parallel,lambda-vm-prover/test-security

# Prover tests only
test-prover: compile-recursion-elfs
	cargo test -p lambda-vm-prover --features test-security

# Prover tests including slow ones. The recursion smoke tests read prebuilt
# guest ELFs from executor/program_artifacts/recursion/ — the fast ones on every
# run, the slow ones (still #[ignore]d) only under --include-ignored — so build
# them first. The proof exchanges need both binaries and run in test-cross-posture.
test-prover-all: compile-recursion-elfs
	cargo test -p lambda-vm-prover -- --include-ignored --skip rejects_test_posture

# Prover tests with debug-checks (shows bus balance report). Also unfiltered, so
# it runs the non-ignored recursion tests that read prebuilt guest ELFs.
test-prover-debug: compile-recursion-elfs
	cargo test -p lambda-vm-prover --features debug-checks -- --nocapture

# Per-target wall clock for the GPU prover targets below. A panic on a device-only
# cliff assert can leave the prover hung rather than aborting — the panicking thread
# unwinds while its siblings stay parked in CUDA driver waits, and the process never
# exits — which would hold the rented merge-queue box until the workflow timeout.
# 45 min is generous against their normal runtime; the SIGKILL follows 30s later, and
# timeout's 124 exit fails the target so gpu_test.sh reports the group as failed.
GPU_TEST_TIMEOUT := timeout -k 30 2700
GPU_FAULT_CARGO = $(if $(GPU_CUDA_FAULT_TARGET_DIR),env CARGO_TARGET_DIR="$(GPU_CUDA_FAULT_TARGET_DIR)") cargo

# math-cuda kernel tests (requires NVIDIA GPU + nvcc). Group 1 of gpu_test.sh,
# so a hang here also costs Groups 2-6: they run after it, sequentially.
test-math-cuda:
	$(GPU_TEST_TIMEOUT) cargo test -p math-cuda --release -- --test-threads=1

# Known-answer tests for the BLAKE3 device kernels, run on the HOST. No GPU, no
# nvcc, no cargo — a couple of seconds.
#
# This exists because `test-math-cuda` above, which is the authority on these
# kernels, runs only where a GPU does, and the per-PR CI runners have none (GPU
# jobs are merge_group-only). Without this the kernels have no per-PR gate: an
# edit to blake3.cu that broke the hash would reach the merge queue before
# anything caught it. `crypto/math-cuda/tests/host_kat/` compiles the real kernel
# source as host C++ through a shim and runs the official BLAKE3 vectors, the
# canonical 6-round table, the official multi-block vectors against the
# `Blake3Chain` construction, and every leaf kernel's byte stream through it.
#
# BOTH ROUND COUNTS are built and run. The 6-round arm is the one the campaign
# ships and the one no other CI job compiles (risk R10), and the round count is a
# compile-time knob, so a single-arm run would leave the shipping configuration
# ungated. The two arms differ only in `-DBLAKE3_ROUNDS`, exactly as build.rs
# drives the cubin from the `blake3-6round` feature.
#
# It checks arithmetic ONLY. Whether nvcc accepts the file, and everything about
# execution rather than arithmetic — grid indexing, the Merkle tail's barriers,
# device alignment, register pressure — stays with `test-math-cuda`. Necessary,
# never sufficient.
HOST_KAT_DIR := crypto/math-cuda/tests/host_kat
HOST_KAT_CXXFLAGS := -std=c++17 -O2 -Wall -Wno-unknown-pragmas \
    -I$(HOST_KAT_DIR) -Icrypto/math-cuda/kernels
test-blake3-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) \
	    -o target/host_kat/blake3_host_kat $(HOST_KAT_DIR)/blake3_host_kat.cpp
	./target/host_kat/blake3_host_kat
	@echo
	@echo "=== rebuilding for the 6-round arm (BLAKE3_ROUNDS=6) ==="
	$(CXX) $(HOST_KAT_CXXFLAGS) -DBLAKE3_ROUNDS=6 \
	    -o target/host_kat/blake3_host_kat_6r $(HOST_KAT_DIR)/blake3_host_kat.cpp
	./target/host_kat/blake3_host_kat_6r

# Known-answer tests for the RPX256 device kernel source, run on the HOST through
# the Track G shim (no GPU, no nvcc): the permutation, the rate-8 overwrite-duplex
# leaf and the parent compress against vectors printed from the Rust oracle
# (`prover/tests/rpx_host_kat_vectors.rs`), plus miden-crypto's 19 RPO vectors
# through the shared FB round.
#
# ★ It also covers the two WHIR COSET kernels, which exist nowhere else and
# which GPU CI would not see until merge_group. That is why this target is a
# per-PR gate and not a GPU one.
#
# The second binary replays the kernels whose lanes cooperate (the half-warp
# permutation and Merkle kernels, the work-queue grind) with every lane a real
# thread (`cuda_host_simt_shim.h`), against the shipped kernels.
test-rpx-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) \
	    -o target/host_kat/rpx_host_kat $(HOST_KAT_DIR)/rpx_host_kat.cpp
	./target/host_kat/rpx_host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) -pthread \
	    -o target/host_kat/rpx_simt_host_kat $(HOST_KAT_DIR)/rpx_simt_host_kat.cpp
	./target/host_kat/rpx_simt_host_kat

# Known-answer tests for the Poseidon1 width-16 MEASUREMENT kernels
# (`p1w16.cu`, D-HASH stage 1), run on the HOST through the same shim: the
# permutation, the rate-12 coset leaves (base and ext3), the 4-ary node and the
# grind, at both multiply variants, against the vectors the host reference and
# Plonky3 agree on. Nothing on a proving path uses these kernels.
test-p1w16-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) \
	    -o target/host_kat/p1w16_host_kat $(HOST_KAT_DIR)/p1w16_host_kat.cpp
	./target/host_kat/p1w16_host_kat

# Known-answer tests for the column-major LDE engine's passes (`ntt_cm.cu`), run
# on the HOST through the same shim: every pass shape against the
# textbook radix-2 levels, whole transforms against the naive DFT, and the LDE
# the driver runs (DIF iNTT, bit-reversed weights, DIT with the fused coset
# spread) against direct interpolation and evaluation on the coset. Arithmetic
# and index math only; execution stays with `tests/ntt_cm_parity.rs`.
test-ntt-cm-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) \
	    -o target/host_kat/ntt_cm_host_kat $(HOST_KAT_DIR)/ntt_cm_host_kat.cpp
	./target/host_kat/ntt_cm_host_kat

# Known-answer tests for the WHIR round kernels (`whir_fold.cu`), run on the HOST
# through the same shim: the fused fold against the level-by-level kernels it
# replaces (raw-identical, base and extension, k = 1..6), and the lean first
# rounds — factors in share form — against the materialised opening (six
# rounds and the bound tables). Arithmetic only; execution stays with
# `test-math-cuda`.
test-whir-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) \
	    -o target/host_kat/whir_host_kat $(HOST_KAT_DIR)/whir_host_kat.cpp
	./target/host_kat/whir_host_kat

# Known-answer tests for the GKR layer rounds over an input layer kept without
# its padding (`sumcheck.cu`, `LAMBDA_VM_ARGUE_INPUT_REAL`), run on the HOST
# through the SIMT shim, every thread of a block a real thread so the block
# reductions run as written: the kept layer's rounds and finish against today's
# kernels over the whole layer (raw-identical), today's kernels against a copy
# of their source from before the change, and both against a written-out
# reference. Arithmetic and indexing only; execution stays with
# `test-math-cuda`.
test-gkr-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) -pthread \
	    -o target/host_kat/gkr_host_kat $(HOST_KAT_DIR)/gkr_host_kat.cpp
	./target/host_kat/gkr_host_kat

# Known-answer tests for the GKR rounds over two tree layers (`sumcheck.cu`'s
# `gkr2_round*`, `gkr2_round_h0*`, `gkr2_finish*`), on the host through the
# SIMT shim: every round and the finish against a written-out reference that
# composes the two folds, the kept input layer's kernels raw-identical to the
# whole layer's, the slot's sums, and two negative controls. Arithmetic,
# indexing and the lane pairs' shuffles only; execution stays with the card.
test-gkr2-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) -pthread \
	    -o target/host_kat/gkr2_host_kat $(HOST_KAT_DIR)/gkr2_host_kat.cpp
	./target/host_kat/gkr2_host_kat

# Known-answer tests for the commit-time out-of-domain answers' column values
# (`sumcheck.cu`'s `eq_dot_base_ext3_many` and the `sum_partials_ext3` over its
# partials), run on the HOST through the SIMT shim, against a written-out
# reference: every column's value at the point, over shapes with blocks fewer
# than, as many as and more than a column's hi rows. Arithmetic and indexing
# only; execution stays with `multilinear/tests/whir_commit_ood_device.rs`.
test-eq-dot-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) -pthread \
	    -o target/host_kat/eq_dot_host_kat $(HOST_KAT_DIR)/eq_dot_host_kat.cpp
	./target/host_kat/eq_dot_host_kat

# Known-answer tests for the round kernels whose sums leave through a slot in
# pinned host memory (`sumcheck.cu`'s `slot_sums` and `_slot` kernels,
# `LAMBDA_VM_ARGUE_ROUND_SLOT`), on the HOST through the SIMT shim: the last
# block's sums against today's second launch (`sum_partials_ext3`), raw, with
# the ticket's reset and the order of the sums, the fence and `seq` checked.
# Arithmetic and indexing only; the card's memory model stays with
# `test-math-cuda`.
test-round-slot-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) -pthread \
	    -o target/host_kat/round_slot_host_kat $(HOST_KAT_DIR)/round_slot_host_kat.cpp
	./target/host_kat/round_slot_host_kat

# Known-answer tests for the table fills from records (`fill.cu`), run on the
# HOST through the same shim: MEMW_R, CPU (every op class, the decode search
# across runs, a missing pc, the padding rows) and KECCAK_RND (a table cut at
# both ends, every round, zero rows) against the prover's host fill
# (`fill_kat_vectors.h`, written and pinned by the prover's
# `tables::card_fill_inputs`). Arithmetic and indexing only; execution stays
# with the card test (`tables::card_fill_tests`).
test-fill-host-kat:
	@mkdir -p target/host_kat
	$(CXX) $(HOST_KAT_CXXFLAGS) \
	    -o target/host_kat/fill_host_kat $(HOST_KAT_DIR)/fill_host_kat.cpp
	./target/host_kat/fill_host_kat

# SECOND-SOURCE validation of the 6-round vectors the KAT above trusts.
#
# `test-blake3-host-kat` checks the KERNEL against the committed tables. This
# checks the TABLES, against upstream BLAKE3's own portable C with its round loop
# parameterised (`tooling/blake3-second-source/reference-impl/`, a 2 KB reviewable diff in
# PARAMETERISATION.diff). That reference is a different language and author and —
# the part that matters — a different message-schedule CONSTRUCTION: it indexes a
# precomputed MSG_SCHEDULE table where our Rust and CUDA compose one permutation
# between rounds. A bug in the iterative composition is exactly what a single
# source cannot catch, and check [C] compares the two constructions directly.
#
# It exists because 6-round BLAKE3 is computed by nothing else in the world
# (assumption A6R), so the 6-round column of every table here rests on oracle
# agreement rather than on a published vector.
#
# ⚠ Checks [D] and [E] were SILENTLY DEAD from P-a Stage 1 — which moved
# CANONICAL_VECTORS out of `prover/src/lfm/blake3.rs` into `crypto` — until
# 2026-08-15, because nothing ever ran this: it had no target. That is why it has
# one now. A ~1 second C compile plus a few seconds of Python; no cargo, no GPU.
test-blake3-second-source:
	tooling/blake3-second-source/reference-impl/build.sh
	python3 tooling/blake3-second-source/reference-impl/check.py

# z3/SMT gate for the BLAKE3 chained-absorb mode's row-local constraints: the
# compression equivalence under the absorb framing, the flags schedule, the mode
# gating, the countdown/END logic, and the byte-width assumptions.
#
# Read `formal_verification/blake3_absorb/README.md` before extending it. The 6
# rounds are verified ONE AT A TIME because the composed query does not close —
# commit 89aeeb8c measured 145 minutes of `unknown` — and the negative controls
# are what make a green board mean anything.
#
# z3's Python bindings are the only dependency. No cargo, no GPU, ~25 seconds.
test-blake3-absorb-fv:
	python3 formal_verification/blake3_absorb/test_ref.py
	python3 formal_verification/blake3_absorb/z3_absorb_verify.py

# End-to-end cuda dispatch coverage (requires NVIDIA GPU + nvcc).
# Asserts the R1-R4 GPU dispatch counters fired on a real prove.
# --test-threads=1: these tests reset and assert on process-global GPU call
# counters, so they must run serially or one test's reset races another's read.
test-cuda-integration:
	$(GPU_TEST_TIMEOUT) cargo test -p lambda-vm-prover --release --features cuda \
	    --test cuda_path_integration -- --ignored --nocapture --test-threads=1

# num_parts==1 (DECODE) device DEEP/FRI coverage (requires NVIDIA GPU + nvcc).
# No fixture crosses the default LDE threshold (1<<14) for a num_parts==1 table,
# so lower it here until DECODE engages the d=1 device path end to end.
#
# Threshold and fixture are one choice, because there are exactly two d=1 tables
# (a d=1 table is one with a single bus interaction): DECODE, whose rows come from
# the guest's instruction count, and KECCAK_RC, fixed at NUM_ROWS=32 => LDE 64.
# DECODE's ROM is derived from the ELF, NOT from cycles, so the whole
# fib_iterative_* family is 13 executable words (the variants differ only in the
# `li a0, <count>` immediate) => 16 rows => LDE 32. That sits BELOW KECCAK_RC's 64,
# so with a fib fixture no threshold isolates DECODE: <=32 engages both and
# 33..=64 engages only KECCAK_RC.
#
# all_instructions_64 is 66 executable words => 128 rows => DECODE LDE 256. At 128,
# DECODE engages with 2x margin and KECCAK_RC (64) declines, so a nonzero
# gpu_comp_h_slabs_calls() uniquely attributes to DECODE. 128 is also ABOVE the
# PR's original 64, so it sends strictly fewer tables onto the GPU-committed path
# and narrows -- rather than widens -- the R4 gather_proofs_dev abort site that
# crypto/stark/src/gpu_lde.rs warns about for lowered thresholds.
#
# Its own binary + a process-wide env because gpu_lde_threshold() caches the value
# on first read (OnceLock), so it must be set before any prove in the process.
test-cuda-d1:
	LAMBDA_VM_GPU_LDE_THRESHOLD=128 $(GPU_TEST_TIMEOUT) cargo test -p lambda-vm-prover \
	    --release --features cuda \
	    --test cuda_d1_path -- --ignored --nocapture --test-threads=1

# GPU error-path coverage (requires NVIDIA GPU + nvcc).
# Forces cuda dispatch errors and asserts the CPU fallback still produces a verifying proof.
test-cuda-fallback:
	$(GPU_TEST_TIMEOUT) $(GPU_FAULT_CARGO) test -p lambda-vm-prover --release --features test-cuda-faults \
	    --test cuda_fallback_tests -- --ignored --nocapture --test-threads=1
	$(GPU_TEST_TIMEOUT) cargo test -p lambda-vm-prover --release --features lambda-vm-prover/cuda \
	    --test gpu_force_downgrade -- --ignored --nocapture --test-threads=1

# The GPU counterpart of CPU CI's prover suite (requires NVIDIA GPU, nvcc and nextest).
# The cuda profile schedules fresh processes so dispatch counters and cached settings are
# private to each test. It bounds the number of tests sharing the card.
# compile-recursion-elfs: this unfiltered run executes the non-ignored recursion
# smoke tests, which read prebuilt guest ELFs; scripts/gpu_test.sh otherwise never builds them.
test-prover-cuda: compile-recursion-elfs
	$(GPU_TEST_TIMEOUT) python3 scripts/test_prover_cuda.py --release \
	    -p lambda-vm-prover -p stark -p crypto -p ecsm \
	    --features lambda-vm-prover/cuda,lambda-vm-prover/test-security

# These exact tests pin production parameters or smoke-test proof paths at
# production settings. Build the unit binary without test-security.
test-prover-comprehensive-cuda: compile-recursion-elfs
	$(GPU_TEST_TIMEOUT) cargo test --release -p lambda-vm-prover --features cuda --lib -- \
	    --exact --include-ignored --test-threads=1 --nocapture $$(cat .config/production-posture-tests.txt)

# Each identity gets its own process for the prover's format knobs and device
# fault state. Forced split runs both backends on a single card.
test-prover-identities-cuda: compile-programs-asm
	@unset LAMBDA_VM_WORD_CHUNKS LAMBDA_VM_BLOCK_WALKERS LAMBDA_VM_WALK_CUTS; \
	unset LAMBDA_VM_WHIR_LEAN_ROUNDS LAMBDA_VM_GKR_TREE_SKIP_MIDDLE \
	    LAMBDA_VM_ENCODE_MOBIUS_IN_NTT LAMBDA_VM_NTT_LAST_PASS_HASHES \
	    LAMBDA_VM_LEVELS_FREE_BESIDE LAMBDA_VM_LEVELS_PREPARE_PARALLEL \
	    LAMBDA_VM_LEVELS_NARROW_STORE LAMBDA_VM_LOCAL_LANE_RETRY \
	    LAMBDA_VM_ZC_GRID_SPLIT LAMBDA_VM_ARGUE_SCOPED_RULES; \
	export LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1; \
	output=$$(mktemp) || exit 1; trap 'rm -f "$$output"' EXIT; \
	failed=0; \
	while read -r features test settings; do \
	    if ! ( \
	        if [ "$$features" = test-cuda-faults ] && [ -n "$$GPU_CUDA_FAULT_TARGET_DIR" ]; then \
	            export CARGO_TARGET_DIR="$$GPU_CUDA_FAULT_TARGET_DIR"; \
	        fi; \
	        env $$settings $(GPU_TEST_TIMEOUT) cargo test --release -p lambda-vm-prover --lib \
	            --features "test-security,$$features" -- --ignored --exact --test-threads=1 "$$test"; \
	    ) > "$$output" 2>&1 || ! grep -Fq 'test result: ok. 1 passed;' "$$output"; then \
	        echo "CUDA identity failed or missing: $$test" >&2; failed=1; \
	    fi; \
	    cat "$$output"; \
	done < .config/cuda-identity-tests.txt; \
	exit "$$failed"

# Cluster range ownership on one card: the stage-5A script (one process,
# in-process and TCP workers, refusals, faults, a killed worker's fallback)
# plus the range-levels, ECREC-in-two-ranges and repeated-process TCP tests.
# Each list's run must report exactly its own count of passed tests.
CLUSTER_TCP_TESTS := two_leaf_tcp_matches_one_process_reference \
	four_leaf_tcp_matches_one_process_reference tcp_weakened_worker_returns_no_file \
	a_failed_range_worker_falls_back_to_a_checked_reference \
	the_range_reference_checks_its_file_before_returning_it \
	ecrec_in_two_ranges_tcp_matches_one_process_reference \
	early_artifacts_are_refused_when_early_join_is_off \
	a_worker_leaf_above_the_shape_cap_never_reaches_the_join \
	four_leaf_tcp_file_is_the_same_whatever_order_receipts_arrive_in \
	every_worker_sends_its_receipts_with_assign_held_back \
	assign_is_the_same_before_and_after_the_workers_counts \
	a_range_with_no_window_takes_no_leaf_and_the_last_range_labels_its_groups_by_its_leaf \
	four_leaves_with_one_empty_middle_range_label_by_their_leaves \
	four_leaves_with_two_empty_middle_ranges_label_by_their_leaves \
	a_halt_in_the_first_window_leaves_the_coordinator_the_only_leaf \
	a_worker_with_finish_groups_and_no_streamed_group_labels_them_by_its_leaf \
	a_worker_committing_under_another_label_falls_back_to_a_checked_reference \
	a_sealed_plan_whose_derived_roots_disagree_with_its_groups_is_refused
# The four opt-in overhead cuts, all on: the two-leaf byte identity, a real
# refusal through the early join, and the early leaf-artifacts frame's faults
# (each refused, then the checked fallback equals the one-process reference).
CLUSTER_CUT_KNOBS := LAMBDA_VM_CLUSTER_PREPARED_ROOTS_BESIDE=1 LAMBDA_VM_CLUSTER_LEAF_AT_BIND=1 \
	LAMBDA_VM_CLUSTER_EARLY_JOIN=1 LAMBDA_VM_CLUSTER_COMPACT_COUNTS=1
CLUSTER_CUT_TESTS := two_leaf_tcp_matches_one_process_reference tcp_weakened_worker_returns_no_file \
	four_leaf_tcp_matches_one_process_reference \
	early_join_refuses_duplicate_artifacts early_join_refuses_a_proof_before_its_artifacts \
	early_join_refuses_artifacts_for_another_plan \
	a_worker_that_sends_artifacts_and_no_proof_falls_back_to_a_checked_reference \
	a_worker_that_exits_after_its_artifacts_falls_back_to_a_checked_reference \
	early_artifacts_of_another_program_never_ship \
	a_panicking_early_join_build_falls_back_to_a_checked_reference \
	a_failing_early_join_build_falls_back_to_a_checked_reference \
	a_panicking_join_build_beside_a_dead_worker_is_an_error_not_a_crash \
	early_artifacts_above_the_shape_cap_never_reach_the_join
# Two ECREC tables from two ranges: the honest base, and a dropped, a
# duplicated and a re-keyed call row refused by the bus balance (split and
# word memory formats).
CLUSTER_ECREC_TESTS := two_ecrec_tables_from_two_ranges_verify \
	an_ecrec_call_with_its_row_dropped_is_refused an_ecrec_row_in_both_tables_is_refused \
	a_wrong_key_in_the_second_ecrec_table_is_refused an_ecrec_w_row_in_both_tables_is_refused \
	a_wrong_recovered_key_in_the_second_ecrec_table_is_refused
CLUSTER_REPEAT_WORKER_TESTS := refused_first_attempt_stops_worker \
	repeated_worker_discards_an_earlier_attempt_frame
CLUSTER_REPEAT_RUNNER_TESTS := replica_runs_match_local_reference range_runs_match_local_reference \
	a_refused_range_file_is_replaced_with_a_checked_local_proof \
	a_refused_replica_file_is_replaced_with_a_checked_local_proof \
	a_refused_replacement_ends_in_an_error_with_the_refused_file_in_place
# The runner's two attempts in one coordinator and one worker process with
# the four cuts on: the host lane reused across attempts, and
# publish-then-check, with a forced refusal replaced by a checked local proof.
CLUSTER_CUT_RUNNER_TESTS := range_runs_match_local_reference \
	a_refused_range_file_is_replaced_with_a_checked_local_proof
# The leaves in pieces (the worker's and the coordinator's own), the leaf
# checks beside the join's prove, on the cuts' knobs: the identities and the
# piece/proof refusals; the two late-proof cases again with the checks after
# the join's prove.
CLUSTER_PIECES_KNOBS := $(CLUSTER_CUT_KNOBS) LAMBDA_VM_CLUSTER_LEAF_PIECES=1 \
	LAMBDA_VM_CLUSTER_OWN_LEAF_PIECES=1
CLUSTER_PIECES_TESTS := two_leaf_tcp_matches_one_process_reference \
	four_leaf_tcp_matches_one_process_reference \
	a_leaf_piece_that_disagrees_with_its_proof_falls_back \
	a_leaf_proof_that_disagrees_with_its_pieces_falls_back \
	a_leaf_proof_read_after_the_join_fill_is_checked_before_any_point \
	a_leaf_piece_altered_with_its_proof_read_late_is_refused_by_the_fill
CLUSTER_PIECES_LATE_TESTS := a_leaf_proof_read_after_the_join_fill_is_checked_before_any_point \
	a_leaf_piece_altered_with_its_proof_read_late_is_refused_by_the_fill
# A worker's counts sent at its finish, on the cuts' knobs: the identities,
# and a count that moves after they went out refused by name.
CLUSTER_COUNTS_AT_FINISH_TESTS := counts_at_finish_tcp_matches_one_process_reference_and_refuses_a_late_count \
	two_leaf_tcp_matches_one_process_reference \
	four_leaf_tcp_matches_one_process_reference
# A small block proved by the coordinator alone (the tests turn the word on
# themselves), a larger one and a fixed cut list split as before, a refused
# count pass splits at once; two runner runs proved alone.
CLUSTER_ALONE_TESTS := alone_proves_a_small_block_alone_and_the_worker_stands_down \
	alone_splits_a_block_over_its_threshold_at_the_rules_cut \
	alone_never_stands_down_a_fixed_cut_list
# The newer opt-in words (the worker's leaf chain at Assign, the prepared
# roots from Bind, the leaf proof first, publication first, the join's proofs
# after the fill): each alone on two leaves, then all of them with the cut and
# pieces knobs and the counts at the finish on two and four leaves; the chain's
# and the roots' own tests, and a worker error beside a chain waiting for
# Bind's roots.
CLUSTER_NEWER_WORDS := LAMBDA_VM_CLUSTER_CHAIN_AT_ASSIGN=1 LAMBDA_VM_CLUSTER_ROOTS_FROM_BIND=1 \
	LAMBDA_VM_CLUSTER_LEAF_PROOF_FIRST=1 LAMBDA_VM_CLUSTER_PUBLISH_FIRST=1 \
	LAMBDA_VM_CLUSTER_JOIN_PROOFS_AFTER_FILL=1
CLUSTER_NEWER_UNION_TESTS := two_leaf_tcp_matches_one_process_reference \
	four_leaf_tcp_matches_one_process_reference
# The automatic cut (`windows auto`) and the staged one (`windows staged`).
CLUSTER_AUTO_TESTS := auto_cut_tcp_matches_one_process_reference_at_the_rules_cut \
	auto_cut_a_worker_that_states_another_cut_falls_back \
	auto_cut_worker_owns_window_0_before_the_pass_has_a_bound \
	staged_cut_tcp_matches_one_process_reference_and_refuses_another_stack
# The empty-range and no-streamed-group identities with the counts at the finish.
CLUSTER_COUNTS_EMPTY_TESTS := four_leaves_with_one_empty_middle_range_label_by_their_leaves \
	four_leaves_with_two_empty_middle_ranges_label_by_their_leaves \
	a_worker_with_finish_groups_and_no_streamed_group_labels_them_by_its_leaf \
	a_range_with_no_window_takes_no_leaf_and_the_last_range_labels_its_groups_by_its_leaf
# The word memory format's call tables (SHA-256, 256-bit and field calls) on
# both sides of the cut and on either side alone, with the counts at the finish
# off and on; a SHA-256 count that disagrees with its range's call tables.
CLUSTER_CALL_TESTS := calls_on_both_sides_of_the_cut_match_the_reference \
	calls_in_the_workers_range_alone_match_the_reference \
	calls_in_the_coordinators_range_alone_match_the_reference
# The unchecked cluster file's two examples: the checked promotion compiles,
# a conversion does not. CI's nextest shards run no doctests, so this tier does.
CLUSTER_DOC_TESTS := lfm::cluster_levels::UncheckedClusterFile
test-cluster-cuda: compile-programs-asm
	@set -eu; \
	unset LAMBDA_VM_CLUSTER LAMBDA_VM_CLUSTER_WINDOWS LAMBDA_VM_CLUSTER_EARLY_BIND \
	    LAMBDA_VM_CLUSTER_PREPARED_ROOTS_BESIDE LAMBDA_VM_CLUSTER_LEAF_AT_BIND \
	    LAMBDA_VM_CLUSTER_EARLY_JOIN LAMBDA_VM_CLUSTER_COMPACT_COUNTS; \
	export LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1; \
	output=$$(mktemp) || exit 1; trap 'rm -f "$$output"' EXIT; \
	cargo test --release -p lambda-vm-prover --lib --bin cluster --features cuda,test-security --no-run \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	binary=$$(sed -n 's|.*Executable unittests src/lib.rs (\(.*\))$$|\1|p' "$$output"); \
	runner=$$(sed -n 's|.*Executable unittests src/bin/cluster.rs (\(.*\))$$|\1|p' "$$output"); \
	test -x "$$binary" && test -x "$$runner" || { cat "$$output"; exit 1; }; \
	cargo test --release -p lambda-vm-prover --doc --features cuda,test-security $(CLUSTER_DOC_TESTS) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	test "$$(grep -c '^test .* - $(CLUSTER_DOC_TESTS) (line [0-9]*) .*\.\.\. ok$$' "$$output")" = 2; \
	grep -q '^test .* - $(CLUSTER_DOC_TESTS) (line [0-9]*) - compile fail \.\.\. ok$$' "$$output"; \
	$(GPU_TEST_TIMEOUT) prover/tests/cluster_stage5a_ranges.sh "$$binary"; \
	$(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_TCP_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_TCP_TESTS)) passed;' "$$output"; \
	env $(CLUSTER_CUT_KNOBS) $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_CUT_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_CUT_TESTS)) passed;' "$$output"; \
	env $(CLUSTER_PIECES_KNOBS) LAMBDA_VM_CLUSTER_LEAF_CHECKS_BESIDE_JOIN=1 $(GPU_TEST_TIMEOUT) \
	    "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_PIECES_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_PIECES_TESTS)) passed;' "$$output"; \
	env $(CLUSTER_PIECES_KNOBS) $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_PIECES_LATE_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_PIECES_LATE_TESTS)) passed;' "$$output"; \
	env $(CLUSTER_CUT_KNOBS) LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH=1 $(GPU_TEST_TIMEOUT) \
	    "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_COUNTS_AT_FINISH_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_COUNTS_AT_FINISH_TESTS)) passed;' "$$output"; \
	$(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_ALONE_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_ALONE_TESTS)) passed;' "$$output"; \
	env LV_CUT_PASS_REFUSES=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    lfm::cluster_levels::tests::tcp::alone_with_a_refused_pass_splits_at_once \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. 1 passed;' "$$output"; \
	env LAMBDA_VM_CLUSTER_ALONE=1 $(GPU_TEST_TIMEOUT) "$$runner" --ignored --exact --test-threads=1 \
	    tests::tcp::alone_runs_match_the_one_range_reference \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. 1 passed;' "$$output"; \
	$(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::,$(CLUSTER_ECREC_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_ECREC_TESTS)) passed;' "$$output"; \
	export LAMBDA_VM_CARDS=0; \
	$(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix block_whir::cluster::tcp::repeat_tests::,$(CLUSTER_REPEAT_WORKER_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_REPEAT_WORKER_TESTS)) passed;' "$$output"; \
	$(GPU_TEST_TIMEOUT) "$$runner" --ignored --exact --test-threads=1 \
	    $(addprefix tests::tcp::,$(CLUSTER_REPEAT_RUNNER_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_REPEAT_RUNNER_TESTS)) passed;' "$$output"; \
	env $(CLUSTER_CUT_KNOBS) $(GPU_TEST_TIMEOUT) "$$runner" --ignored --exact --test-threads=1 \
	    $(addprefix tests::tcp::,$(CLUSTER_CUT_RUNNER_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_CUT_RUNNER_TESTS)) passed;' "$$output"; \
	for word in $(CLUSTER_NEWER_WORDS); do \
	    env "$$word" $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	        lfm::cluster_levels::tests::tcp::two_leaf_tcp_matches_one_process_reference \
	        > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	    cat "$$output"; \
	    grep -Fq 'test result: ok. 1 passed;' "$$output"; \
	done; \
	env $(CLUSTER_PIECES_KNOBS) $(CLUSTER_NEWER_WORDS) LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_NEWER_UNION_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_NEWER_UNION_TESTS)) passed;' "$$output"; \
	env LAMBDA_VM_CLUSTER_CHAIN_AT_ASSIGN=1 LAMBDA_VM_CLUSTER_ASSIGN_AT_RANGE_READY=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    lfm::cluster_levels::tests::tcp::chain_at_assign_reads_assign_beside_the_final_commits \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. 1 passed;' "$$output"; \
	env LAMBDA_VM_CLUSTER_ROOTS_FROM_BIND=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    lfm::cluster_levels::tests::tcp::roots_from_bind_tcp_matches_one_process_reference_and_refuses_a_wrong_root \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. 1 passed;' "$$output"; \
	env LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH=1 LAMBDA_VM_CLUSTER_CHAIN_AT_ASSIGN=1 LAMBDA_VM_CLUSTER_ROOTS_FROM_BIND=1 LAMBDA_VM_CLUSTER_ASSIGN_AT_RANGE_READY=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    lfm::cluster_levels::tests::tcp::a_late_count_beside_a_chain_waiting_for_binds_roots_fails_at_once \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. 1 passed;' "$$output"; \
	$(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_AUTO_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_AUTO_TESTS)) passed;' "$$output"; \
	env LV_CUT_PASS_REFUSES=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    lfm::cluster_levels::tests::tcp::auto_cut_falls_back_to_the_even_cut_when_the_pass_refuses \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. 1 passed;' "$$output"; \
	env $(CLUSTER_CUT_KNOBS) LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_COUNTS_EMPTY_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_COUNTS_EMPTY_TESTS)) passed;' "$$output"; \
	$(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_CALL_TESTS)) lfm::cluster_levels::tests::tcp::a_sha256_count_without_its_call_tables_or_the_reverse_is_refused \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_CALL_TESTS) refusal) passed;' "$$output"; \
	env LAMBDA_VM_CLUSTER_COUNTS_AT_FINISH=1 $(GPU_TEST_TIMEOUT) "$$binary" --ignored --exact --test-threads=1 \
	    $(addprefix lfm::cluster_levels::tests::tcp::,$(CLUSTER_CALL_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_CALL_TESTS)) passed;' "$$output"; \
	env LAMBDA_VM_CLUSTER_EARLY_JOIN=1 LAMBDA_VM_CLUSTER_LEAF_PIECES=1 LAMBDA_VM_CLUSTER_JOIN_PROOFS_AFTER_FILL=1 \
	    $(GPU_TEST_TIMEOUT) "$$runner" --ignored --exact --test-threads=1 \
	    tests::tcp::an_altered_deferred_leaf_never_publishes \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. 1 passed;' "$$output"

# The cluster runner's stage-order tests run on a host build only (a cuda build
# compiles them out): the five stage orders, words off and on. The log is kept
# in target/ for a failed run.
CLUSTER_STAGE_ORDER_TESTS := both_range_roles_log_their_stages_in_order \
	both_range_roles_log_their_stages_in_order_with_every_cut \
	both_range_roles_log_their_stages_in_order_with_the_tail_words \
	both_range_roles_log_their_stages_in_order_with_the_counts_after_assign \
	both_range_roles_log_their_stages_with_early_proof_and_publication
test-cluster-host: compile-programs-asm
	@set -eu; \
	export LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1; \
	mkdir -p target; output=target/test-cluster-host.log; \
	cargo test --release -p lambda-vm-prover --bin cluster --features test-security --no-run \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	runner=$$(sed -n 's|.*Executable unittests src/bin/cluster.rs (\(.*\))$$|\1|p' "$$output"); \
	test -x "$$runner" || { cat "$$output"; exit 1; }; \
	"$$runner" --ignored --exact --test-threads=1 $(addprefix tests::tcp::,$(CLUSTER_STAGE_ORDER_TESTS)) \
	    > "$$output" 2>&1 || { cat "$$output"; exit 1; }; \
	cat "$$output"; \
	grep -Fq 'test result: ok. $(words $(CLUSTER_STAGE_ORDER_TESTS)) passed;' "$$output"

# Hand honest serialized proofs from the TEST binary to the production binary.
test-cross-posture-cuda: CROSS_POSTURE_ARGS := --features cuda
test-cross-posture-cuda: CROSS_POSTURE_RUN := $(GPU_TEST_TIMEOUT)
test-cross-posture-cuda: test-cross-posture
test-cross-posture: $(ASM_ARTIFACTS_DIR)/basic_program.elf
	@set -eu; \
	dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	export LAMBDA_VM_TEST_POSTURE_PROOFS="$$dir"; \
	$(CROSS_POSTURE_RUN) cargo test --release -p lambda-vm-prover --lib $(CROSS_POSTURE_ARGS) --features test-security \
	    rejects_test_posture -- --ignored --test-threads=1; \
	$(CROSS_POSTURE_RUN) cargo test --release -p lambda-vm-prover --lib $(CROSS_POSTURE_ARGS) \
	    rejects_test_posture -- --ignored --test-threads=1

# math-cuda quick microbench (median of 10 runs)
bench-math-cuda:
	cargo test -p math-cuda --release --test bench_quick -- --ignored --nocapture

# Single-prove wall-time bench (warm-up + profiled run of fib_iterative_1M).
bench-prover:
	cargo test -p lambda-vm-prover --release --test bench_single -- --ignored --nocapture

# Single-prove wall-time bench with the GPU LDE path enabled.
# Needs an NVIDIA GPU + CUDA toolkit/driver.
bench-prover-cuda:
	cargo test -p lambda-vm-prover --release --features cuda --test bench_single -- --ignored --nocapture

# Build all
build:
	cargo build --workspace

# Check (faster than build, no codegen)
check:
	cargo check --workspace

# === Linting ===
# op_ref: We pass big integers (U256/U384) and field elements by reference since operator
# impls delegate to &self internally, avoiding unnecessary 32-48 byte copies.

clippy:
	cargo clippy --workspace --all-targets -- -D warnings -A clippy::op_ref
	cargo clippy --workspace --all-targets --no-default-features --features lambda-vm-prover/debug-checks -- -D warnings -A clippy::op_ref
	# BLAKE3 at SIX rounds — the internal variant, `crypto` alone.
	#
	# Seven is the default now: every BLAKE3 in a default build is standard, and
	# every blessed constant is seven. So the pass that needs writing down is the
	# six-round one, which nothing else compiles. Scoped to `crypto`, and it has to
	# be: `stark::config` refuses the commitment configuration at six rounds, so a
	# workspace build with the feature does not compile by design.
	cargo clippy -p crypto --all-targets --features blake3-6round -- -D warnings -A clippy::op_ref
	# The chained-absorb guest arm's feature graph, `crypto` alone for the same
	# reason (the feature implies six rounds). ⚠ This does NOT compile the guest
	# absorb arm — that arm is `cfg(all(target_arch = "riscv64", feature =
	# "blake3-absorb"))` and this is a host pass, so what compiles is its
	# `cfg(not(...))` stub.
	cargo clippy -p crypto --all-targets --features blake3-absorb -- -D warnings -A clippy::op_ref
	cargo clippy -p lambda-vm-prover --all-targets --features test-security -- -D warnings -A clippy::op_ref

fmt:
	cargo fmt --all

# Run clippy + fmt check (used by CI)
lint:
	cargo fmt --check --all
	cargo clippy --workspace --all-targets -- -D warnings -A clippy::op_ref
	cargo clippy --workspace --all-targets --no-default-features --features lambda-vm-prover/debug-checks -- -D warnings -A clippy::op_ref
	# BLAKE3 at SIX rounds — the internal variant, `crypto` alone.
	#
	# Seven is the default now: every BLAKE3 in a default build is standard, and
	# every blessed constant is seven. So the pass that needs writing down is the
	# six-round one, which nothing else compiles. Scoped to `crypto`, and it has to
	# be: `stark::config` refuses the commitment configuration at six rounds, so a
	# workspace build with the feature does not compile by design.
	cargo clippy -p crypto --all-targets --features blake3-6round -- -D warnings -A clippy::op_ref
	# The chained-absorb guest arm's feature graph, `crypto` alone for the same
	# reason (the feature implies six rounds). ⚠ This does NOT compile the guest
	# absorb arm — that arm is `cfg(all(target_arch = "riscv64", feature =
	# "blake3-absorb"))` and this is a host pass, so what compiles is its
	# `cfg(not(...))` stub.
	cargo clippy -p crypto --all-targets --features blake3-absorb -- -D warnings -A clippy::op_ref
	# The cuda feature gates whole modules + cuda-only integration tests. build.rs emits empty
	# cubin stubs when nvcc is absent, so this checks on a GPU-less host (CI lint runner, dev laptop)
	# too — no GPU required. Catches cuda-gated breakage that the non-cuda passes above miss.
	cargo clippy --workspace --all-targets --features lambda-vm-prover/cuda -- -D warnings -A clippy::op_ref
	# `hash-metrics` is host-only and off by default, so no pass above compiles it.
	# Without this line the feature can rot untouched — which is how its Merkle
	# counters stayed keccak-only after a second hash arrived, reporting ZERO for
	# the arm whose whole purpose was to change the hashing. Lints, does not run:
	# its tests are in the `test` target.
	cargo clippy -p crypto --all-targets --features hash-metrics -- -D warnings -A clippy::op_ref
	# The prover's own `hash-metrics` passthrough gates the per-arm transcript
	# line and the system test that reads it; without this line neither compiles
	# in any pass, which is how an instrument rots.
	cargo clippy -p lambda-vm-prover --all-targets --features hash-metrics -- -D warnings -A clippy::op_ref
	# ⛔ BOTH AT ONCE, because neither pass above is both. The device pin —
	# `check_device_pins` and `transcript_pin::commits`, which model the GPU
	# commit counter against the bundle's own chains — is `cfg(all(cuda,
	# hash-metrics))`: the cuda pass has no `hash-metrics` and the two
	# `hash-metrics` passes have no cuda, so until this line the whole model was
	# compiled by nothing and a box run was its first compiler. No GPU needed;
	# cuda clippy builds against the cubin stubs like the pass above.
	cargo clippy -p lambda-vm-prover --all-targets --features cuda,hash-metrics -- -D warnings -A clippy::op_ref
	# The test security posture (`security_posture`): its test-only half is
	# `cfg(all(test, feature = "test-security"))`, which no pass above compiles.
	cargo clippy -p lambda-vm-prover --all-targets --features test-security -- -D warnings -A clippy::op_ref

flamegraph-prover:
	cd crypto/stark && samply record cargo bench --bench profile_prover --features parallel
