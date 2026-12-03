#!/usr/bin/env bash
# Compare verifier times by alternating A/B/B/A measurements.
# WORKLOAD=synthetic measures generic FRI proofs of an ethrex 20-tx fixture.
# WORKLOAD=real measures BLAKE3 levels proofs of the pinned real block fixture.
# Usage: scripts/bench_verify.sh REF_A [REF_B=origin/main] [PAIRS=20]

set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: bench_verify.sh REF_A [REF_B=origin/main] [N_PAIRS=20]" >&2
  echo "  REF_A: ref or SHA to evaluate (the PR side)" >&2
  exit 2
fi
REF_A="$1"
REF_B="${2:-origin/main}"
N_PAIRS="${3:-20}"
BENCH_FEATURES="${BENCH_FEATURES:-jemalloc-stats}"
WORKLOAD="${WORKLOAD:-real}"
case "$WORKLOAD" in
  synthetic|real) ;;
  *) echo "ERROR: WORKLOAD must be 'synthetic' or 'real' (got '$WORKLOAD')." >&2; exit 2 ;;
esac
ELF_REL="executor/program_artifacts/rust/ethrex.elf"
# Resolved after the cd to the repo root (WORKLOAD=real reads it from the Makefile).
INPUT_REL=""
WORK="/tmp/verify_run"
WT="/tmp/verify_wt"
PROOF_B="$WORK/proof_b.bin"   # baseline's proof (cached in $WORK, keyed like the binaries)
PROOF_A="$WORK/proof_a.bin"   # PR's proof (cached likewise)

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

# Fail fast on the toolchain the final stats step needs, before the build.
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required (final stats step)." >&2; exit 1; }

echo "==> Refs"
git fetch origin --quiet || echo "WARNING: 'git fetch origin' failed -- resolving against possibly-stale local refs." >&2
SHA_A="$(git rev-parse "$REF_A")"
SHA_B="$(git rev-parse "$REF_B")"
echo "   A (PR)       $REF_A  -> ${SHA_A:0:10}"
echo "   B (baseline) $REF_B  -> ${SHA_B:0:10}"
if ! [[ "$N_PAIRS" =~ ^[0-9]+$ ]] || [ "$N_PAIRS" -lt 2 ]; then
  echo "ERROR: N_PAIRS must be an integer >= 2 (got $N_PAIRS)." >&2
  exit 2
fi
if [ $((N_PAIRS % 2)) -ne 0 ]; then
  echo "   WARNING: N_PAIRS=$N_PAIRS is odd; use an even count so AB/BA orders balance."
fi
if [ "$WORKLOAD" = "real" ]; then
  INPUT_REL="$(make -s print-real-block-fixture)"
  BLOCK_LABEL="ethrex real block $(basename "$INPUT_REL") · BLAKE3 levels"
  PROVE_COMMAND=prove-block
  VERIFY_COMMAND=verify-block
  INPUT_FLAG=--input
else
  INPUT_REL="executor/tests/ethrex_bench_20.bin"
  BLOCK_LABEL="ethrex 20-tx block · FRI · blowup=2, 219 queries"
  PROVE_COMMAND=prove
  VERIFY_COMMAND=verify
  INPUT_FLAG=--private-input
fi
echo "   workload=$WORKLOAD  $INPUT_REL"
echo "   pairs=$N_PAIRS  (=$((N_PAIRS * 2)) verify runs)"

mkdir -p "$WORK"
# --- 1. Guest ELF + fixture (identical for both sides; build once if missing) ---
if [ ! -f "$ELF_REL" ]; then
  echo "==> Building ethrex guest ELF (missing)"
  export SYSROOT_DIR="${SYSROOT_DIR:-$HOME/.lambda-vm-sysroot}"
  make "$ELF_REL"
fi
if [ "$WORKLOAD" = "real" ]; then
  # ~1 MB, gitignored, never in a fresh checkout. Fetched by URL + sha256, not built:
  # no converter and no ethrex host dependency tree on this path. Unconditional on
  # purpose: the target hashes whatever is already on disk on every invocation, which
  # is how a stale copy left by an earlier block or an interrupted fetch gets caught.
  # A match costs ~35 ms, so there is nothing to gate it on.
  echo "==> Verifying ethrex real-block fixture (fetches on a digest miss)"
  make ethrex-real-block-fixture
elif [ ! -f "$INPUT_REL" ]; then
  echo "==> Generating ethrex 20-transfer fixture (missing)"
  ( cd tooling/ethrex-fixtures && cargo build --release )
  tooling/ethrex-fixtures/target/release/ethrex-fixtures 20 "$INPUT_REL" distinct
fi
ELF="$(cd "$(dirname "$ELF_REL")" && pwd)/$(basename "$ELF_REL")"
INPUT="$(cd "$(dirname "$INPUT_REL")" && pwd)/$(basename "$INPUT_REL")"

# --- 2. Build (or reuse) both cli binaries ---
need_build=0
if [ "${REBUILD:-0}" = "1" ] || [ ! -x "$WORK/cli_A" ] || [ ! -x "$WORK/cli_B" ]; then
  need_build=1
elif [ "$(cat "$WORK/cli_A.sha" 2>/dev/null)" != "$SHA_A $BENCH_FEATURES" ] || \
     [ "$(cat "$WORK/cli_B.sha" 2>/dev/null)" != "$SHA_B $BENCH_FEATURES" ]; then
  echo "==> Cached binaries are for different refs/features; rebuilding."
  need_build=1
fi
if [ "$need_build" = "1" ]; then
  cleanup() { git worktree remove --force "$WT" 2>/dev/null || true; }
  trap cleanup EXIT
  git worktree remove --force "$WT" 2>/dev/null || true
  echo "==> Building both cli binaries in isolated worktree $WT"
  git worktree add --detach "$WT" "$SHA_B" >/dev/null
  build_cli() {  # $1=sha $2=out (shared target dir -> 2nd build is incremental)
    echo "==> Building cli @ ${1:0:10} -> $2  (features: $BENCH_FEATURES)"
    git -C "$WT" checkout --quiet -f "$1"
    if ! ( cd "$WT" && cargo build --release -p cli --features "$BENCH_FEATURES" >"$WORK/build_$2.log" 2>&1 ); then
      echo "ERROR: cargo build failed for $2 (@ ${1:0:10}). Tail of $WORK/build_$2.log:" >&2
      tail -40 "$WORK/build_$2.log" >&2
      exit 1
    fi
    cp "$WT/target/release/cli" "$WORK/$2"
    echo "$1 $BENCH_FEATURES" > "$WORK/$2.sha"
  }
  build_cli "$SHA_B" cli_B
  build_cli "$SHA_A" cli_A
  cleanup
  trap - EXIT
else
  echo "==> Reusing cached binaries (refs + features match; REBUILD=1 to force):"
  echo "     cli_A=${SHA_A:0:10}  cli_B=${SHA_B:0:10}  features=$BENCH_FEATURES"
fi

# --- 3. Prove, then interleaved A/B/B/A verify measurement ---
# Default: both sides verify ONE shared proof (proved by the baseline), which gives
# ABBA the tightest precision (no proof-specific variance). That only works when both
# binaries share the same proof (de)serialization format. A PR that changes the proof
# format cannot deserialize the baseline's proof, so we detect that and fall back to
# per-side proofs (each binary proves and verifies its own). PROVE_PER_SIDE overrides.
PROVE_PER_SIDE="${PROVE_PER_SIDE:-auto}"

prove_once() {  # $1=binary $2=proof-path $3...=extra prove args
  local bin="$1" out="$2"; shift 2
  if ! "$bin" "$PROVE_COMMAND" "$ELF" "$INPUT_FLAG" "$INPUT" -o "$out" --time "$@" \
       >"$WORK/prove_$(basename "$out").log" 2>&1; then
    echo "ERROR: prove failed for $bin. Tail of log:" >&2
    tail -20 "$WORK/prove_$(basename "$out").log" >&2
    return 1
  fi
}
verify_time() {  # $1=binary $2=proof-path $3...=extra verify args -> time, empty on failure
  local bin="$1" proof="$2"; shift 2
  local out
  out="$("$bin" "$VERIFY_COMMAND" "$proof" "$ELF" --time "$@" 2>&1)" || true
  printf '%s\n' "$out" | grep -o 'Verification time: [0-9.]*' | awk '{print $3}' || true
}
run_verify() {  # $1=binary $2=proof-path $3...=extra verify args -> time (s), 1 on failure
  local bin="$1" proof="$2"; shift 2
  local t
  t="$(verify_time "$bin" "$proof" "$@")"
  if [ -z "$t" ]; then
    echo "ERROR: could not parse 'Verification time' from '$bin verify $proof $*':" >&2
    "$bin" "$VERIFY_COMMAND" "$proof" "$ELF" --time "$@" >&2 2>&1 || true
    echo "HINT: if REF_A changes the proof format, run with PROVE_PER_SIDE=1." >&2
    return 1
  fi
  echo "$t"
}

# Both sides prove their own proof (needed for the proof-size row; per-side verify
# needs both). Proofs are cached in $WORK like the binaries, marker
# "<sha> <features> <ELF+input hash>". Bytes are non-deterministic (parallel grinding)
# but size + verify cost are structural, so reusing a cached proof is valid. Any extra
# ever gains one that is NOT passed through here (--blowup, ...), add it as well.
sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi; }
PROOF_KEY_INPUT="$(cat "$ELF" "$INPUT" | sha256_of | cut -c1-16)"
prove_cached() {  # $1=binary $2=proof-path $3=sha $4...=extra prove args
  local bin="$1" out="$2" sha="$3"; shift 3
  # Include the command and arguments in the proof cache key.
  local marker="$sha $BENCH_FEATURES $PROOF_KEY_INPUT $PROVE_COMMAND $*"
  if [ "${REBUILD:-0}" != "1" ] && [ -f "$out" ] && [ "$(cat "$out.sha" 2>/dev/null)" = "$marker" ]; then
    echo "==> Reusing cached proof for ${sha:0:10} ($(basename "$out"))"
    return 0
  fi
  echo "==> Proving with $(basename "$bin") (${sha:0:10}) $*"
  prove_once "$bin" "$out" "$@" || return 1
  echo "$marker" > "$out.sha"
}
prove_cached "$WORK/cli_B" "$PROOF_B" "$SHA_B"
prove_cached "$WORK/cli_A" "$PROOF_A" "$SHA_A"
SIZE_B="$(wc -c < "$PROOF_B" | tr -d '[:space:]')"
SIZE_A="$(wc -c < "$PROOF_A" | tr -d '[:space:]')"

# Decide whether both sides can VERIFY one shared proof (baseline's) — tightest
# timing precision — or must verify their own. In auto mode, distinguish a real
# proof-format change (deserialize error → benign) from the PR *rejecting* a valid
# baseline proof (a verify regression). Both fall back to per-side, but they mean
# very different things, so carry the reason into the report — otherwise a real
# backward-compat break gets silently reclassified as a format change and shown green.
# Decided per arm (sets MODE/PER_SIDE_NOTE/PROOF_FOR_A/PROOF_FOR_B): a PR can change the
decide_mode() {  # $1=baseline proof $2=PR proof $3...=extra verify args
  local pb="$1" pa="$2"; shift 2
  local per_side=0
  PER_SIDE_NOTE=""
  case "$PROVE_PER_SIDE" in
    1) per_side=1; PER_SIDE_NOTE="forced via PROVE_PER_SIDE=1" ;;
    0) per_side=0 ;;
    *)  local probe
        probe="$("$WORK/cli_A" "$VERIFY_COMMAND" "$pb" "$ELF" --time "$@" 2>&1 || true)"
        if printf '%s\n' "$probe" | grep -q 'Verification time'; then
          per_side=0                                   # PR verifies main's proof -> shared
        elif printf '%s\n' "$probe" | grep -q 'Failed to deserialize'; then
          per_side=1
          PER_SIDE_NOTE="PR can't deserialize the baseline's proof — proof-format change"
          echo "==> $PER_SIDE_NOTE; verifying per-side."
        else
          per_side=1
          PER_SIDE_NOTE="⚠️ PR REJECTS the baseline's valid proof — likely a VERIFY REGRESSION, not a format change"
          echo "==> $PER_SIDE_NOTE"
          echo "    verifying per-side, but the Verify-time numbers below are NOT a safe signal."
        fi ;;
  esac
  if [ "$per_side" = "1" ]; then
    MODE="per-side"
    echo "==> Per-side verify: each binary verifies its OWN proof."
    PROOF_FOR_A="$pa"
    PROOF_FOR_B="$pb"
  else
    MODE="shared"
    echo "==> Shared verify: both sides verify the baseline's proof (best precision)."
    PROOF_FOR_A="$pb"
    PROOF_FOR_B="$pb"
  fi
}

run_abba() {  # $1=pairs $2=csv $3...=extra verify args
  local pairs="$1" csv="$2"; shift 2
  local i a b
  echo "==> Running $pairs interleaved pairs  (improvement: - = PR faster)"
  printf 'pair,a_time,b_time\n' > "$csv"
  for i in $(seq 1 "$pairs"); do
    if [ $((i % 2)) -eq 1 ]; then          # odd pair: A then B
      a="$(run_verify "$WORK/cli_A" "$PROOF_FOR_A" "$@")" || return 1
      b="$(run_verify "$WORK/cli_B" "$PROOF_FOR_B" "$@")" || return 1
    else                                   # even pair: B then A (ABBA pattern)
      b="$(run_verify "$WORK/cli_B" "$PROOF_FOR_B" "$@")" || return 1
      a="$(run_verify "$WORK/cli_A" "$PROOF_FOR_A" "$@")" || return 1
    fi
    printf '%d,%s,%s\n' "$i" "$a" "$b" >> "$csv"
    printf '   pair %2d/%d   A=%ss  B=%ss   PR %+.2f%% (-=faster)\n' \
      "$i" "$pairs" "$a" "$b" "$(awk "BEGIN{print ($a-$b)/$b*100}")"
  done
}

# --- 4. Paired t-test + robust median/Wilcoxon (same stats as bench_abba.sh) ---
# Both arms are reported AFTER all measuring is done: bench-verify.yml extracts the PR
# comment with `sed -n '/<!-- verify-abba-report -->/,$p'`, so anything printed between
# the two tables (per-pair progress) would land in the comment.
print_stats() {  # $1=csv $2=title $3=size_a $4=size_b $5=mode $6=note
  TITLE="$2" SIZE_A="$3" SIZE_B="$4" MODE="$5" PER_SIDE_NOTE="$6" python3 - "$1" <<'PY'
import sys, csv, math, os

rows = list(csv.DictReader(open(sys.argv[1])))
A = [float(r['a_time']) for r in rows]   # PR
B = [float(r['b_time']) for r in rows]   # baseline
n = len(A)
# per-pair delta = (PR - baseline)/baseline: negative => PR (A) faster than baseline (B)
d = [(a - b) / b * 100.0 for a, b in zip(A, B)]

# ---- parametric: paired t ----
mean = sum(d) / n
var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
sd = math.sqrt(var)
se = sd / math.sqrt(n) if n else float('inf')
TT = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,
      10:2.228,11:2.201,12:2.179,13:2.160,14:2.145,15:2.131,16:2.120,17:2.110,
      18:2.101,19:2.093,20:2.086,21:2.080,22:2.074,23:2.069,24:2.064,25:2.060,
      26:2.056,27:2.052,28:2.048,29:2.045,30:2.042,35:2.030,40:2.021,50:2.009,
      60:2.000,80:1.990,120:1.980}
df = n - 1
tc = TT.get(df) or (1.96 if df > 120 else TT[min(TT, key=lambda k: abs(k - df))])
lo, hi = mean - tc * se, mean + tc * se

# ---- robust: median + Wilcoxon signed-rank (tie-averaged ranks, EXACT p, pure stdlib) ----
def median(xs):
    s = sorted(xs); m = len(s)
    return s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2

nz = [x for x in d if x != 0.0]
m = len(nz)
order = sorted(range(m), key=lambda i: abs(nz[i]))
ranks = [0.0] * m
i = 0
while i < m:                                   # average ranks within ties on |d|
    j = i
    while j + 1 < m and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
        j += 1
    avg = (i + 1 + j + 1) / 2.0
    for k in range(i, j + 1):
        ranks[order[k]] = avg
    i = j + 1
Wp = sum(r for r, x in zip(ranks, nz) if x > 0)
Wn = sum(r for r, x in zip(ranks, nz) if x < 0)
mu = m * (m + 1) / 4.0
sig = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0) if m else 0.0
z = (Wp - mu - (0.5 if Wp > mu else -0.5)) / sig if sig else 0.0   # normal approx (display only)
# EXACT two-sided p via generating-function DP over the signed-rank null distribution.
if m:
    ir = [int(round(2 * r)) for r in ranks]
    poly = [1]
    for r in ir:
        nxt = [0] * (len(poly) + r)
        for v, c in enumerate(poly):
            if c:
                nxt[v] += c
                nxt[v + r] += c
        poly = nxt
    Wp2 = int(round(2 * Wp))
    p = min(1.0, 2.0 * min(sum(poly[:Wp2 + 1]), sum(poly[Wp2:])) / (1 << m))
else:
    p = 1.0
med = median(d)

# ---- server stability (byproduct): run-to-run jitter + within-session drift ----
def cv(xs):
    mm = sum(xs) / len(xs)
    s = math.sqrt(sum((x - mm) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return (s / mm * 100.0) if mm else 0.0
mA, mB = sum(A) / n, sum(B) / n
cvA, cvB = cv(A), cv(B)
seq = []
for i in range(n):
    seq += ([('A', A[i]), ('B', B[i])] if (i + 1) % 2 else [('B', B[i]), ('A', A[i])])
nrm = [(t / (mA if lbl == 'A' else mB) - 1) * 100 for lbl, t in seq]
N = len(nrm); mi = (N - 1) / 2.0; mn = sum(nrm) / N
denom = sum((i - mi) ** 2 for i in range(N))
slope = (sum((i - mi) * (nrm[i] - mn) for i in range(N)) / denom) if denom else 0.0
half = N // 2
drift_shift = sum(nrm[half:]) / (N - half) - sum(nrm[:half]) / half

# Markdown table (rendered directly in the PR comment) + paired detail.
sign = lambda v: f"+{v:.2f}" if v >= 0 else f"{v:.2f}"
icon = "🟢" if (hi < 0 and p < 0.05) else "🔴" if (lo > 0 and p < 0.05) else "⚪"
mode = os.environ.get('MODE', 'shared')
per_side_note = os.environ.get('PER_SIDE_NOTE', '')

print(f"\n#### {os.environ.get('TITLE', '')}")
print()

# Proof size row: exact (the .bin byte size), no ABBA. - = PR smaller = better.
size_b = float(os.environ.get('SIZE_B', 0))   # main
size_a = float(os.environ.get('SIZE_A', 0))   # PR
size_impr = (size_a - size_b) / size_b * 100.0 if size_b else 0.0
size_icon = "🟢" if size_impr < -0.005 else "🔴" if size_impr > 0.005 else "⚪"
to_mib = lambda b: b / (1024.0 * 1024.0)

# Say per row how it was measured. Only the timing row is ABBA; the byte size is one
# exact reading per side. Without this the reader applies the ABBA/statistics framing to
# every number in the comment, including the ones it does not describe.
# In per-side mode A and B verify different proofs, so label that too (M2).
vt_qual = f"ABBA, {n} pairs, per-side" if mode == "per-side" else f"ABBA, {n} pairs"
print("| Metric | main | PR | Δ |")
print("|--------|------|----|---|")
print(f"| **Verify time** ({vt_qual}) | {mB:.3f}s | {mA:.3f}s | {sign(mean)}% {icon} |")
print(f"| **Proof size** (exact, 1 reading) | {to_mib(size_b):.2f} MiB | {to_mib(size_a):.2f} MiB | {sign(size_impr)}% {size_icon} |")

# Surface why per-side kicked in (format change vs possible regression) so a green
# table can't silently hide a backward-compat verify break (M1/M2).
if mode == "per-side":
    print()
    print(f"> **Per-side** ({per_side_note or 'each side verified its own proof'}): "
          "A/B/B/A cancels machine drift but not proof-specific variance — read the Verify-time Δ as approximate.")
print()
print("```")
print(f"  pairs: {n}   mean A (PR): {mA:.3f}s   mean B (main): {mB:.3f}s")
print(f"  [parametric] paired-t   mean {mean:+.2f}%   sd {sd:.2f}%   se {se:.2f}%")
print(f"               95% CI: [{lo:+.2f}%, {hi:+.2f}%]   (t df={df} = {tc})")
pstr = f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}"
print(f"  [robust]     median {med:+.2f}%   Wilcoxon W+={Wp:.0f} W-={Wn:.0f}  p(exact)={pstr}  (z={z:+.2f})")
print()
print(f"  run-to-run jitter:    A CV {cvA:.2f}%   B CV {cvB:.2f}%        (lower = steadier)")
print(f"  within-session drift: {slope * N:+.2f}% over the run, 1st->2nd half {drift_shift:+.2f}%")
print("```")
if hi < 0 and p < 0.05:
    print(f"\n> 🟢 **REAL IMPROVEMENT** — PR verifies ~{-mean:.2f}% faster (paired-t and Wilcoxon agree).")
elif lo > 0 and p < 0.05:
    print(f"\n> 🔴 **REAL REGRESSION** — PR verifies ~{mean:.2f}% slower (paired-t and Wilcoxon agree).")
elif (hi < 0) != (p < 0.05):
    print(f"\n> ⚪ **BORDERLINE** — parametric and robust disagree; suspect outlier pair(s). Trust the median ({med:+.2f}%); add pairs.")
else:
    print(f"\n> ⚪ **INCONCLUSIVE** — effect not separable from 0 at n={n} (point estimate ~{med:+.2f}%). Add pairs to resolve.")
PY
}

decide_mode "$PROOF_B" "$PROOF_A"
run_abba "$N_PAIRS" "$WORK/pairs.csv"

echo
echo "<!-- verify-abba-report -->"
print_stats "$WORK/pairs.csv" "$BLOCK_LABEL" "$SIZE_A" "$SIZE_B" "$MODE" "$PER_SIDE_NOTE"
