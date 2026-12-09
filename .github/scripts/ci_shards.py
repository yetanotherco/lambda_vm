#!/usr/bin/env python3
"""Splits GitHub CI's prover tests into shards of about equal TIME, not equal count.

    python3 .github/scripts/ci_shards.py plan <archive.tar.zst> <shards> <out dir>
        lists the archive's tests under the slow-test filter (scripts/ci_slow_tests.py), packs them longest first
        into <shards> bins by the seconds in .config/ci-test-times.tsv (a test missing there counts as 1 s), and
        writes <out dir>/<k>.tests (one `<binary id>\\t<test name>` a line) and <out dir>/<k>.expr (the nextest
        filter naming exactly those tests) for k = 1..<shards>. Fails if the longest shard is planned past
        MAX_SHARD_SECONDS or an expression grows past what one command-line argument can hold.
    python3 .github/scripts/ci_shards.py verify <archive.tar.zst> <out dir> <k>
        lists the archive under <out dir>/<k>.expr and fails unless nextest selects exactly <out dir>/<k>.tests.

Every test the slow-test filter keeps is planned into exactly one shard (each is named once, by binary id and exact
name), so the shards together run the same tests one unsharded run under that filter would.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ci_slow_tests  # noqa: E402

TIMES = os.path.join(ROOT, ".config", "ci-test-times.tsv")
UNKNOWN_SECONDS = 1.0
# Six minutes of tests a shard keeps the whole run under twenty minutes (build ~8, shard setup ~1, tests ~6).
MAX_SHARD_SECONDS = 360.0
# Linux caps one argv string at 128 KiB (MAX_ARG_STRLEN); stay well under it.
MAX_EXPR_BYTES = 100_000


def times():
    out = {}
    with open(TIMES) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            seconds, binary, name = line.rstrip("\n").split("\t")
            out[(binary, name)] = float(seconds)
    return out


def expr(tests):
    by_binary = {}
    for binary, name in sorted(tests):
        by_binary.setdefault(binary, []).append(name)
    if not by_binary:
        return "none()"
    groups = [f"(binary_id(={b}) & ({' | '.join(f'test(={n})' for n in names)}))" for b, names in by_binary.items()]
    return " | ".join(groups)


def plan(archive, shards, out_dir):
    kept = ci_slow_tests.run_list(archive, ci_slow_tests.expr())
    known = times()
    weighted = sorted(((known.get(t, UNKNOWN_SECONDS), t) for t in kept), key=lambda w: (-w[0], w[1]))
    bins = [[0.0, []] for _ in range(shards)]
    for seconds, test in weighted:
        target = min(range(shards), key=lambda k: (bins[k][0], k))
        bins[target][0] += seconds
        bins[target][1].append(test)
    os.makedirs(out_dir, exist_ok=True)
    bad = []
    unknown = sum(1 for t in kept if t not in known)
    print(f"ci-shards: {len(kept)} tests in {shards} shards ({unknown} without a recorded time, counted as "
          f"{UNKNOWN_SECONDS:.0f} s each)")
    for k, (seconds, tests) in enumerate(bins, 1):
        e = expr(tests)
        with open(os.path.join(out_dir, f"{k}.tests"), "w") as f:
            f.writelines(f"{b}\t{n}\n" for b, n in sorted(tests))
        with open(os.path.join(out_dir, f"{k}.expr"), "w") as f:
            f.write(e)
        top = max(tests, key=lambda t: known.get(t, UNKNOWN_SECONDS)) if tests else None
        print(f"  shard {k}: {len(tests)} tests, {seconds:.0f} s planned, filter {len(e)} bytes"
              + (f", longest {known.get(top, UNKNOWN_SECONDS):.0f} s {top[1]}" if top else ""))
        if seconds > MAX_SHARD_SECONDS:
            bad.append(f"shard {k} is planned at {seconds:.0f} s, over {MAX_SHARD_SECONDS:.0f} s: move a slow test "
                       f"to .config/ci-slow-tests.txt or shrink it")
        if len(e) > MAX_EXPR_BYTES:
            bad.append(f"shard {k}'s filter is {len(e)} bytes, over {MAX_EXPR_BYTES}: use more shards")
    if sum(len(t) for _, t in bins) != len(kept):
        bad.append("the shards do not hold every kept test exactly once")
    for b in bad:
        print(f"ci-shards: FAIL: {b}")
    return 1 if bad else 0


def verify(archive, out_dir, k):
    with open(os.path.join(out_dir, f"{k}.expr")) as f:
        e = f.read()
    with open(os.path.join(out_dir, f"{k}.tests")) as f:
        planned = {tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()}
    selected = ci_slow_tests.run_list(archive, e)
    print(f"ci-shards: shard {k}: {len(planned)} planned, {len(selected)} selected by its filter")
    if selected != planned:
        print(f"ci-shards: FAIL: selected but not planned {sorted(selected - planned)[:10]}, "
              f"planned but not selected {sorted(planned - selected)[:10]}")
        return 1
    return 0


def main():
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "plan":
        return plan(a[1], int(a[2]), a[3])
    if len(a) == 4 and a[0] == "verify":
        return verify(a[1], a[2], int(a[3]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
