#!/usr/bin/env python3
"""Prove and verify pinned mainnet fixtures with the default block pipeline.

Proofs are made by the production CUDA CLI (--cli). Verify is timed with a
second CLI built WITHOUT the cuda feature (--verify-cli): the verifier runs on
the CPU in every build, and every verify time this prints is a CPU-build time.
"""

import argparse
import csv
import hashlib
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

RELEASE = "https://github.com/yetanotherco/lambda_vm/releases/download/bench-fixtures-v1"
MANIFEST = Path(__file__).with_name("bench_mainnet_blocks.tsv")
PRESSURE_COUNTERS = ("compact_stall", "thp_fault_fallback")
TEST = "lfm::levels_tests::rta_a_real_block_through_its_levels"
# Bytes only a cuda build carries: the device crate's paths and its driver
# bindings, and a line `prove-base` prints in a cuda build only.
CUDA_MARKERS = (b"math-cuda/src", b"cudarc", b"BLOCK BASE GRINDS ON THE CARD")


def read_manifest(path):
    with path.open() as entries:
        rows = list(csv.DictReader(entries, delimiter="\t"))
    if not rows:
        raise ValueError(f"{path}: empty fixture manifest")
    fixtures = {}
    for row in rows:
        block = int(row["block"])
        digest = row["sha256"]
        if block <= 0 or block in fixtures or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{path}: invalid fixture entry {row}")
        fixtures[block] = (digest, int(row["bytes"]))
    return fixtures


def sha256(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def fixture_path(cache, block, digest, size, offline):
    name = f"ethrex_mainnet_{block}_797df554.bin"
    path = cache / name

    def matches(candidate):
        return candidate.is_file() and candidate.stat().st_size == size and sha256(candidate) == digest

    if matches(path):
        return path
    if offline:
        raise ValueError(f"{path}: missing or mismatched fixture, expected SHA-256 {digest}")
    partial = path.with_suffix(f".bin.{os.getpid()}.tmp")
    subprocess.run(
        ["curl", "-fL", "--proto", "=https", "--retry", "3", "--retry-delay", "2",
         f"{RELEASE}/{name}", "-o", partial],
        check=True,
    )
    if not matches(partial):
        raise ValueError(f"{partial}: download mismatches pinned size or SHA-256")
    partial.replace(path)
    return path


def pressure():
    values = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return {key: int(values[key]) for key in PRESSURE_COUNTERS}


def logged_run(command, log, env):
    with log.open("w") as output:
        process = subprocess.Popen(
            ["timeout", "--kill-after=10s", "900s", *command],
            stdout=output, stderr=subprocess.STDOUT, env=env,
        )
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    content = log.read_text(errors="replace")
    if process.returncode:
        print(content, end="")
        raise RuntimeError(f"exit {process.returncode}, see {log}")
    return content, usage.ru_maxrss


def number(pattern, content):
    match = re.search(pattern, content, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"missing timing line matching {pattern}")
    return float(match[1])


def execute_census(binary, elf, input_path, path, env):
    output, _ = logged_run(
        [binary, "execute", elf, "--private-input", input_path, "--cycles"], path, env,
    )
    for line in output.splitlines():
        if re.match(r"^(Cycles|\w+ calls|Dma rows|Dma bytes): ", line):
            print(line)


def cuda_build(binary):
    data = binary.read_bytes()
    return [marker.decode() for marker in CUDA_MARKERS if marker in data]


def production_runs(binary, verifier, elf, number_of_runs, block, input_path, out, env, compression):
    proof = out / "proof.bin"
    samples = []
    for attempt in range(number_of_runs + 4):
        label = "warm" if attempt == 0 else str(attempt)
        before = pressure()
        prove, rss = logged_run(
            [binary, "prove", elf, "--input", input_path, "-o", proof, "--time",
             "--compression", str(compression)],
            out / f"{block}-{label}.prove.log", env,
        )
        after = pressure()
        delta = {key: after[key] - before[key] for key in before}
        verify, _ = logged_run(
            [verifier, "verify", proof, elf, "--time"],
            out / f"{block}-{label}.verify.log", env,
        )
        if "Verification succeeded!" not in verify or "BLOCK SECURITY: production" not in prove:
            raise ValueError("expected a verified proof from the production build")
        whole = number(r"^Proving time: ([0-9.]+)s", prove)
        lock = number(r"^BLOCK PINNED POOL LOCKED: .* bytes in ([0-9.]+)s", prove)
        verify_s = number(r"^Verification time: ([0-9.]+)s", verify)
        clean = all(change == 0 for change in delta.values())
        adjusted = round(whole - lock, 3)
        size = proof.stat().st_size
        print(f"RUN {block} {label} {'CLEAN' if clean else 'DIRTY'} VERIFIED "
              f"whole={whole:.3f} lock={lock:.3f} adjusted={adjusted:.3f} "
              f"pressure={delta} proof_bytes={size} peak_rss_kib={rss} verify_cpu={verify_s:.3f}")
        for line in prove.splitlines():
            if line.startswith(("BLOCK PHASES:", "BLOCK LEVEL ", "BLOCK CALL TABLE ")):
                print(line)
        if attempt and clean:
            samples.append((adjusted, size, rss))
        if len(samples) == number_of_runs:
            seconds, sizes, peaks = zip(*samples)
            print(f"SUMMARY {block} median_seconds={statistics.median(seconds):.3f} "
                  f"proof_bytes={max(sizes)} peak_rss_kib={max(peaks)} samples={list(seconds)} "
                  f"compression={compression}")
            return
    raise RuntimeError(f"{len(samples)}/{number_of_runs} clean timed runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    binary = parser.add_mutually_exclusive_group(required=True)
    binary.add_argument("--cli", type=Path, help="production CUDA CLI (proves)")
    binary.add_argument("--test-bin", type=Path, help="prover lib test binary with cuda,test-security")
    parser.add_argument("--verify-cli", type=Path,
                        help="CLI built without the cuda feature; times verify (needed with --cli)")
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="fixture cache directory")
    parser.add_argument("--out", type=Path, required=True, help="run logs and last proof directory")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--block", type=int, action="append", help="select a block, repeatable")
    parser.add_argument("--compression", type=int, choices=(1, 2, 3, 4), default=1,
                        help="production proof compression profile (default: 1)")
    parser.add_argument("--runs", type=int, default=3, help="clean timed production runs per block")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--input", type=Path,
                        help="this guest input instead of the pinned fixture (one --block), e.g. the "
                             "ethrex_gp2 guest's input from `make ethrex-gp2-real-block-input`")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    verifier = None
    if args.cli:
        if args.verify_cli is None:
            parser.error("--cli needs --verify-cli: verify is timed on a build without cuda")
        verifier = args.verify_cli.resolve(strict=True)
        if verifier == args.cli.resolve(strict=True):
            parser.error("--verify-cli is the proving CLI; build one without the cuda feature")
        if markers := cuda_build(verifier):
            parser.error(f"--verify-cli {verifier} is a cuda build (carries {markers})")
        print(f"PROOF COMPRESSION {args.compression}")
        print(f"VERIFY CLI {verifier} sha256={sha256(verifier)} (no cuda: CPU-build verify times)")
    elif args.verify_cli is not None:
        parser.error("--verify-cli times verify after --cli; --test-bin does not time it")

    fixtures = read_manifest(args.manifest)
    blocks = args.block or list(fixtures)
    if missing := set(blocks) - set(fixtures):
        parser.error(f"unknown block(s) {sorted(missing)}")
    if args.input is not None and len(blocks) != 1:
        parser.error("--input names one block's input: pass exactly one --block")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("LAMBDA_VM_", "LFM_", "RTA_", "BLOCK_WHIR_"))}
    elf = args.elf.resolve(strict=True)
    print(f"GUEST {elf} sha256={sha256(elf)}")
    args.out.mkdir(parents=True, exist_ok=True)
    args.inputs.mkdir(parents=True, exist_ok=True)
    failed = []
    for block in blocks:
        try:
            if args.input is not None:
                path = args.input.resolve(strict=True)
                print(f"INPUT {block} sha256={sha256(path)} input_bytes={path.stat().st_size} {path}")
            else:
                digest, size = fixtures[block]
                path = fixture_path(args.inputs, block, digest, size, args.offline)
                print(f"INPUT {block} sha256={digest} fixture_bytes={size}")
            if args.test_bin:
                output, _ = logged_run(
                    [args.test_bin.resolve(strict=True), "--ignored", "--exact", TEST, "--nocapture"],
                    args.out / f"{block}.test.log",
                    dict(env, BLOCK_WHIR_ELF=str(elf), BLOCK_WHIR_INPUT=str(path),
                         RTA_POSTURE="test", RTA_VERIFY="all"),
                )
                if "RTA POSTURE: test" not in output or "test result: ok. 1 passed" not in output:
                    raise ValueError("expected one passing test-posture prove and verify")
                print(f"TEST {block} VERIFIED")
            else:
                cli = args.cli.resolve(strict=True)
                execute_census(cli, elf, path, args.out / f"{block}.execute.log", env)
                production_runs(cli, verifier, elf, args.runs, block, path, args.out, env, args.compression)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            print(f"BLOCK FAILED {block} {error}", file=sys.stderr)
            failed.append(block)
    status = f"failed {failed}" if failed else f"verified {len(blocks)} blocks"
    print(f"VERDICT {status}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
