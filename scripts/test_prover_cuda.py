#!/usr/bin/env python3
"""Run the selected CUDA tests and verify that every listed case passed."""

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


def select_tests(path, tests):
    selected = set()
    for line in path.read_text().splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        binary_pattern, test_pattern = line.split()
        matches = {
            (binary, test) for binary, test in tests
            if fnmatchcase(binary, binary_pattern) and fnmatchcase(test, test_pattern)
        }
        if not matches:
            sys.exit(f"CUDA suite: selector matched no runnable tests: {line}")
        selected.update(matches)
    if not selected:
        sys.exit(f"CUDA suite: no tests selected by {path}")
    return selected


def filter_expression(tests):
    by_binary = {}
    for binary, name in sorted(tests):
        by_binary.setdefault(binary, []).append(f"test(={name})")
    return " | ".join(
        f"(binary_id(={binary}) & ({' | '.join(names)}))"
        for binary, names in by_binary.items()
    )


def check_results(expected, report):
    results = ET.parse(report).getroot().findall("testsuite/testcase")
    passed = {
        (test.attrib["classname"], test.attrib["name"])
        for test in results
        if test.find("failure") is None
        and test.find("error") is None
        and test.find("skipped") is None
    }
    if passed == expected and len(results) == len(expected):
        print(f"CUDA suite: all {len(expected)} listed tests passed", flush=True)
        return True
    print(f"CUDA suite: expected {len(expected)} tests, {len(passed)} passed", file=sys.stderr)
    for binary, name in sorted(expected - passed):
        print(f"  Missing or failed: {binary} {name}", file=sys.stderr)
    for binary, name in sorted(passed - expected):
        print(f"  Unexpected pass: {binary} {name}", file=sys.stderr)
    return False


def main(selectors, test_threads, cargo_args):
    listed = subprocess.check_output(
        ["cargo", "nextest", "list", "--message-format=json", *cargo_args], text=True
    )
    listing = json.loads(listed)
    available = {
        (suite["binary-id"], name)
        for suite in listing["rust-suites"].values()
        for name, test in suite["testcases"].items()
        if not test["ignored"]
    }
    expected = select_tests(Path(selectors), available)
    print(f"CUDA suite: selected {len(expected)} of {len(available)} runnable tests", flush=True)

    report = Path("target/nextest/cuda/junit.xml")
    threads = ["--test-threads", str(test_threads)] if test_threads else []
    report.unlink(missing_ok=True)
    run = subprocess.run(
        ["cargo", "nextest", "run", "--profile=cuda", "--no-fail-fast", "--retries=0", "--color=never", *cargo_args]
        + threads + ["-E", filter_expression(expected)]
    )
    if not report.is_file():
        sys.exit(f"CUDA suite: nextest did not write {report}")
    complete = check_results(expected, report)
    return run.returncode or int(not complete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selectors")
    parser.add_argument("--test-threads", type=int)
    parser.add_argument("cargo_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    sys.exit(main(options.selectors, options.test_threads, options.cargo_args))
