#!/usr/bin/env python3
"""Write the ethrex_gp2 guest's code_dict.bin from its named list.

usage: fetch-codes.py [LIST [OUT]]   (stdin, line 1: an Ethereum mainnet RPC URL)

LIST defaults to executor/programs/rust/ethrex_gp2/code_dict.list and OUT to code_dict.bin
beside it. For each list line `<keccak-256> <address>` the code is read with
`eth_getCode(address, "latest")` and written as `length (u32 LE) || code`, in list order.
Nothing here is trusted: the guest's build script (build.rs, `code-dict` feature) hashes
every code with Keccak-256 and refuses the build if any is not its line's hash. When the
local `openssl` has KECCAK-256 the codes are also checked here, so a bad fetch is reported
before the build.
"""
import json
import os
import subprocess
import sys
import tempfile
import urllib.request

HEADER = "# lambda-vm/ethrex-gp2/code-dict/v1"
here = os.path.dirname(os.path.abspath(__file__))
list_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    here, "../../executor/programs/rust/ethrex_gp2/code_dict.list")
out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(list_path), "code_dict.bin")
url = sys.stdin.readline().strip()
if not url:
    sys.exit("stdin line 1 must be the RPC URL")

lines = open(list_path).read().splitlines()
if not lines or lines[0] != HEADER:
    sys.exit(f"{list_path}: first line is not {HEADER}")
entries = []
for line in lines[1:]:
    line = line.strip()
    if line and not line.startswith("#"):
        hash_, address = line.split()
        entries.append((hash_.removeprefix("0x").lower(), "0x" + address.removeprefix("0x").lower()))


def rpc_batch(calls):
    body = json.dumps([{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)])
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, body.encode(), {"content-type": "application/json"})
            replies = json.load(urllib.request.urlopen(request, timeout=120))
            replies = {r["id"]: r for r in replies}
            return [replies[i]["result"] for i in range(len(calls))]
        except Exception as e:  # noqa: BLE001 (any transport failure is retried, then reported)
            error = e
    sys.exit(f"RPC failed: {type(error).__name__}")


codes = []
for start in range(0, len(entries), 25):
    chunk = entries[start:start + 25]
    for (hash_, address), code in zip(chunk, rpc_batch([("eth_getCode", [a, "latest"]) for _, a in chunk])):
        code = bytes.fromhex(code.removeprefix("0x"))
        if not code:
            sys.exit(f"{address} holds no code (list hash {hash_})")
        codes.append(code)


def openssl_keccak(paths):
    r = subprocess.run(["openssl", "dgst", "-keccak-256", *paths], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return [line.rsplit("= ", 1)[1].strip() for line in r.stdout.splitlines()]


checked = False
with tempfile.TemporaryDirectory() as tmp:
    empty = os.path.join(tmp, "empty")
    open(empty, "wb").close()
    if openssl_keccak([empty]) == ["c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"]:
        paths = []
        for i, code in enumerate(codes):
            paths.append(os.path.join(tmp, "%05d" % i))
            open(paths[-1], "wb").write(code)
        hashes = []
        for start in range(0, len(paths), 400):
            hashes += openssl_keccak(paths[start:start + 400])
        bad = [entries[i] for i, h in enumerate(hashes) if h != entries[i][0]]
        if bad:
            sys.exit(f"{len(bad)} codes are not their list hash, first: {bad[0]}")
        checked = True

with open(out_path + ".tmp", "wb") as f:
    for code in codes:
        f.write(len(code).to_bytes(4, "little"))
        f.write(code)
os.replace(out_path + ".tmp", out_path)
print(f"wrote {out_path}: {len(codes)} codes, {sum(map(len, codes))} code bytes, "
      f"keccak {'checked' if checked else 'left to build.rs (no openssl KECCAK-256)'}")
