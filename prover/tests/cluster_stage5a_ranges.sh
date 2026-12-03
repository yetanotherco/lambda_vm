#!/usr/bin/env bash
# Run on a CUDA host with the prover library tests built with cuda,test-security.
# Workers use independent TCP processes and share the visible card on a one-card host.
set -euo pipefail
binary=$(realpath "${1:?prover lib test binary}")
logs=$(mktemp -d /tmp/lambda-vm-cluster-ranges.XXXXXX)
echo "Cluster range logs in $logs"

export CUDA_VISIBLE_DEVICES=0 RAYON_NUM_THREADS=4
export LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1
export LAMBDA_VM_BLOCK_WALKERS=2
unset LAMBDA_VM_CLUSTER LAMBDA_VM_CLUSTER_WINDOWS LAMBDA_VM_CARDS LAMBDA_VM_CARD_ALIASES
unset LAMBDA_VM_TEST_CLUSTER_TOPOLOGY LAMBDA_VM_TEST_CLUSTER_ETHREX_ELF
unset LAMBDA_VM_TEST_CLUSTER_BASE_ONLY LAMBDA_VM_TEST_CLUSTER_BOUNDARY_WORDS
unset LAMBDA_VM_TWO_CARD_SPLIT LAMBDA_VM_TWO_CARD_LEVELS LAMBDA_VM_TWO_CARD_OPENINGS
# The TCP cases run up to four prover processes at once on this host. Each
# would lock its own default page-locked pool (30 GiB from 112 GiB of RAM up),
# which together outgrow the host: unless the pool is set already, each of
# those processes locks this many GiB instead (the one-process cases keep the
# default).
process_pool_gib=${LAMBDA_VM_PINNED_POOL_GIB:-${CLUSTER_PROCESS_POOL_GIB:-8}}
coordinator=lfm::levels_tests::cluster_stage2_test_commit_4
worker=lfm::levels_tests::cluster_stage4_worker
parts=(base level-1 level-2 shipped)
pids=()

stop_workers() {
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    pids=()
}
trap stop_workers EXIT

run() {
    local name=$1
    shift
    mkdir -p "$logs/$name"
    env LAMBDA_VM_TEST_PROOF_DIR="$logs/$name" "$@" \
        timeout 40s "$binary" "$coordinator" --exact --ignored --nocapture --test-threads=1 \
        > "$logs/$name/prove.log" 2>&1
}

report() {
    local name=$1
    echo "$name"
    grep -E 'BLOCK CLUSTER RANGE |CLUSTER ARCHIVE (LOCAL PHASE A|FILE VERIFY)|CLUSTER PROVE |test result:' "$logs/$name/"*.log
}

compare() {
    local a=$1 b=$2 part
    for part in "${parts[@]}"; do
        cmp "$logs/$a/$part" "$logs/$b/$part"
    done
}

topology() {
    python3 - "$1" "$2" "${3:-}" <<'PY'
import pathlib
import secrets
import socket
import sys

directory, cuts, fallback = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
workers = len(cuts.split(","))
ports = [socket.socket() for _ in range(workers + 1)]
for sock in ports:
    sock.bind(("127.0.0.1", 0))
addresses = [f"127.0.0.1:{sock.getsockname()[1]}" for sock in ports]
tokens = [secrets.token_hex(32) for _ in range(workers)]

for owner in range(-1, workers):
    path = directory / ("topology" if owner == -1 else f"worker-{owner}.conf")
    with path.open("w") as out:
        print("coordinator", addresses[0], file=out)
        for index, (address, token) in enumerate(zip(addresses[1:], tokens)):
            print("worker", address, "0", token if owner in (-1, index) else "-", file=out)
        print("windows", cuts, file=out)
        print("deadlines-ms 8000 20000 18000", file=out)
        if fallback:
            print("fallback local", file=out)
PY
}

tcp() {
    local name=$1 cuts=$2 count=$3 seed=$4 fault=${5:-} reason=${6:-} faulty_worker=${7:-0}
    local id injected
    mkdir -p "$logs/$name"
    topology "$logs/$name" "$cuts"
    for ((id=0; id<count; id++)); do
        injected=
        if ((id == faulty_worker)); then injected=$fault; fi
        env RAYON_NUM_THREADS=2 LAMBDA_VM_CARDS=0 \
            LAMBDA_VM_FIXED_TRACE_HASH="$seed" LAMBDA_VM_VRAM_BUDGET_MB="${WORKER_VRAM_MB:-4096}" \
            LAMBDA_VM_PINNED_POOL_GIB="$process_pool_gib" \
            LAMBDA_VM_TEST_CLUSTER_TOPOLOGY="$logs/$name/worker-$id.conf" \
            LAMBDA_VM_TEST_CLUSTER_WORKER="$id" LAMBDA_VM_CLUSTER_TEST_FAULT="$injected" \
            timeout 40s "$binary" "$worker" --exact --ignored --nocapture --test-threads=1 \
            > "$logs/$name/worker-$id.log" 2>&1 &
        pids+=("$!")
    done
    if run "$name" LAMBDA_VM_FIXED_TRACE_HASH="$seed" LAMBDA_VM_TEST_CLUSTER_TOPOLOGY="$logs/$name/topology" \
        LAMBDA_VM_PINNED_POOL_GIB="$process_pool_gib"; then
        [[ -z $fault ]] || return 1
        for pid in "${pids[@]}"; do
            if ! wait "$pid"; then
                tail -n 60 "$logs/$name/"*.log
                return 1
            fi
        done
        pids=()
        report "$name"
    elif [[ -n $fault ]]; then
        if ! grep -E "$reason" "$logs/$name/prove.log"; then
            tail -n 60 "$logs/$name/"*.log
            return 1
        fi
        grep 'test result:' "$logs/$name/prove.log"
        test ! -e "$logs/$name/base" && test ! -e "$logs/$name/shipped"
        stop_workers
    else
        tail -n 60 "$logs/$name/"*.log
        return 1
    fi
}

refuses_windows() {
    local name=$1 word=$2 reason=$3
    if run "$name" LAMBDA_VM_CLUSTER_WINDOWS="$word"; then
        echo "$name unexpectedly proved"
        return 1
    fi
    grep -F "$reason" "$logs/$name/prove.log"
    test ! -e "$logs/$name/shipped"
}

killed_worker_falls_back() {
    local name=killed-worker i coordinator_pid worker_pid
    mkdir -p "$logs/$name"
    topology "$logs/$name" 1 local
    env RAYON_NUM_THREADS=2 LAMBDA_VM_CARDS=0 LAMBDA_VM_PINNED_POOL_GIB="$process_pool_gib" \
        LAMBDA_VM_TEST_CLUSTER_TOPOLOGY="$logs/$name/worker-0.conf" \
        LAMBDA_VM_TEST_CLUSTER_WORKER=0 LAMBDA_VM_CLUSTER_TEST_FAULT=range-build \
        timeout 40s "$binary" "$worker" --exact --ignored --nocapture --test-threads=1 \
        > "$logs/$name/worker-0.log" 2>&1 &
    worker_pid=$!
    pids+=("$worker_pid")
    run "$name" LAMBDA_VM_TEST_CLUSTER_TOPOLOGY="$logs/$name/topology" \
        LAMBDA_VM_PINNED_POOL_GIB="$process_pool_gib" &
    coordinator_pid=$!
    for ((i=0; i<300; i++)); do
        if grep -q 'CLUSTER TEST READY range-build' "$logs/$name/worker-0.log"; then
            break
        fi
        sleep 0.05
    done
    if ((i == 300)); then
        tail -n 60 "$logs/$name/"*.log
        return 1
    fi
    kill -KILL "$(pgrep -P "$worker_pid")"
    local status=0
    wait "$worker_pid" || status=$?
    test "$status" -eq 137
    pids=()
    if ! wait "$coordinator_pid"; then
        tail -n 60 "$logs/$name/"*.log
        return 1
    fi
    grep -F 'starting a fresh local attempt' "$logs/$name/prove.log"
    compare fallback-reference "$name"
    report "$name"
}

if [[ ${2:-} == ethrex ]]; then
    export LAMBDA_VM_TEST_CLUSTER_ETHREX_ELF="${3:?ethrex.elf}"
    export LAMBDA_VM_TEST_CLUSTER_ETHREX_WORDS=1
    export LAMBDA_VM_TEST_CLUSTER_ETHREX_WINDOW_LOG2=${WINDOW_LOG2:-12}
    export LAMBDA_VM_BLOCK_WALKERS=${WALKERS:-4}
    if [[ -n ${4:-} ]]; then
        export LAMBDA_VM_TEST_CLUSTER_ETHREX_INPUT="$4"
    fi
    if [[ ${ETHREX_LEVELS:-0} == 1 ]]; then
        export LAMBDA_VM_TEST_CLUSTER_ETHREX_LEVELS=1
    else
        parts=(base)
    fi
    if ! run single; then tail -n 60 "$logs/single/prove.log"; exit 1; fi
    report single
    cycles=$(awk '/CLUSTER ARCHIVE LOCAL PHASE A:/ {print $(NF-1); exit}' "$logs/single/prove.log")
    windows=$((cycles / (1 << LAMBDA_VM_TEST_CLUSTER_ETHREX_WINDOW_LOG2)))
    if ((windows < 4)); then
        echo "Ethereum fixture too short for this window size"
        exit 1
    fi
    if [[ ${ETHREX_LEVELS:-0} == 1 ]]; then
        run reference-1 LAMBDA_VM_CLUSTER_WINDOWS=-
        run inproc-1 LAMBDA_VM_CLUSTER_WINDOWS=- LAMBDA_VM_CLUSTER=inproc:1
        compare reference-1 inproc-1
        report reference-1
        report inproc-1
        topologies=(2 4)
    else
        topologies=(2)
    fi
    for ranges in "${topologies[@]}"; do
        cuts=$((windows / ranges))
        for ((id=2; id<ranges; id++)); do
            cuts+=",$((windows * id / ranges))"
        done
        tcp "tcp-$ranges" "$cuts" "$((ranges - 1))" 1
        if ! run "reference-$ranges" LAMBDA_VM_CLUSTER_WINDOWS="$cuts"; then
            tail -n 60 "$logs/reference-$ranges/prove.log"
            exit 1
        fi
        report "reference-$ranges"
        compare "reference-$ranges" "tcp-$ranges"
    done
    exit 0
fi

# The archives below are pinned for test_commit_4 as clang 18.1.3 assembles
# it (the assembler of the cluster's other pinned fixtures). Another assembler
# lays the program out differently and every archive moves with it: refused
# here by name, before any archive is compared.
fixture="$(cd "$(dirname "$0")/../.." && pwd)/executor/program_artifacts/asm/test_commit_4.elf"
if ! (cd "$(dirname "$fixture")" && sha256sum -c --status <<'SHA'
23f68482afc6cfd46c3cc27d168341f1138939060cf0691a996f1c76c8193687  test_commit_4.elf
SHA
); then
    echo "test_commit_4.elf is not the ELF the archives were pinned with (another assembler? the pins are clang 18.1.3's)"
    sha256sum "$fixture"
    exit 1
fi
if ! run default; then tail -n 60 "$logs/default/prove.log"; exit 1; fi
report default
(cd "$logs/default" && sha256sum -c <<'SHA'
56beef0ffc771fbfcb8cde6efe6e1f2374742733c4de6475ae10ecb5e1f807f2  base
cd803e2da37f1bbd6067598a57fd7ce6edbfc86cc0f202064ae39af69df54609  level-1
c9cf362d20aeaf56c44a2040d394ae71e6681acfac8ce59d58ee9c8ab271eef8  level-2
ce5985d600fe768bbcca021d36a0aaf69fa4e617127e883511a65d29a1fc8cb3  shipped
SHA
)
run reference-1 LAMBDA_VM_CLUSTER_WINDOWS=- || { tail -n 70 "$logs/reference-1/prove.log"; exit 1; }
run inproc-1 LAMBDA_VM_CLUSTER_WINDOWS=- LAMBDA_VM_CLUSTER=inproc:1 || { tail -n 70 "$logs/inproc-1/prove.log"; exit 1; }
grep -q 'BLOCK CLUSTER RANGE 0: cycles 0..18' "$logs/reference-1/prove.log"
grep -q 'BLOCK CLUSTER RANGE 0: cycles 0..18' "$logs/inproc-1/prove.log"
# One range runs the range builder, whose layout differs from the default
# path's; its own bytes are pinned here.
(cd "$logs/reference-1" && sha256sum -c <<'SHA'
1a9fb19a49fa827e3e05b1982a28f9bfe6cf5306fc5888ea71424adf224490a3  base
6e23137e2327ec73848648b6d9e90d1cce22574f871d45c8bb3447f891221efb  level-1
9d9ad802954e5ddf27ce8ec81f574a81e714267dc8b5c8f46ae4ace2c4db4d77  level-2
b4ad175d8a8d3be0e1b06540855db082e6a9c03093f0b69f2f80a8c65ba5a451  shipped
SHA
)
if cmp -s "$logs/default/base" "$logs/reference-1/base"; then
    echo "one range took the default path"
    exit 1
fi
compare reference-1 inproc-1
report reference-1
report inproc-1
refuses_windows empty-windows "" 'empty window list'
refuses_windows invalid-windows 1,no 'invalid window index'
refuses_windows non-increasing-windows 2,2 'invalid window ranges or CPU chunk size'

export LAMBDA_VM_TEST_CLUSTER_RANGE_FIXTURE=1
for case in '2 1' '4 1,2,4'; do
    read -r ranges cuts <<< "$case"
    run "reference-$ranges" LAMBDA_VM_CLUSTER_WINDOWS="$cuts" || {
        tail -n 70 "$logs/reference-$ranges/prove.log"
        exit 1
    }
    run "inproc-$ranges" LAMBDA_VM_CLUSTER_WINDOWS="$cuts" LAMBDA_VM_CLUSTER="inproc:$ranges" || {
        tail -n 70 "$logs/inproc-$ranges/prove.log"
        exit 1
    }
    compare "reference-$ranges" "inproc-$ranges"
    report "reference-$ranges"
    report "inproc-$ranges"
    tcp "tcp-$ranges-fixed" "$cuts" "$((ranges - 1))" 1
    compare "reference-$ranges" "tcp-$ranges-fixed"
    tcp "tcp-$ranges-random" "$cuts" "$((ranges - 1))" 0
done

# The cut after window 4 leaves the halting window with the coordinator.
grep -q 'BLOCK CLUSTER RANGE 3: cycles 16..18' "$logs/tcp-4-fixed/prove.log"
tcp wrong-index-base 1 1 1 wrong-index-base 'group [0-9]+ verification'
tcp wrong-stream-base 2,4 2 1 wrong-stream-base 'group [0-9]+ verification' 1
grep -Eq 'streamed group [1-9][0-9]* committed at' "$logs/wrong-stream-base/worker-1.log"
tcp missing-range 1 1 1 missing-range 'injected missing range'
tcp stream-count-mismatch 1 1 1 stream-count-mismatch 'streamed group count disagrees with range receipt'
tcp stream-count-cap 2,4 2 1 stream-count-cap 'groups — a block takes at most'
for fault in bitwise-increment bitwise-multiple-rows decode-increment keccak-increment; do
    tcp "$fault" 1 1 1 "$fault" 'cluster base proof failed verification: Proof\(BusImbalance\)'
done
tcp bitwise-short 1 1 1 bitwise-short 'invalid range BITWISE counts'
tcp bitwise-field-limit 1 1 1 bitwise-field-limit 'invalid range BITWISE counts'
tcp decode-unordered 1 1 1 decode-unordered 'unordered DECODE count rows'
tcp decode-out-of-range 1 1 1 decode-out-of-range 'invalid DECODE row'
export LAMBDA_VM_TEST_CLUSTER_BOUNDARY_WORDS=1
for fault in boundary-register boundary-memory boundary-drop-cycle; do
    tcp "$fault" 1,2 2 1 "$fault" 'cluster base proof failed verification: Proof\(BusImbalance\)' 1
done
unset LAMBDA_VM_TEST_CLUSTER_BOUNDARY_WORDS

export LAMBDA_VM_TEST_CLUSTER_BASE_ONLY=1
run overestimated LAMBDA_VM_CLUSTER_WINDOWS=1,10,20
grep -q 'BLOCK CLUSTER RANGE 2: cycles 0..0' "$logs/overestimated/prove.log"
grep -q 'BLOCK CLUSTER RANGE 3: cycles 16..18' "$logs/overestimated/prove.log"
report overestimated
tcp empty-worker 1,10,20 3 1
grep -q 'BLOCK CLUSTER RANGE 2: cycles 0..0' "$logs/empty-worker/worker-2.log"
cmp "$logs/overestimated/base" "$logs/empty-worker/base"
unset LAMBDA_VM_TEST_CLUSTER_BASE_ONLY
run fallback-reference
killed_worker_falls_back
