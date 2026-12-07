#!/usr/bin/env python3
"""Fits the two-stage cut model (`windows staged`, prover/src/block_whir/cluster/cut.rs `Staged`) from a
two-machine job's own stage marks, one stage at a time, and checks the cut it places against the measured sweep.

    python3 scripts/cluster_cut_fit.py --counts BLOCK=FILE [--counts BLOCK=FILE ...] \\
        [--out-weights FILE] [--out-json FILE] [--features window,keccak256,ecrec] STAGES...

COUNTS: the count pass's per-window lines of one block, as the ignored test
`block_whir::cluster::cut::tests::print_the_rule_on_named_blocks` prints them:
    CUT WINDOW <label> <i> cycles=<n> keccak=<n> keccak256=<n> ecrec=<n> ecsm=<n> memcpy=<n> sha256=<n> arith256=<n> field=<n> bn254=<n> other=<n>
BLOCK is the block's name as the stage files' ATTEMPT lines give it.

STAGES: files (or folders, read recursively) holding, for every attempt of a job, one header line and both
processes' stage lines, in any order:
    ATTEMPT <attempt> job=<tag> block=<block> cut=<c> words=<w1,w2,...>
    CLUSTER STAGE <C|W0> <attempt> <stage> t=<seconds> unix_ms=<ms> [key=value ...]
`words` names the stack words on in that attempt; the two that change a term are LAMBDA_VM_EXEC_AOT (on the
coordinator) and LAMBDA_VM_CLUSTER_PREPARED_ON_OWN_CARD. Attempts are grouped by those two and one weights set is
fitted for each group. Other header keys are read when present: `used=no` (a superseded pass) and `stalled=yes`
attempts are left out; `published=<seconds>` is the measured PUBLISHED (else the coordinator's PUBLISHED mark).
`--where KEY=REGEX` (repeatable) keeps only attempts whose header field matches, e.g. `--where job=cl33
--where 'arm=F1.*'`: fit one stack at a time.

An attempt that lacks a mark a stage needs is left out of that stage; each stage says how many it skipped.

Every time is put on the coordinator's clock by the attempt's offset, taken from the two frames whose send and
receipt both machines mark (range-ready one way, Bind the other), as half the difference of their apparent
flights. Then, for each attempt with cut c of a block of n windows:
    worker_before        W streamed-commits-done            = fixed + sum over windows 0..c
    coordinator_before   C streamed-commits-done            = fixed + prefix * c + sum over windows c..n
    counts_flight        C range-counts-received-W0 - the worker's last streamed commit (median)
    worker_tail          W receipts-sent - the worker's last streamed commit (median)
    coordinator_tail     C bind-sent-W0 - C streamed-commits-done, low envelope (10th percentile)
    globals              C bind-sent-W0 - C range-counts-received-W0, low envelope (10th percentile)
    worker_after         W leaf-prove-end - C bind-sent-W0  = fixed + sum over windows 0..c
    leaf_flight          the worker's leg ready in the join - W leaf-prove-end (median)
    coordinator_after    the coordinator's leg ready - C bind-sent-W0 = fixed + sum over windows c..n
A leg is ready at C's join-leg-ready-<leaf> (the worker's leaf 0, the coordinator's leaf 1 on two machines;
--worker-leg / --coordinator-leg to name others). Each sum is a non-negative least-squares fit over the chosen
features (a window's share of a full window's cycles, and its keccak-256 calls and signature recoveries); a
stage's residuals are printed so a stage the model does not explain shows. Times are integer microseconds.

The check: for each block, the measured median PUBLISHED at each cut tried, the model's join start at each cut,
the model's cut, and the measured best; then the same with the block left out of the fit.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys

STAGE = re.compile(r"CLUSTER STAGE (\S+) ([0-9a-f]{32}) (\S+) t=([0-9.]+)")
ATTEMPT = re.compile(r"^ATTEMPT ([0-9a-f]{32}) (.*)$")
WINDOW = re.compile(r"CUT WINDOW \S+ (\d+) (.*)$")
STACK_WORDS = ("LAMBDA_VM_EXEC_AOT", "LAMBDA_VM_CLUSTER_PREPARED_ON_OWN_CARD")
FEATURES = ("window", "keccak", "keccak256", "ecrec", "ecsm", "memcpy", "sha256", "arith256", "field", "bn254")


def fields(text):
    return dict(word.split("=", 1) for word in text.split() if "=" in word)


def read_counts(path):
    windows = {}
    with open(path) as f:
        for line in f:
            m = WINDOW.search(line)
            if m:
                windows[int(m.group(1))] = {k: int(v) for k, v in fields(m.group(2)).items()}
    if not windows or sorted(windows) != list(range(len(windows))):
        sys.exit(f"{path}: no complete CUT WINDOW list")
    full = max(w["cycles"] for w in windows.values())
    rows = []
    for i in range(len(windows)):
        w = windows[i]
        row = {"window": w["cycles"] / full}
        for k in FEATURES[1:]:
            row[k] = w.get(k, 0)
        rows.append(row)
    return rows


def files(paths):
    for path in paths:
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                for name in sorted(names):
                    yield os.path.join(root, name)
        else:
            yield path


def read_attempts(paths):
    attempts = {}
    for path in files(paths):
        with open(path, errors="replace") as f:
            for line in f:
                m = ATTEMPT.search(line.strip())
                if m:
                    attempts.setdefault(m.group(1), {"stages": {"C": {}, "W0": {}}})["head"] = fields(m.group(2))
                    continue
                m = STAGE.search(line)
                if m:
                    role, attempt, stage, t = m.groups()
                    a = attempts.setdefault(attempt, {"stages": {"C": {}, "W0": {}}})
                    a["stages"].setdefault(role, {}).setdefault(stage, float(t))
    return {k: v for k, v in attempts.items() if "head" in v}


def offset(c, w):
    """The worker's clock to the coordinator's: C = W + offset."""
    need = (("C", "range-ready-received-W0"), ("W0", "range-ready-sent"), ("W0", "bind-received"), ("C", "bind-sent-W0"))
    if any(stage not in (c if role == "C" else w) for role, stage in need):
        return None
    there = c["range-ready-received-W0"] - w["range-ready-sent"]
    back = w["bind-received"] - c["bind-sent-W0"]
    return (there - back) / 2


def sums(rows, a, b, features):
    return [sum(r[k] for r in rows[a:b]) for k in features]


def nnls(xs, ys):
    """Least squares with every coefficient at least 0: drop a negative one and fit again."""
    active = list(range(len(xs[0])))
    while True:
        k = len(active)
        a = [[sum(x[i] * x[j] for x in xs) for j in active] for i in active]
        v = [sum(x[i] * y for x, y in zip(xs, ys)) for i in active]
        coef = solve(a, v)
        if coef is None:
            active.pop()
            continue
        negative = [i for i, c in zip(active, coef) if c < 0]
        if not negative:
            out = [0.0] * len(xs[0])
            for i, c in zip(active, coef):
                out[i] = c
            return out
        active.remove(negative[-1])
        if not active:
            return [0.0] * len(xs[0])


def solve(a, v):
    n = len(a)
    m = [row[:] + [v[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-9:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col])]
    return [m[i][n] / m[i][i] for i in range(n)]


def residual_line(name, xs, ys, coef):
    res = [y - sum(c * x for c, x in zip(coef, row)) for row, y in zip(xs, ys)]
    rms = math.sqrt(sum(r * r for r in res) / len(res)) if res else 0.0
    worst = max((abs(r) for r in res), default=0.0)
    return f"  {name:<20} n={len(ys):<4} rms={rms * 1e3:8.1f} ms  worst={worst * 1e3:8.1f} ms"


def percentile(values, p):
    values = sorted(values)
    if not values:
        return 0.0
    return values[min(len(values) - 1, int(p * len(values)))]


def us(seconds):
    return max(0, int(round(seconds * 1e6)))


def form(coef, features):
    out = {"fixed": us(coef[0])}
    for k, c in zip(features, coef[1:]):
        out[k] = us(c)
    return out


def observations(attempts, blocks, args):
    rows = []
    left_out = {}
    wheres = [w.split("=", 1) for w in args.where]
    for attempt, a in sorted(attempts.items()):
        head, c_marks, w_marks = a["head"], a["stages"]["C"], a["stages"]["W0"]
        block = head.get("block")
        if any(not re.fullmatch(rx, head.get(key, "")) for key, rx in wheres):
            continue
        why = None
        if block not in blocks:
            why = "no counts for its block"
        elif "cut" not in head:
            why = "no cut"
        elif head.get("used") == "no":
            why = "superseded (used=no)"
        elif head.get("stalled") == "yes":
            why = "stalled"
        if why:
            left_out[why] = left_out.get(why, 0) + 1
            continue
        theta = offset(c_marks, w_marks)
        if theta is None:
            left_out["no clock offset (missing frame marks)"] = left_out.get("no clock offset (missing frame marks)", 0) + 1
            continue
        w = {k: v + theta for k, v in w_marks.items()}
        words = set(filter(None, head.get("words", "").split(",")))
        published = float(head["published"]) if head.get("published") else c_marks.get("PUBLISHED")
        rows.append({
            "attempt": attempt, "job": head.get("job", "?"), "block": block, "cut": int(head["cut"]),
            "stack": tuple(word in words for word in STACK_WORDS), "c": c_marks, "w": w, "published": published,
        })
    for why, count in sorted(left_out.items()):
        print(f"LEFT OUT {count} attempts: {why}")
    return rows


def fit(obs, blocks, features):
    """One weights set from observations of one stack; residual lines."""
    report, weights = [], {}

    def regress(name, picks, coordinator_side, prefix=False, target=None):
        xs, ys, ids = [], [], []
        for o in obs:
            y = target(o)
            if y is None:
                continue
            ids.append((o["attempt"], o["block"], o["cut"]))
            n, cut = len(blocks[o["block"]]), o["cut"]
            a, b = (cut, n) if coordinator_side else (0, cut)
            x = [1.0] + sums(blocks[o["block"]], a, b, features)
            if prefix:
                x.append(cut)
            xs.append(x)
            ys.append(y)
        skipped = len(obs) - len(ys)
        if len(ys) < len(xs[0] if xs else [0, 0]):
            report.append(f"  {name:<20} too few observations ({len(ys)}; {skipped} lacked a mark)")
            return None
        coef = nnls(xs, ys)
        if ARGS.drop_outliers:
            # A point off the fit by more than K robust deviations (1.4826 MAD) is left out and the stage refitted;
            # the attempts dropped are named.
            res = [y - sum(c * x for c, x in zip(coef, row)) for row, y in zip(xs, ys)]
            mad = statistics.median(abs(r - statistics.median(res)) for r in res) * 1.4826
            keep = [i for i, r in enumerate(res) if mad == 0 or abs(r) <= ARGS.drop_outliers * mad]
            if len(keep) < len(ys):
                dropped = [i for i in range(len(ys)) if i not in keep]
                report.append(f"  {name:<20} dropped {len(dropped)} outlier(s): " + ", ".join(
                    f"{ids[i][0][:8]} (block {ids[i][1]}, cut {ids[i][2]}, off {res[i] * 1e3:+.0f} ms)" for i in dropped))
                xs, ys, ids = [xs[i] for i in keep], [ys[i] for i in keep], [ids[i] for i in keep]
                coef = nnls(xs, ys)
        report.append(residual_line(name, xs, ys, coef) + (f"  ({skipped} skipped: a mark missing)" if skipped else ""))
        return coef

    get = lambda d, k: d.get(k)
    # The prefix a window, measured: the coordinator's execute-prefix-done after its execute-start, over its cut.
    per_window = [
        (o["c"]["execute-prefix-done"] - o["c"]["execute-start"]) / o["cut"]
        for o in obs
        if o["cut"] > 0 and "execute-prefix-done" in o["c"] and "execute-start" in o["c"]
    ]
    prefix = statistics.median(per_window) if per_window else None
    if prefix is not None:
        dev = math.sqrt(sum((v - prefix) ** 2 for v in per_window) / len(per_window))
        report.append(f"  {'prefix':<20} n={len(per_window):<4} median={prefix * 1e3:8.3f} ms a window  spread={dev * 1e3:8.3f} ms")
    wb = regress("worker_before", None, False, target=lambda o: get(o["w"], "streamed-commits-done"))
    if prefix is None:
        # No prefix marks: fitted with the rest (it is only separable across blocks of other lengths).
        cb = regress("coordinator_before", None, True, prefix=True, target=lambda o: get(o["c"], "streamed-commits-done"))
        prefix = cb[-1] if cb is not None else None
        cb = cb[:-1] if cb is not None else None
    else:
        cb = regress(
            "coordinator_before", None, True,
            target=lambda o: None if "streamed-commits-done" not in o["c"] else o["c"]["streamed-commits-done"] - prefix * o["cut"],
        )
    if wb is None or cb is None:
        return None, report
    weights["worker_before"] = form(wb, features)
    weights["coordinator_before"] = form(cb, features)
    weights["prefix"] = us(prefix)

    def spread(name, values, how):
        skipped = sum(v is None for v in values)
        values = [v for v in values if v is not None]
        value = statistics.median(values) if how == "median" else percentile(values, 0.1)
        if values:
            dev = math.sqrt(sum((v - value) ** 2 for v in values) / len(values))
            report.append(f"  {name:<20} n={len(values):<4} {how}={value * 1e3:8.1f} ms  spread={dev * 1e3:8.1f} ms"
                          + (f"  ({skipped} skipped: a mark missing)" if skipped else ""))
        return us(value)

    def diff(o, x, y):
        a, b = x(o), y(o)
        return None if a is None or b is None else a - b

    c_done = lambda o: get(o["c"], "streamed-commits-done")
    w_done = lambda o: get(o["w"], "streamed-commits-done")
    bind = lambda o: get(o["c"], "bind-sent-W0")
    counts_in = lambda o: get(o["c"], "range-counts-received-W0")
    weights["counts_flight"] = spread("counts_flight", [diff(o, counts_in, w_done) for o in obs], "median")
    weights["worker_tail"] = spread("worker_tail", [diff(o, lambda o: get(o["w"], "receipts-sent"), w_done) for o in obs], "median")
    weights["coordinator_tail"] = spread("coordinator_tail", [diff(o, bind, c_done) for o in obs], "low")
    weights["globals"] = spread("globals", [diff(o, bind, counts_in) for o in obs], "low")
    leaf_end = lambda o: get(o["w"], "leaf-prove-end")
    wa = regress("worker_after", None, False, target=lambda o: diff(o, leaf_end, bind))
    ca = regress("coordinator_after", None, True, target=lambda o: diff(o, lambda o: get(o["c"], ARGS.coordinator_leg), bind))
    if wa is None or ca is None:
        return None, report
    weights["worker_after"] = form(wa, features)
    weights["coordinator_after"] = form(ca, features)
    weights["leaf_flight"] = spread("leaf_flight", [diff(o, lambda o: get(o["c"], ARGS.worker_leg), leaf_end) for o in obs], "median")
    # The whole model against each attempt: Bind, and the join's start (the later leg).
    for name, mark, model in (
        ("model: Bind", lambda o: get(o["c"], "bind-sent-W0"), bind_time),
        ("model: join start", lambda o: max_of(get(o["c"], ARGS.worker_leg), get(o["c"], ARGS.coordinator_leg)), None),
    ):
        res = []
        for o in obs:
            y = mark(o)
            if y is None:
                continue
            rows = blocks[o["block"]]
            predicted = (bind_time(weights, rows, o["cut"], features) if model else join_start(weights, rows, o["cut"], features))
            res.append(y - predicted)
        if res:
            rms = math.sqrt(sum(r * r for r in res) / len(res))
            bias = statistics.median(res)
            report.append(f"  {name:<20} n={len(res):<4} rms={rms * 1e3:8.1f} ms  median offset={bias * 1e3:8.1f} ms")
    return weights, report


def max_of(a, b):
    return None if a is None or b is None else max(a, b)


def bind_time(weights, rows, cut, features):
    """The model's Bind at `cut` (seconds, the coordinator's clock)."""
    n = len(rows)

    def total(f, a, b):
        return f["fixed"] + sum(f.get(k, 0) * s for k, s in zip(features, sums(rows, a, b, features)))

    w_done = total(weights["worker_before"], 0, cut)
    c_done = total(weights["coordinator_before"], cut, n) + weights["prefix"] * cut
    return max(c_done + weights["coordinator_tail"], w_done + weights["counts_flight"] + weights["globals"],
               w_done + weights["worker_tail"]) / 1e6


def join_start(weights, rows, cut, features):
    """The model's join start at `cut` (seconds), as cut.rs computes it (its per-window 1 us left out)."""
    n = len(rows)

    def total(f, a, b):
        return f["fixed"] + sum(f.get(k, 0) * s for k, s in zip(features, sums(rows, a, b, features)))

    bind = bind_time(weights, rows, cut, features) * 1e6
    legs = max(total(weights["worker_after"], 0, cut) + weights["leaf_flight"], total(weights["coordinator_after"], cut, n))
    return (bind + legs) / 1e6


def check(weights, obs, blocks, features, floor=16):
    lines = []
    for block in sorted({o["block"] for o in obs}):
        rows = blocks[block]
        n = len(rows)
        published = {}
        for o in obs:
            if o["block"] == block and o["published"] is not None:
                published.setdefault(o["cut"], []).append(o["published"])
        lowest = floor if n > 2 * floor else 1
        model = {c: join_start(weights, rows, c, features) for c in range(lowest, n)}
        cut = min(model, key=lambda c: (model[c], c))
        measured = {c: statistics.median(v) for c, v in published.items()}
        best = min(measured, key=measured.get) if measured else None
        # The join's prove and the file after it: one offset a block, so the model's curve reads in PUBLISHED.
        tail = statistics.median([measured[c] - model[c] for c in measured if c in model]) if measured else 0.0
        lines.append(f"  block {block}: model cut {cut}; measured best {best}; join start to PUBLISHED {tail:.3f} s")
        for c in sorted(set(measured) | {cut}):
            got = f"{measured[c]:7.3f} s (n={len(published[c])})" if c in measured else "   not run       "
            lines.append(f"    cut {c:>4}: PUBLISHED {got}  model {model[c] + tail:7.3f} s")
        if best is not None and cut in measured:
            gap = measured[cut] - measured[best]
            lines.append(f"    the model's cut against the best: {gap:+.3f} s "
                         f"({'within' if gap <= ARGS.tolerance else 'MISSES'} {ARGS.tolerance:.2f} s)")
        elif best is not None:
            lines.append(f"    the model's cut {cut} was not run: no PUBLISHED to compare")
    return lines


def main():
    global ARGS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--counts", action="append", default=[], metavar="BLOCK=FILE")
    p.add_argument("--features", default="window,keccak256,ecrec")
    p.add_argument("--worker-leg", default="join-leg-ready-0")
    p.add_argument("--coordinator-leg", default="join-leg-ready-1")
    p.add_argument("--where", action="append", default=[], metavar="KEY=REGEX")
    p.add_argument("--tolerance", type=float, default=0.08, help="seconds the model's cut may lose to the best")
    p.add_argument("--drop-outliers", type=float, default=0.0, metavar="K",
                   help="leave out of a stage's regression a point off its fit by more than K robust deviations")
    p.add_argument("--out-weights")
    p.add_argument("--out-json")
    p.add_argument("stages", nargs="+")
    ARGS = args = p.parse_args()
    features = [f for f in args.features.split(",") if f]
    unknown = set(features) - set(FEATURES)
    if unknown:
        sys.exit(f"unknown features {sorted(unknown)}")
    blocks = {}
    for spec in args.counts:
        block, path = spec.split("=", 1)
        blocks[block] = read_counts(path)
    obs = observations(read_attempts(args.stages), blocks, args)
    if not obs:
        sys.exit("no attempt with a header, a known block and both machines' frames")
    records = []
    for stack in sorted({o["stack"] for o in obs}):
        group = [o for o in obs if o["stack"] == stack]
        jobs = sorted({o["job"] for o in group})
        name = f"fit-{'-'.join(jobs)}-aot{int(stack[0])}-card{int(stack[1])}"[:64]
        print(f"STACK translated={int(stack[0])} prepared-on-card={int(stack[1])}: {len(group)} attempts, jobs {jobs}")
        weights, report = fit(group, blocks, features)
        print("\n".join(report))
        if weights is None:
            continue
        weights = {"id": name, "stack": {"coordinator_translated": stack[0], "prepared_on_card": stack[1]}, **weights}
        if weights["prefix"] > weights["coordinator_before"].get("window", 0):
            print(f"  the fitted prefix ({weights['prefix']} us) exceeds the traced window: cut.rs refuses these weights")
        print("CHECK (fitted on every block)")
        print("\n".join(check(weights, group, blocks, features)))
        for block in sorted(set(blocks) - {o["block"] for o in group}):
            rows = blocks[block]
            lowest = 16 if len(rows) > 32 else 1
            model = {c: join_start(weights, rows, c, features) for c in range(lowest, len(rows))}
            cut = min(model, key=lambda c: (model[c], c))
            curve = "  ".join(f"{c}:{model[c]:.3f}" for c in sorted(model))
            print(f"  block {block} (no attempt of this stack): model cut {cut} of {len(rows)} windows; join start a cut {curve}")
        for held in sorted({o["block"] for o in group}):
            rest = [o for o in group if o["block"] != held]
            if not rest:
                continue
            w_rest, _ = fit(rest, blocks, features)
            if w_rest is None:
                print(f"CHECK block {held} held out: too few observations without it")
                continue
            w_rest = {**weights, **w_rest}
            print(f"CHECK block {held} held out of the fit")
            print("\n".join(line for line in check(w_rest, [o for o in group if o["block"] == held], blocks, features)))
        records.append({"jobs": jobs, "attempts": len(group), "features": features, "weights": weights})
        print("RUST")
        print(rust_literal(weights))
        if args.out_weights:
            path = args.out_weights if len(records) == 1 else f"{args.out_weights}.{len(records)}"
            with open(path, "w") as f:
                f.write(weights_text(weights))
            print(f"weights written to {path}")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(records, f, indent=1)


FORMS = ("worker_before", "coordinator_before", "worker_after", "coordinator_after")
SCALARS = ("prefix", "counts_flight", "globals", "coordinator_tail", "worker_tail", "leaf_flight")


def weights_text(w):
    """The file `cut-weights` names (cut.rs `Staged::from_text`)."""
    lines = [f"id {w['id']}", f"stack.coordinator_translated {int(w['stack']['coordinator_translated'])}",
             f"stack.prepared_on_card {int(w['stack']['prepared_on_card'])}"]
    for name in FORMS:
        for term in ("fixed",) + FEATURES:
            lines.append(f"{name}.{term} {w[name].get(term, 0)}")
    lines += [f"{k} {w[k]}" for k in SCALARS]
    return "\n".join(lines) + "\n"


def rust_literal(w):
    def f(x):
        terms = ", ".join(f"{k}: {x.get(k, 0)}" for k in ("fixed",) + FEATURES)
        return f"Form {{ {terms} }}"
    return (
        "Staged {\n"
        f"    id: \"{w['id']}\".into(),\n"
        f"    stack: Stack {{ coordinator_translated: {str(w['stack']['coordinator_translated']).lower()}, "
        f"prepared_on_card: {str(w['stack']['prepared_on_card']).lower()} }},\n"
        + "".join(f"    {name}: {f(w[name])},\n" for name in FORMS)
        + "".join(f"    {k}: {w[k]},\n" for k in SCALARS)
        + "}"
    )


ARGS = None

if __name__ == "__main__":
    main()
