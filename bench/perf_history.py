#!/usr/bin/env python3
"""Performance history: docs/perf/history.csv and the page made from it.

    perf_history.py record LOG [--lab A] [--commit C] [--date D] [--replace]
    perf_history.py add --engine E --commit C --date D --case CASE --metric M --value V
                        --method TEXT --source TEXT [--precision P] [--unit U]
    perf_history.py report

record reads a bench/ab.sh log, takes the median over its rounds of each
case's numbers for one of its builds (--lab, A by default), the way ab.sh's
summary does, leaving out runs that started next to another /dev/kfd user,
and appends one row per number to docs/perf/history.csv. The build's version
comes from the log's "# A = BIN (version)" line; older logs need --commit.
The gr00t-sonic set is left out: GR00T N1.7's GEAR-SONIC checkpoint keeps its
numbers in docs/gr00t-sonic.md. A bench/vlacpp.sh log gives vla.cpp's rows
instead (engines vla.cpp-cpu and vla.cpp-rocm, the vla.cpp commit from its
header): each case's mean and phases, medians over the rounds; a case with
split runs (SmolVLA's prefix / denoise) takes its CPU phases from those. A number
already in the file (same date, engine, commit, case, precision and metric) is
refused unless --replace.

add appends one number measured some other way, such as a LIBERO success
count.

report writes docs/perf/history.md: the sessions, then for each model the
end-to-end p50 of every workload per session with the change from the
previous one, vla.cpp's CPU and ROCm numbers, and the phase split.

Every case of bench/ab.sh's generic sets has a row in CASES; a new case needs
one there too.
"""

import argparse
import csv
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "docs/perf/history.csv"
MD = ROOT / "docs/perf/history.md"
FIELDS = ["date", "engine", "commit", "version", "model", "case", "cameras", "tokens", "steps",
          "actions", "precision", "metric", "value", "unit", "method", "rocm", "source"]
MODELS = ["SmolVLA", "pi0.5", "GR00T N1.7", "VLA-JEPA", "TurboVLA", "VLA-Adapter",
          "Xiaomi-Robotics-0", "Xiaomi-Robotics-1", "LingBot-VA", "LingBot-VLA-V2", "X-VLA"]

# case: model, cameras, token ids fed to vla-hip, flow steps, actions
CASES = {
    "smol_1v": ("SmolVLA", 1, 6, 10, 50),
    "smol_2v": ("SmolVLA", 2, 11, 10, 50),
    "smol_3v": ("SmolVLA", 3, 48, 10, 50),
    "pi05_10x50": ("pi0.5", 2, 50, 10, 50),
    "pi05_10x10": ("pi0.5", 2, 50, 10, 10),
    "pi05_t13_10x10": ("pi0.5", 2, 13, 10, 10),
    "pi05_t62_10x10": ("pi0.5", 2, 62, 10, 10),
    "pi05_t144_10x10": ("pi0.5", 2, 144, 10, 10),
    "pi05_t144_10x50": ("pi0.5", 2, 144, 10, 50),
    "pi05_t200_10x10": ("pi0.5", 2, 200, 10, 10),
    "pi05_3v_t200_10x50": ("pi0.5", 3, 200, 10, 50),
    "pi05_5s_10x10": ("pi0.5", 2, 50, 5, 10),
    "pi05_t144_5s_10x10": ("pi0.5", 2, 144, 5, 10),
    "gr00t_2v": ("GR00T N1.7", 2, 148, 4, 40),
    "gr00t_1v": ("GR00T N1.7", 1, 82, 4, 40),
    "vlajepa_2v": ("VLA-JEPA", 2, 226, 4, 7),
    "vlajepa_1v": ("VLA-JEPA", 1, 160, 4, 7),
    "turbovla_2v": ("TurboVLA", 2, 8, 1, 12),
    "vla_adapter_2v": ("VLA-Adapter", 2, 48, 1, 8),
    "vla_adapter_1v": ("VLA-Adapter", 1, 48, 1, 8),
    "xr0_2v": ("Xiaomi-Robotics-0", 2, 148, 5, 30),
    "xr1_3v": ("Xiaomi-Robotics-1", 3, 257, 5, 10),
    # LingBot-VLA-V2: 12 prompt ids (226 prefix rows with 3 x 66 image and 16 query rows)
    "lingbot_vla2_3v": ("LingBot-VLA-V2", 3, 12, 10, 50),
    # X-VLA: 50 prompt ids (padded; 100 encoder rows with view 0's 50 image tokens)
    "xvla_2v": ("X-VLA", 2, 50, 10, 30),
    # LingBot-VA: 2 views, 128 video tokens per chunk, 20 video steps, 16 action tokens
    "lingbot_2v": ("LingBot-VA", 2, 128, 20, 16),
}


def rel(p):
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def describe(commit):
    return git("describe", "--tags", "--always", commit) or commit


def commit_of(ref):
    """Short hash of the commit a ref names (an annotated tag's own hash is not one); ref if this repo lacks it."""
    return git("rev-parse", "--verify", "-q", "--short", f"{ref}^{{commit}}") or ref


def case_info(name):
    """(base case, precision, phases?) of an ab.sh case name; KeyError for an unknown one."""
    phases = name.endswith("_phase")
    base = name[:-len("_phase")] if phases else name
    i8 = base.endswith("_i8")
    base = base[:-len("_i8")] if i8 else base
    if base not in CASES:
        raise KeyError(name)
    return base, "int8" if i8 else "bf16", phases


def row(**kw):
    base = kw.pop("base")
    model, cams, toks, steps, acts = CASES[base]
    return {"model": model, "case": base, "cameras": cams, "tokens": toks, "steps": steps, "actions": acts, **kw}


def load():
    if not CSV.exists():
        return []
    with open(CSV, newline="") as f:
        return list(csv.DictReader(f))


def save(rows):
    metrics = ["p50", "p95", "mean", "min", "vision", "prefix", "denoise", "prefix+denoise"]
    rows = sorted(rows, key=lambda r: (r["date"], r["engine"] != "vla-hip", r["engine"], MODELS.index(r["model"]),
                                       list(CASES).index(r["case"]), r["precision"],
                                       metrics.index(r["metric"]) if r["metric"] in metrics else 99, r["metric"]))
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(r):
    return r["date"], r["engine"], r["commit"], r["case"], r["precision"], r["metric"]


def merge(new, replace):
    rows = load()
    keys = {key(r) for r in new}
    clash = [r for r in rows if key(r) in keys]
    if clash and not replace:
        sys.exit(f"{len(clash)} rows of this session are in {CSV.name} already; --replace to overwrite them")
    rows = [r for r in rows if r not in clash] + new
    save(rows)
    return len(new)


VLACPP = {"cpu": "vla.cpp-cpu", "rocm": "vla.cpp-rocm", "split": "vla.cpp-cpu"}


def record_vlacpp(a, text, head, date, idle, rocm):
    commit = a.commit or next((m.group(1) for l in head if (m := re.match(r"# vla\.cpp = (\S+)", l))), None)
    if not commit or commit == "unknown":
        sys.exit("no vla.cpp commit in the log's header; pass --commit")
    threads = next((m.group(1) for l in head if (m := re.match(r"# cpu backend = CPU \((\d+) threads\)", l))), None)
    runs = {}
    for l in text:
        m = re.match(r"^(\S+) (cpu|rocm|split) r\d+ (.*)$", l)
        if m and (vals := {k: float(v) for k, v in
                           re.findall(r"\b(mean|vision|inference|prefill|denoise)=([0-9.]+)", m.group(3))}):
            runs.setdefault((m.group(1), m.group(2)), []).append(vals)
    new = []
    split_cases = {name for name, eng in runs if eng == "split"}
    for (name, eng), rs in runs.items():
        try:
            base, prec, _ = case_info(name)
        except KeyError:
            sys.exit(f"case {name} is not in CASES of {Path(__file__).name}; add it")
        if eng == "split":
            metrics = {"vision": "vision", "prefix": "prefill", "denoise": "denoise"}
            how = "vla-oracle --bench 5, VLA_TIMING_SPLIT=1, vla.cpp with tools/vla.cpp-timing-split.patch"
        elif eng == "cpu" and name in split_cases:
            # the phases come from the split runs, one process for all three
            metrics = {"mean": "mean"}
            how = f"vla-oracle --bench 5, CPU engine, {threads or '?'} threads"
        else:
            # vla.cpp prints vision=0.00 and no phases for a model whose phases it does not time
            # (TurboVLA): such a run gives its mean only, not a zero vision time
            timed = any(r.get("vision", 0.0) > 0 for r in rs)
            split = timed and all("prefill" in r and "denoise" in r for r in rs)
            metrics = {"mean": "mean"} if not timed else {"mean": "mean", "vision": "vision",
                       **({"prefix": "prefill", "denoise": "denoise"} if split else {"prefix+denoise": "inference"})}
            how = (f"vla-oracle --bench 5, CPU engine, {threads or '?'} threads" if eng == "cpu" else
                   "vla-oracle --bench 20, ROCm/HIP backend")
        method = f"bench/vlacpp.sh: {how}, mean; median of {len(rs)} runs, {idle} s idle before each"
        for k, src in metrics.items():
            if xs := [r[src] for r in rs if src in r]:
                new.append(row(base=base, date=date, engine=VLACPP[eng], commit=commit, version=commit,
                               precision=prec, metric=k, value=f"{st.median(xs):.1f}", unit="ms", method=method,
                               rocm=rocm, source=str(rel(Path(a.log).resolve()))))
    n = merge(new, a.replace)
    print(f"{rel(CSV)}: {n} rows from {a.log} ({date}, vla.cpp {commit})")


def cmd_record(a):
    text = Path(a.log).read_text().splitlines()
    head = [l for l in text if l.startswith("#")]
    date = a.date or next((m.group(1) for l in head if (m := re.search(r"(\d{4}-\d{2}-\d{2})T", l))), None)
    if not date:
        sys.exit("no date in the log's header; pass --date")
    idle = next((m.group(1) for l in head if (m := re.search(r"idle[= ](\d+) ?s", l))), "?")
    rocm = a.rocm or next((m.group(1) for l in head if (m := re.search(r"\brocm=(\S+)", l))), "")
    if any(l.startswith("# bench/vlacpp.sh") for l in head):
        return record_vlacpp(a, text, head, date, idle, rocm)
    version = next((m.group(1) for l in head if (m := re.match(rf"# {a.lab} = \S+ \((\S+)\)", l))), None)
    if a.commit:
        commit, version = commit_of(a.commit), describe(a.commit)
    elif version and version != "unknown":
        m = re.search(r"-g([0-9a-f]+)", version)
        commit = commit_of(m.group(1) if m else version.removesuffix("-dirty"))
    else:
        sys.exit(f"no version for build {a.lab} in the log's header; pass --commit")
    if version.endswith("-dirty"):
        print(f"warning: build {a.lab} came from a tree with uncommitted changes ({version})", file=sys.stderr)
    runs, rounds, busy = {}, 0, 0
    for l in text:
        m = re.match(r"^(\S+) ([AB]) r(\d+) (.*)$", l)
        if not m or m.group(2) != a.lab:
            continue
        rounds = max(rounds, int(m.group(3)))
        if "kfd busy" in m.group(4):
            busy += 1
            continue
        vals = {k: float(v) for k, v in re.findall(r"\b(p50|p95|vision|prefix|denoise)=([0-9.]+)", m.group(4))}
        if vals:
            runs.setdefault(m.group(1), []).append(vals)
    new, skipped = [], []
    for name, rs in runs.items():
        if name.startswith("sonic"):
            continue
        try:
            base, prec, phases = case_info(name)
        except KeyError:
            sys.exit(f"case {name} is not in CASES of {Path(__file__).name}; add it")
        pi05 = base.startswith("pi05")
        how = ("eager, 20 calls, events at the phase boundaries" if phases else
               "eager, 50 calls" if pi05 else
               "lingbot-hip, predict + cache update, 10 chunks timed after 15 that fill the KV cache"
               if base.startswith("lingbot_2v") else "HIP graph, 30 replays")
        method = f"bench/ab.sh: {how}; median of {len(rs)} runs, {idle} s idle before each"
        for k in (["vision", "prefix", "denoise"] if phases else ["p50", "p95"]):
            xs = [r[k] for r in rs if k in r]
            if not xs:
                skipped.append(f"{name}:{k}")
                continue
            new.append(row(base=base, date=date, engine="vla-hip", commit=commit, version=version, precision=prec,
                           metric=k, value=f"{st.median(xs):.2f}", unit="ms", method=method, rocm=rocm,
                           source=str(rel(Path(a.log).resolve()))))
    if busy:
        print(f"note: left out {busy} run(s) that started next to another /dev/kfd user", file=sys.stderr)
    if skipped:
        print(f"note: no value for {', '.join(skipped)}", file=sys.stderr)
    n = merge(new, a.replace)
    print(f"{rel(CSV)}: {n} rows from {a.log} ({date}, {version}, {rounds} rounds)")


def cmd_add(a):
    base, prec, _ = case_info(a.case)
    hip = a.engine == "vla-hip"
    r = row(base=base, date=a.date, engine=a.engine, commit=commit_of(a.commit) if hip else a.commit,
            version=describe(a.commit) if hip else a.commit, precision=a.precision or prec,
            metric=a.metric, value=a.value, unit=a.unit, method=a.method, rocm=a.rocm, source=a.source)
    merge([r], a.replace)
    print(f"{rel(CSV)}: {a.engine} {a.case} {a.metric} {a.value} {a.unit} ({a.date})")


def workload(model, r):
    cams = int(r["cameras"])
    if model == "SmolVLA":
        what = f"{cams} camera{'s' * (cams > 1)}, prompt padded to 48"
    elif model == "pi0.5":
        what = f"{cams} image slots, {r['tokens']} tokens"
    else:
        what = f"{cams} view{'s' * (cams > 1)}, {r['tokens']} tokens"
    return f"{what}, {r['steps']} steps x {r['actions']}"


def cmd_report(a):
    rows = load()
    hip = [r for r in rows if r["engine"] == "vla-hip"]
    sessions = sorted({(r["date"], r["version"]) for r in hip})
    label = {s: f"{s[0]} {s[1]}" for s in sessions}
    out = ["# Performance history", "",
           "Generated by `bench/perf_history.py report` from [history.csv](history.csv) (one row per "
           "number); do not edit by hand. `bench/perf_history.py record` adds a `bench/ab.sh` session, "
           "`add` a number measured otherwise. Other platforms' numbers are in [external.csv](external.csv); "
           "the dated reports (`vla-hip-performance-<date>`) are snapshots of the same data.", "",
           "Times in ms. vla-hip: HIP graph p50 (pi0.5: eager, it has no graph path), median of the "
           "session's runs; token counts are the ids fed to vla-hip (SmolVLA pads its prompt to 48).", "",
           "## Sessions", "", "| date | build | ROCm | runs | source |", "|------|-------|------|------|--------|"]
    for s in sessions:
        rs = [r for r in hip if (r["date"], r["version"]) == s]
        m = re.search(r"median of (\d+) runs", rs[0]["method"])
        out.append(f"| {s[0]} | `{s[1]}` | {rs[0]['rocm'] or '?'} | {m.group(1) if m else '?'} | "
                   f"{', '.join(sorted({'`' + r['source'] + '`' for r in rs}))} |")
    for model in MODELS:
        mrows = [r for r in rows if r["model"] == model]
        if not mrows:
            continue
        out += ["", f"## {model}", ""]
        e2e = [r for r in mrows if r["engine"] == "vla-hip" and r["metric"] == "p50"]
        keys = sorted({(r["case"], r["precision"]) for r in e2e}, key=lambda k: (list(CASES).index(k[0]), k[1]))
        ss = [s for s in sessions if any((r["date"], r["version"]) == s for r in e2e)]
        out.append("| workload | precision | " + " | ".join(label[s] for s in ss) + " | change |")
        out.append("|----------|-----------|" + "------:|" * len(ss) + "-------:|")
        for case, prec in keys:
            vals = {(r["date"], r["version"]): float(r["value"]) for r in e2e if (r["case"], r["precision"]) == (case, prec)}
            seq = [vals.get(s) for s in ss]
            have = [v for v in seq if v is not None]
            chg = f"{100 * (have[-1] / have[-2] - 1):+.1f}%" if len(have) > 1 else ""
            r0 = next(r for r in e2e if r["case"] == case)
            out.append(f"| {workload(model, r0)} | {prec} | " +
                       " | ".join(f"{v:.2f}" if v is not None else "" for v in seq) + f" | {chg} |")
        ext = [r for r in mrows if r["engine"] != "vla-hip"]
        if ext:
            out += ["", "vla.cpp on the same inputs, its CPU engine and its ROCm/HIP backend:", "",
                    "| workload | engine | metric | value | date | vla.cpp | method |",
                    "|----------|--------|--------|------:|------|---------|--------|"]
            order = ["mean", "min", "vision", "prefix", "denoise", "prefix+denoise"]
            name = {"vla.cpp-cpu": "CPU", "vla.cpp-rocm": "ROCm"}
            for r in sorted(ext, key=lambda r: (list(CASES).index(r["case"]), r["engine"], r["date"],
                                                order.index(r["metric"]) if r["metric"] in order else 99)):
                out.append(f"| {workload(model, r)} | {name.get(r['engine'], r['engine'])} | {r['metric']} | "
                           f"{float(r['value']):.1f} | {r['date']} | `{r['commit']}` | {r['method']} |")
        ph = [r for r in mrows if r["engine"] == "vla-hip" and r["metric"] in ("vision", "prefix", "denoise")]
        if ph:
            last = max((r["date"], r["version"]) for r in ph)
            out += ["", f"Phases, {label[last]} (eager, events at the phase boundaries):", "",
                    "| workload | precision | vision | prefix | denoise |", "|----------|-----------|-------:|-------:|--------:|"]
            pk = sorted({(r["case"], r["precision"]) for r in ph if (r["date"], r["version"]) == last},
                        key=lambda k: (list(CASES).index(k[0]), k[1]))
            for case, prec in pk:
                v = {r["metric"]: float(r["value"]) for r in ph
                     if (r["date"], r["version"]) == last and (r["case"], r["precision"]) == (case, prec)}
                r0 = next(r for r in ph if r["case"] == case)
                out.append(f"| {workload(model, r0)} | {prec} | " +
                           " | ".join(f"{v[k]:.2f}" if k in v else "" for k in ("vision", "prefix", "denoise")) + " |")
    MD.write_text("\n".join(out) + "\n")
    print(f"wrote {rel(MD)}: {len(sessions)} session(s), {len(rows)} rows")


def main():
    global CSV, MD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=CSV)
    ap.add_argument("--md", type=Path, default=MD)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("log")
    r.add_argument("--lab", default="A", choices=("A", "B"))
    r.add_argument("--commit")
    r.add_argument("--date")
    r.add_argument("--rocm", help="for logs whose header lacks it")
    r.add_argument("--replace", action="store_true")
    d = sub.add_parser("add")
    for k in ("engine", "commit", "date", "case", "metric", "value", "method", "source"):
        d.add_argument(f"--{k}", required=True)
    d.add_argument("--precision")
    d.add_argument("--unit", default="ms")
    d.add_argument("--rocm", default="")
    d.add_argument("--replace", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    CSV, MD = a.csv.resolve(), a.md.resolve()
    {"record": cmd_record, "add": cmd_add, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
