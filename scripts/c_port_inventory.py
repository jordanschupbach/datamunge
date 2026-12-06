#!/usr/bin/env python3
"""Inventory for the C port (plans/c-port.md).

Builds one checklist per module under plans/c-port/, listing every C++ unit (a header and/or
source under include/datamunge and src/datamunge sharing a path stem) in port order.

Port order ("wave"): units are linked by their #include edges; include cycles are collapsed
into one group; wave 0 includes no other unit, and wave N only includes units from waves < N.
Port a unit only after everything it includes is ported (or explicitly stays C++).

Rerunning keeps the C / C++ / Tests ticks and the Notes of existing rows, adds new units and
drops vanished ones (reported), so the checklists can be edited by hand and regenerated.

  python3 scripts/c_port_inventory.py            # regenerate plans/c-port/*.md
  python3 scripts/c_port_inventory.py --summary  # print progress only
"""
import argparse
import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "include" / "datamunge"
SOURCE = ROOT / "src" / "datamunge"
OUT = ROOT / "plans" / "c-port"
CODE = {".hpp", ".h", ".cpp", ".c", ".inl", ".ipp"}
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)
ROW_RE = re.compile(r"^\|\s*(\[.\]|n/a|skip)\s*\|\s*(\[.\]|n/a|skip)\s*\|\s*(\[.\]|n/a|skip)\s*\|\s*`([^`]+)`\s*\|.*\|\s*(.*?)\s*\|\s*$")
HEADER = "| C | C++ | Tests | Unit | Wave | .hpp | .cpp | Flags | Notes |\n|---|---|---|---|---|---|---|---|---|\n"


def unit_key(path: Path, base: Path) -> str:
    return path.relative_to(base).with_suffix("").as_posix()


def module_of(key: str) -> str:
    return key.split("/", 1)[0] if "/" in key else "core"


def collect():
    units = collections.defaultdict(lambda: {"hpp": [], "cpp": []})
    for base, kind in ((INCLUDE, "hpp"), (SOURCE, None)):
        for f in sorted(base.rglob("*")):
            if f.suffix not in CODE or not f.is_file() or "_wrap" in f.name:
                continue
            k = kind or ("cpp" if f.suffix in (".cpp", ".c") else "hpp")
            units[unit_key(f, base)][k].append(f)
    # A private src/**/<unit>_impl.h is the per-type body of <unit>.c (see plans/c-port.md,
    # Generics): count it as that unit's implementation, not as a unit of its own.
    for key in [k for k in units if k.endswith("_impl")]:
        owner = key[: -len("_impl")]
        if owner in units and all(f.is_relative_to(SOURCE) for f in units[key]["hpp"] + units[key]["cpp"]):
            units[owner]["cpp"] += units.pop(key)["hpp"]
    return units


def resolve(target: str, src: Path, keys: set):
    """Unit key an #include names, or None for system/third-party headers."""
    candidates = []
    t = Path(target)
    if t.parts and t.parts[0] in ("datamunge", "dm"):
        candidates.append(INCLUDE / Path(*t.parts[1:]) if t.parts[0] == "datamunge" else None)
    candidates.append((src.parent / t).resolve())
    for c in candidates:
        if c is None or not c.is_file():
            continue
        for base in (INCLUDE, SOURCE):
            try:
                k = unit_key(c, base)
            except ValueError:
                continue
            if k in keys:
                return k
    return None


def flags_of(files):
    text = "".join(f.read_text(errors="ignore") for f in files)
    out = []
    if re.search(r"\btemplate\s*<", text):
        out.append("T")
    if "std::function" in text:
        out.append("F")
    if re.search(r"\bvirtual\b", text):
        out.append("V")
    if re.search(r"std::(thread|jthread|async|mutex|atomic)", text):
        out.append("M")
    if re.search(r"dlopen|LoadLibrary|posix_spawn|popen|_spawnvp", text):
        out.append("P")
    return out


def strongly_connected(nodes, edges):
    """Tarjan's algorithm, iterative (the include graph is deep)."""
    index, low, on, stack, comp = {}, {}, set(), [], {}
    counter = [0]
    groups = []
    for start in nodes:
        if start in index:
            continue
        work = [(start, iter(sorted(edges[start])))]
        index[start] = low[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on.add(start)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(sorted(edges[w]))))
                    advanced = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                group = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp[w] = len(groups)
                    group.append(w)
                    if w == v:
                        break
                groups.append(group)
    return comp, groups


def waves(keys, edges):
    comp, groups = strongly_connected(sorted(keys), edges)
    cdeps = collections.defaultdict(set)
    for v in keys:
        for w in edges[v]:
            if comp[v] != comp[w]:
                cdeps[comp[v]].add(comp[w])
    level = {}
    # Tarjan emits components in reverse topological order: dependencies come first.
    for c in range(len(groups)):
        level[c] = 1 + max((level[d] for d in cdeps[c]), default=-1)
    cycle = {}
    for c, g in enumerate(groups):
        if len(g) > 1:
            for v in g:
                cycle[v] = (c, len(g))
    return {v: level[comp[v]] for v in keys}, cycle


def existing_rows(path: Path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = ROW_RE.match(line)
            if m:
                rows[m.group(4)] = (m.group(1), m.group(2), m.group(3), m.group(5))
    return rows


def lines(files):
    return sum(len(f.read_text(errors="ignore").splitlines()) for f in files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", action="store_true", help="print progress without writing files")
    args = ap.parse_args()

    units = collect()
    keys = set(units)
    edges = collections.defaultdict(set)
    for k, u in units.items():
        for f in u["hpp"] + u["cpp"]:
            for _, target in INCLUDE_RE.findall(f.read_text(errors="ignore")):
                d = resolve(target, f, keys)
                if d and d != k:
                    edges[k].add(d)
    wave, cycle = waves(keys, edges)

    by_module = collections.defaultdict(list)
    for k in sorted(keys):
        by_module[module_of(k)].append(k)

    summary = []
    dropped = []
    ported = completed = excluded = 0
    for mod, ks in sorted(by_module.items()):
        path = OUT / f"{mod}.md"
        old = existing_rows(path)
        dropped += [f"{mod}: {k}" for k in old if k not in units]
        rows = []
        done_c = done_cxx = done_t = skipped = 0
        hl = cl = 0
        for k in sorted(ks, key=lambda k: (wave[k], k)):
            u = units[k]
            h, c = lines(u["hpp"]), lines(u["cpp"])
            hl += h
            cl += c
            fl = flags_of(u["hpp"] + u["cpp"])
            if not u["cpp"]:
                fl.append("H")
            note_auto = f"cycle {cycle[k][0]} ({cycle[k][1]})" if k in cycle else ""
            tc, tx, tt, note = old.get(k, ("[ ]", "[ ]", "[ ]", ""))
            implementation_done = (tc, tx) in (("[x]", "[x]"), ("[x]", "n/a"), ("n/a", "[x]"))
            ported += implementation_done
            completed += implementation_done and tt == "[x]"
            excluded += (tc, tx, tt) == ("n/a", "n/a", "n/a")
            if not note or re.fullmatch(r"cycle \d+ \(\d+\)", note):
                note = note_auto
            done_c += tc in ("[x]", "n/a")
            done_cxx += tx in ("[x]", "n/a")
            done_t += tt == "[x]"
            skipped += tc == "n/a"
            rows.append(f"| {tc} | {tx} | {tt} | `{k}` | {wave[k]} | {h} | {c} | {''.join(fl)} | {note} |")
        summary.append((mod, len(ks), hl, cl, done_c, done_cxx, done_t, skipped, min(wave[k] for k in ks),
                        max(wave[k] for k in ks)))
        if not args.summary:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"# C port checklist: `{mod}`\n\n"
                "Generated by `scripts/c_port_inventory.py`; ticks and notes are kept on regeneration.\n"
                "Columns and flags are explained in [../c-port.md](../c-port.md#checklists).\n\n"
                + HEADER + "\n".join(rows) + "\n")

    total = [sum(s[i] for s in summary) for i in range(1, 8)]
    table = ["| Module | Units | .hpp lines | .cpp lines | C done | C++ done | Tests done | Waves |",
             "|---|---|---|---|---|---|---|---|"]
    for mod, n, hl, cl, dc, dx, dt, sk, lo, hi in summary:
        table.append(f"| [{mod}]({mod}.md) | {n} | {hl} | {cl} | {dc} | {dx} | {dt} | {lo}-{hi} |")
    table.append(f"| **total** | {total[0]} | {total[1]} | {total[2]} | {total[3]} | {total[4]} | {total[5]} | "
                 f"0-{max(wave.values())} |")
    cycles = sorted({c for c in cycle.values()}, key=lambda c: -c[1])
    text = ("# C port progress\n\nGenerated by `scripts/c_port_inventory.py`; do not edit (edit the module files).\n\n"
            + f"**{completed} complete, {total[0] - completed - excluded} open, "
            + f"{excluded} outside the port** out of {total[0]} units. A complete unit has its "
            + "applicable C and C++ work and tests checked off.\n\n"
            + f"Implementation and wrapper work is checked off for {ported} units, including "
            + f"{ported - completed} with test verification pending. "
            + f"{total[0] - ported - excluded} still need implementation or wrapper work.\n\n"
            + "\n".join(table) + "\n\n"
            + f"Include cycles (ported together or broken first): {len(cycles)}; largest sizes: "
            + ", ".join(str(c[1]) for c in cycles[:10]) + ".\n")
    if args.summary:
        print(text)
    else:
        (OUT / "README.md").write_text(text)
        print(f"wrote {len(summary)} module checklists and plans/c-port/README.md "
              f"({total[0]} units, waves 0-{max(wave.values())}, {len(cycles)} include cycles)")
    if dropped:
        print("units no longer present (rows dropped):\n  " + "\n  ".join(dropped), file=sys.stderr)


if __name__ == "__main__":
    main()
