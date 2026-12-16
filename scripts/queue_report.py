#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Rank dispatches in one AttributedQueues.write_workers_tsv export, in device ticks."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

HEADER = "program window dispatch group tile nodes engine rank start_tick end_tick".split()
RANKS = {"Mme": 2, "Tpc": 24, "Edma": 5}
HALF = 1 << 63


def uint(field):
    if not (field.isascii() and field.isdecimal() and len(field) <= 20 and int(field) < 2 * HALF):
        raise ValueError("expected an unsigned 64-bit integer")
    return int(field)


def rows(lines):
    if next(lines, "").rstrip("\r\n").split("\t") != HEADER:
        raise ValueError("expected a write_workers_tsv header")
    anchor = None
    for line_no, line in enumerate(lines, 2):
        try:
            p, w, d, g, t, ids, engine, rank, start, end = line.rstrip("\r\n").split("\t")
            key = tuple(map(uint, (p, w, d)))
            nodes = tuple(map(uint, ids.split(",")))
            if len(set(nodes)) != len(nodes):
                raise ValueError("duplicate node")
            if engine not in RANKS:
                raise ValueError("unknown engine")
            if anchor is None:
                anchor = uint(start)
            # Signed distance to the first sample, as in trace::analyze.
            a, b = ((uint(s) - anchor + HALF) % (2 * HALF) - HALF for s in (start, end))
            if a >= b:
                raise ValueError("empty or reversed worker interval")
            tile = uint(t)
            if tile > 0xFFFF_FFFF:
                raise ValueError("tile exceeds u32")
            yield key, (uint(g), tile, nodes), engine, uint(rank), a, b
        except ValueError as error:
            raise ValueError(f"line {line_no}: {error}") from error


def sweep(events):
    """The active set contains owners, even if several of their ranks overlap."""
    active = Counter()
    previous = None
    for tick, owner, delta in sorted(events):
        if previous is not None and previous < tick:
            yield previous, tick, tuple(active)
        active[owner] += delta
        if not active[owner]:
            del active[owner]
        previous = tick


def report(lines, *, workers=None, dispatches=None, span=None):
    """Reconstruct the exclusive partition and retain ties at each engine's last marker."""
    work = []
    events = []
    previous = {}
    prior = None
    boundary = None
    latest = None
    count = 0
    for key, entries in groupby(rows(iter(lines)), key=lambda row: row[0]):
        program, window, dispatch = key
        if prior is not None:
            if program < prior[0] or (program == prior[0] and (window < prior[1] or dispatch <= prior[2])):
                raise ValueError("program, window or dispatch out of order")
            if key[:2] != prior[:2]:
                boundary = latest
        prior = key
        intervals = defaultdict(list)
        label = None
        local = []
        for _, metadata, engine, rank, a, b in entries:
            if label is not None and label != metadata:
                raise ValueError("inconsistent dispatch members")
            label = metadata
            if rank != len(intervals[engine]) or rank >= RANKS[engine]:
                raise ValueError("missing, duplicate or unexpected rank")
            if a < previous.get((engine, rank), a) or (boundary is not None and a < boundary):
                raise ValueError("worker out of order across dispatches or drains")
            previous[engine, rank] = b
            latest = max(latest, b) if latest is not None else b
            intervals[engine].append((a, b))
            local.extend(((a, engine, 1), (b, engine, -1)))
            count += 1

        engines = {}
        for name, samples in intervals.items():
            if len(samples) != RANKS[name]:
                raise ValueError(f"incomplete {name} group")
            ends = [b for _, b in samples]
            engines[name] = dict(start=min(a for a, _ in samples), end=max(ends),
                                 end_spread=max(ends) - min(ends),
                                 last_ranks=[i for i, b in enumerate(ends) if b == max(ends)])
        covered = paired = 0
        for start, end, active in sweep(local):
            if active:
                covered += end - start
                events.extend(((start, len(work), 1), (end, len(work), -1)))
                if "Mme" in active and "Tpc" in active:
                    paired += end - start

        ends = [e["end"] for e in engines.values()]
        group, tile, nodes = label
        work.append(dict(program=program, window=window, dispatch=dispatch, group=group,
                         tile=tile, nodes=nodes, engines=engines, covered=covered,
                         exclusive=0, paired=paired,
                         end_gap=max(ends) - min(ends) if len(ends) > 1 else None))

    if not work:
        raise ValueError("empty capture")
    origin = min(events)[0]
    elapsed = latest - origin
    if elapsed >= HALF:
        raise ValueError("ambiguous clock wrap")
    for expected, actual, name in ((workers, count, "worker count"), (dispatches, len(work), "dispatch count"),
                                   (span, elapsed, "capture span")):
        if expected is not None and expected != actual:
            raise ValueError(f"{name} mismatch, expected {expected}, observed {actual}")
    for row in work:
        for entry in row["engines"].values():
            entry["start"] -= origin
            entry["end"] -= origin
    shared = uncovered = 0
    for start, end, active in sweep(events):
        if not active:
            uncovered += end - start
        elif len(active) == 1:
            work[active[0]]["exclusive"] += end - start
        else:
            shared += end - start
    if sum(row["exclusive"] for row in work) + shared + uncovered != elapsed:
        raise ValueError("inconsistent queue partition")
    return dict(workers=count, span=elapsed, shared=shared, uncovered=uncovered, dispatches=work)


def read_export(source):
    # writeln! terminates every row. Never parse a torn final counter as a shorter time.
    for line in source:
        if not line.endswith("\n"):
            raise ValueError("unterminated worker row")
        yield line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--workers", type=int, help="expected number of exported ranks")
    parser.add_argument("--dispatches", type=int, help="expected number of marked dispatches")
    parser.add_argument("--span", type=int, help="expected first-to-last marker span in ticks")
    parser.add_argument("--json", action="store_true", help="include every dispatch, rank tie and node ID")
    args = parser.parse_args()
    try:
        with args.file.open(encoding="ascii") as source:
            result = report(read_export(source), workers=args.workers, dispatches=args.dispatches, span=args.span)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result))
        return
    work = result["dispatches"]
    print(f"{result['workers']} rank intervals, {len(work)} marked dispatches")
    print("Queue ticks including waits. No physical utilization estimate.")
    print("span {span}   shared {shared}   uncovered {uncovered}".format(**result))
    for metric in ("exclusive", "end_gap"):
        ranked = [r for r in work if r[metric] is not None]
        if not ranked:
            continue
        print(f"Top {metric} ticks   program/window/dispatch   engine end offsets [last ranks]")
        for row in sorted(ranked, key=lambda r: -r[metric])[:5]:
            ends = "  ".join(f"{k} {v['end']} {v['last_ranks']}" for k, v in row["engines"].items())
            print(f"{row[metric]:>12}   {row['program']}/{row['window']}/{row['dispatch']}   {ends}")


if __name__ == "__main__":
    main()
