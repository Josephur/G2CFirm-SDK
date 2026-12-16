#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check the offline worker report against queue controls and a per-tick oracle."""

import unittest
from random import Random

import queue_report as qr


# Keep this literal independent of the importer. It matches write_workers_tsv.
HEADER = "program\twindow\tdispatch\tgroup\ttile\tnodes\tengine\trank\tstart_tick\tend_tick"
MASK = (1 << 64) - 1


def add(lines, engine, endpoints, program=0, window=0, dispatch=0, origin=0):
    for rank, (a, b) in enumerate(endpoints):
        row = (program, window, dispatch, dispatch, 0, "4,6", engine, rank,
               (origin + a) & MASK, (origin + b) & MASK)
        lines.append("\t".join(map(str, row)))


class Report(unittest.TestCase):
    def test_wrapping_sdk_fixture(self):
        # Same intervals as holes_shared_time_repeated_programs_and_raw_export in Rust.
        lines = [HEADER]
        add(lines, "Mme", [(0, 2), (3, 8)], origin=MASK - 12)
        add(lines, "Tpc", [(5, 8)] * 24, dispatch=2, origin=MASK - 12)
        add(lines, "Mme", [(10, 14)] * 2, window=1, dispatch=3, origin=MASK - 12)
        add(lines, "Tpc", [(11, 15)] * 24, window=1, dispatch=3, origin=MASK - 12)
        add(lines, "Mme", [(17, 20)] * 2, program=1, origin=MASK - 12)
        r = qr.report(lines, workers=54, dispatches=4, span=20)
        self.assertEqual((r["uncovered"], r["shared"]), (5, 3))
        d = r["dispatches"]
        self.assertEqual([x["exclusive"] for x in d], [4, 0, 5, 3])
        self.assertEqual([x["end_gap"] for x in d], [None, None, 1, None])
        self.assertEqual((d[0]["covered"], d[2]["paired"]), (7, 3))
        self.assertEqual(d[2]["engines"]["Tpc"]["last_ranks"], list(range(24)))

    def test_three_engines_and_shared_ticks(self):
        lines = [HEADER]
        add(lines, "Edma", [(3, 8)] * 5)
        add(lines, "Mme", [(1, 10)] * 2)
        add(lines, "Tpc", [(2, 11)] * 24)
        add(lines, "Edma", [(9, 15)] * 5, dispatch=1)
        r = qr.report(lines, workers=36, dispatches=2, span=14)
        a, b = r["dispatches"]
        self.assertEqual((a["covered"], a["paired"], a["end_gap"]), (10, 8, 3))
        self.assertEqual((a["exclusive"], b["exclusive"], r["shared"]), (8, 4, 2))
        self.assertEqual(r["uncovered"], 0)

    def test_overlapping_dispatches(self):
        rng = Random(196)
        for _ in range(100):
            lines = [HEADER]
            covered = []
            for i, (engine, size) in enumerate((("Edma", 5), ("Mme", 2), ("Tpc", 24))):
                intervals = [sorted(rng.sample(range(40), 2)) for _ in range(size)]
                add(lines, engine, intervals, dispatch=i, origin=MASK - 15)
                covered.append({t for a, b in intervals for t in range(a, b)})
            ticks = set.union(*covered)
            r = qr.report(lines)
            self.assertEqual(r["uncovered"], max(ticks) - min(ticks) + 1 - len(ticks))
            self.assertEqual(r["shared"], sum(sum(t in c for c in covered) > 1 for t in ticks))
            for i, d in enumerate(r["dispatches"]):
                self.assertEqual(d["exclusive"], len(covered[i].difference(*covered[:i], *covered[i + 1:])))

    def test_refusals(self):
        lines = [HEADER]
        add(lines, "Mme", [(1, 7), (5, 6)])
        for col, bad in enumerate(("1", "1", "1", "1", "1", "4,4", "Pdma", "0", "7", "5")):
            fields = lines[-1].split("\t")
            fields[col] = bad
            with self.subTest(col=col), self.assertRaises(ValueError):
                qr.report(lines[:-1] + ["\t".join(fields)])
        with self.assertRaisesRegex(ValueError, "unterminated"):
            qr.report(qr.read_export([line + "\n" for line in lines[:2]] + lines[2:]))
        for wrong in ([], lines[:1], lines[:2], lines + lines[1:], lines + ["extra"]):
            with self.assertRaises(ValueError):
                qr.report(wrong)
        for key in ("workers", "dispatches", "span"):
            with self.assertRaises(ValueError):
                qr.report(lines, **{key: 9})
        for kw in (dict(dispatch=1), dict(window=1, dispatch=1), dict(program=1)):
            overlapping = lines.copy()
            add(overlapping, "Mme", [(6, 8)] * 2, **kw)
            with self.assertRaises(ValueError):
                qr.report(overlapping)
        for pair in ((0, 1 << 63), (MASK, (1 << 63) - 1), (MASK, MASK + 1)):
            with self.assertRaises(ValueError):
                qr.report(lines[:2] + ["0\t0\t0\t0\t0\t4,6\tMme\t1\t%d\t%d" % pair])


if __name__ == "__main__":
    unittest.main()
