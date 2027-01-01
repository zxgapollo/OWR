#!/usr/bin/env python3
"""Tabulate benchmark rows and compare methods with a paired subject bootstrap.

Example
-------
python scripts/summarize.py --protocol configs/acdc.yaml results/acdc_*.jsonl --reference lpr

Each file holds one baseline. Positive differences favour OWR.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from owr.analysis.stats import paired_bootstrap
from owr.benchmark import Protocol

COLUMNS = ("tre", "tre_sgdir", "dice", "hd95", "assd", "fold", "sdlogj", "ssim")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--method", default="owr")
    parser.add_argument("--reference", nargs="*", default=["baseline", "lpr"])
    parser.add_argument("--fixed-subjects", nargs="*", default=[], help="atlas names excluded from resampling")
    args = parser.parse_args()
    protocol = Protocol.load(args.protocol)

    runs = {}
    for path in args.files:
        table = {}
        for row in map(json.loads, Path(path).read_text().splitlines()):
            table.setdefault(row["method"], {})[row["pair"]] = row
        runs[Path(path).stem] = table
        columns = [c for c in COLUMNS if any(r.get(c) is not None for m in table.values() for r in m.values())]
        print(f"\n{Path(path).stem}")
        print(f"  {'method':24s}{'n':>5s}" + "".join(f"{c:>18s}" for c in columns))
        for method, rows in table.items():
            cells = []
            for c in columns:
                v = np.array([r[c] for r in rows.values() if r.get(c) is not None], dtype=float)
                cells.append(f"{v.mean():10.4f}±{v.std():<7.4f}" if len(v) else f"{'-':>18s}")
            print(f"  {method:24s}{len(rows):5d}" + "".join(cells))

    sign = 1 if protocol.lower_is_better else -1
    print(f"\n{args.method} against each reference, {protocol.score}, equal weight per baseline")
    for reference in args.reference:
        usable = [t for t in runs.values() if args.method in t and reference in t]
        if not usable:
            continue
        pairs = sorted(set.intersection(*[set(t[m]) for t in usable for m in (args.method, reference)]))
        difference = np.array([[sign * (t[reference][p][protocol.score] - t[args.method][p][protocol.score])
                                for p in pairs] for t in usable])
        subjects = [[s for s in usable[0][reference][p]["subjects"] if s not in args.fixed_subjects] for p in pairs]
        r = paired_bootstrap(difference, subjects)
        print(f"  vs {reference:20s} {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
              f"  better on {r['wins']}/{r['pairs']} pairs, {len(usable)} baselines")


if __name__ == "__main__":
    main()
