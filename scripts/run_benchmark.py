#!/usr/bin/env python3
"""Refine and score every exported pair of one baseline.

Example
-------
python scripts/run_benchmark.py --protocol configs/acdc.yaml --pairs exports/acdc/voxelmorph \
    --methods lpr owr io50 regttr10 owr+regttr10 --output results/acdc_voxelmorph.jsonl

Names refer to the ``methods`` section of the protocol. ``a+b`` starts method b
from the result of method a. --baseline VoxelMorph adds the settings selected for that
baseline, for example io_tuned and owr+regttr_after_owr. Existing rows are kept, so an interrupted run can be
continued with the same command.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from owr import Refiner
from owr.benchmark import Pair, Protocol, evaluate, run_method


def synchronise(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--pairs", required=True, help="folder with one .npz file per pair")
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", nargs="+", default=["lpr", "owr"])
    parser.add_argument("--baseline", help="group of the protocol's 'tuned' section to add")
    parser.add_argument("--no-surface", action="store_true", help="skip HD95 and ASSD")
    parser.add_argument("--chunk", type=int, help="filters per pass; 3 lowers peak memory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # TF32 was disabled for all accuracy and timing measurements.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device, protocol = torch.device(args.device), Protocol.load(args.protocol)
    if args.baseline:
        protocol.use_baseline(args.baseline)
    files = sorted(Path(args.pairs).glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz files in {args.pairs}")
    unknown = {m for name in args.methods for m in name.split("+")} - set(protocol.methods)
    if unknown:
        raise SystemExit(f"{sorted(unknown)} not defined in {args.protocol}; available: {sorted(protocol.methods)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        done = {(r["pair"], r["method"]) for r in map(json.loads, output.read_text().splitlines())}

    with output.open("a") as handle:
        for path in files:
            names = [n for n in ["baseline", *args.methods] if (path.stem, n) not in done]
            if not names:
                continue
            pair = Pair.load(path, device)
            refiner, fields = None, {"baseline": (pair.displacement, 0.0)}

            def refine(name):
                """Run ``name`` after its prefix and cache fields shared by several sequences."""
                nonlocal refiner
                if name in fields:
                    return fields[name]
                prefix, _, last = name.rpartition("+")
                start, elapsed = refine(prefix) if prefix else fields["baseline"]
                settings = dict(protocol.methods[last])
                method = settings.pop("method")
                synchronise(device)
                t0 = time.perf_counter()
                if refiner is None and method not in ("io", "regttr"):
                    refiner = Refiner(pair.fixed, chunk=args.chunk)
                result = run_method(method, settings, pair, refiner, start)
                synchronise(device)
                fields[name] = result, elapsed + time.perf_counter() - t0
                return fields[name]

            for name in names:
                displacement, seconds = refine(name)
                row = {"protocol": protocol.name, "pair": pair.name, "subjects": pair.subjects, "method": name,
                       "seconds": seconds, **evaluate(pair, displacement, protocol, not args.no_surface)}
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            print(f"{pair.name}: {', '.join(names)}", flush=True)


if __name__ == "__main__":
    main()
