#!/usr/bin/env python3
"""Median refinement time and peak memory for the volume sizes of Table 9."""
import argparse
import statistics
import time

import torch

from owr import RefineConfig, Refiner
from owr.baselines import IOConfig, RegTTRConfig, instance_optimisation, reg_ttr
from owr.ops import gaussian_smooth

SIZES = {"acdc": (128, 128, 32), "lung": (96, 96, 112), "lpba40": (160, 192, 160),
         "abdomen": (192, 160, 256), "ixi": (160, 192, 224)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--optimisers", action="store_true", help="also time IO and Reg-TTR")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA device is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(torch.cuda.get_device_name())

    for name in args.sizes:
        shape = SIZES[name]
        torch.manual_seed(0)
        fixed = gaussian_smooth(torch.rand(1, 1, *shape, device="cuda"), 1.5)
        moving = gaussian_smooth(torch.rand(1, 1, *shape, device="cuda"), 1.5)
        start = torch.zeros(1, 3, *shape, device="cuda")
        lpr = Refiner(fixed)
        cases = {"LPR": lambda: lpr(moving, start, "lpr")}
        for order in (1, 2, 3):
            solver = Refiner(fixed, RefineConfig(order=order), bank=lpr.bank)
            cases[f"OWR, K = {solver.basis.size}"] = lambda s=solver: s(moving, start)
        if args.optimisers:
            cases["IO, 50 steps"] = lambda: instance_optimisation(fixed, moving, start, IOConfig())
            cases["Reg-TTR, 10 steps"] = lambda: reg_ttr(fixed, moving, start, RegTTRConfig(patience=11))
        for label, call in cases.items():
            torch.cuda.reset_peak_memory_stats()
            times = []
            for repeat in range(args.warmup + args.repeats):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                call()
                torch.cuda.synchronize()
                if repeat >= args.warmup:
                    times.append(1000 * (time.perf_counter() - t0))
            memory = torch.cuda.max_memory_allocated() / 2**30
            print(f"{name:8s} {'x'.join(map(str, shape)):12s} {label:18s} {statistics.median(times):9.1f} ms"
                  f"  {memory:5.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
