#!/usr/bin/env python3
"""Interleaved A/B benchmark through the Vulkan bridge. The Titan V's throughput drifts by +-15% between
runs (clock/thermal state), so kernels are run round-robin and summarised by median and best.
usage: bench_cmp.py ROUNDS cubin:entry:tile [cubin:entry:tile ...]"""
import sys, subprocess, re, statistics, os
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../vkcuda_bridge/vkcuda_gemm")
rounds, specs = int(sys.argv[1]), [s.split(":") for s in sys.argv[2:]]
res = {tuple(s): [] for s in specs}
for r in range(rounds):
    for s in specs:
        o = subprocess.run(["timeout", "100", H, s[0], s[1], s[2], "1", "4096", "4096", "4096", "30"], capture_output=True, text=True).stdout
        if "RESULT: PASS" not in o: print("FAILED:", s, o[-300:]); sys.exit(1)
        res[tuple(s)] += [float(x) for x in re.findall(r"([\d.]+) TFLOP/s", o)][1:]      # drop the first (warm-up) rep
for s, v in res.items():
    print(f"{s[0]}::{s[1]:14s} n={len(v):2d}  median {statistics.median(v):6.2f}  best {max(v):6.2f}  worst {min(v):6.2f} TFLOP/s  (all runs verified PASS)")
