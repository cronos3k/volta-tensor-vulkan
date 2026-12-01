#!/usr/bin/env python3
"""DEVELOPMENT-TIME tool: derive sm70_table.json (opcode/modifier constants per instruction form)
from cuobjdump -sass listings, and check that the hand-written operand-slot model in sm70.py explains
every observed instruction (the constant must be identical for all instances of a form).
usage: learn_table.py out.json listing.txt [listing.txt ...]"""
import sys, json, collections
import sm70, sass_listing
out, files = sys.argv[1], sys.argv[2:]
base, seen, bad, unsupported = {}, collections.Counter(), 0, collections.Counter()
for fn in files:
    for func, ins in sass_listing.parse(fn).items():
        for addr, text, lo, hi in ins:
            word = (hi << 64 | lo) & ~sm70.CTL_MASK
            try: key, f = sm70.fields(text, addr)
            except sm70.AsmError as e: unsupported[str(e)] += 1; continue
            b = word ^ f
            seen[key] += 1
            if key in base and base[key][0] != b:
                bad += 1
                if bad <= 40: print(f"INCONSISTENT {key}: {b ^ base[key][0]:032x}\n    {text}\n    {base[key][1]}")
            base.setdefault(key, (b, text))
for e, n in unsupported.items(): print("UNSUPPORTED x%d: %s" % (n, e))
print(f"{sum(seen.values())} instructions, {len(base)} forms, {bad} inconsistent, {sum(unsupported.values())} unsupported")
if not bad: json.dump({k: f"{v[0]:032x}" for k, v in sorted(base.items())}, open(out, "w"), indent=0)
