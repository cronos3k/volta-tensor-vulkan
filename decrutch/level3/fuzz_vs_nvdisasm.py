#!/usr/bin/env python3
"""DEVELOPMENT-TIME check (not part of any build): mutate the operands of every known instruction
form, encode with sm70.py, and ask NVIDIA's nvdisasm to print the result back. Any difference between
what we meant and what nvdisasm reads is an encoder bug.  usage: fuzz_vs_nvdisasm.py listing... """
import sys, re, random, struct, subprocess, os
import sm70, sass_listing
random.seed(7)
ex = {}
for fn in sys.argv[1:]:
    for func, ins in sass_listing.parse(fn).items():
        for a, t, lo, hi in ins:
            try: key, _ = sm70.fields(t, a)
            except sm70.AsmError: continue
            if key.startswith("BRA"): continue
            ex.setdefault(key, []).append(t)
def mutate(t):
    wide = ".128" in t
    def reg(m):
        if m.group(0) == "RZ": return "RZ"
        return f"R{random.randrange(0, 250)}"
    t = re.sub(r"\bR(\d+|Z)\b", reg, t)
    t = re.sub(r"(?<![\w!])(!?)P([0-6])\b", lambda m: f"{m.group(1)}P{random.randrange(0, 7)}", t)
    t = re.sub(r"c\[0x0\]\[0x[0-9a-f]+\]", lambda m: f"c[0x0][{hex(4 * random.randrange(0, 200))}]", t)
    t = re.sub(r"\+0x[0-9a-f]+\]", lambda m: f"+{hex(random.randrange(1, 0x7fffff))}]", t)
    return t
tests = []
for key, ts in sorted(ex.items()):
    for _ in range(40): tests.append(mutate(random.choice(ts)))
raw = bytearray()
for t in tests:
    w = sm70.encode(t, "[B------:R-:W-:-:S01]")
    raw += struct.pack("<QQ", w & (1 << 64) - 1, w >> 64)
os.makedirs("out", exist_ok=True)
open("out/fuzz.bin", "wb").write(raw)
dis = subprocess.run(["nvdisasm", "-b", "SM70", "out/fuzz.bin"], capture_output=True, text=True).stdout
got = [" ".join(m.group(1).split()) for m in re.finditer(r"/\*[0-9a-f]{4,}\*/\s+(.*?);", dis)]
norm = lambda s: " ".join(s.replace(".reuse", "").split())   # raw-mode nvdisasm does not print .reuse
bad = 0
assert len(got) == len(tests), (len(got), len(tests), dis[:500])
for t, g in zip(tests, got):
    if norm(t) != norm(g):
        bad += 1
        if bad <= 25: print("MISMATCH\n  ours    :", t, "\n  nvdisasm:", g)
print(f"{len(tests)} mutated instructions over {len(ex)} forms: {bad} mismatches")
