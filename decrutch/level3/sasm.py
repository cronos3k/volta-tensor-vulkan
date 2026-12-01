#!/usr/bin/env python3
"""sasm: SM70 SASS text -> cubin, using only sm70.py (encoder), sm70_table.json and mkcubin.py (ELF writer).
No NVIDIA software is executed or linked. usage: sasm.py in.sasm out.cubin [--text-dir DIR]

Source syntax:
  .kernel NAME / .endkernel
  .params 8 8 8 4 4 4          parameter sizes in bytes (placed at c[0x0][0x160...], natural alignment)
  .const2 V V ...              optional u64 literal pool (constant bank 2)
  .regs N                      optional explicit register count
  label:
  [B------:R-:W-:Y:S02] @P0 MNEMONIC operands ;
"""
import sys, re, struct
import sm70, mkcubin

def assemble(path):
    kernels, cur = [], None
    for ln, raw in enumerate(open(path), 1):
        line = raw.split("//")[0].strip()
        if not line: continue
        try:
            if line.startswith(".kernel"):
                cur = dict(name=line.split()[1], params=[], const2=b"", ins=[], labels={}, regs=None)
            elif line.startswith(".params"): cur["params"] = [int(x) for x in line.split()[1:]]
            elif line.startswith(".const2"): cur["const2"] = b"".join(struct.pack("<Q", int(x, 0)) for x in line.split()[1:])
            elif line.startswith(".regs"): cur["regs"] = int(line.split()[1])
            elif line.startswith(".endkernel"): kernels.append(cur); cur = None
            elif re.fullmatch(r"[.\w$]+:", line): cur["labels"][line[:-1]] = 16 * len(cur["ins"])
            else:
                m = re.match(r"(\[[^\]]*\])\s*(.*?)\s*;?$", line)
                if not m: raise sm70.AsmError("expected '[control] instruction ;'")
                cur["ins"].append((ln, m.group(1), m.group(2)))
        except (sm70.AsmError, TypeError, IndexError) as e:
            sys.exit(f"{path}:{ln}: {e}")
    out = []
    for k in kernels:
        text, exits, wide, wmma = bytearray(), [], [], False
        for i, (ln, ctl, t) in enumerate(k["ins"]):
            try: w = sm70.encode(t, ctl, 16 * i, k["labels"])
            except sm70.AsmError as e: sys.exit(f"{path}:{ln}: {e}")
            text += struct.pack("<QQ", w & (1 << 64) - 1, w >> 64)
            mn = sm70.parse_ins(t)[1]
            if mn == "EXIT": exits.append(16 * i)
            if mn.startswith("SHFL"): wide.append(16 * i)
            if mn.startswith("HMMA"): wmma = True
        text += b"".join(struct.pack("<QQ", 0x7918, 0x000FC00000000000) for _ in range(-len(k["ins"]) % 8))   # NOP pad to 128 B
        regs = k["regs"] or mkcubin.regcount_from_text(t for _, _, t in k["ins"])
        print(f"{k['name']}: {len(k['ins'])} instructions, {len(text)} bytes, regs={regs}, exits={[hex(e) for e in exits]}")
        out.append((k, mkcubin.Kernel(k["name"], text, k["params"], regs, exits, wide, wmma, k["const2"])))
    return out

if __name__ == "__main__":
    ks = assemble(sys.argv[1])
    open(sys.argv[2], "wb").write(mkcubin.build_cubin([k for _, k in ks]))
    if "--text-dir" in sys.argv:
        d = sys.argv[sys.argv.index("--text-dir") + 1]
        for src, k in ks: open(f"{d}/{k.name}.text.bin", "wb").write(k.text)
    print("wrote", sys.argv[2])
