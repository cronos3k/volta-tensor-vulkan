#!/usr/bin/env python3
"""Level 3a: known-good SASS machine words (hex column of the listing) -> cubin via OUR ELF writer.
No ptxas/nvcc output file is read; only the text listing gemm.sass.txt."""
import re, struct, sys
import sass_listing, mkcubin
src = sys.argv[1] if len(sys.argv) > 1 else "../../vkcuda_bridge/gemm.sass.txt"
out = sys.argv[2] if len(sys.argv) > 2 else "gemm_3a.cubin"
CONST2 = {"gemm_blk": struct.pack("<3Q", 0x40, 0x80, 0xC0)}   # literal pool; not present in a -sass listing
ks = []
for name, ins in sass_listing.parse(src).items():
    exits = [a for a, t, lo, hi in ins if (lo & 0xFFF) == 0x94D]
    wide = [a for a, t, lo, hi in ins if (lo & 0xFFF) == 0x389]
    regcount = mkcubin.regcount_from_text(t for a, t, lo, hi in ins)
    print(f"{name}: {len(ins)} instructions, exits={[hex(e) for e in exits]}, warp-wide={[hex(w) for w in wide]}, regcount={regcount}")
    ks.append(mkcubin.Kernel(name, sass_listing.text_bytes(ins), [8, 8, 8, 4, 4, 4], regcount, exits, wide, const2=CONST2.get(name, b"")))
open(out, "wb").write(mkcubin.build_cubin(ks))
print("wrote", out)
