#!/usr/bin/env python3
"""Show that a kernel's machine code is not ptxas's: compare our .text with the instruction words in a
ptxas listing. usage: textdiff.py ours.sasm kernel ptxas_listing.txt ptxas_kernel"""
import sys, struct
import sasm, sass_listing
ours = dict((k.name, k.text) for _, k in sasm.assemble(sys.argv[1]))[sys.argv[2]]
ref = sass_listing.text_bytes(sass_listing.parse(sys.argv[3])[sys.argv[4]])
W = lambda b: [b[i:i + 16] for i in range(0, len(b), 16)]
ow, rw = W(ours), W(ref)
same_pos = sum(a == b for a, b in zip(ow, rw))
shared = sum(w in set(rw) for w in ow)
print(f"ours: {len(ow)} instructions ({len(ours)} B); ptxas {sys.argv[4]}: {len(rw)} instructions ({len(ref)} B); "
      f"identical bytes: {ours == ref}; same word at same offset: {same_pos}; "
      f"our words that also occur anywhere in ptxas's kernel: {shared} of {len(ow)}")
