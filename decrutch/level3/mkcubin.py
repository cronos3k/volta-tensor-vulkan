#!/usr/bin/env python3
"""Hand-rolled CUDA "cubin" ELF writer for sm_70. Pure Python stdlib, no NVIDIA tooling.

A cubin is an ELF64 (OSABI 0x33, machine 0xBE) holding, per kernel:
  .text.<fn>           raw 128-bit SM70 instructions
  .nv.constant0.<fn>   zero-filled image of constant bank 0 (0x160 header bytes + kernel params)
  .nv.constant2.<fn>   optional literal pool (bank 2)
  .nv.info.<fn>        per-kernel attribute TLVs (param layout, EXIT offsets, max regs, ...)
plus a global .nv.info (register count / stack / frame per kernel), .nv.callgraph, .nv.rel.action.
The layout below was worked out by reading ptxas output with readelf/xxd; nothing is copied from it
except the 16-byte .nv.rel.action blob, which is a fixed table.
"""
import struct

PARAM_BASE = 0x160          # kernel parameters start here in constant bank 0 on sm_70
SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB = 0, 1, 2, 3
SHT_CUDA_INFO, SHT_CUDA_CALLGRAPH, SHT_CUDA_RELOCINFO = 0x70000000, 0x70000001, 0x7000000B
# .nv.info attribute ids
EIATTR_PARAM_CBANK, EIATTR_FRAME_SIZE, EIATTR_MIN_STACK_SIZE = 0x0A, 0x11, 0x12
EIATTR_KPARAM_INFO, EIATTR_CBANK_PARAM_SIZE, EIATTR_MAXREG_COUNT = 0x17, 0x19, 0x1B
EIATTR_EXIT_INSTR_OFFSETS, EIATTR_WMMA_USED, EIATTR_REGCOUNT = 0x1C, 0x2B, 0x2F
EIATTR_INT_WARP_WIDE_INSTR_OFFSETS, EIATTR_SW_WAR, EIATTR_CUDA_API_VERSION = 0x31, 0x36, 0x37
EIFMT_NVAL, EIFMT_HVAL, EIFMT_SVAL = 1, 3, 4

def nval(attr):          return struct.pack("<BBH", EIFMT_NVAL, attr, 0)
def hval(attr, v):       return struct.pack("<BBH", EIFMT_HVAL, attr, v)
def sval(attr, *words):  return struct.pack("<BBH", EIFMT_SVAL, attr, 4 * len(words)) + struct.pack(f"<{len(words)}I", *words)

class Kernel:
    def __init__(self, name, text, param_sizes, regcount, exit_offsets,
                 warp_wide_offsets=(), wmma=True, const2=b""):
        assert len(text) % 16 == 0
        self.name, self.text, self.param_sizes = name, bytes(text), list(param_sizes)
        self.regcount, self.exit_offsets = regcount, list(exit_offsets)
        self.warp_wide_offsets, self.wmma, self.const2 = list(warp_wide_offsets), wmma, bytes(const2)
        off, self.param_offsets = 0, []
        for s in self.param_sizes:                 # natural alignment
            off = (off + s - 1) // s * s
            self.param_offsets.append(off); off += s
        self.param_bytes = (off + 3) // 4 * 4

def regcount_from_text(lines):
    """Register count to declare = highest register actually touched + 3.
    Measured on the Titan V with the hand-written kernel (top register R45): 46 and 47 hang the launch,
    48, 49 and 64 run; ptxas declares 48 / 254 for kernels whose top register is R45 / R251. So the
    requirement is a margin above the top register, not evenness.
    Widths: operands of HMMA, 64-bit loads/stores, IMAD.WIDE and CS2R are register pairs; a 128-bit load
    writes four registers."""
    import re
    top = 0
    for t in lines:
        t = re.sub(r"^@!?P\w\s+", "", t.strip())
        parts = t.split(None, 1)
        if len(parts) < 2: continue
        mn, ops = parts
        for k, o in enumerate(ops.split(",")):
            for r in re.findall(r"\bR(\d+)\b", o):
                w = 1
                if mn.startswith("HMMA") or mn.startswith("CS2R"): w = 2
                elif ".128" in mn and k == 0: w = 4
                elif ".64" in mn and "[" not in o: w = 2
                elif "[" in o: w = 2                                   # 64-bit address
                elif mn.startswith("IMAD.WIDE") and k in (0, 3): w = 2
                top = max(top, int(r) + w - 1)
    return top + 3

class StrTab:
    def __init__(self): self.b = bytearray(b"\0"); self.idx = {}
    def add(self, s):
        if s not in self.idx: self.idx[s] = len(self.b); self.b += s.encode() + b"\0"
        return self.idx[s]

def build_cubin(kernels, toolkit_version=0x7C, sm=70):
    shstr, strtab = StrTab(), StrTab()
    secs = []   # dict(name,type,flags,link,info,align,entsize,data)
    def sec(name, typ, data, flags=0, link=0, info=0, align=1, entsize=0):
        secs.append(dict(name=name, type=typ, flags=flags, link=link, info=info, align=align, entsize=entsize, data=bytes(data)))
        return len(secs)            # section index (index 0 is the NULL section)
    I_SHSTR = sec(".shstrtab", SHT_STRTAB, b"")
    I_STR   = sec(".strtab", SHT_STRTAB, b"")
    I_SYM   = sec(".symtab", SHT_SYMTAB, b"", link=I_STR, align=8, entsize=24)
    I_INFO  = sec(".nv.info", SHT_CUDA_INFO, b"", link=I_SYM, align=4)
    nk = len(kernels)
    I_KINFO = [sec(f".nv.info.{k.name}", SHT_CUDA_INFO, b"", flags=0x40, link=I_SYM, align=4) for k in kernels]
    I_CG    = sec(".nv.callgraph", SHT_CUDA_CALLGRAPH, struct.pack("<8i", 0, -1, 0, -2, 0, -3, 0, -4), link=I_SYM, align=4, entsize=8)
    I_RA    = sec(".nv.rel.action", SHT_CUDA_RELOCINFO, bytes.fromhex("73000000000000000000001125000536"), align=8, entsize=8)
    first_load = len(secs) + 1
    I_C2, I_C0 = [None] * nk, [None] * nk
    for i, k in enumerate(kernels):
        if k.const2: I_C2[i] = sec(f".nv.constant2.{k.name}", SHT_PROGBITS, k.const2, flags=0x42, align=4)
        I_C0[i] = sec(f".nv.constant0.{k.name}", SHT_PROGBITS, bytes(PARAM_BASE + k.param_bytes), flags=0x42, align=4)
    I_TEXT = [sec(f".text.{k.name}", SHT_PROGBITS, k.text, flags=0x6, link=I_SYM, align=0x80) for k in kernels]
    for i in range(nk):
        secs[I_KINFO[i] - 1]["info"] = I_TEXT[i]
        secs[I_C0[i] - 1]["info"] = I_TEXT[i]
        if I_C2[i]: secs[I_C2[i] - 1]["info"] = I_TEXT[i]

    # ---- symbols: section symbols (local) then kernel entry symbols (global)
    syms = [(0, 0, 0, 0, 0, 0)]                                  # name, info, other, shndx, value, size
    def secsym(idx): syms.append((strtab.add(secs[idx - 1]["name"]), 3, 0, idx, 0, 0)); return len(syms) - 1
    S_C0 = []
    for i in range(nk):
        secsym(I_TEXT[i])
        if I_C2[i]: secsym(I_C2[i])
        S_C0.append(secsym(I_C0[i]))
    secsym(I_CG); secsym(I_RA)
    first_global = len(syms)
    S_FN = []
    for i, k in enumerate(kernels):
        syms.append((strtab.add(k.name), 0x12, 0x10, I_TEXT[i], 0, len(k.text))); S_FN.append(len(syms) - 1)   # GLOBAL FUNC, STO_CUDA_ENTRY
    secs[I_SYM - 1]["data"] = b"".join(struct.pack("<IBBHQQ", *s) for s in syms)
    secs[I_SYM - 1]["info"] = first_global

    # ---- .nv.info
    g = b""
    for i, k in enumerate(kernels):
        g += sval(EIATTR_REGCOUNT, S_FN[i], k.regcount) + sval(EIATTR_MIN_STACK_SIZE, S_FN[i], 0) + sval(EIATTR_FRAME_SIZE, S_FN[i], 0)
        secs[I_TEXT[i] - 1]["info"] = S_FN[i] | (k.regcount << 24)
        b = sval(EIATTR_SW_WAR, 1) + sval(EIATTR_CUDA_API_VERSION, toolkit_version)
        b += sval(EIATTR_PARAM_CBANK, S_C0[i], PARAM_BASE | (k.param_bytes << 16))
        b += hval(EIATTR_CBANK_PARAM_SIZE, k.param_bytes)
        for o in reversed(range(len(k.param_sizes))):
            b += sval(EIATTR_KPARAM_INFO, 0, o | (k.param_offsets[o] << 16), 0x1F000 | (k.param_sizes[o] << 18))
        if k.wmma: b += nval(EIATTR_WMMA_USED)
        b += hval(EIATTR_MAXREG_COUNT, 0xFF)
        if k.warp_wide_offsets: b += sval(EIATTR_INT_WARP_WIDE_INSTR_OFFSETS, *k.warp_wide_offsets)
        b += sval(EIATTR_EXIT_INSTR_OFFSETS, *k.exit_offsets)
        secs[I_KINFO[i] - 1]["data"] = b
    secs[I_INFO - 1]["data"] = g
    for s in secs: s["name_off"] = shstr.add(s["name"])
    secs[I_SHSTR - 1]["data"] = bytes(shstr.b)
    secs[I_STR - 1]["data"] = bytes(strtab.b)

    # ---- file layout
    out = bytearray(64)
    for s in secs:
        a = max(s["align"], 1)
        out += bytes(-len(out) % a)
        s["off"] = len(out); out += s["data"]
    load_off, load_end = secs[first_load - 1]["off"], len(out)
    out += bytes(-len(out) % 64)
    shoff = len(out)
    out += bytes(64)
    for s in secs:
        out += struct.pack("<IIQQQQIIQQ", s["name_off"], s["type"], s["flags"], 0, s["off"], len(s["data"]),
                           s["link"], s["info"], s["align"], s["entsize"])
    phoff = len(out); phsz = 3 * 56
    ph = lambda t, off, sz: struct.pack("<IIQQQQQQ", t, 5, off, 0, 0, sz, sz, 8)
    out += ph(6, phoff, phsz) + ph(1, load_off, load_end - load_off) + ph(1, phoff, phsz)
    ident = b"\x7fELF" + bytes([2, 1, 1, 0x33, 7]) + bytes(7)
    flags = (sm << 16) | 0x0500 | sm            # 64-bit addressing | unified texmode, real+virtual SM
    out[0:64] = ident + struct.pack("<HHIQQQIHHHHHH", 2, 0xBE, toolkit_version, 0, phoff, shoff, flags,
                                    64, 56, 3, 64, len(secs) + 1, I_SHSTR)
    return bytes(out)
