#!/usr/bin/env python3
"""gen_sass.py -- emit a register-blocked Volta HMMA.884 GEMM directly as SM70 SASS (.sasm for sasm.py).

Everything in the output -- instruction selection, register allocation, and the scheduling/control
field of every instruction -- is decided by this script. No compiler output is read or copied.
Pure stdlib.   usage: gen_sass.py > gemm_ours_blk.sasm

Kernel gemm_ours_blk(A, B, C, M, N, K): C (MxN f32) = A (MxK f16) * B (KxN f16), row-major.
One warp computes a 64x64 output block = 4x4 tiles of 16x16, all 16 accumulator tiles kept in
registers (128 regs); grid = (N/64/warps, M/64), block = 32*warps. Operands come straight from global
memory with 128/64-bit loads (no shared-memory staging: every lane loads exactly the 4 halves it
feeds to HMMA, so there is nothing to re-shuffle).

Per-lane HMMA.884 operand layout (measured, ../../hmma_sass):  lo = lane&3, hi = lane>>4,
g1 = (lane>>2)&1, g2 = (lane>>3)&1
  A operand slice s : A[row0 + 16*i + 8*g1 + 4*hi + lo][k+4s .. k+4s+3]            (64 bit)
  B operand slice s : B[k + 4s + lo][col0 + 16*j + 8*g2 + 4*hi .. +3]              (64 bit)
  accumulator pairs : STEP0 C[r][c..c+1], STEP1 C[r+2][c..c+1], STEP2 C[r][c+4..c+5], STEP3 C[r+2][c+4..c+5]
                      r = row0 + 16*i + 8*g1 + 4*hi + (lane&1), c = col0 + 16*j + 8*g2 + (lane&2)

Register map
  R0 scratch, R1 stack pointer (convention), R2 lane, R3 row0, R4 col0, R5 row0+8*g1+4*hi,
  R6 col0+8*g2, R7 lo, R8 hi, R9..R15 scratch, R16/R17/R18 constants 8/32/64, R19 iterations left
  R20+2i  : 64-bit pointer into A for tile row i      R28+2s : 64-bit pointer into B for k-slice s
  R40+8i+2s  : A operand, tile row i, slice s         R72+8j+2s : B operand, tile column j, slice s
  R104+8*(4i+j)+2n : accumulator pair n of tile (i,j) R232.. : C store pointers

Schedule (one loop iteration = 16 columns of A / 16 rows of B = 256 HMMA):
  * HMMAs are issued every 2 cycles. The 4 k-slices of one tile are chained on the same accumulators:
    STEP3 raises barrier 5, the next slice's STEP0 waits for it. Moving to the next tile needs no wait.
  * Default ("burst, lazy wait"): all 24 loads of the iteration are issued at the top in order of first
    use, on four data barriers: {A row 0, B col 0} -> 2, B col 1 -> 1, B col 2 -> 3, {B col 3, A rows 1-3}
    -> 4. Tile (0,0) waits only for barrier 2, tiles (0,1) (0,2) (0,3) for 1, 3, 4: the HMMA stream starts
    as soon as its first operands land instead of after all of them (measured: 40 vs 35 TFLOP/s when the
    first HMMA waits for all four barriers).
  * GEN_PIPELINE=1 selects an alternative that software-pipelines the loads one tile ahead, woven between
    HMMAs ("HMMA stall 1 + load stall 1"), pre-loads predicated off on the last iteration. It is correct
    but measured slower (32 TFLOP/s), so it is not the default.
  * Barrier 0 = address registers of a load still being read (pointer bumps wait on it); barrier 5 also
    covers HMMA source registers still being read (the last HMMA group raises it as a read barrier, the
    first load of the next iteration waits on it).
  * 64-bit pointer bumps are single IMAD.WIDE.U32 (const * imm/c[] + pointer): no carry predicates.
"""
import os
TB = 4
PIPELINE = os.environ.get("GEN_PIPELINE", "0") == "1"    # see "Schedule" above
out = []
def ctl(wait=(), r=None, w=None, y=True, s=1):
    b = "".join(str(i) if i in wait else "-" for i in range(5, -1, -1))
    f = lambda v: "-" if v is None else str(v)
    return f"[B{b}:R{f(r)}:W{f(w)}:{'Y' if y else '-'}:S{s:02d}]"
def I(text, **kw): out.append(f"    {ctl(**kw)}  {text} ;")
def slow(text, **kw): I(text, y=False, s=kw.pop("s", 8), **kw)      # one-off code: generous fixed stall
def label(n): out.append(f"{n}:")

pA = lambda i: 20 + 2 * i
pB = lambda s: 28 + 2 * s
fA = lambda i, s: 40 + 8 * i + 2 * s
fB = lambda j, s: 72 + 8 * j + 2 * s
acc = lambda i, j, n: 104 + 8 * (TB * i + j) + 2 * n
B_BAR = {0: 4, 1: 1, 2: 3, 3: 2}                 # data barrier of B tile-column j
A_BAR = 2
cM, cN, cK = "c[0x0][0x178]", "c[0x0][0x17c]", "c[0x0][0x180]"

def load_A(i, guard="", wait=(), s=1):
    return [(f"{guard}LDG.E.128.SYS R{fA(i, 2 * h)}, [R{pA(i)}{'+0x10' if h else ''}]", dict(wait=wait, r=0, w=A_BAR, s=s)) for h in (0, 1)]
def load_B(j, guard="", wait=(), s=1):
    return [(f"{guard}LDG.E.64.SYS R{fB(j, sl)}, [R{pB(sl)}{'+' + hex(32 * j) if j else ''}]", dict(wait=wait, r=0, w=B_BAR[j], s=s)) for sl in range(4)]
bump_A = lambda i: (f"IMAD.WIDE.U32 R{pA(i)}, R16, 0x4, R{pA(i)}", dict(wait=(0,)))          # += 32 bytes  (16 halves)
bump_B = lambda s: (f"IMAD.WIDE.U32 R{pB(s)}, R17, {cN}, R{pB(s)}", dict(wait=(0,)))         # += 32*N bytes (16 rows)

def tile(i, j, data_wait, side):
    """16 HMMA of tile (i,j); `side` instructions are woven in after every second HMMA from slice 1 on."""
    side = list(side)
    assert len(side) <= 6
    last_tile = (i, j) == (TB - 1, TB - 1)
    for idx in range(16):
        s, n = divmod(idx, 4)
        wait = (tuple(data_wait) if s == 0 else (5,)) if n == 0 else ()
        w = 5 if (n == 3 and s < 3) else None           # a later slice of this tile depends on us
        r = 5 if (s == 3 and i == TB - 1) else None     # last readers of B operands: guard them against the pre-loads
        if last_tile and s == 3: r = w = 5              # everything settled before the back-edge / the stores
        ru = ".reuse" if n < 3 else ""
        woven = idx >= 5 and idx % 2 == 1 and side
        a, b, c = fA(i, s), fB(j, s), acc(i, j, n)
        I(f"HMMA.884.F32.F32.STEP{n} R{c}, R{a}{ru}.ROW, R{b}{ru}.ROW, R{c}", wait=wait, r=r, w=w, s=1 if woven else 2)
        if woven:
            t, kw = side.pop(0); I(t, **kw)
    assert not side

out.append("// generated by gen_sass.py -- do not edit; see the generator for the design notes")
out.append(".kernel gemm_ours_blk\n.params 8 8 8 4 4 4")
# ------------------------------------------------------------------ prologue (runs once: conservative stalls)
slow("IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]")
I("@!PT SHFL.IDX PT, RZ, RZ, RZ, RZ")
I("S2R R0, SR_TID.X", w=0)
I("S2R R11, SR_CTAID.X", w=1)
I("S2R R3, SR_CTAID.Y", w=2)
slow("IMAD.MOV.U32 R9, RZ, RZ, c[0x0][0x0]")
slow("SHF.R.U32.HI R9, RZ, 0x5, R9")                       # warps per block
slow("SHF.R.U32.HI R4, RZ, 0x5, R0", wait=(0,))            # warp index
slow("IMAD R4, R9, R11, R4", wait=(1,))
slow(f"IMAD.SHL.U32 R4, R4, {hex(16 * TB)}, RZ")           # col0
slow(f"IMAD.SHL.U32 R3, R3, {hex(16 * TB)}, RZ", wait=(2,))  # row0
slow(f"ISETP.GE.AND P0, PT, R4, {cN}, PT")
slow(f"ISETP.GE.OR P0, PT, R3, {cM}, P0", s=12)
I("@P0 EXIT", s=5)
slow("LOP3.LUT R2, R0, 0x1f, RZ, 0xc0, !PT")               # lane
slow("LOP3.LUT R7, R2, 0x3, RZ, 0xc0, !PT")                # lo
slow("SHF.R.U32.HI R8, RZ, 0x4, R2")                       # hi
slow("SHF.R.U32.HI R9, RZ, 0x2, R2")
slow("LOP3.LUT R9, R9, 0x1, RZ, 0xc0, !PT")                # g1
slow("SHF.R.U32.HI R10, RZ, 0x3, R2")
slow("LOP3.LUT R10, R10, 0x1, RZ, 0xc0, !PT")              # g2
slow("IMAD R5, R9, 0x8, R3")
slow("IMAD R5, R8, 0x4, R5")                               # row0 + 8*g1 + 4*hi
slow("IMAD R6, R10, 0x8, R4")                              # col0 + 8*g2
slow("IMAD R14, R8, 0x4, R6")                              # B column of this lane (R15 = 0)
slow("IMAD.MOV.U32 R15, RZ, RZ, RZ")
slow("IMAD.IADD R11, R5, 0x1, R7")                         # A row of this lane, tile row 0
slow("IMAD.MOV.U32 R16, RZ, RZ, 0x8")
slow("IMAD.MOV.U32 R17, RZ, RZ, 0x20")
slow("IMAD.MOV.U32 R18, RZ, RZ, 0x40")
slow(f"IMAD.WIDE.U32 R12, R11, {cK}, RZ")
slow("LEA R20, P1, R12, c[0x0][0x160], 0x1")
slow("LEA.HI.X R21, R12, c[0x0][0x164], R13, 0x1, P1")     # &A[row][0]
for i in range(1, TB): slow(f"IMAD.WIDE.U32 R{pA(i)}, R17, {cK}, R{pA(i - 1)}")      # 16 rows further: +32*K bytes
slow(f"IMAD.WIDE.U32 R12, R7, {cN}, R14")
slow("LEA R28, P1, R12, c[0x0][0x168], 0x1")
slow("LEA.HI.X R29, R12, c[0x0][0x16c], R13, 0x1, P1")     # &B[lo][col]
for s in range(1, 4): slow(f"IMAD.WIDE.U32 R{pB(s)}, R16, {cN}, R{pB(s - 1)}")       # 4 rows further: +8*N bytes
for i in range(TB):
    for j in range(TB):
        for n in range(4): I(f"CS2R R{acc(i, j, n)}, SRZ")
slow(f"IMAD.MOV.U32 R19, RZ, RZ, {cK}")
slow("SHF.R.U32.HI R19, RZ, 0x4, R19")                     # iterations = K/16
slow("ISETP.NE.AND P0, PT, R19, RZ, PT", s=12)
I("@!P0 BRA .L_store", s=5)
if PIPELINE:
    for t, kw in load_A(0, s=4) + load_B(0, s=4) + load_B(1, s=4) + load_B(2, s=4): I(t, **kw)   # operands the first tiles need
# ------------------------------------------------------------------ main loop
label(".L_loop")
if not PIPELINE:
    LS = int(os.environ.get("GEN_LDG_STALL", "4"))
    burst = load_A(0, s=LS) + load_B(0, s=LS) + load_B(1, s=LS) + load_B(2, s=LS) + load_B(3, s=LS) + sum((load_A(i, s=LS) for i in range(1, TB)), [])
    burst[0][1]["wait"] = (5,)
    for t, kw in burst[2:6]: kw["w"] = 2                       # B column 0 shares the first tile's barrier
    for t, kw in burst[14:]: kw["w"] = 4                       # B column 3 and the later tile rows of A: needed last
    for t, kw in burst: I(t, **kw)
    for t, kw in [bump_A(i) for i in range(TB)] + [bump_B(s) for s in range(4)]: I(t, **kw)
    I("IADD3 R19, R19, -0x1, RZ", s=5, y=False)
    I("ISETP.NE.AND P1, PT, R19, RZ, PT")
for i in range(TB):
    for j in range(TB):
        side, wait = [], ()
        if not PIPELINE:
            tile(i, j, {(0, 0): (2,), (0, 1): (1,), (0, 2): (3,), (0, 3): (4,)}.get((i, j), ()), [])
            continue
        if i == 0: wait = {0: (A_BAR, B_BAR[0]), 1: (B_BAR[1],), 2: (B_BAR[2],), 3: (B_BAR[3],)}[j]
        elif j == 0: wait = (A_BAR,)
        if (i, j) == (0, 0): side += load_B(3, wait=(5,))            # last B column of this iteration
        if j == 0 and i + 1 < TB: side += load_A(i + 1)              # next tile row's A
        if j == 1: side += [bump_A(i + 1)] if i + 1 < TB else []
        if (i, j) == (0, 1): side += [bump_A(0)]
        if (i, j) == (1, 2): side += [bump_B(s) for s in range(4)]
        if (i, j) == (1, 3):
            side += [("IADD3 R19, R19, -0x1, RZ", {}), ("NOP", {}), ("ISETP.NE.AND P1, PT, R19, RZ, PT", {})]   # P1 = another iteration follows
        if i == TB - 1:                                              # pre-loads for the next iteration, if there is one
            if j == 0: side += load_A(0, guard="@P1 ")
            else: side += load_B(j - 1, guard="@P1 ", wait=(5,))
        tile(i, j, wait, side)
I("@P1 BRA .L_loop", wait=(5,), s=5)
# ------------------------------------------------------------------ store the 16 accumulator tiles
label(".L_store")
slow("LOP3.LUT R11, R2, 0x1, RZ, 0xc0, !PT", wait=(5,))
slow("IMAD.IADD R11, R11, 0x1, R5")                        # C row
slow("LOP3.LUT R14, R2, 0x2, RZ, 0xc0, !PT")
slow("IMAD.IADD R14, R14, 0x1, R6")                        # C column (R15 = 0)
slow("IMAD.MOV.U32 R15, RZ, RZ, RZ")
slow(f"IMAD.WIDE.U32 R12, R11, {cN}, R14")
P = lambda i: 232 + 4 * i
slow(f"LEA R{P(0)}, P1, R12, c[0x0][0x170], 0x2")
slow(f"LEA.HI.X R{P(0) + 1}, R12, c[0x0][0x174], R13, 0x2, P1")          # &C[row][col]
for i in range(TB):
    if i: slow(f"IMAD.WIDE.U32 R{P(i)}, R18, {cN}, R{P(i - 1)}")         # 16 rows down: +64*N bytes
    slow(f"IMAD.WIDE.U32 R{P(i) + 2}, R16, {cN}, R{P(i)}")              # 2 rows down:  +8*N bytes
for i in range(TB):
    for j in range(TB):
        o = 64 * j
        for base, n, d in ((P(i), 0, o), (P(i), 2, o + 16), (P(i) + 2, 1, o), (P(i) + 2, 3, o + 16)):
            I(f"STG.E.64.SYS [R{base}{'+' + hex(d) if d else ''}], R{acc(i, j, n)}", s=4)
I("EXIT", s=5)
label(".L_trap")
I("BRA .L_trap", y=False, s=0)
out.append(".endkernel")
print("\n".join(out))
