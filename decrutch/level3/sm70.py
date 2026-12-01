"""SM70 (Volta) instruction encoder for the subset of SASS needed by tensor GEMM kernels.
Pure Python; no NVIDIA tool is invoked. An instruction is 128 bits:

  [0:12)   opcode + operand-form     [12:15) guard predicate, [15] negate
  [16:24)  Rd     [24:32) Ra         [32:40) Rb  or [32:64) imm32  or cbuf: [38:54) offset, [54:59) bank
  [64:72)  Rc     [72:105) per-opcode modifier bits, predicate operands, shift counts, ...
  [105:109) stall  [109] yield  [110:113) write-barrier  [113:116) read-barrier  [116:122) wait mask
  [122:126) operand-reuse flags

Operand fields are placed by the hand-written slot layouts in layout(). Everything that is constant
for a given mnemonic + operand-kind signature (opcode, form, modifier bits) comes from sm70_table.json,
which learn_table.py derives by observing existing disassembly listings (the same way CuAssembler and
envytools obtain encodings). Assembly itself needs only this file and that table.
"""
import re, json, os

CTL_MASK = ((1 << 17) - 1) << 105
MASK128 = (1 << 128) - 1
SREGS = {"SR_TID.X": 0x21, "SR_TID.Y": 0x22, "SR_TID.Z": 0x23, "SR_CTAID.X": 0x25, "SR_CTAID.Y": 0x26,
         "SR_CTAID.Z": 0x27, "SR_LANEID": 0x00, "SRZ": 0xFF}
REUSE_BIT = {24: 122, 32: 123, 64: 124}     # by source-operand ordinal (1st, 2nd, 3rd), see slot_R(reuse=)
NEG_BIT = {24: 72, 32: 63, 64: 75}

class AsmError(Exception): pass

# ---------------------------------------------------------------- control field
def ctl_decode(word):
    c = (word >> 105) & 0x1FFFF
    stall, yld, wr, rd, wait = c & 15, (c >> 4) & 1, (c >> 5) & 7, (c >> 8) & 7, (c >> 11) & 63
    b = "".join(str(i) if wait >> i & 1 else "-" for i in range(5, -1, -1))
    f = lambda v: "-" if v == 7 else str(v)
    return f"[B{b}:R{f(rd)}:W{f(wr)}:{'Y' if yld else '-'}:S{stall:02d}]"

def ctl_encode(s):
    m = re.fullmatch(r"\[B([-0-5]{6}):R([-0-5]):W([-0-5]):([-Y]):S(\d\d)\]", s)
    if not m: raise AsmError(f"bad control field {s}")
    wait = sum(1 << int(ch) for ch in m.group(1) if ch != "-")
    g = lambda ch: 7 if ch == "-" else int(ch)
    stall = int(m.group(5))
    if stall > 15: raise AsmError("stall > 15")
    return (stall | (m.group(4) == "Y") << 4 | g(m.group(3)) << 5 | g(m.group(2)) << 8 | wait << 11) << 105

# ---------------------------------------------------------------- parsing
def split_ops(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "[": depth += 1
        if ch == "]": depth -= 1
        if ch == "," and depth == 0: out.append(cur.strip()); cur = ""
        else: cur += ch
    if cur.strip(): out.append(cur.strip())
    return out

R_RE = re.compile(r"(-|~)?(\|)?R(\d+|Z)\|?((?:\.\w+)*)$")
def kind(op):
    if R_RE.match(op): return "R"
    if re.fullmatch(r"!?P(\d|T)", op): return "P"
    if re.fullmatch(r"-?0x[0-9a-fA-F]+|-?\d+", op): return "I"
    if re.fullmatch(r"c\[0x[0-9a-f]+\]\[0x[0-9a-f]+\]", op): return "C"
    if op.startswith("["): return "M"
    if op.startswith("SR"): return "S"
    if re.fullmatch(r"[.\w$]+", op): return "L"      # label
    raise AsmError(f"cannot classify operand '{op}'")

def parse_ins(text):
    """'@!P0 MNEMONIC a, b, c' -> (guard_bits, mnemonic, [operands])"""
    text = text.strip().rstrip(";").strip()
    guard = 7 << 12
    m = re.match(r"@(!?)P(\d|T)\s+", text)
    if m:
        guard = ((7 if m.group(2) == "T" else int(m.group(2))) | (8 if m.group(1) else 0)) << 12
        text = text[m.end():]
    parts = text.split(None, 1)
    return guard, parts[0], split_ops(parts[1]) if len(parts) > 1 else []

def imm(op): return int(op, 0)
def regnum(s): return 255 if s == "Z" else int(s)

# ---------------------------------------------------------------- operand slots
def slot_R(pos, reuse=None):
    reuse = reuse or REUSE_BIT.get(pos)
    def f(op, pc):
        m = R_RE.match(op)
        if not m or m.group(2): raise AsmError(f"expected plain register, got '{op}'")
        n = regnum(m.group(3))
        if n > 255: raise AsmError("bad register")
        v = n << pos
        if m.group(1): v |= 1 << NEG_BIT[pos]
        for suf in filter(None, m.group(4).split(".")):
            if suf == "reuse" and reuse: v |= 1 << reuse
            elif suf == "ROW": pass
            elif suf == "COL" and pos == 32: v |= 1 << 74
            else: raise AsmError(f"unsupported register suffix .{suf} in '{op}'")
        return v
    return f

def slot_B(op, pc):
    k = kind(op)
    if k == "R": return slot_R(32)(op, pc)
    if k == "I":
        v = imm(op)
        if not -(1 << 31) <= v < (1 << 32): raise AsmError("imm32 out of range")
        return (v & 0xFFFFFFFF) << 32
    if k == "C":
        bank, off = (int(x, 16) for x in re.findall(r"\[0x([0-9a-f]+)\]", op))
        if off >= 1 << 16 or bank >= 32: raise AsmError("cbuf out of range")
        return off << 38 | bank << 54
    raise AsmError(f"bad source operand '{op}'")

def slot_P(pos):
    def f(op, pc):
        m = re.fullmatch(r"(!?)P(\d|T)", op)
        if not m: raise AsmError(f"expected predicate, got '{op}'")
        return ((7 if m.group(2) == "T" else int(m.group(2))) | (8 if m.group(1) else 0)) << pos
    return f

def slot_Pdst(pos):
    def f(op, pc):
        m = re.fullmatch(r"P(\d|T)", op)
        if not m: raise AsmError(f"expected predicate destination, got '{op}'")
        return (7 if m.group(1) == "T" else int(m.group(1))) << pos
    return f

def slot_I(pos, width):
    def f(op, pc):
        v = imm(op)
        if not 0 <= v < (1 << width): raise AsmError(f"immediate {op} does not fit {width} bits")
        return v << pos
    return f

def slot_M(op, pc):
    m = re.fullmatch(r"\[R(\d+|Z)(?:\+(-?0x[0-9a-f]+))?\]", op)
    if not m: raise AsmError(f"unsupported memory operand '{op}'")
    off = int(m.group(2), 16) if m.group(2) else 0
    if not -(1 << 23) <= off < (1 << 23): raise AsmError("memory offset out of range")
    return regnum(m.group(1)) << 24 | (off & 0xFFFFFF) << 40

def slot_S(op, pc):
    if op not in SREGS: raise AsmError(f"unknown special register {op}")
    return SREGS[op] << 72

def slot_REL(op, pc):
    rel = imm(op) - (pc + 16)
    if rel % 4 or not -(1 << 25) <= rel < (1 << 25): raise AsmError("branch out of range")
    return (rel & ((1 << 50) - 1)) << 32         # signed byte offset, observed sign-extended through bit 81

def slot_PLUT(op, pc):
    v = imm(op)
    if not 0 <= v < 256: raise AsmError("bad LUT")
    return (v & 7) << 64 | (v >> 3) << 72

def layout(mn, kinds):
    """operand-kind signature -> list of slot encoders (hand-written, per opcode family)"""
    root, k = mn.split(".")[0], "".join(kinds)
    R16, R24, R32, R64 = slot_R(16), slot_R(24), slot_R(32), slot_R(64)
    def need(*pats):
        if not any(re.fullmatch(p, k) for p in pats): raise AsmError(f"unsupported operand form {mn} {k}")
    if root in ("NOP", "EXIT"): need(""); return []
    if root == "BRA": need("[IL]"); return [slot_REL]
    if root in ("S2R", "CS2R"): need("RS"); return [R16, slot_S]
    if root == "MOV": need("R[RIC]"); return [R16, slot_B]
    if root == "HMMA": need("RRRR"); return [R16, R24, R32, R64]
    if root == "LDG": need("RM"); return [R16, slot_M]
    if root == "STG": need("MR"); return [slot_M, R32]
    if root == "SHF": need("RR[RI]R"); return [R16, R24, slot_B, R64]
    if root == "SHFL": need("PRR[RI][RI]") ; return [slot_Pdst(81), R16, R24, slot_B, R64] if kinds[4] == "R" else None
    if root == "ISETP": need("PPR[RIC]P"); return [slot_Pdst(81), slot_Pdst(84), R24, slot_B, slot_P(87)]
    if root == "LOP3": need("P?RR[RIC]RIP"); return ([slot_Pdst(81)] if kinds[0] == "P" else []) + [R16, R24, slot_B, R64, slot_I(72, 8), slot_P(87)]
    if root == "PLOP3": need("PPPPPII"); return [slot_Pdst(81), slot_Pdst(84), slot_P(87), slot_P(77), slot_P(68), slot_PLUT, slot_I(16, 8)]
    if root == "IMAD":
        need("RRR[RIC]P?", "RR[IC]RP?")
        s = [R16, R24, slot_R(64, 123), slot_B] if kinds[3] in "IC" else [R16, R24, slot_B, R64]
        return s + ([slot_P(87)] if len(kinds) == 5 else [])
    if root == "IADD3":
        need("RP?R[RIC]R", "RR[RIC]RPP")
        if kinds[1] == "P": return [R16, slot_Pdst(81), R24, slot_B, R64]
        return [R16, R24, slot_B, R64] + ([slot_P(87), slot_P(77)] if len(kinds) == 6 else [])
    if root == "LEA":
        sh = slot_I(75, 5)
        if re.fullmatch("RPR[RIC]I", k): return [R16, slot_Pdst(81), R24, slot_B, sh]
        if re.fullmatch("RR[RIC]RI", k): return [R16, R24, slot_B, R64, sh]
        if re.fullmatch("RR[RIC]RIP", k): return [R16, R24, slot_B, R64, sh, slot_P(87)]
        if re.fullmatch("RR[RIC]IP", k): return [R16, R24, slot_B, sh, slot_P(87)]
        if re.fullmatch("RR[RIC]I", k): return [R16, R24, slot_B, sh]
        need()
    raise AsmError(f"unknown mnemonic {mn}")

def fields(text, pc=0, labels=None):
    """-> (table key, operand-field bits incl. guard predicate)"""
    guard, mn, ops = parse_ins(text)
    if labels: ops = [hex(labels[o]) if o in labels else o for o in ops]
    kinds = [kind(o) for o in ops]
    if "L" in kinds: raise AsmError(f"undefined label in '{text}'")
    slots = layout(mn, kinds)
    if slots is None: raise AsmError(f"unsupported operand form {mn} {''.join(kinds)}")
    v = guard
    for s, o in zip(slots, ops):
        f = s(o, pc)
        if v & f: raise AsmError(f"operand fields overlap in '{text}'")
        v |= f
    return mn + "|" + "".join(kinds), v

_table = None
def table():
    global _table
    if _table is None:
        _table = {k: int(v, 16) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sm70_table.json"))).items()}
    return _table

def encode(text, ctl, pc=0, labels=None):
    """one instruction -> 128-bit int"""
    key, f = fields(text, pc, labels)
    if key not in table(): raise AsmError(f"no encoding known for form '{key}'  ({text})")
    base = table()[key]
    return base ^ f | ctl_encode(ctl)
