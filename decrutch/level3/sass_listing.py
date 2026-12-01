"""Parser for `cuobjdump -sass` listings (text + the hex words it prints as comments)."""
import re
INS = re.compile(r"\s+/\*([0-9a-f]{4,})\*/\s+(.*?);\s*(?:/\* 0x([0-9a-f]{16}) \*/)?\s*$")
HEX = re.compile(r"\s+/\* 0x([0-9a-f]{16}) \*/\s*$")

def parse(path):
    """-> {function: [(addr, text, lo64, hi64), ...]}"""
    funcs, cur, lines = {}, None, open(path).read().split("\n")
    for i, l in enumerate(lines):
        m = re.match(r"\s+Function : (\S+)", l)
        if m: cur = funcs.setdefault(m.group(1), []); continue
        m = INS.match(l)
        if m and m.group(3) and cur is not None:
            hi = HEX.match(lines[i + 1])
            cur.append((int(m.group(1), 16), " ".join(m.group(2).split()), int(m.group(3), 16), int(hi.group(1), 16)))
    return funcs

def text_bytes(ins):
    import struct
    return b"".join(struct.pack("<QQ", lo, hi) for _, _, lo, hi in ins)
