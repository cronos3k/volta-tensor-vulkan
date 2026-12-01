#!/usr/bin/env python3
"""gv100_gpc_clock.py -- read / set the GV100 (Volta) GPC NAFLL frequency from userspace, host MMIO only.

EXPERIMENTAL.  Frequency only: the core voltage (VID PWM) is never touched.

  gv100_gpc_clock.py <bdf>              show the four NAFLL domains, VID PWM, temperature
  gv100_gpc_clock.py <bdf> <ndiv>       ramp the GPC NAFLL to <ndiv>   (f = ndiv * 7.5 MHz)

Register map (GPC NAFLL at 0x132a00, SW_FREQ_REQ at +0x58, NDIV in bits 12:4, SW override in
bits 3:2) and the ramp procedure (steps of 16 NDIV) follow the open nvdriver project
(src/nvidia/src/gpu/gv100_p0_boost.rs).  The 7.5 MHz/NDIV scale was cross-checked on a TITAN V
against nvidia-smi under the stock driver (NDIV 161 <-> 1200 MHz, 219 <-> 1642 MHz).

Safety limits enforced here:
  * only with nouveau bound to the device and PMC_BOOT_0 == GV100
  * NDIV limited to [74, 160]: 74 is the VBIOS boot value (555 MHz); 160 (1200 MHz) is a frequency
    the stock driver was observed to run on this card at a LOWER VID duty (0x40) than the VBIOS
    boot duty (0x43), so no voltage change is needed for it.
  * refuses above 85 C.
"""
import mmap, os, struct, sys, time

GPC = 0x132a00
DOMAINS = (("XBAR", 0x136400), ("NVD", 0x136600), ("SYS", 0x136e00), ("GPC", GPC))
CTRL, SW_FREQ_REQ = 0x00, 0x58
NDIV_MASK, OVERRIDE = 0x1ff0, 0xc
NDIV_MIN, NDIV_MAX = 74, 160

def main():
    bdf = sys.argv[1]
    target = int(sys.argv[2]) if len(sys.argv) > 2 else None
    dev = "/sys/bus/pci/devices/%s" % bdf
    drv = os.path.basename(os.path.realpath(dev + "/driver")) if os.path.exists(dev + "/driver") else "none"
    fd = os.open(dev + "/resource0", os.O_RDWR if target is not None else os.O_RDONLY)
    m = mmap.mmap(fd, 0x1000000, mmap.MAP_SHARED, mmap.PROT_READ | (mmap.PROT_WRITE if target is not None else 0))
    rd = lambda a: struct.unpack_from("<I", m, a)[0]
    wr = lambda a, v: struct.pack_into("<I", m, a, v)
    ndiv = lambda base: (rd(base + SW_FREQ_REQ) >> 4) & 0x1ff

    def show():
        print("driver=%s boot0=%08x temp=%dC vid_pwm period=%#x duty=%#x" %
              (drv, rd(0), rd(0x20400) & 0x1ff, rd(0x20340) & 0xfff, rd(0x20344) & 0xfff))
        for name, base in DOMAINS:
            print("  %-4s ctrl=%08x sw_freq_req=%08x ndiv=%3d -> %6.1f MHz" %
                  (name, rd(base + CTRL), rd(base + SW_FREQ_REQ), ndiv(base), ndiv(base) * 7.5))

    show()
    if target is None:
        return
    if rd(0) != 0x140000a1: sys.exit("not a GV100")
    if drv != "nouveau": sys.exit("refusing: device is bound to '%s', not nouveau" % drv)
    if not NDIV_MIN <= target <= NDIV_MAX: sys.exit("refusing: ndiv outside [%d, %d]" % (NDIV_MIN, NDIV_MAX))
    if (rd(0x20400) & 0x1ff) >= 85: sys.exit("refusing: too hot")
    if (rd(GPC + CTRL) & 0x00010001) != 0x00010001: sys.exit("refusing: GPC NAFLL not enabled/locked")
    cur = ndiv(GPC)
    while cur != target:
        cur = min(cur + 16, target) if cur < target else max(cur - 16, target)
        req = rd(GPC + SW_FREQ_REQ)
        wr(GPC + SW_FREQ_REQ, (req & ~(NDIV_MASK | OVERRIDE) & 0xffffffff) | (cur << 4) | OVERRIDE)
        time.sleep(0.002)
    print("-> GPC ramped to ndiv %d" % target)
    show()

main()
