# open_volta — Volta tensor cores through a fully open Vulkan stack

Everything in this directory ran on a **TITAN V (GV100, SM70)** with **no NVIDIA proprietary
kernel module or userspace library attached to the card**: Linux 7.0 `nouveau` + Mesa `NVK`/`NAK`
(main, 27.0-devel) + the patches in `mesa/`. `strace` of the test hosts shows only `libvulkan.so.1`,
our `libvulkan_nouveau.so` and `/dev/dri/renderD129` being opened.

What still comes from NVIDIA at runtime: the signed GV100 falcon firmware files nouveau loads from
`linux-firmware` (`nvidia/gv100/{acr,sec2,gr,nvdec}`), which run on the card, not on the host.

## Results (all hardware-verified on the TITAN V, 2026-12-01)

| What | Result |
|---|---|
| NVK enumerates the GV100 and runs compute | yes — `NVIDIA TITAN V (NVK GV100)`, vector add bit-correct (stock Mesa 26.0.3 and main) |
| `VK_KHR_cooperative_matrix` on Volta, stock NVK | 0 configurations (Turing+ only) |
| `VK_KHR_cooperative_matrix` on Volta, NVK + `mesa/*.patch` | 2 configurations: 16x16x16 `f16*f16+f32->f32` and `f16*f16+f16->f16`, lowered to `HMMA.884` |
| `run_cm_suite.sh` (8 memory-layout combinations x 2 accumulator types x 4 sizes x 2 input modes, every element compared with the CPU) | 128/128, exact-arithmetic inputs bit-identical |
| Vulkan CTS `dEQP-VK.compute.pipeline.cooperative_matrix.*` | 354 passed, 0 failed, 17570 not supported |
| Vulkan CTS `dEQP-VK.compute.shader_object*.cooperative_matrix.*` | 708 passed, 0 failed |
| Our own SASS cubin (`../decrutch/level3/gemm_ours_blk.cubin`) through NVK's `VK_NVX_binary_import` | bit-exact |

Throughput, FP16 -> FP32 GEMM 4096^3:

| Path | GPC clock | TFLOP/s |
|---|---|---:|
| proprietary driver, `VK_NV_cuda_kernel_launch`, our cubin | 1642 MHz (P0) | 39.9 |
| open stack, `VK_NVX_binary_import`, same cubin | 555 MHz (VBIOS boot) | 14.1 |
| open stack, same cubin, after `gv100_gpc_clock.py 0000:0e:00.0 160` | 1200 MHz | 28.2 (burst), 25.3 (sustained 70 s) |
| open stack, standard coopmat SPIR-V (`../vkcoop_gemm/gemm.spv`), NAK codegen | 555 MHz | 13.6 |
| open stack, standard coopmat SPIR-V, NAK codegen | 1200 MHz | 20.4 (23.5 at 2048^3) |
| (same shader before the fourth patch) | 555 / 1200 MHz | 4.7 / 7.5 |

The proprietary driver at the same clock is no faster than the open stack with the same kernel
(about 16 TFLOP/s while its clock was still near 600 MHz); the remaining gap is clocks.

The standard-SPIR-V path is now at 96 % of our hand-scheduled cubin at 555 MHz and 71-82 % at
1200 MHz. What got it there (fourth patch): B kept in the `b.ROW` operand layout so row-major A
and B fragments are 64-bit loads instead of 16-bit ones, short accumulate-chain latency between
slices, yield + operand-reuse flags on the STEPs, and letting a burst of loads share write
barriers instead of stalling on the oldest of the six. What still separates it from the cubin:

* 32 loads plus ~90 address/ALU instructions per loop iteration against 24 loads and a handful
  of pointer bumps; NAK recomputes every fragment address from the lane id inside the loop
  (no loop-invariant hoisting, 64-bit base + 32-bit offset per chunk, no 128-bit loads).
* The four 64-bit pieces of an A fragment are loaded through one address register pair which
  the register allocator reuses as a destination, so they are partly serialised.
* At 1200 MHz only the shader-core clock is raised; memory latency in core cycles more than
  doubles, so everything that delays or serialises loads costs more than at 555 MHz, and
  4096^3 is slower than 2048^3.

Blocking is a property of the shader, not of the driver: the one-tile-per-subgroup shader
(`cm_tile.comp`) went from 1.4 to 3.6 TFLOP/s at 555 MHz (7.0 at 1200 MHz) and stays
memory-bound because it reloads A and B for every 16 HMMAs.

## What the Mesa patches do (`mesa/`, four commits on top of Mesa main 0bcc50d)

* `HmmaSize::M8N8K4(step)` in NAK: opcode `0x236`, B operand `.ROW` (bit 74 clear; set = `.COL`),
  f32 accumulator bits 76/78, STEP in bits 79..80.
* cooperative-matrix lowering for SM70: a 16x16x16 muladd is 4 k-slices x 4 STEPs (f32 accumulator)
  or 4 x 2 STEPs (f16 accumulator); Volta fragment layouts for load/store; f16 <-> f32 accumulator
  conversion shuffle.
* NVK advertises the two configurations on SM70.

Three hardware facts that were not in our earlier notes and cost a failing test each:

1. **The f16 accumulator fragment is laid out differently from the f32 one**: lane `l` holds row
   `8*g1 + 4*hi + lo`, columns `8*g2 + 0..7` (probed with `CM_PROBE=1 ./cm_verify ...`).
2. **The STEPs of one slice must stay together and in order.** If the scheduler emits STEP0 of four
   slices and then the four STEP1s, the result is garbage. NAK now serialises them.
3. **The write barrier of an HMMA.884 is not sufficient.** A consumer issued fewer than ~10 cycles
   after an `HMMA.884.F16.F16` reads the old accumulator even though it waited for the barrier.
   NAK now uses 13 / 10 cycles (f16 / f32), the RedirectedHMMA_884 values of its SM75 tables.

A fourth thing learned while optimising: deriving the other elements of a fragment from one
base pointer with a byte-stride deref cast passed every buffer test but broke all workgroup
(shared memory) CTS cases, so that shortcut was dropped.

The load-barrier sharing touches NAK's generic scheduler and is enabled for SM70 only; besides
the cooperative-matrix groups, `compute.pipeline.basic` (83 passed), `ssbo.layout.single_basic_type`
(909 passed) and `ssbo.layout.random.all_shared_buffer` (50 passed) were rerun with it, 0 failures.

Not done: other matrix sizes, int8 (no IMMA on Volta). Not submitted upstream.

## Clocks

nouveau has no clock or voltage code for GV100 (`pstate` in debugfs returns ENODEV), so the card
stays at the VBIOS boot clock: all four NAFLL domains at NDIV 74 = 555 MHz.

`gv100_gpc_clock.py` raises the GPC (shader core) NAFLL from userspace with plain BAR0 writes —
no firmware, no signature involved. Register map and ramp procedure are taken from the open
nvdriver project (`src/nvidia/src/gpu/gv100_p0_boost.rs`); the 7.5 MHz/NDIV scale was checked
against `nvidia-smi` on this card (NDIV 161 = 1200 MHz, 219 = 1642 MHz).

The script only changes frequency and is capped at NDIV 160 (1200 MHz): the stock driver was
observed running this card at 1207 MHz with a *lower* VID PWM duty (0x40) than the VBIOS boot duty
(0x43), so that range needs no voltage change. At 1200 MHz the 128-case suite and the CTS group
pass unchanged and 70 s of tensor load stayed at 57 C. Going to the stock P0 (1642 MHz here, duty
0x5d..0x5f) requires raising the core voltage, which this script deliberately does not do.

It is a root-only experiment, not a driver: nothing lowers the clock again if the card gets hot,
and the setting is lost on reset. The proper home for this is a GV100 clk/volt subdev in nouveau.

One nouveau limit to know about: a submitted job is killed after 10 s (`job timeout`), so keep
individual command buffers shorter than that at these clocks.

## Reproduce

```bash
# Mesa: main + mesa/*.patch, NVK only
meson setup build mesa-src -Dvulkan-drivers=nouveau -Dgallium-drivers= -Dplatforms= -Dbuildtype=release
ninja -C build
export VK_DRIVER_FILES=$PWD/build/src/nouveau/vulkan/nouveau_devenv_icd.x86_64.json

./to_nouveau.sh                 # unbind 0e:00.0 from nvidia.ko, bus reset, bind nouveau (edit the BDF)
./build.sh
./vecadd vecadd.spv 1
./run_cm_suite.sh TITAN         # 128 cases
./cm_verify cm_tile_010.spv TITAN 0 1 0 4096 4096 4096 0 5
NVK_EXPERIMENTAL=dlss ./vknvx_gemm ../decrutch/level3/gemm_ours_blk.cubin gemm_ours_blk 64 1 4096 4096 4096 10
sudo python3 gv100_gpc_clock.py 0000:0e:00.0          # show clocks
sudo python3 gv100_gpc_clock.py 0000:0e:00.0 160      # GPC -> 1200 MHz (74 = back to boot)
./to_nvidia.sh                  # give the card back to the stock driver
```

`results/` holds the raw logs of the runs quoted above.
