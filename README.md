# volta-tensor-vulkan

**NVIDIA Volta (V100 / Titan V) tensor cores from Vulkan — including a fully open stack, conformance-tested.**

NVIDIA's Volta tensor cores are usable from CUDA but locked out of the standard Vulkan path: `VK_KHR_cooperative_matrix` reports **zero** configurations on Volta, while Turing and later expose the full set. This repository shows the lock is a driver-software choice, not silicon, and then removes it three different ways — up to and including a path with **no proprietary NVIDIA driver, compiler, or runtime at all**.

Everything here was built and measured on real hardware: Ubuntu 26.04, Linux 7.0, an NVIDIA **Titan V** (GV100, SM70) and an **RTX 3060** (GA106), proprietary driver 580.178.04 and the open Mesa/nouveau stack. Build it, run it, check the numbers.

![The test bench: the NVIDIA Titan V (GV100, top) and the RTX 3060 (bottom) — every number in this repository was measured on these cards.](docs/titan-v-testbench.jpg)

---

## TL;DR

| Result | Stack | Correct? | Throughput (Titan V) |
|---|---|---|---:|
| **Standard coopmat on Volta, fully open** | nouveau + Mesa NVK/NAK (patched) | **Vulkan CTS: 354 pass / 0 fail**, bit-exact | 13.6 TF (555 MHz) · 20.4 TF (1200 MHz) |
| Our own cubin, open runtime | nouveau + NVK `VK_NVX_binary_import` | bit-exact | 14.1 TF (555) · 28.7 TF (1200) |
| Our own cubin, no NVIDIA compiler in the build | proprietary driver + our SASS→cubin toolchain | bit-exact | ~39.9 TF (P0, 1642 MHz) |
| The lock, measured | any driver | — | see below |

The open path is **conformance-tested** — it passes Khronos's own `dEQP-VK.compute.pipeline.cooperative_matrix.*`. The remaining distance to the proprietary driver's throughput is **clock speed, not correctness** (see *Clocks*, below).

---

## 1. The lock, measured — `coopmat_probe/`, `vkcoop_gemm/`

Same machine, same driver, same binary:

| Device | Architecture | `VK_KHR_cooperative_matrix` configs | coopmat GEMM |
|---|---|---:|---|
| RTX 3060 | Ampere (GA106) | **11** | runs — 19.9 TFLOP/s FP16→FP32, verified |
| Titan V | Volta (GV100) | **0** | refused — no tensor config exposed |
| llvmpipe | CPU (Mesa) | 4 | software, for contrast |

NVIDIA's Vulkan driver gives a CPU software rasterizer four cooperative-matrix configs and a tensor-core Titan V zero. That is policy, not silicon.

**Forcing it (`analysis/FORCING.md`).** The config/feature check is only enforced at device creation. Bypass it and submit a coopmat shader to the Titan V anyway, and the proprietary driver **compiles and runs it** — `HMMA` executes at ~17.6 TFLOP/s — but the output is wrong: it runs Volta's native **8×8×4** op with Turing's **16×8×16** fragment layout, scrambling the result. The tensor cores fire; the closed compiler simply lays the fragments out wrong for SM70. That is the lock — a broken codegen path, not a disabled unit.

---

## 2. The fully open path — `open_volta/`

The headline. **No proprietary NVIDIA driver, compiler, or runtime** — just nouveau and Mesa, with cooperative-matrix support taught to emit Volta's instruction.

Mesa's Vulkan driver **NVK** enumerates the GV100 (`NVIDIA TITAN V (NVK GV100)`) and runs compute today; nouveau 7.0 drives Volta with a no-firmware GSP stub. Stock NAK (Mesa's compiler backend), however, hardwires the cooperative-matrix instruction to Turing (opcode `0x23c`, `sm >= 75`) and reports **0** coopmat configs on Volta — the same hole as the proprietary driver, in open source.

This repo's four NAK patches add the Volta path:

- the Volta tensor opcode `0x236` with its STEP sub-operations;
- the **SM70 fragment/thread layouts** for the A, B, and both accumulator forms;
- f16↔f32 accumulator conversion;
- exposure of the `16×16×16` `f16·f16+f32` and `f16·f16+f16` configurations.

**Verified on the Titan V:**

- **Vulkan CTS** `dEQP-VK.compute.pipeline.cooperative_matrix.*` — **354 passed, 0 failed.**
- CTS shader-object variant — **708 passed, 0 failed.**
- In-repo suite — **128 / 128** cases bit-identical (8 memory layouts × 2 accumulator types × 4 sizes × 2 input modes, every element compared).
- Basic-compute and SSBO-layout regression groups — 0 failed.

**What is left of NVIDIA at runtime, honestly:** only the small **signed firmware blobs on the card** (ACR / SEC2 / FECS / GPCCS, shipped in `linux-firmware`). The GPU will not initialize without them — they are microcode-level, the same floor nouveau has on every NVIDIA GPU. `strace` shows the host process opens only `libvulkan.so.1`, the open `libvulkan_nouveau.so`, and `/dev/dri/*`. No proprietary host driver, no proprietary compiler, no CUDA.

### Three hardware facts, each found through a failing test

These were not documented and are not in the ISA notes below; each surfaced as a CTS or suite failure and was pinned down on the card:

1. The **f16 accumulator fragment uses a different layout from the f32 one** (a lane holds one row, eight consecutive columns).
2. The STEPs of a k-slice **must be issued back-to-back** — letting the scheduler separate them produces garbage.
3. Waiting on the HMMA write barrier is **not sufficient**: `HMMA.884.F16` fails below ~10 cycles of distance, so the codegen enforces 13 (f16) / 10 (f32).

### Clocks

nouveau has **no reclocking for GV100** — after POST all clock domains sit at 555 MHz. Importantly, this is **not a signature wall**: reclocking is done by plain BAR0 register writes (clock divider plus a voltage setting), no firmware involved. An experimental, frequency-only tool in `open_volta/` raises the shader-core clock from 555 to **1200 MHz** under nouveau with no voltage change (the stock driver runs this card at ~1207 MHz on a lower voltage than boot); the suite and CTS still pass, and sustained tensor load peaked at 57 °C. The clock is restored on exit and lost on reset.

Reaching the stock P0 boost (1642 MHz) additionally requires raising core voltage and reclocking memory — deliberately **not done here**. The proper home for this is a GV100 clock/voltage subdevice in nouveau; the register sequence is known (see *Credits*).

| FP16→FP32 GEMM, 4096³ | Shader-core clock | TFLOP/s |
|---|---|---:|
| Open stack, standard coopmat SPIR-V via NAK | 555 MHz | 13.6 |
| Open stack, standard coopmat SPIR-V via NAK | 1200 MHz | 20.4 |
| Open stack, our cubin via `VK_NVX_binary_import` | 1200 MHz | 28.7 |
| Proprietary driver, our cubin | 1642 MHz (P0) | 39.9 |

At equal clock the open stack matches the proprietary driver on the cubin path. The standard-coopmat path trails at 1200 MHz because only the core clock is raised while memory stays at base, and because NAK lowers one intrinsic at a time — loop-level blocking (address hoisting, cross-iteration load pipelining) has to come from the shader, not the compiler. For maximum throughput on the open stack today, the `VK_NVX_binary_import` cubin path is the faster option.

---

## 3. Full clocks without NVIDIA's compiler — `vkcuda_bridge/`, `decrutch/`

If you want P0 throughput today, you need the proprietary **kernel driver** (only it reclocks the card to 1642 MHz). You do **not** need NVIDIA's compiler.

- **`vkcuda_bridge/`** — a pure-Vulkan host (links only `libvulkan.so.1`) that launches GPU machine code from a Vulkan command buffer via `VK_NV_cuda_kernel_launch`, at full clocks: ~40 TFLOP/s, bit-exact.
- **`decrutch/`** — removes the NVIDIA compiler from the *build* entirely. A generator emits the blocked Volta `HMMA.884` kernel as SASS; an in-repo assembler and ELF writer turn it into a cubin, with **no nvcc, no ptxas, no NVIDIA tool** in the build (the Level-3 steps run under `env -i`, stdlib Python only). Launched as a cubin so nothing is JIT-compiled at runtime either. The resulting kernel, `gemm_ours_blk`, is **bit-exact and runs at a median 39.9 TFLOP/s on the Titan V — level with NVIDIA's own ptxas-built kernel.** The emitted `.text` is ours (488 instructions vs ptxas's 1312; not byte-identical).

The only NVIDIA code in this path at runtime is the kernel driver that owns the card — the floor for full clocks on NVIDIA silicon.

---

## 4. The Volta tensor ISA — `hmma_sass/`

For anyone building open codegen: the exact `HMMA.884` sequence for a 16×16×16 FP16→FP32 tile (16 instructions, 4 k-slices × STEP0–3), the reverse-engineered instruction encoding, and the per-thread warp→fragment register layout — all dumped and verified on a Titan V. These measurements are what the NAK patches in `open_volta/` are built on.

---

## Build & run

Common dependencies: `libvulkan-dev vulkan-tools glslang-tools`. The `vkcuda_bridge/` and `decrutch/` paths also need a CUDA toolkit with `sm_70` support at build time (not at runtime). The `open_volta/` path needs a Mesa build with NVK; patches and build notes are in that directory.

```bash
# 1. The lock: probe + coopmat GEMM
(cd coopmat_probe && bash build.sh && ./coopmat_probe)
(cd vkcoop_gemm   && bash build.sh && ./runner 3060 2048 && ./runner TITAN 2048)

# 3. Full clocks, our own cubin (no NVIDIA compiler in the build)
(cd decrutch && ./run_all.sh)

# 2. Fully open stack: see open_volta/README.md for the Mesa patches,
#    the coopmat test host, the CTS invocation, and the clock tool.
```

Each directory has its own `RESULTS.txt` with the full logs behind the numbers above.

---

## Honest limits

- **Open-stack speed is clock-bound, not correctness-bound.** The open path is conformance-clean; closing the gap to 39.9 TFLOP/s needs memory reclocking and a core-voltage raise that this repo does not attempt.
- **nouveau kills any GPU job over ~10 s** on this setup — a rough edge for long single dispatches.
- **The NAK patches are not yet upstreamed**, and cover the matrix sizes and instruction forms these kernels use, not the full matrix-size matrix.
- **The signed on-card firmware blobs remain** — unavoidable for any driver, open or proprietary.
- The reclocking voltage curve referenced for P0 was calibrated on a V100-SXM2, not a Titan V; treat any voltage change as hardware-specific.

---

## Credits

This work stands on open-source driver and compiler projects:

- **Mesa**, and especially **NVK** (the open Vulkan driver) and **NAK** (its NVIDIA backend) — the codebase the Volta tensor patches extend.
- **nouveau** — the open kernel driver that runs the GV100.
- The authors of the clean-room **nvdriver** project, whose GV100 reclocking sequence (register-level clock and voltage control, no firmware) is the reference for the clock findings here and is what a future nouveau GV100 clock subdevice would implement.

The NAK cooperative-matrix patches in `open_volta/` are intended for upstream submission to Mesa, so that Volta tensor support reaches every user of the open stack.

---

## License

**MIT** — see [`LICENSE`](LICENSE). Chosen to match Mesa and to keep the NAK patches easy to upstream.
