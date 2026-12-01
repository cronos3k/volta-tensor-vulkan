# Tensor cores from Vulkan on NVIDIA Volta (V100 / Titan V)

NVIDIA's Volta tensor cores are usable from CUDA but **locked out of the standard Vulkan path** — `VK_KHR_cooperative_matrix` reports **zero configurations** on Volta, while Turing and later get the full set. This repo:

1. **Proves the lock is a driver-software choice, not hardware** — Volta tensor cores physically execute `HMMA` from a Vulkan context; the proprietary driver's cooperative-matrix codegen for SM70 is simply broken/absent.
2. **Delivers a working full-speed path anyway:** an FP16→FP32 tensor-core GEMM on a **Titan V, driven entirely through Vulkan** (host links only `libvulkan`), at **~40 TFLOP/s, verified bit-exact**, via `VK_NV_cuda_kernel_launch`.

Everything here ran on real hardware (Ubuntu 26.04, kernel 7.0, NVIDIA 580.178.04, RTX 3060 + Titan V). Build it, run it, check the numbers.

---

## Result 1 — the lock, measured (`coopmat_probe/`, `vkcoop_gemm/`)

Same machine, same driver, same binary:

| Device | Arch | `VK_KHR_cooperative_matrix` configs | coopmat GEMM |
|---|---|---:|---|
| RTX 3060 | Ampere (GA106) | **11** | runs — **19.9 TFLOP/s** FP16→FP32, verified |
| TITAN V | Volta (GV100) | **0** | refused — no tensor config exposed |
| llvmpipe | CPU (Mesa) | 4 | (software, for contrast) |

NVIDIA's Vulkan driver gives a CPU software rasterizer four cooperative-matrix configs and a tensor-core Titan V zero. That is policy, not silicon.

**Forcing it (see `analysis/FORCING.md`):** if you bypass the device-creation gate and submit a coopmat shader to the Titan V anyway, it **compiles and runs** — `HMMA` executes at ~17.6 TFLOP/s (vs 1.9 scalar) — but the output is wrong: the driver runs Volta's native **8×8×4** op with **Ampere's 16×8×16 fragment layout**, scrambling the result. The tensor cores fire; the closed compiler just lays the fragments out wrong for SM70. That is the lock: a broken codegen path, not a disabled unit.

## Result 2 — the full-speed bridge (`vkcuda_bridge/`)

`VK_NV_cuda_kernel_launch` (exposed by the proprietary driver on Volta) launches GPU machine code from a Vulkan command buffer, at full clocks. Combined with an `nvcc -arch=sm_70` tensor kernel, you get tensor cores from a pure-Vulkan host:

| Kernel | Size | Throughput (Titan V, P0) | Verify |
|---|---|---:|---|
| `gemm_blk` (64×64/warp) | 4096³ | **38.7–43.4 TFLOP/s** | max abs err 0 |
| `gemm_blk` | 8192³ | 30–33 TFLOP/s | max abs err 0 |

Data path: `nvcc -ptx` (build time) → `vkCreateCudaModuleNV(ptx)` → device-local `VkBuffer`s → `vkGetBufferDeviceAddress` → `vkCmdCudaLaunchKernelNV` → `HMMA.884` on the tensor cores → read back + CPU verify. The host links **only `libvulkan.so.1`** — no CUDA runtime or driver API. Kernel *authoring* is CUDA C++; *execution and integration* are 100% Vulkan.

## Reference — the Volta tensor ISA (`hmma_sass/`)

For anyone building the pure-SPIR-V path: the exact `HMMA.884` sequence for a 16×16×16 FP16→FP32 tile (16 instructions, 4 k-slices × STEP0–3), the reverse-engineered instruction encoding, and the per-thread warp→fragment register layout — all dumped and verified on a Titan V.

## The two honest paths to Volta tensor over Vulkan

- **`VK_NV_cuda_kernel_launch` (this repo):** full clocks, ~40 TFLOP/s, works today. Kernel is nvcc-compiled.
- **NVK + NAK, pure SPIR-V coopmat:** add Volta `HMMA.884` codegen to Mesa's open NVK compiler (the encoding + layout in `hmma_sass/` is exactly what that needs). Correct and fully open — but NVK runs on nouveau, which cannot reclock pre-GSP Volta, so it would run at boot clocks (slow). A clean demonstration, not usable throughput, until Volta GSP/PMU reclocking exists.

There is **no** path to *both* pure-SPIR-V *and* full clocks on Volta today — because NVIDIA ships a broken Volta Vulkan compiler and no redistributable Volta reclocking firmware. The bridge is the pragmatic win; the NAK path is the principled one.

## Build & run

Needs `libvulkan-dev vulkan-tools glslang-tools`, and (for the bridge + SASS) a CUDA toolkit with `sm_70` support.

```bash
# Result 1: the probe + coopmat GEMM
(cd coopmat_probe && bash build.sh && ./coopmat_probe)
(cd vkcoop_gemm   && bash build.sh && ./runner 3060 2048 && ./runner TITAN 2048)

# Result 2: full-speed tensor from Vulkan on the Titan V
(cd vkcuda_bridge && bash build.sh && timeout 60 ./vkcuda_gemm gemm.ptx gemm_blk 64 1 4096 4096 4096 10)
```
