# Vulkan tensor cores on NVIDIA — works on Ampere, locked on Volta

A tiny, self-contained demonstration that **NVIDIA GPU tensor cores are usable from Vulkan with no CUDA anywhere in the stack** — and a reproducible measurement showing that NVIDIA's driver **gates this off on Volta** (V100 / Titan V) while enabling it on Turing and later.

Everything here runs on real hardware. Build it, run it, check the numbers yourself.

## TL;DR

Tensor cores are driven by one machine instruction (`HMMA` on Volta's SM70). The SM runs it from *any* compute channel — it has no idea whether the code came from CUDA or Vulkan. So "tensor cores from Vulkan" is purely a question of whether the shader compiler emits `HMMA`. NVIDIA's CUDA compiler does. NVIDIA's **Vulkan** compiler does too — **but only on Turing and up.** On Volta it reports **zero cooperative-matrix configurations**, so a Vulkan app can't even express the operation.

The same binary, on the same machine, same driver, same minute:

| Device | Arch | `VK_KHR_cooperative_matrix` configs | This repo's GEMM |
|---|---|---:|---|
| RTX 3060 | Ampere (GA106) | **11** | **19.9 TFLOP/s** FP16→FP32, verified bit-exact |
| TITAN V | Volta (GV100) | **0** | refuses — no tensor config exposed |
| llvmpipe | CPU (Mesa) | 4 | (software, for contrast) |

Read that last column again: NVIDIA's Vulkan driver gives a **CPU software rasterizer four cooperative-matrix configs and a tensor-core Titan V zero.** That is not a hardware limit — Volta's tensor cores are the chip's headline feature and CUDA uses them fine. It is a driver-policy choice in closed userspace software.

## What's here

- **`coopmat_probe.c`** — enumerates every Vulkan device's cooperative-matrix configurations (shapes, types, scope) and device groups. This is how the table above is produced.
- **`gemm.comp`** — a register-blocked cooperative-matrix GEMM (`C = A·B`, FP16 inputs, FP32 accumulate, 16×16×16 tiles). On Turing+/Ampere the `coopMatMulAdd` lowers to tensor-core `HMMA`.
- **`gemm_naive.comp`** — the one-tile-per-subgroup version, included to show the optimization story (it's memory-bandwidth bound at ~3.3 TFLOP/s; register blocking takes it to ~20).
- **`runner.c`** — a ~250-line Vulkan compute host: picks a device, checks the 16×16×16 FP16→FP32 config is present, uploads data, runs the GEMM, times it, and **verifies the result against a CPU reference**.

## Build & run

Requires a Vulkan loader + headers and `glslangValidator` (`libvulkan-dev vulkan-tools glslang-tools`).

```bash
bash build.sh
./coopmat_probe                 # list tensor-core configs on every device
./runner 3060 2048              # run + benchmark + verify on a device whose name contains "3060"
./runner TITAN 2048             # same binary on the Titan V -> refuses (0 configs)
```

Measured on: Ubuntu 26.04, kernel 7.0, NVIDIA driver 580.178.04, Vulkan 1.4, RTX 3060 + Titan V in one box.

## Why Volta is locked — and where the fix lives

The lock is **not** in the hardware, the VBIOS, or the kernel driver. Tensor cores have no enable bit, no fuse, no privilege gate — the SM executes `HMMA` from any instruction stream. The lock is entirely in NVIDIA's **closed userspace Vulkan shader compiler** (`libnvidia-glvkspirv.so`), which simply does not emit `HMMA.884` for SM70 and reports zero configs so apps don't try.

That means the fix is a **code-generation** problem, and there are two real paths:

1. **NVK + NAK (open Mesa driver).** NVK's shader backend (NAK) already emits cooperative-matrix `HMMA` for Turing/Ampere. Adding Volta's first-generation `HMMA.884` encoding would make an **open** Vulkan driver expose coopmat on the Titan V. This is the "rebuild the driver" path done right — the rebuildable Vulkan driver is the open one.
2. **Direct SASS + open kernel driver.** Assemble `HMMA.884` directly (the encoding is documented from microbenchmarking research) and submit it through an open kernel driver's compute-channel path — tensor cores with neither CUDA nor NVIDIA's Vulkan compiler in the loop.

## Status / honesty

This repo **proves the path and quantifies the lock**. The working, benchmarked, verified GEMM runs today on Turing+/Ampere. It does **not** (yet) make Volta run tensor cores over Vulkan — that needs the NAK or direct-SASS codegen above, which is real compiler work. Nothing here is emulated or hand-waved: the numbers come from the included code on the named hardware.
