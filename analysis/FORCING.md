# Forcing the proprietary Volta Vulkan compiler — the lock is a bug, not silicon

The Titan V's proprietary Vulkan driver (580.178.04) reports **0** `VK_KHR_cooperative_matrix` configurations and `cooperativeMatrix = false`. But the config/feature checks are only enforced at `vkCreateDevice`. If you create the device with nothing coopmat-related enabled and submit a cooperative-matrix SPIR-V shader anyway, the driver **compiles it and runs it** — `vkCreateShaderModule` and `vkCreateComputePipelines` both return `VK_SUCCESS`.

So we forced a 16×16×16 FP16→FP32 `coopMatMulAdd` onto the Titan V and measured what actually came out.

## What happens

- **`coopMatLoad` / `coopMatStore` / the matrix types:** all correct (0 of 256 elements wrong).
- **`coopMatMulAdd`:** the dispatch completes and runs at **~17.6 TFLOP/s** (vs ~1.9 for a scalar shader on the same card) — so a **tensor-core instruction is really executing**, not a scalar fallback. But **65520 of 65536** output elements are wrong, deterministically.
- Decoding the full bilinear map with unit impulses shows the hardware is computing **two Volta-native 8×8×4 tensor ops** with the operand registers laid out in **Ampere's 16×8×16 form**. Rows 8–15 come back as raw f16 bit-pairs reinterpreted as f32; the FP32 accumulator input is consumed as f16 operands.

## Conclusion

Volta's tensor cores are **not gated in hardware** — they execute `HMMA` from a Vulkan context at full speed. The lock is entirely that NVIDIA's closed Vulkan SPIR-V compiler has a **broken/abandoned SM70 cooperative-matrix codegen path** (wrong fragment layout for Volta's first-generation 8×8×4 tensor core). You cannot fix a closed compiler, so there is no way to make the *standard coopmat path* produce correct results on Volta with the proprietary driver.

This is why the two viable routes are (1) the `VK_NV_cuda_kernel_launch` bridge (full clocks, correct, this repo) and (2) adding correct Volta `HMMA.884` codegen to the open NVK/NAK compiler (correct, but nouveau runs Volta at boot clocks).

*(Two aggressive shapes hung the GPU during testing; killing the processes recovered it fully — no Xid, no reboot, kernel driver untouched.)*
