// Vulkan-only host: runs a CUDA tensor-core (HMMA) GEMM through VK_NV_cuda_kernel_launch.
// usage: vkcuda_gemm <module.ptx|cubin> <entry> <tile> <warps> M N K iters
//   tile  = output rows/cols handled per warp (16 for "gemm", 64 for "gemm_blk")
#define VK_ENABLE_BETA_EXTENSIONS
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#define CHK(call) do { VkResult _r = (call); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "FAIL %s -> VkResult %d (line %d)\n", #call, (int)_r, __LINE__); exit(2); } } while (0)

static VkPhysicalDevice pd; static VkDevice dev; static VkPhysicalDeviceMemoryProperties mp;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

typedef struct { VkBuffer buf; VkDeviceMemory mem; VkDeviceSize size; VkDeviceAddress addr; } Buf;

static Buf mkbuf(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, int want_addr)
{
    Buf b = {0}; b.size = size;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    uint32_t idx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) { idx = i; break; }
    if (idx == UINT32_MAX) { fprintf(stderr, "no memory type\n"); exit(2); }
    VkMemoryAllocateFlagsInfo fi = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = idx; if (want_addr) ai.pNext = &fi;
    CHK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    CHK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (want_addr) {
        VkBufferDeviceAddressInfo di = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO }; di.buffer = b.buf;
        b.addr = vkGetBufferDeviceAddress(dev, &di);
    }
    return b;
}

static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }

int main(int argc, char **argv)
{
    if (argc < 9) { fprintf(stderr, "usage: %s module entry tile warps M N K iters\n", argv[0]); return 1; }
    const char *modpath = argv[1], *entry = argv[2];
    int tile = atoi(argv[3]), warps = atoi(argv[4]);
    int M = atoi(argv[5]), N = atoi(argv[6]), K = atoi(argv[7]), iters = atoi(argv[8]);
    if (M % tile || N % (tile * warps) || K % 16) { fprintf(stderr, "bad dims\n"); return 1; }

    // ---- module bytes
    FILE *f = fopen(modpath, "rb"); if (!f) { perror(modpath); return 1; }
    fseek(f, 0, SEEK_END); size_t msz = ftell(f); fseek(f, 0, SEEK_SET);
    char *mod = calloc(1, msz + 1); if (fread(mod, 1, msz, f) != msz) return 1; fclose(f);
    int is_ptx = !(msz > 4 && !memcmp(mod, "\177ELF", 4));

    // ---- instance / device on the TITAN
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &app;
    VkInstance inst; CHK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 16; VkPhysicalDevice pds[16]; vkEnumeratePhysicalDevices(inst, &n, pds);
    pd = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        if (strstr(p.deviceName, "TITAN")) { pd = pds[i]; printf("device: %s (driver 0x%x)\n", p.deviceName, p.driverVersion); }
    }
    if (!pd) { fprintf(stderr, "TITAN not found\n"); return 2; }

    VkPhysicalDeviceCudaKernelLaunchPropertiesNV cprop = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_PROPERTIES_NV };
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 }; p2.pNext = &cprop;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    VkPhysicalDeviceCudaKernelLaunchFeaturesNV cfeat = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV };
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES }; f12.pNext = &cfeat;
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 }; f2.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    printf("cudaKernelLaunchFeatures=%u computeCapability=%u.%u bufferDeviceAddress=%u maxWorkGroupCount=%u,%u,%u\n",
           cfeat.cudaKernelLaunchFeatures, cprop.computeCapabilityMajor, cprop.computeCapabilityMinor, f12.bufferDeviceAddress,
           p2.properties.limits.maxComputeWorkGroupCount[0], p2.properties.limits.maxComputeWorkGroupCount[1],
           p2.properties.limits.maxComputeWorkGroupCount[2]);
    if (!cfeat.cudaKernelLaunchFeatures || !f12.bufferDeviceAddress) { fprintf(stderr, "feature missing\n"); return 2; }

    uint32_t qn = 16; VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qf);
    uint32_t qfi = UINT32_MAX; for (uint32_t i = 0; i < qn; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }; qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceCudaKernelLaunchFeaturesNV ecf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV }; ecf.cudaKernelLaunchFeatures = VK_TRUE;
    VkPhysicalDeviceVulkan12Features e12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES }; e12.bufferDeviceAddress = VK_TRUE; e12.pNext = &ecf;
    const char *exts[] = { VK_NV_CUDA_KERNEL_LAUNCH_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO }; dci.pNext = &e12;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = exts;
    CHK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qfi, 0, &q);
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    PFN_vkCreateCudaModuleNV   pCreateCudaModule   = (PFN_vkCreateCudaModuleNV)vkGetDeviceProcAddr(dev, "vkCreateCudaModuleNV");
    PFN_vkCreateCudaFunctionNV pCreateCudaFunction = (PFN_vkCreateCudaFunctionNV)vkGetDeviceProcAddr(dev, "vkCreateCudaFunctionNV");
    PFN_vkCmdCudaLaunchKernelNV pCmdCudaLaunch     = (PFN_vkCmdCudaLaunchKernelNV)vkGetDeviceProcAddr(dev, "vkCmdCudaLaunchKernelNV");
    PFN_vkDestroyCudaModuleNV  pDestroyCudaModule  = (PFN_vkDestroyCudaModuleNV)vkGetDeviceProcAddr(dev, "vkDestroyCudaModuleNV");
    PFN_vkDestroyCudaFunctionNV pDestroyCudaFunction = (PFN_vkDestroyCudaFunctionNV)vkGetDeviceProcAddr(dev, "vkDestroyCudaFunctionNV");
    if (!pCreateCudaModule || !pCreateCudaFunction || !pCmdCudaLaunch) { fprintf(stderr, "entry points missing\n"); return 2; }

    // ---- CUDA module + function, through Vulkan
    VkCudaModuleCreateInfoNV mci = { VK_STRUCTURE_TYPE_CUDA_MODULE_CREATE_INFO_NV };
    mci.dataSize = msz + (is_ptx ? 1 : 0); mci.pData = mod;   // PTX passed NUL-terminated
    VkCudaModuleNV cmod; double t0 = now();
    CHK(pCreateCudaModule(dev, &mci, NULL, &cmod));
    VkCudaFunctionCreateInfoNV fci = { VK_STRUCTURE_TYPE_CUDA_FUNCTION_CREATE_INFO_NV }; fci.module = cmod; fci.pName = entry;
    VkCudaFunctionNV cfn; CHK(pCreateCudaFunction(dev, &fci, NULL, &cfn));
    printf("module (%s, %zu bytes) + function '%s' created in %.1f ms\n", is_ptx ? "PTX" : "cubin", msz, entry, 1e3 * (now() - t0));

    // ---- buffers
    VkDeviceSize szA = (VkDeviceSize)M * K * 2, szB = (VkDeviceSize)K * N * 2, szC = (VkDeviceSize)M * N * 4;
    VkBufferUsageFlags du = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buf A = mkbuf(szA, du, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
    Buf B = mkbuf(szB, du, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
    Buf C = mkbuf(szC, du, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
    VkDeviceSize szS = szA + szB > szC ? szA + szB : szC;
    Buf S = mkbuf(szS, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    printf("device addresses: A=0x%llx B=0x%llx C=0x%llx\n", (unsigned long long)A.addr, (unsigned long long)B.addr, (unsigned long long)C.addr);

    // inputs: multiples of 1/8 in [-2,2] -> exact in FP16, and every partial sum is exact in FP32
    float *fa = malloc(sizeof(float) * (size_t)M * K), *fb = malloc(sizeof(float) * (size_t)K * N);
    void *sp; CHK(vkMapMemory(dev, S.mem, 0, VK_WHOLE_SIZE, 0, &sp));
    uint16_t *ha = sp, *hb = (uint16_t *)((char *)sp + szA);
    srand(1234);
    for (size_t i = 0; i < (size_t)M * K; i++) { fa[i] = (float)((rand() % 33) - 16) / 8.0f; ha[i] = f2h(fa[i]); }
    for (size_t i = 0; i < (size_t)K * N; i++) { fb[i] = (float)((rand() % 33) - 16) / 8.0f; hb[i] = f2h(fb[i]); }

    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.queueFamilyIndex = qfi; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool; CHK(vkCreateCommandPool(dev, &cpi, NULL, &pool));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cb; CHK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fei = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; VkFence fence; CHK(vkCreateFence(dev, &fei, NULL, &fence));
    VkCommandBufferBeginInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
#define SUBMIT_WAIT() do { CHK(vkEndCommandBuffer(cb)); CHK(vkQueueSubmit(q, 1, &si, fence)); \
        CHK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 40ull * 1000000000ull)); CHK(vkResetFences(dev, 1, &fence)); } while (0)

    // upload A, B; poison C with NaN bits so stale data cannot pass verification
    CHK(vkBeginCommandBuffer(cb, &cbi));
    VkBufferCopy ca = { 0, 0, szA }, cbb = { szA, 0, szB };
    vkCmdCopyBuffer(cb, S.buf, A.buf, 1, &ca);
    vkCmdCopyBuffer(cb, S.buf, B.buf, 1, &cbb);
    vkCmdFillBuffer(cb, C.buf, 0, VK_WHOLE_SIZE, 0xFFFFFFFFu);
    SUBMIT_WAIT();

    // ---- kernel launch: pParams[i] points at argument i (cuLaunchKernel kernelParams convention)
    uint64_t pA = A.addr, pB = B.addr, pC = C.addr; int32_t aM = M, aN = N, aK = K;
    const void *params[6] = { &pA, &pB, &pC, &aM, &aN, &aK };
    VkCudaLaunchInfoNV li = { VK_STRUCTURE_TYPE_CUDA_LAUNCH_INFO_NV };
    li.function = cfn;
    li.gridDimX = N / (tile * warps); li.gridDimY = M / tile; li.gridDimZ = 1;
    li.blockDimX = 32 * warps; li.blockDimY = 1; li.blockDimZ = 1;
    li.sharedMemBytes = 0; li.paramCount = 6; li.pParams = params;
    printf("launch: grid %ux%ux1 block %ux1x1, M=%d N=%d K=%d\n", li.gridDimX, li.gridDimY, li.blockDimX, M, N, K);

    CHK(vkBeginCommandBuffer(cb, &cbi));
    pCmdCudaLaunch(cb, &li);
    t0 = now(); SUBMIT_WAIT(); double t1 = now() - t0;
    printf("first launch: %.3f ms\n", 1e3 * t1);

    // ---- read back + verify
    CHK(vkBeginCommandBuffer(cb, &cbi));
    VkBufferCopy cc = { 0, 0, szC }; vkCmdCopyBuffer(cb, C.buf, S.buf, 1, &cc);
    SUBMIT_WAIT();
    const float *c = sp; size_t nan_cnt = 0;
    for (size_t i = 0; i < (size_t)M * N; i++) if (c[i] != c[i]) nan_cnt++;
    double maxerr = 0, maxref = 0; size_t checked = 0, bad = 0; int full = ((double)M * N * K <= 3e9);
    size_t nsamp = full ? (size_t)M * N : 20000;
    for (size_t s = 0; s < nsamp; s++) {
        int i, j;
        if (full) { i = s / N; j = s % N; }
        else if (s < 4) { i = (s & 1) ? M - 1 : 0; j = (s & 2) ? N - 1 : 0; }
        else { i = rand() % M; j = rand() % N; }
        double r = 0; for (int k = 0; k < K; k++) r += (double)fa[(size_t)i * K + k] * fb[(size_t)k * N + j];
        double e = fabs(r - c[(size_t)i * N + j]); if (!(e <= 1e-3)) bad++; if (e > maxerr || e != e) maxerr = e;
        if (fabs(r) > maxref) maxref = fabs(r);
        checked++;
    }
    int pass = (bad == 0 && nan_cnt == 0);
    printf("verify: %zu elements checked (%s), NaN/unwritten=%zu, mismatches=%zu, max abs err=%g (max |ref|=%g) => %s\n",
           checked, full ? "ALL" : "corners+random", nan_cnt, bad, maxerr, maxref, pass ? "PASS" : "FAIL");
    printf("C[0][0..3] = %g %g %g %g\n", c[0], c[1], c[2], c[3]);

    // ---- benchmark: `iters` launches in one command buffer, wall-clock submit -> fence
    if (iters > 0) {
        double flop1 = 2.0 * M * N * K;
        for (int rep = 0; rep < 3; rep++) {
            CHK(vkBeginCommandBuffer(cb, &cbi));
            for (int i = 0; i < iters; i++) pCmdCudaLaunch(cb, &li);
            t0 = now(); SUBMIT_WAIT(); double dt = now() - t0;
            printf("bench rep %d: %d launches in %.3f ms -> %.3f ms/GEMM, %.3f TFLOP/s\n",
                   rep, iters, 1e3 * dt, 1e3 * dt / iters, flop1 * iters / dt / 1e12);
        }
    }
    vkDeviceWaitIdle(dev);
    pDestroyCudaFunction(dev, cfn, NULL); pDestroyCudaModule(dev, cmod, NULL);
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    printf("RESULT: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 3;
}
