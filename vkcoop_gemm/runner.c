// Vulkan cooperative-matrix GEMM runner.
// Proves tensor-core compute from Vulkan (no CUDA): FP16xFP16 -> FP32, 16x16x16.
// Usage: ./runner [deviceNameSubstr] [size]   e.g. ./runner 3060 2048
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CK(x) do{ VkResult _r=(x); if(_r){ fprintf(stderr,"VK error %d at %s:%d\n",_r,__FILE__,__LINE__); exit(1);} }while(0)

static uint32_t findMem(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags want){
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  for(uint32_t i=0;i<mp.memoryTypeCount;i++)
    if((bits&(1u<<i)) && (mp.memoryTypes[i].propertyFlags&want)==want) return i;
  fprintf(stderr,"no mem type\n"); exit(1);
}
static void mkBuffer(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz, VkBufferUsageFlags use,
                     VkMemoryPropertyFlags props, VkBuffer*buf, VkDeviceMemory*mem){
  VkBufferCreateInfo bi={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size=sz; bi.usage=use; bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  CK(vkCreateBuffer(dev,&bi,0,buf));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,*buf,&mr);
  VkMemoryAllocateInfo ai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=mr.size; ai.memoryTypeIndex=findMem(pd,mr.memoryTypeBits,props);
  CK(vkAllocateMemory(dev,&ai,0,mem)); CK(vkBindBufferMemory(dev,*buf,*mem,0));
}
static char* loadfile(const char*p, size_t*n){
  FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"open %s\n",p);exit(1);} fseek(f,0,SEEK_END); long s=ftell(f); fseek(f,0,SEEK_SET);
  char*b=malloc(s); fread(b,1,s,f); fclose(f); *n=s; return b;
}

int main(int argc,char**argv){
  const char* want = argc>1?argv[1]:"3060";
  uint32_t SZ = argc>2?(uint32_t)atoi(argv[2]):2048;
  const uint32_t M=SZ,N=SZ,K=SZ; const int ITER=50;

  VkApplicationInfo app={VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&app;
  VkInstance inst; CK(vkCreateInstance(&ici,0,&inst));
  uint32_t nd=0; vkEnumeratePhysicalDevices(inst,&nd,0); VkPhysicalDevice pds[16]; if(nd>16)nd=16; vkEnumeratePhysicalDevices(inst,&nd,pds);
  VkPhysicalDevice pd=0; VkPhysicalDeviceProperties pdp;
  for(uint32_t i=0;i<nd;i++){ vkGetPhysicalDeviceProperties(pds[i],&pdp); if(strstr(pdp.deviceName,want)){pd=pds[i];break;} }
  if(!pd){ fprintf(stderr,"no device matching '%s'\n",want); return 2; }
  vkGetPhysicalDeviceProperties(pd,&pdp);
  printf("device: %s\n",pdp.deviceName);

  // --- check the 16x16x16 f16*f16->f32 config is actually supported ---
  PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR qCM=(PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
    vkGetInstanceProcAddr(inst,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
  uint32_t nc=0; if(qCM) qCM(pd,&nc,0);
  int haveCfg=0;
  if(qCM && nc){ VkCooperativeMatrixPropertiesKHR*cm=calloc(nc,sizeof(*cm));
    for(uint32_t i=0;i<nc;i++)cm[i].sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; qCM(pd,&nc,cm);
    for(uint32_t i=0;i<nc;i++) if(cm[i].MSize==16&&cm[i].NSize==16&&cm[i].KSize==16&&cm[i].AType==VK_COMPONENT_TYPE_FLOAT16_KHR&&cm[i].CType==VK_COMPONENT_TYPE_FLOAT32_KHR) haveCfg=1;
    free(cm);
  }
  printf("cooperative-matrix configs: %u ; 16x16x16 f16->f32 present: %s\n", nc, haveCfg?"YES":"NO");
  if(!haveCfg){ printf(">>> This device does NOT expose the tensor-core config to Vulkan. Cannot run the coopmat path here.\n"); return 3; }

  // --- queue family with compute ---
  uint32_t nq=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&nq,0); VkQueueFamilyProperties qf[16]; if(nq>16)nq=16; vkGetPhysicalDeviceQueueFamilyProperties(pd,&nq,qf);
  uint32_t qfi=~0u; for(uint32_t i=0;i<nq;i++) if(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qfi=i;break;}
  float prio=1.0f; VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex=qfi; qci.queueCount=1; qci.pQueuePriorities=&prio;

  // --- feature chain: coopmat + fp16 + 16bit storage + memory model ---
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fCM={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; fCM.cooperativeMatrix=VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.shaderFloat16=VK_TRUE; f12.vulkanMemoryModel=VK_TRUE; f12.vulkanMemoryModelDeviceScope=VK_TRUE; f12.pNext=&fCM;
  VkPhysicalDeviceVulkan11Features f11={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES}; f11.storageBuffer16BitAccess=VK_TRUE; f11.pNext=&f12;
  VkPhysicalDeviceFeatures2 f2={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext=&f11;
  const char* exts[]={ "VK_KHR_cooperative_matrix" };
  VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext=&f2; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci; dci.enabledExtensionCount=1; dci.ppEnabledExtensionNames=exts;
  VkDevice dev; CK(vkCreateDevice(pd,&dci,0,&dev));
  VkQueue queue; vkGetDeviceQueue(dev,qfi,0,&queue);

  VkDeviceSize szA=(VkDeviceSize)M*K*2, szB=(VkDeviceSize)K*N*2, szC=(VkDeviceSize)M*N*4;
  VkBuffer bA,bB,bC,bStage; VkDeviceMemory mA,mB,mC,mStage;
  mkBuffer(dev,pd,szA,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,&bA,&mA);
  mkBuffer(dev,pd,szB,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,&bB,&mB);
  mkBuffer(dev,pd,szC,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,&bC,&mC);
  VkDeviceSize szStage = szA>szB?(szA>szC?szA:szC):(szB>szC?szB:szC);
  mkBuffer(dev,pd,szStage,VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,&bStage,&mStage);

  // --- command infra ---
  VkCommandPoolCreateInfo cpi={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex=qfi; cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool pool; CK(vkCreateCommandPool(dev,&cpi,0,&pool));
  VkCommandBufferAllocateInfo cbi={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbi.commandPool=pool; cbi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount=1;
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev,&cbi,&cb));

  // upload A,B (fill via _Float16 staging)
  _Float16* h=0; CK(vkMapMemory(dev,mStage,0,szStage,0,(void**)&h));
  for(uint32_t i=0;i<M*K;i++) h[i]=(_Float16)(((i*131u+7u)%17u)*0.03125f - 0.25f);
  vkUnmapMemory(dev,mStage);
  { VkCommandBufferBeginInfo bg={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bg.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CK(vkBeginCommandBuffer(cb,&bg)); VkBufferCopy c={0,0,szA}; vkCmdCopyBuffer(cb,bStage,bA,1,&c); CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb; CK(vkQueueSubmit(queue,1,&si,0)); CK(vkQueueWaitIdle(queue)); }
  CK(vkMapMemory(dev,mStage,0,szStage,0,(void**)&h));
  for(uint32_t i=0;i<K*N;i++) h[i]=(_Float16)(((i*67u+3u)%17u)*0.03125f - 0.25f);
  vkUnmapMemory(dev,mStage);
  { VkCommandBufferBeginInfo bg={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bg.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cb,0); CK(vkBeginCommandBuffer(cb,&bg)); VkBufferCopy c={0,0,szB}; vkCmdCopyBuffer(cb,bStage,bB,1,&c); CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb; CK(vkQueueSubmit(queue,1,&si,0)); CK(vkQueueWaitIdle(queue)); }

  // --- descriptors + pipeline ---
  VkDescriptorSetLayoutBinding b[3]; for(int i=0;i<3;i++){ b[i]=(VkDescriptorSetLayoutBinding){0}; b[i].binding=i; b[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount=1; b[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; }
  VkDescriptorSetLayoutCreateInfo dli={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount=3; dli.pBindings=b;
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev,&dli,0,&dsl));
  VkDescriptorPoolSize ps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3}; VkDescriptorPoolCreateInfo dpi={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets=1; dpi.poolSizeCount=1; dpi.pPoolSizes=&ps;
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev,&dpi,0,&dp));
  VkDescriptorSetAllocateInfo dsa={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsa.descriptorPool=dp; dsa.descriptorSetCount=1; dsa.pSetLayouts=&dsl;
  VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev,&dsa,&ds));
  VkDescriptorBufferInfo bi0={bA,0,szA},bi1={bB,0,szB},bi2={bC,0,szC}; VkWriteDescriptorSet w[3];
  VkDescriptorBufferInfo*bis[3]={&bi0,&bi1,&bi2};
  for(int i=0;i<3;i++){ w[i]=(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w[i].dstSet=ds; w[i].dstBinding=i; w[i].descriptorCount=1; w[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo=bis[i]; }
  vkUpdateDescriptorSets(dev,3,w,0,0);

  size_t spvN; char*spv=loadfile("gemm.spv",&spvN);
  VkShaderModuleCreateInfo smi={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize=spvN; smi.pCode=(uint32_t*)spv;
  VkShaderModule sm; CK(vkCreateShaderModule(dev,&smi,0,&sm));
  uint32_t spec[3]={M,N,K}; VkSpecializationMapEntry sme[3]={{0,0,4},{1,4,4},{2,8,4}}; VkSpecializationInfo spi={3,sme,sizeof(spec),spec};
  VkPipelineLayoutCreateInfo pli={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount=1; pli.pSetLayouts=&dsl;
  VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev,&pli,0,&pl));
  VkComputePipelineCreateInfo cpci={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpci.layout=pl;
  cpci.stage=(VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; cpci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module=sm; cpci.stage.pName="main"; cpci.stage.pSpecializationInfo=&spi;
  VkPipeline pipe; CK(vkCreateComputePipelines(dev,0,1,&cpci,0,&pipe));

  uint32_t gx=N/64, gy=M/64;  // RM=RN=4 -> 64x64 block per subgroup/workgroup
  // timing command buffer: ITER dispatches
  VkCommandBufferBeginInfo bg={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  vkResetCommandBuffer(cb,0); CK(vkBeginCommandBuffer(cb,&bg));
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe); vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,0);
  for(int it=0;it<ITER;it++) vkCmdDispatch(cb,gx,gy,1);
  CK(vkEndCommandBuffer(cb));
  // warmup
  { VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb; CK(vkQueueSubmit(queue,1,&si,0)); CK(vkQueueWaitIdle(queue)); }
  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
  { VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb; CK(vkQueueSubmit(queue,1,&si,0)); CK(vkQueueWaitIdle(queue)); }
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double sec=(t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
  double flop=2.0*M*N*K*ITER; double tflops=flop/sec/1e12;
  printf("GEMM %ux%ux%u x%d : %.3f ms total, %.1f TFLOP/s (FP16->FP32, tensor path)\n", M,N,K,ITER, sec*1e3, tflops);

  // correctness: 1 dispatch, read back, verify a few elements
  vkResetCommandBuffer(cb,0); CK(vkBeginCommandBuffer(cb,&bg));
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe); vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,0);
  vkCmdDispatch(cb,gx,gy,1);
  VkMemoryBarrier mb={VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&mb,0,0,0,0);
  VkBufferCopy cc={0,0,szC}; vkCmdCopyBuffer(cb,bC,bStage,1,&cc); CK(vkEndCommandBuffer(cb));
  { VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&cb; CK(vkQueueSubmit(queue,1,&si,0)); CK(vkQueueWaitIdle(queue)); }
  float* hc; CK(vkMapMemory(dev,mStage,0,szC,0,(void**)&hc));
  // CPU reference for a few (i,j)
  int bad=0; for(int t=0;t<4;t++){ uint32_t i=(t*37)%M, j=(t*53)%N; double ref=0;
    for(uint32_t k=0;k<K;k++){ double a=(double)(_Float16)(((( (i*K+k) )*131u+7u)%17u)*0.03125f-0.25f); double bb=(double)(_Float16)(((((k*N+j))*67u+3u)%17u)*0.03125f-0.25f); ref+=a*bb; }
    double got=hc[i*N+j]; double err=got-ref; if(err<0)err=-err; double rel=err/(ref<0?-ref:ref+1e-6);
    printf("  verify C[%u,%u] = %.4f (ref %.4f, rel %.2e) %s\n", i,j,got,ref,rel, rel<2e-2?"ok":"MISMATCH");
    if(rel>=2e-2)bad=1; }
  vkUnmapMemory(dev,mStage);
  printf(bad?"RESULT: mismatch\n":"RESULT: verified ok — tensor-core GEMM over Vulkan\n");
  return bad?4:0;
}
