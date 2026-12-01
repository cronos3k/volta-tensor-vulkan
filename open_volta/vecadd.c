// Minimal Vulkan compute vector-add: c[i] = a[i] + b[i]; verifies on CPU. Also times a heavier ALU loop.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CHK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "FAIL %s = %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec + t.tv_nsec*1e-9; }
static uint32_t *load(const char *p, size_t *n){ FILE *f=fopen(p,"rb"); if(!f){perror(p);exit(1);} fseek(f,0,SEEK_END); *n=ftell(f); rewind(f); uint32_t *d=malloc(*n); fread(d,1,*n,f); fclose(f); return d; }
int main(int argc, char **argv){
  const char *spv = argc>1?argv[1]:"vecadd.spv"; uint32_t iters = argc>2?atoi(argv[2]):1; const char *want = argc>3?argv[3]:NULL;
  const uint32_t N = 1<<20;
  VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO,0,"vecadd",1,"x",1,VK_API_VERSION_1_2};
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,0,0,&ai};
  VkInstance inst; CHK(vkCreateInstance(&ici,0,&inst));
  uint32_t n=8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst,&n,pds);
  VkPhysicalDevice pd=0; VkPhysicalDeviceProperties pp;
  for(uint32_t i=0;i<n;i++){ vkGetPhysicalDeviceProperties(pds[i],&pp); printf("dev %u: %s (vendor %04x device %04x driverVersion %u api %u.%u.%u)\n",i,pp.deviceName,pp.vendorID,pp.deviceID,pp.driverVersion,VK_VERSION_MAJOR(pp.apiVersion),VK_VERSION_MINOR(pp.apiVersion),VK_VERSION_PATCH(pp.apiVersion)); if(!pd && (!want || strstr(pp.deviceName,want))) pd=pds[i]; }
  if(!pd){fprintf(stderr,"no device\n");return 2;}
  vkGetPhysicalDeviceProperties(pd,&pp); printf("using: %s\n",pp.deviceName);
  uint32_t qn=16; VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,qf); uint32_t qi=0; for(uint32_t i=0;i<qn;i++) if(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qi=i;break;}
  float prio=1; VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,qi,1,&prio};
  VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,0,0,1,&qci};
  VkDevice dev; CHK(vkCreateDevice(pd,&dci,0,&dev)); VkQueue q; vkGetDeviceQueue(dev,qi,0,&q);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd,&mp);
  VkBuffer buf[3]; VkDeviceMemory mem[3]; uint32_t *map[3];
  for(int i=0;i<3;i++){
    VkBufferCreateInfo bci={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,0,0,N*4,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VK_SHARING_MODE_EXCLUSIVE};
    CHK(vkCreateBuffer(dev,&bci,0,&buf[i])); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,buf[i],&mr);
    uint32_t mt=~0u; for(uint32_t t=0;t<mp.memoryTypeCount;t++) if((mr.memoryTypeBits&(1u<<t)) && (mp.memoryTypes[t].propertyFlags&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){mt=t;break;}
    VkMemoryAllocateInfo mai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,0,mr.size,mt}; CHK(vkAllocateMemory(dev,&mai,0,&mem[i])); CHK(vkBindBufferMemory(dev,buf[i],mem[i],0)); CHK(vkMapMemory(dev,mem[i],0,VK_WHOLE_SIZE,0,(void**)&map[i]));
  }
  for(uint32_t i=0;i<N;i++){ map[0][i]=i*2654435761u; map[1][i]=i^0x9e3779b9u; map[2][i]=0xdeadbeef; }
  VkDescriptorSetLayoutBinding b[3]; for(int i=0;i<3;i++) b[i]=(VkDescriptorSetLayoutBinding){i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0};
  VkDescriptorSetLayoutCreateInfo dl={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,0,0,3,b}; VkDescriptorSetLayout dsl; CHK(vkCreateDescriptorSetLayout(dev,&dl,0,&dsl));
  VkPushConstantRange pcr={VK_SHADER_STAGE_COMPUTE_BIT,0,4};
  VkPipelineLayoutCreateInfo plc={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,0,0,1,&dsl,1,&pcr}; VkPipelineLayout pl; CHK(vkCreatePipelineLayout(dev,&plc,0,&pl));
  size_t sn; uint32_t *code=load(spv,&sn); VkShaderModuleCreateInfo smc={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,0,0,sn,code}; VkShaderModule sm; CHK(vkCreateShaderModule(dev,&smc,0,&sm));
  VkComputePipelineCreateInfo cpc={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,0,0,{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_COMPUTE_BIT,sm,"main",0},pl};
  VkPipeline pipe; CHK(vkCreateComputePipelines(dev,0,1,&cpc,0,&pipe));
  VkDescriptorPoolSize ps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3}; VkDescriptorPoolCreateInfo dpc={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,0,0,1,1,&ps}; VkDescriptorPool dp; CHK(vkCreateDescriptorPool(dev,&dpc,0,&dp));
  VkDescriptorSetAllocateInfo dsa={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,0,dp,1,&dsl}; VkDescriptorSet ds; CHK(vkAllocateDescriptorSets(dev,&dsa,&ds));
  VkDescriptorBufferInfo bi[3]; VkWriteDescriptorSet w[3]; for(int i=0;i<3;i++){ bi[i]=(VkDescriptorBufferInfo){buf[i],0,VK_WHOLE_SIZE}; w[i]=(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,0,ds,i,0,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,0,&bi[i],0}; }
  vkUpdateDescriptorSets(dev,3,w,0,0);
  VkCommandPoolCreateInfo cpi={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,0,0,qi}; VkCommandPool cp; CHK(vkCreateCommandPool(dev,&cpi,0,&cp));
  VkCommandBufferAllocateInfo cba={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,0,cp,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1}; VkCommandBuffer cb; CHK(vkAllocateCommandBuffers(dev,&cba,&cb));
  VkCommandBufferBeginInfo cbb={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CHK(vkBeginCommandBuffer(cb,&cbb));
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe); vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,0);
  vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&iters);
  vkCmdDispatch(cb,N/256,1,1); CHK(vkEndCommandBuffer(cb));
  VkFenceCreateInfo fci={VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f; CHK(vkCreateFence(dev,&fci,0,&f));
  VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO,0,0,0,0,1,&cb};
  double best=1e9;
  for(int rep=0;rep<5;rep++){ vkResetFences(dev,1,&f); double t0=now(); CHK(vkQueueSubmit(q,1,&si,f)); CHK(vkWaitForFences(dev,1,&f,VK_TRUE,~0ull)); double t=now()-t0; if(t<best)best=t; }
  uint32_t bad=0; for(uint32_t i=0;i<N;i++){ uint32_t x=map[0][i]+map[1][i]; for(uint32_t k=1;k<iters;k++){ x=x*1664525u+1013904223u; x^=x>>13; } if(map[2][i]!=x) bad++; }
  printf("N=%u iters=%u mismatches=%u => %s ; best dispatch %.3f ms ; %.1f M inner-iters/s\n",N,iters,bad,bad?"FAIL":"PASS",best*1e3,(double)N*iters/best/1e6);
  return bad!=0;
}
