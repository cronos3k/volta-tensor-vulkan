// cm_verify: run a VK_KHR_cooperative_matrix shader (cm_tile.comp) and compare EVERY output element
// bit-for-bit against a CPU reference.
// usage: cm_verify <spv> <devmatch> LA LB LC M N K [mode] [iters]
//   LA/LB/LC: 0 = row major, 1 = column major (must match the -D defines the shader was built with)
//   mode 0: inputs are multiples of 1/8 in [-2,2] -> every partial sum is exact in f32, so the result
//           is independent of summation order and must match the CPU bit-for-bit.
//   mode 1: arbitrary f16 inputs; compared against a double reference with a relative tolerance.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#define CHK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "FAIL %s = %d (line %d)\n", #x, r_, __LINE__); exit(2); } } while (0)
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec + t.tv_nsec*1e-9; }
static uint16_t f2h(float f){ _Float16 h=(_Float16)f; uint16_t u; memcpy(&u,&h,2); return u; }
static float h2f(uint16_t u){ _Float16 h; memcpy(&h,&u,2); return (float)h; }
static VkDevice dev; static VkPhysicalDeviceMemoryProperties mp;
typedef struct { VkBuffer b; VkDeviceMemory m; void *p; VkDeviceSize sz; } Buf;
static Buf mkbuf(VkDeviceSize sz){
  Buf r={0}; r.sz=sz;
  VkBufferCreateInfo bi={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size=sz; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  CHK(vkCreateBuffer(dev,&bi,0,&r.b)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev,r.b,&mr);
  const VkMemoryPropertyFlags want=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT; uint32_t mt=~0u;
  for(uint32_t t=0;t<mp.memoryTypeCount;t++) if((mr.memoryTypeBits&(1u<<t)) && (mp.memoryTypes[t].propertyFlags&want)==want){mt=t;break;}
  if(mt==~0u){fprintf(stderr,"no memory type\n");exit(2);}
  VkMemoryAllocateInfo ai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,0,mr.size,mt}; CHK(vkAllocateMemory(dev,&ai,0,&r.m)); CHK(vkBindBufferMemory(dev,r.b,r.m,0)); CHK(vkMapMemory(dev,r.m,0,VK_WHOLE_SIZE,0,&r.p));
  return r;
}
int main(int argc,char**argv){
  if(argc<9){fprintf(stderr,"usage: %s spv devmatch LA LB LC M N K [mode] [iters]\n",argv[0]);return 1;}
  const char*spv=argv[1],*want=argv[2]; int LA=atoi(argv[3]),LB=atoi(argv[4]),LC=atoi(argv[5]);
  uint32_t M=atoi(argv[6]),N=atoi(argv[7]),K=atoi(argv[8]); int mode=argc>9?atoi(argv[9]):0; int iters=argc>10?atoi(argv[10]):0; int AB=argc>11?atoi(argv[11]):32; /* accumulator bits */ const int AS=AB/8;
  if(M%16||N%16||K%16){fprintf(stderr,"dims must be multiples of 16\n");return 1;}
  VkApplicationInfo app={VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&app; VkInstance inst; CHK(vkCreateInstance(&ici,0,&inst));
  uint32_t nd=16; VkPhysicalDevice pds[16]; vkEnumeratePhysicalDevices(inst,&nd,pds); VkPhysicalDevice pd=0; VkPhysicalDeviceProperties pp;
  for(uint32_t i=0;i<nd;i++){ vkGetPhysicalDeviceProperties(pds[i],&pp); if(strstr(pp.deviceName,want)){pd=pds[i];break;} }
  if(!pd){fprintf(stderr,"device '%s' not found\n",want);return 2;}
  VkPhysicalDeviceDriverProperties drv={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES}; VkPhysicalDeviceProperties2 p2={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&drv}; vkGetPhysicalDeviceProperties2(pd,&p2);
  printf("device: %s | driver: %s (%s)\n",pp.deviceName,drv.driverName,drv.driverInfo);
  PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR gp=(PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
  uint32_t nc=0; int have=0; if(gp){ gp(pd,&nc,0); VkCooperativeMatrixPropertiesKHR *cp=calloc(nc?nc:1,sizeof *cp); for(uint32_t i=0;i<nc;i++) cp[i].sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; gp(pd,&nc,cp);
    for(uint32_t i=0;i<nc;i++) if(cp[i].MSize==16&&cp[i].NSize==16&&cp[i].KSize==16&&cp[i].AType==VK_COMPONENT_TYPE_FLOAT16_KHR&&cp[i].BType==VK_COMPONENT_TYPE_FLOAT16_KHR&&cp[i].CType==(AB==32?VK_COMPONENT_TYPE_FLOAT32_KHR:VK_COMPONENT_TYPE_FLOAT16_KHR)&&cp[i].ResultType==cp[i].CType) have=1; }
  printf("VK_KHR_cooperative_matrix configs: %u ; 16x16x16 f16*f16+f%d->f%d: %s\n",nc,AB,AB,have?"YES":"NO");
  if(!have) return 3;
  uint32_t qn=16; VkQueueFamilyProperties qf[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd,&qn,qf); uint32_t qi=0; for(uint32_t i=0;i<qn;i++) if(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT){qi=i;break;}
  float prio=1; VkDeviceQueueCreateInfo qci={VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,qi,1,&prio};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; cmf.cooperativeMatrix=VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,&cmf}; f12.shaderFloat16=VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,&f12}; f11.storageBuffer16BitAccess=VK_TRUE;
  const char*exts[]={"VK_KHR_cooperative_matrix"};
  VkDeviceCreateInfo dci={VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&f11}; dci.queueCreateInfoCount=1; dci.pQueueCreateInfos=&qci; dci.enabledExtensionCount=1; dci.ppEnabledExtensionNames=exts;
  CHK(vkCreateDevice(pd,&dci,0,&dev)); VkQueue q; vkGetDeviceQueue(dev,qi,0,&q); vkGetPhysicalDeviceMemoryProperties(pd,&mp);

  Buf bA=mkbuf((VkDeviceSize)M*K*2), bB=mkbuf((VkDeviceSize)K*N*2), bC=mkbuf((VkDeviceSize)M*N*AS), bD=mkbuf((VkDeviceSize)M*N*AS);
  float *fa=malloc(sizeof(float)*M*K), *fb=malloc(sizeof(float)*K*N), *fc=malloc(sizeof(float)*M*N);
  uint16_t *ha=bA.p,*hb=bB.p; float *mc=bC.p,*md=bD.p; uint16_t *mc16=bC.p,*md16=bD.p; srand(4242);
  #define RND() (mode==0 ? (AB==32 ? (float)((rand()%33)-16)/8.0f : (float)((rand()%9)-4)/2.0f) : h2f(f2h(((float)rand()/RAND_MAX*2.0f-1.0f)*3.7f)))
  for(uint32_t r=0;r<M;r++) for(uint32_t k=0;k<K;k++){ float v=RND(); fa[(size_t)r*K+k]=v; ha[LA? (size_t)k*M+r : (size_t)r*K+k]=f2h(v); }
  for(uint32_t k=0;k<K;k++) for(uint32_t c=0;c<N;c++){ float v=RND(); fb[(size_t)k*N+c]=v; hb[LB? (size_t)c*K+k : (size_t)k*N+c]=f2h(v); }
  for(uint32_t r=0;r<M;r++) for(uint32_t c=0;c<N;c++){ float v=(mode==0)?(float)((rand()%65)-32)/4.0f:((float)rand()/RAND_MAX-0.5f)*10.0f; if(AB==16) v=h2f(f2h(v)); fc[(size_t)r*N+c]=v; { size_t ix=LC? (size_t)c*M+r : (size_t)r*N+c; if(AB==32) mc[ix]=v; else mc16[ix]=f2h(v); } }
  const int probe = getenv("CM_PROBE") != NULL;
  if(getenv("CM_CZERO")){ memset(bC.p,0,(size_t)M*N*AS); memset(fc,0,sizeof(float)*M*N); }   // shader built with -DCZERO
  if(probe){
    for(uint32_t r=0;r<M;r++) for(uint32_t k=0;k<K;k++){ float v=(r%16==k%16 && k<16)?1.0f:0.0f; fa[(size_t)r*K+k]=v; ha[LA? (size_t)k*M+r : (size_t)r*K+k]=f2h(v); }
    for(uint32_t k=0;k<K;k++) for(uint32_t c=0;c<N;c++){ float v=(float)((k%16)*16+(c%16)); fb[(size_t)k*N+c]=v; hb[LB? (size_t)c*K+k : (size_t)k*N+c]=f2h(v); }
    memset(bC.p,0,(size_t)M*N*AS); memset(fc,0,sizeof(float)*M*N);
  }
  memset(md,0xff,(size_t)M*N*AS);   // NaN poison: unwritten elements cannot pass

  VkDescriptorSetLayoutBinding b[4]; for(int i=0;i<4;i++) b[i]=(VkDescriptorSetLayoutBinding){i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0};
  VkDescriptorSetLayoutCreateInfo dl={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,0,0,4,b}; VkDescriptorSetLayout dsl; CHK(vkCreateDescriptorSetLayout(dev,&dl,0,&dsl));
  VkPipelineLayoutCreateInfo plc={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,0,0,1,&dsl}; VkPipelineLayout pl; CHK(vkCreatePipelineLayout(dev,&plc,0,&pl));
  FILE*f=fopen(spv,"rb"); if(!f){perror(spv);return 1;} fseek(f,0,SEEK_END); size_t sn=ftell(f); rewind(f); uint32_t*code=malloc(sn); if(fread(code,1,sn,f)!=sn) return 1; fclose(f);
  VkShaderModuleCreateInfo smc={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,0,0,sn,code}; VkShaderModule sm; CHK(vkCreateShaderModule(dev,&smc,0,&sm));
  uint32_t sv[3]={M,N,K}; VkSpecializationMapEntry se[3]={{0,0,4},{1,4,4},{2,8,4}}; VkSpecializationInfo sp={3,se,12,sv};
  VkComputePipelineCreateInfo cpc={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,0,0,{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_COMPUTE_BIT,sm,"main",&sp},pl};
  VkPipeline pipe; double t0=now(); CHK(vkCreateComputePipelines(dev,0,1,&cpc,0,&pipe)); printf("pipeline compiled in %.1f ms\n",1e3*(now()-t0));
  VkDescriptorPoolSize ps={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4}; VkDescriptorPoolCreateInfo dpc={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,0,0,1,1,&ps}; VkDescriptorPool dp; CHK(vkCreateDescriptorPool(dev,&dpc,0,&dp));
  VkDescriptorSetAllocateInfo dsa={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,0,dp,1,&dsl}; VkDescriptorSet ds; CHK(vkAllocateDescriptorSets(dev,&dsa,&ds));
  Buf *bs[4]={&bA,&bB,&bC,&bD}; VkDescriptorBufferInfo bi[4]; VkWriteDescriptorSet w[4];
  for(int i=0;i<4;i++){ bi[i]=(VkDescriptorBufferInfo){bs[i]->b,0,VK_WHOLE_SIZE}; w[i]=(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,0,ds,i,0,1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,0,&bi[i],0}; }
  vkUpdateDescriptorSets(dev,4,w,0,0);
  VkCommandPoolCreateInfo cpi={VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,0,VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,qi}; VkCommandPool cp; CHK(vkCreateCommandPool(dev,&cpi,0,&cp));
  VkCommandBufferAllocateInfo cba={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,0,cp,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1}; VkCommandBuffer cb; CHK(vkAllocateCommandBuffers(dev,&cba,&cb));
  VkFenceCreateInfo fci={VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CHK(vkCreateFence(dev,&fci,0,&fence));
  VkCommandBufferBeginInfo cbb={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO,0,0,0,0,1,&cb};
  #define RUN(n) do { CHK(vkBeginCommandBuffer(cb,&cbb)); vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe); vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,0); \
      for(int i_=0;i_<(n);i_++) vkCmdDispatch(cb,N/16,M/16,1); CHK(vkEndCommandBuffer(cb)); CHK(vkQueueSubmit(q,1,&si,fence)); CHK(vkWaitForFences(dev,1,&fence,VK_TRUE,120ull*1000000000ull)); CHK(vkResetFences(dev,1,&fence)); } while(0)
  t0=now(); RUN(1); printf("dispatch %ux%u tiles: %.3f ms\n",N/16,M/16,1e3*(now()-t0));

  if(probe){ printf("probe: memory position (r,c) holds true element (R,C):\n");
    for(uint32_t r=0;r<16;r++){ for(uint32_t c=0;c<16;c++){ size_t ix=LC? (size_t)c*M+r : (size_t)r*N+c; int v=(int)(AB==32?md[ix]:h2f(md16[ix])); printf("(%2d,%2d)%s",v/16,v%16,(v/16==(int)r&&v%16==(int)c)?" ":"*"); } printf("\n"); } }
  size_t bad=0,nan=0,exact=0; double maxrel=0;
  float *fbt=malloc(sizeof(float)*K*N); for(uint32_t k=0;k<K;k++) for(uint32_t c=0;c<N;c++) fbt[(size_t)c*K+k]=fb[(size_t)k*N+c];
  #define FB(k,c) fbt[(size_t)(c)*K+(k)]
  #pragma omp parallel for collapse(2) reduction(+:bad,nan,exact) reduction(max:maxrel)
  for(uint32_t r=0;r<M;r++) for(uint32_t c=0;c<N;c++){
    size_t ix=LC? (size_t)c*M+r : (size_t)r*N+c; float got=AB==32?md[ix]:h2f(md16[ix]); if(got!=got) nan++;
    if(mode==0){ float ref=fc[(size_t)r*N+c]; for(uint32_t k=0;k<K;k++) ref+=fa[(size_t)r*K+k]*FB(k,c);
      if(AB==16) ref=h2f(f2h(ref)); if(memcmp(&ref,&got,4)==0) exact++; else { if(bad<1) fprintf(stderr,"  mismatch D[%u][%u]: got %.9g (0x%08x) ref %.9g\n",r,c,got,*(uint32_t*)&got,ref); bad++; } }
    else { double ref=fc[(size_t)r*N+c], mag=fabs(ref); for(uint32_t k=0;k<K;k++){ double t=(double)fa[(size_t)r*K+k]*FB(k,c); ref+=t; mag+=fabs(t); }
      double rel=fabs(ref-got)/(mag>0?mag:1); if(rel>maxrel) maxrel=rel; if(!(rel<=(AB==32?1e-5:2e-2))) { if(bad<1) fprintf(stderr,"  mismatch D[%u][%u]: got %.9g ref %.9g\n",r,c,got,ref); bad++; } else if((float)ref==got) exact++; }
  }
  int pass=(bad==0&&nan==0);
  if(mode==0) printf("verify (exact-arithmetic inputs): %zu/%zu elements bit-identical to CPU, NaN/unwritten=%zu, mismatches=%zu => %s\n",exact,(size_t)M*N,nan,bad,pass?"PASS":"FAIL");
  else printf("verify (arbitrary f16 inputs): %zu elements, max err relative to sum|terms| = %.3g, NaN/unwritten=%zu, out-of-tolerance=%zu => %s\n",(size_t)M*N,maxrel,nan,bad,pass?"PASS":"FAIL");
  if(iters>0 && pass){ double flop=2.0*M*N*K; for(int rep=0;rep<3;rep++){ t0=now(); RUN(iters); double dt=now()-t0; printf("bench rep %d: %d dispatches in %.3f ms -> %.3f TFLOP/s\n",rep,iters,1e3*dt,flop*iters/dt/1e12); } }
  printf("RESULT: %s\n",pass?"PASS":"FAIL");
  return pass?0:3;
}
