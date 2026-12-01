#include <vulkan/vulkan.h>
#include <stdio.h>
static const char* ct(VkComponentTypeKHR t){switch(t){case 0:return"f16";case 1:return"f32";case 2:return"f64";case 3:return"s8";case 4:return"s16";case 5:return"s32";case 6:return"s64";case 7:return"u8";case 8:return"u16";case 9:return"u32";case 10:return"u64";default:return"?";}}
static const char* sc(VkScopeKHR s){switch(s){case 1:return"Device";case 2:return"Workgroup";case 3:return"Subgroup";case 5:return"QueueFamily";default:return"?";}}
int main(void){
 VkApplicationInfo ai={VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.apiVersion=VK_API_VERSION_1_1;
 VkInstanceCreateInfo ici={VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&ai;
 VkInstance inst; if(vkCreateInstance(&ici,0,&inst)){printf("no instance\n");return 1;}
 uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,0); VkPhysicalDevice d[16]; if(n>16)n=16; vkEnumeratePhysicalDevices(inst,&n,d);
 PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR q=(PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst,"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
 for(uint32_t i=0;i<n;i++){
   VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d[i],&p);
   printf("\n### %s ###\n",p.deviceName);
   if(!q){printf("  (KHR coopmat query not in loader)\n");continue;}
   uint32_t c=0; q(d[i],&c,0); printf("  coopmat configs: %u\n",c);
   if(c){VkCooperativeMatrixPropertiesKHR m[256]; if(c>256)c=256; for(uint32_t k=0;k<c;k++){m[k].sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;m[k].pNext=0;} q(d[i],&c,m);
     for(uint32_t k=0;k<c;k++) printf("   %2ux%2ux%-2u A=%-3s B=%-3s C=%-3s ->%-3s sat=%u %s\n",m[k].MSize,m[k].NSize,m[k].KSize,ct(m[k].AType),ct(m[k].BType),ct(m[k].CType),ct(m[k].ResultType),m[k].saturatingAccumulation,sc(m[k].scope));}
 }
 uint32_t g=0; vkEnumeratePhysicalDeviceGroups(inst,&g,0);
 printf("\n=== device groups: %u ===\n",g);
 if(g){VkPhysicalDeviceGroupProperties gp[8]; if(g>8)g=8; for(uint32_t i=0;i<g;i++){gp[i].sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;gp[i].pNext=0;} vkEnumeratePhysicalDeviceGroups(inst,&g,gp);
   for(uint32_t i=0;i<g;i++) printf("  group %u: %u device(s), subsetAlloc=%u\n",i,gp[i].physicalDeviceCount,gp[i].subsetAllocation);}
 return 0;
}
