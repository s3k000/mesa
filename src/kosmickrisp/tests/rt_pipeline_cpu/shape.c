// Copyright 2026 Guesthouse contributors
// SPDX-License-Identifier: MIT
//
// makes one ray tracing pipeline and submits nothing: shape DEPTH STAGE...   the driver writes its library (KK_KOSM_RT_DUMP)
// --: another pipeline of the same program from here on
// STAGE: FILE.spv[:SEED] with rgen, rmiss, rchit, rahit, rint, rcall before .spv. Groups: general ones by themselves; +FILE joins the hit group before it, !FILE is in no group.
#define _DARWIN_C_SOURCE
#include "vk_small.h"
#include <time.h>
#include <unistd.h>
static VkShaderModule mod(const char*n){FILE*f=fopen(n,"rb");if(!f){puts(n);exit(1);}static uint32_t b[1<<20];size_t s=fread(b,1,sizeof b,f);fclose(f);VkShaderModule m;OK(CreateShaderModule_(dev,&(VkShaderModuleCreateInfo){VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=s,.pCode=b},NULL,&m));return m;}
static PFN_vkGetDeviceProcAddr dpa;static VkPhysicalDeviceMemoryProperties types;
static VkBuffer table_buffer(uint8_t**cpu,uint64_t*address){ /* 4 KB with an address, that the program can write, or without cpu cannot */
#define D(n) ((PFN_vk##n)dpa(dev,"vk"#n))
 VkBuffer b;OK(D(CreateBuffer)(dev,&(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=4096,.usage=VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT},NULL,&b));
 VkMemoryRequirements mr;D(GetBufferMemoryRequirements)(dev,b,&mr);uint32_t mt=0;VkDeviceMemory m;for(;mt<32;mt++)if((mr.memoryTypeBits>>mt&1)&&!(types.memoryTypes[mt].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)==!cpu)break;
 OK(D(AllocateMemory)(dev,&(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,&(VkMemoryAllocateFlagsInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,NULL,VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT},mr.size,mt},NULL,&m));
 OK(D(BindBufferMemory)(dev,b,m,0));void*x;if(cpu){OK(D(MapMemory)(dev,m,0,VK_WHOLE_SIZE,0,&x));memset(x,0,4096);*cpu=x;}*address=D(GetBufferDeviceAddress)(dev,&(VkBufferDeviceAddressInfo){VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,NULL,b});return b;}
int main(int c,char**v){
 VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
 VkPhysicalDeviceAccelerationStructureFeaturesKHR as={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,&rt};
 VkPhysicalDeviceVulkan13Features f3={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,&as};
 VkPhysicalDeviceVulkan12Features f2={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,&f3};
 open_physical(&f2); if(!getenv("ROBUST")){memset(&features.features,0,sizeof features.features);features.features.shaderInt64=1;f3.robustImageAccess=0;} const char*e[]={"VK_KHR_ray_tracing_pipeline","VK_KHR_acceleration_structure","VK_KHR_deferred_host_operations"}; open_device(3,e);
 PFN_vkGetDeviceProcAddr g=(PFN_vkGetDeviceProcAddr)gipa(in,"vkGetDeviceProcAddr"); PFN_vkCreateRayTracingPipelinesKHR mk=(PFN_vkCreateRayTracingPipelinesKHR)g(dev,"vkCreateRayTracingPipelinesKHR");
 PFN_vkGetRayTracingShaderGroupHandlesKHR gh=(PFN_vkGetRayTracingShaderGroupHandlesKHR)g(dev,"vkGetRayTracingShaderGroupHandlesKHR");
 VkDescriptorSetLayoutBinding x[]={{0,VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,1,VK_SHADER_STAGE_ALL},{1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_ALL},{2,VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1,VK_SHADER_STAGE_ALL}};
 VkDescriptorSetLayout sl; OK(CreateDescriptorSetLayout_(dev,&(VkDescriptorSetLayoutCreateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,NULL,0,3,x},NULL,&sl));
 VkPipelineLayout pl; OK(CreatePipelineLayout_(dev,&(VkPipelineLayoutCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&sl},NULL,&pl));
 static VkPipelineShaderStageCreateInfo st[64];static VkRayTracingShaderGroupCreateInfoKHR gr[64];static uint32_t seed[64];static VkSpecializationInfo sp[64];const VkSpecializationMapEntry me={0,0,4};int ns=0,ng=0,at=2,more=0;
 again: ns=ng=0;memset(st,0,sizeof st);memset(gr,0,sizeof gr);
 for(int i=at;i<c;i++){char*n=v[i]; if(!strcmp(n,"--")){more=i+1;break;}int join=*n=='+',lone=*n=='!';n+=join||lone;char*colon=strchr(n,':');if(colon){*colon=0;seed[ns]=atoi(colon+1);}
  VkShaderStageFlagBits s=strstr(n,"rgen")?VK_SHADER_STAGE_RAYGEN_BIT_KHR:strstr(n,"rmiss")?VK_SHADER_STAGE_MISS_BIT_KHR:strstr(n,"rchit")?VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR:strstr(n,"rahit")?VK_SHADER_STAGE_ANY_HIT_BIT_KHR:strstr(n,"rint")?VK_SHADER_STAGE_INTERSECTION_BIT_KHR:VK_SHADER_STAGE_CALLABLE_BIT_KHR;
  sp[ns]=(VkSpecializationInfo){1,&me,4,&seed[ns]};
  st[ns]=(VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=s,.module=mod(n),.pName="main",.pSpecializationInfo=colon?&sp[ns]:NULL};
  if(lone){ns++;continue;}
  if(!join){gr[ng]=(VkRayTracingShaderGroupCreateInfoKHR){VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,NULL,VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,~0u,~0u,~0u,~0u};ng++;}
  VkRayTracingShaderGroupCreateInfoKHR*q=&gr[ng-1]; int hit=1;
  if(s==VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR)q->closestHitShader=ns;else if(s==VK_SHADER_STAGE_ANY_HIT_BIT_KHR)q->anyHitShader=ns;else if(s==VK_SHADER_STAGE_INTERSECTION_BIT_KHR)q->intersectionShader=ns;else{q->generalShader=ns;hit=0;}
  if(hit)q->type=q->intersectionShader!=~0u?VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
  ns++;}

 VkPipeline p; OK(mk(dev,0,0,1,&(VkRayTracingPipelineCreateInfoKHR){VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,.stageCount=ns,.pStages=st,.groupCount=ng,.pGroups=gr,.maxPipelineRayRecursionDepth=atoi(v[1]),.layout=pl,.pDynamicState=getenv("STACK")?&(VkPipelineDynamicStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,.dynamicStateCount=1,.pDynamicStates=&(VkDynamicState){VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR}}:NULL},NULL,&p));
 uint32_t h[64*8]; OK(gh(dev,p,0,ng,sizeof h,h));
 for(int i=0;i<ng;i++){VkShaderStageFlagBits s=gr[i].generalShader==~0u?0:st[gr[i].generalShader].stage;printf("group %c",!s?'h':s==VK_SHADER_STAGE_RAYGEN_BIT_KHR?'r':s==VK_SHADER_STAGE_MISS_BIT_KHR?'m':'c');for(int k=0;k<8;k++)printf(" %08x",h[i*8+k]);puts("");}
 if(getenv("RECORD")){ /* a launch and an indirect one, recorded, and submitted only with SUBMIT: for a helper that gives a GPU nothing */
#define F(n) ((PFN_vk##n)g(dev,"vk"#n))
  const int submit=getenv("SUBMIT")!=NULL,times=submit?atoi(getenv("SUBMIT")):0; if(getenv("WAIT"))usleep(1000*atoi(getenv("WAIT")));
  if(getenv("BURN")){ /* views, so that later objects get high numbers in the bridge */
   VkImage im;VkMemoryRequirements mr;VkDeviceMemory mm;OK(F(CreateImage)(dev,&(VkImageCreateInfo){VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,.format=VK_FORMAT_R8G8B8A8_UNORM,.extent={4,4,1},.mipLevels=1,.arrayLayers=1,.samples=1,.usage=VK_IMAGE_USAGE_SAMPLED_BIT},NULL,&im));
   F(GetImageMemoryRequirements)(dev,im,&mr);uint32_t mt=0;while(!(mr.memoryTypeBits>>mt&1))mt++;OK(F(AllocateMemory)(dev,&(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,NULL,mr.size,mt},NULL,&mm));OK(F(BindImageMemory)(dev,im,mm,0));
   for(int i=atoi(getenv("BURN"));i--;){VkImageView w;OK(F(CreateImageView)(dev,&(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=im,.viewType=VK_IMAGE_VIEW_TYPE_2D,.format=VK_FORMAT_R8G8B8A8_UNORM,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}},NULL,&w));}}
  VkCommandPool cp;VkCommandBuffer cb;OK(F(CreateCommandPool)(dev,&(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO},NULL,&cp));
  OK(F(AllocateCommandBuffers)(dev,&(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,NULL,cp,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1},&cb));
  OK(F(BeginCommandBuffer)(cb,&(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=getenv("SIMULTANEOUS")?VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT:0}));F(CmdBindPipeline)(cb,VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,p);if(getenv("STACK"))F(CmdSetRayTracingPipelineStackSizeKHR)(cb,atoi(getenv("STACK")));
  VkStridedDeviceAddressRegionKHR r={0x100000,64,64},z={0};
  if(getenv("TABLE")){ /* a real one, with the record of the group TABLE_RG: TABLE=1 written there, TABLE=2 brought by a copy of these commands */
   dpa=g;((PFN_vkGetPhysicalDeviceMemoryProperties)gipa(in,"vkGetPhysicalDeviceMemoryProperties"))(phys,&types);uint8_t*cpu;uint64_t at,at2;VkBuffer b=table_buffer(&cpu,&at);memcpy(cpu+128,h+8*atoi(getenv("TABLE_RG")),32);r.deviceAddress=at+128;
   if(atoi(getenv("TABLE"))==2){VkBuffer b2=table_buffer(NULL,&at2);F(CmdCopyBuffer)(cb,b,b2,1,&(VkBufferCopy){0,256,1024});r.deviceAddress=at2+256+128;}}
  struct timespec x0,x1;const int many=getenv("LAUNCHES")?atoi(getenv("LAUNCHES")):1;clock_gettime(CLOCK_MONOTONIC,&x0);for(int i=0;i<many;i++)F(CmdTraceRaysKHR)(cb,&r,&z,&z,&z,8,4,1);
  clock_gettime(CLOCK_MONOTONIC,&x1);if(many>1)printf("launches %d recorded in %ld us\n",many,(x1.tv_sec-x0.tv_sec)*1000000+(x1.tv_nsec-x0.tv_nsec)/1000);F(CmdTraceRaysIndirectKHR)(cb,&r,&z,&z,&z,0x200000);
  VkResult e=F(EndCommandBuffer)(cb);printf("recorded %d\n",e);fflush(stdout);
  if(submit){VkQueue q;F(GetDeviceQueue)(dev,0,0,&q);const char*rg=getenv("RG"); /* the shader that the step finds */
   if(rg){char t[16];sprintf(t,"%x",h[atoi(rg)*8+1]);setenv("KOSM_TEST_ANSWER",t,1);}
   /* OPEN=1: the submission waits for what this thread signals after it; OPEN=2: for what it has submitted before */
   const int open=getenv("OPEN")?atoi(getenv("OPEN")):0;VkSemaphore sem=0;const uint64_t one=1;VkTimelineSemaphoreSubmitInfo ts={VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,NULL,1,&one,0,NULL},sg={VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,NULL,0,NULL,1,&one};const VkPipelineStageFlags all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   if(open)OK(F(CreateSemaphore)(dev,&(VkSemaphoreCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,&(VkSemaphoreTypeCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,NULL,VK_SEMAPHORE_TYPE_TIMELINE,0}},NULL,&sem));
   if(open==2)OK(F(QueueSubmit)(q,1,&(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO,&sg,.signalSemaphoreCount=1,.pSignalSemaphores=&sem},0));
   struct timespec a,b;for(int i=0;i<times;i++){if(i&&getenv("GAP"))usleep(1000*atoi(getenv("GAP")));clock_gettime(CLOCK_MONOTONIC,&a);e=F(QueueSubmit)(q,1,&(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO,open?&ts:NULL,.waitSemaphoreCount=!!open,.pWaitSemaphores=&sem,.pWaitDstStageMask=&all,.commandBufferCount=1,.pCommandBuffers=&cb},0);clock_gettime(CLOCK_MONOTONIC,&b);
    if(open==1)OK(F(SignalSemaphore)(dev,&(VkSemaphoreSignalInfo){VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,NULL,sem,1}));
    printf("submitted %d in %ld ms, idle %d\n",e,(b.tv_sec-a.tv_sec)*1000+(b.tv_nsec-a.tv_nsec)/1000000,F(QueueWaitIdle)(q));clock_gettime(CLOCK_MONOTONIC,&b);printf("done in %ld us\n",(b.tv_sec-a.tv_sec)*1000000+(b.tv_nsec-a.tv_nsec)/1000);fflush(stdout);}}
  F(DestroyCommandPool)(dev,cp,NULL);}
 if(more){((PFN_vkDestroyPipeline)g(dev,"vkDestroyPipeline"))(dev,p,NULL);puts("another pipeline");fflush(stdout);at=more;more=0;goto again;}
 ((PFN_vkDestroyPipeline)g(dev,"vkDestroyPipeline"))(dev,p,NULL);((PFN_vkDestroyPipelineLayout)g(dev,"vkDestroyPipelineLayout"))(dev,pl,NULL);((PFN_vkDestroyDescriptorSetLayout)g(dev,"vkDestroyDescriptorSetLayout"))(dev,sl,NULL);
 ((PFN_vkDestroyDevice)g(dev,"vkDestroyDevice"))(dev,NULL);
 puts("device destroyed");fflush(stdout);_exit(0);}
