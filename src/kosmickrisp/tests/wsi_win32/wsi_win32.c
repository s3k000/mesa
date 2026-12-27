/*
 * Windows and swapchains: sizes, waits for presents, several at once.
 * SPDX-License-Identifier: MIT
 */

#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

#include <process.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond, ...)                                                       \
   do {                                                                        \
      if (!(cond)) {                                                           \
         printf("FAIL (line %d): ", __LINE__);                                 \
         printf(__VA_ARGS__);                                                  \
         puts("");                                                             \
         failures++;                                                           \
      }                                                                        \
   } while (0)
#define VK(expr)                                                               \
   do {                                                                        \
      VkResult r_ = (expr);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         printf("FAIL (line %d): %s -> %d\n", __LINE__, #expr, r_);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static volatile LONG failures;
static VkInstance instance;
static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static CRITICAL_SECTION queue_lock;
static PFN_vkWaitForPresentKHR wait_for_present;

struct win {
   HWND wnd;
   VkSurfaceKHR surface;
   VkSwapchainKHR chain;
   VkImage images[8];
   VkCommandPool pool;
   VkFence fence;
   VkSemaphore drawn;
   uint64_t id;
};

static LRESULT CALLBACK
proc(HWND w, UINT m, WPARAM a, LPARAM b)
{
   return DefWindowProcW(w, m, a, b);
}

static void
pump(void)
{
   MSG m;
   while (PeekMessageW(&m, NULL, 0, 0, PM_REMOVE))
      DispatchMessageW(&m);
}

static void
resize(HWND wnd, int w, int h)
{
   RECT r = {0, 0, w, h};
   AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
   SetWindowPos(wnd, NULL, 0, 0, r.right - r.left, r.bottom - r.top,
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
   pump();
}

static VkExtent2D
window_size(const struct win *w)
{
   VkSurfaceCapabilitiesKHR caps;
   VK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pdev, w->surface, &caps));
   return caps.currentExtent;
}

static void
make_chain(struct win *w, VkExtent2D size)
{
   const VkSwapchainKHR old = w->chain;
   const VkSwapchainCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = w->surface,
      .minImageCount = 3,
      .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
      .imageExtent = size,
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
      .oldSwapchain = old,
   };
   VK(vkCreateSwapchainKHR(dev, &ci, NULL, &w->chain));
   if (old)
      vkDestroySwapchainKHR(dev, old, NULL);
   uint32_t n = 8;
   VK(vkGetSwapchainImagesKHR(dev, w->chain, &n, w->images));
   w->id = 0;
}

static struct win
open_window(int x, int width, int height)
{
   struct win w = {0};
   w.wnd = CreateWindowW(L"wsi_win32", L"wsi_win32", WS_OVERLAPPEDWINDOW, x, 60,
                         100, 100, NULL, NULL, GetModuleHandleW(NULL), NULL);
   ShowWindow(w.wnd, SW_SHOWNOACTIVATE);
   resize(w.wnd, width, height);
   const VkWin32SurfaceCreateInfoKHR si = {
      .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
      .hinstance = GetModuleHandleW(NULL),
      .hwnd = w.wnd,
   };
   VK(vkCreateWin32SurfaceKHR(instance, &si, NULL, &w.surface));
   VkBool32 ok;
   VK(vkGetPhysicalDeviceSurfaceSupportKHR(pdev, 0, w.surface, &ok));
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &w.pool));
   VK(vkCreateFence(dev, &(VkFenceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &w.fence));
   VK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}, NULL, &w.drawn));
   return w;
}

static void
close_window(struct win *w)
{
   vkDeviceWaitIdle(dev);
   vkDestroySwapchainKHR(dev, w->chain, NULL);
   vkDestroySurfaceKHR(instance, w->surface, NULL);
   vkDestroySemaphore(dev, w->drawn, NULL);
   vkDestroyFence(dev, w->fence, NULL);
   vkDestroyCommandPool(dev, w->pool, NULL);
   if (IsWindow(w->wnd))
      DestroyWindow(w->wnd);
   pump();
}

/* Draws and presents one picture, with the next number */
static VkResult
present(struct win *w)
{
   uint32_t index;
   VkResult r = vkAcquireNextImageKHR(dev, w->chain, 5000000000ull,
                                      VK_NULL_HANDLE, w->fence, &index);
   if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR)
      return r;
   VK(vkWaitForFences(dev, 1, &w->fence, VK_TRUE, 5000000000ull));
   VK(vkResetFences(dev, 1, &w->fence));
   VkCommandBuffer cmd;
   VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = w->pool, .commandBufferCount = 1}, &cmd));
   VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
   VkImageMemoryBarrier b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .image = w->images[index],
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &b);
   const VkClearColorValue color = {{0.2f, (float)(w->id % 60) / 60, 0.4f, 1}};
   vkCmdClearColorImage(cmd, w->images[index],
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1,
                        &b.subresourceRange);
   b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   b.dstAccessMask = 0;
   b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0,
                        NULL, 1, &b);
   VK(vkEndCommandBuffer(cmd));

   const uint64_t id = ++w->id;
   const VkPresentIdKHR pid = {
      .sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR,
      .swapchainCount = 1, .pPresentIds = &id};
   EnterCriticalSection(&queue_lock);
   VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
      .pCommandBuffers = &cmd, .signalSemaphoreCount = 1,
      .pSignalSemaphores = &w->drawn}, w->fence));
   r = vkQueuePresentKHR(queue, &(VkPresentInfoKHR){
      .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .pNext = &pid,
      .waitSemaphoreCount = 1, .pWaitSemaphores = &w->drawn,
      .swapchainCount = 1, .pSwapchains = &w->chain, .pImageIndices = &index});
   LeaveCriticalSection(&queue_lock);
   VK(vkWaitForFences(dev, 1, &w->fence, VK_TRUE, 5000000000ull));
   VK(vkResetFences(dev, 1, &w->fence));
   vkFreeCommandBuffers(dev, w->pool, 1, &cmd);
   return r;
}

static void
check_capabilities(void)
{
   struct win w = open_window(60, 320, 240);
   VkSurfaceCapabilitiesPresentWait2KHR wait2 = {
      .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR};
   VkSurfaceCapabilitiesPresentId2KHR id2 = {
      .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR,
      .pNext = &wait2};
   VkSurfaceCapabilities2KHR caps = {
      .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, .pNext = &id2};
   PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR get =
      (PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR)vkGetInstanceProcAddr(
         instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR");
   VK(get(pdev, &(VkPhysicalDeviceSurfaceInfo2KHR){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
      .surface = w.surface}, &caps));
   CHECK(id2.presentId2Supported && wait2.presentWait2Supported,
         "capabilities: id2 %u, wait2 %u", id2.presentId2Supported,
         wait2.presentWait2Supported);
   close_window(&w);
}

static void
check_sizes(void)
{
   struct win w = open_window(60, 320, 240);
   const VkExtent2D asked = window_size(&w);
   make_chain(&w, asked);
   VkResult r = present(&w);
   CHECK(r == VK_SUCCESS, "size: %d for a window that fits", r);
   resize(w.wnd, 400, 300);
   r = present(&w);
   CHECK(r == VK_SUBOPTIMAL_KHR, "size: %d after the window grew", r);

   /* The window changes between the question and the swapchain */
   const VkExtent2D before = window_size(&w);
   resize(w.wnd, 500, 350);
   make_chain(&w, before);
   present(&w);
   r = present(&w);
   CHECK(r == VK_SUBOPTIMAL_KHR, "size: %d after the window grew early", r);
   make_chain(&w, window_size(&w));
   r = present(&w);
   CHECK(r == VK_SUCCESS, "size: %d with the new size", r);

   DestroyWindow(w.wnd);
   pump();
   r = present(&w);
   CHECK(r == VK_ERROR_SURFACE_LOST_KHR, "size: %d without a window", r);
   close_window(&w);
}

static unsigned __stdcall
present_later(void *data)
{
   Sleep(300);
   present(data);
   return 0;
}

static void
check_waits(void)
{
   struct win w = open_window(60, 320, 240);
   make_chain(&w, window_size(&w));
   present(&w);
   /* 2^32 ms, which is nothing in 32 bits, and for ever */
   const uint64_t times[2] = {(1ull << 32) * 1000000, UINT64_MAX};
   for (int i = 0; i < 2; i++) {
      HANDLE t = (HANDLE)_beginthreadex(NULL, 0, present_later, &w, 0, NULL);
      const VkResult r = wait_for_present(dev, w.chain, w.id + 1, times[i]);
      CHECK(r == VK_SUCCESS, "wait %d: %d", i, r);
      WaitForSingleObject(t, INFINITE);
      CloseHandle(t);
   }
   const ULONGLONG start = GetTickCount64();
   const VkResult r = wait_for_present(dev, w.chain, w.id + 1, 200000000);
   const ULONGLONG took = GetTickCount64() - start;
   CHECK(r == VK_TIMEOUT && took >= 150 && took < 1000,
         "wait: %d after %llu ms of 200", r, took);
   close_window(&w);
}

/* Windows of their own threads, each with a new swapchain now and then */
static unsigned __stdcall
window_thread(void *data)
{
   struct win w = open_window(60 + 200 * (int)(intptr_t)data, 180, 160);
   for (int round = 0; round < 12; round++) {
      resize(w.wnd, 180 + round, 160 + round);
      make_chain(&w, window_size(&w));
      for (int i = 0; i < 10; i++) {
         const VkResult r = present(&w);
         CHECK(r == VK_SUCCESS, "window %d, round %d: %d", (int)(intptr_t)data,
               round, r);
         pump();
      }
   }
   EnterCriticalSection(&queue_lock);
   close_window(&w);
   LeaveCriticalSection(&queue_lock);
   return 0;
}

static void
check_many(void)
{
   HANDLE t[4];
   for (intptr_t i = 0; i < 4; i++)
      t[i] = (HANDLE)_beginthreadex(NULL, 0, window_thread, (void *)i, 0, NULL);
   CHECK(WaitForMultipleObjects(4, t, TRUE, 30000) == WAIT_OBJECT_0,
         "four windows are not done in 30 s");
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   InitializeCriticalSection(&queue_lock);
   RegisterClassW(&(WNDCLASSW){.lpfnWndProc = proc,
                               .hInstance = GetModuleHandleW(NULL),
                               .lpszClassName = L"wsi_win32"});
   const char *ie[] = {"VK_KHR_surface", "VK_KHR_win32_surface",
                       "VK_KHR_get_surface_capabilities2"};
   VK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3},
      .enabledExtensionCount = 3, .ppEnabledExtensionNames = ie}, NULL,
      &instance));
   uint32_t one = 1;
   vkEnumeratePhysicalDevices(instance, &one, &pdev);
   VkPhysicalDevicePresentWaitFeaturesKHR pw = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
      .presentWait = VK_TRUE};
   VkPhysicalDevicePresentIdFeaturesKHR pi = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
      .pNext = &pw, .presentId = VK_TRUE};
   const char *de[] = {"VK_KHR_swapchain", "VK_KHR_present_id",
                       "VK_KHR_present_wait"};
   const float priority = 1;
   VK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &pi,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
         .pQueuePriorities = &priority},
      .enabledExtensionCount = 3, .ppEnabledExtensionNames = de}, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
   wait_for_present = (PFN_vkWaitForPresentKHR)vkGetDeviceProcAddr(
      dev, "vkWaitForPresentKHR");

   check_capabilities();
   check_sizes();
   check_waits();
   check_many();
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   if (failures)
      printf("%ld wrong\n", failures);
   else
      puts("PASS");
   return failures != 0;
}
