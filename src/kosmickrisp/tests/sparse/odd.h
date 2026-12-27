/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Cases that each were wrong once: memory with a small buffer in it, the largest
 * buffer, a mip tail of many tiles bound in parts, borders, cubes, elements of three
 * components and of 64 bits. Part of sparse.c.
 */
#include "odd_border_comp.h"
#include "odd_cube_comp.h"
#include "odd_r64_comp.h"
#include "odd_texel_comp.h"

static bool has_r64, has_border;

static bool alive(void)
{
   const VkResult r = DeviceWaitIdle_(dev);
   return r == VK_SUCCESS;
}

/* To run before there is any sparse resource: memory in which a small buffer lies is not made of tiles, and a
 * tile can be had from it all the same. */
static void test_apart(void)
{
   VkMemoryRequirements r, pr;
   VkBuffer small = buffer(TILE, 0, &pr);
   VkBuffer sparse = buffer(4 * TILE, VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT, &r);
   DestroyBuffer_(dev, sparse, NULL);
   VkDeviceMemory heap = memory(32 * TILE, r.memoryTypeBits & pr.memoryTypeBits, false);
   OK(BindBufferMemory_(dev, small, heap, 0));
   sparse = buffer(4 * TILE, VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT, &r);
   bind_buffer(sparse, &(VkSparseMemoryBind){TILE, 2 * TILE, heap, 30 * TILE, 0}, 1);
   begin();
   CmdFillBuffer_(cmd, small, 0, TILE, 11);
   CmdFillBuffer_(cmd, sparse, 0, 4 * TILE, 22);
   barrier();
   CmdCopyBuffer_(cmd, small, out.b, 1, &(VkBufferCopy){100, 0, 4});
   for (uint32_t i = 0; i < 4; i++)
      CmdCopyBuffer_(cmd, sparse, out.b, 1, &(VkBufferCopy){i * TILE + 100, 4 + 4 * i, 4});
   finish();
   CHECK(out.p[0] == 11 && !out.p[1] && out.p[2] == 22 && out.p[3] == 22 && !out.p[4], "read %u, %u %u %u %u", out.p[0],
         out.p[1], out.p[2], out.p[3], out.p[4]);
   CHECK(alive(), "the device is lost");
   DestroyBuffer_(dev, small, NULL);
   DestroyBuffer_(dev, sparse, NULL);
   FreeMemory_(dev, heap, NULL);
}

static void test_largest(void)
{
   I(GetPhysicalDeviceProperties2);
   VkPhysicalDeviceVulkan13Properties p13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
   GetPhysicalDeviceProperties2(phys, &(VkPhysicalDeviceProperties2){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p13});
   const uint64_t most = p13.maxBufferSize, sizes[] = {most, most - 1, most - 65535, most - 65536, most - 65537,
                                                       UINT64_MAX - 65535, UINT64_MAX};
   for (uint32_t i = 0; i < 14; i++) {
      const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | (i % 2 ? VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT : 0);
      VkBuffer b = VK_NULL_HANDLE;
      const VkResult r = CreateBuffer_(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT, .size = sizes[i / 2],
         .usage = use}, NULL, &b);
      CHECK(r == VK_SUCCESS || r == VK_ERROR_OUT_OF_DEVICE_MEMORY, "size %#llx: %d", (unsigned long long)sizes[i / 2], r);
      CHECK(alive(), "size %#llx, use %#x: the device is lost", (unsigned long long)sizes[i / 2], use);
      if (r == VK_SUCCESS)
         DestroyBuffer_(dev, b, NULL);
   }
}

/* 16384 by 128 texels that shaders may write: the levels from 1 on are a tail of many tiles. */
static void test_tail(void)
{
   struct img m = image(VK_FORMAT_R32_UINT, 16384, 128, 15, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
   const uint32_t first = m.s.imageMipTailFirstLod, tiles = (uint32_t)(m.s.imageMipTailSize / TILE);
   CHECK(tiles > 1 && first < 15, "a tail of %u tiles from level %u", tiles, first);
   if (tiles < 2 || first >= 15)
      return;
   VkDeviceMemory heap[2] = {memory(m.s.imageMipTailSize, m.r.memoryTypeBits, false),
                             memory(m.s.imageMipTailSize, m.r.memoryTypeBits, false)};
   VkImageView all = view(m.i, m.f, m.aspect, 0, 15), one[15];
   VkDescriptorSet s[15];
   for (uint32_t l = first; l < 15; l++) {
      s[l] = set();
      one[l] = view(m.i, m.f, m.aspect, l, 1);
      write_image(s[l], 4, all, nearest);
      write_image(s[l], 5, one[l], VK_NULL_HANDLE);
   }
   begin();
   image_to(m.i, m.aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   finish();
   const uint32_t half = tiles / 2;
   const struct { int heap; uint32_t at, count; bool whole; } step[] = {
      {0, 0, half, false}, {1, half, tiles - half, true}, {-1, 0, 1, false}, {1, 0, 1, true}, {-1, tiles - 1, 1, false},
      {0, 0, tiles, true}, {-1, 0, tiles, false}, {0, 1, tiles - 1, false}, {0, 0, 1, true}};
   for (uint32_t k = 0; k < sizeof(step) / sizeof(step[0]); k++) {
      const bool gone = step[k].heap < 0;
      const VkSparseMemoryBind b = {m.s.imageMipTailOffset + (uint64_t)step[k].at * TILE, (uint64_t)step[k].count * TILE,
                                    gone ? VK_NULL_HANDLE : heap[step[k].heap], gone ? 0 : (uint64_t)step[k].at * TILE, 0};
      bind_opaque(m.i, &b, 1);
      begin();
      for (uint32_t l = first; l < 15; l++) {
         const uint32_t w = minify(16384, l), h = minify(128, l), n = w >= 1024 ? 8 : 1;
         const struct push p = {{n, 1}, {w / n, h}, {w, h}, l, 0, w / n > 3 ? 3 : 0, 0};
         dispatch(p_uint, s[l], &p, sizeof(p), n);
         CmdCopyBuffer_(cmd, out.b, out.b, 1, &(VkBufferCopy){0, 65536 + l * 128, n * 16});
         barrier();
      }
      finish();
      for (uint32_t l = first; l < 15; l++)
         for (uint32_t i = 0; i < (minify(16384, l) >= 1024 ? 8 : 1); i++) {
            const uint32_t got = out.p[16384 + l * 32 + i * 4 + 3];
            CHECK(got == (step[k].whole ? 7u : 0u), "step %u level %u place %u: resident %u", k, l, i, got);
         }
   }
   OK(DeviceWaitIdle_(dev));
   for (uint32_t l = first; l < 15; l++)
      DestroyImageView_(dev, one[l], NULL);
   DestroyImageView_(dev, all, NULL);
   DestroyImage_(dev, m.i, NULL);
   FreeMemory_(dev, heap[0], NULL);
   FreeMemory_(dev, heap[1], NULL);
}

/* The left tile of the first row is bound, of the whole image or of faces 1 and 4. */
static void odd(uint32_t cube)
{
   if (cube || has_border) {
      VkPipeline p_image = cube ? compute(odd_cube_comp, sizeof(odd_cube_comp)) : compute(odd_border_comp, sizeof(odd_border_comp));
      more_flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
      struct img m = image(VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, cube ? 6 : 1,
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
      more_flags = 0;
      VkDeviceMemory heap = memory(4 * TILE, m.r.memoryTypeBits, false);
      VkImageView v[2] = {view(m.i, m.f, m.aspect, 0, 1)};
      VkSampler border = nearest;
      if (cube) {
         OK(CreateImageView_(dev, &(VkImageViewCreateInfo){VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = m.i,
            .viewType = VK_IMAGE_VIEW_TYPE_CUBE, .format = m.f, .subresourceRange = {m.aspect, 0, 1, 0, 6}}, NULL, &v[1]));
      } else {
         v[1] = v[0];
         const VkSamplerCustomBorderColorCreateInfoEXT own = {
            VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT, NULL,
            {.float32 = {17 / 255.f, 34 / 255.f, 51 / 255.f, 68 / 255.f}}, m.f};
         OK(CreateSampler_(dev, &(VkSamplerCreateInfo){VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, &own,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, .maxLod = VK_LOD_CLAMP_NONE,
            .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT}, NULL, &border));
      }
      VkDescriptorSet s = set();
      write_image(s, 4, v[0], border);
      write_image(s, 5, v[1], VK_NULL_HANDLE);
      VkSparseImageMemoryBind b[2];
      for (uint32_t i = 0; i < 2; i++)
         b[i] = (VkSparseImageMemoryBind){{m.aspect, 0, cube ? 1 + 3 * i : 0}, {0, 0, 0}, {128, 128, 1}, heap, i * TILE, 0};
      bind_image(m.i, b, cube ? 2 : 1);
      begin();
      image_to(m.i, m.aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
      for (uint32_t i = 0; i < m.layers; i++)
         CmdCopyBufferToImage_(cmd, staging.b, m.i, VK_IMAGE_LAYOUT_GENERAL, 1, &(VkBufferImageCopy){
            (100 + i) * TILE, 128, 0, {m.aspect, 0, i, 1}, {0, 0, 0}, {128, 128, 1}});
      barrier();
      for (uint32_t face = 0; face < m.layers; face++) {
         dispatch(p_image, s, &face, 4, 8);
         CmdCopyBuffer_(cmd, out.b, out.b, 1, &(VkBufferCopy){0, 65536 + face * 64, 64});
         barrier();
      }
      finish();
      for (uint32_t face = 0; face < m.layers; face++) {
         const uint32_t *o = out.p + 16384 + face * 16;
         if (!cube) {
            CHECK(o[0] == 0x44332211 && o[1] == 0x22222222, "border: %#x, gathered %#x", o[0], o[1]);
            CHECK(o[4] == 0x64646464 && o[5] == 0x64646464 && o[6] && o[7], "a tile: %#x %#x, %u %u", o[4], o[5], o[6], o[7]);
            CHECK(!o[8] && !o[9] && !o[10] && !o[11], "a hole: %#x %#x, %u %u", o[8], o[9], o[10], o[11]);
            continue;
         }
         for (uint32_t i = 0; i < 4; i++) {
            const bool there = i == 0 && (face == 1 || face == 4);
            CHECK(o[i * 4] == (there ? (100 + face) * 0x01010101u : 0) && o[i * 4 + 2] == there,
                  "face %u place %u: %#x, resident %u", face, i, o[i * 4], o[i * 4 + 2]);
         }
      }
      OK(DeviceWaitIdle_(dev));
      DestroyImageView_(dev, v[0], NULL);
      if (cube)
         DestroyImageView_(dev, v[1], NULL);
      DestroyImage_(dev, m.i, NULL);
      FreeMemory_(dev, heap, NULL);
   }
}

static void test_border(void) { odd(0); }
static void test_cube(void) { odd(1); }

/* Tiles 1 and 3 of 4 are bound; elements of 12 bytes from byte 12 on, and of 8 bytes from tile 1 on. */
static void test_elements(void)
{
   VkMemoryRequirements r;
   VkBuffer b = buffer(4 * TILE, VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT, &r);
   VkDeviceMemory heap = memory(4 * TILE, r.memoryTypeBits, false);
   bind_buffer(b, (VkSparseMemoryBind[]){{TILE, TILE, heap, 0, 0}, {3 * TILE, TILE, heap, TILE, 0}}, 2);
   begin();
   CmdFillBuffer_(cmd, b, 0, VK_WHOLE_SIZE, 0x3f800000);
   finish();
   VkBufferView three, r64 = VK_NULL_HANDLE;
   OK(CreateBufferView_(dev, &(VkBufferViewCreateInfo){VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = b,
      .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 12, .range = 21840 * 12}, NULL, &three));
   VkDescriptorSet s = set();
   UpdateDescriptorSets_(dev, 1, &(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, 2, 0, 1,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, NULL, NULL, &three}, 0, NULL);
   /* a hole; over the edge into tile 1; in it; in tile 3; behind the end by a little, by much, and by what a
    * multiplication by three brings back to 2 and to the start */
   const uint32_t n = 8, at[12] = {n, 0, 0, 0, 10, 5460, 6000, 17000, 21840, 0x7ffffff0, 0x55555556, 0x55555555};
   VkPipeline p = compute(odd_texel_comp, sizeof(odd_texel_comp));
   begin();
   dispatch(p, s, at, sizeof(at), n);
   finish();
   for (uint32_t i = 0; i < n; i++) {
      const uint32_t *o = out.p + i * 4;
      const bool there = i == 2 || i == 3;
      CHECK(o[0] == (there ? 0x3f800000 : i == 1 ? o[0] : 0) && o[1] == (there || i == 1 ? 0x3f800000 : 0), "element %#x: %#x .. %#x",
            at[4 + i], o[0], o[1]);
      CHECK(i >= 4 ? o[2] == out.p[4 * 5 + 2] : o[2] == there, "element %#x: resident %u", at[4 + i], o[2]);
   }
   if (has_r64) {
      OK(CreateBufferView_(dev, &(VkBufferViewCreateInfo){VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = b,
         .format = VK_FORMAT_R64_UINT, .offset = TILE - 64, .range = VK_WHOLE_SIZE}, NULL, &r64));
      UpdateDescriptorSets_(dev, 1, &(VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, 3, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, NULL, NULL, &r64}, 0, NULL);
      VkPipeline q = compute(odd_r64_comp, sizeof(odd_r64_comp));
      for (uint32_t pass = 0; pass < 2; pass++) {
         begin();
         dispatch(q, s, (uint32_t[]){8, pass ? 4096 : 1, pass ? 0 : 4}, 12, 8);
         finish();
         for (uint32_t i = 0; i < 8; i++) {
            const uint64_t byte = TILE - 64 + 8ull * (pass ? i * 4096 : 4 + i), tile = byte / TILE;
            const uint32_t *o = out.p + i * 4, want = tile == 1 || tile == 3 ? 0x3f800000 : 0;
            CHECK(o[0] == want && o[1] == want && o[2] == (want != 0), "64 bits at %llu: %#x %#x, resident %u",
                  (unsigned long long)byte, o[0], o[1], o[2]);
         }
      }
      DestroyBufferView_(dev, r64, NULL);
   }
   DestroyBufferView_(dev, three, NULL);
   DestroyBuffer_(dev, b, NULL);
   FreeMemory_(dev, heap, NULL);
}
