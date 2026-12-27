/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Fragment shaders that write memory: in the order of the triangles where they
 * ask for it, and once a pixel with several samples. No window.
 *
 * fragment [TEST...]     all without an argument; KK_DRIVER names the driver
 */
#include "../vk_small.h"

#include <math.h>

#include "cover_frag.h"
#include "list_pixel_frag.h"
#include "list_sample_frag.h"
#include "loops_lock_frag.h"
#include "loops_sum_frag.h"
#include "loops_up_to_frag.h"
#include "mask_frag.h"
#include "once_early_frag.h"
#include "once_frag.h"
#include "pass_geom.h"
#include "plain_frag.h"
#include "touch_frag.h"
#include "touch_vert.h"
#include "tri_vert.h"

#define S 64u /* the target's side */
#define N 32u /* triangles of a draw, at most */
#define L 48u /* words of a pixel's list */

static struct buf tris, mask, list;
static VkImage shown; /* what the shaders write */
static VkImageView shown_view;
static VkDescriptorSet s0;
static bool can_touch, can_set;

static VkImage target(VkFormat f, uint32_t samples, VkImageUsageFlags use, VkImageView *v)
{
   const bool depth = f == VK_FORMAT_D32_SFLOAT;
   VkImage i;
   OK(CreateImage_(dev, &(VkImageCreateInfo){
      VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = {S, S, 1},
      .mipLevels = 1, .arrayLayers = 1, .samples = samples, .usage = use}, NULL, &i));
   VkMemoryRequirements r;
   GetImageMemoryRequirements_(dev, i, &r);
   OK(BindImageMemory_(dev, i, memory(r.size, r.memoryTypeBits, false), 0));
   OK(CreateImageView_(dev, &(VkImageViewCreateInfo){
      VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
      .subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}, NULL, v));
   return i;
}

/* 0, or 1 and more: 2 without depth clipping, 4 with a geometry shader */
static unsigned conservative;
static bool dynamic; /* polygon mode and range of z are set with commands */

static VkResult pipeline(const uint32_t *frag, size_t bytes, uint32_t samples, bool write_depth, VkPipeline *p)
{
   const VkFormat color = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1, .pColorAttachmentFormats = &color, .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT};
   const bool touches = frag == touch_frag;
   const VkPipelineShaderStageCreateInfo st[3] = {
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = touches ? module(touch_vert, sizeof(touch_vert)) : module(tri_vert, sizeof(tri_vert)), .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = module(frag, bytes), .pName = "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_GEOMETRY_BIT,
       .module = conservative & 4 ? module(pass_geom, sizeof(pass_geom)) : VK_NULL_HANDLE, .pName = "main"}};
   const VkPipelineViewportDepthClipControlCreateInfoEXT range = {
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
   const VkDynamicState states[2] = {VK_DYNAMIC_STATE_POLYGON_MODE_EXT, VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT};
   const VkPipelineRasterizationDepthClipStateCreateInfoEXT clip = {
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT, .depthClipEnable = !(conservative & 2)};
   const VkPipelineRasterizationConservativeStateCreateInfoEXT over = {
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT, &clip,
      .conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT};
   return CreateGraphicsPipelines_(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, .stageCount = conservative & 4 ? 3 : 2, .pStages = st, .layout = layout,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         dynamic ? &range : NULL, .viewportCount = 1, .pViewports = &(VkViewport){0, 0, S, S, 0, 1},
         .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {S, S}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, conservative & 1 ? &over : NULL, .lineWidth = 1,
         .depthClampEnable = conservative != 0},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = samples},
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = true,
         .depthWriteEnable = write_depth, .depthCompareOp = write_depth ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_LESS},
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = dynamic ? 2 : 0, .pDynamicStates = states},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1,
         .pAttachments = &(VkPipelineColorBlendAttachmentState){.colorWriteMask = 15}}}, NULL, p);
}

struct targets { VkImageView color, resolve, depth; VkImage resolved; };

static struct targets targets_of(uint32_t samples)
{
   struct targets t = {0};
   VkImage c = target(VK_FORMAT_R8G8B8A8_UNORM, samples, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &t.color);
   t.resolved = c;
   if (samples > 1)
      t.resolved = target(VK_FORMAT_R8G8B8A8_UNORM, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, &t.resolve);
   target(VK_FORMAT_D32_SFLOAT, samples, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &t.depth);
   return t;
}

static VkPipeline before; /* draws first in the same pass, if there is one */

static void draw(const struct targets *t, VkPipeline p, uint32_t first, uint32_t count, bool keep_depth)
{
   const VkRenderingAttachmentInfo c = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t->color,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .resolveMode = t->resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE, .resolveImageView = t->resolve,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL};
   const VkRenderingAttachmentInfo d = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t->depth,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = keep_depth ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue.depthStencil.depth = 1};
   barrier();
   CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {S, S}},
      .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &c, .pDepthAttachment = &d});
   CmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &s0, 0, NULL);
   if (before) {
      CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, before);
      CmdDraw_(cmd, 3 * count, 1, 3 * first, 0);
   }
   CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
   CmdDraw_(cmd, 3 * count, 1, 3 * first, 0);
   CmdEndRendering_(cmd);
   barrier();
}

static void clear(void)
{
   image_to(shown, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   CmdFillBuffer_(cmd, mask.b, 0, VK_WHOLE_SIZE, 0);
   CmdFillBuffer_(cmd, list.b, 0, VK_WHOLE_SIZE, 0);
   CmdClearColorImage_(cmd, shown, VK_IMAGE_LAYOUT_GENERAL, &(VkClearColorValue){.uint32 = {0}}, 1,
                       &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
}

static void copy_image(VkImage i, uint64_t offset)
{
   CmdCopyImageToBuffer_(cmd, i, VK_IMAGE_LAYOUT_GENERAL, out.b, 1,
      &(VkBufferImageCopy){offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {S, S, 1}});
}

static void random_triangles(void)
{
   float (*v)[4] = (void *)tris.p;
   for (uint32_t i = 0; i < N * 3; i++)
      for (int k = 0; k < 4; k++)
         v[i][k] = k == 3 ? 1 : k == 2 ? (rnd() % 1000) / 1000.f : (rnd() % 2000) / 1000.f - 1;
   for (uint32_t i = 1; i < N; i++) /* a third share an edge with the one before */
      if (rnd() % 3 == 0)
         memcpy(v[3 * i], v[3 * i - 3], 32);
}

/* One pass says who covers what, the next makes the lists. */
static void order(uint32_t samples, bool by_sample)
{
   VkPipeline cover, p;
   const struct targets t = targets_of(samples);
   OK(pipeline(mask_frag, sizeof(mask_frag), samples, true, &cover));
   OK(by_sample ? pipeline(list_sample_frag, sizeof(list_sample_frag), samples, true, &p)
                : pipeline(list_pixel_frag, sizeof(list_pixel_frag), samples, true, &p));
   unsigned pairs = 0, wrong = 0, apart = 0, apart_wrong = 0, lost = 0, twice = 0, texels = 0;
   for (uint32_t round = 0; round < 10; round++) {
      random_triangles();
      begin();
      clear();
      draw(&t, cover, 0, N, false);
      draw(&t, p, 0, N, false);
      copy_image(shown, 0);
      finish();
      for (uint32_t px = 0; px < S * S; px++) {
         const uint32_t *l = list.p + px * L, *m = mask.p + px * 32;
         int at[N];
         uint32_t hash = 0;
         memset(at, -1, sizeof(at));
         for (uint32_t k = 0; k < l[0] && k < 46; k++) {
            const uint32_t n = l[1 + k] & 31;
            twice += at[n] >= 0;
            at[n] = (int)k;
            hash = hash * 31 + n + 1;
         }
         texels += hash != out.p[px];
         for (uint32_t i = 0; i < N; i++) {
            if (!m[i])
               continue;
            lost += at[i] < 0;
            for (uint32_t j = 0; j < i; j++) {
               if (!m[j] || at[i] < 0 || at[j] < 0)
                  continue;
               if (m[i] & m[j])
                  pairs++, wrong += at[j] > at[i];
               else
                  apart++, apart_wrong += at[j] > at[i];
            }
         }
      }
   }
   printf("  %u samples, %s interlock: %u pairs, %u in the wrong order; %u with no sample in common, %u; %u lost, "
          "%u twice, %u texels unlike the list\n", samples, by_sample ? "sample" : "pixel", pairs, wrong, apart,
          apart_wrong, lost, twice, texels);
   CHECK(pairs > 10000 && !wrong, "order");
   /* where fragments may overlap, two of them may write a list at a time */
   CHECK((!lost || (by_sample && apart)) && !twice, "a triangle's fragment not once in the list");
   CHECK(!texels || apart, "the image");
   CHECK(by_sample || !apart_wrong, "order without a sample in common");
}

static void test_order(void)
{
   order(1, false);
   order(1, true);
   order(4, true);
   VkPipeline p;
   if (getenv("KK_PIXEL_INTERLOCK_MSAA"))
      order(4, false);
   else
      CHECK(pipeline(list_pixel_frag, sizeof(list_pixel_frag), 4, true, &p) != VK_SUCCESS, "pixel interlock and 4 samples taken");
}

static void once(uint32_t samples, bool early, bool behind)
{
   VkPipeline p, plain, first;
   const struct targets t = targets_of(samples);
   OK(early ? pipeline(once_early_frag, sizeof(once_early_frag), samples, false, &p)
            : pipeline(once_frag, sizeof(once_frag), samples, false, &p));
   OK(pipeline(plain_frag, sizeof(plain_frag), samples, false, &plain));
   OK(pipeline(plain_frag, sizeof(plain_frag), samples, true, &first));
   unsigned ran = 0, partly = 0, wrong = 0, times[10] = {0}; /* by how often a covered pixel was written */
   for (uint32_t round = 0; round < 6; round++) {
      random_triangles(); /* 0 hides parts of 1 */
      begin();
      clear();
      draw(&t, first, 0, behind ? 1 : 0, false);
      draw(&t, plain, 1, 1, true);
      copy_image(t.resolved, 65536);
      draw(&t, first, 0, behind ? 1 : 0, false);
      draw(&t, p, 1, 1, true);
      copy_image(t.resolved, 131072);
      copy_image(shown, 0);
      finish();
      for (uint32_t px = 0; px < S * S; px++) {
         const uint32_t covered = out.p[16384 + px] & 0xff, got = out.p[32768 + px] & 0xff;
         ran += covered != 0;
         partly += covered && covered != 255;
         if (covered)
            times[mask.p[px] < 9 ? mask.p[px] : 9]++;
         /* a late test lets a hidden fragment write */
         const bool some = covered || (!early && mask.p[px]);
         wrong += mask.p[px] != some || out.p[px] != 3 * some || covered != got;
      }
   }
   CHECK(ran > 500 && (samples == 1 || partly > 50), "%u samples: only %u pixels, %u in part", samples, ran, partly);
   CHECK(!wrong, "%u samples, %s tests%s: %u of %u pixels not written once (0 to 9 times: %u %u %u %u %u %u %u %u %u %u)",
         samples, early ? "early" : "late", behind ? " behind another" : "", wrong, ran, times[0], times[1], times[2],
         times[3], times[4], times[5], times[6], times[7], times[8], times[9]);
}

static void test_once(void)
{
   for (uint32_t samples = 1; samples <= 8; samples *= 2)
      for (int k = 0; k < 4; k++)
         if (properties.limits.framebufferColorSampleCounts & samples)
            once(samples, k & 1, k & 2);
}

/* ---- conservative rasterization ---------------------------------------- */

struct plane { double x, y, c; }; /* what is linear on the screen */

/* The triangle cut to what is drawn of it, in pixels. The reference: the same
 * geometry in double precision, and no outline but a test of each pixel. */
static int cut(const float (*v)[4], bool clip, double (*poly)[4])
{
   int n = 3;
   for (int i = 0; i < 3; i++)
      for (int k = 0; k < 4; k++)
         poly[i][k] = v[i][k];
   for (int k = 0; k < (clip ? 3 : 1); k++) {
      double next[16][4];
      int m = 0;
      for (int i = 0; i < n; i++) {
         const double *a = poly[i], *b = poly[(i + 1) % n];
         const double da = k == 0 ? a[3] - 1e-6 : k == 1 ? a[2] : a[3] - a[2];
         const double db = k == 0 ? b[3] - 1e-6 : k == 1 ? b[2] : b[3] - b[2];
         if (da >= 0)
            memcpy(next[m++], a, 32);
         if ((da >= 0) != (db >= 0)) {
            for (int j = 0; j < 4; j++)
               next[m][j] = a[j] + (b[j] - a[j]) * da / (da - db);
            m++;
         }
      }
      n = m;
      memcpy(poly, next, sizeof(double) * 4 * n);
   }
   for (int i = 0; i < n; i++) {
      poly[i][0] = (poly[i][0] / poly[i][3] + 1) * S / 2;
      poly[i][1] = (poly[i][1] / poly[i][3] + 1) * S / 2;
   }
   return n;
}

/* How far apart a polygon and the square round (x, y) with this half side are
 * along the axis that parts them most: < 0 where they overlap. */
static double apart(double (*p)[4], int n, double x, double y, double half)
{
   double most = -1e30;
   for (int e = 0; e < n + 2; e++) {
      double ax = e == n, ay = e == n + 1;
      if (e < n) {
         const double *a = p[e], *b = p[(e + 1) % n];
         ax = b[1] - a[1], ay = a[0] - b[0];
         const double l = hypot(ax, ay);
         if (l < 1e-9)
            continue;
         ax /= l, ay /= l;
      }
      double lo = 1e30, hi = -1e30;
      for (int i = 0; i < n; i++) {
         const double d = p[i][0] * ax + p[i][1] * ay;
         lo = fmin(lo, d), hi = fmax(hi, d);
      }
      const double c = x * ax + y * ay, r = half * (fabs(ax) + fabs(ay));
      most = fmax(most, fmax(lo - (c + r), c - r - hi));
   }
   return most;
}

/* Triangles of many kinds: small, thin, along the axes, through the eye's plane,
 * the depth range's ends and far beyond the target. */
static void odd_triangle(float (*v)[4], unsigned kind)
{
   for (int i = 0; i < 3; i++) {
      const float size = kind == 0 ? 0.08f : kind == 5 ? 60 : 1, w = kind == 3 || kind == 4 ? 0.2f + (rnd() % 1000) / 200.f : 1;
      v[i][0] = ((rnd() % 20001) / 10000.f - 1) * size, v[i][1] = ((rnd() % 20001) / 10000.f - 1) * size;
      v[i][2] = kind == 4 || kind == 6 ? (rnd() % 3000) / 1000.f - 1 : 0.1f + (rnd() % 800) / 1000.f, v[i][3] = 1;
      if (kind == 0 && i)
         v[i][0] += v[0][0] * 10, v[i][1] += v[0][1] * 10;
      for (int k = 0; k < 4; k++)
         v[i][k] *= w;
   }
   if (kind == 0)
      v[0][0] *= 10, v[0][1] *= 10;
   if (kind == 1) /* thin */
      for (int k = 0; k < 2; k++)
         v[2][k] = (v[0][k] + v[1][k]) / 2 + (rnd() % 100) / 4000.f;
   if (kind == 2) { /* corners on pixels' corners and centres */
      for (int i = 0; i < 3; i++)
         for (int k = 0; k < 2; k++)
            v[i][k] = roundf(v[i][k] * S) / S;
      v[1][1] = v[0][1];
   }
   if (kind == 7) { /* a corner behind the eye */
      const int i = rnd() % 3;
      v[i][3] = -0.2f - (rnd() % 100) / 100.f, v[i][2] = -0.1f;
   }
}

static void touch(unsigned how, uint32_t samples)
{
   const bool clip = !(how & 2);
   VkPipeline p;
   const struct targets t = targets_of(samples);
   conservative = how;
   const VkResult r = pipeline(touch_frag, sizeof(touch_frag), samples, true, &p);
   conservative = 0;
   OK(r);
   OK(pipeline(plain_frag, sizeof(plain_frag), samples, false, &before));
   unsigned touched = 0, missed = 0, more = 0, too_far = 0, twice = 0, wrong = 0, horizon = 0, face = 0, part = 0, by_kind[8] = {0};
   double nearest = 0;
   for (uint32_t round = 0; round < 60; round++) {
      float (*v)[4] = (void *)tris.p;
      for (uint32_t i = 0; i < 8; i++)
         odd_triangle(v + 3 * i, i);
      begin();
      clear();
      draw(&t, p, 0, 8, false);
      finish();
      for (uint32_t i = 0; i < 8; i++) {
         double poly[16][4];
         const int n = cut(v + 3 * i, clip, poly);
         double area = 0;
         for (int k = 0; k < n; k++)
            area += poly[k][0] * poly[(k + 1) % n][1] - poly[k][1] * poly[(k + 1) % n][0];
         if (n >= 3 && fabs(area) < 0.02)
            continue; /* no area on the rasterizer's grid: may be left out */
         /* the triangle's planes: (x y w)^-1 */
         double m[3][3], c[3][3], det = 0;
         for (int k = 0; k < 3; k++)
            m[k][0] = v[3 * i + k][0], m[k][1] = v[3 * i + k][1], m[k][2] = v[3 * i + k][3];
         for (int k = 0; k < 3; k++) {
            const double *a = m[(k + 1) % 3], *b = m[(k + 2) % 3];
            c[k][0] = a[1] * b[2] - a[2] * b[1], c[k][1] = a[2] * b[0] - a[0] * b[2], c[k][2] = a[0] * b[1] - a[1] * b[0];
         }
         for (int k = 0; k < 3; k++)
            det += c[0][k] * m[0][k];
         /* The rasterizer's grid is of 1/256 pixel: what the steepest plane does
          * over two steps of it is no error. */
         double steep = 0;
         for (int k = 0; k < 3; k++)
            steep += (fabs(c[k][0]) + fabs(c[k][1])) / fabs(det) * 2 / S * (2 / 256.0);
         for (uint32_t px = 0; px < S * S; px++) {
            const double x = px % S + 0.5, y = px / S + 0.5;
            const double gap = n < 3 ? 1e9 : apart(poly, n, x, y, 0.5);
            const uint32_t *o = list.p + (px * 8 + i) * 6, runs = (o[0] & 0xff) + (o[0] >> 16);
            twice += runs > 1;
            if (gap < -1e-3) {
               touched++;
               missed += !runs;
               by_kind[i] += !runs;
            } else if (runs) {
               more++;
               too_far += gap > 0.5;
            }
            if (!runs || gap > 0)
               continue;
            part += gap < -1e-3 && (o[0] >> 8 & 0xff) != samples;
            face += (o[0] & 0xff ? 1 : 0) != (det < 0); /* y goes down */
            const double X = x / S * 2 - 1, Y = y / S * 2 - 1;
            double q[3], over = 0, z = 0, a = 0, b = 0, most = 0;
            for (int k = 0; k < 3; k++) {
               q[k] = (c[k][0] * X + c[k][1] * Y + c[k][2]) / det;
               over += q[k];
               z += q[k] * v[3 * i + k][2];
               most = fmax(most, fabs(q[k]));
            }
            if (over < 0.02 || most > 50)
               continue; /* at the horizon */
            a = (X * 0.5 + 1) / over, b = (Y - 2) / over;
            const float *f = (const float *)o;
            const bool on_edge = over * fmax(v[3 * i][3], fmax(v[3 * i + 1][3], v[3 * i + 2][3])) < 0.1 || samples > 1;
            /* The depth is not clamped yet when the shader has it. */
            const double e = 1e-3 * (1 + most) + steep;
            const double largest = fmax(v[3 * i][3], fmax(v[3 * i + 1][3], v[3 * i + 2][3]));
            /* A varying is a sum over the corners, of no more than these, over 1 / w; each term is off by e at most, and seen
             * by a quarter of it. */
            const double ea = e * (1.5 * largest + fabs(a)) / over / 2, eb = e * (3 * largest + fabs(b)) / over / 2;
            nearest = fmax(nearest, on_edge ? 0 : fmax(fabs(f[1] - a) / ea, fabs(f[2] - b) / eb));
            const bool bad = fabs(f[1] - a) > ea || fabs(f[2] - b) > eb || fabs(f[4] - z) > e || fabs(f[5] - over) > e ||
                     (i < 7 && fabs(f[3] - X) > 1e-3 * (1 + most / over) + steep / over * (1 + most / over));
            /* With several samples w is held still in the pixels that the line goes
             * through where the plane is behind the eye. */
            const double slope = (fabs(c[0][0] + c[1][0] + c[2][0]) + fabs(c[0][1] + c[1][1] + c[2][1])) / fabs(det) * 2 / S;
            /* With one, 1 / w is no less than 1/16 of that of the largest w. */
            const bool on_line = samples > 1 ? over < 0.55 * slope : over * largest < 1 / 16.0 + 1e-3;
            if (bad && !on_line && getenv("TOUCH_SAY"))
               printf("BAD kind %u round %u over %g slope %g most %g gap %g steep %g a %g/%g b %g/%g z %g/%g w %g x %g\n", i, round, over,
                      slope, most, gap, steep, fabs(f[1] - a), ea, fabs(f[2] - b), eb, fabs(f[4] - z), e, fabs(f[5] - over), fabs(f[3] - X));
            wrong += bad && !on_line;
            horizon += bad && on_line;
         }
      }
   }
   printf("  %s%s, %u samples: %u pixels touched, %u missed (by kind: %u %u %u %u %u %u %u %u), %u more drawn, %u of them half a pixel "
          "off and more, %u twice, %u not covered whole, %u with wrong values, %u more at the horizon, %u with the wrong side\n", clip ? "clipped" : "clamped",
          how & 4 ? ", geometry shader" : "", samples, touched, missed, by_kind[0], by_kind[1], by_kind[2], by_kind[3],
          by_kind[4], by_kind[5], by_kind[6], by_kind[7], more, too_far, twice, part, wrong, horizon, face);
   before = VK_NULL_HANDLE;
   if (getenv("TOUCH_SAY"))
      printf("NEAREST %g of what is allowed\n", nearest);
   CHECK(touched > 50000, "too little drawn");
   CHECK(!missed, "pixels missed");
   CHECK(!too_far, "pixels drawn that are not near");
   CHECK(!twice, "pixels drawn twice");
   CHECK(!part, "samples not covered");
   CHECK(!wrong, "values");
   CHECK(!face, "side");
}

static void test_touch(void)
{
   if (!can_touch) {
      puts("  no conservative rasterization");
      return;
   }
   static const uint8_t ways[][2] = {{1, 1}, {3, 1}, {5, 1}, {1, 4}, {7, 2}, {3, 8}};
   const char *only = getenv("TOUCH"); /* one of them, by its place */
   for (uint32_t i = 0; i < sizeof(ways) / sizeof(ways[0]); i++)
      if ((!only || atoi(only) == (int)i) && properties.limits.framebufferColorSampleCounts & ways[i][1])
         touch(ways[i][0], ways[i][1]);
}

/* ---- loops, coverage, states set at run time ----------------------------- */

/* 0: a sum with compare and swap, and what an atomic says as a bound; 1: up to a number; 2: a lock */
static void loops(uint32_t samples, uint32_t kind)
{
   static const struct { const uint32_t *code; size_t bytes; } frag[3] = {
      {loops_sum_frag, sizeof(loops_sum_frag)}, {loops_up_to_frag, sizeof(loops_up_to_frag)},
      {loops_lock_frag, sizeof(loops_lock_frag)}};
   const struct targets t = targets_of(samples);
   VkPipeline p;
   OK(pipeline(frag[kind].code, frag[kind].bytes, samples, true, &p));
   unsigned ran = 0, open = 0, wrong[3] = {0};
   for (uint32_t round = 0; round < 6; round++) {
      const uint32_t draws = kind == 2 ? 4 : 1, each = kind == 2 ? 1 : 1 + round * 3;
      random_triangles();
      begin();
      clear();
      for (uint32_t i = 0; i < draws; i++) {
         draw(&t, p, i, each, i != 0);
         copy_image(t.resolved, i * 65536);
      }
      finish();
      for (uint32_t px = 0; px < S * S; px++) {
         const uint32_t *o = list.p + px * L, times = o[1];
         float sum;
         memcpy(&sum, o, 4);
         ran += times != 0;
         for (uint32_t i = 0; i < draws; i++)
            open += (out.p[i * 16384 + px] & 0xffff) != 0; /* of any sample */
         wrong[0] += kind == 0 && (sum != times || o[5] != times);
         wrong[1] += kind == 1 && times && o[2] < 50;
         wrong[2] += kind == 2 && (o[4] != times || o[3]);
      }
   }
   CHECK(ran > 2000 && !open, "%u samples, kind %u: %u pixels, loops that did not end in %u", samples, kind, ran, open);
   CHECK(!wrong[0] && !wrong[1] && !wrong[2], "%u samples: sums %u, numbers %u, locks %u wrong", samples, wrong[0],
         wrong[1], wrong[2]);
}

static void test_loops(void)
{
   for (uint32_t samples = 1; samples <= 8; samples *= 2)
      for (uint32_t kind = 0; kind < 3; kind++)
         if (properties.limits.framebufferColorSampleCounts & samples)
            loops(samples, kind);
}

static void test_coverage(void)
{
   for (uint32_t samples = 2; samples <= 8; samples *= 2) {
      if (!(properties.limits.framebufferColorSampleCounts & samples))
         continue;
      const struct targets t = targets_of(samples);
      VkPipeline p, plain;
      OK(pipeline(cover_frag, sizeof(cover_frag), samples, false, &p));
      OK(pipeline(plain_frag, sizeof(plain_frag), samples, true, &plain));
      unsigned part = 0, wrong = 0;
      static uint32_t whole[S * S];
      for (uint32_t round = 0; round < 6; round++) {
         float (*v)[4] = (void *)tris.p; /* 0 in front with a slanting edge, 1 over all behind it */
         const float edge = 0.1f * round - 0.2f, six[6][4] = {{-1, -1, 0.2f, 1}, {edge, -1, 0.2f, 1}, {-1, 1, 0.2f, 1},
                                                              {-1, -1, 0.5f, 1}, {3, -1.1f, 0.5f, 1}, {-1.1f, 3, 0.5f, 1}};
         memcpy(v, six, sizeof(six));
         for (uint32_t hidden = 0; hidden < 2; hidden++) { /* 0 hides parts of 1 */
            begin();
            clear();
            draw(&t, plain, 0, hidden, false);
            draw(&t, p, 1, 1, true);
            finish();
            if (!hidden)
               memcpy(whole, mask.p, sizeof(whole));
         }
         for (uint32_t px = 0; px < S * S; px++) {
            part += !mask.p[px] != !whole[px];
            wrong += mask.p[px] && mask.p[px] != whole[px];
         }
      }
      CHECK(part > 3000 && !wrong, "%u samples: %u pixels hidden, %u with another coverage", samples, part, wrong);
   }
}

static void test_states(void)
{
   if (!can_touch || !can_set) {
      puts("  no conservative rasterization with these states");
      return;
   }
   for (uint32_t samples = 1; samples <= 4; samples *= 4) {
      const struct targets t = targets_of(samples);
      VkPipeline usual, over;
      dynamic = true;
      OK(pipeline(plain_frag, sizeof(plain_frag), samples, true, &usual));
      conservative = 1;
      OK(pipeline(plain_frag, sizeof(plain_frag), samples, true, &over));
      conservative = 0;
      dynamic = false;
      /* 0: filled, 1: filled and over, 2: lines, 3: lines and over, 4: over, with z that only one range has, 5: the other */
      unsigned drawn[6] = {0}, unlike = 0;
      for (uint32_t round = 0; round < 10; round++) {
         float (*v)[4] = (void *)tris.p;
         for (uint32_t i = 0; i < 6; i++) {
            v[i][0] = (rnd() % 2000) / 1000.f - 1, v[i][1] = (rnd() % 2000) / 1000.f - 1;
            v[i][2] = i < 3 ? 0.5f : -0.5f, v[i][3] = 1;
         }
         memset(v[6], 0, 48);
         begin();
         clear();
         const VkRenderingAttachmentInfo c = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t.color,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .resolveMode = t.resolve ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE, .resolveImageView = t.resolve,
            .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL};
         const VkRenderingAttachmentInfo d = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t.depth,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .clearValue.depthStencil.depth = 1};
         for (uint32_t k = 0; k < 6; k++) {
            barrier();
            CmdBeginRendering_(cmd, &(VkRenderingInfo){VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {S, S}},
               .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &c, .pDepthAttachment = &d});
            CmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &s0, 0, NULL);
            CmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, k == 0 || k == 2 ? usual : over);
            /* first the other of the two states, with a draw of nothing much, so that only it changes in between */
            const bool lines = k == 2 || k == 3, range = k == 5;
            CmdSetPolygonModeEXT_(cmd, k == 1 || k == 3 ? (lines ? VK_POLYGON_MODE_FILL : VK_POLYGON_MODE_LINE)
                                                        : (lines ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL));
            CmdSetDepthClipNegativeOneToOneEXT_(cmd, k < 4 ? false : !range);
            CmdDraw_(cmd, 3, 1, 6, 0); /* a triangle without area */
            CmdSetPolygonModeEXT_(cmd, lines ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL);
            CmdSetDepthClipNegativeOneToOneEXT_(cmd, range);
            CmdDraw_(cmd, 3, 1, k < 4 ? 0 : 3, 0);
            CmdEndRendering_(cmd);
            barrier();
            copy_image(t.resolved, k * S * S * 4);
         }
         finish();
         for (uint32_t px = 0; px < S * S; px++) {
            for (uint32_t k = 0; k < 6; k++)
               drawn[k] += (out.p[k * S * S + px] & 0xff) != 0;
            unlike += !(out.p[2 * S * S + px] & 0xff) != !(out.p[3 * S * S + px] & 0xff);
         }
      }
      CHECK(drawn[1] > drawn[0] + (samples > 1 ? 100 : 500), "%u samples: %u pixels filled, %u touched", samples, drawn[0], drawn[1]);
      CHECK(drawn[2] > 500 && unlike <= drawn[2] / 50, "%u samples: %u pixels of lines, %u unlike", samples, drawn[2], unlike);
      CHECK(!drawn[4] && drawn[5] > 1000, "%u samples: z from -1 on: %u pixels when not in the range, %u when in it", samples,
            drawn[4], drawn[5]);
   }
}

static void start(void)
{
   VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT il = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
   VkPhysicalDeviceDepthClipControlFeaturesEXT range = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT, &il};
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT set3 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT, &range};
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &set3};
   open_physical(&f13);
   printf("%s: interlock of samples %d, of pixels %d\n", properties.deviceName, il.fragmentShaderSampleInterlock,
          il.fragmentShaderPixelInterlock);
   if (!il.fragmentShaderPixelInterlock) {
      puts("SKIP");
      exit(77);
   }
   VkExtensionProperties e[400];
   uint32_t n = 400;
   I(EnumerateDeviceExtensionProperties);
   OK(EnumerateDeviceExtensionProperties(phys, NULL, &n, e));
   for (uint32_t i = 0; i < n; i++)
      can_touch |= !strcmp(e[i].extensionName, "VK_EXT_conservative_rasterization");
   can_set = range.depthClipControl && set3.extendedDynamicState3PolygonMode &&
             set3.extendedDynamicState3DepthClipNegativeOneToOne;
   open_device(4 + can_touch, (const char *[]){"VK_EXT_fragment_shader_interlock", "VK_EXT_depth_clip_enable",
                                              "VK_EXT_depth_clip_control", "VK_EXT_extended_dynamic_state3",
                                              "VK_EXT_conservative_rasterization"});
   out = host_buffer(1u << 20);
   tris = host_buffer(N * 48);
   mask = host_buffer(S * S * 32 * 4);
   list = host_buffer(S * S * L * 4);
   shown = target(VK_FORMAT_R32_UINT, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &shown_view);
   VkDescriptorSetLayoutBinding b[4];
   for (uint32_t i = 0; i < 4; i++)
      b[i] = (VkDescriptorSetLayoutBinding){i, i == 3 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL};
   OK(CreateDescriptorSetLayout_(dev, &(VkDescriptorSetLayoutCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = b}, NULL, &set_layout));
   OK(CreatePipelineLayout_(dev, &(VkPipelineLayoutCreateInfo){
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout}, NULL, &layout));
   OK(CreateDescriptorPool_(dev, &(VkDescriptorPoolCreateInfo){
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = (VkDescriptorPoolSize[]){
         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}}}, NULL, &sets));
   OK(AllocateDescriptorSets_(dev, &(VkDescriptorSetAllocateInfo){VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL,
                                                                  sets, 1, &set_layout}, &s0));
   const VkDescriptorBufferInfo bi[3] = {{tris.b, 0, VK_WHOLE_SIZE}, {mask.b, 0, VK_WHOLE_SIZE}, {list.b, 0, VK_WHOLE_SIZE}};
   const VkDescriptorImageInfo ii = {VK_NULL_HANDLE, shown_view, VK_IMAGE_LAYOUT_GENERAL};
   UpdateDescriptorSets_(dev, 2, (VkWriteDescriptorSet[]){
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s0, 0, 0, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, bi},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s0, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii}}, 0, NULL);
}

int main(int argc, char **argv)
{
   static const struct test tests[] = {{"order", test_order}, {"once", test_once}, {"touch", test_touch},
                                       {"loops", test_loops}, {"coverage", test_coverage}, {"states", test_states}};
   setvbuf(stdout, NULL, _IONBF, 0);
   start();
   return run_tests(argc, argv, tests, sizeof(tests) / sizeof(tests[0]));
}
