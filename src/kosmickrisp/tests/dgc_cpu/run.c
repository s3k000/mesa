/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Device generated commands without a GPU: the lists a layout makes, however
 * many tokens it has, and the kernel that copies index buffers, from
 * libkk/kk_dgc.cl. dgc_cpu, no arguments.
 */
#include "kosmickrisp/vulkan/kk_dgc_layout.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* cases.cl */
void indices(const uint32_t *stream, uint32_t *draws, void *heap, uint32_t stride_el, uint32_t dxgi,
             uint32_t restarts, uint32_t draw);
uint32_t take(void *heap, uint32_t bytes);

static unsigned bad;
#define CHECK(c, ...)                                                         \
   do {                                                                       \
      if (!(c) && bad++ < 20) {                                               \
         printf("  line %d: ", __LINE__);                                     \
         printf(__VA_ARGS__);                                                 \
         puts("");                                                            \
      }                                                                       \
   } while (0)

struct heap { uint8_t *base; uint32_t bottom, size; };

/* Lists with a guard behind them, so that a word too many shows */
static void
test_layout(uint32_t tokens, uint32_t words)
{
   struct vk_indirect_command_push_constant_layout pc[127];
   struct vk_indirect_command_vertex_layout vb[127];
   uint32_t want[64], want_vb[32], bindings = 0;
   memset(want, 0xff, sizeof(want));
   for (uint32_t i = 0; i < tokens; i++) {
      pc[i] = (struct vk_indirect_command_push_constant_layout){
         .dst_offset_B = i * 7 % (65 - words) * 4, .src_offset_B = 16 + i * 8, .size_B = words * 4};
      for (uint32_t w = 0; w < words; w++)
         want[pc[i].dst_offset_B / 4 + w] = pc[i].src_offset_B / 4 + w;
      vb[i] = (struct vk_indirect_command_vertex_layout){.binding = i * 5 % 32, .src_offset_B = 16 + i * 16};
      want_vb[vb[i].binding] = vb[i].src_offset_B / 4;
      bindings |= 1u << vb[i].binding;
   }
   const struct vk_indirect_command_layout layout = {
      .n_pc_layouts = tokens, .pc_layouts = pc, .n_vb_layouts = tokens, .vb_layouts = vb};

   struct { struct libkk_dgc_push push[LIBKK_DGC_MAX_PUSH]; uint32_t guard[256]; } l;
   memset(&l, 0xa5, sizeof(l));
   const uint32_t n = kk_dgc_push_runs(&layout, 1000, l.push);
   CHECK(n <= LIBKK_DGC_MAX_PUSH, "%u tokens: %u runs", tokens, n);
   for (uint32_t i = 0; i < 256; i++)
      CHECK(l.guard[i] == 0xa5a5a5a5, "%u tokens: wrote %u words past the list", tokens, i + 1);
   uint32_t got[64];
   memset(got, 0xff, sizeof(got));
   for (uint32_t i = 0; i < n && i < LIBKK_DGC_MAX_PUSH; i++)
      for (uint32_t w = 0; w < l.push[i].count_el; w++) {
         const uint32_t to = l.push[i].dst_el - 1000 + w;
         CHECK(to < 64 && got[to & 63] == UINT32_MAX, "%u tokens: word %u twice or outside", tokens, to);
         got[to & 63] = l.push[i].src_el + w;
      }
   CHECK(!memcmp(got, want, sizeof(got)), "%u tokens of %u words: other words", tokens, words);

   struct { uint32_t src[LIBKK_DGC_MAX_VBUFS], guard[256]; } v;
   memset(&v, 0xa5, sizeof(v));
   CHECK(kk_dgc_vertex_buffers(&layout, v.src) == bindings, "%u tokens: other bindings", tokens);
   for (uint32_t i = 0; i < 256; i++)
      CHECK(v.guard[i] == 0xa5a5a5a5, "%u tokens: wrote past the vertex buffers", tokens);
   for (uint32_t i = 0; i < 32; i++)
      CHECK(!(bindings >> i & 1) || v.src[i] == want_vb[i], "%u tokens: binding %u", tokens, i);
}

/* One draw of all kinds of indices, the largest and a restart among them */
static void
test_indices(uint32_t size_B, bool dxgi, bool restarts)
{
   enum { COUNT = 3000, FIRST = 5, RANGE = 2900 };
   static uint8_t memory[65536], source[RANGE * 4];
   const uint32_t most = size_B == 4 ? UINT32_MAX : (1u << size_B * 8) - 1;
   for (uint32_t i = 0; i < RANGE; i++) {
      const uint32_t v = i % 7 == 3 ? most : i * 2654435761u >> 9 & most;
      memcpy(source + i * size_B, &v, size_B);
   }
   struct heap h = {memory, 20, sizeof(memory)};
   const uint64_t at = (uintptr_t)source;
   const uint32_t type = dxgi ? (size_B == 4 ? 42 : 57) : size_B == 4 ? 1 : size_B == 2 ? 0 : 1000265000;
   const uint32_t stream[4] = {(uint32_t)at, (uint32_t)(at >> 32), RANGE * size_B, type};
   uint32_t draw[5] = {COUNT, 1, FIRST, 0, 0};
   indices(stream, draw, &h, 4, dxgi, restarts, 0);
   CHECK(draw[0] == COUNT && draw[2] == 8, "draw %u at %u", draw[0], draw[2]);
   const uint32_t *out = (const uint32_t *)(memory + draw[2] * 4);
   unsigned wrong = 0;
   for (uint32_t i = 0; i < COUNT; i++) {
      uint32_t v = 0;
      if (i + FIRST < RANGE)
         memcpy(&v, source + (i + FIRST) * size_B, size_B);
      if (restarts && i + FIRST < RANGE && v == most)
         v = UINT32_MAX;
      wrong += out[i] != v;
   }
   CHECK(!wrong, "indices of %u bytes, restarts %d: %u of %u wrong", size_B, restarts, wrong, COUNT);
}

/* Many at once, most of them too large: what is given out never overlaps or
 * leaves the heap, the counter stays in it, and the small ones all fit. */
enum { THREADS = 16, ROUNDS = 40000, SMALL = 416 };
static struct heap shared;
static uint32_t given[THREADS][ROUNDS], strays;
static void *
taker(void *arg)
{
   const uint32_t t = (uint32_t)(uintptr_t)arg;
   for (uint32_t i = 0; i < ROUNDS; i++) {
      const bool small = (i + t) % 16 == 0;
      given[t][i] = take(&shared, small ? SMALL : shared.size - 4);
      if (!small && given[t][i] != LIBKK_DGC_NONE)
         __atomic_fetch_add(&strays, 1, __ATOMIC_RELAXED);
      if (__atomic_load_n(&shared.bottom, __ATOMIC_RELAXED) > shared.size)
         __atomic_fetch_add(&strays, 1, __ATOMIC_RELAXED);
   }
   return NULL;
}

static void
test_heap(void)
{
   shared = (struct heap){NULL, 0, (64u << 20) - 16};
   CHECK(take(&shared, SMALL) == 0, "the first is not at 0");
   pthread_t th[THREADS];
   for (uintptr_t t = 0; t < THREADS; t++)
      pthread_create(&th[t], NULL, taker, (void *)t);
   for (uint32_t t = 0; t < THREADS; t++)
      pthread_join(th[t], NULL);
   CHECK(!strays, "%u times too much was given out or the counter was past the end", strays);
   static uint8_t used[(64u << 20) / 16];
   memset(used, 1, SMALL / 16);
   uint32_t twice = 0, none = 0;
   for (uint32_t t = 0; t < THREADS; t++)
      for (uint32_t i = 0; i < ROUNDS; i++) {
         if ((i + t) % 16)
            continue;
         const uint32_t at = given[t][i];
         none += at == LIBKK_DGC_NONE;
         for (uint32_t b = at / 16; at != LIBKK_DGC_NONE && b < at / 16 + SMALL / 16; b++)
            twice += b >= sizeof(used) || used[b]++;
      }
   CHECK(!twice, "%u pieces of 16 bytes were given out twice", twice);
   CHECK(!none, "%u small ones were turned away with room left", none);

   /* The end of the heap: exactly full, then nothing */
   struct heap h = {NULL, 0, 1008};
   CHECK(take(&h, 1000) == 0 && take(&h, 4) == LIBKK_DGC_NONE && h.bottom == 1000, "end: bottom %u", h.bottom);
   h.bottom = 1;
   CHECK(take(&h, 992) == 16 && h.bottom == 1008 && take(&h, 4) == LIBKK_DGC_NONE, "full: bottom %u", h.bottom);
   h.bottom = UINT32_MAX - 3;
   CHECK(take(&h, 4) == LIBKK_DGC_NONE && h.bottom == UINT32_MAX - 3, "past 2^32");

   /* A draw that does not fit is dropped and leaves the heap as it was */
   static const uint32_t stream[4];
   for (uint32_t count = 253; count; count = count == 253 ? UINT32_MAX : 0) {
      uint32_t draw[5] = {count, 1, 0, 0, 0};
      h = (struct heap){NULL, 0, 1008};
      indices(stream, draw, &h, 4, 0, 0, 0);
      CHECK(draw[0] == 0 && h.bottom == 0, "a draw of %u indices: %u left, bottom %u", count, draw[0], h.bottom);
   }
}

int
main(void)
{
   for (int tokens = 127; tokens >= 0; tokens--)
      for (uint32_t words = 1; words <= 8; words++)
         test_layout((uint32_t)tokens, words);
   printf("layouts %s\n", bad ? "FAIL" : "ok");
   const unsigned before = bad;
   for (uint32_t restarts = 0; restarts < 2; restarts++) {
      for (uint32_t size_B = 1; size_B <= 4; size_B *= 2)
         test_indices(size_B, false, restarts);
      test_indices(2, true, restarts);
      test_indices(4, true, restarts);
   }
   printf("indices %s\n", bad != before ? "FAIL" : "ok");
   const unsigned then = bad;
   test_heap();
   printf("heap %s\n%s\n", bad != then ? "FAIL" : "ok", bad ? "FAIL" : "PASS");
   return bad != 0;
}
