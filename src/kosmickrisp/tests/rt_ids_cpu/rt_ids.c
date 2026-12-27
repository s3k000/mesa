/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * take_shader_ids of kk_rt_pipeline.c on the CPU: the IDs with a meaning stay
 * free, none is given twice, an insertion that fails leaves nothing behind, and
 * it ends when nothing is free.
 */
#include "util/hash_table.h"

static long inserts_left = -1; /* then there is no memory */
static bool all_taken;
static void
test_insert(struct hash_table_u64 *ht, uint64_t key, void *data)
{
   if (inserts_left == 0)
      return;
   if (inserts_left > 0)
      inserts_left--;
   _mesa_hash_table_u64_insert(ht, key, data);
}
static void *
test_search(struct hash_table_u64 *ht, uint64_t key)
{
   return all_taken ? ht : _mesa_hash_table_u64_search(ht, key);
}
#define _mesa_hash_table_u64_insert test_insert
#define _mesa_hash_table_u64_search test_search
#include "../../vulkan/kk_rt_pipeline.c"
#undef _mesa_hash_table_u64_insert
#undef _mesa_hash_table_u64_search

#include <stdio.h>

enum kk_debug kk_mesa_debug_flags;

static int bad, checks;
#define CHECK(c) do { checks++; if (!(c)) { bad++; printf("line %d: %s\n", __LINE__, #c); } } while (0)

static uint32_t
entries(const struct kk_device *dev)
{
   return dev->rt.shader_ids ? _mesa_hash_table_num_entries(&dev->rt.shader_ids->table) : 0;
}

int
main(void)
{
   struct kk_device *dev = calloc(1, sizeof(*dev));
   simple_mtx_init(&dev->rt.lock, mtx_plain);
   simple_mtx_lock(&dev->rt.lock);

   /* The ends of the range, whatever the key says */
   const uint32_t starts[] = {0, 1, 2, 0x7fffffff, 0x80000000, 0xffffffef, 0xfffffff0, 0xfffffffe, UINT32_MAX};
   uint32_t given = 0;
   for (unsigned c = 1; c < 40; c += 13) {
      for (unsigned i = 0; i < ARRAY_SIZE(starts); i++) {
         const uint32_t first = take_shader_ids(dev, starts[i], c);
         CHECK(first >= KK_RT_SHADER_ID_FIRST && first < KK_RT_SHADER_ID_END && KK_RT_SHADER_ID_END - first >= c);
         given += c;
         CHECK(entries(dev) == given); /* each was new */
      }
   }
   /* The last places there are, and the start behind them */
   for (unsigned c = 3; c < 40; c += 11) {
      const uint32_t places = KK_RT_SHADER_ID_END - KK_RT_SHADER_ID_FIRST - c + 1u;
      _mesa_hash_table_u64_destroy(dev->rt.shader_ids);
      dev->rt.shader_ids = NULL;
      CHECK(take_shader_ids(dev, places - 1u, c) == KK_RT_SHADER_ID_END - c);
      CHECK(take_shader_ids(dev, places, c) == KK_RT_SHADER_ID_FIRST);
      given = 2 * c;
   }
   CHECK(take_shader_ids(dev, 5, 0) == 0 && take_shader_ids(dev, 5, UINT32_MAX) == 0);

   /* As many as no program has, half of them wanting what another has */
   for (uint32_t n = 0; n < 60000; n++) {
      const uint32_t want = (n / 2) * 0x9e3779b1u, c = 1 + n % 7;
      CHECK(take_shader_ids(dev, want, c));
      given += c;
   }
   CHECK(entries(dev) == given);

   /* No memory in the middle of a range: 0, and nothing of it stays */
   inserts_left = 3;
   CHECK(take_shader_ids(dev, 0x12345678, 8) == 0 && entries(dev) == given);
   inserts_left = -1;
   CHECK(take_shader_ids(dev, 0x12345678, 8) != 0 && entries(dev) == given + 8);

   /* Nothing free: it ends */
   all_taken = true;
   CHECK(take_shader_ids(dev, 77, 1) == 0);
   all_taken = false;

   /* The same keys give the same IDs in another order, but for collisions */
   uint32_t a[2000], moved = 0;
   for (int round = 0; round < 2; round++) {
      _mesa_hash_table_u64_destroy(dev->rt.shader_ids);
      dev->rt.shader_ids = NULL;
      for (int k = 0; k < 2000; k++) {
         const int n = round ? 1999 - k : k;
         uint32_t key[8];
         _mesa_blake3_compute(&n, sizeof(n), (uint8_t *)key);
         const uint32_t id = take_shader_ids(dev, key[1], 1 + n % 5);
         if (round)
            moved += id != a[n];
         a[n] = id;
      }
   }
   CHECK(moved == 0);
   simple_mtx_unlock(&dev->rt.lock);
   printf("%s, %d checks\n", bad ? "FAIL" : "PASS", checks);
   return bad != 0;
}
