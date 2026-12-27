// Copyright 2026 Guesthouse contributors
// SPDX-License-Identifier: MIT
//
// The step before a launch of a pipeline that is split (choose_kernel), as the driver made it, against a model: whatever the record, the tries, the
// size and the condition are, exactly one kernel has the whole launch, the one of the record's shader or else the one of all shaders.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { TRIES = 8, SEEN = 256, MAGIC = 0x4b4b5254 };
struct args { uint64_t dims, out, cond; uint32_t max_groups, local, cond_on, cond_inv; uint64_t tables, params; uint32_t per_slot, pad; uint64_t record, seen; uint32_t tries[TRIES]; uint64_t found; };
struct seen { uint32_t is_new, pad[15], ids[SEEN]; };
extern void main_entrypoint(void *);
void tick(void) {}
void dirt(void *p, uint64_t n) { memset(p, 0xa5, n); }
uint32_t c_air_min_u_i32(uint32_t a, uint32_t b) { return a < b ? a : b; }
uint32_t c_air_max_u_i32(uint32_t a, uint32_t b) { return a > b ? a : b; }
uint64_t c_air_min_u_i64(uint64_t a, uint64_t b) { return a < b ? a : b; }
static uint32_t s = 1; static uint32_t rnd(uint32_t n) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s % n; }
int main(void) {
   uint32_t bad = 0, small = 0, whole = 0, empty = 0;
   for (int n = 0; n < 300000; n++) {
      static _Alignas(64) uint32_t record[8], dims[3], cond, params[48]; static _Alignas(16) uint64_t tables[13]; uint32_t out[3 * (TRIES + 3)]; static struct seen seen;
      static const uint32_t sizes[] = {0, 1, 2, 31, 32, 33, 1920, 1080, 65536, 0x7fffffff, 0xffffffff}; for (int i = 0; i < 3; i++) dims[i] = sizes[rnd(rnd(4) ? 8 : 11)];
      const uint32_t ids[] = {0, 1, 2, 0x100, 0x200, 0x80000001, 0xffffffee, 77, 78, 79}; record[0] = rnd(9) ? MAGIC : rnd(2) ? 0 : 0x4b4b5255; record[1] = ids[rnd(10)]; for (int i = 2; i < 8; i++) record[i] = rnd(100);
      struct args a = {.dims = (uintptr_t)dims, .out = (uintptr_t)(out + 3), .cond = (uintptr_t)&cond, .max_groups = 1 + rnd(2048), .local = 32, .cond_on = !rnd(4), .cond_inv = rnd(2)}; cond = rnd(2) * (1 + rnd(9));
      for (int i = 0, k = rnd(TRIES + 1); i < k; i++) a.tries[i] = rnd(7) ? ids[1 + rnd(9)] : 0; // twice the same one, and gaps, too
      const int by_table = !rnd(3), none = !rnd(12), learn = rnd(5) != 0; const uint64_t at = none ? 0 : (uintptr_t)record;
      if (by_table) { memset(tables, 0, sizeof tables); tables[0] = at; tables[1] = 32; a.tables = (uintptr_t)tables; a.params = (uintptr_t)params; a.record = rnd(2) ? 0 : 0xdead0000; } else a.record = at;
      static uint32_t answer[3]; const int ask = rnd(2); answer[0] = answer[1] = answer[2] = 0; a.found = ask ? (uintptr_t)&answer[1] : 0;
      a.seen = learn ? (uintptr_t)&seen : 0; seen.is_new = 0; const uint32_t id = !none && record[0] == MAGIC ? record[1] : 0, old = seen.ids[id % SEEN]; memset(out, 0xee, sizeof out);
      main_entrypoint(&a);
      const uint64_t limit = (uint64_t)a.max_groups * 32; unsigned __int128 all = (unsigned __int128)dims[0] * dims[1] * dims[2]; const uint32_t threads = all < limit ? all : limit, go = !a.cond_on || (cond != 0) != a.cond_inv, groups = go ? (threads + 31) / 32 : 0;
      int want = 0; for (int i = TRIES; i-- > 0;) if (id && a.tries[i] == id) want = 1 + i;
      int ok = 1; for (int i = 0; i <= TRIES; i++) { const uint32_t *c = out + 3 + 3 * i, g = i == want ? groups : 0; ok &= c[0] == g && c[1] == (g != 0) && c[2] == (g != 0); }
      ok &= out[2] == 0xeeeeeeee && out[3 * (TRIES + 2)] == 0xeeeeeeee; // nothing beside them
      ok &= seen.is_new == (learn && id && old != id) && (!learn || !id || seen.ids[id % SEEN] == id);
      ok &= !answer[0] && !answer[2] && answer[1] == (!ask ? 0 : id ? id : 0xffffffff);
      if (!ok && bad++ < 4) printf("case %d: id %x want %d groups %u, got %u %u %u, new %u\n", n, id, want, groups, out[3], out[6], out[9], seen.is_new);
      if (!groups) empty++; else if (want) small++; else whole++; }
   printf("%u to a small kernel, %u to the one of all, %u empty\n%s\n", small, whole, empty, bad ? "BAD" : "OK"); return bad != 0; }
