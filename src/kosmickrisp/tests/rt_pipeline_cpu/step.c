// Copyright 2026 Guesthouse contributors
// SPDX-License-Identifier: MIT
//
// The step before a launch of a pipeline that is split (choose_kernel), as the driver made it, against a model: whatever the record, the tries, the
// size and the condition are, exactly one kernel has the whole launch, the one of the record's shader or else the one of all shaders. When the driver
// put the kernel of one shader in the place of that and the record names another, the launch has its kernel among the tries or none, and that is told.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
enum { TRIES = 16, SEEN = 256, MAGIC = 0x4b4b5254 };
struct args { uint64_t dims, out, cond; uint32_t max_groups, local, cond_on, cond_inv; uint64_t tables, params; uint32_t per_slot, pad; uint64_t record, seen; uint32_t tries[TRIES], try_groups[TRIES]; uint64_t found, wrong; uint32_t expected, pad2; };
extern void main_entrypoint(void *);
void tick(void) {}
void dirt(void *p, uint64_t n) { memset(p, 0xa5, n); }
uint32_t c_air_min_u_i32(uint32_t a, uint32_t b) { return a < b ? a : b; }
uint32_t c_air_max_u_i32(uint32_t a, uint32_t b) { return a > b ? a : b; }
uint64_t c_air_min_u_i64(uint64_t a, uint64_t b) { return a < b ? a : b; }
static uint32_t s = 1; static uint32_t rnd(uint32_t n) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s % n; }
int main(void) {
   uint8_t *no = mmap(0, 1 << 16, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0); // must not be read
   uint32_t kinds[4] = {0};
   uint32_t nobodys = 0, bad = 0, skipped = 0, inlined = 0, small = 0, whole = 0, empty = 0, others = 0, lefts = 0, rights = 0;
   for (int n = 0; n < 300000; n++) {
      static _Alignas(64) uint32_t record[8], dims[3], cond, params[48]; static _Alignas(16) uint32_t space[27]; uint32_t out[3 * (TRIES + 3)]; static uint32_t seen[SEEN + 2], old[SEEN + 2]; // a word before and behind that must stay
      static const uint32_t sizes[] = {0, 1, 2, 31, 32, 33, 1920, 1080, 65536, 5, 9, (1u << 28) + 4, 1u << 30, 0x7fffffff, 0xffffffff}; for (int i = 0; i < 3; i++) dims[i] = sizes[rnd(rnd(4) ? 11 : 15)];
      const uint32_t ids[] = {0, 1, 2, 0x100, 0x200, 0x80000001, 0xffffffef, 77, 78, 79, 0xfffffff0, 0xffffffff /* these two are nobody's */}; record[0] = rnd(9) ? MAGIC : rnd(2) ? 0 : 0x4b4b5255; record[1] = ids[rnd(12)]; for (int i = 2; i < 8; i++) record[i] = rnd(100);
      struct args a = {.dims = (uintptr_t)dims, .out = (uintptr_t)(out + 3), .cond = (uintptr_t)&cond, .max_groups = 1 + rnd(2048), .local = rnd(4) ? 64 : 32, .cond_on = !rnd(4), .cond_inv = rnd(2)}; cond = rnd(2) * (1 + rnd(9));
      for (int i = 0, k = rnd(TRIES + 1); i < k; i++) a.tries[i] = rnd(7) ? ids[1 + rnd(11)] : 0; // twice the same one, and gaps, too
      for (int i = 0; i < TRIES; i++) a.try_groups[i] = rnd(3) ? 1 + rnd(2048) : 0;
      const int by_table = !rnd(3), none = !rnd(12), learn = rnd(5) != 0; const uint32_t len = rnd(5) ? 32 + 32 * rnd(2) : rnd(32); a.cond_on = a.cond_on; const uint32_t go = !a.cond_on || (cond != 0) != a.cond_inv, runs = go && dims[0] && dims[1] && dims[2];
      const int hidden = !runs || len < 32; const uint64_t at = none ? 0 : hidden && rnd(2) ? (uintptr_t)no : (uintptr_t)record; kinds[hidden && at == (uintptr_t)no ? !go ? 1 : !runs ? 2 : 3 : 0]++;
      if (by_table) { uint32_t *t = space + rnd(2); uint64_t l = len; memset(space, 0, sizeof space); memcpy(t, &at, 8); memcpy(t + 2, &l, 8); a.tables = (uintptr_t)t; a.params = (uintptr_t)params; a.record = rnd(2) ? 0 : (uintptr_t)no; } // at any multiple of 4
      else a.record = len < 32 ? 0 : at; // as kk_rt_trace_indirect does it
      static uint32_t answer[3]; const int ask = rnd(2); answer[0] = answer[1] = answer[2] = 0; a.found = ask ? (uintptr_t)&answer[1] : 0;
      a.seen = learn ? (uintptr_t)(seen + 1) : 0; const uint32_t id = !none && !hidden && record[0] == MAGIC && record[1] < 0xfffffff0 ? record[1] : 0; memcpy(old, seen, sizeof seen); if (learn && id) old[1 + id % SEEN] = id; memset(out, 0xee, sizeof out);
      static uint32_t wrong[4]; const int tell = rnd(6) != 0; for (int i = 0; i < 4; i++) wrong[i] = 0x55; a.expected = rnd(2) ? 0 : rnd(3) ? ids[1 + rnd(9)] : record[1]; a.wrong = tell ? (uintptr_t)&wrong[1] : 0;
      main_entrypoint(&a);
      unsigned __int128 all = (unsigned __int128)dims[0] * dims[1] * dims[2];
      int want = 0; for (int i = TRIES; i-- > 0;) if (id && a.tries[i] == id) want = 1 + i;
      const uint32_t most = want ? a.try_groups[want - 1] : a.max_groups, tw = dims[1] < 4 ? 32 : 8, th = dims[1] < 4 ? 1 : 4;
      unsigned __int128 per_layer = (unsigned __int128)((uint32_t)(dims[0] + tw - 1) / tw) * ((uint32_t)(dims[1] + th - 1) / th), rays = (all + a.local - 1) / a.local, tiles = per_layer * dims[2]; const uint64_t cap = 1ull << 26;
      if (!most && (dims[0] > 1u << 30 || dims[1] > 1u << 28 || dims[2] > 1u << 30 || all > 1u << 30)) { // more than a launch may have, or a row beyond 2^28, where build_launch_grid leaves some out: any number, but one command
         int one = 1; for (int i = 0; i <= TRIES; i++) { const uint32_t *c = out + 3 + 3 * i; one &= c[1] == (c[0] != 0) && c[2] == (c[0] != 0) && (i == want || !c[0]); } skipped++; if (!one && bad++ < 4) printf("case %d: %u %u %u, a command of its own kind\n", n, dims[0], dims[1], dims[2]); continue; }
      const uint32_t groups = !runs || !id ? 0 : most ? (rays < most ? rays : most) : (tiles > cap ? rays : (tiles * 32 + a.local - 1) / a.local); if (want && !most) inlined++;
      const int other = id && a.expected && a.expected != id, left = other && !want; if (left) want = -1; others += other; lefts += left && groups; rights += id && a.expected == id && !want && groups;
      int ok = 1; for (int i = 0; i <= TRIES; i++) { const uint32_t *c = out + 3 + 3 * i, g = i == want ? groups : 0; ok &= c[0] == g && c[1] == (g != 0) && c[2] == (g != 0); }
      ok &= out[2] == 0xeeeeeeee && out[3 * (TRIES + 2)] == 0xeeeeeeee; // nothing beside them
      ok &= !memcmp(old, seen, sizeof seen);
      ok &= !answer[0] && !answer[2] && answer[1] == (!ask ? 0 : id ? id : 0xffffffff);
      ok &= wrong[0] == 0x55 && wrong[3] == 0x55 && wrong[1] == (tell && other ? id : 0x55) && wrong[2] == (tell && left ? id : 0x55);
      if (!ok && bad++ < 4) printf("case %d: id %x want %d groups %u, got %u %u %u\n", n, id, want, groups, out[3], out[6], out[9]);
      if (record[0] == MAGIC && record[1] >= 0xfffffff0 && !hidden && !none) nobodys++;
      if (!groups || left) empty++; else if (want) small++; else whole++; }
   printf("%u to a small kernel, %u of them inlined, %u to the one of all, %u empty, %u larger than allowed, %u with a record that must not be read, %u with an ID of nobody; the driver expected another shader for %u, of which %u had no kernel, and the right one for %u\n%s\n", small, inlined, whole, empty, skipped, kinds[1] + kinds[2] + kinds[3], nobodys, others, lefts, rights, bad ? "BAD" : "OK");
   if (small < 9999 || inlined < 9999 || whole < 9999 || empty < 9999 || nobodys < 9999 || others < 9999 || lefts < 9999 || rights < 999 || !kinds[1] || !kinds[2] || !kinds[3]) { puts("BAD: a kind of launch is missing"); return 1; } // the test itself
   return bad != 0; }
