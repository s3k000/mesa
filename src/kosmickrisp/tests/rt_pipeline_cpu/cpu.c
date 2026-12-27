// Copyright 2026 Guesthouse contributors
// SPDX-License-Identifier: MIT
//
// runs one launch of a kernel from tocpu.py on the CPU, thread after thread, with a small made-up scene for the ray query.
// cpu HANDLES W H SCENE [LIMIT]    prints every output word, whether the kernel reported its bound, and OK or ENDLESS
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint32_t u3[4]; typedef float f3[4];
typedef uint32_t v3 __attribute__((ext_vector_type(3)));
extern void main_entrypoint(v3, v3, void *);
#ifndef PARTS
#define PARTS 0
#endif
#if PARTS // the head is main_entrypoint, and these are the PARTS kernels of closest-hit shaders
#define KERNEL(n) extern void hits_##n(v3, v3, void *);
KERNEL(0) KERNEL(1) KERNEL(2) KERNEL(3)
static void (*const hits[4])(v3, v3, void *) = {hits_0, hits_1, hits_2, hits_3};
#endif
struct region { uint64_t addr, stride, size, pad; };
struct params { struct region rgen, miss, hit, call; uint64_t stack; uint32_t stride, workers, w, h, d, depth; uint64_t ind; uint32_t steps, again; uint64_t report, found, saved, rounds; };
static _Alignas(64) uint8_t root[4096], set0[256], stack[64 * 65536], tables[4][64 * 64], saved[320 * 64];
static uint32_t rounds[17][3]; static uint32_t out[4096], img[64][64][4];
static long ticks, limit = 20000000, total, turns; static int bad; static jmp_buf end;
void tick(void) { total++; if (++ticks > limit) longjmp(end, 1); }
// Memory that nobody has written yet is not zero on a GPU: DIRT=N, other bytes for other N
static uint32_t noise = 0x9e3779b9;
void dirt(void *p, uint64_t n) { for (uint64_t i = 0; i < n; i++) { noise = noise * 1664525u + 1013904223u; ((uint8_t *)p)[i] = noise >> 24; } }
// ---- the scene: walls across the columns x0..x1 at a height z, seen from below
struct prim { float x0, x1, z; int box, opaque, geom, inst, prim; };
static struct prim scene[8192]; static int nprims;
static struct { int live, i, cand, comm, stop, force; float t, ct, tmin, tmax; f3 o, d; struct prim *c, *k; int kind; } q;
#define C(n) c_air_##n##_intersection_query_instancing_triangle_data
void *C(allocate)(void) { if (q.live++) abort(); return &q; }
void C(deallocate)(void *p) { if (p != &q || --q.live) abort(); }
void C(reset)(void *p, float *o, float *d, float tmin, float tmax, void *as, uint32_t mask, uint32_t a, uint32_t skip, uint32_t cull, uint32_t cull2, uint32_t force, ...) {
   (void)a; (void)skip; (void)cull; (void)cull2; if (p != &q || !q.live || (uintptr_t)as != 0xacce1 || !mask) { puts("BAD reset"); exit(3); }
   memcpy(q.o, o, 12); memcpy(q.d, d, 12); q.tmin = tmin; q.tmax = q.ct = tmax; q.i = 0; q.cand = q.comm = q.stop = 0; q.force = force; }
uint32_t C(next)(void *p) { (void)p; tick();
   while (!q.stop && q.i < nprims) { struct prim *r = &scene[q.i++]; float t = (r->z - q.o[2]) / q.d[2];
      if (q.o[0] < r->x0 || q.o[0] >= r->x1 || !(t > q.tmin && t < q.ct)) continue;
      q.c = r; q.t = t; int opaque = q.force == 1 ? 1 : q.force == 2 ? 0 : r->opaque;
      if (!r->box && opaque) { q.k = r; q.ct = t; q.comm = 1; continue; }
      q.cand = r->box ? 2 : 1; return 1; }
   q.cand = 0; return 0; }
uint32_t C(get_candidate_intersection_type)(void *p) { (void)p; return q.cand; }
uint32_t C(get_committed_intersection_type)(void *p) { (void)p; return q.comm; }
void C(commit_triangle_intersection)(void *p) { (void)p; if (q.cand != 1) abort(); q.k = q.c; q.ct = q.t; q.comm = 1; }
void C(commit_bounding_box_intersection)(void *p, float t) { (void)p; if (q.cand != 2) abort(); q.k = q.c; q.ct = t; q.comm = 2; }
void C(abort)(void *p) { (void)p; q.stop = 1; }
#define I(n, x) uint32_t C(n)(void *p) { (void)p; return x; }
I(get_candidate_geometry_id, q.c->geom) I(get_committed_geometry_id, q.k->geom) I(get_candidate_instance_id, q.c->inst) I(get_committed_instance_id, q.k->inst)
I(get_candidate_user_instance_id, q.c->inst + 100) I(get_committed_user_instance_id, q.k->inst + 100) I(get_candidate_primitive_id, q.c->prim) I(get_committed_primitive_id, q.k->prim)
I(is_candidate_triangle_front_facing, 1) I(is_committed_triangle_front_facing, 1) I(is_candidate_non_opaque_bounding_box, !q.c->opaque)
float C(get_candidate_triangle_distance)(void *p) { (void)p; return q.t; }
float C(get_committed_distance)(void *p) { (void)p; return q.ct; }
void C(get_candidate_triangle_barycentric_coord)(float *r, void *p) { (void)p; r[0] = .25f; r[1] = .5f; }
void C(get_committed_triangle_barycentric_coord)(float *r, void *p) { (void)p; r[0] = .25f; r[1] = .5f; }
static void unit(float *r) { memset(r, 0, 64); r[0] = r[5] = r[10] = 1; }
void C(get_committed_object_to_world_transform)(float *r, void *p) { (void)p; unit(r); }
void C(get_candidate_object_to_world_transform)(float *r, void *p) { (void)p; unit(r); }
// ---- the rest of Metal
float c_air_convert_f_f32_u_i32(uint32_t v) { return v; }
uint32_t c_air_convert_u_i32_f_f32(float v) { return v < 0 || isnan(v) ? 0 : (uint32_t)v; }
float c_air_convert_f_f32_s_i32(uint32_t v) { return (int32_t)v; }
uint32_t c_air_abs_s_i32(uint32_t v) { return (int32_t)v < 0 ? 0u - v : v; }
float c_air_fast_fmin_f32(float a, float b) { return a < b ? a : b; }
float c_air_fast_fmax_f32(float a, float b) { return a > b ? a : b; }
uint32_t c_air_max_u_i32(uint32_t a, uint32_t b) { return a > b ? a : b; }
uint32_t c_air_min_u_i32(uint32_t a, uint32_t b) { return a < b ? a : b; }
uint64_t c_air_min_u_i64(uint64_t a, uint64_t b) { return a < b ? a : b; }
void c_air_write_texture_2d_v4f32(void *t, uint32_t *at, float *v, uint32_t l, uint32_t a) { (void)l; (void)a; if (t != (void *)0x7e80) { puts("BAD texture"); exit(3); } memcpy(img[at[1]][at[0]], v, 16); }
int main(int c, char **v) {
   if (c < 5) return 2;
   struct params *P = (void *)(root + 1024); *(uint64_t *)(root + 24) = (uintptr_t)P; *(uint64_t *)(root + 928) = (uintptr_t)set0;
   *P = (struct params){.stack = (uintptr_t)stack, .workers = 64, .w = atoi(v[2]), .h = atoi(v[3]), .d = 1};
   P->steps = getenv("STEPS") ? atoi(getenv("STEPS")) : 1 << 20; static uint32_t report[4]; P->report = (uintptr_t)report;
   if (c > 5) limit = atol(v[5]);
   char line[4096], kind; unsigned h[8], n[4] = {0}; FILE *f = fopen(v[1], "r");
   while (fgets(line, sizeof line, f)) {
      if (sscanf(line, "stack %u depth %u", &P->stride, &P->depth) == 2) continue;
      if (sscanf(line, "group %c %x %x %x %x %x %x %x %x", &kind, h, h + 1, h + 2, h + 3, h + 4, h + 5, h + 6, h + 7) != 9) continue;
      int k = kind == 'r' ? 0 : kind == 'm' ? 1 : kind == 'h' ? 2 : 3; uint8_t *at = tables[k] + 64 * n[k];
      if (getenv("EMPTY") && kind == *getenv("EMPTY")) memset(h, 0, 32); // an empty record
      if (getenv("FOREIGN") && kind == *getenv("FOREIGN")) h[1] ^= 0x5a5a5a; // a shader that this pipeline does not have
      memcpy(at, h, 32); for (int i = 0; i < 8; i++) ((uint32_t *)at)[8 + i] = 1000 * (k + 1) + 10 * n[k] + i; n[k]++; }
   struct region *R[] = {&P->rgen, &P->miss, &P->hit, &P->call}; for (int k = 0; k < 4; k++) if (n[k]) *R[k] = (struct region){(uintptr_t)tables[k], 64, 64 * n[k]};
   if (getenv("RG")) P->rgen.addr += 64 * atoi(getenv("RG")), P->rgen.size = 64; // the ray generation shader that is launched
   *(uint64_t *)set0 = 0xacce1; *(uint64_t *)(set0 + 16) = (uintptr_t)out; *(uint64_t *)(set0 + 24) = sizeof out; *(uint64_t *)(set0 + 32) = 0x7e80;
   // many:N: walls one behind the other, all of which ask an any-hit shader
   if (!strncmp(v[4], "many:", 5)) { for (nprims = 0; nprims < atoi(v[4] + 5); nprims++) scene[nprims] = (struct prim){0, 8, 1 + nprims * .01f, 0, 0, 0, 0, nprims}; v[4] = "-"; }
   if (!strncmp(v[4], "deep:", 5)) { for (nprims = 0; nprims < atoi(v[4] + 5); nprims++) scene[nprims] = (struct prim){0, 8, 1 + nprims, 0, 1, 0, 0, nprims}; v[4] = "-"; }
   for (char *s = strtok(v[4], "/"); s && *s != '-'; s = strtok(NULL, "/")) { struct prim *r = &scene[nprims]; r->prim = nprims++; sscanf(s, "%f,%f,%f,%d,%d,%d,%d", &r->x0, &r->x1, &r->z, &r->box, &r->opaque, &r->geom, &r->inst); }
   if (getenv("DIRT")) noise = atoi(getenv("DIRT")); dirt(stack, sizeof stack); dirt(saved, sizeof saved);
   if (P->stride > 65536) { puts("stack"); return 2; }
#if PARTS
   // as kk_rt_record_parts has it: the head, then rounds of all others and the head, while a command says so
   P->saved = (uintptr_t)saved; P->rounds = (uintptr_t)rounds;
   #define ALL(f) for (uint32_t n = 0; n < P->workers; n++) { const uint32_t t = getenv("BACK") ? P->workers - 1 - n : n; ticks = 0; memset(&q, 0, sizeof q); if (setjmp(end)) { bad++; if (bad < 4) printf("thread %u ENDLESS after %ld steps\n", t, ticks); } else f((v3){t, 0, 0}, (v3){1, 1, 1}, root); }
   ALL(main_entrypoint) P->again = 1;
   for (int more = 1; more && !bad;) { for (int r = 0; r < 16 && !bad; r++) { if (!rounds[r][0]) break; if (rounds[r][0] != 1 || rounds[r][1] != 1 || rounds[r][2] != 1) { puts("BAD command"); return 3; } if (++turns > 20000) { puts("BAD: rounds without an end"); return 3; } for (int i = 0; i < PARTS; i++) { const int h = getenv("BACK") ? PARTS - 1 - i : i; ALL(hits[h]) } ALL(main_entrypoint) }
      more = rounds[16][0]; memset(rounds, 0, sizeof rounds); rounds[0][0] = rounds[0][1] = rounds[0][2] = more; }
   for (uint32_t t = 0; t < P->workers; t++) if (*(uint32_t *)(saved + 320 * t)) { puts("BAD: a thread still waits"); return 3; }
#else
   for (uint32_t t = 0; t < P->workers; t++) { ticks = 0; memset(&q, 0, sizeof q);
      if (setjmp(end)) { bad++; if (bad < 4) printf("thread %u ENDLESS after %ld steps\n", t, ticks); }
      else main_entrypoint((v3){t, 0, 0}, (v3){1, 1, 1}, root); }
#endif
   for (int i = 0; i < 4096; i++) if (out[i]) printf("%d:%08x%c", i, out[i], i % 8 == 7 ? '\n' : ' ');
   for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) if (img[y][x][3]) printf("p%d,%d:%08x,%08x,%08x ", x, y, img[y][x][0], img[y][x][1], img[y][x][2]);
   printf("\nreport %u\n%s\n", report[0], bad ? "ENDLESS" : "OK"); fprintf(stderr, "%ld ticks, %ld rounds\n", total, turns); return bad != 0; }
