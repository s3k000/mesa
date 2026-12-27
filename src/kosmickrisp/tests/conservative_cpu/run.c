/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * usage: conservative_cpu [COUNT]    libkk/kk_conservative.cl on the CPU, no GPU
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

uint32_t check_triangle(uint32_t *seed, uint32_t kind, uint32_t *most_part, uint32_t *most_both);
uint32_t check_level(uint32_t *seed, uint32_t *most_part, uint32_t *most_both);

int main(int argc, char **argv)
{
   const uint32_t count = argc > 1 ? (uint32_t)atoi(argv[1]) : 2000000;
   uint32_t bad = 0, kinds = 0, part[2] = {0}, both[2] = {0};
   for (uint32_t i = 0; i < count; i++) {
      uint32_t s = i * 2654435761u + 1;
      const uint32_t a = check_triangle(&s, i % 32, &part[0], &both[0]), b = check_level(&s, &part[1], &both[1]);
      bad += (a | b) != 0;
      kinds |= a | b;
   }
   printf("%s conservative_cpu: %u of %u with faults (kinds %#x); corners of a part %u and %u at most, of both %u and %u\n",
          bad ? "FAIL" : "PASS", bad, count, kinds, part[0], part[1], both[0], both[1]);
   return bad != 0;
}
