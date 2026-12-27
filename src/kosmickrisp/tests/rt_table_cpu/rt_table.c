/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * kk_rt_table.c on the CPU, with stand-ins for the device: what it says of a
 * launch whose record is written before recording, before submission, by copies
 * of the command buffer, by nobody it knows, and in memory it cannot read.
 */
#include "../../vulkan/kk_rt_table.c"

#include <stdio.h>

static uint8_t found[KK_RT_LAUNCH_SLOTS * 4];
static struct kk_bo found_bo = {.cpu = found, .gpu = 0x9000000};
static bool stats = true;
static char last[1024], about[1024]; static int nothing;

bool kk_rt_stats(void) { return stats; }
static int split_mode; int kk_rt_split_mode(void) { return split_mode; }
static bool gpu_says = true;
bool kk_rt_stats_gpu(void) { return stats && gpu_says; }
VkResult kk_alloc_bo(struct kk_device *dev, struct vk_object_base *log_obj, uint64_t size, uint64_t align, struct kk_bo **out) { *out = &found_bo; return VK_SUCCESS; }
void kk_destroy_bo(struct kk_device *dev, struct kk_bo *bo) {}
/* The test's Metal buffers are their bytes; one address stands for memory without. */
static uint8_t none[1];
void *mtl_get_contents(mtl_buffer *b) { return b == (void *)none ? NULL : (void *)b; }
void mesa_log(enum mesa_log_level level, const char *tag, const char *format, ...) { va_list a; va_start(a, format); char t[1024]; vsnprintf(t, sizeof(t), format, a); va_end(a); if (strstr(t, "pipeline 5 ") || strstr(t, "pipeline 6 ") || strstr(t, "pipeline 7 ")) nothing += strstr(t, "pipeline 7 of 11 stages had 0 launches") != NULL, snprintf(about, sizeof(about), "%s", t); else if (strstr(t, "launched for the first")) snprintf(last, sizeof(last), "%s", t); else if (getenv("LOUD")) puts(t); }

static int bad, checks;
#define CHECK(c) do { checks++; if (!(c)) { bad++; printf("line %d: %s | %s\n", __LINE__, #c, last); } } while (0)

static struct kk_device *dev;
static struct kk_cmd_buffer *cmd;
static struct kk_rt_pipeline pipe_ = {.pipeline_cookie = 3, .stage_count = 9};

static struct kk_buffer buffer(void *bytes, uint64_t address, uint64_t size)
{
   struct kk_buffer b = {0};
   b.vk.device_address = address; b.vk.size = size; b.metal.handle = bytes;
   return b;
}
static void put(void *at, uint32_t id) { const struct kk_rt_group_handle h = {.magic = KK_RT_HANDLE_MAGIC, .general_or_chit_id = id}; memcpy(at, &h, sizeof(h)); }
static void gpu(uint64_t where, uint32_t id) { memcpy(found + (where - found_bo.gpu), &id, 4); }
static bool said(const char *a, const char *b, const char *c) { char w[256]; snprintf(w, sizeof(w), "when recorded: %s, when submitted: %s, from the copies up to it: %s", a, b, c); return strstr(last, w) != NULL; }
static void next(void) { kk_rt_tables_forget_cmd(cmd, false); last[0] = 0; cmd->submitted = false; }

int main(void)
{
   dev = calloc(1, sizeof(*dev)); cmd = calloc(1, sizeof(*cmd)); cmd->vk.base.device = &dev->vk;
   dev->vk.enabled_features.rayTracingPipeline = true;
   static uint8_t up[4096], other[4096];
   struct kk_buffer upload = buffer(up, 0x10000, sizeof(up)), wide = buffer(other, 0xf000, 256), gpu_only = buffer((void *)none, 0x20000, 8192), far_ = buffer(other, 0x5000000, sizeof(other));

   kk_rt_tables_init(dev);
   CHECK(dev->rt.tables);
   for (uint32_t id = 100; id < 200; id++) kk_rt_tables_note_raygen(dev, id);
   kk_rt_tables_note_buffer(dev, &gpu_only); kk_rt_tables_note_buffer(dev, &far_); kk_rt_tables_note_buffer(dev, &upload); kk_rt_tables_note_buffer(dev, &wide);
   kk_rt_tables_note_buffer(dev, &upload); /* twice: once in the tree */

   /* There from the start */
   put(up + 64, 101);
   uint64_t w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 64);
   CHECK(w); kk_rt_tables_submit(cmd); kk_rt_tables_report(dev); CHECK(!last[0]); /* not run yet */
   gpu(w, 101); kk_rt_tables_report(dev); CHECK(said("right", "right", "not there yet"));
   next(); kk_rt_tables_report(dev); CHECK(!last[0]); /* said once */

   /* Written between recording and submission */
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 128); put(up + 128, 102); kk_rt_tables_submit(cmd); gpu(w, 102); kk_rt_tables_report(dev);
   CHECK(said("not there yet", "right", "not there yet")); next();

   /* Another shader's record when recorded */
   put(up + 160, 101); w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 160); put(up + 160, 103); kk_rt_tables_submit(cmd); gpu(w, 103); kk_rt_tables_report(dev);
   CHECK(said("another shader", "right", "not there yet")); next();

   /* As an engine does: a table in memory of the GPU, copied there first */
   put(up + 1024 + 32, 104); kk_rt_tables_note_copy(cmd, 0x10000 + 1024, 0x20000 + 256, 512);
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000 + 256 + 32); kk_rt_tables_submit(cmd); gpu(w, 104); kk_rt_tables_report(dev);
   CHECK(said("memory the CPU cannot read", "memory the CPU cannot read", "right")); next();

   /* Two copies on top of each other: the last before the launch counts, and one behind it does not */
   put(up + 2048, 105); put(up + 2112, 106); put(up + 2176, 107);
   kk_rt_tables_note_copy(cmd, 0x10000 + 2112, 0x20000, 32); kk_rt_tables_note_copy(cmd, 0x10000 + 2048, 0x20000, 32);
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000); kk_rt_tables_note_copy(cmd, 0x10000 + 2176, 0x20000, 32);
   kk_rt_tables_submit(cmd); gpu(w, 105); kk_rt_tables_report(dev); CHECK(said("memory the CPU cannot read", "memory the CPU cannot read", "right")); next();

   /* A copy of a copy */
   put(up + 2240, 108); kk_rt_tables_note_copy(cmd, 0x10000 + 2240, 0x20000 + 4096, 32); kk_rt_tables_note_copy(cmd, 0x20000 + 4096, 0x20000 + 1024, 32); 
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000 + 1024); kk_rt_tables_submit(cmd); gpu(w, 108); kk_rt_tables_report(dev); CHECK(strstr(last, "up to it: right")); next();

   /* A table made once, in an earlier command buffer, whose source has other bytes since; a hit group in it is not remembered */
   put(up + 3072, 120); put(up + 3104, 900); put(up + 3136, 121); kk_rt_tables_note_copy(cmd, 0x10000 + 3072, 0x20000 + 2048, 96); kk_rt_tables_submit(cmd); next();
   memset(up + 3072, 0, 96); w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000 + 2048 + 64); kk_rt_tables_submit(cmd); gpu(w, 121); kk_rt_tables_report(dev); CHECK(strstr(last, "up to it: right")); next();
   CHECK(!find_record(dev->rt.tables, 0x20000 + 2048 + 32));
   /* Written over by a later copy, in part: not believed any more */
   kk_rt_tables_note_copy(cmd, 0x10000 + 3072, 0x20000 + 2048 + 16, 32); w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000 + 2048); kk_rt_tables_submit(cmd); gpu(w, 120); kk_rt_tables_report(dev); CHECK(strstr(last, "up to it: not there yet")); next();
   /* Moved within the GPU's memory onto itself */
   put(up + 3200, 122); kk_rt_tables_note_copy(cmd, 0x10000 + 3200, 0x20000 + 3072, 32); kk_rt_tables_note_copy(cmd, 0x20000 + 3072, 0x20000 + 3072 + 32, 64); w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000 + 3072 + 32); kk_rt_tables_submit(cmd); gpu(w, 122); kk_rt_tables_report(dev); CHECK(strstr(last, "up to it: right")); next();
   /* The same command buffer again: its copies run again */
   put(up + 3264, 123); kk_rt_tables_note_copy(cmd, 0x10000 + 3264, 0x20000 + 5120, 32); kk_rt_tables_submit(cmd); cmd->submitted = true; put(up + 3264, 124); kk_rt_tables_submit(cmd); next();
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000 + 5120); kk_rt_tables_submit(cmd); gpu(w, 124); kk_rt_tables_report(dev); CHECK(strstr(last, "up to it: right")); next();

   /* The GPU found another one than the copy says */
   put(up + 2304, 101); kk_rt_tables_note_copy(cmd, 0x10000 + 2304, 0x20000, 32); w = kk_rt_tables_note_launch(cmd, &pipe_, 0x20000); kk_rt_tables_submit(cmd); gpu(w, 109); kk_rt_tables_report(dev);
   CHECK(strstr(last, "up to it: another shader")); next();

   /* An address of no buffer, just behind one, and the end of one */
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 4096); kk_rt_tables_submit(cmd); gpu(w, 110); kk_rt_tables_report(dev); CHECK(said("no buffer", "no buffer", "not there yet")); next();
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 4096 - 16); kk_rt_tables_submit(cmd); gpu(w, 111); kk_rt_tables_report(dev); CHECK(said("no buffer", "no buffer", "not there yet")); next();

   /* Submitted again: not counted twice, and a buffer that is gone is not read */
   w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 64); kk_rt_tables_submit(cmd); cmd->submitted = true; kk_rt_tables_submit(cmd); gpu(w, 101); kk_rt_tables_report(dev); const uint32_t n = dev->rt.tables->launches; kk_rt_tables_report(dev); CHECK(dev->rt.tables->launches == n); next();
   kk_rt_tables_forget_buffer(dev, &upload); w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 64); kk_rt_tables_submit(cmd); gpu(w, 112); kk_rt_tables_report(dev); CHECK(said("no buffer", "no buffer", "not there yet")); next();
   kk_rt_tables_note_buffer(dev, &upload);

   /* Pipelines: when they are made and launched, and the one that never is */
   struct kk_rt_pipeline part = {.is_library = true}, five = {.pipeline_cookie = 5, .stage_count = 9}, six = {.pipeline_cookie = 6, .stage_count = 10}, seven = {.pipeline_cookie = 7, .stage_count = 11};
   const int64_t begin = os_time_get_nano(), ago = 70 * 1000000ll;
   kk_rt_tables_note_pipeline(dev, &part, begin - ago); kk_rt_tables_note_pipeline(dev, &part, begin); kk_rt_tables_note_pipeline(dev, &five, begin);
   CHECK(strstr(about, "pipeline 5 of 9 stages made in ") && strstr(about, "2 new parts since the last one, the first 70 ms before it"));
   kk_rt_tables_note_pipeline(dev, &six, os_time_get_nano()); CHECK(strstr(about, "pipeline 6 of 10 stages") && strstr(about, "0 new parts"));
   kk_rt_tables_note_pipeline(dev, &seven, os_time_get_nano()); /* never launched */
   kk_rt_tables_note_launch(cmd, &five, 0); CHECK(strstr(about, "pipeline 5 of 9 stages: first launch recorded")); about[0] = 0;
   kk_rt_tables_note_launch(cmd, &five, 0); CHECK(!about[0]); kk_rt_tables_note_launch(cmd, &six, 0); CHECK(strstr(about, "Until now pipeline 5 had 2 launches")); next();

   /* More launches than there are words, answered late, in no order, some never */
   const uint32_t before = dev->rt.tables->launches; uint32_t answered = 0;
   for (uint32_t k = 0; k < 3 * KK_RT_LAUNCH_SLOTS + 7; k++) { w = kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 64); kk_rt_tables_submit(cmd); if (k % 5) { gpu(w, 101); answered++; } next(); if (k % 97 == 0) kk_rt_tables_report(dev); }
   CHECK(strstr(about, " launches") && !strstr(about, "first")); /* the counts come meanwhile, too */ about[0] = 0;
   kk_rt_tables_report(dev); CHECK(dev->rt.tables->launches == before + answered); CHECK(dev->rt.tables->by_none == 5);
   kk_rt_tables_finish(dev); CHECK(!dev->rt.tables); CHECK(nothing == 1); /* at the end, and only then */

   /* Without the GPU's word: the kernels are asked nothing, and the CPU names the shader if it can */
   gpu_says = false; kk_rt_tables_init(dev); CHECK(dev->rt.tables); for (uint32_t id = 100; id < 200; id++) kk_rt_tables_note_raygen(dev, id);
   upload.is_rt_table = gpu_only.is_rt_table = false; kk_rt_tables_note_buffer(dev, &upload); kk_rt_tables_note_buffer(dev, &gpu_only); last[0] = 0;
   put(up + 64, 151); CHECK(!kk_rt_tables_note_launch(cmd, &pipe_, 0x10000 + 64)); CHECK(!last[0]); kk_rt_tables_submit(cmd); CHECK(strstr(last, "00000097 ") && said("there", "there", "not there yet")); next(); /* it stands there */
   put(up + 64, 152); kk_rt_tables_note_copy(cmd, 0x10000 + 64, 0x20000, 32); CHECK(!kk_rt_tables_note_launch(cmd, &pipe_, 0x20000)); kk_rt_tables_submit(cmd); CHECK(strstr(last, "00000098 ") && strstr(last, "up to it: there")); next(); /* a copy brings it */
   CHECK(!kk_rt_tables_note_launch(cmd, &pipe_, 0x20000 + 4096)); kk_rt_tables_submit(cmd); CHECK(!last[0]); next(); /* nobody knows */
   kk_rt_tables_report(dev); CHECK(dev->rt.tables->launches == 3 && dev->rt.tables->by_none == 1 && dev->rt.tables->by_copy == 1);
   kk_rt_tables_finish(dev);

   /* Without the switch nothing is kept */
   stats = false; kk_rt_tables_init(dev); CHECK(!dev->rt.tables); upload.is_rt_table = false; kk_rt_tables_note_buffer(dev, &upload); kk_rt_tables_note_copy(cmd, 1, 2, 64); CHECK(!cmd->rt_copies.size); CHECK(!kk_rt_tables_note_launch(cmd, &pipe_, 0x10000)); kk_rt_tables_submit(cmd); kk_rt_tables_report(dev); kk_rt_tables_finish(dev);
   printf("%s, %d checks\n", bad ? "FAIL" : "PASS", checks); return bad != 0;
}
