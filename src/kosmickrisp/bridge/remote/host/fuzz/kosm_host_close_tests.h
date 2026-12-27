/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/* ------------------------------------------------------------------------
 * Close (kosm_host_close.h: ctx_detach, the closer thread)
 * ------------------------------------------------------------------------ */

/* A kernel record published without waiting for the drain. */
static void
kpub(const void *rec, uint32_t len)
{
   uint32_t idx = (uint32_t)(khead & (kring_size - 1));
   if (len > kring_size - idx)
      fail("kpub: the test's records must not wrap");
   WAIT("kernel ring room", khead - ld(&kb->kring_tail) + len <= kring_size);
   memcpy(kring + idx, rec, len);
   khead += len;
   atomic_store_explicit((_Atomic uint64_t *)&kb->kring_head, khead,
                         memory_order_release);
}

static uint32_t open_queues = 2;

static void
ctx_open_rec(struct kosm_k_ctx_open *o, uint32_t index, uint64_t gpa, uint32_t serial)
{
   memset(o, 0, sizeof(*o));
   o->hdr = KOSM_OP_K_CTX_OPEN | KOSM_WORDS(*o) << 8 | index << 16;
   o->version = KOSM_VERSION;
   o->gpa.lo = (uint32_t)gpa;
   o->gpa.hi = (uint32_t)(gpa >> 32);
   o->size = 1u << 20;
   o->pid = 1000 + index;
   o->open_serial = serial;
   o->queues = open_queues;
   o->ring_offset = 64u << 10;
   o->ring_size = 64u << 10;
   o->compl_offset = 128u << 10;
   o->compl_count = 64;
   o->values_offset = 192u << 10;
   o->values_count = 1024;
   o->events_offset = 448u << 10;
   o->events_count = 64;
   o->regions_offset = 512u << 10;
   o->regions_count = 16;
   o->kind = KOSM_REGION_GUEST;
}

static void
region_rec(struct kosm_k_region_new *r, uint32_t index, uint32_t id, uint64_t gpa,
           uint32_t bytes)
{
   memset(r, 0, sizeof(*r));
   r->hdr = KOSM_OP_K_REGION_NEW | KOSM_WORDS(*r) << 8 | index << 16;
   r->region = id;
   r->serial = id;
   r->kind = KOSM_REGION_GUEST;
   r->flags = KOSM_REGION_STREAMS;
   r->size = bytes;
   r->where.lo = (uint32_t)gpa;
   r->where.hi = (uint32_t)(gpa >> 32);
}

/* A context at index with region 1 of bytes after its block, as the kernel
 * opens it (and waits for the drain). */
static struct kh_ctx *
ctx_open_at(uint32_t index, uint64_t gpa, uint32_t serial, uint32_t bytes)
{
   struct kosm_k_ctx_open o;
   ctx_open_rec(&o, index, gpa, serial);
   memset(ram + gpa, 0, o.size); /* a new block, as the kernel gives it */
   all_quiet();
   hc[index].head = 0;
   hc[index].dirty = false;
   kput_raw(&o, sizeof(o));
   struct kh_ctx *c = H->ctx[index];
   if (!c || c->open_serial != serial)
      fail("a test context was refused");
   struct kosm_k_region_new r;
   region_rec(&r, index, 1, gpa + (1u << 20), bytes);
   struct kosm_region_slot *slot =
      (struct kosm_region_slot *)(c->block + c->regions_offset) + 1;
   kput_raw(&r, sizeof(r));
   WAIT("test region mapped", ld32(&slot->serial) == r.serial);
   if (!kh_region_get(c, 1))
      fail("a test context's region was refused");
   return c;
}

static void
ctx_close_at(uint32_t index, uint32_t serial)
{
   struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | index << 16, serial};
   kput_raw(&cl, sizeof(cl));
   WAIT("closed", ld32(&kb->ctx[index].closed) == serial);
}

/* A ring record written and published, no kick. */
static void
rpub(uint32_t i, const void *rec, uint32_t len)
{
   struct kh_ctx *c = H->ctx[i];
   uint8_t *ring = c->block + c->ring_offset;
   memcpy(ring + (hc[i].head & (c->ring_size - 1)), rec, len);
   hc[i].head += len;
   hc[i].dirty = true;
   atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_head, hc[i].head,
                         memory_order_release);
}

/* Stats from a thread of their own, as the app's reporter reads them. */
static _Atomic bool stats_stop;
static _Atomic uint64_t stats_reads;

static void *
stats_main(void *arg)
{
   (void)arg;
   while (!atomic_load(&stats_stop)) {
      struct kosm_host_stats st;
      kosm_host_stats(H, &st);
      atomic_fetch_add(&stats_reads, 1);
   }
   return NULL;
}

/* The ring thread decodes context X; a record of X names a region nobody
 * announced, so it drains the kernel ring again; that drain brings X's close
 * (or, reopen, a K_CTX_OPEN of X's index). The ring thread is held in the
 * pass's own drain (map_cb, a region of context Y) until the record is in
 * the ring, so the order is certain. Before the closer: X freed inside its
 * own decode, a use after free. */
static bool
close_nested_once(bool reopen, uint32_t sx)
{
   const uint32_t X = 7, Y = 8, sy = sx + 1, sr = sx + 2;
   const uint64_t xg = 64ull << 20, yg = 128ull << 20;
   ctx_open_at(X, xg, sx, 64u << 10);
   ctx_open_at(Y, yg, sy, 64u << 10);
   const uint64_t lines0 = atomic_load(&nested_lines);
   atomic_store(&held, false);
   atomic_store(&hold_release, false);
   atomic_store(&hold_region, 2);
   atomic_store(&hold_ctx, (int)Y);
   /* asleep in poll for 2 ms, no kick on the way (WAIT kicks): the next
    * pass starts at the kick below and sees both records */
   for (uint64_t t0 = now_ns(), since = 0;;) {
      if (now_ns() - t0 > WAIT_NS)
         hang();
      if (ld32(&H->dp->helper_sleeping) != 1)
         since = 0;
      else if (!since)
         since = now_ns();
      else if (now_ns() - since > 2000000)
         break;
      struct timespec ts = {0, 50000};
      nanosleep(&ts, NULL);
   }

   const struct kosm_create_library lib = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_LIBRARY, KOSM_WORDS(struct kosm_create_library),
                      KOSM_LIBRARY_METALLIB),
      .id = 1, .blob = {9, 0}, .size = 64,
   };
   rpub(X, &lib, sizeof(lib));
   struct kosm_k_region_new r;
   region_rec(&r, Y, 2, yg + (2u << 20), 64u << 10);
   kpub(&r, sizeof(r));
   kosm_host_kick(H);
   WAIT("the ring thread in the pass's drain", atomic_load(&held));
   if (reopen) {
      struct kosm_k_ctx_open o;
      memset(ram + xg + (4u << 20), 0, 1u << 20);
      ctx_open_rec(&o, X, xg + (4u << 20), sr);
      kpub(&o, sizeof(o));
   } else {
      struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | X << 16, sx};
      kpub(&cl, sizeof(cl));
   }
   atomic_store(&hold_release, true);
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
   atomic_store(&hold_ctx, -1);
   const bool hit = atomic_load(&nested_lines) == lines0 + 1;
   if (reopen) {
      WAIT("the new context", H->ctx[X] && H->ctx[X]->open_serial == sr);
      hc[X].head = 0;
      hc[X].dirty = false;
      if (!sentinel_ok())
         fail("the sentinel after a reopen");
      ctx_close_at(X, sr);
   } else {
      WAIT("closed", ld32(&kb->ctx[X].closed) == sx && !H->ctx[X]);
      if (!sentinel_ok())
         fail("the sentinel after a close");
   }
   ctx_close_at(Y, sy);
   return hit;
}

static void
test_close_nested(bool reopen)
{
   /* The pass could still start between the two records (a poll timeout
    * of the ring thread's at that moment): then the close comes in the
    * pass's own drain, and the test tries again. */
   for (uint32_t attempt = 1; attempt <= 8; attempt++) {
      if (close_nested_once(reopen, 1000 + attempt * 10)) {
         printf("PASS close in a nested drain of its own decode%s (attempt %u)\n",
                reopen ? " (reopen of the index)" : "", attempt);
         return;
      }
      fprintf(stderr, "close test: attempt %u missed the nested drain\n", attempt);
   }
   sleep(2); /* a sanitizer's report on the ring thread first */
   fail("the nested drain never brought the close (test order broken)");
}

/* Context X hands commits that keep the GPU busy, then closes with them
 * still running; the sentinel commits meanwhile. With the closer the
 * sentinel's commits complete while X's close waits; on the ring thread they
 * waited for it. */
static void
test_close_busy(void)
{
   const uint32_t X = 9;
   const uint64_t xg = 256ull << 20;
   const uint32_t bytes = 64u << 20, fill = bytes - 4096;
   struct kh_ctx *c = ctx_open_at(X, xg, 31, bytes);
   enum { FILLS = 60, COMMITS = 12 };
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill[FILLS];
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   for (unsigned i = 0; i < FILLS; i++)
      stream.fill[i] = (struct kosm_s_fill_buffer){
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), i),
         .dst = {1, 4096}, .length = fill,
      };
   _Static_assert(sizeof(stream) <= 4096, "the stream before the filled range");
   region_write(X, 1, 0, &stream, sizeof(stream));
   for (uint32_t n = 1; n <= COMMITS; n++) {
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, n, 0, 1, 0};
      rput(X, rec, sizeof(rec));
   }
   ctx_consumed(X); /* every commit encoded and handed to Metal */
   const uint64_t done = ld(&c->q[0].done_upto);
   if (done >= COMMITS - 2)
      fail("the GPU finished the busy commits before the close (make them longer)");
   const uint64_t t0 = now_ns();
   struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | X << 16, 31};
   kpub(&cl, sizeof(cl));
   kosm_host_kick(H);
   /* the sentinel's commits, by hand: sentinel_ok waits for the kernel ring */
   struct kh_ctx *s = H->ctx[SENT];
   uint32_t during = 0;
   uint64_t worst = 0;
   while (ld32(&kb->ctx[X].closed) != 31) {
      if (now_ns() - t0 > WAIT_NS)
         hang();
      sent_commits++;
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, (uint32_t)sent_commits,
                         (uint32_t)(sent_commits >> 32), 1, 0};
      const uint64_t a = now_ns();
      rput(SENT, rec, sizeof(rec));
      while (ld(&s->hdr->completed[0]) < sent_commits &&
             ld32(&kb->ctx[X].closed) != 31 && now_ns() - t0 < WAIT_NS)
         ;
      if (ld(&s->hdr->completed[0]) >= sent_commits &&
          ld32(&kb->ctx[X].closed) != 31) {
         during++;
         if (now_ns() - a > worst)
            worst = now_ns() - a;
      }
   }
   const double close_ms = (now_ns() - t0) / 1e6;
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
   WAIT("the sentinel's last commit", ld(&s->hdr->completed[0]) >= sent_commits);
   ctx_consumed(SENT);
   if (!sentinel_ok())
      fail("the sentinel after a busy close");
   printf("close with %llu of %u commits running: closed after %.1f ms, "
          "%u sentinel commits meanwhile, longest %.3f ms\n",
          (unsigned long long)(COMMITS - done), COMMITS, close_ms, during, worst / 1e6);
   if (during < 3)
      fail("the sentinel stood still while a close waited for its commits");
   puts("PASS close with commits running beside a context that commits");
}

static void
check_switch_files(const char *label, const char *home, const char *support,
                   const char *explicit_file, bool disabled, unsigned expected)
{
   /* Each process initializes the real switch's cache afresh, before Metal
    * or the helper's threads start. HOME always points to the fixture. */
   pid_t child = fork();
   if (child < 0)
      fail("fork for switch file check failed");
   if (child == 0) {
      if (setenv("HOME", home, 1) ||
          unsetenv("GUESTHOUSE_KOSM_AHEAD") ||
          (support ? setenv("GUESTHOUSE_SUPPORT_DIR", support, 1)
                   : unsetenv("GUESTHOUSE_SUPPORT_DIR")) ||
          (explicit_file ? setenv("GUESTHOUSE_KOSM_AHEAD_FILE", explicit_file, 1)
                         : unsetenv("GUESTHOUSE_KOSM_AHEAD_FILE")) ||
          (disabled ? setenv("GUESTHOUSE_KOSM_NO_SWITCH_FILES", "1", 1)
                    : unsetenv("GUESTHOUSE_KOSM_NO_SWITCH_FILES")))
         fail("cannot set switch test environment");
      unsigned ahead = kh_ahead();
      if (ahead != expected) {
         fprintf(stderr, "%s: ahead %u, expected %u\n", label, ahead, expected);
         _exit(1);
      }
      _exit(0);
   }
   int status;
   if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status))
      fail("switch file isolation");
   printf("PASS switch files: %s (ahead %u)\n", label, expected);
}

static void
write_switch_file(const char *path, const char *value)
{
   FILE *file = fopen(path, "w");
   if (!file || fputs(value, file) == EOF || fclose(file))
      fail("cannot write switch file");
}

static void
test_switch_files(void)
{
   char home[] = "/tmp/kosm-host-switches.XXXXXX";
   if (!mkdtemp(home))
      fail("cannot make switch test home");
   static const char *const folders[] = {
      "Library", "Library/Application Support", "Library/Application Support/Guesthouse",
      "Library/Application Support/Guesthouse/kosm", "lane", "lane/kosm",
   };
   char path[128], home_file[128], lane_file[128], lane[128];
   for (unsigned i = 0; i < sizeof(folders) / sizeof(folders[0]); i++) {
      snprintf(path, sizeof(path), "%s/%s", home, folders[i]);
      if (mkdir(path, 0700))
         fail("cannot make switch test directory");
   }
   snprintf(home_file, sizeof(home_file), "%s/%s/ahead", home, folders[3]);
   snprintf(lane_file, sizeof(lane_file), "%s/lane/kosm/ahead", home);
   snprintf(lane, sizeof(lane), "%s/lane", home);
   write_switch_file(home_file, "8\n");

   check_switch_files("home fallback", home, NULL, NULL, false, 8);
   check_switch_files("empty lane ignores home", home, lane, NULL, false, KH_AHEAD);
   write_switch_file(lane_file, "16\n");
   check_switch_files("lane's own file", home, lane, NULL, false, 16);
   check_switch_files("disabled home file", home, NULL, NULL, true, KH_AHEAD);
   check_switch_files("disabled explicit file", home, lane, home_file, true, KH_AHEAD);

   unlink(lane_file);
   unlink(home_file);
   for (unsigned i = sizeof(folders) / sizeof(folders[0]); i > 0; i--) {
      snprintf(path, sizeof(path), "%s/%s", home, folders[i - 1]);
      rmdir(path);
   }
   rmdir(home);
}

/* close [nested] [reopen] [busy] [lives] [switches]: those parts, all without one */
static int
test_close(int argc, char **argv)
{
   bool want[5] = {argc == 0, argc == 0, argc == 0, argc == 0, argc == 0};
   static const char *const names[5] = {"nested", "reopen", "busy", "lives", "switches"};
   for (int i = 0; i < argc; i++)
      for (int k = 0; k < 5; k++)
         if (!strcmp(argv[i], names[k]))
            want[k] = true;
   if (want[4])
      test_switch_files();
   if (want[4] && !want[0] && !want[1] && !want[2] && !want[3])
      return 0;
   /* the nested test counts the helper's INFO line */
   if (log_level < KOSM_HOST_LOG_INFO)
      log_level = KOSM_HOST_LOG_INFO;
   start_helper(true);
   pthread_t st;
   if (pthread_create(&st, NULL, stats_main, NULL))
      fail("no stats thread");
   if (want[0])
      test_close_nested(false);
   if (want[1])
      test_close_nested(true);
   if (want[2])
      test_close_busy();
   /* many short lives with the stats reader beside them */
   for (uint32_t n = 0; want[3] && n < 200; n++) {
      ctx_open_at(10 + n % 4, (512ull << 20) + (n % 4) * (8ull << 20), 100 + n, 64u << 10);
      if (n >= 3)
         ctx_close_at(10 + (n - 3) % 4, 100 + n - 3);
   }
   for (uint32_t n = 197; want[3] && n < 200; n++)
      ctx_close_at(10 + n % 4, 100 + n);
   atomic_store(&stats_stop, true);
   pthread_join(st, NULL);
   if (want[3])
      printf("PASS 200 opens and closes beside %llu stats reads\n",
             (unsigned long long)atomic_load(&stats_reads));
   if (!sentinel_ok())
      fail("the sentinel at the end");
   kosm_host_stop(H);
   return 0;
}

/* closex runs each case in a separate helper process. */

static _Atomic bool sx_stop;
static _Atomic uint64_t sx_reads, sx_back, sx_worst;

/* a stats reader that looks whether encode_cpu_ns ever goes back */
static void *
sx_main(void *arg)
{
   (void)arg;
   uint64_t last = 0;
   while (!atomic_load(&sx_stop)) {
      struct kosm_host_stats st;
      kosm_host_stats(H, &st);
      atomic_fetch_add(&sx_reads, 1);
      if (st.encode_cpu_ns < last) {
         atomic_fetch_add(&sx_back, 1);
         if (last - st.encode_cpu_ns > atomic_load(&sx_worst))
            atomic_store(&sx_worst, last - st.encode_cpu_ns);
      }
      last = st.encode_cpu_ns;
   }
   return NULL;
}

/* commits that keep the GPU busy, as test_close_busy hands them */
static void
x_busy(uint32_t X, uint32_t commits)
{
   enum { FILLS = 60 };
   const uint32_t bytes = 64u << 20, fill = bytes - 4096;
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill[FILLS];
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   for (unsigned i = 0; i < FILLS; i++)
      stream.fill[i] = (struct kosm_s_fill_buffer){
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), i),
         .dst = {1, 4096}, .length = fill,
      };
   region_write(X, 1, 0, &stream, sizeof(stream));
   for (uint32_t n = 1; n <= commits; n++) {
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, n, 0, 1, 0};
      rput(X, rec, sizeof(rec));
   }
   ctx_consumed(X);
}

static void
x_close_pub(uint32_t index, uint32_t serial)
{
   struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | index << 16, serial};
   kpub(&cl, sizeof(cl));
}

static double
x_ms(uint64_t t0)
{
   return (now_ns() - t0) / 1e6;
}

/* Four closes in the closer's list at once: A busy (12 commits), D busy (3),
 * B idle, then C idle handed while A and D still wait. B and C must be closed
 * while A still waits. */
static void
x_side(void)
{
   const uint32_t A = 20, B = 21, C = 22, D = 23;
   const uint64_t g = 1ull << 30;
   pthread_t st;
   if (pthread_create(&st, NULL, sx_main, NULL))
      fail("no stats thread");
   for (uint32_t round = 0; round < 3; round++) {
      const uint32_t s = 200 + round * 10;
      struct kh_ctx *a = ctx_open_at(A, g, s + 1, 64u << 20);
      ctx_open_at(B, g + (128ull << 20), s + 2, 64u << 10);
      ctx_open_at(C, g + (160ull << 20), s + 3, 64u << 10);
      ctx_open_at(D, g + (192ull << 20), s + 4, 64u << 20);
      x_busy(D, 3);
      x_busy(A, 12);
      const uint64_t done = ld(&a->q[0].done_upto);
      const uint64_t t0 = now_ns();
      x_close_pub(A, s + 1);
      x_close_pub(D, s + 4);
      x_close_pub(B, s + 2);
      kosm_host_kick(H);
      WAIT("B closed", ld32(&kb->ctx[B].closed) == s + 2);
      const double tb = x_ms(t0);
      const bool a_at_b = ld32(&kb->ctx[A].closed) != s + 1;
      x_close_pub(C, s + 3);
      kosm_host_kick(H);
      WAIT("C closed", ld32(&kb->ctx[C].closed) == s + 3);
      const double tc = x_ms(t0);
      const bool a_at_c = ld32(&kb->ctx[A].closed) != s + 1;
      WAIT("D closed", ld32(&kb->ctx[D].closed) == s + 4);
      const double td = x_ms(t0);
      const bool a_at_d = ld32(&kb->ctx[A].closed) != s + 1;
      WAIT("A closed", ld32(&kb->ctx[A].closed) == s + 1);
      const double ta = x_ms(t0);
      WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
      printf("side %u: A had %llu of 12 done; closed after ms: B %.2f C %.2f D %.2f A %.2f; "
             "A still closing at B %d, at C %d, at D %d\n",
             round, (unsigned long long)done, tb, tc, td, ta, a_at_b, a_at_c, a_at_d);
      if (!a_at_b || !a_at_c)
         fail("an idle close waited behind a busy one");
      if (!sentinel_ok())
         fail("the sentinel after the closes");
   }
   atomic_store(&sx_stop, true);
   pthread_join(st, NULL);
   printf("stats: %llu reads, encode_cpu_ns went back %llu times, most %llu ns\n",
          (unsigned long long)atomic_load(&sx_reads),
          (unsigned long long)atomic_load(&sx_back),
          (unsigned long long)atomic_load(&sx_worst));
   if (atomic_load(&sx_back))
      fail("encode_cpu_ns went back during a close");
   puts("PASS closes side by side, encode_cpu_ns never back");
   kosm_host_stop(H);
}

/* A commit that never completes (its queue waits for an event nobody
 * signals): the close must take its 2 s, other contexts must live and close
 * meanwhile, and the helper must stand afterwards and stop. */
static void
x_timeout(void)
{
   const uint32_t T = 24, D = 25;
   const uint64_t g = 2ull << 30;
   struct kh_ctx *t = ctx_open_at(T, g, 301, 64u << 10);
   uint32_t stream[3] = {KOSM_OP_S_BEGIN | 2u << 8, 0, KOSM_OP_S_END | 1u << 8};
   region_write(T, 1, 0, stream, sizeof(stream));
   struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(struct kosm_create_sync), KOSM_SYNC_EVENT),
      .id = 5,
   };
   rput(T, &cs, sizeof(cs));
   struct kosm_queue_event qe = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(struct kosm_queue_event), 0),
      .event = 5, .value = {1, 0},
   };
   rput(T, &qe, sizeof(qe));
   uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, 1, 0, 1, 0};
   rput(T, rec, sizeof(rec));
   ctx_consumed(T);
   usleep(50000);
   if (atomic_load(&t->refused))
      fail("the waiting context was refused");
   if (ld(&t->q[0].done_upto) != 0)
      fail("the commit behind the wait completed");
   const uint64_t t0 = now_ns();
   x_close_pub(T, 301);
   kosm_host_kick(H);
   uint32_t lives = 0;
   double worst = 0;
   while (ld32(&kb->ctx[T].closed) != 301) {
      if (now_ns() - t0 > WAIT_NS)
         hang();
      const uint64_t a = now_ns();
      ctx_open_at(D, g + (64ull << 20), 400 + lives, 64u << 10);
      ctx_close_at(D, 400 + lives);
      if (x_ms(a) > worst)
         worst = x_ms(a);
      lives++;
   }
   const double ms = x_ms(t0);
   printf("timeout: closed after %.1f ms; %u other lives opened and closed meanwhile, "
          "longest %.2f ms\n", ms, lives, worst);
   if (ms < 1900)
      fail("a close with a commit running ended before its time");
   if (lives < 10)
      fail("other closes waited behind the one that waits its 2 s");
   for (unsigned i = 0; i < 20; i++) {
      if (!sentinel_ok())
         fail("the sentinel after a timed-out close");
      usleep(20000);
   }
   puts("PASS a close over its time, others beside it");
   /* t is kept by the helper (WARN line): does a completion still come? */
   for (unsigned i = 0; i < 20 && !ld(&t->q[0].done_upto); i++)
      usleep(50000);
   printf("timeout: done_upto of the kept context 1 s later: %llu\n",
          (unsigned long long)ld(&t->q[0].done_upto));
   const uint64_t s0 = now_ns();
   kosm_host_stop(H);
   printf("stop after it: %.1f ms\n", x_ms(s0));
}

/* kosm_host_stop with a close handed on and its commits running. */
static void
x_stop(void)
{
   const uint32_t S = 26;
   struct kh_ctx *s = ctx_open_at(S, 3ull << 30, 601, 64u << 20);
   x_busy(S, 12);
   const uint64_t done = ld(&s->q[0].done_upto);
   x_close_pub(S, 601);
   kosm_host_kick(H);
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
   const bool closed_before = ld32(&kb->ctx[S].closed) == 601;
   const uint64_t t0 = now_ns();
   kosm_host_stop(H);
   printf("stop: %llu of 12 done at the close; closed before stop %d; stop took %.1f ms; "
          "closed after stop %d\n", (unsigned long long)done, closed_before, x_ms(t0),
          ld32(&kb->ctx[S].closed) == 601);
   puts("PASS stop with a close pending");
}

/* A reopen of an index whose context has commits running: the new context's
 * kernel lines must stay as it opened them while the old one's commits
 * complete. */
static void
x_reopen(void)
{
   const uint32_t R = 27;
   const uint64_t g = (3ull << 30) + (256ull << 20);
   for (uint32_t round = 0; round < 3; round++) {
      const uint32_t s = 700 + round * 10;
      struct kh_ctx *old = ctx_open_at(R, g, s + 1, 64u << 20);
      x_busy(R, 12);
      const uint64_t done = ld(&old->q[0].done_upto);
      struct kh_ctx *c = ctx_open_at(R, g + (128ull << 20), s + 2, 64u << 10);
      const struct kosm_kernel_ctx *k = &kb->ctx[R];
      uint32_t dirty = 0;
      const uint64_t t0 = now_ns();
      while (x_ms(t0) < 700) {
         if (ld(&k->completed[0]) || ld(&k->consumed) || ld(&k->free_done) ||
             ld32(&k->state) != KOSM_STATE_OK || ld32(&k->closed) ||
             ld(&c->hdr->completed[0]) || ld(&c->hdr->compl_head))
            dirty++;
         usleep(200);
      }
      printf("reopen %u: old had %llu of 12 done; new lines dirty in %u looks "
             "(completed %llu consumed %llu free_done %llu state %u closed %u)\n",
             round, (unsigned long long)done, dirty,
             (unsigned long long)ld(&k->completed[0]), (unsigned long long)ld(&k->consumed),
             (unsigned long long)ld(&k->free_done), ld32(&k->state), ld32(&k->closed));
      if (dirty)
         fail("the old context wrote the new one's lines");
      uint32_t stream[3] = {KOSM_OP_S_BEGIN | 2u << 8, 0, KOSM_OP_S_END | 1u << 8};
      region_write(R, 1, 0, stream, sizeof(stream));
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, 1, 0, 1, 0};
      rput(R, rec, sizeof(rec));
      WAIT("the new context's commit", ld(&k->completed[0]) == 1);
      ctx_consumed(R);
      ctx_close_at(R, s + 2);
      if (!sentinel_ok())
         fail("the sentinel after a reopen with commits running");
   }
   puts("PASS reopen with commits running");
   kosm_host_stop(H);
}

/* GPU work that runs longer than 2 s in all but never 2 s without a
 * completion: the close waits for all of it (the limit counts from the last
 * completion), so the regions go back only once the GPU let go of them, and
 * nothing is kept. Then stop. (Before: closed at 2 s with half of the work
 * still running, and the late completions reached the freed host.) */
static void
x_late(void)
{
   const uint32_t L = 28;
   struct kh_ctx *l = ctx_open_at(L, 1ull << 30, 801, 64u << 20);
   x_busy(L, 110);
   const uint64_t done = ld(&l->q[0].done_upto);
   const uint64_t t0 = now_ns();
   x_close_pub(L, 801);
   kosm_host_kick(H);
   WAIT("closed", ld32(&kb->ctx[L].closed) == 801);
   const double ms = x_ms(t0);
   const uint64_t at_close = ld(&kb->ctx[L].completed[0]);
   printf("late: %llu of 110 done at the close record, closed after %.1f ms with %llu "
          "completed\n", (unsigned long long)done, ms, (unsigned long long)at_close);
   if (at_close != 110)
      fail("closed while commits still ran");
   if (ms < 2000)
      puts("late: the GPU finished within 2 s, the limit was not tried (more commits needed)");
   if (atomic_load(&kept_lines))
      fail("a context was kept although its commits completed");
   kosm_host_stop(H);
   puts("PASS a close waits for work that runs, not 2 s from the close");
}

/* A second K_CTX_CLOSE for an index whose close is still with the closer
 * (a kernel fault) must not be answered early. */
static void
x_twice(void)
{
   const uint32_t X = 29;
   for (uint32_t round = 0; round < 3; round++) {
      const uint32_t s = 900 + round * 10;
      struct kh_ctx *x = ctx_open_at(X, (1ull << 30) + (256ull << 20), s, 64u << 20);
      x_busy(X, 12);
      x_close_pub(X, s);
      x_close_pub(X, s);
      kosm_host_kick(H);
      WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
      (void)x;
      const uint64_t done = ld(&kb->ctx[X].completed[0]);
      const bool early = ld32(&kb->ctx[X].closed) == s;
      printf("twice %u: after both records %llu of 12 completed, closed %d\n", round,
             (unsigned long long)done, early);
      if (early && done < 12)
         fail("a second close of a closing index was answered before the first");
      WAIT("closed", ld32(&kb->ctx[X].closed) == s);
      if (ld(&kb->ctx[X].completed[0]) != 12)
         fail("closed before its commits completed");
      if (!sentinel_ok())
         fail("the sentinel after a second close");
   }
   kosm_host_stop(H);
   puts("PASS a second close of a closing index waits for the first");
}

/* Keep two closes of the same index outstanding with synthetic commits.
 * The first completion must not publish into or release the second slot. */
static void
x_overlap(void)
{
   const uint32_t i = 20;
   struct kosm_kernel_ctx *k = &kb->ctx[i];
   struct kh_ctx *old = ctx_open_at(i, 1ull << 30, 101, 64u << 10);
   old->q[0].handed = 1;
   old->announced_free_seq = 7;
   x_close_pub(i, 101);
   struct kh_ctx *next = ctx_open_at(i, 2ull << 30, 102, 64u << 10);
   if (!atomic_load(&old->gone))
      fail("reopen did not revoke the previous context's writes");
   next->q[0].handed = 1;
   x_close_pub(i, 102);
   kosm_host_kick(H);
   WAIT("both closes detached", ld(&kb->kring_tail) == khead);
   kh_commit_done(old, 0, 1, 0, 0, 0, 0);
   /* A later idle close fences the closer's pass over the old context. */
   ctx_open_at(i + 1, 3ull << 30, 103, 64u << 10);
   ctx_close_at(i + 1, 103);
   x_close_pub(i, 102);
   kosm_host_kick(H);
   WAIT("duplicate close", ld(&kb->kring_tail) == khead);
   if (ld32(&k->closed) || ld(&k->completed[0]) || ld(&k->free_done))
      fail("a previous close wrote into a reused slot");
   kh_commit_done(next, 0, 1, 0, 0, 0, 0);
   WAIT("latest close", ld32(&k->closed) == 102);
   x_close_pub(i, 101);
   kosm_host_kick(H);
   WAIT("stale close", ld(&kb->kring_tail) == khead);
   if (ld32(&k->closed) != 102 || ld(&k->completed[0]) != 1)
      fail("a stale close replaced the current answer");
   kosm_host_stop(H);
   puts("PASS overlapping closes and a stale close of the same index");
}

static void *
x_completion(void *arg)
{
   kh_commit_done(arg, 0, 1, 0, 0, 0, 0);
   return NULL;
}

/* The first completion has left compl_lock and is still in the host's IRQ
 * callback. The second commit times out and completes after host stop. */
static void
x_callbacks(void)
{
   const uint32_t i = 21;
   struct kh_ctx *c = ctx_open_at(i, 1ull << 30, 201, 64u << 10);
   c->q[0].handed = 2;
   atomic_store((_Atomic uint32_t *)&kb->ctx_wait[i], KOSM_WAIT_QUEUE);
   atomic_store(&hold_irq, true);
   pthread_t worker;
   if (pthread_create(&worker, NULL, x_completion, c))
      fail("no completion thread");
   WAIT("completion in IRQ", atomic_load(&irq_held));
   x_close_pub(i, 201);
   kosm_host_kick(H);
   WAIT("close timeout", atomic_load(&c->gone));
   usleep(10000);
   if (ld32(&kb->ctx[i].closed))
      fail("close answered while the completion still uses the host");
   atomic_store(&hold_irq, false);
   pthread_join(worker, NULL);
   WAIT("close after IRQ", ld32(&kb->ctx[i].closed) == 201);
   kosm_host_stop(H);
   kh_commit_done(c, 0, 2, 0, 0, 0, 0);
   if (ld(&c->q[0].done_upto) != 2 || ld(&kb->ctx[i].completed[0]) != 1)
      fail("late completion changed the retired slot");
   free(c);
   puts("PASS timed-out close waits for a callback outside the completion lock");
}

static int
test_closex(int argc, char **argv)
{
   static const char *const names[] = {
      "side", "timeout", "stop", "reopen", "late", "twice", "overlap", "callbacks",
   };
   if (argc == 0) {
      for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
         fflush(stdout);
         pid_t pid = fork();
         if (pid == 0) {
            execl(self, self, "closex", names[i], (char *)NULL);
            _exit(127);
         }
         int st = 0;
         if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st))
            fail(names[i]);
      }
      return 0;
   }
   if (argc != 1)
      fail("closex side|timeout|stop|reopen|late|twice|overlap|callbacks");
   if (log_level < KOSM_HOST_LOG_INFO)
      log_level = KOSM_HOST_LOG_INFO;
   start_helper(true);
   if (!strcmp(argv[0], "side"))
      x_side();
   else if (!strcmp(argv[0], "timeout"))
      x_timeout();
   else if (!strcmp(argv[0], "stop"))
      x_stop();
   else if (!strcmp(argv[0], "reopen"))
      x_reopen();
   else if (!strcmp(argv[0], "late"))
      x_late();
   else if (!strcmp(argv[0], "twice"))
      x_twice();
   else if (!strcmp(argv[0], "overlap"))
      x_overlap();
   else if (!strcmp(argv[0], "callbacks"))
      x_callbacks();
   else
      fail("closex side|timeout|stop|reopen|late|twice|overlap|callbacks");
   return 0;
}

/* pipeline-quit: an encode thread of a closing context waits for a build
 * that takes its time. kosm_host_pipeline_get_unless ends that wait once the
 * context is refused, the build goes on alone; kosm_host_pipeline_get still
 * waits for it. */
extern _Atomic uint32_t kosm_host_pipeline_test_hold_ms;
static _Atomic bool pq_quit;
static uint64_t pq_took;
static void *pq_result = (void *)1;

static void *
pq_main(void *arg)
{
   const uint64_t t0 = now_ns();
   pq_result = kosm_host_pipeline_get_unless(arg, &pq_quit);
   pq_took = now_ns() - t0;
   return NULL;
}

static int
test_pipeline_quit(void)
{
   start_helper(false);
   kosm_host_pipeline_test_hold_ms = 1500;
   struct kosm_create_render_pipeline rec;
   memset(&rec, 0, sizeof(rec));
   struct kosm_host_pipeline *pl = kosm_host_pipeline_render(H->pipelines, &rec, NULL, NULL);
   pthread_t t;
   if (pthread_create(&t, NULL, pq_main, pl))
      fail("no waiter thread");
   usleep(100000);
   const uint64_t q0 = now_ns();
   atomic_store(&pq_quit, true);
   pthread_join(t, NULL);
   const double after = (now_ns() - q0) / 1e6;
   printf("pipeline-quit: the waiter left %.1f ms after the refusal (%.1f ms in all), got %p\n",
          after, pq_took / 1e6, pq_result);
   if (pq_result || after > 100)
      fail("the wait for a build did not end at the refusal");
   const uint64_t t0 = now_ns();
   void *r = kosm_host_pipeline_get(pl);
   const double whole = (now_ns() - t0) / 1e6;
   printf("pipeline-quit: a plain get waited %.1f ms more for the build's end, got %p\n", whole, r);
   if (whole < 1000)
      fail("the build did not take its time (test broken)");
   kosm_host_pipeline_release(pl);
   kosm_host_pipeline_test_hold_ms = 0;
   kosm_host_stop(H);
   puts("PASS a wait for a pipeline build ends when its context is refused");
   return 0;
}
