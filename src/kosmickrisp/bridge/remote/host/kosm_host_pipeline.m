/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom helper: libraries, pipelines, the pipeline archive. See
 * kosm_host_pipeline.h and PROTOCOL.md section 8.
 *
 * Metal 4 except for logic operations. Two MTL4Compilers of our
 * own: the builder, which builds every pipeline asynchronously (many at once
 * in Metal's compiler service); and the archiver, whose
 * MTL4PipelineDataSetSerializer collects the archive to be: each pipeline the
 * builder made is built once more there, one at a time on a background queue
 * (it hits Metal's cache), because a serializer on a compiler with several
 * asynchronous builds in flight crashes inside Metal (macOS 27.2: 5
 * concurrent builds, SIGSEGV/SIGTRAP in MTLSchedulerRequest's XPC block; 1 or
 * 2 did not).
 *
 * Archives come in generations, files of the store: the folder named after
 * the archive path without its extension, and in it one folder for this
 * macOS build and GPU (an archive of another is of no use and is removed).
 * A generation's name is the SHA-256 of its bytes. All are opened at start, in
 * the background (builds wait for it), as the lookup archives of both
 * compilers: a file whose bytes do not hash to its name is removed unopened
 * (Metal crashes in newArchiveWithURL on some damaged files: random bytes, a
 * damaged header), and a file whose last open did not return (a marker beside
 * it) is removed too. Each idle flush writes one generation holding only
 * the pipelines none of the opened archives had (checked with MTL4Archive's
 * own lookup, which never compiles). A process that built nothing new
 * writes nothing.
 * A generation that serves a pipeline gets the time of that use; when the
 * store holds more than its cap (bytes, files) the least recently used go,
 * large ones first for the bytes, small ones for the files (store_victim()).
 * Their pipelines are built again once and land in a new generation.
 * Nothing here asks Metal to fail on an archive miss (crashes when
 * asynchronous).
 *
 * Needs ARC (-fobjc-arc); this tree's other .m files are built without it.
 */
#if !__has_feature(objc_arc)
#error "kosm_host_pipeline.m needs -fobjc-arc"
#endif

#include "kosm_host_pipeline.h"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#import <objc/runtime.h>

#include <mach/mach_time.h>
#include <pthread.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <unistd.h>

#define KOSM_PIPELINE_DEFAULT_ID  "com.ruxn.guesthouse.pvg-host"
#define KOSM_PIPELINE_ARCHIVE_NAME "kosm-pipelines.mtl4archive"
#define KOSM_PIPELINE_SAVE_DELAY_S 3
#define KOSM_PIPELINE_HURRY_MS 500
/* Each idle flush adds a generation. Allow many small bursts, but bound
 * startup and the number of Metal lookups per miss by default. A game with
 * ray tracing asks for hundreds of kernels of 1 to 30 MB. */
#define KOSM_PIPELINE_GENERATIONS 1024
#define KOSM_PIPELINE_STORE_MB    2048
/* A generation from this size on was expensive to build: size stands for
 * time (M6: 0.9 MB for 0.8 s, 3.8 MB for 8 s, 16 MB for 60 s and more). */
#define KOSM_PIPELINE_LARGE       (512ull << 10)
#define KOSM_PIPELINE_LIB_CACHE_MAX 1024u
#define KOSM_PIPELINE_LIB_CACHE_BYTES (512ull << 20) /* and no more than this of blobs */
#define KOSM_PIPELINE_ARCHIVE_QUEUE_MAX 128u
#define KOSM_PIPELINE_STORE_VERSION "1"
#define KOSM_PIPELINE_EXT         "mtl4archive"
/* Builds the queue keeps in Metal's compiler at once. The rest
 * wait in the queue, where a draw that needs one can still start it first
 * (kosm_host_pipeline_get): with every build handed over at once, a waited-for
 * one stood behind the whole burst at QoS utility (a cold CS2 load: about
 * 1,000 pipelines, against the kernel's 30 s fence limit). Enough to keep
 * the compiler service on every core: on the M5, 716 cold pipelines were
 * ready 3-6 % later at 32 than with no limit, 7-8 % at 12; the waited-for
 * last one 41-43 ms instead of 1.5-1.7 s. */
#ifndef KOSM_PIPELINE_IN_FLIGHT
#define KOSM_PIPELINE_IN_FLIGHT   32
#endif

/* A kernel in a library of this size takes from half a second to minutes
 * (kosm_host_pipeline_raise.h). */
#define KOSM_PIPELINE_LARGE_LIBRARY (256u << 10)

/* Test only (not in the header): the record has no vertex descriptor, since
 * KosmicKrisp fetches vertices in the shader; older AIR sets with [[stage_in]]
 * need one. Returns an MTLVertexDescriptor or nil. */
id (*kosm_host_pipeline_test_vertex_descriptor)(mtl_function_descriptor *vertex);
/* Set only by the fuzz harness: every build first sleeps this long (a
 * compile that takes its time). */
_Atomic uint32_t kosm_host_pipeline_test_hold_ms;
/* A burst that does not end is saved this often, and the archiver's queue keeps
 * large libraries of no more bytes than this. Only tests/waits.m changes them. */
_Atomic uint32_t kosm_host_pipeline_save_ms = 30000;
_Atomic uint64_t kosm_host_pipeline_archive_bytes = 256ull << 20;
/* Set only by tests/waits.m: each pipeline takes the archiver so much longer. */
_Atomic uint32_t kosm_host_pipeline_test_archive_ms;
/* Set only by tests/waits.m: a large kernel takes so much longer in the compiler. */
_Atomic uint32_t kosm_host_pipeline_test_large_ms;

enum { PL_QUEUED = 0, PL_BUILT = 1, PL_REFUSED = 2 };

/* Only the ring thread looks up and replaces entries. Keep library objects
 * alive for pointer identity, even after the guest releases its functions. */
#define KOSM_RECENT_RENDER 64
struct recent_render {
   struct kosm_create_render_pipeline state;
   id<MTLLibrary> vs_lib, fs_lib;
   NSString *vs_name, *fs_name;
   struct kosm_host_pipeline *pipeline;
   uint64_t used;
};

#define KOSM_RECENT_COMPUTE 16
struct recent_compute {
   id<MTLLibrary> library;
   NSString *name;
   uint32_t max_threads;
   struct kosm_host_pipeline *pipeline;
   uint64_t used;
};

/* Which builds are in Metal's compiler (kosm_host_pipeline_alone.h). */
struct compiler_gate {
   os_unfair_lock lock;
   uint32_t in;                              /* builds in the compiler */
   bool alone;                               /* one of them is alone */
   uint32_t bad;                             /* failed alone, not forgotten */
   uint64_t bad_ns;                          /* when the last was forgotten */
   NSMutableArray<dispatch_block_t> *again;  /* to be done alone */
   NSMutableArray<dispatch_block_t> *held;   /* wait until they are */
};

struct kosm_host_pipelines {
   id<MTLDevice> device;
   id<MTL4Compiler> compiler;    /* builder, no serializer */
   /* Owned exclusively by save_queue after opened completes. */
   id<MTL4Compiler> archiver;    /* nil when idle or no archive */
   id<MTL4PipelineDataSetSerializer> serializer; /* the archiver's */
   bool archiver_enabled;
   os_unfair_lock archives_lock;
   NSArray<id<MTL4Archive>> *archives;           /* active lookup window, newest first */
   NSArray<NSURL *> *archive_urls;               /* their files, parallel to archives */
   NSMutableArray<id<MTL4Archive>> *retired_archives; /* replaced during session, held until destroy */
   NSMutableSet<NSString *> *archive_used;       /* filenames touched on save_queue */
   MTL4CompilerTaskOptions *options;
   NSURL *url;                   /* the archive path */
   NSURL *store;                 /* the folder of this macOS build's and GPU's generations */
   NSURL *work;                  /* private names for Metal's reads and unfinished writes */
   uint64_t cap_bytes;
   uint64_t pinned_bytes;        /* private links, including retired generations */
   NSUInteger cap_files;
   NSUInteger pinned_files;      /* private links in work, including retired generations */
   dispatch_group_t opened;      /* left once the store is open */
   dispatch_queue_t queue;       /* builds, GUESTHOUSE_KOSM_BG_QOS */
   dispatch_queue_t soon;        /* builds a program is about to wait for, QoS user-initiated */
   dispatch_queue_t urgent;      /* builds a waiter started, QoS user-initiated */
   /* large kernels nobody waits for yet (kosm_host_pipeline_raise.h) */
   dispatch_queue_t large;       /* a thread each, GUESTHOUSE_KOSM_BG_QOS */
   os_unfair_lock large_lock;
   uint32_t large_most, large_in; /* places, and those taken; most is 0 where nothing is to be raised */
   NSMutableArray<NSValue *> *large_held; /* pipelines that wait for a place */
   dispatch_semaphore_t slots;   /* builds of the queue in Metal's compiler */
   dispatch_queue_t save_queue;  /* archiver builds and saves, QoS background */
   dispatch_block_t delayed_save, timed_save; /* owned and cancelled on save_queue */
   _Atomic uint32_t hurries;     /* saves queued as the helper ends */
   _Atomic uint64_t hurry_ns;    /* until when the archiver goes on before them */
   dispatch_group_t inflight;    /* builds, archiver work and the stats timer */
   _Atomic uint32_t archive_pending;
   _Atomic uint64_t archive_bytes; /* of the large libraries among them */
   uint32_t archive_queue_max;
   os_unfair_lock lib_lock;
   NSMutableDictionary<NSData *, id<MTLLibrary>> *libraries;
   NSMutableOrderedSet<NSData *> *libraries_lru;
   NSMutableDictionary<NSData *, NSNumber *> *library_sizes; /* the blobs' bytes */
   uint64_t library_bytes;       /* their sum */
   NSUInteger lib_cache_max;
   os_unfair_lock recent_lock;
   struct recent_render *recent;
   unsigned recent_cap;
   uint64_t recent_clock;
   struct recent_compute *compute;
   unsigned compute_cap;
   uint64_t compute_clock;
   struct compiler_gate gate;
   _Atomic uint64_t dirty;       /* builds since the last save */
   _Atomic uint64_t generation;  /* bumps at each build end, for the save delay */
   _Atomic int pending;          /* builds and archiver builds not ended */
   _Atomic uint64_t *builds;     /* kosm_host_pipelines_count(), or NULL */
   struct {
      _Atomic uint64_t libraries, library_hits, library_refused, queued,
         built, refused, waits, wait_ns, wait_max_ns, saves, archive_bytes,
         hurried, build_ns, build_max_ns, archive_hits, archived, render_hits, compute_hits, again, raised, soon, saves_failed;
   } st;
   uint64_t archive_open_ns;
   dispatch_source_t reporter;   /* GUESTHOUSE_KOSM_STATS_MS: a line of the counters */
   FILE *dump;                   /* GUESTHOUSE_KOSM_PIPELINE_DUMP: what was asked for */
   NSString *dump_dir;
   os_unfair_lock dump_lock;
};

struct kosm_host_pipeline {
   _Atomic int refs;
   _Atomic int state;
   void *object;                  /* +1, CFBridgingRetain'd */
   dispatch_group_t done;
   struct kosm_host_pipelines *owner;
   /* the build is started once, by the queue or by a waiter */
   _Atomic int started;
   bool slot;                     /* it holds one of the queue's slots */
   dispatch_block_t start;        /* hands the build to Metal's compiler */
   dispatch_block_t build;        /* what it handed over last */
   bool alone;                    /* it is built, or will be, with nothing beside it */
   uint64_t large_bytes;          /* of its library, if that is large */
   bool renamed;                  /* its functions have names of the moment: not for the archive */
   bool test_lost;                /* the harness: as if there were none */
   bool placed;                   /* it has one of the places of large kernels */
   /* under the owner's large_lock */
   dispatch_block_t held;         /* starts it, while it waits for a place */
   uint32_t waiters;              /* programs that wait for it */
   bool building;                 /* `builder` is in Metal's compiler with it */
   pthread_t builder;
   pthread_override_t raised;     /* what the waiter lent it */
   uint64_t start_ns;             /* when it was handed over */
   uint32_t max_threads;          /* compute: maxTotalThreadsPerThreadgroup */
   bool multi;                    /* built for indirect command buffers */
   bool rasterizes;               /* render: built with rasterization */
   /* classic mesh: threads a group at most, and a multiple of this; 0: any */
   uint32_t object_most, object_step, mesh_most, mesh_step;
};

static uint64_t
now_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static void
max_store(_Atomic uint64_t *a, uint64_t v)
{
   uint64_t o = atomic_load_explicit(a, memory_order_relaxed);
   while (o < v && !atomic_compare_exchange_weak(a, &o, v))
      ;
}

static uint64_t
file_size(NSURL *url)
{
   struct stat st;
   return stat(url.fileSystemRepresentation, &st) == 0 ? (uint64_t)st.st_size : 0;
}

static NSURL *
archive_url(const char *path)
{
   if (!path)
      path = getenv("GUESTHOUSE_KOSM_ARCHIVE");
   if (path)
      return path[0] ? [NSURL fileURLWithPath:@(path)] : nil;
   NSString *ident = [NSBundle mainBundle].bundleIdentifier ?: @KOSM_PIPELINE_DEFAULT_ID;
   NSURL *caches = [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory
                                                          inDomains:NSUserDomainMask].firstObject;
   NSURL *dir = [caches URLByAppendingPathComponent:ident isDirectory:YES];
   [[NSFileManager defaultManager] createDirectoryAtURL:dir withIntermediateDirectories:YES
                                             attributes:nil error:nil];
   return [dir URLByAppendingPathComponent:@KOSM_PIPELINE_ARCHIVE_NAME];
}

/* The store's folder: <archive path without extension>/<macOS build>-<GPU>-<version>. */
static NSURL *
store_url(struct kosm_host_pipelines *p)
{
   char build[64] = "os";
   size_t n = sizeof(build);
   sysctlbyname("kern.osversion", build, &n, NULL, 0);
   NSString *gpu = p->device.architecture.name ?: @"gpu";
   NSString *key = [NSString stringWithFormat:@"%s-%@-" KOSM_PIPELINE_STORE_VERSION, build, gpu];
   key = [[key componentsSeparatedByCharactersInSet:[NSCharacterSet characterSetWithCharactersInString:@"/: "]]
      componentsJoinedByString:@"_"];
   NSURL *root = [p->url.URLByDeletingLastPathComponent
      URLByAppendingPathComponent:p->url.lastPathComponent.stringByDeletingPathExtension isDirectory:YES];
   return [root URLByAppendingPathComponent:key isDirectory:YES];
}

/* SHA-256 of a file's bytes as the store names it; nil if it cannot be read. */
static NSString *
file_hash(NSURL *url)
{
   NSData *d = [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:nil];
   if (!d)
      return nil;
   uint8_t h[CC_SHA256_DIGEST_LENGTH];
   CC_SHA256_CTX c;
   CC_SHA256_Init(&c);
   for (NSUInteger at = 0, n; at < d.length; at += n) {
      n = MIN(d.length - at, (NSUInteger)1 << 30);
      CC_SHA256_Update(&c, (const uint8_t *)d.bytes + at, (CC_LONG)n);
   }
   CC_SHA256_Final(h, &c);
   NSMutableString *s = [NSMutableString stringWithCapacity:32];
   for (int i = 0; i < 16; i++)
      [s appendFormat:@"%02x", h[i]];
   return s;
}

struct store_entry {
   NSUInteger idx;
   double mtime;
};

static int
store_entry_newest_first(const void *a, const void *b)
{
   const struct store_entry *x = a, *y = b;
   return (y->mtime > x->mtime) - (y->mtime < x->mtime);
}

static double
file_mtime(NSURL *url)
{
   struct stat st;
   if (stat(url.fileSystemRepresentation, &st) != 0)
      return -1e30;
   return (double)st.st_mtimespec.tv_sec + (double)st.st_mtimespec.tv_nsec * 1e-9;
}

/* The store's generations, most recently used first; what is not a
 * generation (a write that never ended, a marker without its file) goes.
 * Stats each file once (O(N)) rather than inside the sort comparator. */
static NSMutableArray<NSURL *> *
store_files(struct kosm_host_pipelines *p)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   NSArray<NSURL *> *all = [fm contentsOfDirectoryAtURL:p->store includingPropertiesForKeys:nil options:0 error:nil];
   NSMutableArray<NSURL *> *raw = [NSMutableArray arrayWithCapacity:all.count];
   struct store_entry *entries = all.count ? calloc(all.count, sizeof(*entries)) : NULL;
   const double cutoff = (double)time(NULL) - 3600.0;
   size_t n = 0;
   for (NSURL *u in all) {
      if ([u.pathExtension isEqual:@KOSM_PIPELINE_EXT]) {
         if (entries)
            entries[n] = (struct store_entry){raw.count, file_mtime(u)};
         [raw addObject:u];
         n++;
      } else if ([u.pathExtension isEqual:@"opening"] ? ![fm fileExistsAtPath:u.path.stringByDeletingPathExtension]
                                                      : file_mtime(u) < cutoff) {
         [fm removeItemAtURL:u error:nil];
      }
   }
   if (entries && n > 1)
      qsort(entries, n, sizeof(*entries), store_entry_newest_first);
   NSMutableArray<NSURL *> *files = [NSMutableArray arrayWithCapacity:n];
   for (size_t i = 0; i < n; i++)
      [files addObject:raw[entries ? entries[i].idx : i]];
   free(entries);
   return files;
}

/* Which file goes when the store is over a cap, by their sizes, most
 * recently used first. `own` is the size of one more that stays, or 0.
 * Too many files: the least recently used small one, since many of those cost
 * less to build again than one large one. Too many bytes: the least recently
 * used large one, since the small ones would all go for little room.
 * But the kind that is spared so has only a share: small ones a quarter of
 * the bytes, large ones three quarters of the files. Beyond it the least
 * recently used of all goes, so that none stays for good unused. */
static NSUInteger
store_victim(struct kosm_host_pipelines *p, NSArray<NSNumber *> *sizes, uint64_t own, bool bytes)
{
   NSUInteger last[2] = {0, 0}, count[2] = {0, 0};
   const bool own_small = own && own < KOSM_PIPELINE_LARGE;
   uint64_t small_bytes = own_small ? own : 0;
   count[0] = own_small;
   for (NSUInteger i = 0; i < sizes.count; i++) {
      const uint64_t n = sizes[i].unsignedLongLongValue;
      const bool large = n >= KOSM_PIPELINE_LARGE;
      last[large] = i;
      count[large]++;
      small_bytes += large ? 0 : n;
   }
   if (bytes ? count[1] > 0 && small_bytes <= p->cap_bytes / 4
             : count[0] > (own_small ? 1 : 0) && count[0] > p->cap_files / 4)
      return last[bytes];
   return sizes.count - 1;
}

/* Removes generations beyond the caps, never `keep` (this process's own).
 * Returns the kept generations, newest first. */
static NSMutableArray<NSURL *> *
store_trim(struct kosm_host_pipelines *p, NSURL *keep)
{
   uint64_t bytes = 0;
   const uint64_t own = keep ? file_size(keep) : 0;
   const uint64_t cap_bytes = own < p->cap_bytes ? p->cap_bytes - own : 0;
   const NSUInteger cap_files = p->cap_files - (keep ? 1 : 0);
   NSMutableArray<NSURL *> *kept = store_files(p);
   NSMutableArray<NSNumber *> *sizes = [NSMutableArray arrayWithCapacity:kept.count];
   for (NSUInteger i = 0; i < kept.count;) {
      if (keep && [kept[i].lastPathComponent isEqual:keep.lastPathComponent]) {
         [kept removeObjectAtIndex:i];
         continue;
      }
      const uint64_t n = file_size(kept[i++]);
      [sizes addObject:@(n)];
      bytes += n;
   }
   while (kept.count > cap_files || bytes > cap_bytes) {
      /* the files first: that may be enough for the bytes */
      const bool full = kept.count <= cap_files;
      const NSUInteger i = store_victim(p, sizes, own, full);
      fprintf(stderr, "kosm: pipeline archive %s leaves the store (%s cap)\n",
              kept[i].lastPathComponent.UTF8String, full ? "byte" : "file");
      [[NSFileManager defaultManager] removeItemAtURL:kept[i] error:nil];
      bytes -= sizes[i].unsignedLongLongValue;
      [kept removeObjectAtIndex:i];
      [sizes removeObjectAtIndex:i];
   }
   if (keep)
      p->st.archive_bytes = bytes + own;
   return kept;
}

/* Archives of the layout before the store (ARCHIVE and ARCHIVE.<n> beside
 * it) move into it under their hashes. */
static void
store_adopt(struct kosm_host_pipelines *p)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   NSString *base = p->url.lastPathComponent;
   for (NSURL *u in [fm contentsOfDirectoryAtURL:p->url.URLByDeletingLastPathComponent
                      includingPropertiesForKeys:nil options:0 error:nil]) {
      NSString *n = u.lastPathComponent;
      BOOL dir = NO;
      if (!([n isEqual:base] || [n hasPrefix:[base stringByAppendingString:@"."]]) ||
          ![fm fileExistsAtPath:u.path isDirectory:&dir] || dir)
         continue;
      NSString *h = [n hasSuffix:@".new"] ? nil : file_hash(u);
      NSURL *to = h ? [p->store URLByAppendingPathComponent:[h stringByAppendingPathExtension:@KOSM_PIPELINE_EXT]] : nil;
      if (!to || ![fm moveItemAtURL:u toURL:to error:nil])
         [fm removeItemAtURL:u error:nil];
   }
}

/* Metal reopens archives by path when compiling, and creates a .metallib
 * beside its output while serializing. Neither path may disappear under it.
 * Stay on the store's volume for link and rename, but outside the directory
 * that other helpers trim or replace. A killed helper can leave links behind. */
static NSURL *
store_work_dir(NSURL *root)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   NSString *name = [NSString stringWithFormat:@".%@.work", root.lastPathComponent];
   NSURL *base = [root.URLByDeletingLastPathComponent URLByAppendingPathComponent:name isDirectory:YES];
   if (![fm createDirectoryAtURL:base withIntermediateDirectories:YES attributes:nil error:nil])
      return nil;
   for (NSURL *dir in [fm contentsOfDirectoryAtURL:base includingPropertiesForKeys:nil options:0 error:nil]) {
      NSString *owner = dir.lastPathComponent.stringByDeletingPathExtension;
      pid_t pid = owner.intValue;
      if (pid > 0 && [owner isEqual:@(pid).stringValue] &&
          [[NSUUID alloc] initWithUUIDString:dir.pathExtension] &&
          kill(pid, 0) < 0 && errno == ESRCH)
         [fm removeItemAtURL:dir error:nil];
   }
   NSString *session = [NSString stringWithFormat:@"%d.%@", getpid(), NSUUID.UUID.UUIDString];
   NSURL *dir = [base URLByAppendingPathComponent:session isDirectory:YES];
   return mkdir(dir.fileSystemRepresentation, 0700) == 0 ? dir : nil;
}

/* Opens the store: runs once, in the background, before the first build. */
static void
store_open(struct kosm_host_pipelines *p)
{
   NSFileManager *fm = [NSFileManager defaultManager];
   uint64_t t0 = now_ns(), bytes = 0;
   NSURL *root = p->store.URLByDeletingLastPathComponent;
   if ([fm createDirectoryAtURL:p->store withIntermediateDirectories:YES attributes:nil error:nil])
      p->work = store_work_dir(root);
   if (!p->work) {
      fprintf(stderr, "kosm: cannot prepare %s: no pipeline archive\n", p->store.path.UTF8String);
      p->archiver_enabled = false;
      p->archiver = nil;
      p->serializer = nil;
      return;
   }
   /* another macOS build's or GPU's archives */
   for (NSURL *u in [fm contentsOfDirectoryAtURL:root includingPropertiesForKeys:nil options:0 error:nil])
      if (![u.lastPathComponent isEqual:p->store.lastPathComponent])
         [fm removeItemAtURL:u error:nil];
   store_adopt(p);
   NSArray<NSURL *> *files = store_trim(p, nil);
   const size_t nfiles = files.count;
   void **pins = nfiles ? calloc(nfiles, sizeof(void *)) : NULL;
   uint64_t *sizes = nfiles ? calloc(nfiles, sizeof(uint64_t)) : NULL;
   if (nfiles && (!pins || !sizes)) {
      free(pins);
      free(sizes);
      return;
   }

   /* Pin and verify SHA-256 across generations in parallel so large multi-file
    * stores open quickly without relaxing the corruption checks. Opening-marker
    * ownership is claimed atomically in the serial open pass below. */
   if (nfiles) {
      dispatch_apply(nfiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
         @autoreleasepool {
            NSURL *u = files[i];
            const char *name = u.lastPathComponent.UTF8String;
            /* Pin before hashing. If eviction won the race, this is a cache miss.
             * Never pass a shared path to Metal, even when linking is unavailable. */
            NSURL *pin = [p->work URLByAppendingPathComponent:u.lastPathComponent];
            if (link(u.fileSystemRepresentation, pin.fileSystemRepresentation) != 0)
               return;
            if (![file_hash(pin) isEqual:u.lastPathComponent.stringByDeletingPathExtension]) {
               fprintf(stderr, "kosm: pipeline archive %s removed: its bytes are not what was written\n", name);
               unlink(pin.fileSystemRepresentation);
               unlink(u.fileSystemRepresentation);
               return;
            }
            sizes[i] = file_size(pin);
            pins[i] = (__bridge_retained void *)pin;
         }
      });
   }

   NSMutableArray<id<MTL4Archive>> *out = [NSMutableArray arrayWithCapacity:nfiles];
   NSMutableArray<NSURL *> *urls = [NSMutableArray arrayWithCapacity:nfiles];
   for (size_t i = 0; i < nfiles; i++) {
      if (!pins[i])
         continue;
      NSURL *u = files[i];
      NSURL *pin = (__bridge_transfer NSURL *)pins[i];
      const char *name = u.lastPathComponent.UTF8String;
      /* Atomically claim the .opening crash marker before calling Metal.
       * If another process still owns it, skip; if its owner died, remove the
       * generation and its stale marker. */
      NSURL *marker = [u URLByAppendingPathExtension:@"opening"];
      const char *mpath = marker.fileSystemRepresentation;
      int mfd = open(mpath, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
      if (mfd < 0) {
         if (errno == EEXIST) {
            NSString *by = [NSString stringWithContentsOfURL:marker encoding:NSUTF8StringEncoding error:nil];
            if (by && by.intValue > 0 && by.intValue != getpid() &&
                (kill(by.intValue, 0) == 0 || errno != ESRCH)) {
               unlink(pin.fileSystemRepresentation);
               continue;
            }
            fprintf(stderr, "kosm: pipeline archive %s removed: its last open did not return\n", name);
            unlink(pin.fileSystemRepresentation);
            unlink(u.fileSystemRepresentation);
            unlink(mpath);
         } else {
            unlink(pin.fileSystemRepresentation);
         }
         continue;
      }
      char pidbuf[32];
      int pidlen = snprintf(pidbuf, sizeof(pidbuf), "%d", getpid());
      if (pidlen > 0)
         (void)write(mfd, pidbuf, (size_t)pidlen);
      close(mfd);
      NSError *err = nil;
      id<MTL4Archive> a = [p->device newArchiveWithURL:pin error:&err];
      unlink(mpath);
      if (!a) {
         fprintf(stderr, "kosm: pipeline archive %s removed: %s\n", name, err.localizedDescription.UTF8String);
         unlink(pin.fileSystemRepresentation);
         unlink(u.fileSystemRepresentation);
         continue;
      }
      [out addObject:a];
      [urls addObject:pin]; /* utimes on the link updates the shared generation too */
      bytes += sizes[i];
   }
   free(pins);
   free(sizes);
   os_unfair_lock_lock(&p->archives_lock);
   p->archive_urls = [urls copy];
   p->archives = [out copy];
   p->pinned_bytes = bytes;
   p->pinned_files = out.count;
   if (out.count) {
      MTL4CompilerTaskOptions *opts = [MTL4CompilerTaskOptions new];
      opts.lookupArchives = p->archives;
      p->options = opts;
   }
   os_unfair_lock_unlock(&p->archives_lock);
   p->archive_open_ns = now_ns() - t0;
   p->st.archive_bytes = bytes;
   fprintf(stderr, "kosm: pipeline store %s: %lu archives, %llu bytes, open after %.1f ms\n", p->store.path.UTF8String,
           (unsigned long)out.count, (unsigned long long)bytes, p->archive_open_ns / 1e6);
}

static MTL4CompilerTaskOptions *
copy_options(struct kosm_host_pipelines *p)
{
   os_unfair_lock_lock(&p->archives_lock);
   MTL4CompilerTaskOptions *opts = p->options;
   os_unfair_lock_unlock(&p->archives_lock);
   return opts;
}

/* Must only run on save_queue (or during create()). */
static bool
ensure_archiver_locked(struct kosm_host_pipelines *p)
{
   if (p->archiver && p->serializer)
      return true;
   p->archiver = nil;
   p->serializer = nil;
   /* Binaries only: with descriptors too, serializeAsArchiveAndFlushToURL
    * fails (no error given). */
   MTL4PipelineDataSetSerializerDescriptor *sd = [MTL4PipelineDataSetSerializerDescriptor new];
   sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
   p->serializer = [p->device newPipelineDataSetSerializerWithDescriptor:sd];
   if (!p->serializer)
      return false;
   MTL4CompilerDescriptor *ad = [MTL4CompilerDescriptor new];
   ad.label = @"kosm archiver";
   ad.pipelineDataSetSerializer = p->serializer;
   NSError *err = nil;
   p->archiver = [p->device newCompilerWithDescriptor:ad error:&err];
   if (!p->archiver) {
      fprintf(stderr, "kosm: no archiver: %s\n", err.localizedDescription.UTF8String);
      p->serializer = nil;
      return false;
   }
   return true;
}

static void
release_archiver_locked(struct kosm_host_pipelines *p)
{
   p->archiver = nil;
   p->serializer = nil;
}

/* Private pins in p->work stay alive until destroy because Metal may reopen
 * an archive by path. Give steady-state sessions bounded headroom (up to 2x
 * the public store caps) so newly flushed generations can still attach even
 * when startup already opened a full store, while lookupArchives stays bounded
 * at cap_files. Runs on save_queue. */
static bool
pin_budget_allows(struct kosm_host_pipelines *p, uint64_t bytes)
{
   NSUInteger max_files = p->cap_files <= NSUIntegerMax / 2 ? p->cap_files * 2 : NSUIntegerMax;
   uint64_t max_bytes = p->cap_bytes <= UINT64_MAX / 2 ? p->cap_bytes * 2 : UINT64_MAX;
   if (p->pinned_files >= max_files)
      return false;
   if (p->pinned_bytes > max_bytes || bytes > max_bytes - p->pinned_bytes)
      return false;
   return true;
}

static void
attach_generation_locked(struct kosm_host_pipelines *p, NSURL *to, uint64_t bytes)
{
   if (!to || !p->work)
      return;
   os_unfair_lock_lock(&p->archives_lock);
   bool ok = pin_budget_allows(p, bytes);
   os_unfair_lock_unlock(&p->archives_lock);
   if (!ok)
      return;

   NSURL *pin = [p->work URLByAppendingPathComponent:to.lastPathComponent];
   if (link(to.fileSystemRepresentation, pin.fileSystemRepresentation) != 0)
      return;
   NSError *err = nil;
   id<MTL4Archive> a = [p->device newArchiveWithURL:pin error:&err];
   if (!a) {
      unlink(pin.fileSystemRepresentation);
      return;
   }
   /* Only save_queue mutates archives after store_open has completed. Insert
    * newest-first and retire a lookup entry once at cap_files, by the store's
    * rule, so Metal's lookupArchives stays bounded while in-session flushes
    * still hit. */
   NSMutableArray<id<MTL4Archive>> *na =
      p->archives ? [p->archives mutableCopy] : [NSMutableArray arrayWithCapacity:1];
   NSMutableArray<NSURL *> *nu =
      p->archive_urls ? [p->archive_urls mutableCopy] : [NSMutableArray arrayWithCapacity:1];
   if (na.count >= p->cap_files) {
      NSMutableArray<NSNumber *> *sizes = [NSMutableArray arrayWithCapacity:nu.count];
      for (NSURL *u in nu)
         [sizes addObject:@(file_size(u))];
      while (na.count && na.count >= p->cap_files) {
         NSUInteger i = store_victim(p, sizes, bytes, false);
         [p->retired_archives addObject:na[i]];
         [na removeObjectAtIndex:i];
         [nu removeObjectAtIndex:i];
         [sizes removeObjectAtIndex:i];
      }
   }
   [na insertObject:a atIndex:0];
   [nu insertObject:pin atIndex:0];
   MTL4CompilerTaskOptions *opts = [MTL4CompilerTaskOptions new];
   opts.lookupArchives = na;
   os_unfair_lock_lock(&p->archives_lock);
   p->archives = [na copy];
   p->archive_urls = [nu copy];
   p->pinned_bytes += bytes;
   p->pinned_files += 1;
   p->options = opts;
   os_unfair_lock_unlock(&p->archives_lock);
}

/* Runs on the serial save_queue. */
static bool
in_archives(struct kosm_host_pipelines *p, MTL4PipelineDescriptor *d, bool compute)
{
   os_unfair_lock_lock(&p->archives_lock);
   NSArray<id<MTL4Archive>> *archives = p->archives;
   NSArray<NSURL *> *urls = p->archive_urls;
   os_unfair_lock_unlock(&p->archives_lock);

   NSUInteger i = 0;
   for (id<MTL4Archive> a in archives) {
      id o = compute ? (id)[a newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d error:nil]
                     : (id)[a newRenderPipelineStateWithDescriptor:d error:nil];
      if (o) {
         NSString *name = urls[i].lastPathComponent;
         if (name && ![p->archive_used containsObject:name]) {
            [p->archive_used addObject:name];
            utimes(urls[i].fileSystemRepresentation, NULL);
         }
         return true;
      }
      i++;
   }
   return false;
}

/* GUESTHOUSE_KOSM_STATS_MS: every so many ms one line of the counters on
 * stderr, while they move (beside the helper's own stats line). */
static void
report_start(struct kosm_host_pipelines *p)
{
   const char *e = getenv("GUESTHOUSE_KOSM_STATS_MS");
   uint64_t ms = e ? strtoull(e, NULL, 10) : 0;
   if (!ms)
      return;
   p->reporter = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
      dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
   dispatch_source_set_timer(p->reporter, dispatch_time(DISPATCH_TIME_NOW, ms * NSEC_PER_MSEC),
                             ms * NSEC_PER_MSEC, ms * NSEC_PER_MSEC / 10);
   __block uint64_t last = 0;
   dispatch_source_set_event_handler(p->reporter, ^{
      uint64_t moved = p->st.queued + p->st.built + p->st.refused + p->st.waits + p->st.libraries +
                       p->st.library_hits + p->st.archive_hits + p->st.archived + p->st.saves +
                       p->st.render_hits + p->st.compute_hits;
      if (moved == last)
         return;
      last = moved;
      fprintf(stderr,
              "kosm pipelines unix=%.3f libraries %llu library_hits %llu queued %llu built %llu refused %llu "
              "build_ms %.1f build_max_ms %.1f waits %llu hurried %llu raised %llu wait_ms %.1f wait_max_ms %.1f "
              "in_archive %llu archived %llu saves %llu archive_bytes %llu render_hits %llu compute_hits %llu\n",
              clock_gettime_nsec_np(CLOCK_REALTIME) / 1e9, (unsigned long long)p->st.libraries,
              (unsigned long long)p->st.library_hits, (unsigned long long)p->st.queued,
              (unsigned long long)p->st.built, (unsigned long long)p->st.refused, p->st.build_ns / 1e6,
              p->st.build_max_ns / 1e6, (unsigned long long)p->st.waits, (unsigned long long)p->st.hurried,
              (unsigned long long)p->st.raised,
              p->st.wait_ns / 1e6, p->st.wait_max_ns / 1e6, (unsigned long long)p->st.archive_hits,
              (unsigned long long)p->st.archived, (unsigned long long)p->st.saves,
              (unsigned long long)p->st.archive_bytes, (unsigned long long)p->st.render_hits,
              (unsigned long long)p->st.compute_hits);
   });
   /* Cancellation is asynchronous. A running event handler still reads p. */
   dispatch_group_t group = p->inflight;
   dispatch_group_enter(group);
   dispatch_source_set_cancel_handler(p->reporter, ^{
      dispatch_group_leave(group);
   });
   dispatch_resume(p->reporter);
}

/* GUESTHOUSE_KOSM_PIPELINE_DUMP=DIR (debugging): every library's bytes as
 * DIR/lib-<key>.bin and one line a library and a pipeline in
 * DIR/pipelines-<pid>.txt, enough to ask for the same again without a guest. */
static char dump_key_tag;

static void
dump_start(struct kosm_host_pipelines *p)
{
   const char *dir = getenv("GUESTHOUSE_KOSM_PIPELINE_DUMP");
   if (!dir || !dir[0])
      return;
   p->dump_dir = @(dir);
   [[NSFileManager defaultManager] createDirectoryAtPath:p->dump_dir withIntermediateDirectories:YES
                                              attributes:nil error:nil];
   p->dump = fopen([NSString stringWithFormat:@"%@/pipelines-%d.txt", p->dump_dir, getpid()].UTF8String, "a");
   p->dump_lock = OS_UNFAIR_LOCK_INIT;
}

static NSString *
hex(const void *bytes, size_t n)
{
   NSMutableString *s = [NSMutableString stringWithCapacity:n * 2];
   for (size_t i = 0; i < n; i++)
      [s appendFormat:@"%02x", ((const uint8_t *)bytes)[i]];
   return s;
}

static void
dump_line(struct kosm_host_pipelines *p, NSString *line)
{
   os_unfair_lock_lock(&p->dump_lock);
   fprintf(p->dump, "%.3f %s\n", now_ns() / 1e6, line.UTF8String);
   fflush(p->dump);
   os_unfair_lock_unlock(&p->dump_lock);
}

/* "<library key> <name>" of a function descriptor, "- -" for none */
static NSString *
dump_function(MTL4FunctionDescriptor *f)
{
   if (![f isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return @"- -";
   MTL4LibraryFunctionDescriptor *l = (MTL4LibraryFunctionDescriptor *)f;
   NSData *k = l.library ? objc_getAssociatedObject(l.library, &dump_key_tag) : nil;
   return [NSString stringWithFormat:@"%@ %@", k ? hex(k.bytes, k.length) : @"-", l.name ?: @"-"];
}

static uint64_t
archive_limit(const char *name, uint64_t fallback, uint64_t max)
{
   const char *s = getenv(name);
   if (!s || *s < '0' || *s > '9')
      return fallback;
   char *end;
   errno = 0;
   uint64_t n = strtoull(s, &end, 10);
   return !errno && !*end && n <= max ? n : fallback;
}

static uint32_t
pipeline_host_pcores(void)
{
   static _Atomic uint32_t cached;
   uint32_t n = atomic_load_explicit(&cached, memory_order_relaxed);
   if (n)
      return n;
   int total = 0;
   int nlevels = 0;
   size_t len = sizeof(nlevels);
   if (sysctlbyname("hw.nperflevels", &nlevels, &len, NULL, 0) == 0 && nlevels > 0) {
      if (nlevels > 4)
         nlevels = 4;
      for (int i = 0; i < nlevels; i++) {
         char key[40], name[32] = "";
         size_t nlen = sizeof(name) - 1;
         snprintf(key, sizeof(key), "hw.perflevel%d.name", i);
         if (sysctlbyname(key, name, &nlen, NULL, 0) == 0 &&
             strcmp(name, "Efficiency") == 0)
            continue;
         int cnt = 0;
         size_t clen = sizeof(cnt);
         snprintf(key, sizeof(key), "hw.perflevel%d.physicalcpu", i);
         if (sysctlbyname(key, &cnt, &clen, NULL, 0) == 0 && cnt > 0)
            total += cnt;
      }
   }
   if (total <= 0) {
      len = sizeof(total);
      if (sysctlbyname("hw.perflevel0.physicalcpu", &total, &len, NULL, 0) != 0 || total <= 0) {
         total = 0;
         len = sizeof(total);
         if (sysctlbyname("hw.ncpu", &total, &len, NULL, 0) != 0 || total <= 0)
            total = 1;
      }
   }
   n = (uint32_t)total;
   atomic_store_explicit(&cached, n, memory_order_relaxed);
   return n;
}

static dispatch_qos_class_t
pipeline_bg_qos(void)
{
   const char *v = getenv("GUESTHOUSE_KOSM_BG_QOS");
   if (!v || !*v)
      return pipeline_host_pcores() >= 8 ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY;
   if (strcmp(v, "background") == 0)
      return QOS_CLASS_BACKGROUND;
   if (strcmp(v, "default") == 0)
      return QOS_CLASS_DEFAULT;
   if (strcmp(v, "initiated") == 0)
      return QOS_CLASS_USER_INITIATED;
   if (strcmp(v, "utility") == 0)
      return QOS_CLASS_UTILITY;
   return pipeline_host_pcores() >= 8 ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY;
}

struct kosm_host_pipelines *
kosm_host_pipelines_create(mtl_device *device, const char *archive_path)
{
   @autoreleasepool {
      struct kosm_host_pipelines *p = calloc(1, sizeof(*p));
      p->device = (__bridge id<MTLDevice>)device;
      p->url = archive_url(archive_path);
      p->archives_lock = OS_UNFAIR_LOCK_INIT;
      p->lib_lock = OS_UNFAIR_LOCK_INIT;
      p->recent_lock = OS_UNFAIR_LOCK_INIT;
      p->libraries = [NSMutableDictionary dictionary];
      p->libraries_lru = [NSMutableOrderedSet orderedSet];
      p->library_sizes = [NSMutableDictionary dictionary];
      p->lib_cache_max = KOSM_PIPELINE_LIB_CACHE_MAX;
      const char *lib_max = getenv("GUESTHOUSE_KOSM_LIB_CACHE_MAX");
      if (lib_max && *lib_max) {
         char *end = NULL;
         errno = 0;
         unsigned long val = strtoul(lib_max, &end, 10);
         if (errno == 0 && end != lib_max && *end == '\0')
            p->lib_cache_max = (NSUInteger)val;
      }
      p->archive_queue_max = KOSM_PIPELINE_ARCHIVE_QUEUE_MAX;
      const char *q_max = getenv("GUESTHOUSE_KOSM_ARCHIVE_QUEUE_MAX");
      if (q_max && *q_max) {
         char *end = NULL;
         errno = 0;
         unsigned long val = strtoul(q_max, &end, 10);
         if (errno == 0 && end != q_max && *end == '\0')
            p->archive_queue_max = (uint32_t)(val > 4096ul ? 4096ul : val);
      }
      p->inflight = dispatch_group_create();
      p->queue = dispatch_queue_create("kosm.pipelines",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, pipeline_bg_qos(), 0));
      p->soon = dispatch_queue_create("kosm.pipelines.soon",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
      p->urgent = dispatch_queue_create("kosm.pipelines.urgent",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INITIATED, 0));
      const uint32_t pcores = pipeline_host_pcores();
      long in_flight = KOSM_PIPELINE_IN_FLIGHT;
      if (pcores >= 16 && in_flight < 64)
         in_flight = 64;
      else if (pcores >= 8 && in_flight < 48)
         in_flight = 48;
      p->slots = dispatch_semaphore_create(in_flight);
      p->large_lock = OS_UNFAIR_LOCK_INIT;
      p->large_most = pipeline_bg_qos() < QOS_CLASS_USER_INITIATED ? MIN(MAX(pcores, 4u), 16u) : 0;
      p->large_held = [NSMutableArray array];
      p->large = dispatch_queue_create("kosm.pipelines.large",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, pipeline_bg_qos(), 0));
      p->gate.lock = OS_UNFAIR_LOCK_INIT;
      p->gate.again = [NSMutableArray new];
      p->gate.held = [NSMutableArray new];
      p->save_queue = dispatch_queue_create("kosm.pipelines.save",
         dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0));
      p->opened = dispatch_group_create();
      uint64_t mb = archive_limit("GUESTHOUSE_KOSM_ARCHIVE_MB", 0, UINT64_MAX >> 20);
      p->cap_bytes = (mb ? mb : KOSM_PIPELINE_STORE_MB) << 20;
      p->cap_files = archive_limit("GUESTHOUSE_KOSM_ARCHIVE_FILES",
                                   KOSM_PIPELINE_GENERATIONS, NSUIntegerMax);
      if (!p->cap_files)
         p->cap_files = NSUIntegerMax; /* explicit 0: enforce only the byte budget */

      NSError *err = nil;
      MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
      cd.label = @"kosm";
      if (p->url && ensure_archiver_locked(p))
         p->archiver_enabled = true;
      p->compiler = [p->device newCompilerWithDescriptor:cd error:&err];
      if (!p->compiler) {
         fprintf(stderr, "kosm: no MTL4Compiler: %s\n", err.localizedDescription.UTF8String);
         free(p);
         return NULL;
      }
      p->options = [MTL4CompilerTaskOptions new];
      if (p->url) {
         p->archive_used = [NSMutableSet set];
         p->retired_archives = [NSMutableArray array];
         /* The store opens in the background (hashing its files takes a
          * moment); every build waits for it. */
         p->store = store_url(p);
         dispatch_group_async(p->opened, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
               store_open(p);
            }
         });
      }
      const char *reuse = getenv("GUESTHOUSE_KOSM_REUSE_RENDER");
      if (reuse && *reuse) {
         char *end = NULL;
         errno = 0;
         unsigned long cap = strtoul(reuse, &end, 10);
         if (errno == 0 && end != reuse && *end == '\0' && cap > 0) {
            p->recent_cap = cap == 1 ? KOSM_RECENT_RENDER : (cap > 1024 ? 1024u : (unsigned)cap);
            p->recent = calloc(p->recent_cap, sizeof(*p->recent));
         }
      }
      reuse = getenv("GUESTHOUSE_KOSM_REUSE_COMPUTE");
      if (reuse && *reuse) {
         char *end = NULL;
         errno = 0;
         unsigned long cap = strtoul(reuse, &end, 10);
         if (errno == 0 && end != reuse && *end == '\0' && cap > 0) {
            p->compute_cap = cap == 1 ? KOSM_RECENT_COMPUTE : (cap > 256 ? 256u : (unsigned)cap);
            p->compute = calloc(p->compute_cap, sizeof(*p->compute));
         }
      }
      dump_start(p);
      report_start(p);
      return p;
   }
}

/* Libraries */

static char large_tag;

static NSData *
library_key(const struct kosm_create_library *rec, const void *bytes,
            uint8_t out[CC_SHA256_DIGEST_LENGTH + 16])
{
   uint32_t kind = kosm_hdr_arg(rec->hdr);
   uint32_t extra[4] = {kind, rec->msl_version, rec->math_mode, rec->math_fp_functions};
   CC_SHA256(bytes, rec->size, out);
   memcpy(out + CC_SHA256_DIGEST_LENGTH, extra, sizeof(extra));
   return [NSData dataWithBytes:out length:CC_SHA256_DIGEST_LENGTH + 16];
}

static void save_later(struct kosm_host_pipelines *p);

void
kosm_host_pipelines_count(struct kosm_host_pipelines *p, _Atomic uint64_t *builds)
{
   p->builds = builds;
}

mtl_library *
kosm_host_library_lookup(struct kosm_host_pipelines *p, const struct kosm_create_library *rec,
                         const void *bytes)
{
   @autoreleasepool {
      uint8_t key[CC_SHA256_DIGEST_LENGTH + 16];
      NSData *k = library_key(rec, bytes, key);
      os_unfair_lock_lock(&p->lib_lock);
      id<MTLLibrary> lib = p->libraries[k];
      if (lib) {
         NSUInteger idx = [p->libraries_lru indexOfObject:k];
         if (idx != NSNotFound && idx + 1 < p->libraries_lru.count) {
            [p->libraries_lru removeObjectAtIndex:idx];
            [p->libraries_lru addObject:k];
         }
      }
      os_unfair_lock_unlock(&p->lib_lock);
      if (lib) {
         atomic_fetch_add(&p->st.library_hits, 1);
         return (__bridge_retained void *)lib;
      }
      return NULL;
   }
}

mtl_library *
kosm_host_library_get(struct kosm_host_pipelines *p, const struct kosm_create_library *rec,
                     const void *bytes)
{
   @autoreleasepool {
      uint32_t kind = kosm_hdr_arg(rec->hdr);
      uint8_t key[CC_SHA256_DIGEST_LENGTH + 16];
      NSData *k = library_key(rec, bytes, key);

      os_unfair_lock_lock(&p->lib_lock);
      id<MTLLibrary> lib = p->libraries[k];
      if (lib) {
         NSUInteger idx = [p->libraries_lru indexOfObject:k];
         if (idx != NSNotFound && idx + 1 < p->libraries_lru.count) {
            [p->libraries_lru removeObjectAtIndex:idx];
            [p->libraries_lru addObject:k];
         }
      }
      os_unfair_lock_unlock(&p->lib_lock);
      if (lib) {
         atomic_fetch_add(&p->st.library_hits, 1);
         return (__bridge_retained void *)lib;
      }

      NSError *err = nil;
      if (kind == KOSM_LIBRARY_METALLIB) {
         dispatch_data_t d = dispatch_data_create(bytes, rec->size, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
         lib = [p->device newLibraryWithData:d error:&err];
      } else if (kind == KOSM_LIBRARY_MSL) {
         /* Debug and fallback form: compiles here, on the calling thread. */
         NSString *src = [[NSString alloc] initWithBytes:bytes length:strnlen(bytes, rec->size)
                                                encoding:NSUTF8StringEncoding];
         MTLCompileOptions *o = [MTLCompileOptions new];
         if (rec->msl_version)
            o.languageVersion = (MTLLanguageVersion)rec->msl_version;
         o.mathMode = (MTLMathMode)rec->math_mode;
         o.mathFloatingPointFunctions = (MTLMathFloatingPointFunctions)rec->math_fp_functions;
         MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
         ld.source = src;
         ld.options = o;
         lib = src ? [p->compiler newLibraryWithDescriptor:ld error:&err] : nil;
      }
      if (!lib) {
         atomic_fetch_add(&p->st.library_refused, 1);
         fprintf(stderr, "kosm: library %u (%u bytes, kind %u) refused: %s\n", rec->id, rec->size,
                 kind, err ? err.localizedDescription.UTF8String : "unknown kind");
         return NULL;
      }
      if (p->dump)
         objc_setAssociatedObject(lib, &dump_key_tag, k, OBJC_ASSOCIATION_RETAIN);
      if (rec->size >= KOSM_PIPELINE_LARGE_LIBRARY)
         objc_setAssociatedObject(lib, &large_tag, @(rec->size), OBJC_ASSOCIATION_RETAIN);
      os_unfair_lock_lock(&p->lib_lock);
      id<MTLLibrary> had = p->libraries[k];
      if (had) {
         lib = had; /* another thread made it meanwhile */
      } else if (p->lib_cache_max > 0) {
         p->libraries[k] = lib;
         [p->libraries_lru addObject:k];
         p->library_sizes[k] = @(rec->size);
         p->library_bytes += rec->size;
         while (p->libraries_lru.count > p->lib_cache_max ||
                p->library_bytes > KOSM_PIPELINE_LIB_CACHE_BYTES) {
            NSData *evict = [p->libraries_lru objectAtIndex:0];
            p->library_bytes -= p->library_sizes[evict].unsignedLongLongValue;
            [p->library_sizes removeObjectForKey:evict];
            [p->libraries removeObjectForKey:evict];
            [p->libraries_lru removeObjectAtIndex:0];
         }
      }
      os_unfair_lock_unlock(&p->lib_lock);
      if (p->dump && !had) {
         NSString *name = hex(key, sizeof(key));
         [[NSData dataWithBytes:bytes length:rec->size]
            writeToFile:[NSString stringWithFormat:@"%@/lib-%@.bin", p->dump_dir, name] atomically:YES];
         dump_line(p, [NSString stringWithFormat:@"L %@ %u %u %u %u %u", name, kind, rec->size, rec->msl_version,
                                                 rec->math_mode, rec->math_fp_functions]);
      }
      atomic_fetch_add(had ? &p->st.library_hits : &p->st.libraries, 1);
      return (__bridge_retained void *)lib;
   }
}

/* Saving */

/* What the archiver had is not in the store. The serializer is empty after any try to write it, so
 * another could only fail with "Nothing to serialize": those pipelines are archived again when a
 * later helper builds them. */
static void
save_failed(struct kosm_host_pipelines *p, NSURL *tmp, const char *what, const char *why)
{
   fprintf(stderr, "kosm: pipeline archive not %s: %s\n", what, why);
   atomic_fetch_add(&p->st.saves_failed, 1);
   [[NSFileManager defaultManager] removeItemAtURL:tmp error:nil];
   release_archiver_locked(p);
}

static void
save_now(struct kosm_host_pipelines *p)
{
   if (!atomic_exchange(&p->dirty, 0) || !p->archiver || !p->serializer || !p->work)
      return;
   @autoreleasepool {
      NSFileManager *fm = [NSFileManager defaultManager];
      NSURL *tmp = [p->work URLByAppendingPathComponent:@"archive.new"];
      [fm removeItemAtURL:tmp error:nil];
      NSError *err = nil;
      if (![p->serializer serializeAsArchiveAndFlushToURL:tmp error:&err]) {
         save_failed(p, tmp, "saved", err.localizedDescription.UTF8String ?: "no reason given");
         return;
      }
      /* A single oversized flush cannot be reopened within the budget.
       * Publishing it would evict every usable generation in the store. */
      uint64_t bytes = file_size(tmp);
      if (bytes > p->cap_bytes) {
         fprintf(stderr, "kosm: pipeline archive flush skipped (%llu bytes exceeds %llu byte cap)\n",
                 (unsigned long long)bytes, (unsigned long long)p->cap_bytes);
         [fm removeItemAtURL:tmp error:nil];
         release_archiver_locked(p);
         return;
      }
      /* Named by its bytes; keep prior generations since serializer resets below. */
      NSString *h = file_hash(tmp);
      NSURL *to = h ? [p->store URLByAppendingPathComponent:[h stringByAppendingPathExtension:@KOSM_PIPELINE_EXT]] : nil;
      if (!to || ![fm createDirectoryAtURL:p->store withIntermediateDirectories:YES attributes:nil error:nil]) {
         save_failed(p, tmp, "moved into place", strerror(errno));
         return;
      }
      struct stat st;
      bool existed = (stat(to.fileSystemRepresentation, &st) == 0);
      if (existed) {
         [fm removeItemAtURL:tmp error:nil];
         utimes(to.fileSystemRepresentation, NULL);
      } else if (rename(tmp.fileSystemRepresentation, to.fileSystemRepresentation) != 0) {
         save_failed(p, tmp, "moved into place", strerror(errno));
         return;
      }
      atomic_fetch_add(&p->st.saves, 1);
      store_trim(p, to);
      attach_generation_locked(p, to, bytes);
      release_archiver_locked(p);
   }
}

void
kosm_host_pipelines_save(struct kosm_host_pipelines *p)
{
   dispatch_sync(p->save_queue, ^{ save_now(p); });
}

/* A save a few seconds after the last build of a burst. Keep the bounded
 * LRU library cache warm across active sessions instead of purging it. */
static void
save_later(struct kosm_host_pipelines *p)
{
   uint64_t gen = atomic_load(&p->generation);
   if (p->delayed_save)
      dispatch_block_cancel(p->delayed_save);
   p->delayed_save = dispatch_block_create(0, ^{
      if (atomic_load(&p->generation) == gen && atomic_load(&p->pending) == 0)
         save_now(p);
   });
   dispatch_after(dispatch_time(DISPATCH_TIME_NOW, KOSM_PIPELINE_SAVE_DELAY_S * NSEC_PER_SEC),
                  p->save_queue, p->delayed_save);
}

/* Saves in kosm_host_pipeline_save_ms, also when nothing else happens until then: a burst can
 * have builds of minutes. On save_queue, when the first pipeline since a save has come. */
static void
save_in_time(struct kosm_host_pipelines *p)
{
   if (p->timed_save)
      dispatch_block_cancel(p->timed_save);
   /* not at background, the queue's class: on a busy Mac that has no turn for many seconds */
   p->timed_save = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS, QOS_CLASS_UTILITY, 0, ^{
      p->timed_save = nil;
      save_now(p);
   });
   dispatch_after(dispatch_time(DISPATCH_TIME_NOW, kosm_host_pipeline_save_ms * NSEC_PER_MSEC),
                  p->save_queue, p->timed_save);
}

/* The helper is going to end, and Guesthouse kills it some seconds later. What the archiver has
 * goes onto the disk first, before anything that may take long: of its queue only what it gets
 * done in KOSM_PIPELINE_HURRY_MS, the rest puts itself behind the save (archive_one()). Each call
 * saves, as builds end between the first and the last. */
void
kosm_host_pipelines_stopping(struct kosm_host_pipelines *p)
{
   if (!p)
      return;
   dispatch_group_enter(p->inflight); /* first: it keeps p */
   atomic_store(&p->hurry_ns, now_ns() + KOSM_PIPELINE_HURRY_MS * NSEC_PER_MSEC);
   atomic_fetch_add(&p->hurries, 1);
   /* the class also carries what is queued before it past background */
   dispatch_async(p->save_queue, dispatch_block_create_with_qos_class(
      DISPATCH_BLOCK_ENFORCE_QOS_CLASS, QOS_CLASS_USER_INITIATED, 0, ^{
         save_now(p);
         atomic_fetch_sub(&p->hurries, 1);
         dispatch_group_leave(p->inflight);
      }));
}

/* Pipelines */

/* The archiver builds what the builder built, one at a time, then a save
 * follows a few seconds after the last, or before that when a burst is long.
 * Metal's own cache on disk gives it what the builder's compiler made, in some
 * 10 ms also for a kernel that took a minute. Without that cache it is a second
 * compile, at QoS background and so on the slow cores. */
static void
archive_one(struct kosm_host_pipelines *p, MTL4PipelineDescriptor *d, bool compute, uint64_t large_bytes)
{
   if (atomic_load(&p->hurries) && now_ns() >= atomic_load(&p->hurry_ns)) {
      dispatch_async(p->save_queue, ^{ archive_one(p, d, compute, large_bytes); });
      return;
   }
   @autoreleasepool {
      if (kosm_host_pipeline_test_archive_ms)
         usleep(kosm_host_pipeline_test_archive_ms * 1000u);
      NSError *e = nil;
      bool had = in_archives(p, d, compute);
      id o = nil;
      if (had) {
         atomic_fetch_add(&p->st.archive_hits, 1);
      } else if (ensure_archiver_locked(p)) {
         MTL4CompilerTaskOptions *opts = copy_options(p);
         const uint64_t t0 = now_ns();
         o = compute
            ? (id)[p->archiver newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                                                 compilerTaskOptions:opts error:&e]
            : (id)[p->archiver newRenderPipelineStateWithDescriptor:d compilerTaskOptions:opts
                                                              error:&e];
         const uint64_t took = now_ns() - t0;
         if (took >= NSEC_PER_SEC)
            fprintf(stderr, "kosm: a pipeline was compiled a second time for the store, in %.1f s: "
                            "Metal's cache did not have it\n", took / 1e9);
      }
      if (o) {
         if (!atomic_fetch_add(&p->dirty, 1))
            save_in_time(p);
         atomic_fetch_add(&p->st.archived, 1);
      }
      atomic_fetch_add(&p->generation, 1);
      atomic_fetch_sub_explicit(&p->archive_pending, 1, memory_order_release);
      atomic_fetch_sub(&p->archive_bytes, large_bytes);
      bool last = atomic_fetch_sub(&p->pending, 1) == 1;
      if (last)
         save_later(p);
      dispatch_group_leave(p->inflight);
   }
}

/* Of a burst the archiver's queue takes only so many, of large kernels (large_bytes, their
 * library's, else 0) eight times that: these must not be lost to a crowd of
 * small ones. But it keeps their libraries, so they have a limit in bytes. */
static void
archive_later(struct kosm_host_pipelines *p, MTL4PipelineDescriptor *d, bool compute, uint64_t large_bytes)
{
   const uint32_t most = p->archive_queue_max * (large_bytes ? 8 : 1);
   const uint64_t held = atomic_fetch_add(&p->archive_bytes, large_bytes);
   uint32_t queued = atomic_load_explicit(&p->archive_pending, memory_order_relaxed);
   for (;;) {
      if (queued >= most || (large_bytes && held && held + large_bytes > kosm_host_pipeline_archive_bytes)) {
         atomic_fetch_sub(&p->archive_bytes, large_bytes);
         return;
      }
      if (atomic_compare_exchange_weak_explicit(
             &p->archive_pending, &queued, queued + 1,
             memory_order_acq_rel, memory_order_relaxed))
         break;
   }
   atomic_fetch_add(&p->pending, 1);
   dispatch_group_enter(p->inflight);
   dispatch_async(p->save_queue, ^{ archive_one(p, d, compute, large_bytes); });
}

#include "kosm_host_pipeline_alone.h"
#include "kosm_host_pipeline_raise.h"

static void
pipeline_ended(struct kosm_host_pipeline *pl, id object, NSError *err, const char *what,
               MTL4PipelineDescriptor *d)
{
   struct kosm_host_pipelines *p = pl->owner;
   if (pl->test_lost)
      object = nil;
   if (pl->slot)
      dispatch_semaphore_signal(p->slots);
   large_ended(p, pl);
   uint64_t took = now_ns() - pl->start_ns;
   atomic_fetch_add(&p->st.build_ns, took);
   max_store(&p->st.build_max_ns, took);
   if (object) {
      if (what[0] == 'c')
         pl->max_threads = (uint32_t)((id<MTLComputePipelineState>)object).maxTotalThreadsPerThreadgroup;
      pl->object = (__bridge_retained void *)object;
      atomic_fetch_add(&p->st.built, 1);
      if (p->archiver_enabled && d && !pl->renamed)
         archive_later(p, d, what[0] == 'c', pl->large_bytes);
      atomic_store_explicit(&pl->state, PL_BUILT, memory_order_release);
   } else {
      atomic_fetch_add(&p->st.refused, 1);
      if (err)
         fprintf(stderr, "kosm: %s pipeline refused: %s (%s:%ld)\n", what,
                 err.localizedDescription.UTF8String, err.domain.UTF8String,
                 (long)err.code);
      else
         fprintf(stderr, "kosm: %s pipeline refused: no function\n", what);
      atomic_store_explicit(&pl->state, PL_REFUSED, memory_order_release);
   }
   if (p->builds)
      atomic_fetch_add_explicit(p->builds, 1, memory_order_release);
   atomic_fetch_add(&p->generation, 1);
   atomic_fetch_sub(&p->pending, 1);
   pl->start = nil;
   pl->build = nil;
   dispatch_group_leave(pl->done);
   dispatch_group_leave(p->inflight);
   kosm_host_pipeline_release(pl);
}

/* The queue's turn: start the build unless a waiter did. Holds a slot
 * while it is in Metal's compiler. */
static void
queue_start(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl)
{
   if (atomic_load_explicit(&pl->started, memory_order_acquire))
      return;
   dispatch_semaphore_wait(p->slots, DISPATCH_TIME_FOREVER);
   int no = 0;
   if (!atomic_compare_exchange_strong(&pl->started, &no, 1)) {
      dispatch_semaphore_signal(p->slots);
      return;
   }
   pl->slot = true;
   dispatch_block_t start = pl->start; /* pipeline_ended clears the field */
   start();
}

static struct kosm_host_pipeline *
pipeline_new(struct kosm_host_pipelines *p)
{
   struct kosm_host_pipeline *pl = calloc(1, sizeof(*pl));
   /* the caller's, the build's and the queue's turn's: a waiter may start
    * the build ahead of the queue (kosm_host_pipeline_wait), it may end and
    * the caller let go before the turn comes, which then looks at pl */
   pl->refs = 3;
   pl->owner = p;
   pl->done = dispatch_group_create();
   dispatch_group_enter(pl->done);
   dispatch_group_enter(p->inflight);
   atomic_fetch_add(&p->pending, 1);
   atomic_fetch_add(&p->st.queued, 1);
   return pl;
}

static void
pipeline_submit(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl, dispatch_queue_t queue)
{
   dispatch_async(queue, ^{
      queue_start(p, pl);
      kosm_host_pipeline_release(pl);
   });
}

static void
fill_color_attachments(MTL4RenderPipelineColorAttachmentDescriptorArray *arr,
                       const uint16_t color_format[KOSM_MAX_COLOR],
                       const struct kosm_blend blend[KOSM_MAX_COLOR], uint32_t arg)
{
   for (unsigned i = 0; i < KOSM_MAX_COLOR; i++) {
      if (!color_format[i])
         continue;
      MTL4RenderPipelineColorAttachmentDescriptor *c = arr[i];
      c.pixelFormat = (MTLPixelFormat)color_format[i];
      const struct kosm_blend *b = &blend[i];
      if (arg & 1u)
         c.writeMask = (MTLColorWriteMask)(b->pad & 0xfu);
      c.blendingState = b->enabled ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
      if (b->enabled) {
         c.sourceRGBBlendFactor = b->src_rgb;
         c.destinationRGBBlendFactor = b->dst_rgb;
         c.rgbBlendOperation = b->op_rgb;
         c.sourceAlphaBlendFactor = b->src_alpha;
         c.destinationAlphaBlendFactor = b->dst_alpha;
         c.alphaBlendOperation = b->op_alpha;
      }
   }
}

/* mtl_new_library_function_descriptor sets only the library and entry
 * point. Guest IDs are local to a context and can be recycled. Preserve
 * the whole header, including the flag enabling color write masks. */
static struct recent_render *
render_slot(struct kosm_host_pipelines *p, struct kosm_create_render_pipeline state,
            MTL4FunctionDescriptor *vertex, MTL4FunctionDescriptor *fragment)
{
   if (kosm_host_pipeline_test_vertex_descriptor ||
       ![vertex isKindOfClass:[MTL4LibraryFunctionDescriptor class]] ||
       (fragment && ![fragment isKindOfClass:[MTL4LibraryFunctionDescriptor class]]))
      return NULL;
   MTL4LibraryFunctionDescriptor *vs = (MTL4LibraryFunctionDescriptor *)vertex;
   MTL4LibraryFunctionDescriptor *fs = (MTL4LibraryFunctionDescriptor *)fragment;
   id<MTLLibrary> vl = vs.library, fl = fs.library;
   NSString *vn = vs.name, *fn = fs.name;
   if (!vl || !vn || ((fs || state.fragment) && (!fl || !fn)))
      return NULL;

   state.id = state.vertex = state.fragment = 0;
   struct recent_render *victim = NULL;
   for (unsigned i = 0; i < p->recent_cap; i++) {
      struct recent_render *slot = &p->recent[i];
      if (!slot->pipeline) {
         if (!victim || victim->pipeline)
            victim = slot;
         continue;
      }
      if (atomic_load(&slot->pipeline->state) == PL_REFUSED) {
         if (!victim || (victim->pipeline && atomic_load(&victim->pipeline->state) != PL_REFUSED))
            victim = slot;
         continue;
      }
      if (slot->vs_lib == vl && slot->fs_lib == fl &&
          !memcmp(&slot->state, &state, sizeof(state)) &&
          [slot->vs_name isEqualToString:vn] && (!fs || [slot->fs_name isEqualToString:fn])) {
         slot->used = ++p->recent_clock;
         return slot;
      }
      if (!victim || (victim->pipeline && atomic_load(&victim->pipeline->state) != PL_REFUSED &&
                      slot->used < victim->used))
         victim = slot;
   }

   struct recent_render *slot = victim ? victim : &p->recent[0];
   if (slot->pipeline)
      kosm_host_pipeline_release(slot->pipeline);
   slot->pipeline = NULL;
   slot->state = state;
   slot->vs_lib = vl;
   slot->fs_lib = fl;
   slot->vs_name = [vn copy];
   slot->fs_name = [fn copy];
   slot->used = ++p->recent_clock;
   return slot;
}

/* Only the classic descriptors expose the optional logic operation SPI.
 * Build those PSOs directly and keep them out of the Metal 4 archive. */
@protocol KHLogicDescriptor <NSObject>
- (void)setLogicOperationEnabled:(BOOL)enabled;
- (void)setLogicOperation:(NSUInteger)operation;
@end

static bool
logic_selectors(id d)
{
   return [d respondsToSelector:@selector(setLogicOperationEnabled:)] &&
          [d respondsToSelector:@selector(setLogicOperation:)];
}

bool
kosm_host_logic_supported(void)
{
   return logic_selectors([MTLRenderPipelineDescriptor new]) &&
          logic_selectors([MTLMeshRenderPipelineDescriptor new]);
}

static id<MTLFunction>
logic_function(MTL4FunctionDescriptor *function)
{
   if (![function isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return nil;
   MTL4LibraryFunctionDescriptor *f = (MTL4LibraryFunctionDescriptor *)function;
   return [f.library newFunctionWithName:f.name];
}

/* D3D binds one depth/stencil texture. The guest sends its two aspects
 * separately so that the mesh record can represent them in one byte each.
 * Classic Metal descriptors need the texture format for both attachments. */
struct logic_formats {
   MTLPixelFormat depth, stencil;
};

static struct logic_formats
logic_formats(uint16_t depth, uint16_t stencil)
{
   if (depth == MTLPixelFormatDepth32Float && stencil == MTLPixelFormatStencil8)
      return (struct logic_formats){MTLPixelFormatDepth32Float_Stencil8,
                                    MTLPixelFormatDepth32Float_Stencil8};
   return (struct logic_formats){depth, stencil};
}

static void
logic_colors(id descriptor, MTLRenderPipelineColorAttachmentDescriptorArray *arr,
             const uint16_t *formats, const struct kosm_blend *blend, uint32_t arg)
{
   id<KHLogicDescriptor> d = descriptor;
   [d setLogicOperationEnabled:YES];
   [d setLogicOperation:(arg & KOSM_PL_LOGIC_MASK) >> KOSM_PL_LOGIC_SHIFT];
   for (unsigned i = 0; i < KOSM_MAX_COLOR; ++i) {
      if (!formats[i])
         continue;
      arr[i].pixelFormat = (MTLPixelFormat)formats[i];
      if (arg & KOSM_PL_WRITE_MASK)
         arr[i].writeMask = (MTLColorWriteMask)blend[i].pad;
   }
}

static bool
void_vertex_refused(NSError *e)
{
   return [e.localizedDescription containsString:@"RasterizationEnabled is true"] &&
          [e.localizedDescription containsString:@"return type is void"];
}

static dispatch_block_t
build_render(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl,
             MTL4RenderPipelineDescriptor *d, bool multi)
{
   return ^{
      d.vertexFunctionDescriptor = again_as(pl, d.vertexFunctionDescriptor);
      d.fragmentFunctionDescriptor = again_as(pl, d.fragmentFunctionDescriptor);
      [p->compiler newRenderPipelineStateWithDescriptor:d
                                    compilerTaskOptions:copy_options(p)
                                      completionHandler:^(id<MTLRenderPipelineState> s, NSError *e) {
                                         const bool nothing = !s && d.rasterizationEnabled && void_vertex_refused(e);
                                         const bool other = nothing || (!s && multi);
                                         if (compiled(p, pl, s != nil, e, other))
                                            return;
                                         if (nothing) {
                                            d.rasterizationEnabled = NO;
                                         } else if (other) {
                                            d.supportIndirectCommandBuffers =
                                               MTL4IndirectCommandBufferSupportStateDisabled;
                                         }
                                         if (other) {
                                            compile_other(pl, build_render(p, pl, d, nothing && multi));
                                            return;
                                         }
                                         pl->multi = multi;
                                         pl->rasterizes = d.rasterizationEnabled;
                                         pipeline_ended(pl, s, e, "render", d);
                                      }];
   };
}

static dispatch_block_t
build_logic_render(struct kosm_host_pipelines *p, struct kosm_host_pipeline *pl,
                   MTLRenderPipelineDescriptor *d, bool multi)
{
   return ^{
      [p->device newRenderPipelineStateWithDescriptor:d
            completionHandler:^(id<MTLRenderPipelineState> s, NSError *e) {
               const bool nothing = !s && d.rasterizationEnabled && void_vertex_refused(e);
               const bool other = nothing || (!s && multi);
               if (compiled(p, pl, s != nil, e, other))
                  return;
               if (nothing)
                  d.rasterizationEnabled = NO;
               else if (other)
                  d.supportIndirectCommandBuffers = NO;
               if (other) {
                  compile_other(pl, build_logic_render(p, pl, d, nothing && multi));
                  return;
               }
               pl->multi = multi;
               pl->rasterizes = d.rasterizationEnabled;
               pipeline_ended(pl, s, e, "logic render", nil);
            }];
   };
}

struct kosm_host_pipeline *
kosm_host_pipeline_render(struct kosm_host_pipelines *p, const struct kosm_create_render_pipeline *rec,
                         mtl_function_descriptor *vertex, mtl_function_descriptor *fragment)
{
   struct kosm_create_render_pipeline r = *rec;
   MTL4FunctionDescriptor *vs = (__bridge MTL4FunctionDescriptor *)vertex;
   MTL4FunctionDescriptor *fs = (__bridge MTL4FunctionDescriptor *)fragment;
   if (p->dump)
      dump_line(p, [NSString stringWithFormat:@"R %@ %@ %@", hex(&r, sizeof(r)), dump_function(vs),
                                              dump_function(fs)]);
   struct recent_render *slot = NULL;
   if (p->recent) {
      os_unfair_lock_lock(&p->recent_lock);
      slot = render_slot(p, r, vs, fs);
      if (slot && slot->pipeline) {
         struct kosm_host_pipeline *hit = slot->pipeline;
         kosm_host_pipeline_retain(hit);
         os_unfair_lock_unlock(&p->recent_lock);
         atomic_fetch_add(&p->st.render_hits, 1);
         return hit;
      }
   }
   struct kosm_host_pipeline *pl = pipeline_new(p);
   pl->start = ^{
      @autoreleasepool {
         dispatch_group_wait(p->opened, DISPATCH_TIME_FOREVER);
         if (kosm_host_pipeline_test_hold_ms)
            usleep(kosm_host_pipeline_test_hold_ms * 1000u);
         pl->start_ns = now_ns();
         if (!vs) {
            pipeline_ended(pl, nil, nil, "render", nil);
            return;
         }
         uint32_t arg = kosm_hdr_arg(r.hdr);
         /* Metal refuses some functions for indirect command buffers, those
          * with textures bound to them for one: built without then, and
          * S_MULTI_DRAW draws one by one. So it does with vertex
          * amplification, which their commands don't have. */
         const bool multi = (arg & KOSM_PL_MULTI_DRAW) && r.max_amplification <= 1;
         if (arg & KOSM_PL_LOGIC_ENABLE) {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = logic_function(vs);
            d.fragmentFunction = logic_function(fs);
            if (!d.vertexFunction || (fs && !d.fragmentFunction) || !logic_selectors(d)) {
               pipeline_ended(pl, nil, nil, "logic render", nil);
               return;
            }
            if (kosm_host_pipeline_test_vertex_descriptor)
               d.vertexDescriptor = kosm_host_pipeline_test_vertex_descriptor(vertex);
            d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)r.topology_class;
            d.rasterSampleCount = r.raster_samples ? r.raster_samples : 1;
            d.rasterizationEnabled = r.rasterization != 0;
            d.maxVertexAmplificationCount = r.max_amplification ? r.max_amplification : 1;
            struct logic_formats formats = logic_formats(r.depth_format, r.stencil_format);
            d.depthAttachmentPixelFormat = formats.depth;
            d.stencilAttachmentPixelFormat = formats.stencil;
            d.alphaToCoverageEnabled = (arg & KOSM_PL_ALPHA_TO_COVERAGE) != 0;
            logic_colors(d, d.colorAttachments, r.color_format, r.blend, arg);
            d.supportIndirectCommandBuffers = multi;
            compile(p, pl, build_logic_render(p, pl, d, multi));
            return;
         }
         MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
         d.vertexFunctionDescriptor = vs;
         d.fragmentFunctionDescriptor = fs;
         if (kosm_host_pipeline_test_vertex_descriptor)
            d.vertexDescriptor = kosm_host_pipeline_test_vertex_descriptor(vertex);
         d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)r.topology_class;
         d.rasterSampleCount = r.raster_samples ? r.raster_samples : 1;
         d.rasterizationEnabled = r.rasterization != 0;
         d.maxVertexAmplificationCount = r.max_amplification ? r.max_amplification : 1;
         fill_color_attachments(d.colorAttachments, r.color_format, r.blend, kosm_hdr_arg(r.hdr));
         if (multi)
            d.supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateEnabled;
         /* depth_format, stencil_format: MTL4RenderPipelineDescriptor has none. */
         compile(p, pl, build_render(p, pl, d, multi));
      }
   };
   if (slot) {
      kosm_host_pipeline_retain(pl);
      slot->pipeline = pl;
   }
   if (p->recent)
      os_unfair_lock_unlock(&p->recent_lock);
   pipeline_submit(p, pl, p->queue);
   return pl;
}

struct kosm_host_pipeline *
kosm_host_pipeline_mesh(struct kosm_host_pipelines *p, const struct kosm_create_mesh_pipeline *rec,
                       mtl_function_descriptor *object_fn, mtl_function_descriptor *mesh_fn,
                       mtl_function_descriptor *fragment_fn)
{
   struct kosm_host_pipeline *pl = pipeline_new(p);
   struct kosm_create_mesh_pipeline r = *rec;
   MTL4FunctionDescriptor *os = (__bridge MTL4FunctionDescriptor *)object_fn;
   MTL4FunctionDescriptor *ms = (__bridge MTL4FunctionDescriptor *)mesh_fn;
   MTL4FunctionDescriptor *fs = (__bridge MTL4FunctionDescriptor *)fragment_fn;
   pl->start = ^{
      @autoreleasepool {
         dispatch_group_wait(p->opened, DISPATCH_TIME_FOREVER);
         if (kosm_host_pipeline_test_hold_ms)
            usleep(kosm_host_pipeline_test_hold_ms * 1000u);
         pl->start_ns = now_ns();
         if (!ms) {
            pipeline_ended(pl, nil, nil, "mesh", nil);
            return;
         }
         uint32_t pl_arg = kosm_hdr_arg(r.hdr);
         if (pl_arg & KOSM_PL_LOGIC_ENABLE) {
            MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
            d.objectFunction = logic_function(os);
            d.meshFunction = logic_function(ms);
            d.fragmentFunction = logic_function(fs);
            if (!d.meshFunction || (os && !d.objectFunction) || (fs && !d.fragmentFunction) ||
                !logic_selectors(d)) {
               pipeline_ended(pl, nil, nil, "logic mesh", nil);
               return;
            }
            d.payloadMemoryLength = r.payload_bytes;
            d.rasterSampleCount = r.raster_samples ? r.raster_samples : 1;
            d.rasterizationEnabled = r.rasterization != 0;
            d.maxVertexAmplificationCount = r.max_amplification ? r.max_amplification : 1;
            d.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = (pl_arg & 2u) != 0;
            d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = (pl_arg & 4u) != 0;
            d.alphaToCoverageEnabled = (pl_arg & KOSM_PL_ALPHA_TO_COVERAGE) != 0;
            struct logic_formats formats = logic_formats(r.logic_depth, r.logic_stencil);
            d.depthAttachmentPixelFormat = formats.depth;
            d.stencilAttachmentPixelFormat = formats.stencil;
            logic_colors(d, d.colorAttachments, r.color_format, r.blend, pl_arg);
            compile(p, pl, ^{
               [p->device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone
                     completionHandler:^(id<MTLRenderPipelineState> s, MTLRenderPipelineReflection *ref,
                                         NSError *e) {
                        if (compiled(p, pl, s != nil, e, false))
                           return;
                        pl->rasterizes = r.rasterization != 0;
                        if (os) {
                           pl->object_most = (uint32_t)s.maxTotalThreadsPerObjectThreadgroup;
                           pl->object_step = pl_arg & 2u ? (uint32_t)s.objectThreadExecutionWidth : 0;
                        }
                        pl->mesh_most = (uint32_t)s.maxTotalThreadsPerMeshThreadgroup;
                        pl->mesh_step = pl_arg & 4u ? (uint32_t)s.meshThreadExecutionWidth : 0;
                        pipeline_ended(pl, s, e, "logic mesh", nil);
                     }];
            });
            return;
         }
         MTL4MeshRenderPipelineDescriptor *d = [MTL4MeshRenderPipelineDescriptor new];
         d.objectFunctionDescriptor = os;
         d.meshFunctionDescriptor = ms;
         d.fragmentFunctionDescriptor = fs;
         d.payloadMemoryLength = r.payload_bytes;
         d.rasterSampleCount = r.raster_samples ? r.raster_samples : 1;
         d.rasterizationEnabled = r.rasterization != 0;
         d.maxVertexAmplificationCount = r.max_amplification ? r.max_amplification : 1;
         d.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = (pl_arg & 2u) != 0;
         d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = (pl_arg & 4u) != 0;
         d.alphaToCoverageState = (pl_arg & 8u) ? MTL4AlphaToCoverageStateEnabled
                                                : MTL4AlphaToCoverageStateDisabled;
         fill_color_attachments(d.colorAttachments, r.color_format, r.blend, pl_arg);
         /* Bypass MTL4 binary archives for mesh pipelines: Metal's archive
          * lookup hits a process-poisoning AGXMetal ICE (code 3) when an
          * archived mesh pipeline and a newly compiled mesh pipeline share a
          * fragment shader with opposite per-primitive / per-vertex input
          * rates on the same user() name. Skipping archives protects against
          * both stale on-disk archives and hostile guests. */
         compile(p, pl, ^{
            d.objectFunctionDescriptor = again_as(pl, d.objectFunctionDescriptor);
            d.meshFunctionDescriptor = again_as(pl, d.meshFunctionDescriptor);
            d.fragmentFunctionDescriptor = again_as(pl, d.fragmentFunctionDescriptor);
            [p->compiler newRenderPipelineStateWithDescriptor:d
                                          compilerTaskOptions:nil
                                            completionHandler:^(id<MTLRenderPipelineState> s, NSError *e) {
                                               if (compiled(p, pl, s != nil, e, false))
                                                  return;
                                               pl->rasterizes = r.rasterization != 0;
                                               if (os) {
                                                  pl->object_most = (uint32_t)s.maxTotalThreadsPerObjectThreadgroup;
                                                  pl->object_step = pl_arg & 2u ? (uint32_t)s.objectThreadExecutionWidth : 0;
                                               }
                                               pl->mesh_most = (uint32_t)s.maxTotalThreadsPerMeshThreadgroup;
                                               pl->mesh_step = pl_arg & 4u ? (uint32_t)s.meshThreadExecutionWidth : 0;
                                               pipeline_ended(pl, s, e, "mesh", nil);
                                            }];
         });
      }
   };
   pipeline_submit(p, pl, p->queue);
   return pl;
}

/* Separate from render so a burst of graphics state changes does not
 * evict the small set of recurring kernels. Key the requested limit,
 * since Metal may report a different maximum once the build finishes. */
static struct recent_compute *
compute_slot(struct kosm_host_pipelines *p, MTL4FunctionDescriptor *function, uint32_t max_threads)
{
   if (![function isKindOfClass:[MTL4LibraryFunctionDescriptor class]])
      return NULL;
   MTL4LibraryFunctionDescriptor *desc = (MTL4LibraryFunctionDescriptor *)function;
   id<MTLLibrary> library = desc.library;
   NSString *name = desc.name;
   if (!library || !name)
      return NULL;
   struct recent_compute *victim = NULL;
   for (unsigned i = 0; i < p->compute_cap; i++) {
      struct recent_compute *slot = &p->compute[i];
      if (!slot->pipeline) {
         if (!victim || victim->pipeline)
            victim = slot;
         continue;
      }
      if (atomic_load(&slot->pipeline->state) == PL_REFUSED) {
         if (!victim || (victim->pipeline && atomic_load(&victim->pipeline->state) != PL_REFUSED))
            victim = slot;
         continue;
      }
      if (slot->library == library && slot->max_threads == max_threads &&
          [slot->name isEqualToString:name]) {
         slot->used = ++p->compute_clock;
         return slot;
      }
      if (!victim || (victim->pipeline && atomic_load(&victim->pipeline->state) != PL_REFUSED &&
                      slot->used < victim->used))
         victim = slot;
   }
   struct recent_compute *slot = victim ? victim : &p->compute[0];
   if (slot->pipeline)
      kosm_host_pipeline_release(slot->pipeline);
   slot->pipeline = NULL;
   slot->library = library;
   slot->name = [name copy];
   slot->max_threads = max_threads;
   slot->used = ++p->compute_clock;
   return slot;
}

struct kosm_host_pipeline *
kosm_host_pipeline_compute(struct kosm_host_pipelines *p, const struct kosm_create_compute_pipeline *rec,
                          mtl_function_descriptor *function)
{
   uint32_t max_threads = rec->max_threads;
   MTL4FunctionDescriptor *fn = (__bridge MTL4FunctionDescriptor *)function;
   if (p->dump)
      dump_line(p, [NSString stringWithFormat:@"C %u %@", max_threads, dump_function(fn)]);
   struct recent_compute *slot = NULL;
   if (p->compute) {
      os_unfair_lock_lock(&p->recent_lock);
      slot = compute_slot(p, fn, max_threads);
      if (slot && slot->pipeline) {
         struct kosm_host_pipeline *hit = slot->pipeline;
         kosm_host_pipeline_retain(hit);
         os_unfair_lock_unlock(&p->recent_lock);
         atomic_fetch_add(&p->st.compute_hits, 1);
         return hit;
      }
   }
   struct kosm_host_pipeline *pl = pipeline_new(p);
   pl->large_bytes = library_large(fn);
   /* A guest that wants to be told waits itself, where no encode thread shows it. */
   const uint32_t arg = kosm_hdr_arg(rec->hdr);
   const bool soon = pl->large_bytes && (arg & KOSM_CP_TELL) && !(arg & KOSM_CP_LATER);
   if (soon)
      atomic_fetch_add(&p->st.soon, 1);
   pl->start = ^{
      @autoreleasepool {
         dispatch_group_wait(p->opened, DISPATCH_TIME_FOREVER);
         if (kosm_host_pipeline_test_hold_ms)
            usleep(kosm_host_pipeline_test_hold_ms * 1000u);
         pl->start_ns = now_ns();
         if (!fn) {
            pipeline_ended(pl, nil, nil, "compute", nil);
            return;
         }
         MTL4ComputePipelineDescriptor *d = [MTL4ComputePipelineDescriptor new];
         d.computeFunctionDescriptor = fn;
         if (max_threads)
            d.maxTotalThreadsPerThreadgroup = max_threads;
         const bool raisable = pl->large_bytes && p->large_most && !soon;
         dispatch_block_t ask = ^{
            [p->compiler newComputePipelineStateWithDescriptor:d
                                           compilerTaskOptions:copy_options(p)
                                             completionHandler:^(id<MTLComputePipelineState> s, NSError *e) {
                                                if (!compiled(p, pl, s != nil, e, false))
                                                   pipeline_ended(pl, s, e, "compute", d);
                                             }];
         };
         dispatch_block_t build = ^{
            d.computeFunctionDescriptor = again_as(pl, d.computeFunctionDescriptor);
            if (raisable && build_large(p, pl, d))
               return;
            if (raisable && qos_class_self() < QOS_CLASS_USER_INITIATED) {
               /* somebody came to wait when the queue had begun with it: nothing raises it later */
               atomic_fetch_add(&p->st.hurried, 1);
               dispatch_async(p->urgent, ask);
               return;
            }
            ask();
         };
         if (raisable)
            large_start(p, pl, ^{ compile(p, pl, build); });
         else
            compile(p, pl, build);
      }
   };
   if (slot) {
      kosm_host_pipeline_retain(pl);
      slot->pipeline = pl;
   }
   if (p->compute)
      os_unfair_lock_unlock(&p->recent_lock);
   pipeline_submit(p, pl, soon ? p->soon : p->queue);
   return pl;
}

uint32_t
kosm_host_pipeline_max_threads(const struct kosm_host_pipeline *pl)
{
   return atomic_load_explicit(&pl->state, memory_order_acquire) == PL_BUILT ? pl->max_threads : 0;
}

bool
kosm_host_pipeline_multi(const struct kosm_host_pipeline *pl)
{
   return atomic_load_explicit(&pl->state, memory_order_acquire) == PL_BUILT && pl->multi;
}

bool
kosm_host_pipeline_rasterizes(const struct kosm_host_pipeline *pl)
{
   return atomic_load_explicit(&pl->state, memory_order_acquire) == PL_BUILT && pl->rasterizes;
}

static bool
group_fits(uint64_t threads, uint32_t most, uint32_t step)
{
   return (!most || threads <= most) && (!step || threads % step == 0);
}

bool
kosm_host_pipeline_mesh_groups(const struct kosm_host_pipeline *pl, uint64_t object_threads,
                               uint64_t mesh_threads)
{
   return atomic_load_explicit(&pl->state, memory_order_acquire) == PL_BUILT &&
          (!pl->object_most || object_threads > 0) &&
          group_fits(object_threads, pl->object_most, pl->object_step) &&
          group_fits(mesh_threads, pl->mesh_most, pl->mesh_step);
}

void
kosm_host_attachment_depth_plane(void *descriptor, uint32_t plane, bool resolve)
{
   MTLRenderPassAttachmentDescriptor *d = (__bridge MTLRenderPassAttachmentDescriptor *)descriptor;
   if (resolve)
      d.resolveDepthPlane = plane;
   else
      d.depthPlane = plane;
}

void
kosm_host_visibility_accumulate(void *descriptor)
{
   MTL4RenderPassDescriptor *d = (__bridge MTL4RenderPassDescriptor *)descriptor;
   d.visibilityResultType = MTLVisibilityResultTypeAccumulate;
}

bool
kosm_host_pipeline_ready(const struct kosm_host_pipeline *pl)
{
   return atomic_load_explicit(&pl->state, memory_order_acquire) != PL_QUEUED;
}

void
kosm_host_pipeline_when_ended(struct kosm_host_pipeline *pl, void (*ended)(void *user, bool built),
                              void *user)
{
   kosm_host_pipeline_retain(pl);
   dispatch_group_notify(pl->done, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      ended(user, atomic_load_explicit(&pl->state, memory_order_acquire) == PL_BUILT);
      kosm_host_pipeline_release(pl);
   });
}

void *
kosm_host_pipeline_get(struct kosm_host_pipeline *pl)
{
   return kosm_host_pipeline_get_unless(pl, NULL);
}

void *
kosm_host_pipeline_get_unless(struct kosm_host_pipeline *pl, _Atomic bool *quit)
{
   int s = atomic_load_explicit(&pl->state, memory_order_acquire);
   if (s == PL_QUEUED && quit && atomic_load(quit))
      return NULL;
   if (s == PL_QUEUED) {
      struct kosm_host_pipelines *p = pl->owner;
      uint64_t t0 = now_ns();
      /* still in the queue, so start it now, ahead of the queue and at
       * user-initiated QoS (the compiler service runs a request at its
       * sender's QoS), without a slot; a large one that is with the
       * compiler already is raised */
      wait_begins(pl);
      int no = 0;
      if (atomic_compare_exchange_strong(&pl->started, &no, 1)) {
         atomic_fetch_add(&p->st.hurried, 1);
         dispatch_async(p->urgent, pl->start);
      }
      if (!quit) {
         dispatch_group_wait(pl->done, DISPATCH_TIME_FOREVER);
      } else {
         /* the build goes on without us (it holds its own reference) */
         while (dispatch_group_wait(pl->done, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_MSEC)))
            if (atomic_load(quit)) {
               wait_over(pl);
               return NULL;
            }
      }
      wait_over(pl);
      uint64_t w = now_ns() - t0;
      atomic_fetch_add(&p->st.waits, 1);
      atomic_fetch_add(&p->st.wait_ns, w);
      max_store(&p->st.wait_max_ns, w);
      s = atomic_load_explicit(&pl->state, memory_order_acquire);
   }
   return s == PL_BUILT ? pl->object : NULL;
}

void
kosm_host_pipeline_retain(struct kosm_host_pipeline *pl)
{
   atomic_fetch_add(&pl->refs, 1);
}

void
kosm_host_pipeline_release(struct kosm_host_pipeline *pl)
{
   if (atomic_fetch_sub(&pl->refs, 1) != 1)
      return;
   if (pl->object)
      CFRelease(pl->object);
   pl->done = nil;
   free(pl);
}

void
kosm_host_pipelines_stats(struct kosm_host_pipelines *p, struct kosm_host_pipeline_stats *o)
{
   o->libraries = p->st.libraries; o->library_hits = p->st.library_hits;
   o->library_refused = p->st.library_refused; o->queued = p->st.queued;
   o->built = p->st.built; o->refused = p->st.refused;
   o->waits = p->st.waits; o->wait_ns = p->st.wait_ns;
   o->wait_max_ns = p->st.wait_max_ns; o->hurried = p->st.hurried;
   o->archive_open_ns = p->archive_open_ns; o->archive_bytes = p->st.archive_bytes;
   o->saves = p->st.saves; o->saves_failed = p->st.saves_failed; o->build_ns = p->st.build_ns;
   o->build_max_ns = p->st.build_max_ns;
   o->archive_hits = p->st.archive_hits; o->archived = p->st.archived;
   o->again = p->st.again; o->raised = p->st.raised; o->soon = p->st.soon;
}

void
kosm_host_pipelines_destroy(struct kosm_host_pipelines *p)
{
   if (!p)
      return;
   if (p->reporter)
      dispatch_source_cancel(p->reporter);
   kosm_host_pipelines_stopping(p);
   dispatch_group_wait(p->opened, DISPATCH_TIME_FOREVER);
   dispatch_group_wait(p->inflight, DISPATCH_TIME_FOREVER);
   /* A waiter may have finished the build while its original queue turn
    * was acquiring a slot. That turn still needs the owner's semaphore. */
   dispatch_sync(p->queue, ^{});
   dispatch_sync(p->soon, ^{});
   /* A delayed save can still be queued after the last build has finished. */
   dispatch_sync(p->save_queue, ^{
      if (p->delayed_save)
         dispatch_block_cancel(p->delayed_save);
      if (p->timed_save)
         dispatch_block_cancel(p->timed_save);
      p->delayed_save = p->timed_save = nil;
      save_now(p);
   });
   if (p->dump)
      fclose(p->dump);
   @autoreleasepool {
      if (p->recent) {
         for (unsigned i = 0; i < p->recent_cap; i++) {
            struct recent_render *slot = &p->recent[i];
            if (slot->pipeline)
               kosm_host_pipeline_release(slot->pipeline);
            slot->vs_lib = slot->fs_lib = nil;
            slot->vs_name = slot->fs_name = nil;
         }
         free(p->recent);
      }
      if (p->compute) {
         for (unsigned i = 0; i < p->compute_cap; i++) {
            struct recent_compute *slot = &p->compute[i];
            if (slot->pipeline)
               kosm_host_pipeline_release(slot->pipeline);
            slot->library = nil;
            slot->name = nil;
         }
         free(p->compute);
      }
      p->reporter = nil; p->dump_dir = nil; p->device = nil;
      p->compiler = nil; p->archiver = nil; p->serializer = nil;
      p->archives = nil; p->archive_urls = nil; p->retired_archives = nil;
      p->archive_used = nil; p->store = nil;
      p->opened = nil; p->options = nil; p->url = nil;
      if (p->work)
         [[NSFileManager defaultManager] removeItemAtURL:p->work error:nil];
      p->work = nil;
      p->queue = nil; p->soon = nil; p->urgent = nil; p->large = nil; p->large_held = nil; p->slots = nil;
      p->gate.again = nil; p->gate.held = nil;
      p->save_queue = nil; p->inflight = nil; p->libraries = nil;
      p->libraries_lru = nil;
   }
   free(p);
}
