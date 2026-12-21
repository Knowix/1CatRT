// SPDX-License-Identifier: Apache-2.0
// engram_qd_bench.c - random 4 KiB O_DIRECT read rate of the Engram table file against queue depth (CPU only, read only).
//
//   engram_qd_bench FILE BASE BYTES SEED pread THREADS SECONDS   blocking pread, THREADS plain threads (queue depth = THREADS)
//   engram_qd_bench FILE BASE BYTES SEED uring QD SECONDS        io_uring (raw system calls), one thread, QD reads in flight
//
// Reads are uniform over the whole 4 KiB pages inside [BASE, BASE + BYTES). One line per run: rate, latency percentiles, CPU time,
// and the device's own counters: `other` = reads / written MiB the device served beyond this process (contention check).
// build: gcc -O2 -pthread -o engram_qd_bench engram_qd_bench.c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define PAGE 4096u
#define NB 4096  // latency buckets of 4 us; the last one is open

static int fd;
static uint64_t base, pages, seed;
static double secs;
static _Atomic uint64_t hist[NB];

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static uint64_t next(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static void die(const char* what, int e) {
    fprintf(stderr, "%s: %s\n", what, strerror(e));
    exit(1);
}
// A failed or short read: say which, where, and what a plain pread of the same page gives, then stop.
static void bad_read(uint64_t at, int res) {
    void* b;
    if (posix_memalign(&b, PAGE, PAGE)) die("alloc", ENOMEM);
    ssize_t r = pread(fd, b, PAGE, (off_t) at);
    int e = errno;
    fprintf(stderr, "read at %llu: %s %d; pread of the same page: %lld%s%s\n", (unsigned long long) at,
            res < 0 ? strerror(-res) : "short,", res, (long long) r, r < 0 ? " " : "", r < 0 ? strerror(e) : "");
    exit(1);
}
static void rec(double s) {
    uint64_t b = (uint64_t) (s * 1e6 / 4);
    atomic_fetch_add_explicit(&hist[b < NB ? b : NB - 1], 1, memory_order_relaxed);
}
static uint64_t off(uint64_t* s) { return base + (next(s) % pages) * PAGE; }

static void dev(uint64_t* rd, uint64_t* wr) {  // whole-disk nvme lines only (nvme0n1, not its partitions)
    FILE* f = fopen("/proc/diskstats", "r");
    char l[512], n[64];
    unsigned long long v[7];
    *rd = *wr = 0;
    while (f && fgets(l, sizeof l, f))
        if (sscanf(l, "%*u %*u %63s %llu %llu %llu %llu %llu %llu %llu", n, v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6) == 8 &&
            !strncmp(n, "nvme", 4) && !strchr(n, 'p'))
            *rd += v[0], *wr += v[6] / 2048;
    if (f) fclose(f);
}

typedef struct { uint64_t seed, n; double end; } Job;
static void* pread_main(void* p) {
    Job* j = p;
    void* b;
    if (posix_memalign(&b, PAGE, PAGE)) die("alloc", ENOMEM);
    for (double t = now(); t < j->end; j->n++) {
        uint64_t at = off(&j->seed);
        ssize_t r = pread(fd, b, PAGE, (off_t) at);
        if (r != PAGE) bad_read(at, r < 0 ? -errno : (int) r);
        double e = now();
        rec(e - t);
        t = e;
    }
    free(b);
    return NULL;
}
static uint64_t run_pread(int threads) {
    pthread_t* th = calloc(threads, sizeof *th);
    Job* j = calloc(threads, sizeof *j);
    double end = now() + secs;
    uint64_t n = 0;
    for (int i = 0; i < threads; i++) {
        j[i] = (Job){seed + 1000003ull * i, 0, end};
        int e = pthread_create(&th[i], NULL, pread_main, &j[i]);
        if (e) die("thread", e);
    }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL), n += j[i].n;
    return n;
}

static uint64_t run_uring(unsigned qd) {
    struct io_uring_params p = {0};
    int r = syscall(SYS_io_uring_setup, qd, &p);
    if (r < 0) die("io_uring_setup", errno);
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) die("io_uring: no single mmap", ENOTSUP);
    size_t a = p.sq_off.array + p.sq_entries * 4, c = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    int pr = PROT_READ | PROT_WRITE, fl = MAP_SHARED | MAP_POPULATE;
    char* q = mmap(0, a > c ? a : c, pr, fl, r, IORING_OFF_SQ_RING);
    struct io_uring_sqe* sq = mmap(0, p.sq_entries * sizeof *sq, pr, fl, r, IORING_OFF_SQES);
    if (q == MAP_FAILED || sq == MAP_FAILED) die("mmap", errno);
    _Atomic uint32_t *stail = (void*) (q + p.sq_off.tail), *chead = (void*) (q + p.cq_off.head), *ctail = (void*) (q + p.cq_off.tail);
    uint32_t *arr = (void*) (q + p.sq_off.array), sm = *(uint32_t*) (q + p.sq_off.ring_mask), cm = *(uint32_t*) (q + p.cq_off.ring_mask);
    struct io_uring_cqe* cq = (void*) (q + p.cq_off.cqes);
    char* buf;
    if (posix_memalign((void**) &buf, PAGE, (size_t) qd * PAGE)) die("alloc", ENOMEM);
    double *t0 = calloc(qd, sizeof *t0), end = now() + secs;
    unsigned *fr = calloc(qd, sizeof *fr), nf = qd, fly = 0;
    uint64_t* at = calloc(qd, sizeof *at);
    for (unsigned i = 0; i < qd; i++) fr[i] = i;
    uint64_t n = 0, s = seed;
    for (;;) {
        double t = now();
        unsigned sub = 0;
        uint32_t tail = atomic_load_explicit(stail, memory_order_relaxed);
        for (; t < end && nf; sub++, tail++) {
            unsigned i = fr[--nf], k = tail & sm;
            sq[k] = (struct io_uring_sqe){.opcode = IORING_OP_READ, .fd = fd, .off = off(&s),
                                          .addr = (uint64_t) (buf + (size_t) i * PAGE), .len = PAGE, .user_data = i};
            arr[k] = k;
            t0[i] = t, at[i] = sq[k].off;
        }
        atomic_store_explicit(stail, tail, memory_order_release);
        fly += sub;
        if (!fly) break;
        int g = syscall(SYS_io_uring_enter, r, sub, 1, IORING_ENTER_GETEVENTS, NULL, 0);
        if (g < 0 && errno != EINTR) die("io_uring_enter", errno);
        if (g >= 0 && (unsigned) g != sub) die("io_uring_enter: short submit", EAGAIN);
        t = now();
        uint32_t h = atomic_load_explicit(chead, memory_order_relaxed);
        for (; h != atomic_load_explicit(ctail, memory_order_acquire); h++) {
            struct io_uring_cqe* e = &cq[h & cm];
            if (e->res != (int) PAGE) bad_read(at[e->user_data], e->res);
            rec(t - t0[e->user_data]);
            fr[nf++] = (unsigned) e->user_data;
            fly--, n++;
        }
        atomic_store_explicit(chead, h, memory_order_release);
    }
    close(r);
    return n;
}
static double pct(uint64_t n, double q) {
    uint64_t c = 0;
    for (int i = 0; i < NB; i++)
        if ((c += hist[i]) >= (uint64_t) (q * n + 0.5)) return i * 4 + 2;
    return NB * 4;
}

int main(int c, char** v) {
    if (c != 8) return fprintf(stderr, "usage: FILE BASE BYTES SEED pread|uring DEPTH SECONDS\n"), 2;
    int depth = atoi(v[6]);
    uint64_t from = strtoull(v[2], 0, 10), end = from + strtoull(v[3], 0, 10);
    base = (from + PAGE - 1) / PAGE * PAGE;
    if (end < base + PAGE) return fprintf(stderr, "no whole page in the range\n"), 2;
    pages = (end - base) / PAGE;
    seed = strtoull(v[4], 0, 10) * 0x100000001B3ull;
    secs = atof(v[7]);
    int ur = !strcmp(v[5], "uring");
    if ((!ur && strcmp(v[5], "pread")) || depth < 1 || depth > 4096 || secs <= 0 || secs > 30) return fprintf(stderr, "bad arguments\n"), 2;
    if ((fd = open(v[1], O_RDONLY | O_DIRECT)) < 0) die(v[1], errno);
    uint64_t r0, w0, r1, w1;
    struct rusage u;
    dev(&r0, &w0);
    double t = now();
    uint64_t n = ur ? run_uring(depth) : run_pread(depth);
    t = now() - t;
    dev(&r1, &w1);
    getrusage(RUSAGE_SELF, &u);
    double cpu = u.ru_utime.tv_sec + u.ru_stime.tv_sec + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1e-6;
    printf("%-5s %4d  %8.0f reads/s  lat us p50 %5.0f p90 %5.0f p99 %6.0f  cpu %.2f cores  %.1f s  other: %lld reads, %llu MiB written\n",
           v[5], depth, n / t, pct(n, .5), pct(n, .9), pct(n, .99), cpu / t, t, (long long) (r1 - r0) - (long long) n,
           (unsigned long long) (w1 - w0));
    return 0;
}
