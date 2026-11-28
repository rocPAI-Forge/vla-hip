/* lingbot-hip: LingBot-VA's transformer on the GPU over a recorded session.
 *
 *   lingbot-hip --gguf lingbot_va_transformer_bf16.gguf --session DIR [--variant V] [--quiet]
 *
 * DIR is python/lingbot_export.py's output (manifest.txt, norm_stat.f32, the
 * text embeddings, one directory per request). Each predict writes
 * DIR/<req>/out_act.f32 and out_lat.f32 next to the reference's exp_*;
 * tests/compare_lingbot.py scores them. --variant V runs every predict on the request's
 * noise_*_V.f32 and writes out_*_V.f32: alt (another draw) and ulp (one element one ulp
 * up) are the gate's noise floor and sensitivity. --out PREFIX writes PREFIX_<req>_act.T.f32
 * and PREFIX_<req>_lat.T.f32 instead (T from --tag, 0 by default), leaving the session alone:
 * tests/bitwise.sh uses it.
 *
 *   lingbot-hip --gguf G --session DIR --bench N [--fill K]
 *
 * times the steady state: the session's text and its first request's inputs, then K + N
 * chunks (default K = 15, when the KV cache is full), each a predict followed by a cache
 * update with the predicted latent and actions (no VAE, no environment). Prints the
 * predict time's p50, p95 and mean over the last N, and the first chunk's. */
#include "lingbot.h"

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

#define CH 48
#define PX 128
#define TXT_BYTES ((size_t)512 * 4096 * 2)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void *read_exact(const char *dir, const char *name, size_t bytes) {
    char path[1600];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "lingbot-hip: cannot open %s\n", path);
        return NULL;
    }
    void *p = malloc(bytes);
    if (p && fread(p, 1, bytes, f) != bytes) {
        fprintf(stderr, "lingbot-hip: %s is shorter than %zu bytes\n", path, bytes);
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

static int write_file(const char *dir, const char *name, const void *p, size_t bytes) {
    char path[1900];
    if (dir[0]) snprintf(path, sizeof path, "%s/%s", dir, name);
    else snprintf(path, sizeof path, "%s", name);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t n = fwrite(p, 1, bytes, f);
    fclose(f);
    return n == bytes ? 0 : -1;
}

static char g_sfx[40]; /* "" or "_<variant>" */
static const char *g_out, *g_tag; /* --out PREFIX [--tag T]: PREFIX_<request>_<act|lat>.T.f32 */

static void *read_v(const char *dir, const char *stem, size_t bytes) {
    char nm[96];
    snprintf(nm, sizeof nm, "%s%s.f32", stem, g_sfx);
    return read_exact(dir, nm, bytes);
}

static int write_v(const char *dir, const char *stem, const void *p, size_t bytes) {
    char nm[96];
    if (g_out) {
        const char *req = strrchr(dir, '/');
        char path[1800];
        snprintf(path, sizeof path, "%s_%s_%s.%s.f32", g_out, req ? req + 1 : dir, stem + 4, g_tag ? g_tag : "0");
        return write_file("", path, p, bytes);
    }
    snprintf(nm, sizeof nm, "%s%s.f32", stem, g_sfx);
    return write_file(dir, nm, p, bytes);
}

static int run_predict(lingbot *m, const char *dir, int st, int quiet, double *ms) {
    float *nl = read_v(dir, "noise_lat", (size_t)CH * 4 * PX * 4);
    float *na = read_v(dir, "noise_act", (size_t)30 * 16 * 4);
    float *init = st == 0 ? read_exact(dir, "init.f32", (size_t)CH * PX * 4) : NULL;
    float oa[7 * 16];
    float *ol = malloc(sizeof(float) * CH * 4 * PX);
    int rc = -1;
    if (nl && na && (st != 0 || init) && ol) {
        double t0 = now_ms();
        rc = lingbot_predict(m, init, nl, na, oa, ol);
        *ms = now_ms() - t0;
        if (rc == 0 && (write_v(dir, "out_act", oa, sizeof oa) ||
                        write_v(dir, "out_lat", ol, sizeof(float) * CH * 4 * PX)))
            rc = -1;
        if (!quiet) printf("predict %s  st %d  %.1f ms\n", dir, st, *ms);
    }
    free(nl);
    free(na);
    free(init);
    free(ol);
    return rc;
}

static int run_cache(lingbot *m, const char *dir, int F, int quiet, double *ms) {
    float *lat = read_exact(dir, "latent.f32", (size_t)CH * F * PX * 4);
    float *state = read_exact(dir, "state.f32", (size_t)7 * 16 * 4);
    int rc = -1;
    if (lat && state) {
        double t0 = now_ms();
        rc = lingbot_cache_update(m, lat, F, state);
        *ms = now_ms() - t0;
        if (!quiet) printf("cache   %s  F %d  %.1f ms  -> st %d\n", dir, F, *ms, lingbot_frame_st(m));
    }
    free(lat);
    free(state);
    return rc;
}

/* K + N chunks of predict + cache update on one request's inputs. */
static int run_bench(lingbot *m, const char *session, int fill, int n) {
    char dir[1200];
    snprintf(dir, sizeof dir, "%s/req_000", session);
    float *nl = read_exact(dir, "noise_lat.f32", (size_t)CH * 4 * PX * 4);
    float *na = read_exact(dir, "noise_act.f32", (size_t)30 * 16 * 4);
    float *init = read_exact(dir, "init.f32", (size_t)CH * PX * 4);
    float *ol = malloc(sizeof(float) * CH * 4 * PX), *lat = malloc(sizeof(float) * CH * 4 * PX);
    int total = fill + n;
    double *tp = calloc(total, sizeof(double)), *tc = calloc(total, sizeof(double));
    float oa[7 * 16];
    uint64_t h = 1469598103934665603ull; /* FNV-1a of every chunk's outputs: equal builds print equal sums */
    int rc = nl && na && init && ol && lat && tp && tc ? 0 : -1;
    for (int c = 0; rc == 0 && c < total; c++) {
        double t0 = now_ms();
        rc = lingbot_predict(m, c == 0 ? init : NULL, nl, na, oa, ol);
        tp[c] = now_ms() - t0;
        if (rc) break;
        for (size_t i = 0; i < sizeof oa; i++) h = (h ^ ((const uint8_t *)oa)[i]) * 1099511628211ull;
        for (size_t i = 0; i < sizeof(float) * CH * 4 * PX; i++) h = (h ^ ((const uint8_t *)ol)[i]) * 1099511628211ull;
        int F = c == 0 ? 3 : 4; /* the first update carries 3 frames, then 4, as the client's */
        for (int ch = 0; ch < CH; ch++) memcpy(lat + (size_t)ch * F * PX, ol + (size_t)ch * 4 * PX, sizeof(float) * F * PX);
        t0 = now_ms();
        rc = lingbot_cache_update(m, lat, F, oa);
        tc[c] = now_ms() - t0;
    }
    if (rc == 0) {
        double *t = tp + fill, mean = 0, cm = 0, first = tp[0];
        for (int i = 0; i < n; i++) mean += t[i], cm += tc[fill + i];
        qsort(t, n, sizeof(double), cmp_d);
        printf("lingbot_ms p50=%.1f p95=%.1f mean=%.1f first=%.1f cache=%.1f chunks=%d+%d sum=%016llx\n", t[n / 2],
               t[(int)(0.95 * (n - 1) + 0.5)], mean / n, first, cm / n, fill, n, (unsigned long long)h);
    }
    free(nl); free(na); free(init); free(ol); free(lat); free(tp); free(tc);
    return rc;
}

int main(int argc, char **argv) {
    const char *gguf = NULL, *session = NULL;
    int quiet = 0, bench = 0, fill = 15;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gguf") && i + 1 < argc) gguf = argv[++i];
        else if (!strcmp(argv[i], "--session") && i + 1 < argc) session = argv[++i];
        else if (!strcmp(argv[i], "--quiet")) quiet = 1;
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) g_out = argv[++i];
        else if (!strcmp(argv[i], "--tag") && i + 1 < argc) g_tag = argv[++i];
        else if (!strcmp(argv[i], "--fill") && i + 1 < argc) fill = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--variant") && i + 1 < argc) snprintf(g_sfx, sizeof g_sfx, "_%s", argv[++i]);
        else gguf = NULL, session = NULL, i = argc;
    }
    if (!gguf || !session) {
        fprintf(stderr, "usage: lingbot-hip --gguf G --session DIR [--variant V] [--quiet] [--bench N [--fill K]] [--out PREFIX [--tag T]]\n");
        return 2;
    }
    char path[1200];
    snprintf(path, sizeof path, "%s/norm_stat.f32", session);
    const char *err = NULL;
    lingbot *m = lingbot_open(gguf, path, &err);
    if (!m) {
        fprintf(stderr, "lingbot-hip: %s\n", err ? err : "open failed");
        return 1;
    }
    snprintf(path, sizeof path, "%s/manifest.txt", session);
    FILE *man = fopen(path, "r");
    if (!man) {
        fprintf(stderr, "lingbot-hip: no manifest at %s\n", path);
        lingbot_close(m);
        return 1;
    }
    char line[1024], kind[32], a[256], b[256], dir[1200];
    int rc = 0, np = 0, nc = 0;
    double tp = 0, tc = 0, ms = 0;
    while (rc == 0 && fgets(line, sizeof line, man)) {
        if (sscanf(line, "%31s %255s %255s", kind, a, b) != 3) continue;
        if (!strcmp(kind, "text")) {
            uint16_t *c = read_exact(session, a, TXT_BYTES);
            uint16_t *u = read_exact(session, b, TXT_BYTES);
            rc = !c || !u || lingbot_reset(m, c, u) != 0;
            free(c);
            free(u);
            if (bench && rc == 0) {
                rc = run_bench(m, session, fill, bench) != 0;
                break;
            }
            continue;
        }
        snprintf(dir, sizeof dir, "%s/%s", session, a);
        if (!strcmp(kind, "predict")) {
            rc = run_predict(m, dir, atoi(b), quiet, &ms) != 0;
            tp += ms;
            np++;
        } else if (!strcmp(kind, "cache")) {
            rc = run_cache(m, dir, atoi(b), quiet, &ms) != 0;
            tc += ms;
            nc++;
        }
    }
    fclose(man);
    if (np) printf("predict mean %.1f ms over %d, cache update mean %.1f ms over %d\n", tp / np, np,
                   nc ? tc / nc : 0.0, nc);
    lingbot_close(m);
    if (rc) fprintf(stderr, "lingbot-hip: failed\n");
    return rc ? 1 : 0;
}
