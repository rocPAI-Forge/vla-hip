#include "gguf.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    KV_U8 = 0, KV_I8, KV_U16, KV_I16, KV_U32, KV_I32, KV_F32, KV_BOOL,
    KV_STR, KV_ARR, KV_U64, KV_I64, KV_F64,
};

typedef struct {
    const uint8_t *p, *end;
    int bad;
} cursor;

static int need(cursor *c, size_t n) {
    if (c->bad || (size_t)(c->end - c->p) < n) {
        c->bad = 1;
        return 0;
    }
    return 1;
}

static uint64_t rd(cursor *c, size_t n) {
    uint64_t v = 0;
    if (!need(c, n))
        return 0;
    memcpy(&v, c->p, n);
    c->p += n;
    return v;
}

static char *rd_str(cursor *c) {
    const uint64_t n = rd(c, 8);
    if (!need(c, n))
        return NULL;
    char *s = malloc(n + 1);
    memcpy(s, c->p, n);
    s[n] = '\0';
    c->p += n;
    return s;
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
    case KV_U8: case KV_I8: case KV_BOOL: return 1;
    case KV_U16: case KV_I16: return 2;
    case KV_U32: case KV_I32: case KV_F32: return 4;
    case KV_U64: case KV_I64: case KV_F64: return 8;
    default: return 0;
    }
}

static void rd_value(cursor *c, uint32_t type, gguf_kv *kv) {
    if (type == KV_STR) {
        char *s = rd_str(c);
        if (kv) kv->s = s; else free(s);
        return;
    }
    if (type == KV_ARR) {
        const uint32_t et = (uint32_t)rd(c, 4);
        const uint64_t n  = rd(c, 8);
        if (kv && scalar_size(et)) {
            kv->arr = c->p;
            kv->arr_type = et;
            kv->arr_n = n;
        }
        for (uint64_t i = 0; i < n && !c->bad; ++i)
            rd_value(c, et, NULL);
        return;
    }
    const size_t sz = scalar_size(type);
    if (!sz) {
        c->bad = 1;
        return;
    }
    const uint64_t raw = rd(c, sz);
    if (!kv)
        return;
    switch (type) {
    case KV_F32: { float f; uint32_t u = (uint32_t)raw; memcpy(&f, &u, 4); kv->f = f; break; }
    case KV_F64: { double d; memcpy(&d, &raw, 8); kv->f = d; break; }
    default: kv->u = raw; kv->f = (double)raw; break;
    }
}

static size_t type_nbytes(uint32_t type, int64_t n) {
    switch (type) {
    case GGUF_T_F32:  return (size_t)n * 4;
    case GGUF_T_F16:
    case GGUF_T_BF16: return (size_t)n * 2;
    default: return 0;
    }
}

int gguf_open(gguf_file *g, const char *path) {
    memset(g, 0, sizeof(*g));
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) {
        perror(path);
        return -1;
    }
    struct stat st;
    fstat(g->fd, &st);
    g->size = (size_t)st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, g->fd, 0);
    if (g->map == MAP_FAILED) {
        perror("mmap");
        close(g->fd);
        return -1;
    }
    cursor c = { g->map, (const uint8_t *)g->map + g->size, 0 };
    if (rd(&c, 4) != 0x46554747u) { /* "GGUF" */
        fprintf(stderr, "gguf: %s: bad magic\n", path);
        return -1;
    }
    const uint32_t version = (uint32_t)rd(&c, 4);
    if (version < 2) {
        fprintf(stderr, "gguf: %s: unsupported version %u\n", path, version);
        return -1;
    }
    g->n_tensors = rd(&c, 8);
    g->n_kv      = rd(&c, 8);
    g->kv = calloc(g->n_kv, sizeof(gguf_kv));
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < g->n_kv && !c.bad; ++i) {
        gguf_kv *kv = &g->kv[i];
        kv->key  = rd_str(&c);
        kv->type = (uint32_t)rd(&c, 4);
        rd_value(&c, kv->type, kv);
        if (kv->key && !strcmp(kv->key, "general.alignment"))
            alignment = kv->u;
    }
    g->tensors = calloc(g->n_tensors, sizeof(gguf_tensor));
    for (uint64_t i = 0; i < g->n_tensors && !c.bad; ++i) {
        gguf_tensor *t = &g->tensors[i];
        t->name   = rd_str(&c);
        t->n_dims = (uint32_t)rd(&c, 4);
        for (int d = 0; d < 4; ++d)
            t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims && d < 4; ++d)
            t->ne[d] = (int64_t)rd(&c, 8);
        t->type   = (uint32_t)rd(&c, 4);
        t->offset = rd(&c, 8);
    }
    if (c.bad) {
        fprintf(stderr, "gguf: %s: truncated header\n", path);
        return -1;
    }
    size_t off = (size_t)(c.p - (const uint8_t *)g->map);
    off = (off + alignment - 1) / alignment * alignment;
    for (uint64_t i = 0; i < g->n_tensors; ++i) {
        gguf_tensor *t = &g->tensors[i];
        t->nbytes = type_nbytes(t->type, gguf_nelem(t));
        t->data   = (const uint8_t *)g->map + off + t->offset;
        if (off + t->offset + t->nbytes > g->size) {
            fprintf(stderr, "gguf: %s: tensor %s out of range\n", path, t->name);
            return -1;
        }
    }
    return 0;
}

void gguf_close(gguf_file *g) {
    for (uint64_t i = 0; i < g->n_kv; ++i) {
        free(g->kv[i].key);
        free(g->kv[i].s);
    }
    for (uint64_t i = 0; i < g->n_tensors; ++i)
        free(g->tensors[i].name);
    free(g->kv);
    free(g->tensors);
    if (g->map && g->map != MAP_FAILED)
        munmap(g->map, g->size);
    if (g->fd > 0)
        close(g->fd);
    memset(g, 0, sizeof(*g));
}

const gguf_tensor *gguf_find(const gguf_file *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; ++i)
        if (!strcmp(g->tensors[i].name, name))
            return &g->tensors[i];
    return NULL;
}

const gguf_kv *gguf_find_kv(const gguf_file *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; ++i)
        if (g->kv[i].key && !strcmp(g->kv[i].key, key))
            return &g->kv[i];
    return NULL;
}

int64_t gguf_u(const gguf_file *g, const char *key, int64_t def) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    return kv ? (int64_t)kv->u : def;
}

double gguf_f(const gguf_file *g, const char *key, double def) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    return kv ? kv->f : def;
}

int64_t gguf_nelem(const gguf_tensor *t) {
    return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
}

static float half_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            u = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000 | (man << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int gguf_read_f32(const gguf_tensor *t, float *dst) {
    const int64_t n = gguf_nelem(t);
    if (t->type == GGUF_T_F32) {
        memcpy(dst, t->data, (size_t)n * 4);
    } else if (t->type == GGUF_T_BF16) {
        const uint16_t *s = t->data;
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t)s[i] << 16;
            memcpy(&dst[i], &u, 4);
        }
    } else if (t->type == GGUF_T_F16) {
        const uint16_t *s = t->data;
        for (int64_t i = 0; i < n; ++i)
            dst[i] = half_to_f32(s[i]);
    } else {
        fprintf(stderr, "gguf: %s: unsupported type %u\n", t->name, t->type);
        return -1;
    }
    return 0;
}
