#ifndef VLA_GGUF_H
#define VLA_GGUF_H

#include <stddef.h>
#include <stdint.h>

enum {
    GGUF_T_F32  = 0,
    GGUF_T_F16  = 1,
    GGUF_T_BF16 = 30,
};

typedef struct {
    char     *name;
    uint32_t  n_dims;
    int64_t   ne[4];   /* ggml order: ne[0] is the contiguous dim */
    uint32_t  type;
    uint64_t  offset;  /* relative to the data section */
    const void *data;  /* into the mmap */
    size_t    nbytes;
} gguf_tensor;

typedef struct {
    char     *key;
    uint32_t  type;
    uint64_t  u;       /* integer / bool payloads */
    double    f;       /* float payloads */
    char     *s;       /* string payload */
    const void *arr;   /* array of scalars: elements in the mmap, NULL otherwise */
    uint32_t  arr_type;
    uint64_t  arr_n;
} gguf_kv;

typedef struct {
    int          fd;
    void        *map;
    size_t       size;
    gguf_kv     *kv;
    uint64_t     n_kv;
    gguf_tensor *tensors;
    uint64_t     n_tensors;
} gguf_file;

int  gguf_open(gguf_file *g, const char *path);
void gguf_close(gguf_file *g);

const gguf_tensor *gguf_find(const gguf_file *g, const char *name);
const gguf_kv     *gguf_find_kv(const gguf_file *g, const char *key);
int64_t gguf_u(const gguf_file *g, const char *key, int64_t def);
double  gguf_f(const gguf_file *g, const char *key, double def);
int64_t gguf_nelem(const gguf_tensor *t);

/* Reads an F32 / BF16 / F16 tensor into a host float array of nelem floats. */
int gguf_read_f32(const gguf_tensor *t, float *dst);

#endif
