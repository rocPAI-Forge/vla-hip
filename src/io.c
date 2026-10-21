#include "io.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void *vla_read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc(n > 0 ? (size_t)n : 1);
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

int vla_write_f32(const char *path, const float *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        perror(path);
        return -1;
    }
    const size_t w = fwrite(data, sizeof(float), n, f);
    fclose(f);
    return w == n ? 0 : -1;
}

int vla_guess_image_side(const char *dir) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/image0.rgb", dir);
    size_t sz = 0;
    void *img = vla_read_file(path, &sz);
    if (!img || sz % 3 != 0) {
        free(img);
        return -1;
    }
    free(img);
    const size_t px = sz / 3;
    const int side = (int)sqrt((double)px);
    if ((size_t)side * side * 3 != sz)
        return -1;
    return side;
}

int vla_load_inputs(const char *dir, int side, vla_inputs_host *in) {
    memset(in, 0, sizeof(*in));
    if (side <= 0) {
        side = vla_guess_image_side(dir);
        if (side <= 0) {
            fprintf(stderr, "inputs: cannot infer image side from %s/image0.rgb\n", dir);
            return -1;
        }
    }
    in->side = side;
    char path[4096];
    size_t sz = 0;
    for (int v = 0; v < VLA_MAX_VIEWS; ++v) {
        snprintf(path, sizeof(path), "%s/image%d.rgb", dir, v);
        uint8_t *img = vla_read_file(path, &sz);
        if (!img)
            break;
        if (sz != (size_t)side * side * 3) {
            fprintf(stderr, "inputs: %s is %zu bytes, expected %dx%dx3\n", path, sz, side, side);
            free(img);
            return -1;
        }
        in->images[in->n_views++] = img;
    }
    if (in->n_views == 0) {
        fprintf(stderr, "inputs: no image0.rgb in %s\n", dir);
        return -1;
    }
    snprintf(path, sizeof(path), "%s/tokens.i32", dir);
    in->tokens = vla_read_file(path, &sz);
    if (!in->tokens || sz == 0) {
        fprintf(stderr, "inputs: missing %s\n", path);
        return -1;
    }
    in->n_tokens = (int)(sz / 4);
    snprintf(path, sizeof(path), "%s/state.f32", dir);
    in->state = vla_read_file(path, &sz);
    in->n_state = in->state ? (int)(sz / 4) : 0;
    snprintf(path, sizeof(path), "%s/noise.f32", dir);
    in->noise = vla_read_file(path, &sz);
    in->n_noise = in->noise ? (int)(sz / 4) : 0;
    return 0;
}

void vla_free_inputs(vla_inputs_host *in) {
    for (int v = 0; v < in->n_views; ++v)
        free(in->images[v]);
    free(in->tokens);
    free(in->state);
    free(in->noise);
    memset(in, 0, sizeof(*in));
}

double vla_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}
