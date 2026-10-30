#ifndef VLA_IO_H
#define VLA_IO_H

#include <stddef.h>
#include <stdint.h>

#define VLA_MAX_VIEWS 4

/*
 * One prediction's inputs, as laid out in an inputs directory:
 *   image0.rgb .. imageN.rgb   u8 RGB, side x side x 3, interleaved
 *   tokens.i32                 language token ids
 *   state.f32                  raw proprioception (unnormalised)
 *   noise.f32                  [chunk, max_action_dim] initial noise
 * tests/gen_inputs.py writes them.
 */
typedef struct {
    int       n_views;
    int       side;
    uint8_t  *images[VLA_MAX_VIEWS];
    int32_t  *tokens;
    int       n_tokens;
    float    *state;
    int       n_state;
    float    *noise;
    int       n_noise;
    /* A non-NULL entry replaces images[v]: float RGB in [0, 1], same layout
     * (vla.cpp's VLA_PIXEL_F32_RGB_01). u8 / 255.0f gives the u8 results. */
    const float *images_f32[VLA_MAX_VIEWS];
} vla_inputs_host;

void *vla_read_file(const char *path, size_t *size);
int   vla_write_f32(const char *path, const float *data, size_t n);
/* side<=0: infer sqrt(nbytes/3) from image0.rgb */
int   vla_guess_image_side(const char *dir);
int   vla_load_inputs(const char *dir, int side, vla_inputs_host *in);
void  vla_free_inputs(vla_inputs_host *in);
double vla_now_ms(void);

#endif
