/* LingBot-VA (world-action model, arch lingbot_va): the transformer on the GPU.
 *
 * A session is a reset with the prompt's UMT5 embeddings, then predict and
 * cache-update calls in the order of the client (predict, execute the chunk,
 * cache update with the frames seen and the chunk, predict, ...). The text
 * encoder (lingbot_t5.h) and the video VAE (lingbot_vae.h) are separate modules of
 * the same library: their outputs come in as inputs (python/lingbot_export.py also
 * records them from the reference).
 *
 * Shapes: video latent [48][F][8][16] (two 128 px views side by side), action
 * chunk [30][4][4] (channel, frame, step) with 7 used channels. Latents and
 * actions are passed as f32 holding bf16 values.
 */
#ifndef VLA_LINGBOT_H
#define VLA_LINGBOT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lingbot lingbot;

/* gguf: lingbot_va_transformer_bf16.gguf. norm: 60 f32, q01[30] then q99[30]
 * (the checkpoint's action statistics, va_libero_cfg.norm_stat). */
lingbot *lingbot_open(const char *gguf, const char *norm, const char **err);
void lingbot_close(lingbot *m);

/* Start an episode: the prompt's UMT5 embeddings [512][4096] as bf16 bits, the
 * conditional and the empty (CFG) prompt. Clears the KV cache. */
int lingbot_reset(lingbot *m, const uint16_t *text_cond, const uint16_t *text_uncond);

/* One chunk. init_latent [48][1][8][16] is the first observation's latent and
 * is required at frame_st_id 0 (NULL afterwards). noise_lat [48][4][8][16],
 * noise_act [30][4][4]. Writes out_act [7][4][4] and out_lat [48][4][8][16]. */
int lingbot_predict(lingbot *m, const float *init_latent, const float *noise_lat,
                    const float *noise_act, float *out_act, float *out_lat);

/* Adds the frames seen during the chunk: latent [48][F][8][16] (F = 3 or 4 key
 * frames' latent), and the executed chunk state [7][4][4]. */
int lingbot_cache_update(lingbot *m, const float *latent, int F, const float *state);

int lingbot_frame_st(const lingbot *m);

#ifdef __cplusplus
}
#endif
#endif
