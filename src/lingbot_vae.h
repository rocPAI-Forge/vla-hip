/* LingBot-VA video VAE encoder on the GPU (Wan 2.2 AutoencoderKLWan.encoder with its
 * streaming feature cache, then quant_conv and VA_Server.normalize_latents).
 *
 * A session is a reset, then encode calls in the order of the client: the episode's first
 * frame (one frame), then each cache update's frames (12 or 16). Each call continues the
 * stream exactly as upstream's feat_cache does, so the returned latents are the ones the
 * transformer's cache sees. Frames are two 128 px cameras (agentview first) as uint8
 * [2][F][128][128][3]; the latent is [48][F'][8][16] f32 holding bf16 values, F' = 1 for the
 * first call and F / 4 after it.
 */
#ifndef VLA_LINGBOT_VAE_H
#define VLA_LINGBOT_VAE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lb_vae lb_vae;

/* gguf: lingbot_va_vae_encoder_f32.gguf (Embodied.cpp's converter). */
lb_vae *lingbot_vae_open(const char *gguf, const char **err);
void lingbot_vae_close(lb_vae *v);

/* Start an episode: clears the streaming cache. */
void lingbot_vae_reset(lb_vae *v);

/* Encodes F frames (1 <= F <= 16) of both cameras. latent receives 48 * F' * 8 * 16 floats
 * (at most 48 * 16 * 128) and *out_frames the F'. Returns 0, or -1 on a bad argument or a
 * device error. */
int lingbot_vae_encode(lb_vae *v, const uint8_t *frames, int F, float *latent, int *out_frames);

#ifdef __cplusplus
}
#endif
#endif
