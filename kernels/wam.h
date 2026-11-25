/* LingBot-VA (world-action model) device kernels. A separate graph family:
 * nothing here is shared with the VLA kernels (AGENTS.md). Activations are
 * bf16 (uint16 bit patterns) in storage and f32 in arithmetic, rounded where
 * the upstream PyTorch bf16 model rounds. */
#ifndef WAM_KERNELS_H
#define WAM_KERNELS_H

#include <stdint.h>
#include <hip/hip_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LayerNorm over D (no affine), then x * (1 + scale) + shift with
 * scale = sst[ia] + tp[frame][ia] and shift = sst[ib] + tp[frame][ib]; the
 * token's frame is (row % N) / tpf. tp is [F][6][D] bf16, sst [6][D] bf16. */
void wam_ln_adaln(const uint16_t *x, uint16_t *out, const uint16_t *sst, const uint16_t *tp,
                  int R, int N, int tpf, int ia, int ib, int D, hipStream_t s);

/* LayerNorm with weight and bias (f32 math, one rounding). */
void wam_ln_affine(const uint16_t *x, uint16_t *out, const uint16_t *w, const uint16_t *b,
                   int R, int D, hipStream_t s);

/* The output head's LayerNorm: shift = sst_out[0] + temb[frame], scale = sst_out[1] + temb[frame]. */
void wam_ln_final(const uint16_t *x, uint16_t *out, const uint16_t *sst_out, const uint16_t *temb,
                  int R, int N, int tpf, int D, hipStream_t s);

/* RMSNorm over D: bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w), in place is allowed. */
void wam_rmsnorm(const uint16_t *x, uint16_t *out, const uint16_t *w, int R, int D, float eps,
                 hipStream_t s);

/* Interleaved-pair rotary embedding on R rows of D = heads * dh values. cos_tab / sin_tab are
 * [N][dh / 2] f32, the same for every head; row r uses token r % N. */
void wam_rope(uint16_t *x, const float *cos_tab, const float *sin_tab, int R, int N, int D, int dh,
              hipStream_t s);

/* h = bf16(h + a * (sst[idx] + tp[frame][idx])) in place (gated residual). */
void wam_residual_gate(uint16_t *h, const uint16_t *a, const uint16_t *sst, const uint16_t *tp,
                       int R, int N, int tpf, int idx, int D, hipStream_t s);

/* h = bf16(h + a) in place. */
void wam_residual_add(uint16_t *h, const uint16_t *a, int n, hipStream_t s);

/* out = bf16(acc + bias) with act: 0 none, 1 gelu-tanh of the rounded value, 2 silu of it. */
void wam_bias_act(const float *acc, const uint16_t *bias, uint16_t *out, int R, int n, int act,
                  hipStream_t s);

/* out = bf16(silu(in)) for n bf16 values. */
void wam_silu(const uint16_t *in, uint16_t *out, int n, hipStream_t s);

/* pool[b][slots[i]] = src[b][i] for b < B, i < N; pool is [B][cap][D]. */
void wam_scatter_rows(const uint16_t *src, uint16_t *pool, const int *slots, int B, int N, int cap,
                      int D, hipStream_t s);

/* dst[b][j] = pool[b][valid[j]] for j < L. */
void wam_gather_rows(const uint16_t *pool, const int *valid, uint16_t *dst, int B, int L, int cap,
                     int D, hipStream_t s);

/* P = bf16(softmax_row(S * scale)) for S [H][N][L] f32. */
void wam_softmax(const float *S, uint16_t *P, int H, int N, int L, float scale, hipStream_t s);

/* dst = bf16(src) for n values. */
void wam_f32_to_bf16(const float *src, uint16_t *dst, int n, hipStream_t s);

/* Strided-batched attention on one batch element: Q [N][D], K/V [L][D] (bf16, row stride D),
 * out [N][D] bf16. S and P are scratch [H][N][L] (f32 / bf16), O32 scratch [N][D] f32. */
int wam_attention(void *blas, const uint16_t *Q, const uint16_t *K, const uint16_t *V,
                  uint16_t *out, float *S, uint16_t *P, float *O32, int N, int L, int D, int H,
                  hipStream_t s);

#ifdef __cplusplus
}
#endif
#endif
