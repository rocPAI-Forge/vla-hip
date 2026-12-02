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

/* RMSNorm over D with every step rounded to bf16 (torch 2.5 on bf16), in place is allowed. */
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

/* Y[T][N] = act(bf16(X[T][K] W[N][K]^T + bias)) on WMMA, bf16 out (act as wam_bias_act).
 * Returns -1 (nothing launched) when K is not a multiple of 32. */
int wam_gemm(const uint16_t *W, const uint16_t *X, const uint16_t *bias, uint16_t *Y, int T, int K,
             int N, int act, hipStream_t s);

/* wam_gemm with row strides (elements): rows 4 KB apart alias DRAM channels, so the
 * K = 14336 operands are kept with padded rows. */
int wam_gemm_ld(const uint16_t *W, int ldw, const uint16_t *X, int ldx, const uint16_t *bias,
                uint16_t *Y, int ldy, int T, int K, int N, int act, hipStream_t s);

/* int8 weights (W8A16): S[n][g] = max |W[n][128g .. +128)| / 127 (S holds N * K/128 floats),
 * Q[n][k] = clamp(rint(W[n][k] / S[n][k/128])), from a bf16 [N][K] matrix with row stride ldw;
 * K % 128 == 0. */
int wam_quant_i8(const uint16_t *W, int ldw, int8_t *Q, float *S, int N, int K, hipStream_t s);
/* Y[T][N] = act(bf16(X W^T + bias)), W = bf16(Q * S), T <= 32, Q dense [N][K]. */
int wam_gemm_i8_ld(const int8_t *Wq, const float *S, const uint16_t *X, int ldx, const uint16_t *bias,
                   uint16_t *Y, int ldy, int T, int K, int N, int act, hipStream_t s);

/* dst = bf16(src) for n values. */
void wam_f32_to_bf16(const float *src, uint16_t *dst, int n, hipStream_t s);

/* Key blocks of PyTorch's CPU flash attention (kv_split_size) and the most a call may have. */
#define WAM_KVB 512
#define WAM_MAXB 8
/* Row stride of P and VT for L keys. */
#define WAM_LPAD(L) (((L) + 15) & ~15)

/* VT[b][c][l] = pool[b][valid[l]][c] for l < L and 0 up to Lp (the transposed values). */
void wam_gather_vt(const uint16_t *pool, const int *valid, uint16_t *VT, int B, int L, int Lp,
                   int cap, int D, hipStream_t s);

/* VT[b][c][pos[i]] = src[b][i][c] for i < N: rows of a step into the transposed values. */
void wam_scatter_vt(const uint16_t *src, uint16_t *VT, const int *pos, int B, int N, int Lp, int D,
                    hipStream_t s);

/* VT[c][l] = V[l][c] for V [L][D], L and D multiples of 32. */
void wam_transpose(const uint16_t *V, uint16_t *VT, int L, int D, hipStream_t s);

/* Attention on one batch element as PyTorch's CPU flash attention computes it: Q [N][D],
 * K [L][D] (bf16, row stride D), VT [D][WAM_LPAD(L)] (values transposed, zero past L),
 * out [N][D] bf16. Scratch: S [H][N][L] f32, P [H][N][WAM_LPAD(L)] bf16,
 * O32 [WAM_MAXB][N][D] f32, stat [2][H][N][WAM_MAXB] f32. */
/* The same result, bitwise, in one kernel with no scratch, for B batch elements at once
 * (Q and out [B][N][D], K [B][L][D], VT [B][D][WAM_LPAD(L)]). */
int wam_attention_fused(const uint16_t *Q, const uint16_t *K, const uint16_t *VT, uint16_t *out,
                        int B, int N, int L, int D, int H, hipStream_t s);

int wam_attention(const uint16_t *Q, const uint16_t *K, const uint16_t *VT, uint16_t *out, float *S,
                  uint16_t *P, float *O32, float *stat, int N, int L, int D, int H, hipStream_t s);

/* ---- video VAE encoder (lingbot_vae.c). Channel-last activations [B][T][H][W][C], B = 2. ---- */

/* [B][T][64][64][12] bf16 patches from uint8 frames [B][T][128][128][3]. */
void wam_vae_stage(const uint8_t *fr, uint16_t *out, int B, int T, hipStream_t s);

/* Channel RMSNorm of V rows of C (F.normalize * sqrt(C) * gamma, bf16 steps). */
void wam_vae_rmsnorm(const uint16_t *x, uint16_t *out, const uint16_t *g, int V, int C,
                     hipStream_t s);

/* im2col rows [row0, row0 + rows) of a conv over src [B][Tb][H][W][C] (K = C*KT*KH*KW padded
 * to Kp columns; the caller zeroes X). */
void wam_vae_im2col(const uint16_t *src, uint16_t *X, int row0, int rows, int Tb, int H, int W,
                    int C, int To, int Ho, int Wo, int KT, int KH, int KW, int st_t, int st_h,
                    int st_w, int ph, int pw, int Kp, hipStream_t s);

/* The shortcut AvgDown3D of a residual down block (see the kernel). */
void wam_vae_avgdown(const uint16_t *src, uint16_t *dst, int B, int T, int H, int W, int C,
                     int Cout, int ft, int fs, int padT, int To, int Ho, int Wo, hipStream_t s);

/* Spatial attention per frame over HW <= 64 positions: qkv [V][3C] -> out [V][C]. */
void wam_vae_attn(const uint16_t *qkv, uint16_t *out, int V, int HW, int C, hipStream_t s);

/* Latent [48][T][8][16] f32 (bf16 values) from mu of [B][T][8][8][96] bf16. */
void wam_vae_latent(const uint16_t *mu, float *lat, const float *mean, const float *inv, int T,
                    hipStream_t s);

/* ---- UMT5-XXL encoder (lingbot_t5.c): 4096 wide, 64 heads of 64. ---- */

/* UMT5LayerNorm over R rows of D (f32 variance, two bf16 roundings). */
void wam_t5_norm(const uint16_t *x, uint16_t *out, const uint16_t *w, int R, int D, float eps,
                 hipStream_t s);
/* Self-attention of T rows q, k, v [T][4096]; row r attends to the rows of its own sequence
 * (sequence seq[r] spans rows off[seq] .. off[seq + 1]); rel is the layer's [32][64] bias table. */
void wam_t5_attn(const uint16_t *q, const uint16_t *k, const uint16_t *v, const uint16_t *rel,
                 uint16_t *out, const int *off, const int *seq, int T, hipStream_t s);
/* out = bf16(bf16(gelu_new(a)) * b) for n values. */
void wam_t5_geglu(const uint16_t *a, const uint16_t *b, uint16_t *out, size_t n, hipStream_t s);

#ifdef __cplusplus
}
#endif
#endif
