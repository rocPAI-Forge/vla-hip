#ifndef VLA_KERNELS_H
#define VLA_KERNELS_H

#include <hip/hip_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Layouts: activations are row-major [rows][cols] f32 (a row is a token);
 * GEMM-side activations are the same layout in bf16 (uint16_t). A head-split
 * tensor [T][H][D] is a row of H*D with heads contiguous, at row stride ld.
 */

void vk_f32_to_bf16(const float *x, uint16_t *y, int64_t n, hipStream_t s);

/* y = rmsnorm(x) * w, written to yf (f32) and/or yb (bf16); either may be NULL. */
void vk_rmsnorm_ld(const float *x, const float *w, float *yf, uint16_t *yb, int yb_ld, int rows,
                   int cols, float eps, hipStream_t s);
void vk_rmsnorm(const float *x, const float *w, float *yf, uint16_t *yb,
                int rows, int cols, float eps, hipStream_t s);

/* y = layernorm(x) * w + b, written to yf and/or yb. */
void vk_layernorm(const float *x, const float *w, const float *b, float *yf, uint16_t *yb,
                  int rows, int cols, float eps, hipStream_t s);

/* x[r][c] += b[c] over a [rows][cols] block at row stride ld. */
void vk_bias(float *x, const float *b, int rows, int cols, int ld, hipStream_t s);

/* x[r][c] = silu(x[r][c] + b[c]). */
void vk_bias_silu(float *x, const float *b, int rows, int cols, int ld, hipStream_t s);

/* y = bf16(gelu_tanh(x + b)); fp16_lut mimics ggml-cpu's fp16 GELU table. */
void vk_bias_gelu_bf16(const float *x, const float *b, uint16_t *y, int rows, int cols,
                       int fp16_lut, hipStream_t s);
/* Same, y rows ldy apart; columns [cols, ldy) are left untouched. */
void vk_bias_gelu_bf16_ld(const float *x, const float *b, uint16_t *y, int ldy, int rows,
                          int cols, int fp16_lut, hipStream_t s);

/* gu row = [gate(inter) | up(inter)]; y = bf16(silu(gate) * up). */
void vk_silu_mul_bf16(const float *gu, uint16_t *y, int rows, int inter, hipStream_t s);

/* gate/up are [rows][inter]; y = bf16(gelu_tanh(gate) * up). */
void vk_geglu_bf16(const float *gate, const float *up, uint16_t *y, int rows, int inter,
                   hipStream_t s);

void vk_geglu_f32(const float *gate, const float *up, float *y, int rows, int inter,
                  hipStream_t s);

/*
 * gu row = 32-column groups [gate(16) | up(16)] (gate / up weight rows
 * interleaved in 16-row groups); y (rows y_ld apart) = bf16(gelu_tanh(gate) * up).
 */
void vk_geglu_il16_bf16(const float *gu, uint16_t *y, int y_ld, int rows, int inter,
                        hipStream_t s);

/* gu row = [gate(inter) | up(inter)]; y (rows y_ld apart) = bf16(gelu_tanh(gate) * up). */
void vk_geglu_cat_bf16(const float *gu, uint16_t *y, int y_ld, int rows, int inter,
                       hipStream_t s);

/*
 * adaRMS: mod[3*cols] = scale|shift|gate (per row, broadcast mod).
 * y = rmsnorm(x) * (1+scale) + shift; optional gate_out[cols] per row.
 */
void vk_adarms(const float *x, const float *mod, float *y, float *gate_out, int rows, int cols,
               float eps, hipStream_t s);

/* x[r] += y[r] * gate[r] (gate is a per-row vector of length cols). */
void vk_gated_add(float *x, const float *y, const float *gate, int rows, int cols, int ld,
                  hipStream_t s);

/*
 * If y: x[r] += y[r] * gate (gate[cols] shared by all rows). Then
 * o = rmsnorm(x) * (1+scale) + shift with mod = [scale|shift]; o goes to yf
 * (f32) and / or yb (bf16) when non-NULL. Bitwise equal to vk_gated_add +
 * vk_adarms (+ vk_f32_to_bf16).
 */
void vk_add_adarms(float *x, const float *y, const float *gate, const float *mod, float *yf,
                   uint16_t *yb, int rows, int cols, float eps, hipStream_t s);

/* scores[hq][t][s] = scale * dot(Q_h[t], K_hk[s]); then row softmax over S. */
void vk_gqa_attn_f32(const float *q, int q_ld, const float *k, int k_ld, const float *v, int v_ld,
                     float *out, int out_ld, float *scratch, int T, int S, int Hq, int Hkv,
                     int head_dim, float scale, hipStream_t s);

/* NeoX RoPE on [T][H][64] at src (stride src_ld) into dst (stride dst_ld). */
void vk_rope_neox(const float *src, int src_ld, float *dst, int dst_ld, const int32_t *pos,
                  int T, int H, float base, hipStream_t s);

/* NeoX RoPE with explicit head dimension (e.g. 72 or 256). */
void vk_rope_neox_d(const float *src, int src_ld, float *dst, int dst_ld, const int32_t *pos,
                    int T, int H, int head_dim, float base, hipStream_t s);

/* cs[T][head_dim/2][2]: (cos, sin) of the vk_rope_neox_d angles for pos. */
void vk_rope_table(const int32_t *pos, int T, int head_dim, float base, float *cs,
                   hipStream_t s);

/*
 * src rows [q (nq heads) | k (nkv) | v (nkv)]: q and k get NeoX RoPE from cs
 * (bitwise equal to vk_rope_neox_d), v is copied; k / v rows have stride kv_ld.
 * Optional fp16 copies (NULL to skip): q16 / k16 with the q / k strides, and
 * V transposed, vt16[(head * head_dim + d) * vt_ld + t].
 */
void vk_qkv_rope_tab(const float *src, int src_ld, const float *cs, int T, int nq, int nkv,
                     int head_dim, float *q, int q_ld, float *k, float *v, int kv_ld,
                     uint16_t *q16, uint16_t *k16, uint16_t *vt16, int vt_ld, hipStream_t s);

/*
 * Fused split of a [T][q | k | v] projection: NeoX RoPE on q -> q and on k -> k,
 * plain copy of v -> v, with optional fp16 copies of k and v (k16 / v16 may be
 * NULL). K/V outputs share kv_ld.
 */
void vk_qkv_store(const float *qkv, int qkv_ld, const int32_t *pos, int T, int nq, int nkv,
                  float base, float *q, int q_ld, float *k, float *v, int kv_ld, uint16_t *k16,
                  uint16_t *v16, hipStream_t s);

void vk_qkv_store_d(const float *qkv, int qkv_ld, const int32_t *pos, int T, int nq, int nkv,
                    int head_dim, float base, float *q, int q_ld, float *k, float *v, int kv_ld,
                    uint16_t *k16, uint16_t *v16, hipStream_t s);

/* Copy a [rows][cols] f32 block between strided buffers. */
void vk_copy2d(const float *src, int src_ld, float *dst, int dst_ld, int rows, int cols,
               hipStream_t s);

/* dst = src * scale (contiguous). */
void vk_scale(const float *src, float *dst, int64_t n, float scale, hipStream_t s);

/*
 * Short-sequence GQA attention, f32 throughout. q [T][Hq][64], k/v [S][Hkv][64],
 * mask [T][S] additive (NULL for none). Output [T][Hq*64] in bf16 at out_ld.
 */
void vk_attention_bf16out(const float *q, int q_ld, const float *k, int k_ld,
                          const float *v, int v_ld, const float *mask, uint16_t *out, int out_ld,
                          int T, int S, int Hq, int Hkv, float scale, hipStream_t s);

/* In-place row softmax of x * scale. */
void vk_softmax_rows(float *x, int rows, int cols, float scale, hipStream_t s);

/* Patch embed im2col: chw [3][side][side] -> [grid*grid][3*p*p] in (c, kh, kw) order. */
void vk_im2col_patch(const float *chw, float *out, int side, int patch, hipStream_t s);

/* y = (y + b) + pos, y [rows][cols]. */
void vk_bias_pos(float *y, const float *b, const float *pos, int rows, int cols, hipStream_t s);

/* u8 HWC RGB -> f32 CHW in [-1, 1]. */
void vk_rgb_to_chw(const uint8_t *rgb, float *chw, int side, hipStream_t s);
/* The same from rgbf (HWC float RGB in [0, 1]) when the device int *is_f32 is set. */
void vk_px_to_chw(const uint8_t *rgb, const float *rgbf, const int *is_f32, float *chw, int side,
                  hipStream_t s);

/* SmolVLM pixel shuffle: x [grid*grid][H] -> bf16 [(grid/sc)^2][H*sc*sc]. */
void vk_pixel_shuffle_bf16(const float *x, uint16_t *y, int grid, int sc, int H, hipStream_t s);

/* x += dt * (v + b), x and v [rows][cols]. */
void vk_euler(float *x, const float *v, const float *b, int rows, int cols, float dt,
              hipStream_t s);

/* ---- GR00T N1.7 (vla.cpp src/models/gr00tn1d7.cpp) ---- */

/*
 * Qwen3-VL vision RoPE in place on the q and k thirds of x [S][3H] (rows ld
 * apart): per head of hd, x * cos + rotate_half(x) * sin with cos / sin
 * tables [S][hd].
 */
void vk_rope2d_qk(float *x, int ld, const float *cs, const float *sn, int S, int H, int hd,
                  hipStream_t s);

/*
 * Qwen3 q / k: rows of qkv [T][(nq + 2 nkv) hd] (stride ld) hold q heads then
 * k heads; each head is rmsnorm'd times wq / wk, then gets ggml's interleaved
 * M-RoPE (GGML_ROPE_TYPE_IMROPE, sections[0..2], positions pos [4][T], hd / 2
 * pairs (j, j + hd / 2)). Writes q [T][nq hd] and k [T][nkv hd]. With wq and
 * wk both NULL the heads are not normalised (RoPE only).
 */
void vk_qk_norm_imrope(const float *qkv, int ld, int T, int nq, int nkv, int hd,
                       const float *wq, const float *wk, float eps, const int32_t *pos,
                       const int sections[3], float base, float *q, float *k, hipStream_t s);

/* vk_gqa_attn_f32 with a causal mask over S = T keys. */
void vk_gqa_attn_f32_causal(const float *q, int q_ld, const float *k, int k_ld, const float *v,
                            int v_ld, float *out, int out_ld, float *scratch, int T, int Hq,
                            int Hkv, int head_dim, float scale, hipStream_t s);

/* y = bf16(gelu_erf(x + b)), x [rows][cols]. */
void vk_bias_gelu_erf_bf16(const float *x, const float *b, uint16_t *y, int rows, int cols,
                           hipStream_t s);

/*
 * y = bf16((xn + xn * scale) + shift), xn = layernorm(x) without affine;
 * scale / shift [cols] shared by all rows, both NULL for plain xn.
 */
void vk_ln_mod_bf16(const float *x, const float *scale, const float *shift, uint16_t *y,
                    int rows, int cols, float eps, hipStream_t s);

/* y = y + (x + b) (b NULL: y + x) over [rows][cols] at strides ldy / ldx. */
void vk_residual_add(float *y, int ldy, const float *x, int ldx, const float *b, int rows,
                     int cols, hipStream_t s);

/* dst[r] = bf16(src[idx[r]]) for r < n. */
void vk_gather_rows_bf16(const float *src, int src_ld, const int32_t *idx, uint16_t *dst,
                         int dst_ld, int n, int cols, hipStream_t s);

/* dst[idx[r]] = src[r] (add: +=) for r < n. */
void vk_scatter_rows(const float *src, int src_ld, const int32_t *idx, float *dst, int dst_ld,
                     int n, int cols, int add, hipStream_t s);

/*
 * f32 attention with the exact (two-pass) softmax for short sequences:
 * p = softmax(scale * q . k) over the S keys (causal: s <= t, needs S == T),
 * out (bf16, rows out_ld apart) = p . v. Heads as vk_gqa_attn_f32; batch
 * copies are zq (q), zk (k, v) and zo (out) elements apart. Head dim 32, 48,
 * 64 or 128; q_ld / k_ld multiples of 4 with k 16-byte aligned; -1 otherwise
 * or when the score rows do not fit in LDS (S up to ~1700).
 */
int vk_attn_f32(const float *q, int q_ld, const float *k, int k_ld, const float *v, int v_ld,
                uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv, int head_dim,
                float scale, int causal, int batch, int64_t zq, int64_t zk, int64_t zo,
                hipStream_t s);
/*
 * vk_attn_f32 with the score work items forced: map 0 (keys x 8 q rows),
 * 1 (two keys x one q row, 16-row tiles only); the outputs are the same bits.
 */
int vk_attn_f32_map(int map, const float *q, int q_ld, const float *k, int k_ld, const float *v,
                    int v_ld, uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv,
                    int head_dim, float scale, int causal, int batch, int64_t zq, int64_t zk,
                    int64_t zo, hipStream_t s);
/*
 * Y[T][N] (+)= X[T][K] . W[N][K]^T with bf16 W/X and f32 accumulate on WMMA.
 * Needs N % 16 == 0 and K % 16 == 0. The last row tile reads up to 15 rows
 * past T of X, so X allocations need that much tail slack. Returns -1 when
 * the target or shape is unsupported (callers fall back to hipBLAS).
 */
int vk_gemm_bf16(const uint16_t *W, const uint16_t *X, int ldx, float *Y, int ldy, int N, int K,
                 int T, float beta, hipStream_t s);

/*
 * vk_gemm_bf16 with a fused epilogue on a = acc + bias[n] (bias may be NULL):
 *   VK_EPI_F32        Y (f32)  = beta ? Y + a : a
 *   VK_EPI_GELU_BF16  Y (bf16) = gelu_tanh(a)   (VK_EPI_GELU_BF16_LUT: fp16 table)
 *   VK_EPI_F16        Y (fp16) = a
 *   VK_EPI_GEGLU_IL16 W rows interleave gate / up in 16-row groups (see
 *                     vk_geglu_il16_bf16); Y (bf16) [T][N/2] = gelu_tanh(gate) * up
 * ldy counts elements of the output type. Only the long-T tiled path takes a
 * bias or non-f32 epilogue; other shapes return -1.
 */
enum {
    VK_EPI_F32 = 0,
    VK_EPI_GELU_BF16 = 1,
    VK_EPI_GELU_BF16_LUT = 2,
    VK_EPI_F16 = 3,
    VK_EPI_GEGLU_IL16 = 4
};
int vk_gemm_bf16_ex(const uint16_t *W, const uint16_t *X, int ldx, void *Y, int ldy, int N, int K,
                    int T, float beta, const float *bias, int epi, hipStream_t s);

/* vk_gemm_bf16_ex with W rows ldw apart (ldw > K only on the tiled T > 64 path). */
int vk_gemm_bf16_ldw(const uint16_t *W, int ldw, const uint16_t *X, int ldx, void *Y, int ldy,
                     int N, int K, int T, float beta, const float *bias, int epi, hipStream_t s);

/* 1 when this build has the RDNA WMMA kernels (wave32 targets). */
int vk_have_wmma(void);

/*
 * Repack W [N][K] bf16 into the fragment-major layout vk_gemm_bf16_packed
 * streams (same size). N and K must be multiples of 16.
 */
int vk_pack_bf16(const uint16_t *W, uint16_t *P, int N, int K, hipStream_t s);

/* vk_gemm_bf16 for T <= 192 from packed weights; needs ldx % 8 == 0. */
int vk_gemm_bf16_packed(const uint16_t *P, const uint16_t *X, int ldx, float *Y, int ldy, int N,
                        int K, int T, float beta, hipStream_t s);

/*
 * Weight-only int8: per-row symmetric scale[n] = max|W[n]| / 127, P holds
 * rint(W / scale) + 128 in the same fragment-major order (N * K bytes).
 */
int vk_quant_pack_i8(const uint16_t *W, uint8_t *P, float *scale, int N, int K, hipStream_t s);

/* vk_gemm_bf16_packed on vk_quant_pack_i8 weights: Y = scale[n] * (X . Q^T). */
int vk_gemm_i8_packed(const uint8_t *P, const float *scale, const uint16_t *X, int ldx, float *Y,
                      int ldy, int N, int K, int T, float beta, hipStream_t s);

/*
 * vk_gemm_bf16_packed (scale NULL) or vk_gemm_i8_packed with a = sum + bias[n]
 * (bias may be NULL) and the vk_gemm_bf16_ex epilogues: VK_EPI_F32
 * Y = beta ? Y + a : a; VK_EPI_GELU_BF16(_LUT) Y (bf16) = gelu_tanh(a) with
 * beta 0. T <= 192.
 */
int vk_gemm_packed_ex(const void *P, const float *scale, const uint16_t *X, int ldx, void *Y,
                      int ldy, int N, int K, int T, float beta, const float *bias, int epi,
                      hipStream_t s);

/*
 * vk_gemm_packed_ex on bf16 packed weights for 64 < T <= 256 (VK_EPI_F32 or
 * VK_EPI_GELU_BF16): X is staged through LDS and shared by 4-8 column tiles
 * per block, so weights and activations are each read about once. Not the
 * packed kernel's k order. Needs N % 128 == 0, K % 128 == 0; -1 otherwise.
 */
int vk_gemm_packed_mid(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                       int K, int T, float beta, const float *bias, int epi, hipStream_t s);

/*
 * vk_pack_bf16's tiles in groups of VK_PACK_GROUP column tiles, the tiles of
 * a group adjacent at every k16 step, so each vk_gemm_packed_mid block reads
 * one contiguous range instead of VK_PACK_GROUP ranges K * 32 bytes apart.
 * Needs N % (16 * VK_PACK_GROUP) == 0. The _grp GEMMs read only this layout
 * and give the same sums as vk_gemm_packed_mid / vk_gemm_packed_ex (bf16) on
 * vk_pack_bf16 weights, bit for bit. stream != 0: no other call reads P soon
 * after (the caller does not split the rows), so up to 192 rows the weights
 * load non-temporal; same sums.
 */
#define VK_PACK_GROUP 4
int vk_pack_bf16_grp(const uint16_t *W, uint16_t *P, int N, int K, hipStream_t s);
int vk_gemm_packed_mid_grp(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy,
                           int N, int K, int T, float beta, const float *bias, int epi,
                           int stream, hipStream_t s);
int vk_gemm_packed_ex_grp(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                          int K, int T, float beta, const float *bias, int epi, hipStream_t s);

/*
 * vk_gemm_bf16_packed for 64 < T <= 192 on the mid-T kernel (X staged through
 * LDS for 1-4 column tiles per block) in vk_gemm_bf16_packed's summation
 * order: 4 waves per tile take interleaved k16 tiles and are added in wave
 * order, no K rotation, so the outputs are bitwise equal. Needs N % 16,
 * K % 64 == 0 with K / 64 a multiple of 4 or 5; -1 otherwise.
 */
int vk_gemm_bf16_packed_mid(const uint16_t *P, const uint16_t *X, int ldx, float *Y, int ldy,
                            int N, int K, int T, float beta, hipStream_t s);

/*
 * vk_gemm_packed_ex on bf16 packed weights for any T, built for hundreds to a
 * few thousand rows (VK_EPI_F32, VK_EPI_GELU_BF16(_LUT) or VK_EPI_F16): blocks
 * of 32 or 64 rows x 128 or 256 columns, X staged through LDS, weights read
 * straight from memory. Each output sums k in order, whatever the block shape.
 * xo = 1 keeps rocWMMA's lane order, so the outputs equal vk_gemm_bf16_ex's
 * (tiled, no K rotation) bitwise, at up to 25% more time; xo = 0 puts k in
 * order in both lane halves. Needs N % 128 == 0, K % 64 == 0; -1 otherwise.
 */
int vk_gemm_packed_wide(const uint16_t *P, const uint16_t *X, int ldx, void *Y, int ldy, int N,
                        int K, int T, float beta, const float *bias, int epi, int xo,
                        hipStream_t s);
/*
 * vk_gemm_packed_wide (xo = 0) on vk_quant_pack_i8 weights: a = scale[n] *
 * (X . Q^T) (+ bias[n]); each byte becomes bf16(u - 128) exactly before the
 * MMA. Same shapes and epilogues; -1 otherwise.
 */
int vk_gemm_i8_wide(const uint8_t *P, const float *scale, const uint16_t *X, int ldx, void *Y,
                    int ldy, int N, int K, int T, float beta, const float *bias, int epi,
                    hipStream_t s);
/*
 * vk_gemm_packed_wide (xo = 0, f32 out, beta = 0) then vk_rope2d_qk on the
 * first rope_cols columns with head dim 64, in one kernel and with the same
 * bits; only where vk_gemm_packed_wide takes 64 x 64 waves (T >= 512,
 * N < 4096, N % 256 == 0), -1 otherwise.
 */
int vk_gemm_packed_wide_rope2d(const uint16_t *P, const uint16_t *X, int ldx, float *Y, int ldy,
                               int N, int K, int T, const float *bias, const float *cs,
                               const float *sn, int rope_cols, hipStream_t s);

/*
 * Gate / up GEMM with the SwiGLU in the epilogue, T <= 64: P packs (bf16, or
 * int8 with scale != NULL) a [N][K] weight whose rows are gate and up
 * interleaved by 8 (rows 16t..16t+7 gate 8t.., 16t+8..16t+15 up 8t..), and
 * Y[T][N / 2] = bf16(silu(gate) * up), bitwise equal to the packed GEMM on the
 * [gate; up] weight followed by vk_silu_mul_bf16.
 */
int vk_gemm_packed_swiglu(const void *P, const float *scale, const uint16_t *X, int ldx,
                          uint16_t *Y, int ldy, int N, int K, int T, hipStream_t s);

/*
 * The same with gelu_tanh: Y[T][N / 2] = bf16(gelu_tanh(gate) * up), bitwise
 * equal to the packed GEMM on the [gate; up] weight followed by
 * vk_geglu_cat_bf16. Y must not overlap X.
 */
int vk_gemm_packed_geglu(const void *P, const float *scale, const uint16_t *X, int ldx,
                         uint16_t *Y, int ldy, int N, int K, int T, hipStream_t s);

/*
 * q / k / v projection with vk_qkv_store_d's RoPE and stores in the epilogue,
 * T <= 64, bitwise equal to the packed GEMM followed by vk_qkv_store_d (or by
 * vk_rope_neox_d when nkv = 0). P packs [nq + 2 nkv heads][K] (64-dim heads)
 * whose q and k rows are reordered per head by vk_rope_rows: tile g of a head
 * holds dims 8g..8g+7, then 32+8g..32+8g+7. k16 / v16 may be NULL.
 */
typedef struct {
    const int32_t *pos;
    float base; /* RoPE base; the launcher turns it into vk_qkv_store_d's theta_scale */
    int nq, nkv;
    float *q;
    int q_ld;
    float *k, *v;
    int kv_ld;
    uint16_t *k16, *v16;
    /* vk_gemm_packed_rope_tab only */
    const float *cs;
    int hd;
    uint16_t *q16, *vt16;
    int vt_ld;
} vk_rope_out;
int vk_gemm_packed_rope(const void *P, const float *scale, const uint16_t *X, int ldx, int K, int T,
                        const vk_rope_out *o, hipStream_t s);

/*
 * The same for vk_qkv_rope_tab, bitwise equal to the packed GEMM followed by
 * it: heads of hd dims (hd % 16 == 0), (cos, sin) from vk_rope_table's cs, q /
 * k rows reordered per head by vk_rope_rows_hd, fp16 copies q16 / k16 and the
 * transposed vt16 [nkv * hd][vt_ld] when non-NULL; pos and base unused.
 */
int vk_gemm_packed_rope_tab(const void *P, const float *scale, const uint16_t *X, int ldx, int K,
                            int T, const vk_rope_out *o, hipStream_t s);

/* Row order vk_gemm_packed_rope_tab expects: tile g of a head holds dims 8g.., hd/2+8g.. */
static inline int vk_rope_rows_hd(int r, int hd) {
    const int h = r / hd, j = r % 16, g = r % hd / 16;
    return h * hd + (j < 8 ? g * 8 + j : hd / 2 + g * 8 + j - 8);
}

/* Row order vk_gemm_packed_rope expects for row r of a q / k projection (64-dim heads). */
static inline int vk_rope_rows(int r) {
    const int h = r / 64, j = r % 16, g = r % 64 / 16;
    return h * 64 + (j < 8 ? g * 8 + j : 32 + g * 8 + j - 8);
}

/* Same contract in f32 (no shape limits, no tail reads). */
/* vk_gemm_f32 on 64 x 64 tiles, the same bits, for grids the 128 x 128 tile leaves short. */
int vk_gemm_f32_t64(const float *W, const float *X, int ldx, float *Y, int ldy, int N, int K, int T,
                    float beta, hipStream_t s);
int vk_gemm_f32(const float *W, const float *X, int ldx, float *Y, int ldy, int N, int K, int T,
                float beta, hipStream_t s);

/*
 * vk_gemm_f32 (beta = 0) with the following elementwise kernel folded in,
 * bitwise equal to the pair: VK_F32_BIAS is vk_bias, VK_F32_BIAS_SILU
 * vk_bias_silu, VK_F32_EULER vk_euler with Y as x (Y += dt * (sum + bias)).
 * T <= 256 and K <= 1024 only; returns -1 otherwise.
 */
enum { VK_F32_STORE = 0, VK_F32_BIAS = 1, VK_F32_BIAS_SILU = 2, VK_F32_EULER = 3,
       VK_F32_BIAS_RELU = 4 /* ggml_relu(sum + bias) */ };
int vk_gemm_f32_epi(const float *W, const float *X, int ldx, float *Y, int ldy, int N, int K, int T,
                    const float *bias, int epi, float dt, hipStream_t s);
/* vk_gemm_f32_epi for any K (T <= 256); the same kernel, so K <= 1024 gives the same bits. */
int vk_gemm_f32_epi_wide(const float *W, const float *X, int ldx, float *Y, int ldy, int N, int K,
                         int T, const float *bias, int epi, float dt, hipStream_t s);
/*
 * W [N][K] f32 in lane-quad order for vk_gemm_f32q_epi: vk_f32_quad_elems
 * floats (K padded to 128 with zeros).
 */
size_t vk_f32_quad_elems(int N, int K);
int vk_f32_pack_quad(const float *W, float *Wq, int N, int K, hipStream_t s);
/*
 * vk_gemm_f32_epi_wide on vk_f32_pack_quad weights: each lane still sums its k
 * in vk_gemm_f32_epi_wide's order, so the outputs are the same bit for bit;
 * 16-byte weight loads instead of 4. T <= 256; -1 otherwise.
 */
int vk_gemm_f32q_epi(const float *Wq, const float *X, int ldx, float *Y, int ldy, int N, int K,
                     int T, const float *bias, int epi, float dt, hipStream_t s);

/* fp16 copy of a strided f32 block (for the K/V caches the attention reads). */
void vk_f32_to_f16_2d(const float *src, int src_ld, uint16_t *dst, int dst_ld, int rows,
                      int cols, hipStream_t s);

/*
 * Short-query GQA attention over fp16 K/V [S][Hkv*64] at row stride kv_ld,
 * split across key tiles. Reads up to 15 (finite) rows past S.
 */
int vk_attn_kv16(const float *q, int q_ld, const uint16_t *k16, const uint16_t *v16, int kv_ld,
                 const float *mask, uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv,
                 float scale, hipStream_t s);

/*
 * Flash attention, head dim 64: fp16 WMMA for QK^T and PV, f32 online softmax.
 * Shapes as vk_attention_bf16out; mask is [T][S]. batch runs gridDim.z copies
 * offset by zq / zk / zo elements in q, k and v, and out. Returns -1 if unsupported.
 */
int vk_flash_attn(const float *q, int q_ld, const float *k, int k_ld, const float *v, int v_ld,
                  const float *mask, uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv,
                  float scale, int batch, int64_t zq, int64_t zk, int64_t zo, hipStream_t s);

/*
 * Unmasked multi-head flash attention on fp16 q / k / v (Hq == Hkv == heads),
 * same output and batch strides as vk_flash_attn. Needs T % 16 == 0, 16-byte
 * aligned rows (lds % 8 == 0). Returns -1 if unsupported.
 */
int vk_flash_attn16(const uint16_t *q, int q_ld, const uint16_t *k, int k_ld, const uint16_t *v,
                    int v_ld, uint16_t *out, int out_ld, int T, int S, int heads, float scale,
                    int batch, int64_t zq, int64_t zk, int64_t zo, hipStream_t s);

/* causal flash attention (fp16 q / k / v, f32 softmax), head dim 128, GQA; 0 or -1 */
int vk_flash_attn_causal(const float *q, int q_ld, const float *k, int k_ld, const float *v,
                         int v_ld, uint16_t *out, int out_ld, int T, int Hq, int Hkv, int head_dim,
                         float scale, hipStream_t s);

/*
 * Unmasked flash attention for head dims 256 and 72 (fp16 WMMA, f32 softmax)
 * with bf16 output; head h uses k / v head h / (Hq / Hkv). Strides as
 * vk_flash_attn. With one head and batch 1, short T splits S across blocks
 * using ws (ws_floats >= splits * T * (head_dim + 2)). og > 1 (one head only)
 * stores query row r at out + (r / og) * out_ld + (r % og) * head_dim, i.e.
 * og flattened heads per output row. Returns -1 if unsupported.
 */
int vk_flash_attn_wide(const float *q, int q_ld, const float *k, int k_ld, const float *v,
                       int v_ld, uint16_t *out, int out_ld, int T, int S, int Hq, int Hkv,
                       int head_dim, float scale, int batch, int64_t zq, int64_t zk, int64_t zo,
                       int og, float *ws, size_t ws_floats, hipStream_t s);

/*
 * vk_flash_attn_wide for head dim 256 and one fp16 KV head with V transposed:
 * k16 [S][k_ld], vt16 [256][vt_ld], vt_ld >= S rounded up to 64 and columns
 * past S finite. q [T][q_ld] fp16 (T = rows of all q heads), out / og / ws as
 * vk_flash_attn_wide (ws_floats >= splits * T * 258).
 */
int vk_flash_attn_kvt(const uint16_t *q, int q_ld, const uint16_t *k16, int k_ld,
                      const uint16_t *vt16, int vt_ld, uint16_t *out, int out_ld, int T, int S,
                      float scale, int og, float *ws, size_t ws_floats, hipStream_t s);

/* ---- TurboVLA (vla.cpp src/models/turbovla.cpp) ---- */

/* vk_px_to_chw with (x - mean[c]) / sd[c] (ImageNet statistics) instead of [-1, 1]. */
void vk_px_to_chw_norm(const uint8_t *rgb, const float *rgbf, const int *is_f32, float *chw,
                       int side, const float mean[3], const float sd[3], hipStream_t s);

/*
 * f32 attention for short sequences, any head dim: out[t][h] = softmax(scale *
 * q_h[t] . k_h + mask[t]) . v_h, Hq == Hkv == H, f32 out. mask (NULL for
 * none) is additive, row t at mask + t * mask_ld (mask_ld 0: one row for all
 * queries). The probabilities go through ws (H * T * S floats). -1 when hd +
 * S or 16 * S floats do not fit in LDS, or ws is short.
 */
int vk_attn_small_f32(const float *q, int q_ld, const float *k, int k_ld, const float *v, int v_ld,
                      const float *mask, int mask_ld, float *out, int out_ld, int T, int S, int H,
                      int hd, float scale, float *ws, size_t ws_floats, hipStream_t s);
/* the same, the output written as bf16 */
int vk_attn_small_f32_bf16out(const float *q, int q_ld, const float *k, int k_ld, const float *v,
                              int v_ld, const float *mask, int mask_ld, uint16_t *out, int out_ld,
                              int T, int S, int H, int hd, float scale, float *ws,
                              size_t ws_floats, hipStream_t s);
/* x += y * g if y, then yb = bf16(rmsnorm(x) * w * (1 + scale) + shift), per row */
void vk_res_rmsnorm_mod_bf16(float *x, const float *y, const float *g, const float *w,
                             const float *scale, const float *shift, uint16_t *yb, int rows,
                             int cols, float eps, hipStream_t s);

/* x = gelu_erf(x) in place, [rows][cols] at row stride ld. */
void vk_gelu_erf_f32(float *x, int rows, int cols, int ld, hipStream_t s);

/* x = gelu_tanh(x) in place (0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))). */
void vk_gelu_tanh_f32(float *x, int rows, int cols, int ld, hipStream_t s);

/* x[r,c] *= scale[c], contiguous. */
void vk_mul_cols(float *x, const float *scale, int rows, int cols, hipStream_t stream);

/* x[r,c] = x[r,c] * scale[c] + b[c], contiguous. */
void vk_affine_cols(float *x, const float *scale, const float *b, int rows, int cols,
                    hipStream_t stream);

/* x[r,c] += y[r,c] * g[c]; g is one vector shared by every row. y may alias x. */
void vk_res_gate(float *x, const float *y, const float *g, int rows, int cols, hipStream_t s);

/* x[r,c] = x[r,c] * (1 + scale[c]) + shift[c], in place. */
void vk_modulate(float *x, const float *scale, const float *shift, int rows, int cols,
                 hipStream_t s);

/* x = tanh(x) in place. */
void vk_tanh_f32(float *x, int64_t n, hipStream_t s);

/* y = base + (acc + b) * gamma over [rows][cols] (gamma, b per column); y may alias base. */
void vk_bias_gate_res(float *y, const float *base, const float *acc, const float *b,
                      const float *gamma, int rows, int cols, hipStream_t s);

/* ---- VLA-Adapter (vla.cpp src/models/vla_adapter.cpp) ---- */

/*
 * The head's RoPE (vla.cpp's rope_pairwise): half-split frequency table,
 * interleaved rotation (rot[2i] = -x[2i+1], rot[2i+1] = x[2i]); dst = (x * cs
 * + rot * sn) * scale for H heads of hd per row, cs / sn [T][hd].
 */
void vk_rope_pairwise(const float *src, int src_ld, float *dst, int dst_ld, const float *cs,
                      const float *sn, int T, int H, int hd, float scale, hipStream_t s);

/* x = max(x, 0) in place, [rows][cols] at row stride ld. */
void vk_relu_f32(float *x, int rows, int cols, int ld, hipStream_t s);

/* ---- LingBot-VLA-V2 (upstream lingbotvla/models/vla/lingbot_vla) ---- */

/*
 * Sigmoid MoE router: s = sigmoid(logits[r][e]); the top_k experts by
 * s + bias[e] get bf16(s / (sum of their s + 1e-20) * scaling), the others 0.
 * w [rows][E], E <= 64, top_k <= 8.
 */
void vk_moe_route_sigmoid(const float *logits, const float *bias, float *w, int rows, int E,
                          int top_k, float scaling, hipStream_t s);

/*
 * Routed experts' SwiGLU: gu rows are [gate (E inter) | up (E inter)];
 * y[r][e inter + i] = bf16(silu(gate) * up * w[r][e]).
 */
void vk_silu_mul_route_bf16(const float *gu, const float *w, uint16_t *y, int rows, int E,
                            int inter, hipStream_t s);

/* x = bf16(x + bf16(dt * bf16(v))) elementwise: an Euler step taken in bf16. */
void vk_euler_bf16(float *x, const float *v, int64_t n, float dt, hipStream_t s);

/* ---- X-VLA (Embodied.cpp models/xvla.cpp) ---- */

/*
 * Conv patches of V token-major images x [V][H][W][C] (f32) as bf16 rows
 * out [V Ho Wo][Kp]: column (ky k + kx) C + c, zero outside the image and
 * past k k C (the weight's columns are laid out to match).
 */
void vk_im2col_tok_bf16(const float *x, int V, int H, int W, int C, int k, int stride, int pad,
                        int Ho, int Wo, uint16_t *out, int Kp, hipStream_t s);

/* y = x + (b + dwconv3x3(x)) per channel, zero padded; x, y [V][H][W][C], w [C][9]. */
void vk_dwconv3_res(const float *x, const float *w, const float *b, float *y, int V, int H, int W,
                    int C, hipStream_t s);

/*
 * Window order: dst[v][r] = src[v][idx[r]] (bf16 rows of C), zero where
 * idx[r] < 0; and back: x[v][idx[r]] += src[v][r] where idx[r] >= 0.
 * src / dst hold L (token order) or lpad (window order) rows per view.
 */
void vk_win_gather_bf16(const uint16_t *src, const int32_t *idx, uint16_t *dst, int V, int L,
                        int lpad, int C, hipStream_t s);
void vk_win_scatter_add(const float *src, const int32_t *idx, float *x, int V, int L, int lpad,
                        int C, hipStream_t s);

/*
 * DaViT channel attention, 32 channels per group: per (group, view)
 * p = softmax over j of scale sum_l q[l][i] k[l][j], out[l][i] = sum_j p[i][j] v[l][j].
 * qkv rows [q | k | v] (C each) at stride ld, L rows per view; out bf16 [V L][C].
 */
void vk_chan_attn32(const float *qkv, int ld, uint16_t *out, int V, int L, int C, float scale,
                    hipStream_t s);

/*
 * Per view: rows p of x [V][P][D] become (x + pe[p]) + tmp, written bf16 to
 * y [V][1 + P][D] after a leading row holding their mean.
 */
void vk_xvla_feats(const float *x, const float *pe, const float *tmp, uint16_t *y, int V, int P,
                   int D, hipStream_t s);

/*
 * Action-encoder input [A][Da + Dp + Dt]: x_t = noise t + prev (1 - t) (0 in
 * channels g0 / g1), then prop and temb repeated on every row.
 */
void vk_xvla_tokens(const float *noise, const float *prev, const float *prop, const float *temb,
                    float *y, int A, int Da, int Dp, int Dt, float t, int g0, int g1,
                    hipStream_t s);

#ifdef __cplusplus
}
#endif

#endif
