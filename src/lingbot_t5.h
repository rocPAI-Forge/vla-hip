/* LingBot-VA's text encoder, UMT5-XXL, on the GPU (src/lingbot_t5.c).
 *
 * The tokenizer stays on the host (python/lingbot_t5.py). A call takes token ids of up to
 * LB_T5_NSEQ sequences, encodes them in one pass over the weights and returns, for each, the
 * [512][4096] bf16 embeddings the way VA_Server._get_t5_prompt_embeds makes them: the rows of
 * the sequence's tokens, zeros after. The encoder's 9.3 GB of weights are not kept resident:
 * each layer is copied from the (mmapped) GGUF into one layer-sized device buffer, so a call
 * costs one read of the file and the engine's own memory is untouched.
 */
#ifndef VLA_LINGBOT_T5_H
#define VLA_LINGBOT_T5_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LB_T5_NSEQ 4
#define LB_T5_LEN  512
#define LB_T5_DIM  4096

typedef struct lb_t5 lb_t5;

/* gguf: lingbot_va_text_encoder_bf16.gguf. */
lb_t5 *lingbot_t5_open(const char *gguf, const char **err);
void lingbot_t5_close(lb_t5 *m);

/* ids: the sequences' token ids back to back, lens[i] ids each (1..512); out: nseq * 512 * 4096
 * bf16 bits. Returns 0 on success. */
int lingbot_t5_encode(lb_t5 *m, const int32_t *ids, const int *lens, int nseq, uint16_t *out);

#ifdef __cplusplus
}
#endif
#endif
