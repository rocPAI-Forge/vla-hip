#ifndef VLA_HIP_H
#define VLA_HIP_H

#include "io.h"

typedef struct vla_hip vla_hip;

typedef struct {
    int chunk;
    int max_action_dim;
    int real_action_dim;
    int max_state_dim;
    int image_side;
    int num_steps;
} vla_hip_dims;

typedef struct {
    double ms_total;
    double ms_vision;
    double ms_prefix;
    double ms_denoise;
    int used_graph; /* 1 when the forward was a HIP graph replay */
} vla_hip_stats;

typedef struct {
    int use_graph;
    int gelu_fp16_lut;
    int phase_timing;
} vla_hip_opts;

vla_hip *vla_hip_load(const char *gguf_path, int max_views, const vla_hip_opts *opts);
void     vla_hip_free(vla_hip *m);
void     vla_hip_get_dims(const vla_hip *m, vla_hip_dims *d);

int vla_hip_predict(vla_hip *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st);

/*
 * Denoise again against the prefix K/V (images + prompt) of the last
 * vla_hip_predict on this model, starting from new noise [chunk][max_action_dim]:
 * a fresh action sample for that observation, at the cost of the denoise phase
 * only. With the same noise the actions match that predict bitwise. pi05 only;
 * returns -1 for other models or before the first vla_hip_predict.
 */
int vla_hip_predict_reuse_prefix(vla_hip *m, const float *noise, int n_noise, float *actions,
                                 vla_hip_stats *st);

/*
 * The q01 / q99 statistics a pi05 prompt uses to discretize the robot state
 * ("State: ..." bins). Copies at most cap of each and returns how many the
 * model has (0 when it has none).
 */
int vla_hip_get_state_quantiles(const vla_hip *m, float *q01, float *q99, int cap);

#endif
