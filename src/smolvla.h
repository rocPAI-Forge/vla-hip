#ifndef VLA_SMOLVLA_H
#define VLA_SMOLVLA_H

#include "io.h"

typedef struct vla_hip vla_hip;

typedef struct {
    int chunk;           /* action rows per prediction (n_suffix) */
    int max_action_dim;  /* columns per row; only real_action_dim carry values */
    int real_action_dim;
    int max_state_dim;
    int image_side;
    int num_steps;
} vla_hip_dims;

typedef struct {
    double ms_total;   /* host wall time, inputs in to actions out */
    double ms_vision;  /* GPU phases, eager mode only (zero under a graph) */
    double ms_prefix;
    double ms_denoise;
} vla_hip_stats;

typedef struct {
    int use_graph;     /* capture the whole forward into one HIP graph */
    int gelu_fp16_lut; /* mimic ggml-cpu's fp16 GELU table in the vision MLP */
    int phase_timing;  /* eager run with per-phase events */
} vla_hip_opts;

vla_hip *vla_hip_load(const char *gguf_path, int max_views, const vla_hip_opts *opts);
void     vla_hip_free(vla_hip *m);
void     vla_hip_get_dims(const vla_hip *m, vla_hip_dims *d);

/* actions: chunk * max_action_dim floats, denormalised like vla.cpp's predict. */
int vla_hip_predict(vla_hip *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st);

#endif
