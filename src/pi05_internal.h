#ifndef PI05_INTERNAL_H
#define PI05_INTERNAL_H

#include "vla_hip.h"

typedef struct pi05_model pi05_model;

pi05_model *pi05_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void        pi05_model_free(pi05_model *m);
void        pi05_model_get_dims(const pi05_model *m, vla_hip_dims *d);
int         pi05_model_predict(pi05_model *m, const vla_inputs_host *in, float *actions,
                               vla_hip_stats *st);
int         pi05_model_predict_reuse(pi05_model *m, const float *noise, int n_noise,
                                     float *actions, vla_hip_stats *st);
int         pi05_model_state_quantiles(const pi05_model *m, float *q01, float *q99, int cap);

#endif
