#ifndef XVLA_INTERNAL_H
#define XVLA_INTERNAL_H

#include "vla_hip.h"

typedef struct xv_model xv_model;

xv_model *xv_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void      xv_model_free(xv_model *m);
void      xv_model_get_dims(const xv_model *m, vla_hip_dims *d);
int       xv_model_predict(xv_model *m, const vla_inputs_host *in, float *actions,
                           vla_hip_stats *st);

#endif
