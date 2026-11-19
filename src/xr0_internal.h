#ifndef XR0_INTERNAL_H
#define XR0_INTERNAL_H

#include "vla_hip.h"

typedef struct xr0_model xr0_model;

xr0_model *xr0_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void       xr0_model_free(xr0_model *m);
void       xr0_model_get_dims(const xr0_model *m, vla_hip_dims *d);
int        xr0_model_predict(xr0_model *m, const vla_inputs_host *in, float *actions,
                             vla_hip_stats *st);

#endif
