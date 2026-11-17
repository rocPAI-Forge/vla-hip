#ifndef TURBOVLA_INTERNAL_H
#define TURBOVLA_INTERNAL_H

#include "vla_hip.h"

typedef struct tv_model tv_model;

tv_model *tv_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void      tv_model_free(tv_model *m);
void      tv_model_get_dims(const tv_model *m, vla_hip_dims *d);
int       tv_model_predict(tv_model *m, const vla_inputs_host *in, float *actions,
                           vla_hip_stats *st);

#endif
