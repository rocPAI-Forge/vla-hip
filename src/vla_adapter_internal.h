#ifndef VLA_ADAPTER_INTERNAL_H
#define VLA_ADAPTER_INTERNAL_H

#include "vla_hip.h"

typedef struct va_model va_model;

va_model *va_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void      va_model_free(va_model *m);
void      va_model_get_dims(const va_model *m, vla_hip_dims *d);
int       va_model_predict(va_model *m, const vla_inputs_host *in, float *actions,
                           vla_hip_stats *st);

#endif
