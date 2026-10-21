#ifndef SMOLVLA_INTERNAL_H
#define SMOLVLA_INTERNAL_H

#include "vla_hip.h"

typedef struct smol_model smol_model;

smol_model *smol_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void        smol_model_free(smol_model *m);
void        smol_model_get_dims(const smol_model *m, vla_hip_dims *d);
int         smol_model_predict(smol_model *m, const vla_inputs_host *in, float *actions,
                               vla_hip_stats *st);

#endif
