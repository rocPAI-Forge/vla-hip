#ifndef LINGBOT_VLA2_INTERNAL_H
#define LINGBOT_VLA2_INTERNAL_H

#include "vla_hip.h"

typedef struct lb2_model lb2_model;

lb2_model *lb2_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void       lb2_model_free(lb2_model *m);
void       lb2_model_get_dims(const lb2_model *m, vla_hip_dims *d);
int        lb2_model_predict(lb2_model *m, const vla_inputs_host *in, float *actions,
                             vla_hip_stats *st);

#endif
