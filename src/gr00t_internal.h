#ifndef GR00T_INTERNAL_H
#define GR00T_INTERNAL_H

#include "vla_hip.h"

typedef struct gr00t_model gr00t_model;

gr00t_model *gr00t_model_load(const char *path, int max_views, const vla_hip_opts *opts);
void         gr00t_model_free(gr00t_model *m);
void         gr00t_model_get_dims(const gr00t_model *m, vla_hip_dims *d);
int          gr00t_model_predict(gr00t_model *m, const vla_inputs_host *in, float *actions,
                                 vla_hip_stats *st);

#endif
