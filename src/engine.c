#include "vla_hip.h"
#include "gguf.h"
#include "gr00t_internal.h"
#include "lingbot_vla2_internal.h"
#include "pi05_internal.h"
#include "smolvla_internal.h"
#include "turbovla_internal.h"
#include "vla_adapter_internal.h"
#include "xr0_internal.h"
#include "xvla_internal.h"

#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct vla_hip {
    char arch[32];
    union {
        smol_model *smol;
        pi05_model *pi05;
        gr00t_model *gr00t;
        tv_model *tv;
        va_model *va;
        xr0_model *xr0;
        lb2_model *lb2;
        xv_model *xv;
    } u;
};

vla_hip *vla_hip_load(const char *path, int max_views, const vla_hip_opts *opts) {
    /* Device-wide. Only the calling thread's wait changes: under direct
     * dispatch a ROCm runtime thread keeps polling while the GPU works. */
    const char *eb = getenv("VLA_HIP_BLOCKING_SYNC");
    if (eb && *eb && strcmp(eb, "0") && hipSetDeviceFlags(hipDeviceScheduleBlockingSync) != hipSuccess)
        fprintf(stderr, "vla-hip: VLA_HIP_BLOCKING_SYNC: hipSetDeviceFlags failed, GPU waits keep spinning\n");
    gguf_file g;
    if (gguf_open(&g, path)) {
        fprintf(stderr, "vla-hip: cannot open %s\n", path);
        return NULL;
    }
    const gguf_kv *ak = gguf_find_kv(&g, "general.architecture");
    if (!ak || !ak->s) {
        fprintf(stderr, "vla-hip: %s missing general.architecture\n", path);
        gguf_close(&g);
        return NULL;
    }
    vla_hip *m = calloc(1, sizeof(*m));
    if (!m) {
        gguf_close(&g);
        return NULL;
    }
    strncpy(m->arch, ak->s, sizeof(m->arch) - 1);
    gguf_close(&g);

    void *ok = NULL;
    if (!strcmp(m->arch, "smolvla"))
        ok = m->u.smol = smol_model_load(path, max_views, opts);
    else if (!strcmp(m->arch, "pi05"))
        ok = m->u.pi05 = pi05_model_load(path, max_views, opts);
    else if (!strcmp(m->arch, "gr00t_n1_7") || !strcmp(m->arch, "vla_jepa"))
        ok = m->u.gr00t = gr00t_model_load(path, max_views, opts);
    else if (!strcmp(m->arch, "turbovla"))
        ok = m->u.tv = tv_model_load(path, max_views, opts);
    else if (!strcmp(m->arch, "vla_adapter"))
        ok = m->u.va = va_model_load(path, max_views, opts);
    else if ((!strcmp(m->arch, "xr0") || !strcmp(m->arch, "xr1")))
        ok = m->u.xr0 = xr0_model_load(path, max_views, opts);
    else if (!strcmp(m->arch, "lingbot_vla_v2"))
        ok = m->u.lb2 = lb2_model_load(path, max_views, opts);
    else if (!strcmp(m->arch, "xvla"))
        ok = m->u.xv = xv_model_load(path, max_views, opts);
    else
        fprintf(stderr, "vla-hip: unsupported architecture %s\n", m->arch);
    if (!ok) {
        free(m);
        return NULL;
    }
    return m;
}

void vla_hip_free(vla_hip *m) {
    if (!m)
        return;
    if (!strcmp(m->arch, "smolvla"))
        smol_model_free(m->u.smol);
    else if (!strcmp(m->arch, "pi05"))
        pi05_model_free(m->u.pi05);
    else if (!strcmp(m->arch, "turbovla"))
        tv_model_free(m->u.tv);
    else if (!strcmp(m->arch, "vla_adapter"))
        va_model_free(m->u.va);
    else if ((!strcmp(m->arch, "xr0") || !strcmp(m->arch, "xr1")))
        xr0_model_free(m->u.xr0);
    else if (!strcmp(m->arch, "lingbot_vla_v2"))
        lb2_model_free(m->u.lb2);
    else if (!strcmp(m->arch, "xvla"))
        xv_model_free(m->u.xv);
    else
        gr00t_model_free(m->u.gr00t);
    free(m);
}

void vla_hip_get_dims(const vla_hip *m, vla_hip_dims *d) {
    if (!strcmp(m->arch, "smolvla"))
        smol_model_get_dims(m->u.smol, d);
    else if (!strcmp(m->arch, "pi05"))
        pi05_model_get_dims(m->u.pi05, d);
    else if (!strcmp(m->arch, "turbovla"))
        tv_model_get_dims(m->u.tv, d);
    else if (!strcmp(m->arch, "vla_adapter"))
        va_model_get_dims(m->u.va, d);
    else if ((!strcmp(m->arch, "xr0") || !strcmp(m->arch, "xr1")))
        xr0_model_get_dims(m->u.xr0, d);
    else if (!strcmp(m->arch, "lingbot_vla_v2"))
        lb2_model_get_dims(m->u.lb2, d);
    else if (!strcmp(m->arch, "xvla"))
        xv_model_get_dims(m->u.xv, d);
    else
        gr00t_model_get_dims(m->u.gr00t, d);
}

int vla_hip_predict(vla_hip *m, const vla_inputs_host *in, float *actions, vla_hip_stats *st) {
    if (!strcmp(m->arch, "smolvla"))
        return smol_model_predict(m->u.smol, in, actions, st);
    if (!strcmp(m->arch, "pi05"))
        return pi05_model_predict(m->u.pi05, in, actions, st);
    if (!strcmp(m->arch, "turbovla"))
        return tv_model_predict(m->u.tv, in, actions, st);
    if (!strcmp(m->arch, "vla_adapter"))
        return va_model_predict(m->u.va, in, actions, st);
    if ((!strcmp(m->arch, "xr0") || !strcmp(m->arch, "xr1")))
        return xr0_model_predict(m->u.xr0, in, actions, st);
    if (!strcmp(m->arch, "lingbot_vla_v2"))
        return lb2_model_predict(m->u.lb2, in, actions, st);
    if (!strcmp(m->arch, "xvla"))
        return xv_model_predict(m->u.xv, in, actions, st);
    return gr00t_model_predict(m->u.gr00t, in, actions, st);
}

int vla_hip_predict_reuse_prefix(vla_hip *m, const float *noise, int n_noise, float *actions,
                                 vla_hip_stats *st) {
    if (strcmp(m->arch, "pi05")) {
        fprintf(stderr, "vla-hip: %s does not support prefix reuse\n", m->arch);
        return -1;
    }
    return pi05_model_predict_reuse(m->u.pi05, noise, n_noise, actions, st);
}

int vla_hip_get_state_quantiles(const vla_hip *m, float *q01, float *q99, int cap) {
    if (strcmp(m->arch, "pi05"))
        return 0;
    return pi05_model_state_quantiles(m->u.pi05, q01, q99, cap);
}
