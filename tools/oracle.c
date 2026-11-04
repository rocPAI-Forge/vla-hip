/*
 * vla-oracle: runs one prediction through vla.cpp's CPU build (libvla) on an
 * inputs directory, with the noise taken from the directory so the result is
 * reproducible. Its actions are the reference vla-hip is gated against.
 * --config passes a vla.cpp config JSON, e.g. {"runtime": {"weight_dtype": "f32"}}.
 */
#include "io.h"
#include "vla.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *p) {
    fprintf(stderr,
            "usage: %s --gguf model.gguf --inputs DIR [--out actions.f32] [--bench N]\n"
            "          [--img-emb emb.f32 --img-views N] [--config vla.cpp-config.json]\n", p);
}

int main(int argc, char **argv) {
    const char *gguf = NULL, *dir = NULL, *out = NULL, *emb_path = NULL, *config = NULL;
    int bench = 0, emb_views = 0;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--gguf") && v)           { gguf = v; ++i; }
        else if (!strcmp(a, "--inputs") && v)    { dir = v; ++i; }
        else if (!strcmp(a, "--out") && v)       { out = v; ++i; }
        else if (!strcmp(a, "--bench") && v)     { bench = atoi(v); ++i; }
        else if (!strcmp(a, "--img-emb") && v)   { emb_path = v; ++i; }
        else if (!strcmp(a, "--img-views") && v) { emb_views = atoi(v); ++i; }
        else if (!strcmp(a, "--config") && v)    { config = v; ++i; }
        else { usage(argv[0]); return 1; }
    }
    if (!gguf || !dir) {
        usage(argv[0]);
        return 1;
    }

    vla_model *m = vla_model_load(NULL, gguf, config);
    if (!m) {
        fprintf(stderr, "oracle: vla_model_load failed\n");
        return 1;
    }
    vla_config cfg;
    vla_model_config(m, &cfg);

    vla_inputs_host in;
    if (vla_load_inputs(dir, 0, &in))
        return 1;
    if (in.n_noise != (int)(cfg.n_suffix * cfg.max_action_dim)) {
        fprintf(stderr, "oracle: noise.f32 has %d floats, expected %lld\n", in.n_noise,
                (long long)(cfg.n_suffix * cfg.max_action_dim));
        return 1;
    }
    float *state = calloc((size_t)cfg.max_state_dim, sizeof(float));
    for (int i = 0; i < in.n_state && i < cfg.max_state_dim; ++i)
        state[i] = in.state[i];

    vla_image views[VLA_MAX_VIEWS];
    for (int v = 0; v < in.n_views; ++v) {
        views[v].data   = in.images[v];
        views[v].w      = in.side;
        views[v].h      = in.side;
        views[v].format = VLA_PIXEL_U8;
    }

    float *emb = NULL;
    if (emb_path) {
        size_t sz = 0;
        emb = vla_read_file(emb_path, &sz);
        if (!emb) {
            fprintf(stderr, "oracle: cannot read %s\n", emb_path);
            return 1;
        }
    }

    vla_inputs vi;
    memset(&vi, 0, sizeof(vi));
    vi.images              = views;
    vi.n_images            = in.n_views;
    vi.precomputed_img_emb = emb;
    vi.n_img_views         = emb ? emb_views : 0;
    vi.lang_tokens         = in.tokens;
    vi.n_lang              = in.n_tokens;
    vi.state               = state;
    vi.noise               = in.noise;
    vi.timing_detail       = VLA_TIMING_NONE;

    float *act = NULL;
    int64_t n_act = 0;
    const int runs = bench > 0 ? bench : 1;
    double best = 1e30, sum = 0, s_vis = 0, s_inf = 0, s_pre = 0, s_den = 0;
    for (int r = 0; r < runs + (bench > 0 ? 1 : 0); ++r) {
        if (act)
            vla_free_actions(act);
        const double t0 = vla_now_ms();
        if (vla_predict(m, &vi, &act, &n_act) != VLA_OK) {
            fprintf(stderr, "oracle: vla_predict failed\n");
            return 2;
        }
        const double ms = vla_now_ms() - t0;
        if (bench > 0 && r == 0)
            continue; /* warmup */
        sum += ms;
        if (ms < best)
            best = ms;
        vla_stats st;
        vla_last_stats(m, &st);
        s_vis += st.ms_vision;
        s_inf += st.ms_inference;
        s_pre += st.ms_prefill;
        s_den += st.ms_denoise;
        if (bench > 0)
            fprintf(stderr, "oracle: run %d total %.1f ms (vision %.1f, inference %.1f)\n",
                    r, ms, st.ms_vision, st.ms_inference);
    }
    if (bench > 0) {
        printf("oracle_cpu_ms min=%.2f mean=%.2f runs=%d\n", best, sum / runs, runs);
        /* prefill / denoise are only filled when vla.cpp splits the graph
         * (VLA_TIMING_SPLIT=1 on a vla.cpp build that has it) */
        printf("oracle_cpu_phase_ms vision=%.2f inference=%.2f", s_vis / runs, s_inf / runs);
        if (s_pre > 0)
            printf(" prefill=%.2f denoise=%.2f", s_pre / runs, s_den / runs);
        printf("\n");
    }

    if (out && vla_write_f32(out, act, (size_t)n_act))
        return 1;
    printf("oracle: %lld actions, row0:", (long long)n_act);
    for (int j = 0; j < cfg.real_action_dim; ++j)
        printf(" %.5f", act[j]);
    printf("\n");

    vla_free_actions(act);
    free(state);
    free(emb);
    vla_free_inputs(&in);
    vla_model_free(m);
    return 0;
}
