#include "io.h"
#include "vla_hip.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *p) {
    fprintf(stderr,
            "usage: %s --gguf model.gguf --inputs DIR [--out actions.f32]\n"
            "          [--bench N] [--cache-frames K] [--no-graph] [--phase] [--gelu-fp16]\n"
            "  --bench N         run N timed predictions after 3 warmups\n"
            "  --cache-frames K  bench: every K-th call runs the full model, the others\n"
            "                    reuse its prefix and only denoise (pi05)\n"
            "  --no-graph        launch kernels eagerly instead of one HIP graph\n"
            "  --phase           eager run with per-phase GPU timing\n"
            "  --gelu-fp16       round the vision GELU through fp16 like ggml-cpu\n", p);
}

static int cmp_d(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* Linear-interpolated percentile of sorted s[0..n) (numpy's default). */
static double pct(const double *s, int n, double q) {
    const double pos = q * (n - 1);
    const int lo = (int)pos, hi = lo + 1 < n ? lo + 1 : lo;
    return s[lo] + (pos - lo) * (s[hi] - s[lo]);
}

int main(int argc, char **argv) {
    const char *gguf = NULL, *dir = NULL, *out = NULL;
    int bench = 0, cache_frames = 1;
    vla_hip_opts opts = { .use_graph = 1, .gelu_fp16_lut = 0, .phase_timing = 0 };
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--gguf") && v)        { gguf = v; ++i; }
        else if (!strcmp(a, "--inputs") && v) { dir = v; ++i; }
        else if (!strcmp(a, "--out") && v)    { out = v; ++i; }
        else if (!strcmp(a, "--bench") && v)  { bench = atoi(v); ++i; }
        else if (!strcmp(a, "--cache-frames") && v) { cache_frames = atoi(v); ++i; }
        else if (!strcmp(a, "--no-graph"))    opts.use_graph = 0;
        else if (!strcmp(a, "--phase"))       opts.phase_timing = 1;
        else if (!strcmp(a, "--gelu-fp16"))   opts.gelu_fp16_lut = 1;
        else { usage(argv[0]); return 1; }
    }
    if (!gguf || !dir || cache_frames < 1) {
        usage(argv[0]);
        return 1;
    }

    const double tl = vla_now_ms();
    vla_inputs_host in;
    if (vla_load_inputs(dir, 0, &in))
        return 1;
    vla_hip *m = vla_hip_load(gguf, in.n_views, &opts);
    if (!m)
        return 1;
    vla_hip_dims d;
    vla_hip_get_dims(m, &d);
    fprintf(stderr,
            "vla-hip: loaded in %.0f ms (%d view(s), %d tokens, chunk=%d steps=%d)\n",
            vla_now_ms() - tl, in.n_views, in.n_tokens, d.chunk, d.num_steps);

    float *act = malloc((size_t)d.chunk * d.max_action_dim * sizeof(float));
    vla_hip_stats st;
    if (vla_hip_predict(m, &in, act, &st))
        return 2;
    fprintf(stderr, "vla-hip: first predict %.2f ms\n", st.ms_total);

    if (bench > 0) {
        for (int w = 0; w < 3; ++w)
            vla_hip_predict(m, &in, act, &st);
        double *ms = malloc((size_t)bench * sizeof(double));
        double *mf = malloc((size_t)bench * sizeof(double));
        double *mr = malloc((size_t)bench * sizeof(double));
        int nf = 0, nr = 0;
        double sum = 0, sv = 0, sp = 0, sd = 0;
        for (int r = 0; r < bench; ++r) {
            const int reuse = r % cache_frames != 0;
            if (reuse ? vla_hip_predict_reuse_prefix(m, in.noise, in.n_noise, act, &st)
                      : vla_hip_predict(m, &in, act, &st))
                return 2;
            ms[r] = st.ms_total;
            sum += st.ms_total;
            if (reuse) {
                mr[nr++] = st.ms_total;
            } else {
                mf[nf++] = st.ms_total;
                sv += st.ms_vision; sp += st.ms_prefix; sd += st.ms_denoise;
            }
        }
        qsort(ms, (size_t)bench, sizeof(double), cmp_d);
        printf("vla_hip_ms min=%.2f p50=%.2f p95=%.2f mean=%.2f max=%.2f runs=%d graph=%d\n",
               ms[0], pct(ms, bench, 0.50), pct(ms, bench, 0.95), sum / bench, ms[bench - 1],
               bench, st.used_graph);
        if (opts.phase_timing)
            printf("vla_hip_phase_ms vision=%.2f prefix=%.2f denoise=%.2f\n", sv / nf, sp / nf,
                   sd / nf);
        if (cache_frames > 1) {
            qsort(mf, (size_t)nf, sizeof(double), cmp_d);
            qsort(mr, (size_t)nr, sizeof(double), cmp_d);
            printf("vla_hip_cache_frames=%d full_p50=%.2f reuse_p50=%.2f mean=%.2f calls_per_s=%.2f\n",
                   cache_frames, pct(mf, nf, 0.50), nr ? pct(mr, nr, 0.50) : 0.0, sum / bench,
                   1000.0 * bench / sum);
        }
        free(ms);
        free(mf);
        free(mr);
    }

    if (out && vla_write_f32(out, act, (size_t)d.chunk * d.max_action_dim))
        return 1;
    printf("vla-hip: %d x %d actions, row0:", d.chunk, d.max_action_dim);
    for (int j = 0; j < d.real_action_dim; ++j)
        printf(" %.5f", act[j]);
    printf("\n");

    free(act);
    vla_free_inputs(&in);
    vla_hip_free(m);
    return 0;
}
