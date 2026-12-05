// A C wrapper over Embodied.cpp's C++ API for X-VLA, so that
// python/xvla_oracle.py can drive Embodied.cpp's CPU engine one request at a
// time (xvla-parity loads the checkpoint per run). The predict path is the one
// tools/xvla_parity.cpp calls: vla::model_load and vla::predict, U8 views,
// domain_id. VLA_XVLA_F32_WEIGHTS=1 selects its F32 weights, as for xvla-parity.
//
//   make xvla-oracle   ->  libxvla_oracle.so, linked to Embodied.cpp's build-xvla-cpu

#include "model.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {

void *xvlao_load(const char *ckpt) {
    return vla::model_load("", ckpt, "");
}

void xvlao_free(void *h) {
    vla::model_free(static_cast<vla::Model *>(h));
}

// views: n_views interleaved RGB u8 images of side x side; out: out_n floats
// (30 x 20). Returns 0, or a negative code.
int xvlao_predict(void *h, const uint8_t *views, int n_views, int side, const int32_t *tokens,
                  int n_tokens, const float *state, const float *noise, int domain_id, float *out,
                  int out_n, float *ms_total) {
    auto *m = static_cast<vla::Model *>(h);
    if (!m || n_views < 1 || n_views > 3)
        return -1;
    std::vector<vla::ImageView> iv((size_t)n_views);
    const size_t per = (size_t)3 * side * side;
    for (int v = 0; v < n_views; ++v) {
        iv[(size_t)v].data = views + per * (size_t)v;
        iv[(size_t)v].w = side;
        iv[(size_t)v].h = side;
        iv[(size_t)v].format = vla::PixelFormat::U8;
    }
    vla::Inputs in{};
    in.images = iv.data();
    in.n_images = n_views;
    in.lang_tokens = tokens;
    in.n_lang = n_tokens;
    in.state = state;
    in.noise = noise;
    in.domain_id = domain_id;
    std::vector<float> a = vla::predict(m, in);
    if ((int)a.size() != out_n) {
        std::fprintf(stderr, "xvla-oracle: chunk is %zu floats, expected %d\n", a.size(), out_n);
        return -2;
    }
    std::memcpy(out, a.data(), (size_t)out_n * sizeof(float));
    if (ms_total)
        *ms_total = vla::last_stats(m).ms_total;
    return 0;
}

}
