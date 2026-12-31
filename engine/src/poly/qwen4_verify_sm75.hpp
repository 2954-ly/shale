#pragma once
#include <cstdint>
#include <cstddef>
namespace strata::poly::verify_sm75 {
struct Attention {
    const float *qg, *kraw, *v, *qw, *kw;
    float* q;
    int8_t *kc, *vc;
    uint16_t *ks, *vs;
    const int32_t* axes;
    const long long* at;
    size_t stride;
    int rot, sections;
    float theta, eps;
};
void prepare_attention(Attention att, int rows, void* stream);

// Reuse the GR workspaces. With sg == nullptr, fo is the attention output.
struct Residual {
    float* r;
    const float *fo, *sg;
    const void* acc;
    const float *prev, *norm;
    float* inverse_rms;
    void* qx;
    const void *wd, *wu;
    float* part;
    void* ql;
    float *inj, *out;
    void* qo;
    unsigned* cnt;
    int n;
    float eps;
};
bool residual_supported();
void residual(Residual h, void* stream);
} // namespace strata::poly::verify_sm75
