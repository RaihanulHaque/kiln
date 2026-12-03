// The patch grid (columns x rows) of an encoded image, for kiln_locate. Header-only so the
// rule is unit-tested in kiln-tests (test_locator_grid) without loading a model.
//
// mtmd does not report the grid for projectors without M-RoPE (gemma4v gives nx = n_tok,
// ny = 1), so it is recovered from the token count. The dyn-size preprocessor keeps the
// image's aspect ratio, up to rounding each side to a multiple of 48 px, and nx * ny == n_tok,
// so the true grid is the factor pair of n_tok nearest the image's ratio.
//
// The distance is measured on a log scale, so "twice as wide" and "twice as tall" count the
// same. A plain difference of ratios does not: for a 40x638 image (ratio 0.063) the true grid
// 3x34 (0.088) and the wrong 2x51 (0.039) look about equally close, and it picked the wrong one.
// Simulating mtmd's resize over 181,540 image sizes with token limits 70 to 1120, the log
// distance found the true grid every time; the plain difference missed 365 tall, narrow images.
#pragma once
#include <cmath>
#include <cstdint>

namespace kiln {

inline void locator_grid(int32_t n_tok, int32_t img_w, int32_t img_h, int32_t& nx, int32_t& ny) {
    nx = n_tok > 0 ? n_tok : 1;
    ny = 1;
    if (n_tok <= 0) return;
    const double ar = (img_w > 0 && img_h > 0) ? (double)img_w / (double)img_h : 1.0;
    double best = INFINITY;
    for (int32_t d = 1; (int64_t)d * d <= n_tok; ++d) {
        if (n_tok % d != 0) continue;
        const int32_t q = n_tok / d;
        const int32_t pairs[2][2] = {{q, d}, {d, q}};
        for (const auto& p : pairs) {
            const double err = std::fabs(std::log(((double)p[0] / (double)p[1]) / ar));
            if (err < best) { best = err; nx = p[0]; ny = p[1]; }
        }
    }
}

} // namespace kiln
