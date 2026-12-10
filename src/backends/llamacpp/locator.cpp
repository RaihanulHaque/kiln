// Native ggml DualTapBoxHeadV2 implementation (see locator.h).
#include "locator.h"

#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace kiln {

namespace {

inline float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float box_iou(const kiln_box& a, const kiln_box& b) {
    const float ix0 = std::max(a.x0, b.x0);
    const float iy0 = std::max(a.y0, b.y0);
    const float ix1 = std::min(a.x1, b.x1);
    const float iy1 = std::min(a.y1, b.y1);
    const float iw  = std::max(0.0f, ix1 - ix0);
    const float ih  = std::max(0.0f, iy1 - iy0);
    const float inter = iw * ih;
    const float aa = std::max(0.0f, a.x1 - a.x0) * std::max(0.0f, a.y1 - a.y0);
    const float ab = std::max(0.0f, b.x1 - b.x0) * std::max(0.0f, b.y1 - b.y0);
    const float denom = aa + ab - inter;
    return denom > 0.0f ? inter / denom : 0.0f;
}

ggml_tensor* conv_bias_gn(ggml_context* ctx, ggml_tensor* x,
                          ggml_tensor* cw, ggml_tensor* cb,
                          ggml_tensor* gnw, ggml_tensor* gnb,
                          int pad, int dil, int n_groups, bool gelu) {
    ggml_tensor* y = ggml_conv_2d(ctx, cw, x, 1, 1, pad, pad, dil, dil);
    const int64_t oc = cb->ne[0];
    y = ggml_add(ctx, y, ggml_reshape_4d(ctx, cb, 1, 1, oc, 1));
    y = ggml_group_norm(ctx, y, n_groups, 1e-5f);
    y = ggml_mul(ctx, y, ggml_reshape_4d(ctx, gnw, 1, 1, oc, 1));
    y = ggml_add(ctx, y, ggml_reshape_4d(ctx, gnb, 1, 1, oc, 1));
    if (gelu) y = ggml_gelu_erf(ctx, y);
    return y;
}

} // namespace

void LocatorHead::free() {
    std::lock_guard<std::mutex> lock(mutex_);
    graph_ = kiln::graph::Graph();
    kgraph_ = false;
    if (weights_ctx_) {
        ggml_free(weights_ctx_);
        weights_ctx_ = nullptr;
    }
    info_ = {};
}

kiln_status LocatorHead::load(const char* path, int32_t expected_d_post, kiln_locator_info& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (weights_ctx_)
        return set_error(KILN_ERR_INVALID_ARG, "a locator head is already loaded for this model");

    ggml_context* wctx = nullptr;
    gguf_init_params gp = { /*no_alloc=*/false, &wctx };
    gguf_context* gctx = gguf_init_from_file(path, gp);
    if (!gctx || !wctx) {
        if (gctx) gguf_free(gctx);
        if (wctx) ggml_free(wctx);
        return set_error(KILN_ERR_MODEL_LOAD, std::string("failed to load locator GGUF ") + path);
    }

    auto fail = [&](kiln_status s, const std::string& msg) {
        gguf_free(gctx);
        ggml_free(wctx);
        return set_error(s, msg);
    };

    const int64_t arch_id = gguf_find_key(gctx, "general.architecture");
    if (arch_id < 0 || std::string(gguf_get_val_str(gctx, arch_id)) != "kiln-locator")
        return fail(KILN_ERR_MODEL_LOAD, "file is not a kiln-locator GGUF");

    auto get_u32 = [&](const char* key, int32_t def) -> int32_t {
        const int64_t id = gguf_find_key(gctx, key);
        return id >= 0 ? (int32_t)gguf_get_val_u32(gctx, id) : def;
    };

    const int32_t ver    = get_u32("locator.version", 0);
    const int32_t d_pre  = get_u32("locator.d_pre", 512);
    const int32_t d_post = get_u32("locator.d_post", 768);
    const int32_t vis_ch = get_u32("locator.vis_ch", 64);
    const int32_t hidden = get_u32("locator.hidden", 128);

    if (ver != 2 && ver != 3)
        return fail(KILN_ERR_MODEL_LOAD, "unsupported locator version " + std::to_string(ver) + " (expected 2 or 3)");
    if (expected_d_post > 0 && d_post != expected_d_post)
        return fail(KILN_ERR_MODEL_LOAD, "locator d_post (" + std::to_string(d_post) +
                    ") does not match model n_embd (" + std::to_string(expected_d_post) + ")");

    auto req = [&](const char* name) -> ggml_tensor* {
        return ggml_get_tensor(wctx, name);
    };
    auto load_cgn = [&](ConvGN& dst, const std::string& p, int i_conv, int i_gn) -> bool {
        dst.conv_w = req((p + "." + std::to_string(i_conv) + ".weight").c_str());
        dst.conv_b = req((p + "." + std::to_string(i_conv) + ".bias").c_str());
        dst.gn_w   = req((p + "." + std::to_string(i_gn)   + ".weight").c_str());
        dst.gn_b   = req((p + "." + std::to_string(i_gn)   + ".bias").c_str());
        return dst.conv_w && dst.conv_b && dst.gn_w && dst.gn_b;
    };
    auto load_res = [&](ResBlock& r, const std::string& p) -> bool {
        return load_cgn(r.c1, p, 0, 1) && load_cgn(r.c2, p, 3, 4);
    };

    if (ver == 3) {
        std::string err;
        kiln::graph::Graph gr;
        if (!gr.load(gctx, wctx, "head", err)) return fail(KILN_ERR_MODEL_LOAD, "locator: " + err);
        if (gr.n_inputs() != 2) return fail(KILN_ERR_MODEL_LOAD, "locator: the head graph must take two inputs (vis_in, q_ch)");
        graph_ = std::move(gr);
        kgraph_ = true;
    } else if (!load_cgn(vis_compress_, "vis_compress", 0, 1) ||
        !load_cgn(stem_,         "stem",         0, 1) ||
        !load_res(res1_,         "res1") ||
        !load_res(res2_,         "res2") ||
        !load_res(res3_,         "res3") ||
        !load_res(res4_,         "res4") ||
        !(glob_w0_ = req("glob_proj.0.weight")) ||
        !(glob_b0_ = req("glob_proj.0.bias")) ||
        !(glob_w2_ = req("glob_proj.2.weight")) ||
        !(glob_b2_ = req("glob_proj.2.bias")) ||
        !(out_w_   = req("out_head.weight")) ||
        !(out_b_   = req("out_head.bias"))) {
        return fail(KILN_ERR_MODEL_LOAD, "locator GGUF is missing required DualTapV2 tensors");
    }

    // the file's own tensor list: wctx also holds one tensor with all the weight bytes in it,
    // which counted every byte twice
    int64_t n_params = 0;
    uint64_t bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const ggml_tensor* t = ggml_get_tensor(wctx, gguf_get_tensor_name(gctx, i));
        if (t) n_params += ggml_nelements(t);
        bytes += (uint64_t)gguf_get_tensor_size(gctx, i);
    }

    gguf_free(gctx);
    weights_ctx_ = wctx;
    vis_ch_      = vis_ch;
    hidden_      = hidden;
    info_.d_pre      = d_pre;
    info_.d_post     = d_post;
    info_.version    = ver;
    info_.n_params   = n_params;
    info_.head_bytes = bytes;
    out = info_;
    return KILN_OK;
}

kiln_status LocatorHead::predict(const float* pre_n, const float* post_n,
                                 int32_t nx, int32_t ny,
                                 const float* q_vecs, const float* bg_vec, int32_t n_queries,
                                 int32_t n_threads, ggml_threadpool_t tp,
                                 const kiln_locate_options& opts,
                                 kiln_box* out_boxes, int32_t out_cap,
                                 int32_t& n_written, int32_t& total_found) const {
    if (!weights_ctx_)
        return set_error(KILN_ERR_NOT_SUPPORTED, "no locator head loaded; call kiln_model_load_locator first");
    if (nx <= 0 || ny <= 0 || n_queries <= 0)
        return set_error(KILN_ERR_INVALID_ARG, "invalid grid or query count");

    const int32_t d_pre  = info_.d_pre;
    const int32_t d_post = info_.d_post;
    const int32_t N      = nx * ny;
    const int32_t Q      = n_queries;

    // 1. Prepare vis_in [nx, ny, d_pre + d_post, 1] in ggml (W, H, C, N) layout
    std::vector<float> vis_in_buf((size_t)N * (d_pre + d_post));
    for (int32_t p = 0; p < N; ++p) {
        const float* pr = pre_n  + (size_t)p * d_pre;
        const float* po = post_n + (size_t)p * d_post;
        for (int32_t c = 0; c < d_pre; ++c)
            vis_in_buf[(size_t)c * N + p] = pr[c];
        for (int32_t c = 0; c < d_post; ++c)
            vis_in_buf[(size_t)(d_pre + c) * N + p] = po[c];
    }

    // 2. Prepare bg_map [N] and img_pool [d_post] (L2-normalized mean of post_n)
    std::vector<float> bg_map((size_t)N, 0.0f);
    std::vector<float> img_pool((size_t)d_post, 0.0f);
    for (int32_t p = 0; p < N; ++p) {
        const float* po = post_n + (size_t)p * d_post;
        float dot = 0.0f;
        for (int32_t d = 0; d < d_post; ++d) {
            dot += po[d] * bg_vec[d];
            img_pool[d] += po[d];
        }
        bg_map[p] = dot;
    }
    {
        float norm2 = 0.0f;
        for (int32_t d = 0; d < d_post; ++d) {
            img_pool[d] /= (float)N;
            norm2 += img_pool[d] * img_pool[d];
        }
        const float inv = norm2 > 1e-12f ? 1.0f / std::sqrt(norm2) : 0.0f;
        for (int32_t d = 0; d < d_post; ++d) img_pool[d] *= inv;
    }

    // 3. Prepare q_coords_ch [nx, ny, 8, Q]:
    //    channel order: [gx, gy, raw_cos, diff, zmap, rel, smax, glob]
    std::vector<float> q_ch_buf((size_t)Q * 8 * N);
    std::vector<float> raw_cos((size_t)N), diff((size_t)N), smax((size_t)N);
    for (int32_t q = 0; q < Q; ++q) {
        const float* qv = q_vecs + (size_t)q * d_post;
        float glob = 0.0f;
        for (int32_t d = 0; d < d_post; ++d) glob += qv[d] * img_pool[d];

        double sum = 0.0;
        float lo = 1e30f, hi = -1e30f;
        for (int32_t p = 0; p < N; ++p) {
            const float* po = post_n + (size_t)p * d_post;
            float dot = 0.0f;
            for (int32_t d = 0; d < d_post; ++d) dot += po[d] * qv[d];
            raw_cos[p] = dot;
            const float df = dot - bg_map[p];
            diff[p] = df;
            sum += df;
            if (df < lo) lo = df;
            if (df > hi) hi = df;
        }
        const float mu = (float)(sum / (double)N);
        double var_sum = 0.0;
        for (int32_t p = 0; p < N; ++p) {
            const double d0 = (double)diff[p] - (double)mu;
            var_sum += d0 * d0;
        }
        // PyTorch .std() uses Bessel's correction (N - 1)
        const float sd = std::max(1e-4f, (float)std::sqrt(var_sum / (double)std::max(1, N - 1)));
        const float span = std::max(1e-4f, hi - lo);

        // Softmax(diff / 0.05) * N
        double sm_sum = 0.0;
        for (int32_t p = 0; p < N; ++p) {
            const float e = std::exp((diff[p] - hi) / 0.05f);
            smax[p] = e;
            sm_sum += e;
        }
        const float sm_scale = (float)N / (float)std::max(sm_sum, 1e-12);

        float* base = q_ch_buf.data() + (size_t)q * 8 * N;
        for (int32_t y = 0; y < ny; ++y) {
            const float gy = ((float)y + 0.5f) / (float)ny;
            for (int32_t x = 0; x < nx; ++x) {
                const int32_t p = y * nx + x;
                const float gx = ((float)x + 0.5f) / (float)nx;
                base[(size_t)0 * N + p] = gx;
                base[(size_t)1 * N + p] = gy;
                base[(size_t)2 * N + p] = raw_cos[p];
                base[(size_t)3 * N + p] = diff[p];
                base[(size_t)4 * N + p] = clampf((diff[p] - mu) / sd, -5.0f, 5.0f);
                base[(size_t)5 * N + p] = (diff[p] - lo) / span;
                base[(size_t)6 * N + p] = smax[p] * sm_scale;
                base[(size_t)7 * N + p] = glob;
            }
        }
    }

    std::vector<float> out_buf((size_t)Q * 5 * N);
    if (kgraph_) {
        // 4 (version 3). The kgraph graph: inputs (1, d_pre + d_post, ny, nx) and (Q, 8, ny, nx),
        // output (Q, 5, ny, nx); in ONNX order that is exactly the layout of the buffers above
        ggml_backend_t backend = ggml_backend_cpu_init();
        if (!backend) return set_error(KILN_ERR_INTERNAL, "failed to init CPU backend for locator");
        ggml_backend_cpu_set_n_threads(backend, std::max(1, n_threads));
        if (tp) ggml_backend_cpu_set_threadpool(backend, tp);
        std::vector<kiln::graph::Tensor> outs;
        std::string err;
        bool ok;
        {
            std::lock_guard<std::mutex> lock(mutex_);       // the graph keeps its activation memory between runs
            ok = graph_.run(backend, {{{1, d_pre + d_post, ny, nx}, vis_in_buf.data()}, {{Q, 8, ny, nx}, q_ch_buf.data()}}, outs, err);
        }
        ggml_backend_free(backend);
        if (!ok) return set_error(KILN_ERR_BACKEND, "locator: " + err);
        if (outs.size() != 1 || outs[0].data.size() != out_buf.size())
            return set_error(KILN_ERR_BACKEND, "locator: the head graph's output is not (Q, 5, ny, nx)");
        out_buf = std::move(outs[0].data);
    } else {
    // 4. Build and run the ggml computation graph on CPU
    const size_t meta_bytes = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false);
    std::vector<uint8_t> meta_buf(meta_bytes);
    ggml_init_params gip = { meta_bytes, meta_buf.data(), /*no_alloc=*/true };
    ggml_context* ctx = ggml_init(gip);
    if (!ctx) return set_error(KILN_ERR_OUT_OF_MEMORY, "failed to create locator ggml context");

    ggml_tensor* t_vis_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nx, ny, d_pre + d_post, 1);
    ggml_tensor* t_q_ch   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nx, ny, 8, Q);

    // vis_compress: 1x1 conv -> GN(8) -> GELU
    ggml_tensor* vis = conv_bias_gn(ctx, t_vis_in,
                                    vis_compress_.conv_w, vis_compress_.conv_b,
                                    vis_compress_.gn_w,   vis_compress_.gn_b,
                                    /*pad=*/0, /*dil=*/1, /*n_groups=*/8, /*gelu=*/true);
    ggml_tensor* vis_q = (Q > 1)
        ? ggml_repeat(ctx, vis, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nx, ny, vis_ch_, Q))
        : vis;
    ggml_tensor* x = ggml_concat(ctx, vis_q, t_q_ch, /*dim=*/2);

    // stem: 3x3 conv -> GN(16) -> GELU
    ggml_tensor* h = conv_bias_gn(ctx, x,
                                  stem_.conv_w, stem_.conv_b,
                                  stem_.gn_w,   stem_.gn_b,
                                  /*pad=*/1, /*dil=*/1, /*n_groups=*/16, /*gelu=*/true);

    auto run_res = [&](ggml_tensor* inp, const ResBlock& r, int pad1, int dil1) -> ggml_tensor* {
        ggml_tensor* y = conv_bias_gn(ctx, inp, r.c1.conv_w, r.c1.conv_b, r.c1.gn_w, r.c1.gn_b,
                                      pad1, dil1, 16, /*gelu=*/true);
        y = conv_bias_gn(ctx, y, r.c2.conv_w, r.c2.conv_b, r.c2.gn_w, r.c2.gn_b,
                         /*pad=*/1, /*dil=*/1, 16, /*gelu=*/false);
        return ggml_gelu_erf(ctx, ggml_add(ctx, inp, y));
    };

    h = run_res(h, res1_, /*pad1=*/1, /*dil1=*/1);
    h = run_res(h, res2_, /*pad1=*/2, /*dil1=*/2);

    // Global context pooling: h.mean(dim=(H, W)) -> Linear -> GELU -> Linear -> add -> GELU
    ggml_tensor* h_flat = ggml_reshape_3d(ctx, ggml_cont(ctx, h), (int64_t)N, hidden_, Q);
    ggml_tensor* h_mean = ggml_reshape_2d(ctx, ggml_mean(ctx, h_flat), hidden_, Q);
    ggml_tensor* g = ggml_mul_mat(ctx, glob_w0_, h_mean);
    g = ggml_add(ctx, g, ggml_reshape_2d(ctx, glob_b0_, hidden_, 1));
    g = ggml_gelu_erf(ctx, g);
    g = ggml_mul_mat(ctx, glob_w2_, g);
    g = ggml_add(ctx, g, ggml_reshape_2d(ctx, glob_b2_, hidden_, 1));
    ggml_tensor* g_4d = ggml_reshape_4d(ctx, g, 1, 1, hidden_, Q);
    h = ggml_gelu_erf(ctx, ggml_add(ctx, h, g_4d));

    h = run_res(h, res3_, /*pad1=*/1, /*dil1=*/1);
    h = run_res(h, res4_, /*pad1=*/2, /*dil1=*/2);

    // out_head: 1x1 conv -> [nx, ny, 5, Q]
    ggml_tensor* out_t = ggml_conv_2d(ctx, out_w_, h, 1, 1, 0, 0, 1, 1);
    out_t = ggml_add(ctx, out_t, ggml_reshape_4d(ctx, out_b_, 1, 1, 5, 1));

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 512, false);
    ggml_build_forward_expand(gf, out_t);

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        ggml_free(ctx);
        return set_error(KILN_ERR_INTERNAL, "failed to init CPU backend for locator");
    }
    const int nth = std::max(1, n_threads);
    ggml_backend_cpu_set_n_threads(backend, nth);
    if (tp) ggml_backend_cpu_set_threadpool(backend, tp);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr || !ggml_gallocr_alloc_graph(allocr, gf)) {
        if (allocr) ggml_gallocr_free(allocr);
        ggml_backend_free(backend);
        ggml_free(ctx);
        return set_error(KILN_ERR_OUT_OF_MEMORY, "failed to allocate locator compute graph");
    }

    ggml_backend_tensor_set(t_vis_in, vis_in_buf.data(), 0, vis_in_buf.size() * sizeof(float));
    ggml_backend_tensor_set(t_q_ch,   q_ch_buf.data(),   0, q_ch_buf.size() * sizeof(float));

    const ggml_status gs = ggml_backend_graph_compute(backend, gf);
    if (gs == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(out_t, out_buf.data(), 0, out_buf.size() * sizeof(float));
    }

    ggml_gallocr_free(allocr);
    ggml_backend_free(backend);
    ggml_free(ctx);

    if (gs != GGML_STATUS_SUCCESS)
        return set_error(KILN_ERR_BACKEND, "locator ggml graph compute failed");
    }

    // 5. Decode boxes + per-query NMS
    std::vector<kiln_box> all_kept;
    std::vector<kiln_box> cands((size_t)N);
    std::vector<int32_t> order((size_t)N);
    std::iota(order.begin(), order.end(), 0);

    for (int32_t q = 0; q < Q; ++q) {
        const float* ob = out_buf.data() + (size_t)q * 5 * N;
        for (int32_t y = 0; y < ny; ++y) {
            const float gy = ((float)y + 0.5f) / (float)ny;
            for (int32_t x = 0; x < nx; ++x) {
                const int32_t p = y * nx + x;
                const float gx = ((float)x + 0.5f) / (float)nx;
                kiln_box b{};
                b.query_index = q;
                b.y0    = clampf(gy - sigmoidf(ob[(size_t)0 * N + p]), 0.0f,   0.995f);
                b.y1    = clampf(gy + sigmoidf(ob[(size_t)1 * N + p]), 0.005f, 1.0f);
                b.x0    = clampf(gx - sigmoidf(ob[(size_t)2 * N + p]), 0.0f,   0.995f);
                b.x1    = clampf(gx + sigmoidf(ob[(size_t)3 * N + p]), 0.005f, 1.0f);
                b.score = sigmoidf(ob[(size_t)4 * N + p]);
                cands[p] = b;
            }
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return cands[a].score > cands[b].score;
        });
        std::vector<kiln_box> kept_q;
        for (int32_t idx : order) {
            const kiln_box& cand = cands[idx];
            if (cand.score < opts.min_score) break;
            bool suppress = false;
            for (const auto& k : kept_q) {
                if (box_iou(cand, k) >= opts.nms_iou) { suppress = true; break; }
            }
            if (!suppress) {
                kept_q.push_back(cand);
                if ((int32_t)kept_q.size() >= opts.max_boxes) break;
            }
        }
        all_kept.insert(all_kept.end(), kept_q.begin(), kept_q.end());
    }

    std::sort(all_kept.begin(), all_kept.end(), [](const kiln_box& a, const kiln_box& b) {
        return a.score > b.score;
    });

    total_found = (int32_t)all_kept.size();
    n_written   = std::min(total_found, out_cap);
    for (int32_t i = 0; i < n_written; ++i) out_boxes[i] = all_kept[i];
    return KILN_OK;
}

} // namespace kiln
