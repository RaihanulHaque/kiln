// Native ggml implementation of the Dual-Tap open-vocabulary bounding box head
// (DualTapBoxHeadV2) for kiln_locate.
//
// Weights are loaded from a GGUF with general.architecture = "kiln-locator":
//   version 2 (scripts/convert_locator.py, ~2.6 MB, F16): the network is built by hand below;
//   version 3 (scripts/locator_to_kgraph.py, F32): the same network as a kgraph graph
//     ("kgraph.head.graph"), run by kiln::graph (docs/GRAPH_FORMAT.md).
// Both prepare the inputs and decode the boxes the same way. Runs pure ggml on CPU.
#pragma once
#include "../../core/internal.h"
#include "locator_grid.h"
#include "../../graph/graph.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <mutex>
#include <string>
#include <vector>

namespace kiln {

class LocatorHead {
public:
    ~LocatorHead() { free(); }

    void free();
    bool loaded() const { return weights_ctx_ != nullptr; }

    int32_t d_pre()  const { return info_.d_pre; }
    int32_t d_post() const { return info_.d_post; }
    const kiln_locator_info& info() const { return info_; }

    // Loads the Dual-Tap GGUF head. Validates d_post against expected_d_post (> 0).
    kiln_status load(const char* path, int32_t expected_d_post, kiln_locator_info& out);

    // Runs DualTapBoxHeadV2 + per-query NMS on L2-normalized pre-LM and post-LM patch grids.
    //   pre_n:  [ny * nx * d_pre]  (row-major y, x, d), L2-normalized per patch
    //   post_n: [ny * nx * d_post] (row-major y, x, d), L2-normalized per patch
    //   q_vecs: [n_queries * d_post], L2-normalized per query
    //   bg_vec: [d_post], L2-normalized background text embedding
    kiln_status predict(const float* pre_n, const float* post_n,
                        int32_t nx, int32_t ny,
                        const float* q_vecs, const float* bg_vec, int32_t n_queries,
                        int32_t n_threads, ggml_threadpool_t tp,
                        const kiln_locate_options& opts,
                        kiln_box* out_boxes, int32_t out_cap,
                        int32_t& n_written, int32_t& total_found) const;


private:
    struct ConvGN {
        ggml_tensor* conv_w = nullptr;
        ggml_tensor* conv_b = nullptr;
        ggml_tensor* gn_w   = nullptr;
        ggml_tensor* gn_b   = nullptr;
    };
    struct ResBlock {
        ConvGN c1;
        ConvGN c2;
    };

    ggml_context*     weights_ctx_ = nullptr;
    kiln_locator_info info_{};
    int32_t           vis_ch_ = 64;
    int32_t           hidden_ = 128;

    ConvGN       vis_compress_{};
    ConvGN       stem_{};
    ResBlock     res1_{};
    ResBlock     res2_{};
    ggml_tensor* glob_w0_ = nullptr;
    ggml_tensor* glob_b0_ = nullptr;
    ggml_tensor* glob_w2_ = nullptr;
    ggml_tensor* glob_b2_ = nullptr;
    ResBlock     res3_{};
    ResBlock     res4_{};
    ggml_tensor* out_w_   = nullptr;
    ggml_tensor* out_b_   = nullptr;

    kiln::graph::Graph graph_;      // version 3
    bool               kgraph_ = false;

    mutable std::mutex mutex_;
};

} // namespace kiln
