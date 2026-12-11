#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct gguf_context;
struct ggml_context;
struct ggml_tensor;

namespace kiln::zipformer {

struct HParams {
    int32_t decode_chunk_len = 32;
    int32_t chunk_input_frames = 45;
    int32_t n_stacks = 6;
    std::vector<int32_t> num_layers;
    std::vector<int32_t> encoder_dims;
    std::vector<int32_t> ds_factors;
    std::vector<int32_t> cnn_kernels;
    std::vector<int32_t> left_ctx;
    std::vector<int32_t> q_head_dims;
    std::vector<int32_t> v_head_dims;
    std::vector<int32_t> pos_head_dims;
    int32_t pos_emb_dim = 48;
    std::vector<int32_t> num_heads;
    std::vector<int32_t> ff1_dims;
    std::vector<int32_t> ff2_dims;
    std::vector<int32_t> ff3_dims;
    int32_t out_ds = 2;
    int32_t joiner_dim = 512;
    int32_t vocab_size = 500;
    int32_t dec_dim = 512;
    int32_t context_size = 2;
    int32_t dec_conv_groups = 128;
};

struct LayerWeights {
    ggml_tensor *attn_w_in_w = nullptr, *attn_w_in_b = nullptr;
    ggml_tensor *attn_w_pos_w = nullptr;
    ggml_tensor *ff1_in_w = nullptr, *ff1_in_b = nullptr;
    ggml_tensor *ff1_out_w = nullptr, *ff1_out_b = nullptr;
    ggml_tensor *nonlin_in_w = nullptr, *nonlin_in_b = nullptr;
    ggml_tensor *nonlin_out_w = nullptr, *nonlin_out_b = nullptr;
    ggml_tensor *attn1_in_w = nullptr, *attn1_in_b = nullptr;
    ggml_tensor *attn1_out_w = nullptr, *attn1_out_b = nullptr;
    ggml_tensor *conv1_in_w = nullptr, *conv1_in_b = nullptr;
    ggml_tensor *conv1_causal_w = nullptr, *conv1_causal_b = nullptr;
    ggml_tensor *conv1_chunk_w = nullptr, *conv1_chunk_b = nullptr;
    ggml_tensor *conv1_edge_l = nullptr, *conv1_edge_r = nullptr;
    ggml_tensor *conv1_out_w = nullptr, *conv1_out_b = nullptr;
    ggml_tensor *ff2_in_w = nullptr, *ff2_in_b = nullptr;
    ggml_tensor *ff2_out_w = nullptr, *ff2_out_b = nullptr;
    ggml_tensor *bypass_mid_scale = nullptr;
    ggml_tensor *attn2_in_w = nullptr, *attn2_in_b = nullptr;
    ggml_tensor *attn2_out_w = nullptr, *attn2_out_b = nullptr;
    ggml_tensor *conv2_in_w = nullptr, *conv2_in_b = nullptr;
    ggml_tensor *conv2_causal_w = nullptr, *conv2_causal_b = nullptr;
    ggml_tensor *conv2_chunk_w = nullptr, *conv2_chunk_b = nullptr;
    ggml_tensor *conv2_edge_l = nullptr, *conv2_edge_r = nullptr;
    ggml_tensor *conv2_out_w = nullptr, *conv2_out_b = nullptr;
    ggml_tensor *ff3_in_w = nullptr, *ff3_in_b = nullptr;
    ggml_tensor *ff3_out_w = nullptr, *ff3_out_b = nullptr;
    ggml_tensor *norm_b = nullptr, *norm_log_scale = nullptr;
    ggml_tensor *bypass_scale = nullptr;
};

struct StackWeights {
    ggml_tensor *downsample_b = nullptr;       // nullptr for stack 0
    ggml_tensor *out_combiner_scale = nullptr; // nullptr for stack 0
    std::vector<LayerWeights> layers;
};

struct LayerCache {
    std::vector<float> key;         // [L, H*qd]
    std::vector<float> nonlin_attn; // [L, 3*d/4]
    std::vector<float> val1;        // [L, H*vd]
    std::vector<float> val2;        // [L, H*vd]
    std::vector<float> conv1;       // [d, k_pad]
    std::vector<float> conv2;       // [d, k_pad]
};

struct StreamingState {
    std::vector<float> embed_states; // [128 * 3 * 19]
    int64_t processed_lens = 0;
    std::vector<LayerCache> layers;
    std::vector<int32_t> dec_ctx;    // [context_size], initialized to 0 (blank)
    std::vector<float> dec_out;      // [joiner_dim]
};

class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    static bool is_zipformer2_gguf(const char* path);
    bool load(const std::string& path, std::string& err);

    const HParams& hparams() const { return hp_; }
    const std::vector<std::string>& tokens() const { return tokens_; }
    const std::string& quant_name() const { return quant_name_; }
    int64_t n_params() const { return n_params_; }
    uint64_t file_bytes() const { return file_bytes_; }

    StreamingState make_state() const;

    // Transcribe 16 kHz mono float PCM in [-1, 1]. Calls on_piece(utf8) as pieces arrive;
    // return false from on_piece to cancel early. should_stop() is asked before every chunk
    // (about 0.3 s of audio); returning true ends the call. Either way transcribe returns false.
    bool transcribe(const float* pcm, size_t n_samples, int n_threads,
                    const std::function<bool(const char*)>& on_piece,
                    const std::function<bool()>& should_stop = nullptr,
                    int* out_tokens = nullptr) const;

private:
    gguf_context* gguf_ = nullptr;
    ggml_context* ctx_ = nullptr;
    HParams hp_;
    std::vector<std::string> tokens_;
    std::string quant_name_ = "F32";
    int64_t n_params_ = 0;
    uint64_t file_bytes_ = 0;

    // Weight tensors
    ggml_tensor* pos_emb_ = nullptr;
    ggml_tensor *embed_conv0_w_ = nullptr, *embed_conv0_b_ = nullptr;
    ggml_tensor *embed_conv4_w_ = nullptr, *embed_conv4_b_ = nullptr;
    ggml_tensor *embed_conv7_w_ = nullptr, *embed_conv7_b_ = nullptr;
    ggml_tensor *embed_cn_dw_w_ = nullptr, *embed_cn_dw_b_ = nullptr;
    ggml_tensor *embed_cn_pw1_w_ = nullptr, *embed_cn_pw1_b_ = nullptr;
    ggml_tensor *embed_cn_pw2_w_ = nullptr, *embed_cn_pw2_b_ = nullptr;
    ggml_tensor *embed_out_w_ = nullptr, *embed_out_b_ = nullptr;
    ggml_tensor *embed_out_norm_b_ = nullptr, *embed_out_norm_ls_ = nullptr;

    std::vector<StackWeights> stacks_;
    ggml_tensor *out_ds_b_ = nullptr;
    ggml_tensor *out_proj_w_ = nullptr, *out_proj_b_ = nullptr;

    ggml_tensor *dec_emb_w_ = nullptr, *dec_conv_w_ = nullptr;
    ggml_tensor *dec_proj_w_ = nullptr, *dec_proj_b_ = nullptr;
    ggml_tensor *joi_out_w_ = nullptr, *joi_out_b_ = nullptr;

    void run_decoder(const int32_t* ctx_ids, float* dec_out, int n_threads) const;
    int32_t run_joiner(const float* enc_frame, const float* dec_out, int n_threads) const;
    void run_encoder_chunk(const float* fbank_chunk, int T_in, StreamingState& st,
                           std::vector<float>& enc_out, int& T_out, int n_threads) const;
};

} // namespace kiln::zipformer
