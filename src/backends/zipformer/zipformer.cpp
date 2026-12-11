#include "zipformer.h"

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>

namespace kiln::zipformer {

namespace {

constexpr float kPi = 3.14159265358979323846f;

// ============================================================================
// 1. Kaldi-compatible 80-bin log-mel filterbank (16 kHz mono, 25ms / 10ms)
// ============================================================================

inline float mel_scale(float hz) { return 1127.0f * std::log(1.0f + hz / 700.0f); }

void fft_radix2(std::vector<float>& re, std::vector<float>& im) {
    const int n = (int)re.size();
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * kPi / (float)len;
        float wlen_r = std::cos(ang), wlen_i = std::sin(ang);
        for (int i = 0; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < len / 2; ++j) {
                float u_r = re[i + j], u_i = im[i + j];
                float v_r = re[i + j + len / 2] * wr - im[i + j + len / 2] * wi;
                float v_i = re[i + j + len / 2] * wi + im[i + j + len / 2] * wr;
                re[i + j] = u_r + v_r;
                im[i + j] = u_i + v_i;
                re[i + j + len / 2] = u_r - v_r;
                im[i + j + len / 2] = u_i - v_i;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

// False when should_stop() ended it early (asked once per second of audio).
bool compute_kaldi_fbank(const float* pcm, size_t n_samples, std::vector<float>& out, int& n_frames,
                         const std::function<bool()>& should_stop) {
    constexpr int sr = 16000;
    constexpr int frame_len = 400;   // 25 ms
    constexpr int frame_shift = 160; // 10 ms
    constexpr int n_fft = 512;
    constexpr int n_bins = n_fft / 2 + 1;
    constexpr int n_mels = 80;
    constexpr float preemph = 0.97f;
    constexpr float low_freq = 20.0f;
    constexpr float high_freq = 7600.0f; // nyquist - 400 Hz (sherpa-onnx default)

    // snip_edges = false: number of frames = (n_samples + frame_shift/2) / frame_shift
    n_frames = (int)((n_samples + frame_shift / 2) / frame_shift);
    if (n_frames <= 0) {
        out.clear();
        n_frames = 0;
        return true;
    }

    // Povey window: pow(0.5 - 0.5*cos(2*pi*i/(N-1)), 0.85)
    std::vector<float> win(frame_len);
    for (int i = 0; i < frame_len; ++i) {
        float hann = 0.5f - 0.5f * std::cos(2.0f * kPi * (float)i / (float)(frame_len - 1));
        win[i] = std::pow(hann, 0.85f);
    }

    // Kaldi mel filterbank weights
    float mel_low = mel_scale(low_freq);
    float mel_high = mel_scale(high_freq);
    float mel_delta = (mel_high - mel_low) / (float)(n_mels + 1);
    float fft_bin_width = (float)sr / (float)n_fft;

    std::vector<float> mel_fb(n_mels * n_bins, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        float left = mel_low + (float)m * mel_delta;
        float center = mel_low + (float)(m + 1) * mel_delta;
        float right = mel_low + (float)(m + 2) * mel_delta;
        for (int b = 0; b < n_bins; ++b) {
            float mel = mel_scale(fft_bin_width * (float)b);
            float up = (mel - left) / (center - left);
            float down = (right - mel) / (right - center);
            float w = std::max(0.0f, std::min(up, down));
            mel_fb[m * n_bins + b] = w;
        }
    }

    out.resize((size_t)n_frames * n_mels);
    std::vector<float> frame(frame_len);
    std::vector<float> re(n_fft), im(n_fft), power(n_bins);

    auto reflect_idx = [&](int64_t idx) -> size_t {
        if (n_samples <= 1) return 0;
        while (idx < 0 || idx >= (int64_t)n_samples) {
            if (idx < 0) idx = -idx - 1;
            if (idx >= (int64_t)n_samples) idx = 2 * (int64_t)n_samples - idx - 1;
        }
        return (size_t)idx;
    };

    for (int f = 0; f < n_frames; ++f) {
        if (f % 100 == 0 && should_stop && should_stop()) return false;
        int64_t start = (int64_t)f * frame_shift + frame_shift / 2 - frame_len / 2;
        float mean = 0.0f;
        for (int i = 0; i < frame_len; ++i) {
            // sherpa-onnx scales float PCM [-1, 1] by 32768 (or keeps [-1, 1]; Kaldi log-mel
            // shifts by a constant log(32768^2), so match sherpa-onnx's float [-1, 1] input).
            float s = pcm[reflect_idx(start + i)];
            frame[i] = s;
            mean += s;
        }
        mean /= (float)frame_len;
        for (int i = 0; i < frame_len; ++i) frame[i] -= mean;
        for (int i = frame_len - 1; i > 0; --i) frame[i] -= preemph * frame[i - 1];
        frame[0] -= preemph * frame[0];

        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        for (int i = 0; i < frame_len; ++i) re[i] = frame[i] * win[i];
        fft_radix2(re, im);

        for (int b = 0; b < n_bins; ++b) {
            power[b] = re[b] * re[b] + im[b] * im[b];
        }
        float* dst = out.data() + (size_t)f * n_mels;
        for (int m = 0; m < n_mels; ++m) {
            const float* fb = mel_fb.data() + m * n_bins;
            float e = 0.0f;
            for (int b = 0; b < n_bins; ++b) e += fb[b] * power[b];
            dst[m] = std::log(std::max(e, 1.1920929e-7f));
        }
    }
    return true;
}

// ============================================================================
// 2. Activations, BiasNorm, and ggml-accelerated Linear (F32 / F16 / Q8_0 / Q4_0)
// ============================================================================

inline float swoosh_r(float x) {
    float z = x - 1.0f;
    float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
    return sp - 0.08f * x - 0.3132617f;
}

inline float swoosh_l(float x) {
    float z = x - 4.0f;
    float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
    return sp - 0.08f * x - 0.035f;
}

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void bias_norm_inplace(float* x, int T, int D, const float* bias, float log_scale) {
    const float scale_exp = std::exp(log_scale);
    for (int t = 0; t < T; ++t) {
        float* row = x + (size_t)t * D;
        double sum_sq = 0.0;
        for (int d = 0; d < D; ++d) {
            double diff = (double)row[d] - (double)bias[d];
            sum_sq += diff * diff;
        }
        float inv_rms = (float)(1.0 / std::sqrt(sum_sq / (double)D + 1e-12)) * scale_exp;
        for (int d = 0; d < D; ++d) row[d] *= inv_rms;
    }
}

// Compute Y[T, out_dim] = X[T, in_dim] @ W^T + bias using ggml_mul_mat (native SIMD for Q4_0/Q8_0/F16/F32).
// W may have more than two dimensions (a convolution kernel): it is read as [out_dim, in_dim].
void matmul_ggml(const ggml_tensor* W, int64_t in_dim, int64_t out_dim, const ggml_tensor* bias,
                 const float* X, int T, std::vector<float>& Y, int n_threads) {
    Y.resize((size_t)T * out_dim);

    // Reusable thread-local scratch buffer (avoids per-matmul heap allocations)
    const size_t data_bytes = ((size_t)T * (in_dim + out_dim) * sizeof(float)) + 512 * 1024;
    thread_local std::vector<uint8_t> mem;
    if (mem.size() < data_bytes) mem.resize(data_bytes);
    ggml_init_params p{data_bytes, mem.data(), false};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in_dim, T);
    std::memcpy(tx->data, X, (size_t)T * in_dim * sizeof(float));

    ggml_tensor* tw = const_cast<ggml_tensor*>(W);
    if (W->ne[0] != in_dim || W->ne[1] != out_dim) tw = ggml_reshape_2d(ctx, tw, in_dim, out_dim);
    ggml_tensor* ty = ggml_mul_mat(ctx, tw, tx);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);
    const int use_threads = ((int64_t)T * in_dim * out_dim >= 500000) ? std::max(1, n_threads) : 1;
    ggml_graph_compute_with_ctx(ctx, gf, use_threads);

    std::memcpy(Y.data(), ty->data, (size_t)T * out_dim * sizeof(float));
    ggml_free(ctx);

    if (bias) {
        const float* b = (const float*)bias->data;
        for (int t = 0; t < T; ++t) {
            float* row = Y.data() + (size_t)t * out_dim;
            for (int64_t o = 0; o < out_dim; ++o) row[o] += b[o];
        }
    }
}

void linear_ggml(const ggml_tensor* W, const ggml_tensor* bias,
                 const float* X, int T, std::vector<float>& Y, int n_threads) {
    matmul_ggml(W, W->ne[0], W->ne[1], bias, X, T, Y, n_threads);
}

// 2D convolution (one group): input [C_in, H, W], weight [C_out, C_in, kH, kW], output [C_out, H_out, W_out].
// Each output position's input patch becomes one row of C_in * kH * kW floats, so the whole
// convolution is one matrix multiply, which ggml runs with SIMD and threads.
void conv2d_ggml(const float* in, int C_in, int H, int W,
                 const ggml_tensor* weight, const ggml_tensor* bias,
                 int C_out, int kH, int kW, int strideH, int strideW, int padH, int padW,
                 std::vector<float>& out, int& H_out, int& W_out, int n_threads) {
    H_out = (H + 2 * padH - kH) / strideH + 1;
    W_out = (W + 2 * padW - kW) / strideW + 1;
    const int P = H_out * W_out;
    const int K = C_in * kH * kW;

    std::vector<float> patches((size_t)P * K, 0.0f);      // positions outside the input stay 0
    for (int ci = 0; ci < C_in; ++ci) {
        const float* plane = in + (size_t)ci * H * W;
        for (int kh = 0; kh < kH; ++kh) {
            for (int kw = 0; kw < kW; ++kw) {
                float* dst = patches.data() + ((size_t)ci * kH + kh) * kW + kw;
                for (int oh = 0; oh < H_out; ++oh) {
                    const int ih = oh * strideH - padH + kh;
                    if (ih < 0 || ih >= H) continue;
                    for (int ow = 0; ow < W_out; ++ow) {
                        const int iw = ow * strideW - padW + kw;
                        if (iw < 0 || iw >= W) continue;
                        dst[((size_t)oh * W_out + ow) * K] = plane[(size_t)ih * W + iw];
                    }
                }
            }
        }
    }

    std::vector<float> y;                                 // [P, C_out]
    matmul_ggml(weight, K, C_out, bias, patches.data(), P, y, n_threads);
    out.resize((size_t)C_out * P);
    for (int p = 0; p < P; ++p)
        for (int co = 0; co < C_out; ++co) out[(size_t)co * P + p] = y[(size_t)p * C_out + co];
}

// Depthwise 2D convolution, stride 1: input [C, H, W], weight [C, 1, kH, kW], output [C, H_out, W_out].
// The innermost loop runs along an output row, so the compiler can vectorise it.
void conv2d_depthwise(const float* in, int C, int H, int W, const float* weight, const float* bias,
                      int kH, int kW, int padH, int padW,
                      std::vector<float>& out, int& H_out, int& W_out) {
    H_out = H + 2 * padH - kH + 1;
    W_out = W + 2 * padW - kW + 1;
    out.resize((size_t)C * H_out * W_out);
    for (int c = 0; c < C; ++c) {
        const float* plane = in + (size_t)c * H * W;
        const float* w = weight + (size_t)c * kH * kW;
        for (int oh = 0; oh < H_out; ++oh) {
            float* o = out.data() + ((size_t)c * H_out + oh) * W_out;
            std::fill(o, o + W_out, bias[c]);
            for (int kh = 0; kh < kH; ++kh) {
                const int ih = oh - padH + kh;
                if (ih < 0 || ih >= H) continue;
                const float* row = plane + (size_t)ih * W;
                for (int kw = 0; kw < kW; ++kw) {
                    const int shift = kw - padW;          // input column = output column + shift
                    const int lo = std::max(0, -shift), hi = std::min(W_out, W - shift);
                    const float wv = w[kh * kW + kw];
                    for (int ow = lo; ow < hi; ++ow) o[ow] += row[ow + shift] * wv;
                }
            }
        }
    }
}

void softmax_row(float* x, int n) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) mx = std::max(mx, x[i]);
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        s += x[i];
    }
    float inv = 1.0f / std::max(s, 1e-12f);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

void convert_num_channels(const std::vector<float>& in, int T, int D_in, int D_out, std::vector<float>& out) {
    out.assign((size_t)T * D_out, 0.0f);
    const int copy_d = std::min(D_in, D_out);
    for (int t = 0; t < T; ++t) {
        std::memcpy(out.data() + (size_t)t * D_out, in.data() + (size_t)t * D_in, (size_t)copy_d * sizeof(float));
    }
}

void downsample_frames(const std::vector<float>& in, int T, int D, int ds, const float* bias,
                       std::vector<float>& out, int& T_out) {
    std::vector<float> w(bias, bias + ds);
    softmax_row(w.data(), ds);
    T_out = (T + ds - 1) / ds;
    out.assign((size_t)T_out * D, 0.0f);
    for (int to = 0; to < T_out; ++to) {
        float* dst = out.data() + (size_t)to * D;
        for (int j = 0; j < ds; ++j) {
            int ti = std::min(to * ds + j, T - 1);
            const float* src = in.data() + (size_t)ti * D;
            float wj = w[j];
            for (int d = 0; d < D; ++d) dst[d] += wj * src[d];
        }
    }
}

void upsample_frames(const std::vector<float>& in, int T_in, int D, int ds, int T_out, std::vector<float>& out) {
    out.resize((size_t)T_out * D);
    for (int to = 0; to < T_out; ++to) {
        int ti = std::min(to / ds, T_in - 1);
        std::memcpy(out.data() + (size_t)to * D, in.data() + (size_t)ti * D, (size_t)D * sizeof(float));
    }
}

void bypass_combine(const std::vector<float>& src_orig, std::vector<float>& src, int T, int D, const float* scale) {
    for (int t = 0; t < T; ++t) {
        const float* o = src_orig.data() + (size_t)t * D;
        float* s = src.data() + (size_t)t * D;
        for (int d = 0; d < D; ++d) {
            s[d] = o[d] + scale[d] * (s[d] - o[d]);
        }
    }
}

// ============================================================================
// 3. Zipformer2 Layer Sub-modules
// ============================================================================

void run_ffn(const ggml_tensor* in_w, const ggml_tensor* in_b,
             const ggml_tensor* out_w, const ggml_tensor* out_b,
             const std::vector<float>& x, int T, std::vector<float>& delta, int n_threads) {
    std::vector<float> hid;
    linear_ggml(in_w, in_b, x.data(), T, hid, n_threads);
    for (float& v : hid) v = swoosh_l(v);
    linear_ggml(out_w, out_b, hid.data(), T, delta, n_threads);
}

void run_conv_module(const ggml_tensor* in_w, const ggml_tensor* in_b,
                     const ggml_tensor* causal_w, const ggml_tensor* causal_b,
                     const ggml_tensor* chunk_w, const ggml_tensor* chunk_b,
                     const ggml_tensor* edge_l, const ggml_tensor* edge_r,
                     const ggml_tensor* out_w, const ggml_tensor* out_b,
                     const std::vector<float>& x, int T, int D, int K,
                     std::vector<float>& cache, std::vector<float>& delta, int n_threads) {
    const int k_pad = K / 2;
    const int k_causal = k_pad + 1;

    // 1. in_proj -> (T, 2*D) -> GLU -> transpose to (D, T)
    std::vector<float> proj;
    linear_ggml(in_w, in_b, x.data(), T, proj, n_threads);
    std::vector<float> glu_dt((size_t)D * T);
    for (int t = 0; t < T; ++t) {
        const float* r = proj.data() + (size_t)t * 2 * D;
        for (int d = 0; d < D; ++d) {
            glu_dt[(size_t)d * T + t] = r[d] * sigmoid_f(r[D + d]);
        }
    }

    // 2. Concat [cache(D, k_pad), glu_dt(D, T)] -> (D, k_pad + T); update cache
    const int T_cat = k_pad + T;
    std::vector<float> cat((size_t)D * T_cat);
    for (int d = 0; d < D; ++d) {
        std::memcpy(cat.data() + (size_t)d * T_cat, cache.data() + (size_t)d * k_pad, (size_t)k_pad * sizeof(float));
        std::memcpy(cat.data() + (size_t)d * T_cat + k_pad, glu_dt.data() + (size_t)d * T, (size_t)T * sizeof(float));
        std::memcpy(cache.data() + (size_t)d * k_pad, cat.data() + (size_t)d * T_cat + (T_cat - k_pad), (size_t)k_pad * sizeof(float));
    }

    // 3. Causal depthwise conv1d + Chunkwise depthwise conv1d * (1 + edge_l + edge_r) -> SwooshR
    const float* cw = (const float*)causal_w->data;
    const float* cb = (const float*)causal_b->data;
    const float* chw = (const float*)chunk_w->data;
    const float* chb = (const float*)chunk_b->data;
    const float* el = (const float*)edge_l->data;
    const float* er = (const float*)edge_r->data;

    std::vector<float> y_td((size_t)T * D);
    for (int d = 0; d < D; ++d) {
        const float* cat_d = cat.data() + (size_t)d * T_cat;
        const float* glu_d = glu_dt.data() + (size_t)d * T;
        const float* cw_d = cw + (size_t)d * k_causal;
        const float* chw_d = chw + (size_t)d * K;
        const float* el_d = el + (size_t)d * K;
        const float* er_d = er + (size_t)d * K;
        for (int t = 0; t < T; ++t) {
            float yc = cb[d];
            for (int j = 0; j < k_causal; ++j) yc += cat_d[t + j] * cw_d[j];

            float ych = chb[d];
            for (int j = 0; j < K; ++j) {
                int ti = t + j - k_pad;
                if (ti >= 0 && ti < T) ych += glu_d[ti] * chw_d[j];
            }
            float sl = (t < K) ? el_d[t] : 0.0f;
            int ri = K - (T - t);
            float sr = (ri >= 0 && ri < K) ? er_d[ri] : 0.0f;
            float val = yc + ych * (1.0f + sl + sr);
            y_td[(size_t)t * D + d] = swoosh_r(val);
        }
    }

    // 4. out_proj
    linear_ggml(out_w, out_b, y_td.data(), T, delta, n_threads);
}

// Compute shared attention weights [H, T, L + T] and update cached_key [L, H*qd]
void run_self_attn_weights(const LayerWeights& lw, const ggml_tensor* pos_emb_table,
                           const std::vector<float>& x, int T, int H, int qd, int pd, int L,
                           int64_t valid_left, std::vector<float>& cached_key,
                           std::vector<float>& attn_w, int n_threads) {
    // in_proj -> (T, 2*H*qd + H*pd)
    std::vector<float> qkp;
    linear_ggml(lw.attn_w_in_w, lw.attn_w_in_b, x.data(), T, qkp, n_threads);
    const int q_tot = H * qd;
    const int p_tot = H * pd;
    const int proj_dim = 2 * q_tot + p_tot;

    // Extract Q[T, H*qd], K_new[T, H*qd], P_q[T, H*pd]
    std::vector<float> Q((size_t)T * q_tot);
    std::vector<float> K_all((size_t)(L + T) * q_tot);
    std::vector<float> Pq((size_t)T * p_tot);

    std::memcpy(K_all.data(), cached_key.data(), (size_t)L * q_tot * sizeof(float));
    for (int t = 0; t < T; ++t) {
        const float* r = qkp.data() + (size_t)t * proj_dim;
        std::memcpy(Q.data() + (size_t)t * q_tot, r, (size_t)q_tot * sizeof(float));
        std::memcpy(K_all.data() + (size_t)(L + t) * q_tot, r + q_tot, (size_t)q_tot * sizeof(float));
        std::memcpy(Pq.data() + (size_t)t * p_tot, r + 2 * q_tot, (size_t)p_tot * sizeof(float));
    }
    // Update cached_key with last L frames of K_all
    std::memcpy(cached_key.data(), K_all.data() + (size_t)T * q_tot, (size_t)L * q_tot * sizeof(float));

    // Positional encoding slice: pos_emb_table is [2*M+1, pos_dim], center M = (rows-1)/2
    // Relative positions for query t in [0..T-1] and key k in [0..L+T-1]:
    // rel = (L + t) - k, ranges from -(T-1) to +(L+T-1), total 2*T + L - 1 entries.
    // In icefall's table, index = M - rel (descending rel from +(L+T-1) down to -(T-1)):
    // slice [M - (L + T) + 1 .. M + T) has length 2*T + L - 1.
    const int pos_dim = (int)pos_emb_table->ne[0];
    const int pos_rows = (int)pos_emb_table->ne[1];
    const int M = (pos_rows - 1) / 2;
    const int pos_len = 2 * T + L - 1;
    const int pos_start = M - (L + T) + 1;
    const float* pos_slice = (const float*)pos_emb_table->data + (size_t)pos_start * pos_dim;

    std::vector<float> P_k; // [pos_len, H*pd]
    linear_ggml(lw.attn_w_pos_w, nullptr, pos_slice, pos_len, P_k, n_threads);

    const int S = L + T;
    const float inv_sqrt_qd = 1.0f / std::sqrt((float)qd);
    attn_w.resize((size_t)H * T * S);

    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < T; ++t) {
            float* out_row = attn_w.data() + ((size_t)h * T + t) * S;
            const float* qh = Q.data() + (size_t)t * q_tot + h * qd;
            const float* pqh = Pq.data() + (size_t)t * p_tot + h * pd;
            for (int k = 0; k < S; ++k) {
                // Mask invalid left-context slots (indices < L - valid_left)
                if (k < L - (int)valid_left) {
                    out_row[k] = -1e9f;
                    continue;
                }
                const float* kh = K_all.data() + (size_t)k * q_tot + h * qd;
                float dot = 0.0f;
                for (int d = 0; d < qd; ++d) dot += qh[d] * kh[d];
                dot *= inv_sqrt_qd;

                // Relative pos index in pos_slice:
                // pos_slice[0] corresponds to rel = +(L + T - 1), pos_slice[idx] corresponds to rel = (L + T - 1) - idx
                // We want rel = (L + t) - k => idx = (L + T - 1) - (L + t - k) = T - 1 - t + k
                const int pidx = T - 1 - t + k;
                const float* pkh = P_k.data() + (size_t)pidx * p_tot + h * pd;
                float pdot = 0.0f;
                for (int d = 0; d < pd; ++d) pdot += pqh[d] * pkh[d];

                out_row[k] = dot + pdot;
            }
            softmax_row(out_row, S);
        }
    }
}

void run_self_attn_val(const ggml_tensor* in_w, const ggml_tensor* in_b,
                       const ggml_tensor* out_w, const ggml_tensor* out_b,
                       const std::vector<float>& x, const std::vector<float>& attn_w,
                       int T, int H, int vd, int L,
                       std::vector<float>& cached_val, std::vector<float>& delta, int n_threads) {
    const int v_tot = H * vd;
    const int S = L + T;
    std::vector<float> v_new;
    linear_ggml(in_w, in_b, x.data(), T, v_new, n_threads);

    std::vector<float> V_all((size_t)S * v_tot);
    std::memcpy(V_all.data(), cached_val.data(), (size_t)L * v_tot * sizeof(float));
    std::memcpy(V_all.data() + (size_t)L * v_tot, v_new.data(), (size_t)T * v_tot * sizeof(float));
    std::memcpy(cached_val.data(), V_all.data() + (size_t)T * v_tot, (size_t)L * v_tot * sizeof(float));

    std::vector<float> ctx((size_t)T * v_tot, 0.0f);
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < T; ++t) {
            const float* aw = attn_w.data() + ((size_t)h * T + t) * S;
            float* dst = ctx.data() + (size_t)t * v_tot + h * vd;
            for (int k = 0; k < S; ++k) {
                float w = aw[k];
                const float* vk = V_all.data() + (size_t)k * v_tot + h * vd;
                for (int d = 0; d < vd; ++d) dst[d] += w * vk[d];
            }
        }
    }
    linear_ggml(out_w, out_b, ctx.data(), T, delta, n_threads);
}

void run_nonlin_attn(const LayerWeights& lw, const std::vector<float>& x,
                     const std::vector<float>& attn_w, int T, int L,
                     std::vector<float>& cached_na, std::vector<float>& delta, int n_threads) {
    std::vector<float> proj;
    linear_ggml(lw.nonlin_in_w, lw.nonlin_in_b, x.data(), T, proj, n_threads);
    const int hid = (int)lw.nonlin_in_b->ne[0] / 3; // 3*D/4
    const int S = L + T;

    std::vector<float> V_all((size_t)S * hid);
    std::memcpy(V_all.data(), cached_na.data(), (size_t)L * hid * sizeof(float));
    for (int t = 0; t < T; ++t) {
        const float* r = proj.data() + (size_t)t * 3 * hid;
        float* v_dst = V_all.data() + (size_t)(L + t) * hid;
        for (int d = 0; d < hid; ++d) {
            v_dst[d] = std::tanh(r[d]) * r[hid + d];
        }
    }
    std::memcpy(cached_na.data(), V_all.data() + (size_t)T * hid, (size_t)L * hid * sizeof(float));

    // Uses head 0 of attn_w: [T, S]
    std::vector<float> ctx((size_t)T * hid, 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* aw = attn_w.data() + (size_t)t * S;
        const float* y_gate = proj.data() + (size_t)t * 3 * hid + 2 * hid;
        float* dst = ctx.data() + (size_t)t * hid;
        for (int k = 0; k < S; ++k) {
            float w = aw[k];
            const float* vk = V_all.data() + (size_t)k * hid;
            for (int d = 0; d < hid; ++d) dst[d] += w * vk[d];
        }
        for (int d = 0; d < hid; ++d) dst[d] *= y_gate[d];
    }
    linear_ggml(lw.nonlin_out_w, lw.nonlin_out_b, ctx.data(), T, delta, n_threads);
}

void add_inplace(std::vector<float>& dst, const std::vector<float>& src) {
    for (size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
}

// Helper to read uint32/int32 array from GGUF KV
bool read_i32_arr(gguf_context* g, const char* key, std::vector<int32_t>& out) {
    int64_t idx = gguf_find_key(g, key);
    if (idx < 0) return false;
    size_t n = gguf_get_arr_n(g, idx);
    const void* data = gguf_get_arr_data(g, idx);
    gguf_type t = gguf_get_arr_type(g, idx);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (t == GGUF_TYPE_INT32) out[i] = ((const int32_t*)data)[i];
        else if (t == GGUF_TYPE_UINT32) out[i] = (int32_t)((const uint32_t*)data)[i];
        else if (t == GGUF_TYPE_INT64) out[i] = (int32_t)((const int64_t*)data)[i];
        else return false;
    }
    return true;
}

bool read_u32(gguf_context* g, const char* key, int32_t& out) {
    int64_t idx = gguf_find_key(g, key);
    if (idx < 0) return false;
    out = (int32_t)gguf_get_val_u32(g, idx);
    return true;
}

} // namespace

// ============================================================================
// 4. Model lifecycle & GGUF loading
// ============================================================================

Model::~Model() {
    if (ctx_) ggml_free(ctx_);
    if (gguf_) gguf_free(gguf_);
}

bool Model::is_zipformer2_gguf(const char* path) {
    gguf_init_params p{true, nullptr};
    gguf_context* g = gguf_init_from_file(path, p);
    if (!g) return false;
    int64_t idx = gguf_find_key(g, "general.architecture");
    bool ok = (idx >= 0 && std::strcmp(gguf_get_val_str(g, idx), "zipformer2") == 0);
    gguf_free(g);
    return ok;
}

bool Model::load(const std::string& path, std::string& err) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "cannot open file"; return false; }
    std::fseek(fp, 0, SEEK_END);
    file_bytes_ = (uint64_t)std::ftell(fp);
    std::fclose(fp);

    gguf_init_params p{false, &ctx_};
    gguf_ = gguf_init_from_file(path.c_str(), p);
    if (!gguf_ || !ctx_) {
        err = "gguf_init_from_file failed";
        return false;
    }

    int64_t arch_k = gguf_find_key(gguf_, "general.architecture");
    if (arch_k < 0 || std::strcmp(gguf_get_val_str(gguf_, arch_k), "zipformer2") != 0) {
        err = "not a zipformer2 GGUF";
        return false;
    }

    int64_t ft_k = gguf_find_key(gguf_, "general.file_type");
    if (ft_k >= 0) {
        uint32_t ft = gguf_get_val_u32(gguf_, ft_k);
        if (ft == 0) quant_name_ = "F32";
        else if (ft == 1) quant_name_ = "F16";
        else if (ft == 2) quant_name_ = "Q4_0";
        else if (ft == 7) quant_name_ = "Q8_0";
        else quant_name_ = "GGUF";
    }

    if (!read_u32(gguf_, "zipformer2.decode_chunk_len", hp_.decode_chunk_len) ||
        !read_u32(gguf_, "zipformer2.chunk_input_frames", hp_.chunk_input_frames) ||
        !read_u32(gguf_, "zipformer2.n_stacks", hp_.n_stacks) ||
        !read_i32_arr(gguf_, "zipformer2.num_layers", hp_.num_layers) ||
        !read_i32_arr(gguf_, "zipformer2.encoder_dims", hp_.encoder_dims) ||
        !read_i32_arr(gguf_, "zipformer2.ds_factors", hp_.ds_factors) ||
        !read_i32_arr(gguf_, "zipformer2.cnn_kernels", hp_.cnn_kernels) ||
        !read_i32_arr(gguf_, "zipformer2.left_ctx", hp_.left_ctx) ||
        !read_i32_arr(gguf_, "zipformer2.q_head_dims", hp_.q_head_dims) ||
        !read_i32_arr(gguf_, "zipformer2.v_head_dims", hp_.v_head_dims) ||
        !read_i32_arr(gguf_, "zipformer2.pos_head_dims", hp_.pos_head_dims) ||
        !read_u32(gguf_, "zipformer2.pos_emb_dim", hp_.pos_emb_dim) ||
        !read_i32_arr(gguf_, "zipformer2.num_heads", hp_.num_heads) ||
        !read_u32(gguf_, "zipformer2.out_ds", hp_.out_ds) ||
        !read_u32(gguf_, "zipformer2.joiner_dim", hp_.joiner_dim) ||
        !read_u32(gguf_, "zipformer2.vocab_size", hp_.vocab_size) ||
        !read_u32(gguf_, "zipformer2.dec_dim", hp_.dec_dim) ||
        !read_u32(gguf_, "zipformer2.context_size", hp_.context_size) ||
        !read_u32(gguf_, "zipformer2.dec_conv_groups", hp_.dec_conv_groups)) {
        err = "missing zipformer2 metadata keys";
        return false;
    }

    int64_t tok_k = gguf_find_key(gguf_, "zipformer2.tokens");
    if (tok_k < 0) { err = "missing zipformer2.tokens"; return false; }
    size_t n_tok = gguf_get_arr_n(gguf_, tok_k);
    tokens_.resize(n_tok);
    for (size_t i = 0; i < n_tok; ++i) tokens_[i] = gguf_get_arr_str(gguf_, tok_k, i);

    // Count total params from GGUF tensor list
    n_params_ = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gguf_);
    for (int64_t i = 0; i < n_tensors; ++i) {
        if (ggml_tensor* t = ggml_get_tensor(ctx_, gguf_get_tensor_name(gguf_, i))) {
            n_params_ += ggml_nelements(t);
        }
    }

    auto req = [&](const std::string& name) -> ggml_tensor* {
        ggml_tensor* t = ggml_get_tensor(ctx_, name.c_str());
        if (!t) err = "missing tensor: " + name;
        return t;
    };

    pos_emb_ = req("pos_emb");
    embed_conv0_w_ = req("embed.conv.0.w");       embed_conv0_b_ = req("embed.conv.0.b");
    embed_conv4_w_ = req("embed.conv.4.w");       embed_conv4_b_ = req("embed.conv.4.b");
    embed_conv7_w_ = req("embed.conv.7.w");       embed_conv7_b_ = req("embed.conv.7.b");
    embed_cn_dw_w_ = req("embed.convnext.depthwise_conv.w"); embed_cn_dw_b_ = req("embed.convnext.depthwise_conv.b");
    embed_cn_pw1_w_ = req("embed.convnext.pointwise_conv1.w"); embed_cn_pw1_b_ = req("embed.convnext.pointwise_conv1.b");
    embed_cn_pw2_w_ = req("embed.convnext.pointwise_conv2.w"); embed_cn_pw2_b_ = req("embed.convnext.pointwise_conv2.b");
    embed_out_w_ = req("embed.out.w");            embed_out_b_ = req("embed.out.b");
    embed_out_norm_b_ = req("embed.out_norm.b");  embed_out_norm_ls_ = req("embed.out_norm.log_scale");

    stacks_.resize(hp_.n_stacks);
    for (int s = 0; s < hp_.n_stacks; ++s) {
        if (s > 0) {
            stacks_[s].downsample_b = req("s" + std::to_string(s) + ".downsample.b");
            stacks_[s].out_combiner_scale = req("s" + std::to_string(s) + ".out_combiner.scale");
        }
        stacks_[s].layers.resize(hp_.num_layers[s]);
        for (int l = 0; l < hp_.num_layers[s]; ++l) {
            std::string p = "s" + std::to_string(s) + ".l" + std::to_string(l) + ".";
            auto& lw = stacks_[s].layers[l];
            lw.attn_w_in_w = req(p + "attn_w.in.w");       lw.attn_w_in_b = req(p + "attn_w.in.b");
            lw.attn_w_pos_w = req(p + "attn_w.pos.w");
            lw.ff1_in_w = req(p + "ff1.in.w");             lw.ff1_in_b = req(p + "ff1.in.b");
            lw.ff1_out_w = req(p + "ff1.out.w");           lw.ff1_out_b = req(p + "ff1.out.b");
            lw.nonlin_in_w = req(p + "nonlin.in.w");       lw.nonlin_in_b = req(p + "nonlin.in.b");
            lw.nonlin_out_w = req(p + "nonlin.out.w");     lw.nonlin_out_b = req(p + "nonlin.out.b");
            lw.attn1_in_w = req(p + "attn1.in.w");         lw.attn1_in_b = req(p + "attn1.in.b");
            lw.attn1_out_w = req(p + "attn1.out.w");       lw.attn1_out_b = req(p + "attn1.out.b");
            lw.conv1_in_w = req(p + "conv1.in.w");         lw.conv1_in_b = req(p + "conv1.in.b");
            lw.conv1_causal_w = req(p + "conv1.causal.w"); lw.conv1_causal_b = req(p + "conv1.causal.b");
            lw.conv1_chunk_w = req(p + "conv1.chunk.w");   lw.conv1_chunk_b = req(p + "conv1.chunk.b");
            lw.conv1_edge_l = req(p + "conv1.edge_l");     lw.conv1_edge_r = req(p + "conv1.edge_r");
            lw.conv1_out_w = req(p + "conv1.out.w");       lw.conv1_out_b = req(p + "conv1.out.b");
            lw.ff2_in_w = req(p + "ff2.in.w");             lw.ff2_in_b = req(p + "ff2.in.b");
            lw.ff2_out_w = req(p + "ff2.out.w");           lw.ff2_out_b = req(p + "ff2.out.b");
            lw.bypass_mid_scale = req(p + "bypass_mid.scale");
            lw.attn2_in_w = req(p + "attn2.in.w");         lw.attn2_in_b = req(p + "attn2.in.b");
            lw.attn2_out_w = req(p + "attn2.out.w");       lw.attn2_out_b = req(p + "attn2.out.b");
            lw.conv2_in_w = req(p + "conv2.in.w");         lw.conv2_in_b = req(p + "conv2.in.b");
            lw.conv2_causal_w = req(p + "conv2.causal.w"); lw.conv2_causal_b = req(p + "conv2.causal.b");
            lw.conv2_chunk_w = req(p + "conv2.chunk.w");   lw.conv2_chunk_b = req(p + "conv2.chunk.b");
            lw.conv2_edge_l = req(p + "conv2.edge_l");     lw.conv2_edge_r = req(p + "conv2.edge_r");
            lw.conv2_out_w = req(p + "conv2.out.w");       lw.conv2_out_b = req(p + "conv2.out.b");
            lw.ff3_in_w = req(p + "ff3.in.w");             lw.ff3_in_b = req(p + "ff3.in.b");
            lw.ff3_out_w = req(p + "ff3.out.w");           lw.ff3_out_b = req(p + "ff3.out.b");
            lw.norm_b = req(p + "norm.b");                 lw.norm_log_scale = req(p + "norm.log_scale");
            lw.bypass_scale = req(p + "bypass.scale");
        }
    }

    out_ds_b_ = req("out.downsample.b");
    out_proj_w_ = req("out.proj.w");   out_proj_b_ = req("out.proj.b");
    dec_emb_w_ = req("dec.emb.w");     dec_conv_w_ = req("dec.conv.w");
    dec_proj_w_ = req("dec.proj.w");   dec_proj_b_ = req("dec.proj.b");
    joi_out_w_ = req("joi.out.w");     joi_out_b_ = req("joi.out.b");

    return err.empty();
}

StreamingState Model::make_state() const {
    StreamingState st;
    st.embed_states.assign(128 * 3 * 19, 0.0f);
    st.processed_lens = 0;
    for (int s = 0; s < hp_.n_stacks; ++s) {
        int L = hp_.left_ctx[s];
        int D = hp_.encoder_dims[s];
        int H = hp_.num_heads[s];
        int qd = hp_.q_head_dims[s];
        int vd = hp_.v_head_dims[s];
        int k_pad = hp_.cnn_kernels[s] / 2;
        int na_hid = (3 * D) / 4;
        for (int l = 0; l < hp_.num_layers[s]; ++l) {
            LayerCache lc;
            lc.key.assign((size_t)L * H * qd, 0.0f);
            lc.nonlin_attn.assign((size_t)L * na_hid, 0.0f);
            lc.val1.assign((size_t)L * H * vd, 0.0f);
            lc.val2.assign((size_t)L * H * vd, 0.0f);
            lc.conv1.assign((size_t)D * k_pad, 0.0f);
            lc.conv2.assign((size_t)D * k_pad, 0.0f);
            st.layers.push_back(std::move(lc));
        }
    }
    st.dec_ctx.assign(hp_.context_size, 0);
    st.dec_out.assign(hp_.joiner_dim, 0.0f);
    return st;
}

// ============================================================================
// 5. Encoder chunk forward pass, Decoder, Joiner, and Streaming Transcribe
// ============================================================================

void Model::run_encoder_chunk(const float* fbank_chunk, int T_in, StreamingState& st,
                              std::vector<float>& enc_out, int& T_out, int n_threads) const {
    // 1. Conv2dSubsampling: input [1, T_in, 80]
    std::vector<float> c0, c4, c7;
    int h0, w0, h4, w4, h7, w7;
    conv2d_ggml(fbank_chunk, 1, T_in, 80, embed_conv0_w_, embed_conv0_b_,
               8, 3, 3, 1, 1, 0, 1, c0, h0, w0, n_threads);
    for (float& v : c0) v = swoosh_r(v);

    conv2d_ggml(c0.data(), 8, h0, w0, embed_conv4_w_, embed_conv4_b_,
               32, 3, 3, 2, 2, 0, 0, c4, h4, w4, n_threads);
    for (float& v : c4) v = swoosh_r(v);

    conv2d_ggml(c4.data(), 32, h4, w4, embed_conv7_w_, embed_conv7_b_,
               128, 3, 3, 1, 2, 0, 0, c7, h7, w7, n_threads);
    for (float& v : c7) v = swoosh_r(v);

    // Concat embed_states [128, 3, 19] + c7 [128, h7, 19] -> [128, 3+h7, 19]
    const int T_sub = h7 - 3; // 16 when T_in = 45
    const int H_cat = 3 + h7;
    std::vector<float> cat((size_t)128 * H_cat * w7);
    for (int c = 0; c < 128; ++c) {
        std::memcpy(cat.data() + (size_t)c * H_cat * w7, st.embed_states.data() + (size_t)c * 3 * w7, (size_t)3 * w7 * sizeof(float));
        std::memcpy(cat.data() + ((size_t)c * H_cat + 3) * w7, c7.data() + (size_t)c * h7 * w7, (size_t)h7 * w7 * sizeof(float));
        // new_embed_states = cat[:, T_sub : T_sub+3, :]
        std::memcpy(st.embed_states.data() + (size_t)c * 3 * w7, cat.data() + ((size_t)c * H_cat + T_sub) * w7, (size_t)3 * w7 * sizeof(float));
    }

    // ConvNeXt block
    std::vector<float> cn_dw, cn_pw1, cn_pw2;
    int hd, wd, hp1, wp1, hp2, wp2;
    conv2d_depthwise(cat.data(), 128, H_cat, w7, (const float*)embed_cn_dw_w_->data, (const float*)embed_cn_dw_b_->data,
               7, 7, 0, 3, cn_dw, hd, wd);
    conv2d_ggml(cn_dw.data(), 128, hd, wd, embed_cn_pw1_w_, embed_cn_pw1_b_,
               384, 1, 1, 1, 1, 0, 0, cn_pw1, hp1, wp1, n_threads);
    for (float& v : cn_pw1) v = swoosh_l(v);
    conv2d_ggml(cn_pw1.data(), 384, hp1, wp1, embed_cn_pw2_w_, embed_cn_pw2_b_,
               128, 1, 1, 1, 1, 0, 0, cn_pw2, hp2, wp2, n_threads);

    // Residual add c7[:, 0:T_sub, :] + cn_pw2 and transpose [128, T_sub, 19] -> [T_sub, 128*19]
    std::vector<float> flat((size_t)T_sub * 128 * w7);
    for (int c = 0; c < 128; ++c) {
        for (int t = 0; t < T_sub; ++t) {
            const float* r_c7 = c7.data() + ((size_t)c * h7 + t) * w7;
            const float* r_cn = cn_pw2.data() + ((size_t)c * hp2 + t) * w7;
            float* dst = flat.data() + (size_t)t * (128 * w7) + (size_t)c * w7;
            for (int f = 0; f < w7; ++f) dst[f] = r_c7[f] + r_cn[f];
        }
    }

    // embed.out + BiasNorm -> x [T_sub, encoder_dims[0]]
    std::vector<float> x;
    linear_ggml(embed_out_w_, embed_out_b_, flat.data(), T_sub, x, n_threads);
    bias_norm_inplace(x.data(), T_sub, hp_.encoder_dims[0],
                      (const float*)embed_out_norm_b_->data, *(const float*)embed_out_norm_ls_->data);

    // 2. Run all 6 Zipformer2 stacks, keeping each stack's output for get_full_dim_output
    std::vector<std::vector<float>> stack_outs(hp_.n_stacks);
    int global_layer = 0;

    for (int s = 0; s < hp_.n_stacks; ++s) {
        const int D = hp_.encoder_dims[s];
        const int ds = hp_.ds_factors[s];
        const int H = hp_.num_heads[s];
        const int qd = hp_.q_head_dims[s];
        const int vd = hp_.v_head_dims[s];
        const int pd = hp_.pos_head_dims[s];
        const int L = hp_.left_ctx[s];
        const int K = hp_.cnn_kernels[s];

        if (s > 0) {
            std::vector<float> x_conv;
            convert_num_channels(x, T_sub, hp_.encoder_dims[s - 1], D, x_conv);
            x = std::move(x_conv);
        }

        std::vector<float> x_stack_orig = x;
        std::vector<float> cur;
        int T_cur = T_sub;
        if (ds > 1) {
            downsample_frames(x, T_sub, D, ds, (const float*)stacks_[s].downsample_b->data, cur, T_cur);
        } else {
            cur = x;
        }

        const int64_t valid_left = std::min<int64_t>(L, st.processed_lens / ds);

        for (int l = 0; l < hp_.num_layers[s]; ++l) {
            const auto& lw = stacks_[s].layers[l];
            auto& lc = st.layers[global_layer++];

            std::vector<float> src_orig = cur;
            std::vector<float> attn_w, delta;

            // 1. Shared attention weights
            run_self_attn_weights(lw, pos_emb_, cur, T_cur, H, qd, pd, L, valid_left, lc.key, attn_w, n_threads);
            // 2. FF1
            run_ffn(lw.ff1_in_w, lw.ff1_in_b, lw.ff1_out_w, lw.ff1_out_b, cur, T_cur, delta, n_threads);
            add_inplace(cur, delta);
            // 3. Nonlin attention
            run_nonlin_attn(lw, cur, attn_w, T_cur, L, lc.nonlin_attn, delta, n_threads);
            add_inplace(cur, delta);
            // 4. Self-attention 1
            run_self_attn_val(lw.attn1_in_w, lw.attn1_in_b, lw.attn1_out_w, lw.attn1_out_b,
                              cur, attn_w, T_cur, H, vd, L, lc.val1, delta, n_threads);
            add_inplace(cur, delta);
            // 5. Conv module 1
            run_conv_module(lw.conv1_in_w, lw.conv1_in_b, lw.conv1_causal_w, lw.conv1_causal_b,
                            lw.conv1_chunk_w, lw.conv1_chunk_b, lw.conv1_edge_l, lw.conv1_edge_r,
                            lw.conv1_out_w, lw.conv1_out_b, cur, T_cur, D, K, lc.conv1, delta, n_threads);
            add_inplace(cur, delta);
            // 6. FF2
            run_ffn(lw.ff2_in_w, lw.ff2_in_b, lw.ff2_out_w, lw.ff2_out_b, cur, T_cur, delta, n_threads);
            add_inplace(cur, delta);
            // 7. bypass_mid
            bypass_combine(src_orig, cur, T_cur, D, (const float*)lw.bypass_mid_scale->data);
            // 8. Self-attention 2
            run_self_attn_val(lw.attn2_in_w, lw.attn2_in_b, lw.attn2_out_w, lw.attn2_out_b,
                              cur, attn_w, T_cur, H, vd, L, lc.val2, delta, n_threads);
            add_inplace(cur, delta);
            // 9. Conv module 2
            run_conv_module(lw.conv2_in_w, lw.conv2_in_b, lw.conv2_causal_w, lw.conv2_causal_b,
                            lw.conv2_chunk_w, lw.conv2_chunk_b, lw.conv2_edge_l, lw.conv2_edge_r,
                            lw.conv2_out_w, lw.conv2_out_b, cur, T_cur, D, K, lc.conv2, delta, n_threads);
            add_inplace(cur, delta);
            // 10. FF3
            run_ffn(lw.ff3_in_w, lw.ff3_in_b, lw.ff3_out_w, lw.ff3_out_b, cur, T_cur, delta, n_threads);
            add_inplace(cur, delta);
            // 11. BiasNorm
            bias_norm_inplace(cur.data(), T_cur, D, (const float*)lw.norm_b->data, *(const float*)lw.norm_log_scale->data);
            // 12. Final bypass
            bypass_combine(src_orig, cur, T_cur, D, (const float*)lw.bypass_scale->data);
        }

        if (ds > 1) {
            upsample_frames(cur, T_cur, D, ds, T_sub, x);
            bypass_combine(x_stack_orig, x, T_sub, D, (const float*)stacks_[s].out_combiner_scale->data);
        } else {
            x = std::move(cur);
        }
        stack_outs[s] = x;
    }

    st.processed_lens += T_sub;

    // 3. get_full_dim_output: assemble max_dim channels from the latest stack that reached each channel range
    int max_dim = 0;
    for (int d : hp_.encoder_dims) max_dim = std::max(max_dim, d);
    std::vector<float> full((size_t)T_sub * max_dim, 0.0f);
    // Start from last stack, then fill any higher channels from earlier wider stacks (matching icefall's get_full_dim_output)
    int filled = 0;
    for (int s = hp_.n_stacks - 1; s >= 0 && filled < max_dim; --s) {
        int ds_dim = hp_.encoder_dims[s];
        if (ds_dim > filled) {
            for (int t = 0; t < T_sub; ++t) {
                std::memcpy(full.data() + (size_t)t * max_dim + filled,
                            stack_outs[s].data() + (size_t)t * ds_dim + filled,
                            (size_t)(ds_dim - filled) * sizeof(float));
            }
            filled = ds_dim;
        }
    }

    // 4. downsample_output + encoder_proj
    std::vector<float> ds_out;
    downsample_frames(full, T_sub, max_dim, hp_.out_ds, (const float*)out_ds_b_->data, ds_out, T_out);
    linear_ggml(out_proj_w_, out_proj_b_, ds_out.data(), T_out, enc_out, n_threads);
}

void Model::run_decoder(const int32_t* ctx_ids, float* dec_out, int n_threads) const {
    const int D = hp_.dec_dim;
    const int C = hp_.context_size;
    const int G = hp_.dec_conv_groups;
    const int c_per_g = D / G; // e.g. 512 / 128 = 4

    // Embedding lookup for C tokens (handles F32, F16, Q8_0, Q4_0 via 1-hot or direct F32)
    std::vector<float> emb((size_t)C * D, 0.0f);
    if (dec_emb_w_->type == GGML_TYPE_F32) {
        for (int c = 0; c < C; ++c) {
            int id = std::clamp(ctx_ids[c], 0, hp_.vocab_size - 1);
            std::memcpy(emb.data() + (size_t)c * D, (const float*)dec_emb_w_->data + (size_t)id * D, (size_t)D * sizeof(float));
        }
    } else {
        // Use ggml_get_rows to dequantize C rows cleanly
        size_t mem_sz = (size_t)C * D * sizeof(float) + 512 * 1024;
        std::vector<uint8_t> mem(mem_sz);
        ggml_context* ctx = ggml_init({mem_sz, mem.data(), false});
        ggml_tensor* idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, C);
        for (int c = 0; c < C; ++c) ((int32_t*)idx->data)[c] = std::clamp(ctx_ids[c], 0, hp_.vocab_size - 1);
        ggml_tensor* rows = ggml_get_rows(ctx, const_cast<ggml_tensor*>(dec_emb_w_), idx);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, rows);
        ggml_graph_compute_with_ctx(ctx, gf, 1);
        std::memcpy(emb.data(), rows->data, (size_t)C * D * sizeof(float));
        ggml_free(ctx);
    }

    // Grouped Conv1d over context_size C: dec_conv_w is [D, c_per_g, C]
    const float* cw = (const float*)dec_conv_w_->data;
    std::vector<float> conv_out(D, 0.0f);
    for (int g = 0; g < G; ++g) {
        for (int oc = 0; oc < c_per_g; ++oc) {
            int o = g * c_per_g + oc;
            float acc = 0.0f;
            for (int ic = 0; ic < c_per_g; ++ic) {
                int i_ch = g * c_per_g + ic;
                const float* w_k = cw + ((size_t)o * c_per_g + ic) * C;
                for (int c = 0; c < C; ++c) acc += emb[(size_t)c * D + i_ch] * w_k[c];
            }
            conv_out[o] = std::max(0.0f, acc); // ReLU
        }
    }

    std::vector<float> proj;
    linear_ggml(dec_proj_w_, dec_proj_b_, conv_out.data(), 1, proj, n_threads);
    std::memcpy(dec_out, proj.data(), (size_t)hp_.joiner_dim * sizeof(float));
}

int32_t Model::run_joiner(const float* enc_frame, const float* dec_out, int n_threads) const {
    const int J = hp_.joiner_dim;
    std::vector<float> h(J);
    for (int i = 0; i < J; ++i) h[i] = std::tanh(enc_frame[i] + dec_out[i]);
    std::vector<float> logits;
    linear_ggml(joi_out_w_, joi_out_b_, h.data(), 1, logits, n_threads);
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < hp_.vocab_size; ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return best;
}

bool Model::transcribe(const float* pcm, size_t n_samples, int n_threads,
                       const std::function<bool(const char*)>& on_piece,
                       const std::function<bool()>& should_stop,
                       int* out_tokens) const {
    if (n_samples == 0) {
        if (out_tokens) *out_tokens = 0;
        return true;
    }

    // Prepend ~0.16s leading silence (prevents initial-chunk conv/subsampling clipping) and
    // append enough tail silence to flush the final chunk cleanly.
    constexpr size_t kLeadPad = 2560; // 160 ms at 16 kHz
    const size_t kTailPad = (size_t)std::max(10240, hp_.chunk_input_frames * 160);
    std::vector<float> padded(kLeadPad + n_samples + kTailPad, 0.0f);
    std::memcpy(padded.data() + kLeadPad, pcm, n_samples * sizeof(float));

    std::vector<float> fbank;
    int n_frames = 0;
    if (!compute_kaldi_fbank(padded.data(), padded.size(), fbank, n_frames, should_stop)) {
        if (out_tokens) *out_tokens = 0;
        return false;
    }
    if (n_frames < hp_.chunk_input_frames) {
        if (out_tokens) *out_tokens = 0;
        return true;
    }

    StreamingState st = make_state();
    run_decoder(st.dec_ctx.data(), st.dec_out.data(), n_threads);

    int emitted = 0;
    const int step = hp_.decode_chunk_len;       // 32
    const int T_in = hp_.chunk_input_frames;     // 45
    const int J = hp_.joiner_dim;

    for (int offset = 0; offset + T_in <= n_frames; offset += step) {
        // asked here too, not only in on_piece: silence produces no pieces
        if (should_stop && should_stop()) {
            if (out_tokens) *out_tokens = emitted;
            return false;
        }
        std::vector<float> enc_out;
        int T_out = 0;
        run_encoder_chunk(fbank.data() + (size_t)offset * 80, T_in, st, enc_out, T_out, n_threads);

        for (int t = 0; t < T_out; ++t) {
            const float* ef = enc_out.data() + (size_t)t * J;
            int32_t y = run_joiner(ef, st.dec_out.data(), n_threads);
            if (y != 0) { // non-blank
                // Shift decoder context
                for (int c = 0; c + 1 < hp_.context_size; ++c) st.dec_ctx[c] = st.dec_ctx[c + 1];
                st.dec_ctx[hp_.context_size - 1] = y;
                run_decoder(st.dec_ctx.data(), st.dec_out.data(), n_threads);

                if (y < (int32_t)tokens_.size()) {
                    std::string piece = tokens_[y];
                    // Replace SentencePiece U+2581 (\xe2\x96\x81) with space
                    size_t pos = 0;
                    while ((pos = piece.find("\xe2\x96\x81", pos)) != std::string::npos) {
                        piece.replace(pos, 3, " ");
                        pos += 1;
                    }
                    ++emitted;
                    if (on_piece && !on_piece(piece.c_str())) {
                        if (out_tokens) *out_tokens = emitted;
                        return false;
                    }
                }
            }
        }
    }
    if (out_tokens) *out_tokens = emitted;
    return true;
}

} // namespace kiln::zipformer
