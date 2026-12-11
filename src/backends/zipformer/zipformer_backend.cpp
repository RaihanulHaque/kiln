// Zipformer2 streaming speech backend: runs single-file zipformer2 GGUF models
// (encoder + stateless decoder + joiner + tokens) directly on ggml CPU with
// native Q4_0 / Q8_0 / F16 / F32 matrix kernels.
#include "zipformer.h"
#include "../../core/internal.h"
#include "../../probe/fast_cores.h"

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_DEVICE_IO
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_API static
#define ma_atomic_global_lock  kiln_zipformer_ma_atomic_global_lock
#define ma_android_sdk_version kiln_zipformer_ma_android_sdk_version
#include "miniaudio/miniaudio.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using clock_t_ = std::chrono::steady_clock;
double ms_since(clock_t_::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock_t_::now() - t0).count();
}

constexpr int kSampleRate = 16000;

bool read_file(const char* path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return false; }
    out.resize((size_t)n);
    const bool ok = fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

bool decode_audio(const uint8_t* buf, size_t len, std::vector<float>& pcm) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, kSampleRate);
    ma_decoder dec;
    if (ma_decoder_init_memory(buf, len, &cfg, &dec) != MA_SUCCESS) return false;
    ma_uint64 frames = 0;
    if (ma_decoder_get_length_in_pcm_frames(&dec, &frames) != MA_SUCCESS || frames == 0) {
        ma_decoder_uninit(&dec);
        return false;
    }
    pcm.resize((size_t)frames);
    ma_uint64 got = 0;
    ma_decoder_read_pcm_frames(&dec, pcm.data(), frames, &got);
    ma_decoder_uninit(&dec);
    pcm.resize((size_t)got);
    return got > 0;
}

class ZipformerModelAdapter;

class ZipformerContext final : public kiln::Context {
public:
    explicit ZipformerContext(ZipformerModelAdapter& m) : m_(m) {}
    kiln_status reset() override { return KILN_OK; }
    kiln_status generate(const kiln::RenderedPrompt&, const kiln_sampling_params&, kiln_token_cb, void*, kiln_gen_stats*) override {
        return kiln::set_error(KILN_ERR_NOT_SUPPORTED, "zipformer2 models only support kiln_transcribe");
    }
    kiln_status decide(const char*, const kiln_media*, int32_t, const kiln_decision_question&, float*, int32_t, kiln_decision_answer&) override {
        return kiln::set_error(KILN_ERR_NOT_SUPPORTED, "not a decision model");
    }
    kiln_status embed(const char*, const kiln_media*, int32_t, const kiln_embed_options&, float*, int32_t, kiln_embed_stats&) override {
        return kiln::set_error(KILN_ERR_NOT_SUPPORTED, "not an embedding model");
    }
    kiln_status speak(const char*, const kiln_speak_options&, kiln_audio_cb, void*, kiln_speak_stats&) override {
        return kiln::set_error(KILN_ERR_NOT_SUPPORTED, "not a text-to-speech model");
    }
    kiln_status transcribe(const kiln::RenderedPrompt&, const kiln_transcribe_options&, const kiln_media& audio,
                           kiln_token_cb cb, void* user, kiln_transcribe_stats& st) override;

private:
    ZipformerModelAdapter& m_;
};

class ZipformerModelAdapter final : public kiln::Model {
public:
    ZipformerModelAdapter(std::unique_ptr<kiln::zipformer::Model> impl, int threads)
        : impl_(std::move(impl)), threads_(threads) {}

    kiln_status info(kiln_model_info& out) const override {
        out = {};
        out.backend_used = KILN_BACKEND_CPU;
        strncpy(out.backend_name, "zipformer/cpu", sizeof out.backend_name - 1);
        strncpy(out.arch, "zipformer2", sizeof out.arch - 1);
        strncpy(out.quant, impl_->quant_name().c_str(), sizeof out.quant - 1);
        out.n_params = impl_->n_params();
        out.n_vocab = impl_->hparams().vocab_size;
        out.n_ctx_train = impl_->hparams().decode_chunk_len;
        out.model_bytes = impl_->file_bytes();
        out.n_gpu_layers_used = 0;
        out.is_speech_model = true;
        return KILN_OK;
    }

    int32_t tokenize(const char*, bool, int32_t*, int32_t) const override { return 0; }
    int32_t detokenize(const int32_t* toks, int32_t n, char* out, int32_t cap) const override {
        std::string s;
        const auto& vocab = impl_->tokens();
        for (int32_t i = 0; i < n; ++i) {
            if (toks[i] >= 0 && toks[i] < (int32_t)vocab.size()) s += vocab[toks[i]];
        }
        if ((int32_t)s.size() + 1 > cap) return -(int32_t)s.size() - 1;
        memcpy(out, s.c_str(), s.size() + 1);
        return (int32_t)s.size();
    }
    kiln_status render_chat(const kiln_chat_message*, int32_t, const kiln_chat_options&, kiln::RenderedPrompt&) const override {
        return kiln::set_error(KILN_ERR_NOT_SUPPORTED, "zipformer2 models only support kiln_transcribe");
    }
    kiln_status render_transcribe(const kiln_transcribe_options& o, kiln::RenderedPrompt& out) const override {
        out.prompt = o.prompt ? o.prompt : "";
        return KILN_OK;
    }
    kiln_status create_context(const kiln_context_params&, std::unique_ptr<kiln::Context>& out) override {
        out.reset(new ZipformerContext(*this));
        return KILN_OK;
    }
    kiln_status load_projector(const char*, const kiln_projector_params&, kiln_projector_info&) override {
        return kiln::set_error(KILN_ERR_NOT_SUPPORTED, "zipformer2 has its audio encoder built in");
    }

    const kiln::zipformer::Model& impl() const { return *impl_; }
    int threads() const { return threads_; }

private:
    std::unique_ptr<kiln::zipformer::Model> impl_;
    int threads_;
};

kiln_status ZipformerContext::transcribe(const kiln::RenderedPrompt&, const kiln_transcribe_options&,
                                         const kiln_media& audio, kiln_token_cb cb, void* user,
                                         kiln_transcribe_stats& st) {
    st = {};
    const auto t0 = clock_t_::now();

    std::vector<uint8_t> raw;
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    if (audio.data && audio.size > 0) {
        ptr = audio.data;
        len = audio.size;
    } else if (audio.path && *audio.path) {
        if (!read_file(audio.path, raw))
            return kiln::set_error(KILN_ERR_MODEL_LOAD, std::string("cannot read audio file: ") + audio.path);
        ptr = raw.data();
        len = raw.size();
    } else {
        return kiln::set_error(KILN_ERR_INVALID_ARG, "kiln_transcribe requires audio path or bytes");
    }

    std::vector<float> pcm;
    if (!decode_audio(ptr, len, pcm))
        return kiln::set_error(KILN_ERR_INVALID_ARG, "cannot decode audio (expected wav/mp3/flac)");

    const double audio_sec = (double)pcm.size() / (double)kSampleRate;
    bool started = false;
    bool stopped = false;
    int tokens = 0;

    bool ok = m_.impl().transcribe(pcm.data(), pcm.size(), m_.threads(), [&](const char* piece) -> bool {
        if (cancelled() || stopped) return false;
        if (!started) {
            while (*piece == ' ') ++piece;
            if (!*piece) return true;
            started = true;
        }
        if (cb && !cb(KILN_CHANNEL_ANSWER, piece, -1, user)) {
            stopped = true;
            return false;
        }
        return true;
    }, [&] { return cancelled(); }, &tokens);

    st.audio_seconds = audio_sec;
    st.audio_tokens = (int32_t)std::lround(audio_sec * 25.0);
    st.prompt_tokens = st.audio_tokens;
    st.generated_tokens = tokens;
    st.ms = ms_since(t0);
    st.encode_ms = st.ms;
    st.gen_ms = 0.0;
    st.stopped_by_user = stopped;
    if (stopped) { st.stopped_by_eos = false; return KILN_OK; }
    if (cancelled()) return KILN_ERR_CANCELLED;
    st.stopped_by_eos = ok;
    return KILN_OK;
}

class ZipformerBackend final : public kiln::Backend {
public:
    const char* name() const override { return "zipformer"; }
    void annotate_device(kiln_device_info&) const override {}

    bool supports(kiln_backend_kind kind, const kiln_device_info&) const override {
        return kind == KILN_BACKEND_AUTO || kind == KILN_BACKEND_CPU;
    }

    bool can_load(const char* path) const override {
        return kiln::zipformer::Model::is_zipformer2_gguf(path);
    }

    kiln_status load_model(const char* path, const kiln_model_params& p,
                           const kiln_device_info& d, std::unique_ptr<kiln::Model>& out) override {
        auto m = std::make_unique<kiln::zipformer::Model>();
        std::string err;
        if (!m->load(path, err))
            return kiln::set_error(KILN_ERR_MODEL_LOAD, std::string("zipformer load failed: ") + err);
        int threads = p.n_threads > 0 ? p.n_threads
                    : kiln::default_thread_count(d.cpu_cores, d.cpu_big_cores, false);
        if (threads > 8) threads = 8;
        kiln::log(KILN_LOG_INFO, "loaded %s via zipformer/cpu (%s), threads=%d",
                  path, m->quant_name().c_str(), threads);
        out.reset(new ZipformerModelAdapter(std::move(m), threads));
        return KILN_OK;
    }
};

} // namespace

namespace kiln {
Backend* make_zipformer_backend() { static ZipformerBackend b; return &b; }
}
