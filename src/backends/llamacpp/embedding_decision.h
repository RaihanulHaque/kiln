// kiln_decide on an embedding model: the bi-encoder way of MediaPipe's Decision Maker.
//
// Each option's description becomes a vector once per question (kept in a small per-context
// cache); each call turns only the state into a vector and compares it with the options:
//
//   "My card was charged twice"  ->  state vector s
//   "Refunds, invoices or charges on the card"  ->  o1      score_1 = s . o1
//   "Crashes, login errors or broken features"  ->  o2      score_2 = s . o2
//   probabilities = softmax(score / T)
//
// For a text state two corrections are applied, both from MediaPipe's description:
//  - whitening: the mean of the option vectors is taken out of each option (and the result
//    normalised), so what all options share (they are all "about a bank") does not count;
//  - prior: the score an empty state gets is subtracted, so an option that every text is close
//    to does not win by default.
// The choice of prompt, the corrections and the temperatures were measured with EmbeddingGemma 2
// on four text sets and one image set (experiments/decide/RESULTS.md, docs/DECISIONS.md).
#pragma once
#include "decision_answer.h"
#include "embedding.h"

#include <chrono>
#include <cmath>
#include <list>
#include <string>
#include <vector>

namespace kiln {

// Option vectors of the last few questions, per context: a question usually comes back with
// the next state, and embedding its options again would cost more than the call itself.
class EmbeddingDecisionCache {
public:
    struct Entry {
        std::string        key;      // mode and option texts
        size_t             n = 0;    // options
        std::vector<float> opt;      // n x dim, what the state is compared with
        std::vector<float> prior;    // n, subtracted from the scores (0 for media)
    };
    const Entry* find(const std::string& key) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it)
            if (it->key == key) { entries_.splice(entries_.begin(), entries_, it); return &entries_.front(); }
        return nullptr;
    }
    const Entry& add(Entry e) {
        entries_.push_front(std::move(e));
        if (entries_.size() > kMax) entries_.pop_back();
        return entries_.front();
    }
    void clear() { entries_.clear(); }

private:
    static constexpr size_t kMax = 8;
    std::list<Entry> entries_;   // most recently used first
};

class EmbeddingDecider {
public:
    // Softmax temperatures. Text: MediaPipe's automatic value for EmbeddingGemma; temperatures
    // fitted on labelled examples of four text sets ranged from 0.035 to 0.14. Media: an image
    // and a text are less alike than two texts, so their scores sit closer together; fitted on
    // Oxford-IIIT Pet examples (0.0065 to 0.009 with the three option prompts).
    static constexpr double kTemperatureText  = 0.045;
    static constexpr double kTemperatureMedia = 0.007;

    static kiln_status decide(const EmbeddingHead& head, llama_context* ctx, const MediaProjector& proj,
                              EmbeddingDecisionCache& cache, const char* state, const kiln_media* media, int32_t n_media,
                              const kiln_decision_question& q, float* probs, int32_t probs_cap, kiln_decision_answer& out) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool with_media = n_media > 0;
        if (!with_media && (!state || !*state))
            return kiln::set_error(KILN_ERR_INVALID_ARG, "an embedding model needs a state to compare with the options");

        std::vector<std::string> texts;
        if (kiln_status s = option_texts(q, texts); s != KILN_OK) return s;
        const size_t n = texts.size();
        if (probs_cap < (int32_t)n) return kiln::set_error(KILN_ERR_INVALID_ARG, "probs is too small: need " + std::to_string(n));

        const int32_t dim = head.n_embd();
        // each text with its length in front, so no text can fake the boundary between two others
        std::string key = with_media ? "m" : "t";
        for (const auto& t : texts) { key += std::to_string(t.size()); key += ':'; key += t; }
        const EmbeddingDecisionCache::Entry* entry = cache.find(key);
        if (!entry) {
            EmbeddingDecisionCache::Entry e;
            if (kiln_status s = embed_options(head, ctx, proj, texts, with_media, e); s != KILN_OK) return s;
            e.key = std::move(key);
            entry = &cache.add(std::move(e));
        }

        // the state: same prompt as the options for text; media get none (kiln_embed_media adds none)
        std::vector<float> v(dim);
        kiln_embed_stats st{};
        const std::string text = with_media ? (state ? state : "") : head.classify_prefix() + state;
        if (kiln_status s = head.vector_of(ctx, proj, text, media, n_media, v.data(), st); s != KILN_OK) return s;

        std::vector<float> scores(n);
        for (size_t i = 0; i < n; ++i) {
            const float* o = entry->opt.data() + i * dim;
            double d = 0.0;
            for (int32_t k = 0; k < dim; ++k) d += (double)v[k] * o[k];
            scores[i] = (float)(d - entry->prior[i]);
        }
        std::vector<double> p;
        decision_softmax(scores, with_media ? kTemperatureMedia : kTemperatureText, p, probs);
        fill_decision_answer(q.type, p, out);
        out.prompt_tokens = st.tokens;
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return KILN_OK;
    }

private:
    static constexpr size_t kMaxOptions = 255;

    // What each option is matched by, in the order of the probabilities. Same rules as the
    // decision model's (decision.h), except that noul needs both meanings written out: an
    // embedding model cannot read "yes" off a question.
    static kiln_status option_texts(const kiln_decision_question& q, std::vector<std::string>& texts) {
        switch (q.type) {
            case KILN_QUESTION_NOUL: {
                texts.assign(2, "");
                for (int32_t i = 0; i < q.n_options; ++i) {
                    const std::string k = q.options[i].key ? q.options[i].key : "";
                    const char* d = q.options[i].description;
                    if (k == "false" || k == "no")       { if (d) texts[0] = d; }
                    else if (k == "true" || k == "yes")  { if (d) texts[1] = d; }
                    else return kiln::set_error(KILN_ERR_INVALID_ARG, "noul option keys must be true/false or yes/no");
                }
                if (texts[0].empty() || texts[1].empty())
                    return kiln::set_error(KILN_ERR_INVALID_ARG, "an embedding model needs a description for both yes and no "
                                                                 "(options with keys \"yes\" and \"no\")");
                break;
            }
            case KILN_QUESTION_CHOICE:
                if (q.n_options < 1) return kiln::set_error(KILN_ERR_INVALID_ARG, "a choice question needs at least one option");
                for (int32_t i = 0; i < q.n_options; ++i) {
                    if (!q.options[i].key) return kiln::set_error(KILN_ERR_INVALID_ARG, "choice option key is null");
                    const char* d = q.options[i].description && *q.options[i].description ? q.options[i].description : q.options[i].key;
                    texts.emplace_back(d);
                }
                break;
            case KILN_QUESTION_SCORE:
                if (q.n_options < 2 || q.n_options > 10) return kiln::set_error(KILN_ERR_INVALID_ARG, "a score question needs 2 to 10 levels");
                for (int32_t i = 0; i < q.n_options; ++i) {
                    const char* d = q.options[i].description ? q.options[i].description : q.options[i].key;
                    if (!d) return kiln::set_error(KILN_ERR_INVALID_ARG, "score level has no description");
                    texts.emplace_back(d);
                }
                break;
            default:
                return kiln::set_error(KILN_ERR_INVALID_ARG, "unknown question type");
        }
        if (texts.size() > kMaxOptions) return kiln::set_error(KILN_ERR_INVALID_ARG, "too many options (max 255)");
        for (const auto& t : texts)
            if (t.empty()) return kiln::set_error(KILN_ERR_INVALID_ARG, "an option has an empty description");
        return KILN_OK;
    }

    static void normalise(float* x, int32_t dim) {
        double s = 0.0;
        for (int32_t k = 0; k < dim; ++k) s += (double)x[k] * x[k];
        s = std::sqrt(s);
        if (s > 1e-12) for (int32_t k = 0; k < dim; ++k) x[k] = (float)(x[k] / s);
    }

    // Text state: options with the classification prompt, whitened, with the empty state's
    // scores as the prior. Media state: options with the document prompt, as they are. On
    // EmbeddingGemma 2 those were the best of the settings tried for each (RESULTS.md).
    static kiln_status embed_options(const EmbeddingHead& head, llama_context* ctx, const MediaProjector& proj,
                                     const std::vector<std::string>& texts, bool with_media, EmbeddingDecisionCache::Entry& e) {
        const int32_t dim = head.n_embd();
        const size_t n = texts.size();
        e.n = n;
        e.opt.assign(n * dim, 0.0f);
        e.prior.assign(n, 0.0f);
        const std::string& prefix = with_media ? head.doc_prefix() : head.classify_prefix();
        kiln_embed_stats st{};
        for (size_t i = 0; i < n; ++i)
            if (kiln_status s = head.vector_of(ctx, proj, prefix + texts[i], nullptr, 0, e.opt.data() + i * dim, st); s != KILN_OK) return s;
        if (with_media || n < 2) return KILN_OK;

        std::vector<double> mean(dim, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (int32_t k = 0; k < dim; ++k) mean[k] += e.opt[i * dim + k];
        for (int32_t k = 0; k < dim; ++k) mean[k] /= (double)n;
        for (size_t i = 0; i < n; ++i) {
            float* o = e.opt.data() + i * dim;
            for (int32_t k = 0; k < dim; ++k) o[k] = (float)(o[k] - mean[k]);
            normalise(o, dim);
        }

        // the empty state: just the prompt. An unknown model has no prompt; then the empty
        // string would not tokenize to anything useful, so no prior is used.
        if (head.classify_prefix().empty()) return KILN_OK;
        std::vector<float> null(dim);
        if (kiln_status s = head.vector_of(ctx, proj, head.classify_prefix(), nullptr, 0, null.data(), st); s != KILN_OK) return s;
        for (size_t i = 0; i < n; ++i) {
            const float* o = e.opt.data() + i * dim;
            double d = 0.0;
            for (int32_t k = 0; k < dim; ++k) d += (double)null[k] * o[k];
            e.prior[i] = (float)d;
        }
        return KILN_OK;
    }
};

} // namespace kiln
