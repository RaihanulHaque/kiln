// What a decision call returns once it has one score per option: the same for a decision model
// (decision.h) and for an embedding model (embedding_decision.h), so both report value and
// confidence alike.
#pragma once
#include "kiln/kiln.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace kiln {

// Softmax of scores / temperature into probs (and p, kept in double for the answer).
inline void decision_softmax(const std::vector<float>& scores, double temperature, std::vector<double>& p, float* probs) {
    const size_t n = scores.size();
    const float smax = *std::max_element(scores.begin(), scores.end());
    p.assign(n, 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) { p[i] = std::exp((double)(scores[i] - smax) / temperature); sum += p[i]; }
    for (size_t i = 0; i < n; ++i) { p[i] /= sum; probs[i] = (float)p[i]; }
}

// n_probs, best, value and confidence from the probabilities (noul: [0] = no, [1] = yes).
inline void fill_decision_answer(kiln_question_type type, const std::vector<double>& p, kiln_decision_answer& out) {
    const size_t n = p.size();
    const size_t best = std::max_element(p.begin(), p.end()) - p.begin();
    out.n_probs = (int32_t)n;
    out.best = (int32_t)best;
    if (type == KILN_QUESTION_NOUL) {
        out.value = (float)p[1];
        out.confidence = (float)std::fabs(2.0 * p[1] - 1.0);
    } else if (type == KILN_QUESTION_CHOICE) {
        out.value = (float)p[best];
        const double uniform = 1.0 / n;
        out.confidence = n < 2 ? 1.0f : (float)std::max(0.0, (p[best] - uniform) / (1.0 - uniform));
    } else {
        // expected level, and how tightly the distribution sits around its mode
        double expected = 0.0, dist = 0.0, dist_uniform = 0.0;
        for (size_t i = 0; i < n; ++i) {
            expected     += i * p[i];
            dist         += p[i] * std::fabs((double)i - (double)best);
            dist_uniform += std::fabs((double)i - (n - 1) / 2.0) / n;
        }
        out.value = (float)expected;
        out.confidence = (float)std::max(0.0, 1.0 - dist / dist_uniform);
    }
}

} // namespace kiln
