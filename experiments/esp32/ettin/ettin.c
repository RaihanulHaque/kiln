/* ettin.c: see ettin.h. Follows transformers' ModernBertModel (modeling_modernbert.py, 5.27):
 *
 *   x = LayerNorm(table[id])                                   norms: weight only, no bias
 *   per layer:  h = attn_norm(x)  (layer 0: h = x)
 *               q, k, v = split(Wqkv h); rotate q, k (RoPE, rotate-half); softmax(q.k / 8) v per head,
 *               a local layer seeing only tokens with |i - j| <= window
 *               x += Wo(attention)
 *               a, g = split(Wi mlp_norm(x));  x += Wo(gelu(a) * g)          gelu: the erf form
 *   out = normalise(mean over tokens of final_norm(x))
 *
 * Memory: the attention needs every token's q, k, v at once (3 x hidden floats per token); the MLP
 * works one token at a time, so its wide buffers hold a single row.
 */
#include "ettin.h"

#include <math.h>
#include <string.h>

/* ---- reading the block ---- */

typedef struct { const uint8_t* p; const uint8_t* end; int bad; } reader;

static const void* take(reader* r, size_t n) {
    if (r->bad || (size_t)(r->end - r->p) < n) { r->bad = 1; return NULL; }
    const void* q = r->p;
    r->p += (n + 3) & ~(size_t)3;   /* every array starts on a 4-byte boundary */
    if (r->p > r->end) r->p = r->end;
    return q;
}

static uint32_t u32(reader* r) { const void* p = take(r, 4); uint32_t v = 0; if (p) memcpy(&v, p, 4); return v; }
static float f32(reader* r) { const void* p = take(r, 4); float v = 0; if (p) memcpy(&v, p, 4); return v; }

static void linear(reader* r, ettin_linear* l) {
    l->out = (int32_t)u32(r);
    l->in = (int32_t)u32(r);
    l->act_scale = f32(r);
    if (l->out <= 0 || l->in <= 0 || l->out > 65536 || l->in > 65536) { r->bad = 1; return; }
    l->w = (const int8_t*)take(r, (size_t)l->out * l->in);
    l->w_scale = (const float*)take(r, 4 * (size_t)l->out);
}

int ettin_load(ettin_model* m, const void* blob, size_t size) {
    reader r = {(const uint8_t*)blob, (const uint8_t*)blob + size, 0};
    memset(m, 0, sizeof *m);
    const void* magic = take(&r, 4);
    if (!magic || memcmp(magic, "ETN1", 4) != 0 || u32(&r) != 1) return -1;
    m->vocab = (int32_t)u32(&r);
    m->hidden = (int32_t)u32(&r);
    m->n_layers = (int32_t)u32(&r);
    m->n_heads = (int32_t)u32(&r);
    m->inter = (int32_t)u32(&r);
    m->window = (int32_t)u32(&r);
    int32_t global_every = (int32_t)u32(&r);
    m->rope_theta = f32(&r);
    m->norm_eps = f32(&r);
    if (r.bad) return -2;
    if (m->vocab <= 0 || m->hidden <= 0 || m->n_heads <= 0 || m->hidden % m->n_heads ||
        (m->hidden / m->n_heads) % 2 || m->n_layers <= 0 || m->n_layers > ETTIN_MAX_LAYERS ||
        m->inter <= 0 || global_every <= 0)
        return -3;
    m->tok = (const int8_t*)take(&r, (size_t)m->vocab * m->hidden);
    m->tok_scale = (const float*)take(&r, 4 * (size_t)m->vocab);
    m->emb_norm = (const float*)take(&r, 4 * (size_t)m->hidden);
    for (int i = 0; i < m->n_layers; ++i) {
        ettin_layer* L = &m->layers[i];
        L->global = (i % global_every) == 0;
        L->attn_norm = u32(&r) ? (const float*)take(&r, 4 * (size_t)m->hidden) : NULL;
        linear(&r, &L->wqkv);
        linear(&r, &L->wo);
        L->mlp_norm = (const float*)take(&r, 4 * (size_t)m->hidden);
        linear(&r, &L->wi);
        linear(&r, &L->wo_mlp);
        if (r.bad) return -2;
        if (L->wqkv.in != m->hidden || L->wqkv.out != 3 * m->hidden || L->wo.in != m->hidden ||
            L->wo.out != m->hidden || L->wi.in != m->hidden || L->wi.out != 2 * m->inter ||
            L->wo_mlp.in != m->inter || L->wo_mlp.out != m->hidden)
            return -3;
    }
    m->final_norm = (const float*)take(&r, 4 * (size_t)m->hidden);
    return r.bad ? -2 : 0;
}

/* ---- scratch layout ---- */

typedef struct {
    float *x, *h, *qkv, *wide, *mid, *score, *cos, *sin;
    int8_t* q8;
} buffers;

static size_t layout(const ettin_model* m, int T, void* base, buffers* b) {
    const int H = m->hidden, I = m->inter, D = H / m->n_heads;
    const int widest = I > H ? I : H;
    size_t off = 0;
    float** fl[] = {&b->x, &b->h, &b->qkv, &b->wide, &b->mid, &b->score, &b->cos, &b->sin};
    const size_t nf[] = {(size_t)T * H, (size_t)T * H, (size_t)T * 3 * H, (size_t)(2 * I > H ? 2 * I : H), (size_t)widest, (size_t)T,
                         (size_t)T * D / 2, (size_t)T * D / 2};
    for (int i = 0; i < 8; ++i) {
        if (base) *fl[i] = (float*)((char*)base + off);
        off += nf[i] * sizeof(float);
    }
    if (base) b->q8 = (int8_t*)((char*)base + off);
    off += ((size_t)widest + 15) & ~(size_t)15;
    return off;
}

size_t ettin_scratch_bytes(const ettin_model* m, int max_tokens) {
    buffers b;
    return layout(m, max_tokens, NULL, &b);
}

/* ---- the pieces ---- */

static void layer_norm(const float* x, const float* w, int n, float eps, float* y) {
    float mean = 0, var = 0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= (float)n;
    for (int i = 0; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    var /= (float)n;
    const float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * inv * w[i];
}

/* y[out] = W x. In 8-bit mode x is rounded to steps of act_scale (half to even, as torch.round)
 * and the sums are exact 32-bit integers; with act_scale 0, or in float mode, x stays float. */
static void linear_row(const ettin_linear* l, const float* x, float* y, int8_t* q8, int mode) {
    const int in = l->in;
    if (mode == ETTIN_INT8 && l->act_scale > 0) {
        const float s = l->act_scale;
        for (int i = 0; i < in; ++i) {
            float v = nearbyintf(x[i] / s);
            q8[i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
        }
        for (int o = 0; o < l->out; ++o) {
            const int8_t* w = l->w + (size_t)o * in;
            int32_t acc = 0;
            for (int i = 0; i < in; ++i) acc += (int32_t)q8[i] * (int32_t)w[i];
            y[o] = (float)acc * s * l->w_scale[o];
        }
        return;
    }
    for (int o = 0; o < l->out; ++o) {
        const int8_t* w = l->w + (size_t)o * in;
        float acc = 0;
        for (int i = 0; i < in; ++i) acc += x[i] * (float)w[i];
        y[o] = acc * l->w_scale[o];
    }
}

static float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

int ettin_embed(const ettin_model* m, const int32_t* ids, int T, int mode, void* scratch, float* out) {
    if (T <= 0 || !scratch) return -1;
    const int H = m->hidden, NH = m->n_heads, D = H / NH, D2 = D / 2, I = m->inter;
    buffers b;
    layout(m, T, scratch, &b);

    /* token rows, then the embedding norm */
    for (int t = 0; t < T; ++t) {
        if (ids[t] < 0 || ids[t] >= m->vocab) return -2;
        const int8_t* row = m->tok + (size_t)ids[t] * H;
        const float s = m->tok_scale[ids[t]];
        for (int i = 0; i < H; ++i) b.h[i] = (float)row[i] * s;
        layer_norm(b.h, m->emb_norm, H, m->norm_eps, b.x + (size_t)t * H);
    }

    /* rotation angles: computed in float as transformers does (inv_freq = 1 / theta^(2d/D)) */
    for (int d = 0; d < D2; ++d) {
        const float inv = 1.0f / powf(m->rope_theta, (float)(2 * d) / (float)D);
        for (int t = 0; t < T; ++t) {
            const float a = (float)t * inv;
            b.cos[t * D2 + d] = cosf(a);
            b.sin[t * D2 + d] = sinf(a);
        }
    }
    const float scale = 1.0f / sqrtf((float)D);

    for (int li = 0; li < m->n_layers; ++li) {
        const ettin_layer* L = &m->layers[li];
        /* q, k, v for every token */
        for (int t = 0; t < T; ++t) {
            const float* xt = b.x + (size_t)t * H;
            const float* in = xt;
            if (L->attn_norm) { layer_norm(xt, L->attn_norm, H, m->norm_eps, b.h + (size_t)t * H); in = b.h + (size_t)t * H; }
            float* qkv = b.qkv + (size_t)t * 3 * H;
            linear_row(&L->wqkv, in, qkv, b.q8, mode);
            for (int part = 0; part < 2; ++part)          /* q and k: rotate halves */
                for (int hd = 0; hd < NH; ++hd) {
                    float* v = qkv + part * H + hd * D;
                    for (int d = 0; d < D2; ++d) {
                        const float c = b.cos[t * D2 + d], s = b.sin[t * D2 + d];
                        const float a = v[d], z = v[d + D2];
                        v[d] = a * c - z * s;
                        v[d + D2] = z * c + a * s;
                    }
                }
        }
        /* attention, head by head, row by row; the result goes to h (free again) */
        for (int t = 0; t < T; ++t) {
            int lo = 0, hi = T - 1;
            if (!L->global) {
                lo = t - m->window < 0 ? 0 : t - m->window;
                hi = t + m->window > T - 1 ? T - 1 : t + m->window;
            }
            for (int hd = 0; hd < NH; ++hd) {
                const float* q = b.qkv + (size_t)t * 3 * H + hd * D;
                float mx = -INFINITY;
                for (int j = lo; j <= hi; ++j) {
                    const float* k = b.qkv + (size_t)j * 3 * H + H + hd * D;
                    float dot = 0;
                    for (int d = 0; d < D; ++d) dot += q[d] * k[d];
                    dot *= scale;
                    b.score[j] = dot;
                    if (dot > mx) mx = dot;
                }
                float sum = 0;
                for (int j = lo; j <= hi; ++j) { b.score[j] = expf(b.score[j] - mx); sum += b.score[j]; }
                float* o = b.h + (size_t)t * H + hd * D;
                for (int d = 0; d < D; ++d) o[d] = 0;
                for (int j = lo; j <= hi; ++j) {
                    const float p = b.score[j] / sum;
                    const float* v = b.qkv + (size_t)j * 3 * H + 2 * H + hd * D;
                    for (int d = 0; d < D; ++d) o[d] += p * v[d];
                }
            }
        }
        /* output projection, then the MLP, one token at a time */
        for (int t = 0; t < T; ++t) {
            float* xt = b.x + (size_t)t * H;
            linear_row(&L->wo, b.h + (size_t)t * H, b.mid, b.q8, mode);
            for (int i = 0; i < H; ++i) xt[i] += b.mid[i];
            layer_norm(xt, L->mlp_norm, H, m->norm_eps, b.mid);
            linear_row(&L->wi, b.mid, b.wide, b.q8, mode);
            for (int i = 0; i < I; ++i) b.mid[i] = gelu(b.wide[i]) * b.wide[I + i];
            linear_row(&L->wo_mlp, b.mid, b.wide, b.q8, mode);
            for (int i = 0; i < H; ++i) xt[i] += b.wide[i];
        }
    }

    /* final norm, mean over tokens, length 1 */
    for (int i = 0; i < H; ++i) out[i] = 0;
    for (int t = 0; t < T; ++t) {
        layer_norm(b.x + (size_t)t * H, m->final_norm, H, m->norm_eps, b.mid);
        for (int i = 0; i < H; ++i) out[i] += b.mid[i];
    }
    float n2 = 0;
    for (int i = 0; i < H; ++i) { out[i] /= (float)T; n2 += out[i] * out[i]; }
    const float inv = 1.0f / fmaxf(sqrtf(n2), 1e-12f);
    for (int i = 0; i < H; ++i) out[i] *= inv;
    return 0;
}
