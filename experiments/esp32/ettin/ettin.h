/* ettin: a plain C99 forward pass of a ModernBERT encoder (the distilled Ettin-17M) with 8-bit
 * weights, for microcontrollers. No allocation, no threads, no files: the model is a block of
 * bytes written by export_ettin.py (mapped from flash on a chip), and the caller hands over one
 * scratch buffer sized by ettin_scratch_bytes(). Only math.h and string.h are used.
 *
 *   ettin_model m;
 *   if (ettin_load(&m, blob, blob_size) != 0) ...;
 *   void* scratch = malloc(ettin_scratch_bytes(&m, 64));
 *   float vec[256];
 *   ettin_embed(&m, ids, n_ids, ETTIN_INT8, scratch, vec);   // ids from the tokenizer, [CLS] ... [SEP]
 *
 * The vector is the mean over the tokens of the last layer, normalised to length 1. A decision is
 * the option whose vector (computed once, ahead of time) has the largest dot product with it.
 */
#ifndef ETTIN_H
#define ETTIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t out, in;
    float act_scale;          /* step of the 8-bit input; 0: the input stays float */
    const int8_t* w;          /* [out][in] */
    const float* w_scale;     /* [out] */
} ettin_linear;

typedef struct {
    const float* attn_norm;   /* NULL: none (layer 0) */
    ettin_linear wqkv, wo, wi, wo_mlp;
    const float* mlp_norm;
    int global;               /* 1: attends to every token; 0: only within +-window */
} ettin_layer;

#define ETTIN_MAX_LAYERS 32

typedef struct {
    int32_t vocab, hidden, n_layers, n_heads, inter, window;
    float rope_theta, norm_eps;
    const int8_t* tok;        /* [vocab][hidden] */
    const float* tok_scale;   /* [vocab] */
    const float* emb_norm;
    const float* final_norm;
    ettin_layer layers[ETTIN_MAX_LAYERS];
} ettin_model;

enum ettin_mode {
    ETTIN_FLOAT = 0,          /* 8-bit weights, float arithmetic (the reference) */
    ETTIN_INT8 = 1            /* 8-bit weights and 8-bit inputs, 32-bit integer sums */
};

/* 0 on success; -1 bad magic or version, -2 the block is too short, -3 a size is out of range */
int ettin_load(ettin_model* m, const void* blob, size_t size);

/* bytes of scratch for inputs of up to max_tokens tokens */
size_t ettin_scratch_bytes(const ettin_model* m, int max_tokens);

/* 0 on success; out has m->hidden floats. n_tokens must be 1 .. the max_tokens the scratch was sized for. */
int ettin_embed(const ettin_model* m, const int32_t* ids, int n_tokens, int mode, void* scratch, float* out);

#ifdef __cplusplus
}
#endif
#endif
