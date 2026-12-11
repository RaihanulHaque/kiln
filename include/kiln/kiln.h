/*
 * kiln - on-device LLM runtime
 *
 * Stable C ABI. Everything crossing this boundary is plain C:
 * opaque handles, integers, NUL-terminated UTF-8 strings, callbacks.
 * No exceptions, no C++ types. Every fallible call returns kiln_status.
 *
 * Bindings (Dart FFI, JNI) are generated from this header only.
 */
#ifndef KILN_H
#define KILN_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define KILN_API __declspec(dllexport)
#else
#  define KILN_API __attribute__((visibility("default")))
#endif

#define KILN_VERSION_MAJOR 0
#define KILN_VERSION_MINOR 8
#define KILN_VERSION_PATCH 0

/* ------------------------------------------------------------------ */
/* Status                                                              */
/* ------------------------------------------------------------------ */

typedef enum kiln_status {
    KILN_OK = 0,
    KILN_ERR_INVALID_ARG      = 1,
    KILN_ERR_NO_BACKEND       = 2,   /* no backend can run this model on this device */
    KILN_ERR_MODEL_LOAD       = 3,   /* file missing, corrupt, unsupported arch */
    KILN_ERR_OUT_OF_MEMORY    = 4,
    KILN_ERR_CONTEXT_FULL     = 5,
    KILN_ERR_CANCELLED        = 6,
    KILN_ERR_BACKEND          = 7,   /* backend-specific failure; see kiln_last_error */
    KILN_ERR_NOT_SUPPORTED    = 8,
    KILN_ERR_INTERNAL         = 99
} kiln_status;

/* Human-readable detail for the last error on the calling thread. */
KILN_API const char* kiln_last_error(void);
KILN_API const char* kiln_status_string(kiln_status s);
KILN_API const char* kiln_version(void);

/* ------------------------------------------------------------------ */
/* Backends                                                            */
/* ------------------------------------------------------------------ */

typedef enum kiln_backend_kind {
    KILN_BACKEND_AUTO    = 0,   /* probe device, pick best available */
    KILN_BACKEND_CPU     = 1,   /* llama.cpp, CPU only. Guaranteed tier. */
    KILN_BACKEND_GPU     = 2,   /* llama.cpp, Metal / Vulkan / OpenCL */
    KILN_BACKEND_NPU     = 3    /* vendor NPU (QNN, etc). Detected, never assumed. */
} kiln_backend_kind;

/* ------------------------------------------------------------------ */
/* Device probe                                                        */
/* ------------------------------------------------------------------ */

typedef struct kiln_device_info {
    char     soc[64];             /* e.g. "Qualcomm SM8650", "Apple M4 Pro" */
    char     abi[16];             /* e.g. "arm64-v8a" */
    int32_t  cpu_cores;
    int32_t  cpu_big_cores;       /* cores kiln treats as fast: all but the little cores, one per physical core with SMT, = cpu_cores if unknown */
    uint64_t cpu_fast_mask;       /* bitmask of those cores (bit i = cpu i); 0 = kiln does not pin (no affinity info, or all cores alike) */
    uint64_t ram_total_bytes;
    uint64_t ram_available_bytes;
    bool     has_fp16;
    bool     has_dotprod;         /* ARMv8.2 dot product (big win for Q4/Q8) */
    bool     has_i8mm;            /* ARMv8.6 int8 matmul */
    bool     has_sve;
    bool     has_gpu;             /* a usable GPU backend compiled in and present */
    char     gpu_name[64];
    bool     has_npu;
    char     npu_name[64];
} kiln_device_info;

KILN_API kiln_status kiln_probe_device(kiln_device_info* out);

/* ------------------------------------------------------------------ */
/* Model                                                               */
/* ------------------------------------------------------------------ */

typedef struct kiln_model kiln_model;

typedef struct kiln_model_params {
    kiln_backend_kind backend;    /* KILN_BACKEND_AUTO recommended */
    int32_t  n_gpu_layers;        /* -1 = all if GPU chosen, 0 = none */
    int32_t  n_threads;           /* 0 = auto from probe */
    bool     use_mmap;
    bool     use_mlock;
} kiln_model_params;

KILN_API kiln_model_params kiln_model_params_default(void);

/* path: UTF-8 path to a GGUF file. */
KILN_API kiln_status kiln_model_load(const char* path,
                                     const kiln_model_params* params,
                                     kiln_model** out);
KILN_API void        kiln_model_free(kiln_model* m);

/* What actually happened. This is the truth-telling API. */
typedef struct kiln_model_info {
    kiln_backend_kind backend_used;
    char     backend_name[64];    /* e.g. "llama.cpp/metal", "llama.cpp/cpu" */
    char     arch[32];            /* e.g. "llama", "qwen2", "gemma3" */
    char     quant[16];           /* e.g. "Q4_K_M" */
    int64_t  n_params;
    int32_t  n_ctx_train;
    int32_t  n_vocab;
    int32_t  n_gpu_layers_used;
    uint64_t model_bytes;         /* resident weight memory */
    bool     supports_thinking;   /* chat template has a reasoning switch (Qwen3.x, Gemma 4, ...) */
    bool     is_decision_model;   /* answers typed questions with kiln_decide; cannot generate text */
    bool     is_embedding_model;  /* turns text into a vector with kiln_embed; cannot generate text */
    int32_t  n_embd;              /* embedding models: length of the vector kiln_embed returns; else 0 */
    bool     is_speech_model;     /* writes down audio with kiln_transcribe and needs no projector (Whisper, Parakeet);
                                     cannot generate text. Qwen3-ASR is a chat-style model plus a projector, so it reads false */
    bool     is_ocr_model;        /* reads the text in images with kiln_ocr (OCRia-nano); cannot generate text */
} kiln_model_info;

KILN_API kiln_status kiln_model_get_info(const kiln_model* m, kiln_model_info* out);

/* ------------------------------------------------------------------ */
/* Context (one conversation / KV cache)                               */
/* ------------------------------------------------------------------ */

typedef struct kiln_context kiln_context;

typedef struct kiln_context_params {
    int32_t  n_ctx;               /* 0 = model default, capped by RAM */
    int32_t  n_batch;
    bool     flash_attn;
} kiln_context_params;

KILN_API kiln_context_params kiln_context_params_default(void);

KILN_API kiln_status kiln_context_create(kiln_model* m,
                                         const kiln_context_params* params,
                                         kiln_context** out);
KILN_API void        kiln_context_free(kiln_context* c);
KILN_API kiln_status kiln_context_reset(kiln_context* c);   /* clear KV cache */

/* ------------------------------------------------------------------ */
/* Tokenizer and chat template                                         */
/* ------------------------------------------------------------------ */

/* Returns token count written, or negative = required size if out is too small. */
KILN_API int32_t kiln_tokenize(const kiln_model* m, const char* text,
                               bool add_special, int32_t* out, int32_t out_cap);

/* Returns bytes written (excluding NUL), or negative = required size. */
KILN_API int32_t kiln_detokenize(const kiln_model* m, const int32_t* tokens,
                                 int32_t n_tokens, char* out, int32_t out_cap);

typedef struct kiln_chat_message {
    const char* role;             /* "system" | "user" | "assistant" */
    const char* content;
} kiln_chat_message;

typedef struct kiln_chat_options {
    bool add_assistant_prefix;    /* append the "assistant:" turn opener (true for generation) */
    bool enable_thinking;         /* reasoning models only. false = answer directly. Ignored if unsupported. */
    int32_t max_reasoning_tokens; /* thinking budget, kiln_chat only: after this many reasoning tokens kiln closes
                                     the think block itself and the model goes on to answer. <= 0 = unlimited.
                                     Small models often never stop thinking on their own. */
} kiln_chat_options;

KILN_API kiln_chat_options kiln_chat_options_default(void);

/* Renders the model's own chat template (full jinja via llama.cpp/minja).
 * Prefer kiln_chat() for generation: it also knows whether the prompt opened a
 * reasoning block, which this function cannot tell you.
 * Returns bytes written (excluding NUL), or negative = required size. */
KILN_API int32_t kiln_apply_chat_template(const kiln_model* m,
                                          const kiln_chat_message* msgs,
                                          int32_t n_msgs,
                                          const kiln_chat_options* opts,
                                          char* out, int32_t out_cap);

/* ------------------------------------------------------------------ */
/* Generation                                                          */
/* ------------------------------------------------------------------ */

typedef struct kiln_sampling_params {
    float    temperature;         /* <= 0 = greedy */
    float    top_p;
    int32_t  top_k;
    float    min_p;
    float    repeat_penalty;
    int32_t  repeat_last_n;
    uint32_t seed;                /* 0 = random */
    int32_t  max_tokens;          /* <= 0 = until EOS or context full */
} kiln_sampling_params;

KILN_API kiln_sampling_params kiln_sampling_params_default(void);

typedef enum kiln_channel {
    KILN_CHANNEL_ANSWER    = 0,
    KILN_CHANNEL_REASONING = 1   /* text inside the model's think block; tags themselves are stripped */
} kiln_channel;

/* Called once per generated token piece. Return false to stop generation.
 * Pieces are UTF-8 but a multi-byte character may be split across calls. */
typedef bool (*kiln_token_cb)(kiln_channel channel, const char* piece, int32_t token_id, void* user);

typedef struct kiln_gen_stats {
    int32_t  prompt_tokens;       /* total tokens in the rendered prompt */
    int32_t  cached_tokens;       /* of those, how many were already in the KV cache (multi-turn) */
    int32_t  generated_tokens;
    int32_t  reasoning_tokens;    /* subset of generated_tokens that went to the reasoning channel */
    double   prompt_ms;
    double   gen_ms;
    double   prompt_tps;
    double   gen_tps;
    bool     stopped_by_eos;
    bool     stopped_by_user;
    bool     reasoning_truncated; /* max_reasoning_tokens was reached and kiln closed the think block */
} kiln_gen_stats;

/* High-level, recommended. Renders msgs with the model's template, reuses whatever
 * prefix of the conversation is already in the KV cache, streams pieces to cb.
 * Pass the full history every turn; kiln figures out what changed.
 * Blocking. stats may be NULL. Safe to call kiln_cancel from another thread. */
KILN_API kiln_status kiln_chat(kiln_context* c,
                               const kiln_chat_message* msgs, int32_t n_msgs,
                               const kiln_chat_options* chat_opts,
                               const kiln_sampling_params* params,
                               kiln_token_cb cb, void* user,
                               kiln_gen_stats* stats);

/* Low-level. Feeds a raw, already-templated prompt. Same prefix reuse and streaming. */
KILN_API kiln_status kiln_generate(kiln_context* c,
                                   const char* prompt,
                                   const kiln_sampling_params* params,
                                   kiln_token_cb cb, void* user,
                                   kiln_gen_stats* stats);

/* Thread-safe. Stops the call running on this context (kiln_chat, kiln_generate, kiln_decide,
 * kiln_embed*, kiln_transcribe, kiln_speak, kiln_ocr, kiln_locate), which returns KILN_ERR_CANCELLED. It counts from the
 * moment the call starts, prompt rendering included. With no call running it does nothing: it
 * never stops a later call. */
KILN_API void kiln_cancel(kiln_context* c);

/* ------------------------------------------------------------------ */
/* Decision models                                                     */
/* ------------------------------------------------------------------ */

/* A decision model (kiln_model_info.is_decision_model) does not write text. It reads a
 * state and one typed question and returns a probability per option, in one forward pass.
 * Supported today: LFM2 d1-omni, text state only (no images or audio).
 *
 * An embedding model (kiln_model_info.is_embedding_model) answers the same questions another
 * way: each option's description is turned into a vector, once per question, and compared with
 * the state's vector; the closest option wins. Only the state is read on each call, so a call
 * costs the same with 2 options or 100. It also takes images and audio (kiln_decide_media).
 * What differs from a decision model:
 *  - options are matched by their description (or their key when there is none), so write
 *    each one as a full phrase ("Refunds, invoices or charges on the card"); instructions are
 *    not read. noul needs a description for both yes and no.
 *  - the first call with a new question also embeds its options; the context keeps the
 *    vectors of the last 8 questions.
 *  - accuracy is lower on general questions (topic, sentiment) and the probabilities are less
 *    well calibrated; see docs/DECISIONS.md for measurements. Tested with EmbeddingGemma 2. */

typedef enum kiln_question_type {
    KILN_QUESTION_NOUL   = 0,   /* yes / no */
    KILN_QUESTION_CHOICE = 1,   /* pick one of the options */
    KILN_QUESTION_SCORE  = 2    /* rate on a scale; options are the levels, lowest first (2 to 10) */
} kiln_question_type;

typedef struct kiln_decision_option {
    const char* key;              /* choice: the label returned. noul: "true" or "false" (also "yes" / "no"). score: ignored */
    const char* description;      /* what the option means; may be NULL */
} kiln_decision_option;

typedef struct kiln_decision_question {
    const char* id;               /* short name of the question, e.g. "wants_refund" */
    kiln_question_type type;
    const char* instructions;     /* the question itself */
    const kiln_decision_option* options;   /* noul: optional, only to describe what yes and no mean */
    int32_t     n_options;
} kiln_decision_question;

typedef struct kiln_decision_answer {
    int32_t n_probs;              /* probabilities written to probs. noul: 2, [0] = no, [1] = yes */
    int32_t best;                 /* index of the most probable entry */
    float   value;                /* noul: P(yes). score: expected level, 0 .. n-1. choice: P(best) */
    float   confidence;           /* 0 .. 1 for choice and score; for noul how far P(yes) is from 0.5 */
    int32_t prompt_tokens;
    double  ms;
} kiln_decision_answer;

/* state: the text the question is about; may be NULL. probs receives one probability per
 * option (2 for noul) and must hold at least that many. Blocking.
 * Works on decision models and embedding models (see above); returns KILN_ERR_NOT_SUPPORTED
 * on any other model. An embedding model needs a non-empty state. */
KILN_API kiln_status kiln_decide(kiln_context* c, const char* state,
                                 const kiln_decision_question* question,
                                 float* probs, int32_t probs_cap,
                                 kiln_decision_answer* answer);

/* ------------------------------------------------------------------ */
/* Embedding models                                                    */
/* ------------------------------------------------------------------ */

/* An embedding model (kiln_model_info.is_embedding_model) does not write text. It turns a
 * text into a list of numbers; texts with a similar meaning get similar lists. With
 * normalised vectors the similarity of two texts is their dot product (1 = same meaning).
 * Tested with EmbeddingGemma 2 and nomic-embed-text v1.5.
 * Some embedding models also take images and audio and put them in the same space as text,
 * so a text query can find a photo. Those need a second file, the projector (an "mmproj"
 * GGUF): see kiln_model_load_projector and kiln_embed_media. */

typedef enum kiln_embed_kind {
    KILN_EMBED_RAW      = 0,   /* embed the text exactly as given */
    KILN_EMBED_QUERY    = 1,   /* a search query: kiln adds the model's query prefix */
    KILN_EMBED_DOCUMENT = 2    /* a text to be searched: kiln adds the model's document prefix */
} kiln_embed_kind;

typedef struct kiln_embed_options {
    kiln_embed_kind kind;         /* use QUERY and DOCUMENT for search; a model with no known prefix treats all as RAW */
    const char* title;            /* DOCUMENT only, optional: the document's title, for models that take one */
    int32_t     dimensions;       /* keep only the first N numbers (smaller to store). <= 0 = the full vector.
                                     Only models trained for it stay accurate (EmbeddingGemma: 512, 256, 128) */
    bool        normalize;        /* scale the vector to length 1 */
} kiln_embed_options;

KILN_API kiln_embed_options kiln_embed_options_default(void);   /* RAW, full vector, normalised */

typedef struct kiln_embed_stats {
    int32_t tokens;               /* tokens the model read: text, prefix and media together */
    int32_t media_tokens;         /* of those, how many came from images and audio */
    int32_t dimensions;           /* numbers written to out */
    bool    prefixed;             /* a task prefix was added */
    double  media_ms;             /* time inside the image / audio encoders only */
    double  ms;                   /* total, media_ms included */
} kiln_embed_stats;

/* out must hold opts->dimensions floats, or kiln_model_info.n_embd for the full vector.
 * Each call is independent; the context keeps nothing between texts. Blocking.
 * A text longer than the context returns KILN_ERR_CONTEXT_FULL (nothing is cut silently):
 * split long documents into pieces. For an embedding model kiln_context_params.n_ctx is the
 * longest text in tokens (0 = 2048). The context is never larger than the model's training
 * context (kiln_model_info.n_ctx_train), whatever is asked for. opts and stats may be NULL.
 * Returns KILN_ERR_NOT_SUPPORTED on a model that is not an embedding model. */
KILN_API kiln_status kiln_embed(kiln_context* c, const char* text,
                                const kiln_embed_options* opts,
                                float* out, int32_t out_cap,
                                kiln_embed_stats* stats);

/* ---- images and audio ---- */

typedef struct kiln_projector_params {
    int32_t image_max_tokens;     /* most tokens one image may take. A large photo is scaled down to fit.
                                     Time grows much faster than this number. 0 = 280, < 0 = the model's own limit */
} kiln_projector_params;

KILN_API kiln_projector_params kiln_projector_params_default(void);

typedef struct kiln_projector_info {
    bool supports_images;
    bool supports_audio;
    bool generates_audio;         /* a text-to-speech projector: the model can kiln_speak */
    int32_t sample_rate;          /* of the generated audio, e.g. 24000; 0 when generates_audio is false */
} kiln_projector_info;

/* Loads the image / audio encoders that belong to a model (its mmproj GGUF): an embedding
 * model that takes media, or a speech model (see kiln_transcribe).
 * Call once after kiln_model_load, before using media; freed with the model. The
 * encoders stay in memory, often more than the text model itself. params and out may be NULL.
 * Returns KILN_ERR_NOT_SUPPORTED on a decision model. */
KILN_API kiln_status kiln_model_load_projector(kiln_model* m, const char* path,
                                               const kiln_projector_params* params,
                                               kiln_projector_info* out);

/* One image or one audio clip: either a file path, or the bytes of such a file.
 * Images: jpg, png, bmp, gif. Audio: wav, mp3, flac. The kind is read from the content. */
typedef struct kiln_media {
    const char*    path;          /* file to read, or NULL to use data */
    const uint8_t* data;          /* contents of an image / audio file, when path is NULL */
    size_t         size;          /* bytes in data */
} kiln_media;

/* Where a media item goes inside the text. "A red shoe <__media__> seen from the side". */
#define KILN_MEDIA_MARKER "<__media__>"

/* Like kiln_embed, for a text with images and / or audio, or for media alone (text NULL).
 * The result is one vector in the same space as kiln_embed's, so the two can be compared.
 * Each KILN_MEDIA_MARKER in text is replaced by the next media item; with no marker in the
 * text the items follow it in order. No task prefix is added when media are present.
 * An image costs a few hundred tokens of the context, audio a few dozen per second.
 * Needs kiln_model_load_projector first, else KILN_ERR_NOT_SUPPORTED. */
KILN_API kiln_status kiln_embed_media(kiln_context* c, const char* text,
                                      const kiln_media* media, int32_t n_media,
                                      const kiln_embed_options* opts,
                                      float* out, int32_t out_cap,
                                      kiln_embed_stats* stats);

/* Like kiln_decide, with images and / or audio as the state: "is this photo a receipt?".
 * Embedding models only, after kiln_model_load_projector; text is optional and placed as in
 * kiln_embed_media. answer->prompt_tokens counts the media tokens too.
 * Returns KILN_ERR_NOT_SUPPORTED on a decision model (d1-omni reads text only) and on a model
 * without a projector. */
KILN_API kiln_status kiln_decide_media(kiln_context* c, const char* text,
                                       const kiln_media* media, int32_t n_media,
                                       const kiln_decision_question* question,
                                       float* probs, int32_t probs_cap,
                                       kiln_decision_answer* answer);

/* ------------------------------------------------------------------ */
/* Speech to text                                                      */
/* ------------------------------------------------------------------ */

/* A speech model writes down what is said in an audio clip. Two kinds are supported:
 *  - Whisper and Parakeet files from whisper.cpp ("ggml-base-q5_1.bin", "ggml-parakeet-tdt-0.6b-v3-q8_0.bin").
 *    kiln_model_load takes them like a GGUF; the encoder is built in, so no projector is
 *    needed and kiln_model_info.is_speech_model is true. Create a context and call kiln_transcribe.
 *  - Qwen3-ASR, a small text model plus an audio encoder (its projector, an "mmproj" GGUF):
 *    load the model, load the projector with kiln_model_load_projector, then transcribe.
 * Tested with Whisper base (q5_1), Parakeet TDT 0.6B v3 (q8_0) and Qwen3-ASR 0.6B (Q8_0). */

typedef struct kiln_transcribe_options {
    const char* language;         /* the language spoken, e.g. "English", when known. NULL = the model works it out.
                                     Parakeet does not take a hint; an English-only Whisper file refuses another language */
    const char* prompt;           /* Qwen3-ASR: replaces the instruction (NULL = "Transcribe audio to text").
                                     Whisper: a text the words may follow on from (names, spellings). Parakeet: ignored */
    int32_t     max_tokens;       /* <= 0 = until the model stops or the context is full. Whisper: per 30-second window. Parakeet: ignored */
} kiln_transcribe_options;

KILN_API kiln_transcribe_options kiln_transcribe_options_default(void);

typedef struct kiln_transcribe_stats {
    double  audio_seconds;        /* length of the clip */
    int32_t audio_tokens;         /* tokens the clip took in the context */
    int32_t prompt_tokens;        /* instruction and audio together */
    int32_t generated_tokens;
    double  encode_ms;            /* audio encoder: sound to audio tokens */
    double  prompt_ms;            /* the model reading the instruction and the audio tokens */
    double  gen_ms;               /* the model writing the words */
    double  ms;                   /* whole call, reading the file included. Faster than real time when ms < audio_seconds * 1000 */
    char    language[32];         /* the language as the model named it, e.g. "English"; empty if it did not say
                                     (Parakeet never does). Qwen3-ASR writes "None" when it hears no speech */
    bool    stopped_by_eos;       /* the model finished by itself (false = cut by max_tokens, the context or the caller) */
    bool    stopped_by_user;
} kiln_transcribe_stats;

/* Writes down one audio clip (wav, mp3 or flac: a file path or the bytes of such a file) and
 * streams the words to cb, on KILN_CHANNEL_ANSWER, as they are produced. Always picks the most
 * likely word, so the same clip gives the same text. Blocking; kiln_cancel stops it.
 * Each call stands alone and clears the context: a conversation held in it is forgotten.
 * A clip with no speech in it gives an empty text and KILN_OK.
 * The clip and its text have to fit in the context (13 tokens per second of audio with
 * Qwen3-ASR; the default context of 4096 holds a few minutes), else KILN_ERR_CONTEXT_FULL:
 * cut long recordings into pieces. A clip that is too long is refused before any work; one
 * that just fits can still run out of room while the words are written, after part of the
 * text was streamed. opts, cb and stats may be NULL.
 * Whisper works on 30-second windows and takes any length; Parakeet takes the clip whole.
 * Returns KILN_ERR_NOT_SUPPORTED on a model that cannot transcribe, or a Qwen3-ASR model
 * whose projector is not loaded yet. */
KILN_API kiln_status kiln_transcribe(kiln_context* c, const kiln_media* audio,
                                     const kiln_transcribe_options* opts,
                                     kiln_token_cb cb, void* user,
                                     kiln_transcribe_stats* stats);

/* ------------------------------------------------------------------ */
/* Text to speech                                                      */
/* ------------------------------------------------------------------ */

/* A text-to-speech model turns text into audio. Like Qwen3-ASR it is a small text model plus
 * a second file: load the model, load its projector with kiln_model_load_projector
 * (kiln_projector_info.generates_audio reads true), create a context, then call kiln_speak.
 * Tested with Pocket TTS (Kyutai, English, 220 MB for both files) on a Pixel 8, and with
 * Qwen3-TTS 1.7B on the desktop. Both copy the voice of a short reference clip. */

typedef struct kiln_speak_options {
    const kiln_media* voice;      /* a few seconds of someone speaking (wav, mp3, flac; a path or the bytes).
                                     The output imitates that voice. Pocket TTS produces almost nothing without one */
    const char* language;         /* Qwen3-TTS: "en", "zh", "de", ... (NULL = "en"). Pocket TTS: ignored, the language
                                     is a property of the weights */
    int32_t     max_frames;       /* longest output in frames (80 ms each for Pocket TTS); <= 0 = 512 */
    int32_t     top_k;            /* sampling of the semantic codes; <= 0 = 40 */
    float       top_p;            /* <= 0 = 0.95 */
    uint32_t    seed;             /* UINT32_MAX = random; any other value makes the same text give the same audio */
} kiln_speak_options;

KILN_API kiln_speak_options kiln_speak_options_default(void);

/* Called with each piece of audio as it is produced: `n` samples, mono, floats in -1..1 at
 * `sample_rate` Hz. Pieces arrive about once a second of audio; play them as they come or
 * collect them. Return false to stop. */
typedef bool (*kiln_audio_cb)(const float* samples, int32_t n, int32_t sample_rate, void* user);

typedef struct kiln_speak_stats {
    double  audio_seconds;        /* length of the generated audio */
    int32_t sample_rate;
    int32_t frames;               /* frames the model generated */
    int32_t prompt_tokens;        /* text and voice reference together */
    double  prompt_ms;            /* encoding the voice reference and reading the text (the voice is most of it) */
    double  gen_ms;               /* generating the frames, audio decoding included */
    double  ms;                   /* whole call. Faster than real time when ms < audio_seconds * 1000 */
    bool    stopped_by_eos;       /* the model ended the sentence itself (false = max_frames or the caller) */
    bool    stopped_by_user;
} kiln_speak_stats;

/* Speaks `text`. Blocking; kiln_cancel stops it. Each call stands alone and uses a voice
 * context of its own, so the conversation in this context is kept. opts, cb and stats may be
 * NULL (with a NULL cb the audio is generated and dropped; use the stats for timing).
 * Returns KILN_ERR_NOT_SUPPORTED when the loaded projector does not generate audio. */
KILN_API kiln_status kiln_speak(kiln_context* c, const char* text,
                                const kiln_speak_options* opts,
                                kiln_audio_cb cb, void* user,
                                kiln_speak_stats* stats);

/* ------------------------------------------------------------------ */
/* Text recognition (OCR)                                              */
/* ------------------------------------------------------------------ */

/* Reads the printed text in an image: a photo of a page, a receipt, a form. The model is
 * OCRia-nano-1 (LlamaIndex, 8 M parameters in all): a line detector, a router that picks a
 * script for each line, and four recognizers (Latin; Chinese, Japanese and Korean; Arabic and
 * Hebrew; and about 17 more scripts, Bengali and Devanagari among them). Convert its ONNX files
 * once with scripts/convert_ocria.py into one GGUF, then kiln_model_load it like any model
 * (kiln_model_info.is_ocr_model reads true), create a context and call kiln_ocr.
 * Its license is not open: free for research, personal use and organisations under $2M of
 * revenue and of funding, not for a competing OCR product. Read it before shipping. */

typedef struct kiln_ocr_options {
    int32_t long_side;            /* the page is shrunk so its longer side is at most this many pixels
                                     before the lines are found; <= 0 = 1600. Smaller is faster and
                                     misses small print */
    float   min_confidence;       /* lines read with a lower confidence (0..1) are dropped; <= 0 = keep all */
} kiln_ocr_options;

KILN_API kiln_ocr_options kiln_ocr_options_default(void);

/* One line of text found in the image. */
typedef struct kiln_ocr_line {
    const char* text;             /* UTF-8; valid only during the callback */
    float       x0, y0, x1, y1;   /* bounding box in image pixels (left, top, right, bottom) */
    float       quad[8];          /* the line's corners in reading order (x, y) x 4: top-left, top-right,
                                     bottom-right, bottom-left; a slanted line has a slanted quad */
    float       confidence;       /* mean probability of the line's characters, 0..1 */
    int32_t     script;           /* the recognizer that read it: 0 Latin, 1 CJK, 2 RTL, 3 other scripts */
} kiln_ocr_line;

/* Called once per line, top to bottom, left to right within a row. Return false to stop. */
typedef bool (*kiln_ocr_cb)(const kiln_ocr_line* line, void* user);

typedef struct kiln_ocr_stats {
    int32_t width, height;        /* the image */
    int32_t lines;                /* lines passed to the callback */
    int32_t lines_found;          /* boxes the detector found (some read as nothing or as junk) */
    double  detect_ms;            /* finding the lines */
    double  read_ms;              /* routing and reading them */
    double  ms;                   /* whole call, decoding the image file included */
    bool    upside_down;          /* the page was read turned half a turn */
    bool    stopped_by_user;
} kiln_ocr_stats;

/* Reads the text in one image (jpg, png, bmp, gif: a path or the file's bytes) and passes each
 * line to cb. Blocking; kiln_cancel stops it. Does not touch a conversation held in the context.
 * opts, cb and stats may be NULL. Returns KILN_ERR_NOT_SUPPORTED on a model that is not an OCR
 * model. A photo's EXIF orientation is not applied: turn the image upright first. */
KILN_API kiln_status kiln_ocr(kiln_context* c, const kiln_media* image,
                              const kiln_ocr_options* opts,
                              kiln_ocr_cb cb, void* user,
                              kiln_ocr_stats* stats);

/* ------------------------------------------------------------------ */
/* Object localization (bounding boxes)                                */
/* ------------------------------------------------------------------ */

/* Open-vocabulary object localization on top of a multimodal embedding model
 * (EmbeddingGemma 2) plus its projector (mmproj) and a small Dual-Tap box head
 * GGUF (~2.6 MB, converted with scripts/convert_locator.py).
 *
 * Call kiln_model_load, kiln_model_load_projector, and kiln_model_load_locator
 * once, then call kiln_locate on any image with one or more text queries (e.g.
 * "a bottle", "a person"). The image is encoded once and scored against every
 * query in a few milliseconds on CPU; query text vectors are cached on the context. */

typedef struct kiln_locator_info {
    int32_t  d_pre;               /* pre-LM vision feature dimension (e.g. 512) */
    int32_t  d_post;              /* post-LM aligned embedding dimension (e.g. 768) */
    int32_t  version;             /* head architecture version (2 = DualTapV2) */
    int64_t  n_params;            /* parameter count of the box head */
    uint64_t head_bytes;          /* resident weight memory of the box head */
} kiln_locator_info;

/* Loads a Dual-Tap box head GGUF for an embedding model. Call after kiln_model_load
 * (and kiln_model_load_projector before calling kiln_locate); freed with the model.
 * out may be NULL. Returns KILN_ERR_NOT_SUPPORTED on non-embedding models. */
KILN_API kiln_status kiln_model_load_locator(kiln_model* m, const char* path,
                                             kiln_locator_info* out);

typedef struct kiln_locate_options {
    float   min_score;            /* drop boxes below this confidence (0..1); <= 0 = 0.25 */
    float   nms_iou;              /* non-maximum suppression IoU threshold (0..1); <= 0 = 0.45 */
    int32_t max_boxes;            /* max boxes returned per query; <= 0 = 5 */
} kiln_locate_options;

KILN_API kiln_locate_options kiln_locate_options_default(void);

typedef struct kiln_box {
    int32_t query_index;          /* index into the caller's queries[] array */
    float   x0, y0, x1, y1;       /* normalized box coordinates in 0..1 (left, top, right, bottom) */
    float   score;                /* detection confidence in 0..1 */
} kiln_box;

typedef struct kiln_locate_stats {
    int32_t image_width;
    int32_t image_height;
    int32_t grid_w;               /* patch grid width */
    int32_t grid_h;               /* patch grid height */
    int32_t media_tokens;         /* image tokens encoded */
    int32_t boxes_found;          /* total detections passing min_score (before out_cap) */
    double  encode_ms;            /* image vision + LM pass */
    double  vision_ms;            /* of encode_ms, the image encoder (projector) alone; the rest is the LM pass */
    double  head_ms;              /* Dual-Tap box head + NMS */
    double  ms;                   /* total call time */
} kiln_locate_stats;

/* Locates each query in `image` (jpg, png, bmp, gif: path or bytes) and writes up to
 * `out_cap` boxes sorted by descending score into `out_boxes`. `*n_boxes` receives the
 * number of boxes written (may be NULL if stats->boxes_found is used). Blocking;
 * kiln_cancel stops it. opts and stats may be NULL.
 * Needs kiln_model_load_projector and kiln_model_load_locator first. */
KILN_API kiln_status kiln_locate(kiln_context* c,
                                 const kiln_media* image,
                                 const char* const* queries, int32_t n_queries,
                                 const kiln_locate_options* opts,
                                 kiln_box* out_boxes, int32_t out_cap,
                                 int32_t* n_boxes,
                                 kiln_locate_stats* stats);

/* ------------------------------------------------------------------ */
/* Logging                                                             */
/* ------------------------------------------------------------------ */

typedef enum kiln_log_level {
    KILN_LOG_ERROR = 0, KILN_LOG_WARN = 1, KILN_LOG_INFO = 2, KILN_LOG_DEBUG = 3
} kiln_log_level;

typedef void (*kiln_log_cb)(kiln_log_level level, const char* msg, void* user);
KILN_API void kiln_set_log_callback(kiln_log_cb cb, void* user);
KILN_API void kiln_set_log_level(kiln_log_level level);

#ifdef __cplusplus
}
#endif
#endif /* KILN_H */
