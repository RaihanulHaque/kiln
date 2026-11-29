"""Minimal ctypes wrapper over libkiln for the decision experiments (embed and decide only)."""
import ctypes as C
import os
import numpy as np

LIB = os.environ.get("KILN_LIB", os.path.join(os.path.dirname(__file__), "../../build/host/libkiln.so"))
lib = C.CDLL(os.path.abspath(LIB))


class ModelParams(C.Structure):
    _fields_ = [("backend", C.c_int), ("n_gpu_layers", C.c_int32), ("n_threads", C.c_int32),
                ("use_mmap", C.c_bool), ("use_mlock", C.c_bool)]


class ContextParams(C.Structure):
    _fields_ = [("n_ctx", C.c_int32), ("n_batch", C.c_int32), ("flash_attn", C.c_bool)]


class ModelInfo(C.Structure):
    _fields_ = [("backend_used", C.c_int), ("backend_name", C.c_char * 64), ("arch", C.c_char * 32),
                ("quant", C.c_char * 16), ("n_params", C.c_int64), ("n_ctx_train", C.c_int32),
                ("n_vocab", C.c_int32), ("n_gpu_layers_used", C.c_int32), ("model_bytes", C.c_uint64),
                ("supports_thinking", C.c_bool), ("is_decision_model", C.c_bool),
                ("is_embedding_model", C.c_bool), ("n_embd", C.c_int32), ("is_speech_model", C.c_bool),
                ("is_ocr_model", C.c_bool)]


class EmbedOptions(C.Structure):
    _fields_ = [("kind", C.c_int), ("title", C.c_char_p), ("dimensions", C.c_int32), ("normalize", C.c_bool)]


class EmbedStats(C.Structure):
    _fields_ = [("tokens", C.c_int32), ("media_tokens", C.c_int32), ("dimensions", C.c_int32),
                ("prefixed", C.c_bool), ("media_ms", C.c_double), ("ms", C.c_double)]


class DecisionOption(C.Structure):
    _fields_ = [("key", C.c_char_p), ("description", C.c_char_p)]


class DecisionQuestion(C.Structure):
    _fields_ = [("id", C.c_char_p), ("type", C.c_int), ("instructions", C.c_char_p),
                ("options", C.POINTER(DecisionOption)), ("n_options", C.c_int32)]


class DecisionAnswer(C.Structure):
    _fields_ = [("n_probs", C.c_int32), ("best", C.c_int32), ("value", C.c_float), ("confidence", C.c_float),
                ("prompt_tokens", C.c_int32), ("ms", C.c_double)]


lib.kiln_model_params_default.restype = ModelParams
lib.kiln_context_params_default.restype = ContextParams
lib.kiln_embed_options_default.restype = EmbedOptions
lib.kiln_last_error.restype = C.c_char_p
lib.kiln_model_load.argtypes = [C.c_char_p, C.POINTER(ModelParams), C.POINTER(C.c_void_p)]
lib.kiln_context_create.argtypes = [C.c_void_p, C.POINTER(ContextParams), C.POINTER(C.c_void_p)]
lib.kiln_model_get_info.argtypes = [C.c_void_p, C.POINTER(ModelInfo)]
lib.kiln_embed.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(EmbedOptions), C.POINTER(C.c_float), C.c_int32,
                           C.POINTER(EmbedStats)]
lib.kiln_decide.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(DecisionQuestion), C.POINTER(C.c_float), C.c_int32,
                            C.POINTER(DecisionAnswer)]

NOUL, CHOICE, SCORE = 0, 1, 2


def _check(st):
    if st != 0:
        raise RuntimeError("kiln error %d: %s" % (st, lib.kiln_last_error().decode()))


class Model:
    def __init__(self, path, threads=0, n_ctx=0):
        mp = lib.kiln_model_params_default()
        mp.n_threads = threads
        self.m = C.c_void_p()
        _check(lib.kiln_model_load(path.encode(), C.byref(mp), C.byref(self.m)))
        self.info = ModelInfo()
        _check(lib.kiln_model_get_info(self.m, C.byref(self.info)))
        cp = lib.kiln_context_params_default()
        cp.n_ctx = n_ctx
        self.c = C.c_void_p()
        _check(lib.kiln_context_create(self.m, C.byref(cp), C.byref(self.c)))

    def embed(self, text):
        """Raw text in (no prefix added by kiln), normalised vector and stats out."""
        n = self.info.n_embd
        out = (C.c_float * n)()
        o = lib.kiln_embed_options_default()
        st = EmbedStats()
        _check(lib.kiln_embed(self.c, text.encode(), C.byref(o), out, n, C.byref(st)))
        return np.frombuffer(out, dtype=np.float32).copy(), st

    def decide(self, state, qtype, instructions, options, qid="q"):
        opts = (DecisionOption * len(options))(*[DecisionOption(k.encode(), d.encode() if d else None)
                                                  for k, d in options])
        q = DecisionQuestion(qid.encode(), qtype, instructions.encode(), opts, len(options))
        probs = (C.c_float * max(2, len(options)))()
        a = DecisionAnswer()
        _check(lib.kiln_decide(self.c, state.encode(), C.byref(q), probs, len(probs), C.byref(a)))
        return np.array(probs[:a.n_probs]), a


class Media(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.POINTER(C.c_uint8)), ("size", C.c_size_t)]


lib.kiln_model_load_projector.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p, C.c_void_p]
lib.kiln_embed_media.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(Media), C.c_int32, C.POINTER(EmbedOptions),
                                 C.POINTER(C.c_float), C.c_int32, C.POINTER(EmbedStats)]


def _load_projector(self, path):
    _check(lib.kiln_model_load_projector(self.m, path.encode(), None, None))


def _embed_image(self, data, text=None):
    """One image (file bytes); text may hold KILN_MEDIA_MARKER. Returns vector and stats."""
    n = self.info.n_embd
    out = (C.c_float * n)()
    buf = (C.c_uint8 * len(data)).from_buffer_copy(data)
    md = Media(None, buf, len(data))
    o = lib.kiln_embed_options_default()
    st = EmbedStats()
    _check(lib.kiln_embed_media(self.c, text.encode() if text else None, C.byref(md), 1, C.byref(o), out, n,
                                C.byref(st)))
    return np.frombuffer(out, dtype=np.float32).copy(), st


Model.load_projector = _load_projector
Model.embed_image = _embed_image

lib.kiln_decide_media.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(Media), C.c_int32, C.POINTER(DecisionQuestion),
                                  C.POINTER(C.c_float), C.c_int32, C.POINTER(DecisionAnswer)]


def _decide_image(self, data, qtype, instructions, options, text=None, qid="q"):
    opts = (DecisionOption * len(options))(*[DecisionOption(k.encode(), d.encode() if d else None) for k, d in options])
    q = DecisionQuestion(qid.encode(), qtype, instructions.encode(), opts, len(options))
    buf = (C.c_uint8 * len(data)).from_buffer_copy(data)
    md = Media(None, buf, len(data))
    probs = (C.c_float * max(2, len(options)))()
    a = DecisionAnswer()
    _check(lib.kiln_decide_media(self.c, text.encode() if text else None, C.byref(md), 1, C.byref(q), probs, len(probs),
                                 C.byref(a)))
    return np.array(probs[:a.n_probs]), a


Model.decide_image = _decide_image
