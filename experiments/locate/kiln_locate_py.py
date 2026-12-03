"""ctypes access to kiln_locate, on top of experiments/decide/kiln_py.py (same library)."""
import ctypes as C
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "decide"))
import kiln_py as k  # noqa: E402

lib = k.lib


class ProjectorParams(C.Structure):
    _fields_ = [("image_max_tokens", C.c_int32)]


class LocatorInfo(C.Structure):
    _fields_ = [("d_pre", C.c_int32), ("d_post", C.c_int32), ("version", C.c_int32),
                ("n_params", C.c_int64), ("head_bytes", C.c_uint64)]


class LocateOptions(C.Structure):
    _fields_ = [("min_score", C.c_float), ("nms_iou", C.c_float), ("max_boxes", C.c_int32)]


class Box(C.Structure):
    _fields_ = [("query_index", C.c_int32), ("x0", C.c_float), ("y0", C.c_float),
                ("x1", C.c_float), ("y1", C.c_float), ("score", C.c_float)]


class LocateStats(C.Structure):
    _fields_ = [("image_width", C.c_int32), ("image_height", C.c_int32), ("grid_w", C.c_int32),
                ("grid_h", C.c_int32), ("media_tokens", C.c_int32), ("boxes_found", C.c_int32),
                ("encode_ms", C.c_double), ("vision_ms", C.c_double), ("head_ms", C.c_double),
                ("ms", C.c_double)]


lib.kiln_projector_params_default.restype = ProjectorParams
lib.kiln_locate_options_default.restype = LocateOptions
lib.kiln_model_load_locator.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(LocatorInfo)]
lib.kiln_locate.argtypes = [C.c_void_p, C.POINTER(k.Media), C.POINTER(C.c_char_p), C.c_int32,
                            C.POINTER(LocateOptions), C.POINTER(Box), C.c_int32, C.POINTER(C.c_int32),
                            C.POINTER(LocateStats)]


class Locator(k.Model):
    def __init__(self, model, mmproj, head, image_tokens=280, threads=0):
        super().__init__(model, threads=threads)
        pp = lib.kiln_projector_params_default()
        pp.image_max_tokens = image_tokens
        k._check(lib.kiln_model_load_projector(self.m, mmproj.encode(), C.byref(pp), None))
        self.head_info = LocatorInfo()
        k._check(lib.kiln_model_load_locator(self.m, head.encode(), C.byref(self.head_info)))

    def locate(self, data, queries, min_score=0.0, max_boxes=5, cap=256):
        """Image file bytes and query strings in; [(query_index, x0, y0, x1, y1, score)] and stats out."""
        buf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        md = k.Media(None, buf, len(data))
        qs = (C.c_char_p * len(queries))(*[q.encode() for q in queries])
        o = lib.kiln_locate_options_default()
        if min_score > 0:
            o.min_score = min_score
        o.max_boxes = max_boxes
        out = (Box * cap)()
        n = C.c_int32()
        st = LocateStats()
        k._check(lib.kiln_locate(self.c, C.byref(md), qs, len(queries), C.byref(o), out, cap, C.byref(n), C.byref(st)))
        return [(b.query_index, b.x0, b.y0, b.x1, b.y1, b.score) for b in out[:n.value]], st
