"""Turn saved embeddings (embed_run.py) and d1 answers (d1_run.py) into accuracy and calibration tables.

usage: python score.py EMB_DIR [D1_DIR]
"""
import os
import sys
import numpy as np
from tasks import N_EVAL

T_MP = 0.045  # MediaPipe's auto temperature for EmbeddingGemma


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def softmax(s, T):
    z = s / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def fit_T(s, y):
    """Temperature with the lowest log loss on labelled examples (grid)."""
    best = None
    for T in np.geomspace(0.005, 1, 80):
        p = softmax(s, T)
        nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        if best is None or nll < best[0]:
            best = (nll, T)
    return best[1]


def metrics(p, y, score_task):
    r = dict(acc=(p.argmax(1) == y).mean() * 100, ece=ece(p, y) * 100)
    if score_task:
        r["mae"] = np.abs((p * np.arange(p.shape[1])).sum(1) - y).mean()
    return r


def methods(d, P):
    ctx, opt, null, shots = d[P + "_ctx"], d[P + "_opt"], d[P + "_null"], d[P + "_shots"]
    white = norm(opt - opt.mean(0))
    proto = norm(shots.mean(1))
    # scores of the few-shot examples themselves, for fitting T (leave nothing of the test set in)
    sx = shots.reshape(-1, shots.shape[-1])
    sy = np.repeat(np.arange(shots.shape[0]), shots.shape[1])
    out = {}
    out["zero-shot"] = (ctx @ opt.T, sx @ opt.T)
    out["zero-shot, whitened"] = (ctx @ white.T, sx @ white.T)
    out["zero-shot, whitened, prior"] = (ctx @ white.T - null @ white.T, sx @ white.T - null @ white.T)
    out["8 examples per option"] = (ctx @ proto.T, None)  # prototypes include the examples: no fair T fit
    mix = norm(norm(opt) + proto)
    out["8 examples + description"] = (ctx @ mix.T, None)
    return out, sy


def main():
    emb = sys.argv[1]
    d1 = sys.argv[2] if len(sys.argv) > 2 else None
    for name in N_EVAL:
        f = os.path.join(emb, name + ".npz")
        if not os.path.exists(f):
            print("skipped %s: no %s" % (name, f), file=sys.stderr)
            continue
        d = np.load(f)
        y = d["y"]
        sc = name == "yelp"
        print("\n## %s (%d samples, %d options)" % (name, len(y), d["cls_opt"].shape[0]))
        print("| prompt | method | acc %% | ECE %% (T=%.3f) | ECE %% (T fit on examples) | T fit |%s" %
              (T_MP, (" MAE (T=%.3f) |" % T_MP) if sc else ""))
        print("|---|---|---|---|---|---|%s" % ("---|" if sc else ""))
        for P in ("cls", "search", "sim"):
            ms, sy = methods(d, P)
            for meth, (s, s_shot) in ms.items():
                r = metrics(softmax(s, T_MP), y, sc)
                if s_shot is not None:
                    T = fit_T(s_shot, sy)
                    r2 = metrics(softmax(s, T), y, sc)
                    e2, Ts = "%.1f" % r2["ece"], "%.3f" % T
                else:
                    r2, e2, Ts = r, "-", "-"
                print("| %s | %s | %.1f | %.1f | %s | %s |%s" % (P, meth, r["acc"], r["ece"], e2, Ts,
                      (" %.2f |" % r["mae"]) if sc else ""))
        print("embedding per context: %.1f ms median, %.0f tokens median (cls prompt)" %
              (np.median(d["cls_ms"]), np.median(d["cls_tok"])))
        if d1 and os.path.exists(os.path.join(d1, name + ".npz")):
            e = np.load(os.path.join(d1, name + ".npz"))
            n = len(e["y"])
            r = metrics(e["probs"], e["y"], sc)
            print("d1-omni (%d samples): acc %.1f%%, ECE %.1f%%%s, %.1f ms median, %.0f prompt tokens median" %
                  (n, r["acc"], r["ece"], (", MAE %.2f" % r["mae"]) if sc else "", np.median(e["ms"]),
                   np.median(e["tok"])))
            # embedding on the same first n samples, best zero-shot setting, for a like-for-like line
            ms, _ = methods(d, "cls")
            s = ms["zero-shot, whitened, prior"][0][:n]
            r = metrics(softmax(s, T_MP), y[:n], sc)
            print("EmbeddingGemma 2 on the same %d (cls, whitened, prior): acc %.1f%%" % (n, r["acc"]))


if __name__ == "__main__":
    main()
