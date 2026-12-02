"""Scores for image_run.py: breed (37 options) and cat or dog (yes/no), zero-shot and with example photos.

usage: python score_image.py PETS.npz
"""
import sys
import numpy as np
from score import norm, softmax, ece, fit_T, T_MP

d = np.load(sys.argv[1])
y, ycd, img, shots = d["y"], d["y_cd"], d["img"], d["shots"]
k = shots.shape[1]
sx = shots.reshape(-1, shots.shape[-1])
sy = np.repeat(np.arange(shots.shape[0]), k)

print("%d photos; %.0f ms median per photo (%.0f ms image encoder), %.0f tokens" %
      (len(y), np.median(d["ms"]), np.median(d["media_ms"]), np.median(d["tok"])))
print("| option text | method | breed acc %% | breed ECE %% (T=%.3f) | breed ECE %% (T fit) | cat/dog acc %% |" % T_MP)
print("|---|---|---|---|---|---|")
for s in ("raw", "query", "doc"):
    opt, ocd = d[s + "_opt"], d[s + "_opt_cd"]
    for meth, O, Ocd in (("zero-shot", opt, ocd),
                         ("zero-shot, whitened", norm(opt - opt.mean(0)), norm(ocd - ocd.mean(0)))):
        sc = img @ O.T
        T = fit_T(sx @ O.T, sy)
        p, p2 = softmax(sc, T_MP), softmax(sc, T)
        cd = ((img @ Ocd.T).argmax(1) == ycd).mean() * 100
        print("| %s | %s | %.1f | %.1f | %.1f | %.1f |" % (s, meth, (p.argmax(1) == y).mean() * 100,
              ece(p, y) * 100, ece(p2, y) * 100, cd))
proto = norm(shots.mean(1))
for s in ("raw", "query", "doc"):
    mix = norm(norm(d[s + "_opt"]) + proto)
    print("| %s | %d photos per breed + text | %.1f | | | |" % (s, k, ((img @ mix.T).argmax(1) == y).mean() * 100))
print("| - | %d photos per breed only | %.1f | | | |" % (k, ((img @ proto.T).argmax(1) == y).mean() * 100))
