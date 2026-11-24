"""Keypoint methods (OpenCV, Apache-2.0): SIFT, ORB, AKAZE, BRISK.
Taught from one upright cap: its keypoints are stored once. For each cap: detect + describe, match to the taught
keypoints, fit rotation + shift + uniform scale with RANSAC, read the angle. CPU, as OpenCV runs.
Also runs the same hard cases as stress.py."""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pylibs"))
import cv2  # noqa: E402
sys.path.insert(0, HERE)
from common import *  # noqa: E402,F401

GT = json.load(open(os.path.join(HERE, "gt.json")))
LOG = []


def log(s):
    print(s, flush=True); LOG.append(s)


def gray(rgb, n):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA) if n != g.shape[0] else g


METHODS = {
    "SIFT": (lambda: cv2.SIFT_create(nfeatures=1000), cv2.NORM_L2, 0.75),
    "ORB": (lambda: cv2.ORB_create(nfeatures=1500), cv2.NORM_HAMMING, 0.8),
    "AKAZE": (lambda: cv2.AKAZE_create(), cv2.NORM_HAMMING, 0.8),
    "BRISK": (lambda: cv2.BRISK_create(), cv2.NORM_HAMMING, 0.8),
}


class KP:
    def __init__(self, name, ref_rgb, n):
        make, norm, self.ratio = METHODS[name]
        self.det, self.n = make(), n
        self.mask = (disc(n, 0.47) * 255).astype(np.uint8)
        self.matcher = cv2.BFMatcher(norm)
        self.rk, self.rd = self.det.detectAndCompute(gray(ref_rgb, n), self.mask)

    def __call__(self, rgb):
        """Returns (angle phi from the fitted transform in deg, inliers, keypoints found)."""
        k, d = self.det.detectAndCompute(gray(rgb, self.n), self.mask)
        if d is None or len(k) < 4:
            return None, 0, len(k)
        good = [m for m, *rest in self.matcher.knnMatch(d, self.rd, k=2) if len(rest) == 1 and m.distance < self.ratio * rest[0].distance]
        if len(good) < 4:
            return None, len(good), len(k)
        src = np.float32([k[m.queryIdx].pt for m in good]); dst = np.float32([self.rk[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0 * self.n / 741 + 1.0)
        if M is None:
            return None, 0, len(k)
        return math.degrees(math.atan2(M[1, 0], M[0, 0])), int(inl.sum()), len(k)


def rgb_np(p):
    return np.asarray(load(p))


def main():
    cv2.setNumThreads(4)
    ref = rgb_np(REF)
    raw = {p: rgb_np(p) for p in RAW}
    upr = {p: rgb_np(p) for p in ROT[1:]}
    # sign of the angle: turn the taught cap by +30 deg (PIL, counter-clockwise); its correction is -30
    synth = np.asarray(rot(load(REF), 30))
    log(f"OpenCV {cv2.__version__}, {cv2.getNumThreads()} threads; taught cap {os.path.basename(REF)}")
    results = {}
    for name in METHODS:
        for n in (370, 741):
            m = KP(name, ref, n)
            phi, _, _ = m(synth)
            sgn = -30.0 / phi if phi else 1.0
            sgn = 1.0 if sgn > 0 else -1.0
            for tname, data in (("raw", raw), ("upright", upr)):
                for x in list(data.values())[:3]:
                    m(x)  # warm-up
                errs, ts, inls, nks, fails = [], [], [], [], 0
                for p, x in data.items():
                    t0 = time.perf_counter(); phi, inl, nk = m(x); ts.append((time.perf_counter() - t0) * 1e3)
                    if phi is None or inl < 8:
                        fails += 1; errs.append(180.0)
                    else:
                        errs.append(abs(angdiff((sgn * phi) % 360, GT[p]["angle"])))
                    inls.append(inl); nks.append(nk)
                e, t = np.array(errs), np.array(ts)
                results[(name, n, tname)] = (e, t)
                log(f"{name:5s} {n:3d}px [{tname:7s}] | median {np.median(e):5.2f}  mean {e.mean():6.2f}  max {e.max():6.1f} deg | >2deg {int((e > 2).sum()):2d}  >10deg {int((e > 10).sum()):2d}  no fit {fails} /{len(e)} "
                    f"| {np.median(t):6.2f} ms median, {np.percentile(t, 99):6.2f} p99, {t.max():6.2f} max | keypoints {int(np.median(nks))}, inliers min {min(inls)} median {int(np.median(inls))}")
    open(os.path.join(HERE, "kp_results.txt"), "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
