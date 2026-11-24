"""Agreement with the Pattern Matcher, on every design.

V5 already turned these caps upright (Pattern Matcher + Rotate). Each one is turned by a known random angle
(0-360) and shifted (+-2 % of the image), and every method has to find the way back. A method's deviation is
how far its answer is from the Pattern Matcher's upright (after removing the method's constant offset, i.e.
its view of how the reference cap itself is tilted).

Where the Pattern Matcher itself may be wrong: caps where at least 3 methods agree with each other (within 1 deg)
but are more than 2 deg away from the Pattern Matcher's upright.

The 5 taught caps (first 5 good caps) are left out of the test. Taught/reference cap: first good cap.
usage: python metal.py jager|bear|text|man|plastic
"""
import glob, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402
from exp import trot, FFTReg, train, predictor, dev  # noqa: E402
import kp  # noqa: E402
from kp import cv2, KP  # noqa: E402
from common import angdiff, load, ROT  # noqa: E402

BASE = r"C:/metal-cap-inference-model-exploration/data/printed-metalic-caps"
SETS = {"jager": BASE + "/print-jagermeister/ROTATED", "bear": BASE + "/print-bear-detailed",
        "text": BASE + "/print-text-custom-font", "man": BASE + "/print-man-blob"}


def to_t(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32) / 255).permute(2, 0, 1).contiguous().to(dev)


def to_np(t):
    return (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def stats(e):
    e = np.abs(np.asarray(e))
    return {"median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "max": float(e.max()),
            "gt2": int((e > 2).sum()), "gt10": int((e > 10).sum()), "n": int(len(e))}


def main(design):
    exp.calibrate()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    cv2.setNumThreads(4)
    if design == "plastic":
        files, ok = ROT, ROT
    else:
        files = sorted(glob.glob(SETS[design] + "/**/*.png", recursive=True))
        ok = [p for p in files if "/OK/" in p.replace(os.sep, "/")]
    imgs = {p: to_t(np.asarray(load(p))) for p in files}
    ref = imgs[ok[0]]
    taught = ok[:5]
    base = torch.stack([imgs[p] for p in taught])
    tests = {}
    for p in files:
        if p in taught:
            continue
        th = float(rng.uniform(0, 360)); sh = torch.tensor([rng.uniform(-0.04, 0.04, 2)], device=dev, dtype=torch.float32)
        tests[p] = (trot(imgs[p][None], torch.tensor([th], device=dev), shift=sh)[0], th)
    out = {"design": design, "n_test": len(tests), "n_good": len(ok), "methods": {}}
    dev_per_cap = {}
    print(f"{design}: {len(files)} V5-upright caps, {len(tests)} test caps", flush=True)

    def run(name, f, xs_np=False):
        d, t = [], []
        items = list(tests.items())
        for _, (x, _) in items[:3]:
            f(to_np(x) if xs_np else x)
        for p, (x, th) in items:
            inp = to_np(x) if xs_np else x
            torch.cuda.synchronize(); s = time.perf_counter()
            a = f(inp)
            t.append((time.perf_counter() - s) * 1e3)
            d.append(np.nan if a is None else angdiff(a, -th))     # perfect agreement with PM: a = -th
        d = np.array(d)
        off = np.nanmedian(d)
        dv = np.where(np.isnan(d), 180.0, (d - off + 180) % 360 - 180)
        dev_per_cap[name] = dict(zip(tests.keys(), dv.tolist()))
        st = stats(dv); st.update(ms_median=float(np.median(t)), ms_p99=float(np.percentile(t, 99)), offset=float(off), no_fit=int(np.isnan(d).sum()))
        out["methods"][name] = st
        print(f"  {name:20s} median {st['median']:5.2f} p95 {st['p95']:6.2f} max {st['max']:6.1f} >2deg {st['gt2']:3d} >10deg {st['gt10']:3d} no fit {st['no_fit']:3d} /{st['n']} | {st['ms_median']:5.2f} ms ({st['ms_p99']:5.2f} p99)", flush=True)

    with torch.no_grad():
        run("FFT (GPU)", FFTReg(ref, colour=False))
    refnp = to_np(ref)
    for label, name, n, make in (("ORB 256px", "ORB", 256, lambda: cv2.ORB_create(nfeatures=250)),
                                 ("AKAZE 185px", "AKAZE", 185, lambda: cv2.AKAZE_create()),
                                 ("BRISK 185px", "BRISK", 185, lambda: cv2.BRISK_create()),
                                 ("SIFT 185px", "SIFT", 185, lambda: cv2.SIFT_create(nfeatures=200))):
        bak = kp.METHODS[name]; kp.METHODS[name] = (make, bak[1], bak[2]); m = KP(name, refnp, n); kp.METHODS[name] = bak
        out.setdefault("ref_keypoints", {})[label] = 0 if m.rk is None else len(m.rk)

        def f(x, m=m):
            if m.rd is None:
                return None
            phi, inl, _ = m(x)
            return None if (phi is None or inl < 8) else (-phi) % 360
        try:
            phi, _, _ = m(to_np(trot(ref[None], torch.tensor([30.0], device=dev))[0]))
        except cv2.error:
            phi = None
        if phi is not None and phi < 0:   # sign check: a cap turned +30 deg must give a correction of -30
            f = (lambda g: (lambda x: None if g(x) is None else (-g(x)) % 360))(f)
        run(label, f, xs_np=True)

    for k in (5, 1):
        net, tt = train(base[:k])
        with torch.no_grad():
            run(f"CNN, {k} cap{'s' if k > 1 else ''}", predictor(net))
        out["methods"][f"CNN, {k} cap{'s' if k > 1 else ''}"]["train_s"] = tt

    # caps where >= 3 methods agree with each other but not with the Pattern Matcher
    suspects = []
    for p in tests:
        v = np.array([dev_per_cap[m][p] for m in dev_per_cap])
        best = None
        for c in v:
            grp = v[np.abs(v - c) <= 1.0]
            if len(grp) >= 3 and (best is None or len(grp) > len(best)):
                best = grp
        if best is not None and abs(np.median(best)) > 2:
            suspects.append((p, float(np.median(best)), int(len(best))))
    out["pm_suspects"] = suspects
    print(f"  caps where >=3 methods agree with each other but not with the Pattern Matcher: {len(suspects)}", flush=True)
    json.dump({"summary": out, "per_cap": dev_per_cap}, open(os.path.join(HERE, f"metal_{design}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
