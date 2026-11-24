"""Does better rotation give better defect detection? PatchCore as the judge of each rotation method.

For one design: every V5-upright cap (good and defective) is turned by a random angle (0-360). Each method turns it
back. PatchCore (the repo's implementation, 641 px, Wide-ResNet-50, 5 % coreset) then builds its bank from 10 good
caps aligned by that same method and scores all other caps -> AUROC. Averaged over 3 random bank splits.

Conditions:
  Pattern Matcher (V5)  - the exact undo of the turn, i.e. V5's own upright
  no rotation           - the turned caps as they are (lower bound)
  FFT, ORB, AKAZE, BRISK, SIFT, CNN 5 caps, CNN 1 cap - the method's angle; no answer = left unrotated
The 5 caps taught to the rotation methods (first 5 good caps) are left out of bank and test.
usage: python pc_eval.py jager|bear|text|man
"""
import glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402
from exp import trot, FFTReg, train, predictor, dev  # noqa: E402
import kp  # noqa: E402
from kp import cv2, KP  # noqa: E402
from metal import SETS, to_np  # noqa: E402
from common import angdiff, load  # noqa: E402
sys.path.insert(0, r"C:/metal-cap-inference-model-exploration/src/common")
import patchcore as pcm  # noqa: E402

N_BANK, SPLITS, SIZE = 10, 3, 641


def auroc(scores, labels):
    s, y = np.asarray(scores), np.asarray(labels)
    r = np.argsort(np.argsort(s)) + 1.0
    for v in np.unique(s):                       # average ranks for ties
        m = s == v; r[m] = r[m].mean()
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main(design):
    exp.calibrate(); cv2.setNumThreads(4)
    torch.manual_seed(0); rng = np.random.default_rng(42)
    files = sorted(glob.glob(SETS[design] + "/**/*.png", recursive=True))
    ok = [p for p in files if "/OK/" in p.replace(os.sep, "/")]
    taught = ok[:5]
    files = [p for p in files if p not in taught]
    label = {p: int("/NOK/" in p.replace(os.sep, "/")) for p in files}
    pool = [p for p in files if not label[p]]
    load_t = lambda p: torch.from_numpy(np.asarray(load(p), np.float32) / 255).permute(2, 0, 1).contiguous().to(dev)
    ref = load_t(ok[0]); base = torch.stack([load_t(p) for p in taught])
    theta = {p: float(rng.uniform(0, 360)) for p in files}
    turned = {}
    for p in files:
        turned[p] = trot(load_t(p)[None], torch.tensor([theta[p]], device=dev))[0].half()
    print(f"{design}: {len(files)} caps ({sum(label.values())} defective), turned", flush=True)

    # ---- angles of every method on every turned cap
    angles = {"Pattern Matcher (V5)": {p: -theta[p] for p in files}, "no rotation": {p: 0.0 for p in files}}
    with torch.no_grad():
        f = FFTReg(ref, colour=False); angles["FFT"] = {p: f(turned[p].float()) for p in files}
    refnp = to_np(ref)
    for name, n, make in (("ORB", 256, lambda: cv2.ORB_create(nfeatures=250)), ("AKAZE", 185, lambda: cv2.AKAZE_create()),
                          ("BRISK", 185, lambda: cv2.BRISK_create()), ("SIFT", 185, lambda: cv2.SIFT_create(nfeatures=200))):
        bak = kp.METHODS[name]; kp.METHODS[name] = (make, bak[1], bak[2]); m = KP(name, refnp, n); kp.METHODS[name] = bak
        try:
            phi, _, _ = m(to_np(trot(ref[None], torch.tensor([30.0], device=dev))[0]))
        except cv2.error:
            phi = None
        sg = 1.0 if (phi is not None and phi < 0) else -1.0
        a = {}
        for p in files:
            if m.rd is None:
                a[p] = None; continue
            ph, inl, _ = m(to_np(turned[p].float()))
            a[p] = None if (ph is None or inl < 8) else (sg * ph) % 360
        angles[name] = a
    for k in (5, 1):
        net, _ = train(base[:k]); fpred = predictor(net)
        with torch.no_grad():
            angles[f"CNN, {k} cap{'s' if k > 1 else ''}"] = {p: fpred(turned[p].float()) for p in files}
        del net; torch.cuda.empty_cache()
    print(f"  angles done", flush=True)

    # ---- rotation error vs V5 upright (constant offset of each method removed)
    rot_err = {}
    for name, a in angles.items():
        d = np.array([np.nan if a[p] is None else angdiff(a[p], -theta[p]) for p in files])
        off = np.nanmedian(d) if name not in ("no rotation",) else 0.0
        e = np.where(np.isnan(d), np.nan, np.abs((d - off + 180) % 360 - 180))
        rot_err[name] = dict(median=float(np.nanmedian(e)), no_answer=int(np.isnan(e).sum()),
                             off2=int(np.nansum(e > 2)), wrong=int(np.nansum(e > 10)))

    # ---- PatchCore on the caps aligned by each method
    model = pcm.PatchCore({"coreset_ratio": 0.05, "img_size": SIZE})
    mean, std = pcm.MEAN, pcm.STD

    def aligned(name, ps):
        a = angles[name]
        x = torch.stack([turned[p] for p in ps]).float()
        ang = torch.tensor([0.0 if a[p] is None else a[p] for p in ps], device=dev)
        x = trot(x, ang)
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=x.shape[-1] > SIZE)
        return ((x.clamp(0, 1) - mean) / std)

    results = {}
    splits = [list(np.random.default_rng(s).choice(len(pool), N_BANK, replace=False)) for s in range(SPLITS)]
    for name in angles:
        aucs = []
        for sp in splits:
            bank_files = [pool[i] for i in sp]
            test = [p for p in files if p not in bank_files]
            torch.manual_seed(0)
            tiles = []
            for i in range(0, N_BANK, 5):
                fp = model.describe_tiles(aligned(name, bank_files[i:i + 5]))
                tiles.append(fp.permute(0, 2, 3, 1).reshape(-1, fp.shape[1]).float())
            model.set_bank(pcm.select_coreset(torch.cat(tiles), 0.05))
            raw = []
            with torch.no_grad():
                for i in range(0, len(test), 4):
                    fp = model.describe_tiles(aligned(name, test[i:i + 4]))
                    N, C, H, W = fp.shape
                    t = fp.permute(0, 2, 3, 1).reshape(N, H * W, C)
                    raw.append(pcm.nearest_distance_short(t, model.bank, *model.short).view(N, H, W).cpu())
            scores = pcm.cap_distances(torch.cat(raw).numpy(), model.config)
            aucs.append(auroc(scores, [label[p] for p in test]))
        results[name] = dict(auroc=float(np.mean(aucs)), auroc_splits=aucs, **rot_err[name])
        r = results[name]
        print(f"  {name:22s} AUROC {r['auroc']:.3f} ({' '.join(f'{v:.3f}' for v in aucs)}) | rotation: median {r['median']:6.2f} deg, >2deg {r['off2']:3d}, wrong way {r['wrong']:3d}, no answer {r['no_answer']:3d} / {len(files)}", flush=True)
    json.dump({"design": design, "n": len(files), "n_defective": sum(label.values()), "results": results},
              open(os.path.join(HERE, f"pc_{design}.json"), "w"), indent=1)


if __name__ == "__main__":
    t0 = time.time(); main(sys.argv[1]); print(f"  {time.time() - t0:.0f} s", flush=True)
