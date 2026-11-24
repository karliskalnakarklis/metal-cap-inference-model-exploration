"""CNN rotation bank (Wide-ResNet-50 layer3, taught from 1 cap, no training) on one metal design:
1. rotation test on exactly the same test caps as metal.py, scored like loo.py (against the largest group of
   the other methods that agree within 2 deg on that cap; the bank itself does not vote);
2. PatchCore check on exactly the same turned caps and bank splits as pc_eval.py.
usage: python bank_eval.py jager|bear|text|man
"""
import glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402
from exp import trot, RotBank, wrn50_l3, dev  # noqa: E402
from metal import SETS, to_t  # noqa: E402
from common import angdiff, load  # noqa: E402
from pc_eval import auroc, N_BANK, SPLITS, SIZE  # noqa: E402
import pc_eval  # noqa: E402
pcm = pc_eval.pcm
VOTERS = ["Pattern Matcher", "FFT (GPU)", "ORB 256px", "AKAZE 185px", "BRISK 185px", "SIFT 185px", "CNN, 5 caps"]


def ad(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def main(design):
    exp.calibrate()
    files = sorted(glob.glob(SETS[design] + "/**/*.png", recursive=True))
    ok = [p for p in files if "/OK/" in p.replace(os.sep, "/")]
    taught = ok[:5]
    imgs = {p: to_t(np.asarray(load(p))) for p in files}
    ref = imgs[ok[0]]
    with torch.no_grad():
        rb = RotBank(wrn50_l3(), [ref], n=224)

    # ---- 1. rotation test, same caps/angles as metal.py
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tests = {}
    for p in files:
        if p in taught:
            continue
        th = float(rng.uniform(0, 360)); sh = torch.tensor(np.array([rng.uniform(-0.04, 0.04, 2)]), device=dev, dtype=torch.float32)
        tests[p] = (trot(imgs[p][None], torch.tensor([th], device=dev), shift=sh)[0], th)
    d, t = [], []
    with torch.no_grad():
        for p, (x, th) in tests.items():
            torch.cuda.synchronize(); s = time.perf_counter()
            a = rb(x)
            torch.cuda.synchronize(); t.append((time.perf_counter() - s) * 1e3)
            d.append(angdiff(a, -th))
    d = np.array(d); dv = ad(d - np.median(d))
    pc = json.load(open(os.path.join(HERE, f"metal_{design}.json")))["per_cap"]
    errs, und = [], 0
    for p, v in zip(tests, dv):
        ans = {"Pattern Matcher": 0.0}
        for m in VOTERS[1:]:
            if abs(pc[m][p]) != 180.0:
                ans[m] = pc[m][p]
        others = list(ans.values())
        groups = [[x for x in others if abs(ad(x - c)) <= 2.0] for c in others]
        big = max(len(g) for g in groups)
        refs = {round(float(np.median(ad(np.array(g) - g[0])) + g[0]), 1) for g in groups if len(g) == big}
        if big < 2 or max(abs(ad(a - b)) for a in refs for b in refs) > 2:
            und += 1; continue
        errs.append(float(abs(ad(v - sorted(refs)[0]))))
    e = np.array(errs)
    rot = dict(median=float(np.median(e)), p95=float(np.percentile(e, 95)), max=float(e.max()),
               off2_10=int(((e > 2) & (e <= 10)).sum()), wrong=int((e > 10).sum()), undecided=und, n=len(tests),
               ms_median=float(np.median(t[3:])), ms_p99=float(np.percentile(t[3:], 99)))
    print(f"{design}: rotation bank | median {rot['median']:.2f} p95 {rot['p95']:.2f} max {rot['max']:.1f} | 2-10deg {rot['off2_10']} | >10deg {rot['wrong']} | undecided {und} /{len(tests)} | {rot['ms_median']:.2f} ms", flush=True)

    # ---- 2. PatchCore check, same turned caps and splits as pc_eval.py
    rng = np.random.default_rng(42)
    pfiles = [p for p in files if p not in taught]
    label = {p: int("/NOK/" in p.replace(os.sep, "/")) for p in pfiles}
    pool = [p for p in pfiles if not label[p]]
    theta = {p: float(rng.uniform(0, 360)) for p in pfiles}
    turned = {p: trot(imgs[p][None], torch.tensor([theta[p]], device=dev))[0].half() for p in pfiles}
    with torch.no_grad():
        ang = {p: rb(turned[p].float()) for p in pfiles}
    dd = np.array([angdiff(ang[p], -theta[p]) for p in pfiles]); dd = np.abs(ad(dd - np.median(dd)))
    model = pcm.PatchCore({"coreset_ratio": 0.05, "img_size": SIZE})

    def aligned(ps):
        x = torch.stack([turned[p] for p in ps]).float()
        x = trot(x, torch.tensor([ang[p] for p in ps], device=dev))
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=x.shape[-1] > SIZE)
        return (x.clamp(0, 1) - pcm.MEAN) / pcm.STD
    aucs = []
    for s in range(SPLITS):
        bank_files = [pool[i] for i in np.random.default_rng(s).choice(len(pool), N_BANK, replace=False)]
        test = [p for p in pfiles if p not in bank_files]
        torch.manual_seed(0)
        tiles = []
        for i in range(0, N_BANK, 5):
            fp = model.describe_tiles(aligned(bank_files[i:i + 5]))
            tiles.append(fp.permute(0, 2, 3, 1).reshape(-1, fp.shape[1]).float())
        model.set_bank(pcm.select_coreset(torch.cat(tiles), 0.05))
        raw = []
        with torch.no_grad():
            for i in range(0, len(test), 4):
                fp = model.describe_tiles(aligned(test[i:i + 4]))
                N, C, H, W = fp.shape
                raw.append(pcm.nearest_distance_short(fp.permute(0, 2, 3, 1).reshape(N, H * W, C), model.bank, *model.short).view(N, H, W).cpu())
        aucs.append(auroc(pcm.cap_distances(torch.cat(raw).numpy(), model.config), [label[p] for p in test]))
    print(f"{design}: rotation bank PatchCore AUROC {np.mean(aucs):.3f} ({' '.join(f'{a:.3f}' for a in aucs)}) | in this run >2deg {(dd > 2).sum()}, >10deg {(dd > 10).sum()}", flush=True)
    json.dump({"design": design, "rotation": rot, "auroc": float(np.mean(aucs)), "auroc_splits": aucs},
              open(os.path.join(HERE, f"bank_{design}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
