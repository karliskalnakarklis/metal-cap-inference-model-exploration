"""Rotation of the colourful plastic cap from ONE (or a few) taught upright caps, on the GPU.

M1  FFT registration (Fourier-Mellin + phase correlation), gray and colour   - classical baseline
M2  'Rotation bank': CNN features of the taught cap at every 1 deg, nearest neighbour  - no training (PatchCore idea)
M3  Small CNN (ResNet-18, ImageNet weights) fine-tuned on augmented rotations of 1 or 5 caps

All methods return the correction angle (deg, PIL counter-clockwise) that turns the cap upright.
Judged against gt.json (exhaustive colour correlation, checked by eye).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
dev = "cuda"
torch.backends.cudnn.benchmark = True
GT = json.load(open(os.path.join(HERE, "gt.json")))
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
LOG = []


def log(s):
    print(s, flush=True); LOG.append(s)


def to_t(p):
    return torch.from_numpy(np.asarray(load(p), np.float32) / 255).permute(2, 0, 1).contiguous().to(dev)


def disc_t(n, frac=0.45):
    yy, xx = torch.meshgrid(torch.arange(n, device=dev) - (n - 1) / 2, torch.arange(n, device=dev) - (n - 1) / 2, indexing="ij")
    return (torch.hypot(xx, yy) < frac * n).float()


SGN = None


def trot(x, deg, size=None, shift=None, scale=None):
    """Rotate Bx3xHxW counter-clockwise by deg (like PIL), optional shift (normalised) and scale; output size x size."""
    B = x.shape[0]; size = size or x.shape[-1]
    th = deg * math.pi / 180
    c, s = torch.cos(th), torch.sin(th)
    sc = scale if scale is not None else torch.ones_like(c)
    tx = shift[:, 0] if shift is not None else torch.zeros_like(c)
    ty = shift[:, 1] if shift is not None else torch.zeros_like(c)
    A = torch.stack([torch.stack([c / sc, SGN * s / sc, tx], -1), torch.stack([-SGN * s / sc, c / sc, ty], -1)], 1)
    g = F.affine_grid(A, (B, 3, size, size), align_corners=False)
    return F.grid_sample(x, g, align_corners=False)


def calibrate():
    global SGN
    ref = to_t(REF)[None]
    pil = torch.from_numpy(np.asarray(rot(load(REF), 30), np.float32) / 255).permute(2, 0, 1).to(dev)
    best = None
    for sg in (1.0, -1.0):
        SGN = sg
        t = trot(ref, torch.tensor([30.0], device=dev))[0]
        err = (t - pil).abs().mean().item()
        if best is None or err < best[0]:
            best = (err, sg)
    SGN = best[1]


def prep(x, n):
    """Bx3xHxW -> masked, resized, ImageNet-normalised Bx3xnxn."""
    x = F.interpolate(x, size=(n, n), mode="bilinear", antialias=True, align_corners=False)
    return ((x - MEAN) / STD) * disc_t(n)


def timeit(fn, xs, reps=1):
    for x in xs[:5]:
        fn(x)
    torch.cuda.synchronize()
    ts = []
    for x in xs:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        fn(x)                                   # every fn returns a python float (host sync)
        ts.append((time.perf_counter() - t0) * 1e3)
    t = np.array(ts)
    return f"{np.median(t):.2f} ms median, {np.percentile(t, 99):.2f} p99"


def report(name, preds, files, t):
    e = np.array([abs(angdiff(preds[p], GT[p]["angle"])) for p in files])
    log(f"{name:46s} | median {np.median(e):5.2f}  mean {e.mean():6.2f}  max {e.max():6.1f} deg | >2deg {int((e > 2).sum()):2d}  >10deg {int((e > 10).sum()):2d} /{len(e)} | {t}")
    return e


# ---------------------------------------------------------------- M1: FFT registration
S, N_ANG, NR = 256, 512, 48


class FFTReg:
    def __init__(self, ref, colour):
        self.colour = colour
        yy, xx = torch.meshgrid(torch.arange(S, device=dev) - S / 2, torch.arange(S, device=dev) - S / 2, indexing="ij")
        rr = torch.hypot(xx, yy)
        w = torch.clamp((S * 0.47 - rr) / (S * 0.06), 0, 1)
        self.win = 0.5 - 0.5 * torch.cos(math.pi * w)
        self.hp = torch.clamp(rr / 100, 0, 1)
        ang = torch.arange(N_ANG, device=dev) * math.pi / N_ANG
        rad = torch.linspace(6, 100, NR, device=dev)
        self.pgrid = torch.stack([rad[:, None] * torch.cos(ang)[None] / (S / 2), rad[:, None] * torch.sin(ang)[None] / (S / 2)], -1)[None]
        self.rF, self.rP = self.spec(self.small(ref))

    def small(self, x):
        x = F.interpolate(x[None], size=(S, S), mode="bilinear", antialias=True, align_corners=False)[0]
        return x if self.colour else x.mean(0, keepdim=True)

    def spec(self, c):
        c = (c - c.mean((1, 2), keepdim=True)) * self.win
        Fc = torch.fft.fft2(c)
        m = torch.log1p(torch.fft.fftshift(Fc, dim=(-2, -1)).abs()) * self.hp
        p = F.grid_sample(m[:, None], self.pgrid.expand(m.shape[0], -1, -1, -1), align_corners=False)[:, 0]
        p = (p - p.mean(-1, keepdim=True)) / (p.std(-1, keepdim=True) + 1e-6)
        return Fc, torch.fft.rfft(p, dim=-1)

    def __call__(self, x):
        c = self.small(x)
        _, P = self.spec(c)
        corr = torch.fft.irfft((P * self.rP.conj()).sum((0, 1)), n=N_ANG)
        k = torch.argmax(corr)
        a = k.float() * 180.0 / N_ANG
        cand = torch.stack([a, a + 180.0])
        d = trot(c[None].expand(2, -1, -1, -1) if c.shape[0] == 3 else c.expand(2, -1, -1)[:, None].expand(2, 3, S, S), cand)
        d = d if self.colour else d[:, :1]
        d = (d - d.mean((2, 3), keepdim=True)) * self.win
        R = (torch.fft.fft2(d) * self.rF.conj()[None]).sum(1)
        r = torch.fft.ifft2(R / (R.abs() + 1e-3)).real.flatten(1).max(1).values
        return (cand[torch.argmax(r)] % 360).item()


# ---------------------------------------------------------------- backbones
def resnet18_l3():
    m = torchvision.models.resnet18()
    m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")))
    return torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3).eval().to(dev)


def wrn50_l3():
    m = torchvision.models.wide_resnet50_2()
    m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/wide_resnet50_2-95faca4d.pth")))
    return torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3).eval().to(dev)


# ---------------------------------------------------------------- M2: rotation bank (no training)
class RotBank:
    def __init__(self, net, refs, n=224, step=1.0, half=True):
        self.net, self.n, self.step, self.half = net.half() if half else net, n, step, half
        angs = torch.arange(0, 360, step, device=dev)
        feats = []
        with torch.no_grad():
            for r in refs:
                for chunk in angs.split(60):
                    feats.append(self.embed(trot(r[None].expand(len(chunk), -1, -1, -1), chunk)))
        self.bank = torch.cat(feats)                     # (len(refs)*A) x D
        self.nA = len(angs)

    def embed(self, x):
        x = prep(x, self.n)
        f = self.net(x.half() if self.half else x)
        f = F.avg_pool2d(f, 2).flatten(1).float()
        return F.normalize(f, dim=1)

    def __call__(self, x):
        s = (self.embed(x[None]) @ self.bank.T)[0].view(-1, self.nA).max(0).values   # best over taught caps
        k = int(torch.argmax(s))
        a, b, c = s[k - 1].item(), s[k].item(), s[(k + 1) % self.nA].item()
        den = a - 2 * b + c
        sub = 0.5 * (a - c) / den if den != 0 else 0.0
        return (-(k + sub) * self.step) % 360          # bank angle = how far the cap is turned; correction = minus it


# ---------------------------------------------------------------- M3: trained CNN
NB = 360


class AngleNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")))
        m.fc = torch.nn.Linear(512, NB)
        self.m = m

    def forward(self, x):
        return self.m(x)


def augment(base, B, n):
    """Random rotation (0-360), shift, scale, colour/lighting jitter, blur, noise of the taught upright caps."""
    idx = torch.randint(len(base), (B,), device=dev)
    theta = torch.rand(B, device=dev) * 360
    shift = (torch.rand(B, 2, device=dev) - 0.5) * 0.08
    scale = 1 + (torch.rand(B, device=dev) - 0.5) * 0.08
    x = trot(base[idx], theta, size=n, shift=shift, scale=scale)
    x = x * (0.7 + 0.6 * torch.rand(B, 1, 1, 1, device=dev)) * (0.9 + 0.2 * torch.rand(B, 3, 1, 1, device=dev))
    x = x + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.2
    blur = torch.rand(B, device=dev) < 0.3
    if blur.any():
        x[blur] = F.avg_pool2d(x[blur], 3, 1, 1)
    x = x + torch.randn_like(x) * 0.02 * torch.rand(B, 1, 1, 1, device=dev)
    x = ((x.clamp(0, 1) - MEAN) / STD) * disc_t(n)
    corr = (-theta) % 360                               # target: correction angle
    return x, corr


def train(base, n=224, steps=1500, B=64):
    net = AngleNet().to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    bins = torch.arange(NB, device=dev).float()
    t0 = time.time()
    for it in range(steps):
        with torch.no_grad():
            x, corr = augment(base, B, n)
            d = torch.remainder(bins[None] - corr[:, None] + 180, 360) - 180      # circular distance to each bin
            tgt = torch.exp(-0.5 * (d / 2.0) ** 2); tgt = tgt / tgt.sum(1, keepdim=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = -(tgt * F.log_softmax(net(x).float(), 1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    torch.cuda.synchronize()
    return net.eval(), time.time() - t0


def predictor(net, n=224, half=True):
    net = net.half() if half else net
    bins = torch.arange(NB, device=dev).float()

    def f(x):
        z = prep(x[None], n)
        p = F.softmax(net(z.half() if half else z).float(), 1)[0]
        k = torch.argmax(p)
        d = torch.remainder(bins - bins[k] + 180, 360) - 180
        w = p * (d.abs() <= 6)
        return ((bins[k] + (w * d).sum() / w.sum()) % 360).item()     # circular soft-argmax around the peak
    return f


def main():
    calibrate()
    torch.manual_seed(0)
    raw = {p: to_t(p) for p in RAW}
    rotd = {p: to_t(p) for p in ROT[1:]}            # exclude the taught cap itself
    refs1 = [to_t(REF)]
    refs5 = [to_t(p) for p in ROT[:5]]
    tests = [("raw", list(raw), raw), ("upright", list(rotd), rotd)]
    log(f"Taught cap: {os.path.basename(REF)}; test: {len(raw)} raw caps (random angles), {len(rotd)} V5-upright caps")
    log(f"GPU: {torch.cuda.get_device_name()}")

    with torch.no_grad():
        for colour in (False, True):
            m = FFTReg(refs1[0], colour)
            for name, files, d in tests:
                preds = {p: m(d[p]) for p in files}
                report(f"M1 FFT registration, {'colour' if colour else 'gray'}, 1 cap [{name}]", preds, files, timeit(lambda x: m(x), list(d.values())))

        for bname, net, n in (("ResNet-18 layer3", resnet18_l3(), 224), ("WideResNet-50 layer3 (PatchCore net)", wrn50_l3(), 224)):
            for k, refs in (("1 cap", refs1), ("5 caps", refs5)):
                rb = RotBank(net, refs, n=n)
                for name, files, d in tests:
                    if name == "upright" and k == "5 caps":
                        files = [p for p in files if p not in ROT[:5]]
                    preds = {p: rb(d[p]) for p in files}
                    report(f"M2 rotation bank, {bname}, {k} [{name}]", preds, files, timeit(lambda x: rb(x), [d[p] for p in files]))
            del net; torch.cuda.empty_cache()

    for k, refs in (("1 cap", refs1), ("5 caps", refs5)):
        base = torch.stack(refs)
        net, tt = train(base)
        log(f"M3 trained ResNet-18 on {k}: training {tt:.0f} s (1500 steps x 64 augmented images)")
        f = predictor(net)
        with torch.no_grad():
            for name, files, d in tests:
                if name == "upright" and k == "5 caps":
                    files = [p for p in files if p not in ROT[:5]]
                preds = {p: f(d[p]) for p in files}
                report(f"M3 trained ResNet-18, {k} [{name}]", preds, files, timeit(f, [d[p] for p in files]))
        torch.save(net.state_dict(), os.path.join(HERE, f"anglenet_{k.replace(' ', '')}.pt"))

    open(os.path.join(HERE, "exp_results.txt"), "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
