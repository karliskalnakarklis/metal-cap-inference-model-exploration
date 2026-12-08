"""FFT registration (FFTReg in src/rotation/exp.py, gray) rebuilt from MatMul, Gather and element-wise ops, so that every
node of the exported ONNX runs on the GPU: no DFT, GridSample or Resize node. Same steps and constants as FFTReg,
except step 5, which checks all four quarter turns:

  1. both images to gray, resized to 256 px (antialiased bilinear, one matrix per axis)
  2. mean removed, round window, 2-D FFT (DFT matrices)
  3. log magnitude, high-pass, sampled on 48 radii x 512 angles over half a turn (fixed bilinear Gather)
  4. every radius normalised; circular correlation over the angle with the reference (rFFT / irFFT as matrices)
     -> the angle, modulo 180 deg
  5. the cap turned by that angle + 0, 90, 180 and 270 deg (bilinear Gather); phase correlation of each with
     the reference -> the quarter turn with the highest peak

Inputs  images, reference   float32 [1, 3, 320, 320], RGB 0-1, as V5 sends them
Output  result              float32 [1, 1, 3]: angle (deg, 0-360, counter-clockwise, as the Pattern Matcher's ANGLE),
                            score (phase-correlation peak of that quarter turn), score of the next best quarter turn
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

S, N_ANG, NR = 256, 512, 48   # FFT size, angles over half a turn, radii (as FFTReg)
SGN = -1.0                    # exp.trot's sign after calibrate(): + turns counter-clockwise, as PIL


def resize_matrix(n_in, n_out=S):
    """[n_out, n_in]: F.interpolate(bilinear, antialias=True, align_corners=False) along one axis, as a matrix."""
    eye = torch.eye(n_in)[None, None]
    return F.interpolate(eye, size=(n_out, n_in), mode="bilinear", antialias=True, align_corners=False)[0, 0]


def constants(in_size):
    """Every fixed matrix and table of the graph, float32 / int64 numpy arrays."""
    c = {}
    r = resize_matrix(in_size).numpy()
    c["resize_l"], c["resize_r"] = r, r.T.copy()

    yy, xx = np.meshgrid(np.arange(S) - S / 2, np.arange(S) - S / 2, indexing="ij")
    rr = np.hypot(xx, yy)
    w = np.clip((S * 0.47 - rr) / (S * 0.06), 0, 1)
    c["window"] = 0.5 - 0.5 * np.cos(np.pi * w)
    c["highpass"] = np.fft.fftshift(np.clip(rr / 100, 0, 1))      # in the unshifted layout of the FFT

    kn = np.outer(np.arange(S), np.arange(S)) % S                  # DFT matrix W = C - iS (symmetric)
    c["dft_cos"], c["dft_sin"] = np.cos(2 * np.pi * kn / S), np.sin(2 * np.pi * kn / S)

    # polar samples of the centred spectrum, as F.grid_sample(align_corners=False); fftshift folded into the indices
    ang = np.arange(N_ANG) * np.pi / N_ANG
    rad = np.linspace(6, 100, NR)
    gx = (rad[:, None] * np.cos(ang)[None] / (S / 2)).ravel()
    gy = (rad[:, None] * np.sin(ang)[None] / (S / 2)).ravel()
    ix, iy = ((gx + 1) * S - 1) / 2, ((gy + 1) * S - 1) / 2
    x0, y0 = np.floor(ix), np.floor(iy)
    wx, wy = ix - x0, iy - y0
    unshift = (np.arange(S) + S // 2) % S
    idx, wgt = [], []
    for dy, fy in ((0, 1 - wy), (1, wy)):
        for dx, fx in ((0, 1 - wx), (1, wx)):
            idx.append(unshift[(y0 + dy).astype(int)] * S + unshift[(x0 + dx).astype(int)])
            wgt.append(fy * fx)
    idx = np.stack(idx)                                                  # [4 neighbours, NR * N_ANG]
    c["polar_idx"] = np.stack([idx, idx + S * S], 1).astype(np.int64)    # [4, 2 images, NR * N_ANG]
    c["polar_w"] = np.stack(wgt)[:, None]

    nk = np.outer(np.arange(N_ANG), np.arange(N_ANG // 2 + 1)) % N_ANG   # rFFT over the angle: [512, 257]
    c["rfft_cos"], c["rfft_sin"] = np.cos(2 * np.pi * nk / N_ANG), -np.sin(2 * np.pi * nk / N_ANG)
    ck = np.full(N_ANG // 2 + 1, 2.0)
    ck[0] = ck[-1] = 1.0                                                 # irFFT: [257, 512]
    c["irfft_cos"] = ck[:, None] * np.cos(2 * np.pi * nk.T / N_ANG) / N_ANG
    c["irfft_sin"] = -ck[:, None] * np.sin(2 * np.pi * nk.T / N_ANG) / N_ANG

    # turning the cap, as exp.trot (F.affine_grid + F.grid_sample, align_corners=False, zeros outside): for every
    # candidate k (angle a = k * 180 / 512 and a + 180) the 2 x 2 matrix from output to input pixel offsets
    a = np.arange(N_ANG) * np.pi / N_ANG
    turn = np.zeros((N_ANG, 2, 2, 2))
    for h, sign in enumerate((1.0, -1.0)):                               # a + 180 deg: cos and sin change sign
        cs, sn = sign * np.cos(a), sign * np.sin(a)
        turn[:, h] = np.stack([np.stack([cs, SGN * sn], -1), np.stack([-SGN * sn, cs], -1)], -2)
    c["turn"] = turn
    g = ((2 * np.arange(S) + 1) / S - 1) * S / 2                         # affine_grid's grid, in pixels from the centre
    gy, gx = np.meshgrid(g, g, indexing="ij")
    c["grid"] = np.stack([gx.ravel(), gy.ravel()])                       # [2, S * S]
    c["corner"] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float64).reshape(4, 1, 2, 1)
    deg = np.arange(N_ANG) * 180.0 / N_ANG                               # the answer for every candidate:
    corr = np.stack([deg, deg + 180.0], -1)                              # the turn that makes the cap upright,
    c["answer"] = np.where(corr > 0, 360.0 - corr, 0.0)                  # given as the cap's own angle
    return {k: (v if v.dtype == np.int64 else v.astype(np.float32)) for k, v in c.items()}


class FFTRotation(nn.Module):
    def __init__(self, in_size=320):
        super().__init__()
        for name, value in constants(in_size).items():
            self.register_buffer(name, torch.from_numpy(value))

    def fft2(self, z):
        """2-D DFT of real [..., S, S] -> (real, imag)."""
        a = self.dft_cos @ z
        b = -(self.dft_sin @ z)
        return a @ self.dft_cos + b @ self.dft_sin, b @ self.dft_cos - a @ self.dft_sin

    def ifft2_real(self, qr, qi):
        """Real part of the inverse 2-D DFT of (qr + i qi)."""
        g = self.dft_cos @ qr - self.dft_sin @ qi
        h = self.dft_cos @ qi + self.dft_sin @ qr
        return (g @ self.dft_cos - h @ self.dft_sin) / (S * S)

    def turned(self, img, k):
        """img [S, S] turned counter-clockwise by candidate k's two angles -> [2, S, S], as exp.trot: bilinear, zeros
        outside (the image gets a 1 px black border, and every sample outside the image lands on it)."""
        p = self.turn[k] @ self.grid + (S - 1) / 2                       # [2, 2, S*S]: input (x, y) of every pixel
        corners = torch.floor(p) + self.corner                           # [4, 2, 2, S*S]: the 4 neighbours
        f = 1 - torch.abs(corners - p)
        w = f[:, :, 0] * f[:, :, 1]                                      # bilinear weights [4, 2, S*S]
        c = torch.clamp(corners, -1, S) + 1
        i = (c[:, :, 0] + c[:, :, 1] * (S + 2)).to(torch.int64)          # index in the image padded by 1 px
        padded = F.pad(img, (1, 1, 1, 1)).reshape(-1)
        return (padded[i] * w).sum(0).reshape(2, S, S)

    def forward(self, images, reference):
        gray = torch.cat([images, reference], 0).mean(1)                 # [2, H, W]: cap, reference
        small = self.resize_l @ gray @ self.resize_r                     # [2, S, S]

        z = (small - small.mean((1, 2), keepdim=True)) * self.window
        fr, fi = self.fft2(z)
        mag = torch.log1p(torch.sqrt(fr * fr + fi * fi)) * self.highpass
        p = (mag.reshape(-1)[self.polar_idx] * self.polar_w).sum(0).reshape(2, NR, N_ANG)
        p = p - p.mean(-1, keepdim=True)
        p = p / (torch.sqrt((p * p).sum(-1, keepdim=True) / (N_ANG - 1)) + 1e-6)
        pr, pi = p @ self.rfft_cos, p @ self.rfft_sin                    # [2, NR, 257]
        xr = (pr[0] * pr[1] + pi[0] * pi[1]).sum(0)                      # sum over radii of cap * conj(reference)
        xi = (pi[0] * pr[1] - pr[0] * pi[1]).sum(0)
        corr = xr @ self.irfft_cos + xi @ self.irfft_sin                  # [512]
        k = torch.argmax(corr.reshape(1, N_ANG), 1)[0]                   # ArgMax on 2-D: TensorRT needs at least 2

        # All four quarter turns are candidates: a print whose main shape repeats every 90 deg (MUP's rounded square)
        # gives two equal peaks 90 deg apart, and the magnitude never tells a from a + 180 deg
        k2 = k + N_ANG // 2 - N_ANG * (k >= N_ANG // 2).to(torch.int64)  # a + 90 deg (no Mod: TensorRT)
        d = torch.cat([self.turned(small[0], k), self.turned(small[0], k2)], 0)   # a, a + 180, a + 90, a + 270
        answers = torch.cat([self.answer[k], self.answer[k2]])
        d = (d - d.mean((1, 2), keepdim=True)) * self.window
        dr, di = self.fft2(d)
        rr = dr * fr[1] + di * fi[1]                                     # D * conj(reference)
        ri = di * fr[1] - dr * fi[1]
        norm = torch.sqrt(rr * rr + ri * ri) + 1e-3                      # phase correlation, as FFTReg
        # highest peak of each candidate, in two steps of 256: one ReduceMax over 65536 values takes 3.4 ms on
        # ONNX Runtime's CUDA provider, two take 0.08 ms
        peak = torch.amax(torch.amax(self.ifft2_real(rr / norm, ri / norm), 2), 1)
        best = torch.argmax(peak.reshape(1, 4), 1)[0]
        others = torch.where(torch.arange(4, device=peak.device) == best, torch.full_like(peak, -1.0), peak)
        return torch.stack([answers[best], peak.max(), others.max()]).reshape(1, 1, 3)
