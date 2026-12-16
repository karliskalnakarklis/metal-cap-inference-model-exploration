"""FFT registration as one ONNX model that runs fully on the GPU.

This is FFTReg from src/rotation/exp.py rebuilt from simple ops. It only uses MatMul and Gather and element-wise ops.
There is no DFT or GridSample or Resize node. Those would not run on the GPU.

The idea has two parts.
  - The angle. The magnitude of an FFT does not change when the cap moves. It only turns when the cap turns.
    We sample it on a polar grid of radius and angle. Then a turn of the cap is just a shift along the angle axis.
    Correlating the cap with the reference finds that shift. This is called Fourier-Mellin registration.
    The magnitude looks the same after a half turn. So this step only gives the angle modulo 180 deg.
  - The right turn. We turn the cap back by each candidate angle. Then we phase-correlate it with the reference.
    A good match gives one sharp peak. The candidate with the highest peak wins.

Nothing is trained. Every matrix and table is fixed maths. They are built once in constants() and stored in the ONNX.
The reference is an input. That is why the same file works for every cap design.

The steps and constants are the same as FFTReg. Only step 5 is different. It checks all four quarter turns.

  1. Both images to gray. Resized to 256 px with one matrix per axis.
  2. Mean removed. Round window. 2-D FFT done with DFT matrices.
  3. Log magnitude with a high-pass. Sampled on 48 radii x 512 angles over half a turn.
  4. Every radius normalised. Correlation over the angle with the reference. This gives the angle modulo 180 deg.
  5. The cap turned by that angle + 0 90 180 and 270 deg. Each one phase-correlated with the reference.
     The highest peak decides.

Inputs  images and reference   float32 [1, 3, 320, 320]. RGB 0-1. Same as V5 sends them.
Output  result                 float32 [1, 1, 3]. Three values:
                               angle in deg from 0 to 360 counter-clockwise. Same as the Pattern Matcher's ANGLE.
                               score of the chosen quarter turn.
                               score of the next best quarter turn.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

S, N_ANG, NR = 256, 512, 48   # FFT size. Angles over half a turn. Radii. Same as FFTReg.
SGN = -1.0                    # Turn direction from exp.calibrate(). Plus means counter-clockwise like PIL.


def resize_matrix(n_in, n_out=S):
    """The bilinear resize of F.interpolate along one axis written as a matrix [n_out, n_in]."""
    eye = torch.eye(n_in)[None, None]
    return F.interpolate(eye, size=(n_out, n_in), mode="bilinear", antialias=True, align_corners=False)[0, 0]


def constants(in_size):
    """All fixed matrices and tables of the model as numpy arrays."""
    c = {}
    # Resize from 320 to 256. It is two matrix products: resize_l @ image @ resize_r.
    r = resize_matrix(in_size).numpy()
    c["resize_l"], c["resize_r"] = r, r.T.copy()

    yy, xx = np.meshgrid(np.arange(S) - S / 2, np.arange(S) - S / 2, indexing="ij")
    rr = np.hypot(xx, yy)
    # Round window. It is 1 inside the cap and fades to 0 at the edge.
    # Without it the square corners of the crop add false lines to the spectrum.
    w = np.clip((S * 0.47 - rr) / (S * 0.06), 0, 1)
    c["window"] = 0.5 - 0.5 * np.cos(np.pi * w)
    # High-pass. The lowest frequencies are the overall brightness and not the print. So we fade them out.
    c["highpass"] = np.fft.fftshift(np.clip(rr / 100, 0, 1))      # Shifted to match the layout of the FFT output.

    # The 2-D FFT as matrix products. FFT(z) = W @ z @ W.
    # ONNX MatMul has no complex numbers. So W is split into a cos matrix and a sin matrix.
    kn = np.outer(np.arange(S), np.arange(S)) % S
    c["dft_cos"], c["dft_sin"] = np.cos(2 * np.pi * kn / S), np.sin(2 * np.pi * kn / S)

    # Polar sampling of the spectrum. The sample points are always the same.
    # So each sample is a fixed mix of 4 neighbour pixels. We store their indices and weights.
    # In the model this is one Gather and a multiply-add. The fftshift is folded into the indices.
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

    # 1-D FFT and inverse FFT along the angle axis. Also as matrices. Used for the correlation in step 4.
    nk = np.outer(np.arange(N_ANG), np.arange(N_ANG // 2 + 1)) % N_ANG   # FFT over the angle [512, 257]
    c["rfft_cos"], c["rfft_sin"] = np.cos(2 * np.pi * nk / N_ANG), -np.sin(2 * np.pi * nk / N_ANG)
    ck = np.full(N_ANG // 2 + 1, 2.0)
    ck[0] = ck[-1] = 1.0                                                 # Inverse FFT [257, 512]
    c["irfft_cos"] = ck[:, None] * np.cos(2 * np.pi * nk.T / N_ANG) / N_ANG
    c["irfft_sin"] = -ck[:, None] * np.sin(2 * np.pi * nk.T / N_ANG) / N_ANG

    # Turning the cap. Same result as exp.trot.
    # Every candidate k has the angle a = k * 180 / 512 and also a + 180.
    # For each one we store the 2 x 2 matrix that maps an output pixel to its input pixel.
    a = np.arange(N_ANG) * np.pi / N_ANG
    turn = np.zeros((N_ANG, 2, 2, 2))
    for h, sign in enumerate((1.0, -1.0)):                               # a + 180 deg flips the sign of cos and sin.
        cs, sn = sign * np.cos(a), sign * np.sin(a)
        turn[:, h] = np.stack([np.stack([cs, SGN * sn], -1), np.stack([-SGN * sn, cs], -1)], -2)
    c["turn"] = turn
    g = ((2 * np.arange(S) + 1) / S - 1) * S / 2                         # Pixel positions from the centre.
    gy, gx = np.meshgrid(g, g, indexing="ij")
    c["grid"] = np.stack([gx.ravel(), gy.ravel()])                       # [2, S * S]
    c["corner"] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float64).reshape(4, 1, 2, 1)
    # The answer for every candidate. The turn that makes the cap upright is given as the cap's own angle.
    deg = np.arange(N_ANG) * 180.0 / N_ANG
    corr = np.stack([deg, deg + 180.0], -1)
    c["answer"] = np.where(corr > 0, 360.0 - corr, 0.0)
    return {k: (v if v.dtype == np.int64 else v.astype(np.float32)) for k, v in c.items()}


class FFTRotation(nn.Module):
    def __init__(self, in_size=320):
        super().__init__()
        for name, value in constants(in_size).items():
            self.register_buffer(name, torch.from_numpy(value))

    def fft2(self, z):
        """2-D FFT of a real image [..., S, S]. Returns the real part and the imaginary part."""
        a = self.dft_cos @ z
        b = -(self.dft_sin @ z)
        return a @ self.dft_cos + b @ self.dft_sin, b @ self.dft_cos - a @ self.dft_sin

    def ifft2_real(self, qr, qi):
        """Real part of the inverse 2-D FFT of qr + i qi."""
        g = self.dft_cos @ qr - self.dft_sin @ qi
        h = self.dft_cos @ qi + self.dft_sin @ qr
        return (g @ self.dft_cos - h @ self.dft_sin) / (S * S)

    # Turning an image by an angle that is only known at run time.
    # GridSample would do this but it does not run on the GPU.
    # So we work out the 4 neighbours and their weights here and read them with one Gather.
    def turned(self, img, k):
        """img [S, S] turned counter-clockwise by both angles of candidate k. Returns [2, S, S].
        Same as exp.trot. Pixels from outside the image are black."""
        p = self.turn[k] @ self.grid + (S - 1) / 2                       # [2, 2, S*S] input x and y of every pixel
        corners = torch.floor(p) + self.corner                           # [4, 2, 2, S*S] the 4 neighbours
        f = 1 - torch.abs(corners - p)
        w = f[:, :, 0] * f[:, :, 1]                                      # Bilinear weights [4, 2, S*S]
        c = torch.clamp(corners, -1, S) + 1
        i = (c[:, :, 0] + c[:, :, 1] * (S + 2)).to(torch.int64)          # Index in the image with a 1 px black border.
        padded = F.pad(img, (1, 1, 1, 1)).reshape(-1)
        return (padded[i] * w).sum(0).reshape(2, S, S)

    def forward(self, images, reference):
        # The cap and the reference go through steps 1 to 3 together. Index 0 is the cap. Index 1 is the reference.
        # The reference gives the same result every call. It is still recomputed because it comes in as an input.

        # Step 1. Gray and resized to 256 px.
        gray = torch.cat([images, reference], 0).mean(1)                 # [2, H, W] cap and reference
        small = self.resize_l @ gray @ self.resize_r                     # [2, S, S]

        # Step 2. Mean removed. Round window. 2-D FFT.
        z = (small - small.mean((1, 2), keepdim=True)) * self.window
        fr, fi = self.fft2(z)

        # Step 3. Log magnitude with the high-pass. Sampled on the polar grid.
        # The magnitude does not change when the cap moves. Only when it turns.
        mag = torch.log1p(torch.sqrt(fr * fr + fi * fi)) * self.highpass
        p = (mag.reshape(-1)[self.polar_idx] * self.polar_w).sum(0).reshape(2, NR, N_ANG)

        # Step 4. Every radius normalised to mean 0 and std 1. Then correlation over the angle.
        # It is done with FFTs. Multiply the cap by the conjugate of the reference and take the inverse FFT.
        # The index k of the highest peak is the turn of the cap. One step is 180 / 512 deg.
        p = p - p.mean(-1, keepdim=True)
        p = p / (torch.sqrt((p * p).sum(-1, keepdim=True) / (N_ANG - 1)) + 1e-6)
        pr, pi = p @ self.rfft_cos, p @ self.rfft_sin                    # [2, NR, 257]
        xr = (pr[0] * pr[1] + pi[0] * pi[1]).sum(0)                      # Cap times conj(reference) summed over radii.
        xi = (pi[0] * pr[1] - pr[0] * pi[1]).sum(0)
        corr = xr @ self.irfft_cos + xi @ self.irfft_sin                  # [512]
        k = torch.argmax(corr.reshape(1, N_ANG), 1)[0]                   # ArgMax on 2-D. TensorRT needs at least 2.

        # Step 5. Find which of the four quarter turns is right.
        # Step 4 can not tell a from a + 180 deg.
        # Some prints repeat every 90 deg like MUP's rounded square. Those give two equal peaks 90 deg apart.
        # So all four quarter turns are candidates.
        # Each candidate is phase-correlated with the reference. Multiply by the conjugate of the reference.
        # Keep only the phase. Take the inverse FFT. A good match gives one sharp peak. Its height is the score.
        k2 = k + N_ANG // 2 - N_ANG * (k >= N_ANG // 2).to(torch.int64)  # a + 90 deg. No Mod because of TensorRT.
        d = torch.cat([self.turned(small[0], k), self.turned(small[0], k2)], 0)   # a, a + 180, a + 90, a + 270
        answers = torch.cat([self.answer[k], self.answer[k2]])
        d = (d - d.mean((1, 2), keepdim=True)) * self.window
        dr, di = self.fft2(d)
        rr = dr * fr[1] + di * fi[1]                                     # Candidate times conj(reference).
        ri = di * fr[1] - dr * fi[1]
        norm = torch.sqrt(rr * rr + ri * ri) + 1e-3                      # Divide by this to keep only the phase.
        # Highest peak of each candidate. Done in two steps of 256.
        # One ReduceMax over 65536 values takes 3.4 ms on CUDA. Two smaller ones take 0.08 ms.
        peak = torch.amax(torch.amax(self.ifft2_real(rr / norm, ri / norm), 2), 1)
        # Output. The angle of the best candidate. Its score. The best score of the other three.
        # A small gap between the two scores means the quarter turn was a close call.
        best = torch.argmax(peak.reshape(1, 4), 1)[0]
        others = torch.where(torch.arange(4, device=peak.device) == best, torch.full_like(peak, -1.0), peak)
        return torch.stack([answers[best], peak.max(), others.max()]).reshape(1, 1, 3)
