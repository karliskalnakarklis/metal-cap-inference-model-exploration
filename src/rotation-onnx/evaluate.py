"""The ONNX model on real camera images: the 47 Jägermeister caps as the camera took them, against V5's angles.

For every camera frame: find the cap, crop 351 px around it, run the ONNX with the reference (cap 0002, V5-upright).
V5's angle for the same cap comes from its upright twin, which V5's Pattern Matcher and Rotate made from this frame:
the crop is turned in 0.5 deg steps (then 0.02 deg around the best) and phase-correlated with the twin; the best turn
is the one V5 applied. Its negative is V5's angle of the cap, the same quantity as the model's output.
Writes results/evaluation.json.  usage: python evaluate.py
"""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import caps
from fft_graph import S, SGN
from runtime import run, session

DEV = "cuda"


def prep(img):
    """PIL -> gray [1, 1, S, S] on the GPU, mean removed, round window (as FFTReg)."""
    x = torch.from_numpy(np.asarray(img, np.float32).mean(2) / 255)[None, None].to(DEV)
    x = F.interpolate(x, size=(S, S), mode="bilinear", antialias=True, align_corners=False)
    yy, xx = torch.meshgrid(torch.arange(S, device=DEV) - S / 2, torch.arange(S, device=DEV) - S / 2, indexing="ij")
    w = torch.clamp((S * 0.47 - torch.hypot(xx, yy)) / (S * 0.06), 0, 1)
    return x, 0.5 - 0.5 * torch.cos(np.pi * w)


def turn_batch(x, deg):
    """[1, 1, S, S] turned counter-clockwise by every angle in deg -> [n, 1, S, S]."""
    th = torch.as_tensor(deg, device=DEV, dtype=torch.float32) * np.pi / 180
    c, s = torch.cos(th), torch.sin(th)
    z = torch.zeros_like(c)
    a = torch.stack([torch.stack([c, SGN * s, z], -1), torch.stack([-SGN * s, c, z], -1)], 1)
    grid = F.affine_grid(a, (len(deg), 1, S, S), align_corners=False)
    return F.grid_sample(x.expand(len(deg), -1, -1, -1), grid, align_corners=False)


def best_turn(crop, twin, deg):
    """The angle in deg whose turn of crop phase-correlates best with twin."""
    x, w = prep(crop)
    t, _ = prep(twin)
    t = torch.fft.fft2((t - t.mean()) * w)
    peaks = []
    for chunk in torch.split(torch.as_tensor(deg), 120):
        d = turn_batch(x, chunk)
        d = torch.fft.fft2((d - d.mean((2, 3), keepdim=True)) * w)
        r = d * t.conj()
        peaks.append(torch.fft.ifft2(r / (r.abs() + 1e-3)).real.flatten(1).amax(1))
    return float(torch.as_tensor(deg)[torch.cat(peaks).argmax().cpu()])


def v5_angle(crop, twin):
    coarse = best_turn(crop, twin, np.arange(0, 360, 0.5))
    fine = best_turn(crop, twin, coarse + np.arange(-0.5, 0.52, 0.02))
    return float(-fine % 360)


def main():
    caps.RESULTS.mkdir(exist_ok=True)
    sess = session()
    ref = caps.model_input(caps.load(caps.REFERENCE))
    for _ in range(20):
        run(sess, ref, ref)
    rows = []
    with torch.no_grad():
        for cid, cam, up in caps.test_caps():
            frame = caps.load(cam)
            cx, cy, r = caps.find_cap(frame)
            crop = caps.crop_cap(frame, cx, cy)
            x = caps.model_input(crop)
            t0 = time.perf_counter()
            angle, score, other = run(sess, x, ref)
            ms = (time.perf_counter() - t0) * 1e3
            v5 = v5_angle(crop, caps.load(up))
            err = caps.angdiff(angle, v5)
            rows.append({"id": cid, "camera": cam.name, "upright": up.name, "centre": [round(cx, 1), round(cy, 1)],
                         "radius": round(r, 1), "v5_angle": round(v5, 2), "onnx_angle": round(angle, 2),
                         "error": round(err, 2), "score": round(score, 3), "score_other": round(other, 3),
                         "ms": round(ms, 2)})
            print(f"{cid}: V5 {v5:7.2f}  ONNX {angle:7.2f}  error {err:6.2f}  score {score:.3f} / {other:.3f}  {ms:.2f} ms")
    e = np.abs([r["error"] for r in rows])
    ms = np.array([r["ms"] for r in rows])
    summary = {"caps": len(rows), "median_abs_error_deg": round(float(np.median(e)), 2),
               "p95_abs_error_deg": round(float(np.percentile(e, 95)), 2), "max_abs_error_deg": round(float(e.max()), 2),
               "over_2deg": int((e > 2).sum()), "over_10deg": int((e > 10).sum()),
               "lowest_score": round(min(r["score"] for r in rows), 3),
               "highest_other_score": round(max(r["score_other"] for r in rows), 3),
               "median_ms": round(float(np.median(ms)), 2), "max_ms": round(float(ms.max()), 2)}
    print(summary)
    out = {"reference": caps.REFERENCE.name, "summary": summary, "caps": rows}
    (caps.RESULTS / "evaluation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
