"""Check models/fft_rotation.onnx: same angles as FFTReg, every node on the GPU, time per call.

1. Sign: the reference turned by known angles comes back as those angles.
2. Same as FFTReg (src/rotation/exp.py, PyTorch, gray): the 47 Jägermeister crops at 4 turns each, as V5 sends them.
3. GPU: the provider of every node (ONNX Runtime profile), and whether the model loads with CPU fallback disabled.
4. TF32 (used by TensorRT and by the CUDA provider for MatMul): angles with TF32 on against off.
5. Time per call: session.run with both inputs from host memory, as V5 calls it.
Writes results/check.json.  usage: python check_onnx.py
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import caps
from runtime import run, session

sys.path.insert(0, str(caps.REPO / "src" / "rotation"))
import exp  # noqa: E402

TURNS = (0.0, 37.0, 143.0, 251.0)


def stats(ms):
    ms = np.asarray(ms)
    return {"median_ms": round(float(np.median(ms)), 2), "p99_ms": round(float(np.percentile(ms, 99)), 2),
            "max_ms": round(float(ms.max()), 2)}


def main():
    caps.RESULTS.mkdir(exist_ok=True)
    out = {"model": caps.MODEL.name, "size_mb": round(caps.MODEL.stat().st_size / 1e6, 1),
           "onnxruntime": ort.__version__, "gpu": torch.cuda.get_device_name()}
    ref_img = caps.load(caps.REFERENCE)
    ref = caps.model_input(ref_img)
    sess = session()

    # 1. sign
    out["sign"] = [{"turned": t, "found": round(run(sess, caps.model_input(caps.turn(ref_img, t)), ref)[0], 2)}
                   for t in (10.0, 90.0, 200.0, 333.0)]
    print("sign:", ", ".join(f"{s['turned']:.0f} -> {s['found']:.2f}" for s in out["sign"]))

    # 2. same as FFTReg
    exp.calibrate()
    fftreg = exp.FFTReg(torch.from_numpy(ref[0]).cuda(), colour=False)
    inputs = []
    for _, cam, _ in caps.test_caps():
        frame = caps.load(cam)
        crop = caps.crop_cap(frame, *caps.find_cap(frame)[:2])
        inputs += [caps.model_input(caps.turn(crop, t)) for t in TURNS]
    angles = [run(sess, x, ref)[0] for x in inputs]
    diff, t_fftreg = [], []
    with torch.no_grad():
        for x, a in zip(inputs, angles):
            xt = torch.from_numpy(x[0]).cuda()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            correction = fftreg(xt)                     # FFTReg answers with the turn that makes the cap upright
            t_fftreg.append((time.perf_counter() - t0) * 1e3)
            diff.append(abs(caps.angdiff(a, -correction)))
    diff = np.array(diff)
    out["same_as_fftreg"] = {"cases": len(inputs), "turns": TURNS, "max_diff_deg": round(float(diff.max()), 3),
                             "cases_over_0.5deg": int((diff > 0.5).sum())}
    print(f"vs FFTReg: {len(inputs)} cases, max diff {diff.max():.3f} deg")

    # 3. node placement
    ps = session(profile=str(Path(tempfile.gettempdir()) / "fft_rotation_profile"))
    run(ps, inputs[0], ref)
    profile = ps.end_profiling()
    placed = {}
    for e in json.load(open(profile)):
        if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
            placed.setdefault(e["args"]["provider"], set()).add(e["args"]["op_name"])
    Path(profile).unlink()
    out["placement"] = {p: sorted(ops) for p, ops in placed.items()}
    try:
        session(no_cpu_fallback=True)
        out["loads_without_cpu_fallback"] = True
    except Exception as e:   # noqa: BLE001
        out["loads_without_cpu_fallback"] = str(e).splitlines()[0]
    print("placement:", {p: len(o) for p, o in placed.items()}, "| loads without CPU fallback:",
          out["loads_without_cpu_fallback"])

    # 4. TF32 off against on
    s32 = session(tf32=False)
    d32 = np.array([abs(caps.angdiff(run(s32, x, ref)[0], a)) for x, a in zip(inputs, angles)])
    out["tf32_off_vs_on"] = {"max_diff_deg": round(float(d32.max()), 3)}
    print(f"TF32 off vs on: max diff {d32.max():.3f} deg")

    # 5. time per call
    for _ in range(20):
        run(sess, inputs[0], ref)
    ms = []
    for _ in range(5):
        for x in inputs:
            t0 = time.perf_counter()
            run(sess, x, ref)
            ms.append((time.perf_counter() - t0) * 1e3)
    out["time_onnx"] = {"runs": len(ms), **stats(ms)}
    out["time_fftreg_pytorch"] = {"runs": len(t_fftreg), **stats(t_fftreg)}
    print(f"time ONNX: {out['time_onnx']} | FFTReg (PyTorch): {out['time_fftreg_pytorch']}")
    (caps.RESULTS / "check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
