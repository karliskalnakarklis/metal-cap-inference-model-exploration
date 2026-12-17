"""The FFT's input for every NOK can, next to the can turned by the angle the FFT found. For preprocessing.html.

The preprocessing is align.py's steps 1 to 7, with the same DATASETS, average can and reference. This script runs them
again on the NOK cans and saves the image that goes into fft_rotation.onnx. Then it runs the FFT and turns the can.
A wrong turn with a clean input points at the FFT. A wrong turn with an input full of rings, edges or a bad fit points
at the preprocessing.

The saved input is the 320 px model input with its contrast raised GAIN times around the middle gray. The same for every
can and the reference, so they can be compared.

usage: python preprocessing.py          all datasets
       python preprocessing.py 0018     only the datasets named
writes for viewer.py, per dataset, all at once when the dataset is done:
  results/<dataset>/preprocessing/preprocessing.json   each NOK can's angle and score, lowest score first
  results/<dataset>/preprocessing/reference.png        the reference's model input
  results/<dataset>/preprocessing/input/<id>.png       each NOK can's model input
  results/<dataset>/preprocessing/turned/<id>.jpg      each NOK can turned back by the angle the FFT found
then open http://127.0.0.1:8771/preprocessing.html (python viewer.py).
"""
import json
import shutil
import sys

import numpy as np
import torch
from PIL import Image

import align as A

GAIN = 3   # Contrast of the saved model input. 1 is the input as the FFT sees it.


def save_input(x, path):
    """Model input [1, 3, 320, 320] numpy, one channel, contrast raised GAIN times around 0.5."""
    view = np.clip((x[0, 0] - 0.5) * GAIN + 0.5, 0, 1)
    Image.fromarray((view * 255).round().astype(np.uint8)).save(path)


def run(name, model):
    d = A.DATASETS[name]
    ref_path = d["ok"] / d["reference"]
    ok = sorted(d["ok"].rglob("*.bmp"))
    nok = sorted(d["nok"].rglob("*.bmp"))
    out = A.RESULTS / name / "preprocessing"
    new = out.with_name(out.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    (new / "input").mkdir(parents=True)
    (new / "turned").mkdir()

    # Same average can and reference as align.py.
    first = ok[:A.AVERAGE_CANS]
    print(f"{name}: average of {len(first)} OK cans", flush=True)
    images = {p.stem: A.load(p) for p in first + [ref_path]}
    centres = {k: A.find_can(img) for k, img in images.items()}
    average = A.line_up(images, centres, [p.stem for p in first])
    ref = ref_path.stem
    mask = A.ring_mask(d["ring"])
    reference = A.model_input(A.crop(images[ref], centres[ref]), average, mask, d.get("divide", False))
    save_input(reference, new / "reference.png")
    divide = d.get("divide", False)
    del images

    print(f"{name}: {len(nok)} NOK cans", flush=True)
    cans = []
    for p in nok:
        img = A.load(p)
        centre = A.line_up_one(img, A.find_can(img), average)
        taken = A.crop(img, centre)
        x = A.model_input(taken, average, mask, divide)
        angle, score, second = model.run(None, {"images": x, "reference": reference})[0][0, 0].tolist()
        save_input(x, new / "input" / f"{p.stem}.png")
        A.save(A.turned_back(img, centre, angle), new / "turned" / f"{p.stem}.jpg")
        can = {"id": p.stem, "angle": round(angle, 2), "score": round(score, 3), "second": round(second, 3)}
        if p.parent != d["nok"]:
            can["folder"] = p.parent.relative_to(d["nok"]).as_posix()
        cans.append(can)

    cans.sort(key=lambda c: c["score"])
    result = {"dataset": name, "reference": ref, "ring": d["ring"], "gain": GAIN,
              "data": d["nok"].relative_to(A.ALU).as_posix(), "cans": cans}
    (new / "preprocessing.json").write_text(json.dumps(result, indent=1))
    A.replace(out, new)
    print(f"{name}: done", flush=True)


def main():
    names = sys.argv[1:] or list(A.DATASETS)
    unknown = [n for n in names if n not in A.DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset {', '.join(unknown)}; the datasets are {', '.join(A.DATASETS)}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU")
    A.RESULTS.mkdir(exist_ok=True)
    (A.RESULTS / "datasets.json").write_text(json.dumps(list(A.DATASETS)))
    for name in names:
        run(name, A.session(name))


if __name__ == "__main__":
    main()
