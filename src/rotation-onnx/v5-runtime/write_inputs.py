"""Writes the 47 test caps and the reference as V5 model inputs (raw float32 [1, 3, 320, 320]) for OrtCheck.java,
with the angles evaluate.py found. Output: results/v5-runtime/.  usage: python v5-runtime/write_inputs.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import caps  # noqa: E402

OUT = caps.RESULTS / "v5-runtime"


def main():
    (OUT / "inputs").mkdir(parents=True, exist_ok=True)
    caps.model_input(caps.load(caps.REFERENCE)).astype("<f4").tofile(OUT / "inputs" / "reference.bin")
    found = {c["id"]: c for c in json.loads((caps.RESULTS / "evaluation.json").read_text())["caps"]}
    lines = []
    for cid, cam, _ in caps.test_caps():
        c = found[cid]
        caps.model_input(caps.crop_cap(caps.load(cam), *c["centre"])).astype("<f4").tofile(OUT / "inputs" / f"{cid}.bin")
        lines.append(f"{cid} {c['onnx_angle']} {c['v5_angle']}")
    (OUT / "caps.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} caps written to {OUT}")


if __name__ == "__main__":
    main()
