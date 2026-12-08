"""Small web app for the FFT rotation ONNX: the results of check_onnx.py and evaluate.py, and the model run live.

usage: python app/server.py [--port 8770]   then open http://127.0.0.1:8770
Needs models/fft_rotation.onnx, results/check.json and results/evaluation.json (export_onnx.py, check_onnx.py,
evaluate.py). Only the Python standard library besides the repo's venv.
"""
import argparse
import io
import json
import sys
import threading
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import caps  # noqa: E402
from runtime import run, session  # noqa: E402

PAGE = Path(__file__).with_name("index.html")


class Model:
    def __init__(self):
        self.check = json.loads((caps.RESULTS / "check.json").read_text())
        self.evaluation = json.loads((caps.RESULTS / "evaluation.json").read_text())
        self.caps = {c["id"]: c for c in self.evaluation["caps"]}
        self.session = session()
        self.reference = caps.model_input(caps.load(caps.REFERENCE))
        self.lock = threading.Lock()
        for _ in range(20):
            run(self.session, self.reference, self.reference)

    @lru_cache(maxsize=64)
    def frame(self, cid):
        return caps.load(caps.CAMERA / self.caps[cid]["camera"])

    def crop(self, cid):
        cx, cy = self.caps[cid]["centre"]
        return caps.crop_cap(self.frame(cid), cx, cy)

    def run(self, cid, turn):
        x = caps.model_input(caps.turn(self.crop(cid), turn))
        with self.lock:   # one call at a time, as in V5
            t0 = time.perf_counter()
            angle, score, other = run(self.session, x, self.reference)
            ms = (time.perf_counter() - t0) * 1e3
        expected = (self.caps[cid]["v5_angle"] + turn) % 360
        return {"id": cid, "turn": turn, "angle": round(angle, 2), "score": round(score, 3),
                "score_other": round(other, 3), "ms": round(ms, 2), "expected": round(expected, 2),
                "error": round(caps.angdiff(angle, expected), 2)}


def png(img, size=None):
    if size:
        img = img.resize((size, round(img.height * size / img.width)), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    model: Model = None

    def log_message(self, *args):
        pass

    def send(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        parts = url.path.strip("/").split("/")
        m = self.model
        try:
            size = int(q["size"]) if "size" in q else None
            turn = float(q.get("turn", 0)) % 360
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/data":
                data = {"check": m.check, "evaluation": m.evaluation, "model_mb": round(caps.MODEL.stat().st_size / 1e6, 1)}
                self.send(json.dumps(data).encode(), "application/json")
            elif url.path == "/api/run":
                self.send(json.dumps(m.run(q["id"], turn)).encode(), "application/json")
            elif url.path == "/img/reference.png":
                self.send(png(caps.load(caps.REFERENCE), size), "image/png")
            elif len(parts) == 3 and parts[0] == "img" and parts[1] in m.caps:
                cid, what = parts[1], parts[2]
                if what == "frame.png":                      # camera frame, the cap found and the crop
                    img = m.frame(cid).copy()
                    cx, cy = m.caps[cid]["centre"]
                    r, h = m.caps[cid]["radius"], caps.CROP / 2
                    d = ImageDraw.Draw(img)
                    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(80, 200, 160), width=2)
                    d.rectangle((cx - h, cy - h, cx + h, cy + h), outline=(240, 200, 60), width=2)
                    self.send(png(img, size), "image/png")
                elif what == "crop.png":                     # what the model gets (before V5's scaling to 320)
                    self.send(png(caps.turn(m.crop(cid), turn), size), "image/png")
                elif what == "upright.png":                  # the crop turned back by the model's angle
                    angle = float(q.get("angle", m.caps[cid]["onnx_angle"]))
                    self.send(png(caps.turn(caps.turn(m.crop(cid), turn), -angle), size), "image/png")
                elif what == "v5.png":                       # V5's own upright image of this cap
                    self.send(png(caps.load(caps.UPRIGHT / m.caps[cid]["upright"]), size), "image/png")
                else:
                    self.send(b"not found", "text/plain", 404)
            else:
                self.send(b"not found", "text/plain", 404)
        except Exception as e:   # noqa: BLE001
            self.send(json.dumps({"error": str(e)}).encode(), "application/json", 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()
    Handler.model = Model()
    print(f"FFT rotation ONNX app: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
