"""Web page for align.py's results. A dropdown of the datasets and a switch between OK and NOK cans. The reference on
the left. Each can turned to it, with the degrees it was turned.

It only shows what align.py wrote. It runs no FFT and turns no image. To change a reference, change it in align.py's
DATASETS, run align.py again and reload the page.
It also serves preprocessing.html for preprocessing.py's results.
usage: python viewer.py [--port 8771]   then open http://127.0.0.1:8771 or http://127.0.0.1:8771/preprocessing.html
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # Every run of align.py writes files with the same names. This makes the browser check for a newer one.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771)
    args = ap.parse_args()
    if not (HERE / "results" / "datasets.json").exists():
        raise SystemExit("no results yet: run align.py first")
    print(f"alu cans FFT rotation: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(HERE))).serve_forever()


if __name__ == "__main__":
    main()
